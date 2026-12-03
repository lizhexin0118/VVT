#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build clean target-language VCVT training views for WMT Visual Genome.

Visual supervision is canonical Hindi-side:
  verified visual claims / same-image counterfactual pairs

Target-language supervision is taken only from target manifest:
  English source -> target-language reference

Alignment:
  split + image_id + bbox
  then unique normalized English-source match

The model receives whole images only.
BBox is alignment metadata, never model input.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def clean(value):
    return " ".join(str(value or "").split())


def norm_basic(value):
    text = clean(value).casefold()
    text = (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("–", "-")
        .replace("—", "-")
    )
    return text


def norm_soft(value):
    return re.sub(r"[^0-9a-z]+", "", norm_basic(value))


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def get_first(row, keys):
    for key in keys:
        value = row.get(key)
        if value is not None and clean(value):
            return clean(value)
    return ""


def get_box(row):
    return (
        row.get("raw_region_box")
        or row.get("region_box")
        or row.get("bbox")
        or {}
    )


def region_key(row):
    existing = clean(
        row.get("crosslingual_region_key")
        or row.get("region_key")
    )

    if existing:
        return existing

    box = get_box(row)

    return "||".join(
        [
            clean(row.get("split")),
            clean(row.get("image_id")),
            clean(box.get("x")),
            clean(box.get("y")),
            clean(box.get("width")),
            clean(box.get("height")),
        ]
    )


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def choose_unique_target(pair_src, candidates):
    basic = [
        row for row in candidates
        if norm_basic(pair_src) == norm_basic(row.get("src_text"))
    ]

    if len(basic) == 1:
        return basic[0], "exact_region_plus_basic_source_unique"

    if len(basic) > 1:
        return None, "ambiguous_basic_source"

    soft = [
        row for row in candidates
        if norm_soft(pair_src) == norm_soft(row.get("src_text"))
    ]

    if len(soft) == 1:
        return soft[0], "exact_region_plus_soft_source_unique"

    if len(soft) > 1:
        return None, "ambiguous_soft_source"

    return None, "region_found_but_source_no_match"


def target_pair_id(canonical_pair_id, canonical_base_id, target_base_id, idx):
    prefix = f"{canonical_base_id}::"

    if canonical_pair_id.startswith(prefix):
        suffix = canonical_pair_id[len(canonical_base_id):]
        return f"{target_base_id}{suffix}"

    return f"{target_base_id}::claimpair{idx:07d}"


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--canonical-pairs", required=True)
    ap.add_argument("--canonical-manifest", required=True)
    ap.add_argument("--target-manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-lang-code", required=True)
    ap.add_argument("--target-lang-name", required=True)

    args = ap.parse_args()

    canonical_pairs = Path(args.canonical_pairs)
    canonical_manifest = Path(args.canonical_manifest)
    target_manifest = Path(args.target_manifest)
    out_dir = Path(args.out_dir)

    for path, label in [
        (canonical_pairs, "canonical pairs"),
        (canonical_manifest, "canonical manifest"),
        (target_manifest, "target manifest"),
    ]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    text_out = out_dir / "text_train.jsonl"
    pair_out = out_dir / "pairs.targetfixed.jsonl"

    text_errors = out_dir / "text_train.errors.jsonl"
    pair_skipped = out_dir / "pairs.alignment_skipped.jsonl"
    pair_ambiguous = out_dir / "pairs.alignment_ambiguous.jsonl"
    summary_out = out_dir / "build_summary.json"

    stats = Counter()

    # ------------------------------------------------------------------
    # A. Build clean text translation view from the target manifest only.
    # ------------------------------------------------------------------
    text_rows = []
    text_error_rows = []

    for row_index, row in enumerate(read_jsonl(target_manifest), start=1):
        stats["text_seen"] += 1

        sample_id = get_first(row, ("sample_id", "base_sample_id", "id"))
        src_text = get_first(
            row,
            ("src_text", "source_text", "source", "src"),
        )
        target_text = get_first(
            row,
            ("target_text", "ref_text", "reference", "target", "tgt"),
        )
        image_path = get_first(
            row,
            ("image_path", "image", "img_path"),
        )

        if not sample_id or not src_text or not target_text:
            stats["text_missing_required"] += 1

            if len(text_error_rows) < 1000:
                text_error_rows.append(
                    {
                        "row_index": row_index,
                        "reason": "missing_sample_id_source_or_target",
                        "sample_id": sample_id,
                        "src_text": src_text,
                        "target_text": target_text,
                    }
                )
            continue

        if not image_path or not Path(image_path).is_file():
            stats["text_missing_whole_image"] += 1

            if len(text_error_rows) < 1000:
                text_error_rows.append(
                    {
                        "row_index": row_index,
                        "reason": "missing_whole_image",
                        "sample_id": sample_id,
                        "image_path": image_path,
                    }
                )
            continue

        out = dict(row)

        out["sample_id"] = sample_id
        out["base_sample_id"] = (
            clean(row.get("base_sample_id")) or sample_id
        )
        out["src_text"] = src_text
        out["target_text"] = target_text
        out["ref_text"] = target_text
        out["image_path"] = image_path

        out["target_language"] = args.target_lang_code
        out["target_lang_code"] = args.target_lang_code
        out["target_lang_name"] = args.target_lang_name

        out["training_view"] = "target_language_text_translation"
        out["image_protocol"] = "whole_image_only"
        out["bbox_used_as_model_input"] = False

        text_rows.append(out)
        stats["text_written"] += 1

    # ------------------------------------------------------------------
    # B. Load canonical Hindi manifest and target manifest region index.
    # ------------------------------------------------------------------
    canonical_by_id = {}

    for row in read_jsonl(canonical_manifest):
        sid = get_first(row, ("sample_id", "base_sample_id", "id"))

        if sid:
            canonical_by_id[sid] = row

    target_by_region = defaultdict(list)

    for row in text_rows:
        key = region_key(row)
        target_by_region[key].append(row)

    # ------------------------------------------------------------------
    # C. Map Hindi canonical visual claim pairs to target-language targets.
    # ------------------------------------------------------------------
    pair_rows = []
    skipped_rows = []
    ambiguous_rows = []

    for pair_index, pair in enumerate(read_jsonl(canonical_pairs), start=1):
        stats["pair_seen"] += 1

        canonical_pair_id = clean(pair.get("sample_id"))
        canonical_base_id = clean(pair.get("base_sample_id"))
        pair_src = clean(pair.get("src_text"))

        if not canonical_pair_id or not canonical_base_id or not pair_src:
            stats["pair_missing_canonical_id_or_source"] += 1

            if len(skipped_rows) < 1000:
                skipped_rows.append(
                    {
                        "pair_index": pair_index,
                        "reason": "missing_canonical_id_or_source",
                        "sample_id": canonical_pair_id,
                        "base_sample_id": canonical_base_id,
                    }
                )
            continue

        canonical_row = canonical_by_id.get(canonical_base_id)

        if canonical_row is None:
            stats["pair_canonical_base_not_found"] += 1

            if len(skipped_rows) < 1000:
                skipped_rows.append(
                    {
                        "pair_index": pair_index,
                        "reason": "canonical_base_not_found",
                        "sample_id": canonical_pair_id,
                        "base_sample_id": canonical_base_id,
                    }
                )
            continue

        key = region_key(canonical_row)
        candidates = target_by_region.get(key, [])

        if not candidates:
            stats["pair_region_not_found_in_target"] += 1

            if len(skipped_rows) < 1000:
                skipped_rows.append(
                    {
                        "pair_index": pair_index,
                        "reason": "region_not_found_in_target",
                        "sample_id": canonical_pair_id,
                        "base_sample_id": canonical_base_id,
                        "region_key": key,
                    }
                )
            continue

        chosen, method = choose_unique_target(pair_src, candidates)

        if chosen is None:
            stats[f"pair_{method}"] += 1

            record = {
                "pair_index": pair_index,
                "reason": method,
                "sample_id": canonical_pair_id,
                "base_sample_id": canonical_base_id,
                "region_key": key,
                "pair_src_text": pair_src,
                "candidate_count": len(candidates),
                "candidate_sources": [
                    row.get("src_text") for row in candidates
                ],
            }

            if method.startswith("ambiguous"):
                if len(ambiguous_rows) < 1000:
                    ambiguous_rows.append(record)
            else:
                if len(skipped_rows) < 1000:
                    skipped_rows.append(record)

            continue

        target_base_id = clean(chosen.get("sample_id"))
        target_text = clean(chosen.get("target_text"))
        target_src = clean(chosen.get("src_text"))
        target_image = clean(chosen.get("image_path"))

        positive = pair.get("positive_claim") or {}
        negative = pair.get("counterfactual_claim") or {}
        construction = pair.get("construction") or {}

        valid_pair = (
            target_base_id
            and target_text
            and target_src
            and target_image
            and Path(target_image).is_file()
            and positive.get("label") == "SUPPORTED"
            and negative.get("label") == "NOT_SUPPORTED"
            and construction.get("negative_is_same_image") is True
            and construction.get("uses_wrong_image") is False
            and construction.get("uses_random_pool") is False
        )

        if not valid_pair:
            stats["pair_invalid_after_alignment"] += 1

            if len(skipped_rows) < 1000:
                skipped_rows.append(
                    {
                        "pair_index": pair_index,
                        "reason": "invalid_after_alignment",
                        "sample_id": canonical_pair_id,
                        "target_base_sample_id": target_base_id,
                    }
                )
            continue

        out = dict(pair)

        out["sample_id"] = target_pair_id(
            canonical_pair_id,
            canonical_base_id,
            target_base_id,
            pair_index,
        )

        out["base_sample_id"] = target_base_id
        out["src_text"] = target_src
        out["target_text"] = target_text
        out["ref_text"] = target_text
        out["image_path"] = target_image

        # Explicit target-side fields required by the safe trainer.
        out["target_target_text"] = target_text
        out["pair_target_text"] = target_text

        out["target_language"] = args.target_lang_code
        out["target_lang_code"] = args.target_lang_code
        out["target_lang_name"] = args.target_lang_name

        out["canonical_pair_sample_id"] = canonical_pair_id
        out["canonical_base_sample_id"] = canonical_base_id
        out["canonical_target_text"] = canonical_row.get("target_text")

        out["target_base_sample_id"] = target_base_id
        out["crosslingual_region_key"] = key

        out["pair_alignment_method"] = method
        out["pair_alignment_version"] = (
            "wmtvg_shared_claim_target_alignment_v1"
        )

        out["image_protocol"] = "whole_image_only"
        out["bbox_used_as_model_input"] = False

        pair_rows.append(out)
        stats["pair_written"] += 1
        stats[f"pair_method::{method}"] += 1

    write_jsonl(text_out, text_rows)
    write_jsonl(pair_out, pair_rows)
    write_jsonl(text_errors, text_error_rows)
    write_jsonl(pair_skipped, skipped_rows)
    write_jsonl(pair_ambiguous, ambiguous_rows)

    summary = {
        "canonical_pairs": str(canonical_pairs),
        "canonical_manifest": str(canonical_manifest),
        "target_manifest": str(target_manifest),
        "text_output": str(text_out),
        "pair_output": str(pair_out),
        "target_lang_code": args.target_lang_code,
        "target_lang_name": args.target_lang_name,
        "image_protocol": "whole_image_only",
        "bbox_used_as_model_input": False,
        "claim_sharing_rule": (
            "Hindi canonical visual claims are shared only after exact "
            "region-key match plus unique English-source confirmation."
        ),
        "target_translation_rule": (
            "target_text is always copied from the target-language "
            "manifest; Hindi target text is never used as supervision."
        ),
        "stats": dict(stats),
        "text_error_preview_rows": len(text_error_rows),
        "pair_skipped_preview_rows": len(skipped_rows),
        "pair_ambiguous_preview_rows": len(ambiguous_rows),
    }

    summary_out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=" * 110)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("=" * 110)

    if stats["text_written"] == 0:
        raise RuntimeError("No valid target-language text rows were built.")

    if stats["pair_written"] == 0:
        raise RuntimeError("No safe target-language claim pairs were built.")


if __name__ == "__main__":
    main()
