#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Align Hindi canonical WMT-VG counterfactual pairs to a target-language
whole-image manifest.

Safe matching rule:
1) Recover Hindi base sample metadata from canonical manifest.
2) Match target manifest by exact region:
      split + image_id + bbox_x + bbox_y + bbox_w + bbox_h
3) Require unique English source match among same-region candidates.
4) If ambiguous, missing, or source-mismatched: skip the pair.

BBox is NEVER model input. It is alignment metadata only.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def clean_text(value):
    return " ".join(str(value or "").split())


def norm_basic(value):
    return clean_text(value).casefold()


def norm_soft(value):
    text = norm_basic(value)
    text = (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("–", "-")
        .replace("—", "-")
    )
    return re.sub(r"[^0-9a-z]+", "", text)


def region_key(row):
    box = row.get("raw_region_box") or {}

    return "||".join([
        clean_text(row.get("split")),
        clean_text(row.get("image_id")),
        clean_text(box.get("x")),
        clean_text(box.get("y")),
        clean_text(box.get("width")),
        clean_text(box.get("height")),
    ])


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def source_match_kind(pair_src, candidate_src):
    if norm_basic(pair_src) == norm_basic(candidate_src):
        return "basic_source_match"

    if norm_soft(pair_src) == norm_soft(candidate_src):
        return "soft_source_match"

    return None


def make_target_pair_id(pair_id, canonical_base_id, target_base_id, idx):
    pair_id = clean_text(pair_id)

    prefix = f"{canonical_base_id}::"

    if pair_id.startswith(prefix):
        suffix = pair_id[len(canonical_base_id):]
        return f"{target_base_id}{suffix}"

    return f"{target_base_id}::alignedpair{idx:07d}"


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--canonical-pairs", required=True)
    ap.add_argument("--canonical-manifest", required=True)
    ap.add_argument("--target-manifest", required=True)

    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-lang-code", required=True)
    ap.add_argument("--target-lang-name", required=True)

    args = ap.parse_args()

    canonical_pairs_path = Path(args.canonical_pairs)
    canonical_manifest_path = Path(args.canonical_manifest)
    target_manifest_path = Path(args.target_manifest)
    out_dir = Path(args.out_dir)

    for path, label in [
        (canonical_pairs_path, "canonical pairs"),
        (canonical_manifest_path, "canonical manifest"),
        (target_manifest_path, "target manifest"),
    ]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "pairs.full.jsonl"
    summary_path = out_dir / "pair_alignment_summary.json"
    skipped_path = out_dir / "pair_alignment_skipped.jsonl"
    ambiguous_path = out_dir / "pair_alignment_ambiguous.jsonl"

    canonical_by_id = {}

    for row in read_jsonl(canonical_manifest_path):
        sid = clean_text(row.get("sample_id"))

        if not sid:
            raise RuntimeError(
                "Hindi canonical manifest contains empty sample_id."
            )

        if sid in canonical_by_id:
            raise RuntimeError(
                f"Duplicate Hindi canonical sample_id: {sid}"
            )

        canonical_by_id[sid] = row

    target_by_region = defaultdict(list)

    for row in read_jsonl(target_manifest_path):
        if clean_text(row.get("target_language")) != args.target_lang_code:
            raise RuntimeError(
                "Target manifest language mismatch: "
                f"expected={args.target_lang_code}, "
                f"got={row.get('target_language')}"
            )

        key = clean_text(row.get("crosslingual_region_key"))

        if not key:
            key = region_key(row)

        target_by_region[key].append(row)

    stats = Counter()
    skipped = []
    ambiguous = []

    with out_path.open("w", encoding="utf-8") as fout:
        for pair_idx, pair in enumerate(
            read_jsonl(canonical_pairs_path),
            start=1,
        ):
            stats["pairs_seen"] += 1

            canonical_pair_id = clean_text(pair.get("sample_id"))
            canonical_base_id = clean_text(pair.get("base_sample_id"))

            if not canonical_base_id:
                stats["missing_canonical_base_id"] += 1

                if len(skipped) < 1000:
                    skipped.append({
                        "pair_index": pair_idx,
                        "reason": "missing_base_sample_id",
                        "canonical_pair_id": canonical_pair_id,
                    })

                continue

            canonical_row = canonical_by_id.get(canonical_base_id)

            if canonical_row is None:
                stats["base_sample_not_found_in_hi_manifest"] += 1

                if len(skipped) < 1000:
                    skipped.append({
                        "pair_index": pair_idx,
                        "reason": "base_sample_not_found_in_hi_manifest",
                        "canonical_pair_id": canonical_pair_id,
                        "canonical_base_id": canonical_base_id,
                    })

                continue

            key = region_key(canonical_row)
            candidates = target_by_region.get(key, [])

            if not candidates:
                stats["region_not_found_in_target"] += 1

                if len(skipped) < 1000:
                    skipped.append({
                        "pair_index": pair_idx,
                        "reason": "region_not_found_in_target",
                        "canonical_pair_id": canonical_pair_id,
                        "canonical_base_id": canonical_base_id,
                        "region_key": key,
                        "pair_src_text": pair.get("src_text"),
                    })

                continue

            pair_src = clean_text(pair.get("src_text"))

            basic_matches = [
                row for row in candidates
                if source_match_kind(pair_src, row.get("src_text"))
                == "basic_source_match"
            ]

            soft_matches = [
                row for row in candidates
                if source_match_kind(pair_src, row.get("src_text"))
                == "soft_source_match"
            ]

            chosen = None
            match_method = None

            if len(basic_matches) == 1:
                chosen = basic_matches[0]
                match_method = (
                    "exact_region_plus_basic_source_unique"
                )

            elif len(basic_matches) > 1:
                stats["ambiguous_multiple_basic_source_matches"] += 1

                if len(ambiguous) < 1000:
                    ambiguous.append({
                        "pair_index": pair_idx,
                        "reason": "multiple_basic_source_matches",
                        "canonical_pair_id": canonical_pair_id,
                        "canonical_base_id": canonical_base_id,
                        "region_key": key,
                        "pair_src_text": pair_src,
                        "candidates": [
                            {
                                "sample_id": x.get("sample_id"),
                                "src_text": x.get("src_text"),
                                "target_text": x.get("target_text"),
                            }
                            for x in basic_matches
                        ],
                    })

                continue

            elif len(soft_matches) == 1:
                chosen = soft_matches[0]
                match_method = (
                    "exact_region_plus_soft_source_unique"
                )

            elif len(soft_matches) > 1:
                stats["ambiguous_multiple_soft_source_matches"] += 1

                if len(ambiguous) < 1000:
                    ambiguous.append({
                        "pair_index": pair_idx,
                        "reason": "multiple_soft_source_matches",
                        "canonical_pair_id": canonical_pair_id,
                        "canonical_base_id": canonical_base_id,
                        "region_key": key,
                        "pair_src_text": pair_src,
                        "candidates": [
                            {
                                "sample_id": x.get("sample_id"),
                                "src_text": x.get("src_text"),
                                "target_text": x.get("target_text"),
                            }
                            for x in soft_matches
                        ],
                    })

                continue

            else:
                stats["region_found_but_source_no_match"] += 1

                if len(skipped) < 1000:
                    skipped.append({
                        "pair_index": pair_idx,
                        "reason": "region_found_but_source_no_match",
                        "canonical_pair_id": canonical_pair_id,
                        "canonical_base_id": canonical_base_id,
                        "region_key": key,
                        "pair_src_text": pair_src,
                        "candidate_sources": [
                            x.get("src_text")
                            for x in candidates
                        ],
                    })

                continue

            target_base_id = clean_text(chosen.get("sample_id"))
            target_text = clean_text(chosen.get("target_text"))
            target_image = clean_text(chosen.get("image_path"))
            target_src = clean_text(chosen.get("src_text"))

            if not target_base_id or not target_text or not target_image:
                stats["selected_target_missing_required_field"] += 1

                if len(skipped) < 1000:
                    skipped.append({
                        "pair_index": pair_idx,
                        "reason": "selected_target_missing_required_field",
                        "canonical_pair_id": canonical_pair_id,
                        "target_sample_id": target_base_id,
                    })

                continue

            out = dict(pair)

            out["sample_id"] = make_target_pair_id(
                canonical_pair_id,
                canonical_base_id,
                target_base_id,
                pair_idx,
            )

            out["base_sample_id"] = target_base_id
            out["src_text"] = target_src
            out["target_text"] = target_text
            out["ref_text"] = target_text
            out["image_path"] = target_image

            out["target_language"] = args.target_lang_code
            out["target_lang_name"] = args.target_lang_name

            out["canonical_pair_sample_id"] = canonical_pair_id
            out["canonical_base_sample_id"] = canonical_base_id
            out["canonical_target_text"] = canonical_row.get(
                "target_text"
            )

            out["target_base_sample_id"] = target_base_id
            out["target_raw_sample_index"] = chosen.get(
                "raw_sample_index"
            )

            out["crosslingual_region_key"] = key
            out["pair_alignment_method"] = match_method
            out["pair_alignment_version"] = (
                "wmtvg_pairalign_v1_region_plus_source"
            )

            fout.write(
                json.dumps(out, ensure_ascii=False) + "\n"
            )

            stats["pairs_aligned"] += 1
            stats[f"method::{match_method}"] += 1

    write_jsonl(skipped_path, skipped)
    write_jsonl(ambiguous_path, ambiguous)

    summary = {
        "canonical_pairs": str(canonical_pairs_path),
        "canonical_manifest": str(canonical_manifest_path),
        "target_manifest": str(target_manifest_path),
        "output_pairs": str(out_path),
        "target_lang_code": args.target_lang_code,
        "target_lang_name": args.target_lang_name,
        "alignment_rule": (
            "exact split+image+bbox region, then unique "
            "basic/soft English source match"
        ),
        "bbox_used_as_model_input": False,
        "image_protocol": "whole_image_only",
        "stats": dict(stats),
        "skipped_preview_rows": len(skipped),
        "ambiguous_preview_rows": len(ambiguous),
    }

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if stats["pairs_aligned"] == 0:
        raise RuntimeError(
            "No target-language pairs aligned. "
            f"Inspect {skipped_path} and {ambiguous_path}"
        )


if __name__ == "__main__":
    main()
