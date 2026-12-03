#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
33_align_hi_claim_pairs_to_target_train_v2_targetfixed.py

Rebuild target-language counterfactual claim pairs from Hindi-derived
English-image claim pairs.

Critical guarantees:
1) source / claim / image alignment is inherited from the Hindi pair;
2) training supervision is overwritten with the target-language manifest text;
3) for non-Hindi targets, Devanagari in the selected target is rejected;
4) output keeps Hindi fields only as provenance, never as training labels.

The output is safe for:
29_train_qwen3vl_lora_vcvt_from_base_v2_multilang_safe.py
"""

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path


SRC_KEYS = [
    "src_text", "source", "src", "source_text",
    "en", "en_text", "english", "caption", "input",
]
ID_KEYS = [
    "base_sample_id", "sample_id", "id",
    "uid", "example_id",
]
IMG_KEYS = [
    "image_path", "image", "img_path",
    "image_file", "image_name", "filename",
]
COMMON_TGT_KEYS = [
    "target_text", "ref_text", "tgt", "tgt_text",
    "target", "translation", "translation_text",
    "reference", "gold",
]
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def clean_text(value):
    return re.sub(r"\s+", " ", str(value or "").strip())


def pick(row, keys):
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return value
    return ""


def get_source(row):
    return clean_text(pick(row, SRC_KEYS))


def get_id(row):
    return clean_text(pick(row, ID_KEYS))


def get_image(row):
    return clean_text(pick(row, IMG_KEYS))


def get_target(row, lang_code):
    """
    Explicit target-language fields are considered first, then generic
    canonical fields. Hindi is never used as a fallback for a non-Hindi run.
    """
    code = clean_text(lang_code).lower()
    language_keys = []

    if code:
        language_keys.extend([
            code,
            f"{code}_text",
            f"{code}_target",
            f"target_{code}",
            f"translation_{code}",
        ])

    keys = language_keys + COMMON_TGT_KEYS
    return clean_text(pick(row, keys))


def image_name(path):
    return Path(clean_text(path)).name if clean_text(path) else ""


def canonical_image_name(path):
    name = image_name(path)
    return re.sub(
        r"^m3ambigcaps_(?:hi|cs|de|fr|lv|tr)_train(?:_full)?_",
        "",
        name,
    )


def claim_suffix(pair_sample_id, hi_base_sample_id):
    """
    Preserve suffix such as ::claim0::neg0 while replacing the base sample id.
    """
    pair_sample_id = clean_text(pair_sample_id)
    hi_base_sample_id = clean_text(hi_base_sample_id)

    if pair_sample_id and hi_base_sample_id and pair_sample_id.startswith(hi_base_sample_id):
        return pair_sample_id[len(hi_base_sample_id):]

    if "::" in pair_sample_id:
        return "::" + pair_sample_id.split("::", 1)[1]

    return ""


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hi-pairs", required=True)
    parser.add_argument("--target-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target-lang-name", required=True)
    parser.add_argument("--target-lang-code", required=True)
    parser.add_argument(
        "--allow-devanagari-target",
        action="store_true",
        help="Only use for Hindi. Non-Hindi runs reject Devanagari by default.",
    )
    args = parser.parse_args()

    lang_code = clean_text(args.target_lang_code).lower()
    lang_name = clean_text(args.target_lang_name)

    if not lang_code:
        raise ValueError("--target-lang-code is required.")
    if not lang_name:
        raise ValueError("--target-lang-name is required.")

    hi_pairs = Path(args.hi_pairs)
    target_manifest = Path(args.target_manifest)
    out_dir = Path(args.out_dir)

    if not hi_pairs.is_file():
        raise FileNotFoundError(f"Hindi pair file not found: {hi_pairs}")
    if not target_manifest.is_file():
        raise FileNotFoundError(f"Target manifest not found: {target_manifest}")

    out_dir.mkdir(parents=True, exist_ok=True)

    out_pairs = out_dir / "pairs.full.jsonl"
    out_tmp = out_dir / "pairs.full.jsonl.tmp"
    out_errors = out_dir / "alignment_errors.jsonl"
    out_summary = out_dir / "alignment_summary.json"

    target_by_source = defaultdict(list)
    manifest_rows = 0
    manifest_target_nonempty = 0

    with target_manifest.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue

            row = json.loads(line)
            manifest_rows += 1

            source = get_source(row)
            target_text = get_target(row, lang_code)

            if source:
                target_by_source[source].append(row)

            if target_text:
                manifest_target_nonempty += 1

    if manifest_target_nonempty == 0:
        raise RuntimeError(
            "No usable target-language text was found in the target manifest. "
            "Check the target manifest path and field names."
        )

    stats = Counter()
    errors = []

    with hi_pairs.open("r", encoding="utf-8") as fin, \
         out_tmp.open("w", encoding="utf-8") as fout:

        for line_no, line in enumerate(fin, start=1):
            if not line.strip():
                continue

            hi_row = json.loads(line)
            stats["hi_pairs_seen"] += 1

            source = get_source(hi_row)
            hi_base_id = get_id(hi_row)
            hi_pair_id = clean_text(hi_row.get("sample_id", ""))
            hi_image = get_image(hi_row)
            hi_image_name = image_name(hi_image)
            hi_image_canonical = canonical_image_name(hi_image)

            candidates = target_by_source.get(source, [])
            target_row = None
            alignment_method = None

            if len(candidates) == 1:
                target_row = candidates[0]
                alignment_method = "unique_source"
                stats["matched_unique_source"] += 1

            elif len(candidates) > 1 and hi_image_name:
                exact_matches = [
                    candidate for candidate in candidates
                    if image_name(get_image(candidate)) == hi_image_name
                ]

                if len(exact_matches) == 1:
                    target_row = exact_matches[0]
                    alignment_method = "source_plus_exact_image"
                    stats["matched_source_plus_exact_image"] += 1

                elif hi_image_canonical:
                    canonical_matches = [
                        candidate for candidate in candidates
                        if canonical_image_name(get_image(candidate)) == hi_image_canonical
                    ]

                    if len(canonical_matches) == 1:
                        target_row = canonical_matches[0]
                        alignment_method = "source_plus_canonical_image"
                        stats["matched_source_plus_canonical_image"] += 1

            if target_row is None:
                stats["skip_unresolved"] += 1
                errors.append({
                    "line_no": line_no,
                    "reason": "unresolved_source_or_image_match",
                    "hi_pair_sample_id": hi_pair_id,
                    "hi_base_sample_id": hi_base_id,
                    "src_text": source,
                    "hi_image_path": hi_image,
                    "source_candidate_count": len(candidates),
                })
                continue

            target_base_id = get_id(target_row)
            target_image = get_image(target_row)
            target_text = get_target(target_row, lang_code)

            if not target_base_id or not target_image:
                stats["skip_target_missing_id_or_image"] += 1
                errors.append({
                    "line_no": line_no,
                    "reason": "target_missing_id_or_image",
                    "hi_pair_sample_id": hi_pair_id,
                    "target_base_sample_id": target_base_id,
                    "target_image_path": target_image,
                })
                continue

            if not target_text:
                stats["skip_target_missing_text"] += 1
                errors.append({
                    "line_no": line_no,
                    "reason": "target_missing_text",
                    "hi_pair_sample_id": hi_pair_id,
                    "target_base_sample_id": target_base_id,
                    "target_manifest_keys": sorted(target_row.keys()),
                })
                continue

            if (
                lang_code != "hi"
                and not args.allow_devanagari_target
                and DEVANAGARI_RE.search(target_text)
            ):
                stats["skip_non_hi_target_contains_devanagari"] += 1
                errors.append({
                    "line_no": line_no,
                    "reason": "non_hi_target_contains_devanagari",
                    "hi_pair_sample_id": hi_pair_id,
                    "target_base_sample_id": target_base_id,
                    "target_text": target_text,
                })
                continue

            hi_original_target = clean_text(
                hi_row.get("target_text")
                or hi_row.get("target_target_text")
                or hi_row.get("ref_text")
                or hi_row.get("tgt")
                or ""
            )

            suffix = claim_suffix(hi_pair_id, hi_base_id)
            target_pair_id = f"{target_base_id}{suffix}"

            out = dict(hi_row)

            # Hindi provenance: retained only for auditing.
            out["hi_pair_sample_id"] = hi_pair_id
            out["hi_base_sample_id"] = hi_base_id
            out["hi_image_path"] = hi_image
            out["hi_target_text"] = hi_original_target

            # Target-language identity and canonical image.
            out["sample_id"] = target_pair_id
            out["base_sample_id"] = target_base_id
            out["target_base_sample_id"] = target_base_id
            out["target_pair_sample_id"] = target_pair_id
            out["image_path"] = target_image
            out["target_image_path"] = target_image

            for key in ("image", "img_path", "image_file", "image_name", "filename"):
                if key in out:
                    out[key] = target_image

            # Critical repair: all training-label aliases are overwritten.
            out["target_text"] = target_text
            out["ref_text"] = target_text
            out["target"] = target_text
            out["tgt"] = target_text
            out["target_target_text"] = target_text
            out["pair_target_text"] = target_text

            out["target_lang_name"] = lang_name
            out["target_lang_code"] = lang_code
            out["alignment_method"] = alignment_method
            out["alignment_version"] = "v2_targetfixed"

            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            stats["aligned_pairs"] += 1

    write_jsonl(out_errors, errors)

    total = stats["hi_pairs_seen"]
    aligned = stats["aligned_pairs"]

    if aligned != total:
        raise RuntimeError(
            f"Alignment incomplete: aligned={aligned} / total={total}. "
            f"See {out_errors}. Invalid output remains at {out_tmp}"
        )

    os.replace(out_tmp, out_pairs)

    summary = {
        "hi_pairs": str(hi_pairs),
        "target_manifest": str(target_manifest),
        "out_pairs": str(out_pairs),
        "target_lang_name": lang_name,
        "target_lang_code": lang_code,
        "manifest_rows": manifest_rows,
        "manifest_target_nonempty": manifest_target_nonempty,
        "target_unique_sources": len(target_by_source),
        "matching_policy": (
            "unique English source; otherwise English source plus "
            "exact/canonical image filename"
        ),
        "label_policy": (
            "target_text/ref_text/tgt/target_target_text/pair_target_text "
            "are overwritten with target-manifest translation; Hindi text "
            "is retained only in hi_target_text."
        ),
        "stats": dict(stats),
    }

    out_summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n[DONE] {out_pairs}")


if __name__ == "__main__":
    main()
