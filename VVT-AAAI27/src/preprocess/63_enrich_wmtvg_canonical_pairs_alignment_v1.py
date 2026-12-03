#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def norm_text(value):
    return " ".join(str(value or "").casefold().split())


def clean(value):
    return " ".join(str(value or "").split())


def make_alignment_key(row):
    box = row.get("raw_region_box") or {}

    split_name = clean(row.get("split"))
    image_id = clean(row.get("image_id"))

    x = clean(box.get("x"))
    y = clean(box.get("y"))
    width = clean(box.get("width"))
    height = clean(box.get("height"))

    src = norm_text(row.get("src_text"))

    return "||".join([
        split_name,
        image_id,
        x,
        y,
        width,
        height,
        src,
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


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--pairs", required=True)
    ap.add_argument("--canonical-manifest", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--summary-output", required=True)
    ap.add_argument("--error-output", required=True)

    args = ap.parse_args()

    manifest_path = Path(args.canonical_manifest)
    pair_path = Path(args.pairs)
    out_path = Path(args.output)
    summary_path = Path(args.summary_output)
    error_path = Path(args.error_output)

    manifest_by_id = {}

    for row in read_jsonl(manifest_path):
        sid = clean(row.get("sample_id"))

        if not sid:
            continue

        if not row.get("image_id"):
            raise RuntimeError(
                f"Manifest sample has no image_id: {sid}"
            )

        if not row.get("raw_region_box"):
            raise RuntimeError(
                f"Manifest sample has no raw_region_box: {sid}"
            )

        manifest_by_id[sid] = row

    stats = Counter()
    errors = []

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as fout:
        for pair_idx, pair in enumerate(read_jsonl(pair_path), start=1):
            stats["pairs_seen"] += 1

            base_id = clean(pair.get("base_sample_id"))

            if not base_id:
                errors.append({
                    "pair_index": pair_idx,
                    "reason": "missing_base_sample_id",
                    "sample_id": pair.get("sample_id"),
                })
                continue

            canonical = manifest_by_id.get(base_id)

            if canonical is None:
                errors.append({
                    "pair_index": pair_idx,
                    "reason": "base_sample_id_not_found_in_manifest",
                    "base_sample_id": base_id,
                    "sample_id": pair.get("sample_id"),
                })
                continue

            pair_src = norm_text(pair.get("src_text"))
            canonical_src = norm_text(canonical.get("src_text"))

            if pair_src != canonical_src:
                errors.append({
                    "pair_index": pair_idx,
                    "reason": "source_mismatch",
                    "base_sample_id": base_id,
                    "pair_src_text": pair.get("src_text"),
                    "canonical_src_text": canonical.get("src_text"),
                })
                continue

            pair_target = clean(pair.get("target_text"))
            canonical_target = clean(canonical.get("target_text"))

            if pair_target != canonical_target:
                errors.append({
                    "pair_index": pair_idx,
                    "reason": "target_mismatch",
                    "base_sample_id": base_id,
                    "pair_target_text": pair.get("target_text"),
                    "canonical_target_text": canonical.get("target_text"),
                })
                continue

            pair_image = clean(pair.get("image_path"))
            canonical_image = clean(canonical.get("image_path"))

            if pair_image != canonical_image:
                errors.append({
                    "pair_index": pair_idx,
                    "reason": "image_path_mismatch",
                    "base_sample_id": base_id,
                    "pair_image_path": pair.get("image_path"),
                    "canonical_image_path": canonical.get("image_path"),
                })
                continue

            out = dict(pair)

            out["canonical_sample_id"] = base_id
            out["canonical_base_sample_id"] = base_id
            out["canonical_split"] = canonical.get("split")
            out["canonical_image_id"] = str(canonical.get("image_id"))
            out["canonical_raw_region_box"] = canonical.get(
                "raw_region_box"
            )
            out["canonical_raw_sample_index"] = canonical.get(
                "raw_sample_index"
            )
            out["canonical_src_text"] = canonical.get("src_text")
            out["canonical_target_text"] = canonical.get(
                "target_text"
            )
            out["canonical_image_path"] = canonical.get(
                "image_path"
            )

            out["crosslingual_alignment_key"] = make_alignment_key(
                canonical
            )

            out["crosslingual_alignment_key_version"] = (
                "wmtvg_v1_split_image_bbox_source"
            )

            fout.write(
                json.dumps(out, ensure_ascii=False) + "\n"
            )

            stats["pairs_written"] += 1

    write_jsonl(error_path, errors)

    summary = {
        "canonical_manifest": str(manifest_path),
        "input_pairs": str(pair_path),
        "output_pairs": str(out_path),
        "alignment_key": (
            "split + image_id + bbox_x + bbox_y + bbox_width + "
            "bbox_height + normalized_english_source"
        ),
        "alignment_key_version": (
            "wmtvg_v1_split_image_bbox_source"
        ),
        "stats": dict(stats),
        "errors": len(errors),
    }

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if errors:
        raise RuntimeError(
            f"Pair enrichment failed: {len(errors)} inconsistent rows. "
            f"See {error_path}"
        )


if __name__ == "__main__":
    main()
