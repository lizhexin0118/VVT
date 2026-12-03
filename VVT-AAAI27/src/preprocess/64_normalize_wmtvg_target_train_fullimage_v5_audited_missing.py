#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Normalize one target-language WMT Visual Genome training file.

Protocol:
- Model input is whole image only.
- bbox is retained solely as metadata for later cross-lingual pair alignment.
- No Hindi manifest, raw index, or Hindi source text is used here.
"""

import argparse
import gzip
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path


def clean_text(value):
    return re.sub(r"\s+", " ", str(value or "").strip())


def make_region_key(split_name, image_id, box):
    return "||".join([
        clean_text(split_name),
        clean_text(image_id),
        clean_text(box.get("x")),
        clean_text(box.get("y")),
        clean_text(box.get("width")),
        clean_text(box.get("height")),
    ])


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_image_index(image_root):
    image_index = defaultdict(list)

    for path in image_root.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue

        image_index[path.stem].append(path)

    return image_index


def resolve_image(
    image_id,
    preferred_image_dir,
    image_index,
):
    preferred = preferred_image_dir / f"{image_id}.jpg"

    if preferred.is_file():
        return preferred, "preferred_train_image_dir"

    candidates = image_index.get(str(image_id), [])

    if len(candidates) == 1:
        return candidates[0], "global_unique_image_id"

    if len(candidates) > 1:
        candidates = sorted(candidates, key=lambda x: str(x))
        return candidates[0], "global_duplicate_image_id"

    return None, "missing_image_id"


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--raw-file", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--preferred-image-dir", required=True)
    ap.add_argument("--out-dir", required=True)

    ap.add_argument("--target-lang-code", required=True)
    ap.add_argument("--target-lang-name", required=True)
    ap.add_argument("--split", default="train")

    ap.add_argument(
        "--max-missing-images",
        type=int,
        default=0,
        help=(
            "Maximum audited missing whole-image rows allowed. "
            "All omitted rows remain recorded in normalization_errors.jsonl."
        ),
    )

    args = ap.parse_args()

    if args.max_missing_images < 0:
        raise ValueError("--max-missing-images must be non-negative.")

    raw_file = Path(args.raw_file)
    image_root = Path(args.image_root)
    preferred_image_dir = Path(args.preferred_image_dir)
    out_dir = Path(args.out_dir)

    if not raw_file.is_file():
        raise FileNotFoundError(f"Missing raw file: {raw_file}")

    if not image_root.is_dir():
        raise FileNotFoundError(f"Missing image root: {image_root}")

    if not preferred_image_dir.is_dir():
        raise FileNotFoundError(
            f"Missing preferred image dir: {preferred_image_dir}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{args.split}.jsonl"
    tmp_path = out_dir / f"{args.split}.jsonl.tmp"
    error_path = out_dir / f"{args.split}.normalization_errors.jsonl"
    summary_path = out_dir / f"{args.split}.normalization_summary.json"

    image_index = build_image_index(image_root)

    print(
        f"[IMAGE_INDEX] unique_image_ids={len(image_index)}"
    )

    stats = Counter()
    errors = []
    region_counter = Counter()

    with gzip.open(
        raw_file,
        "rt",
        encoding="utf-8",
        errors="replace",
    ) as fin, tmp_path.open("w", encoding="utf-8") as fout:

        for physical_line_no, line in enumerate(fin, start=1):
            raw = line.rstrip("\n")

            if not raw.strip():
                continue

            raw_index = physical_line_no - 1
            stats["input_rows"] += 1

            fields = raw.split("\t")

            if len(fields) != 7:
                stats["invalid_field_count"] += 1

                if len(errors) < 500:
                    errors.append({
                        "line_no": physical_line_no,
                        "reason": "invalid_field_count",
                        "field_count": len(fields),
                        "raw": raw[:1000],
                    })

                continue

            image_id = clean_text(fields[0])

            box = {
                "x": clean_text(fields[1]),
                "y": clean_text(fields[2]),
                "width": clean_text(fields[3]),
                "height": clean_text(fields[4]),
            }

            src_text = clean_text(fields[5])
            target_text = clean_text(fields[6])

            if not image_id or not src_text or not target_text:
                stats["missing_required_field"] += 1

                if len(errors) < 500:
                    errors.append({
                        "line_no": physical_line_no,
                        "reason": "missing_image_source_or_target",
                        "image_id": image_id,
                        "src_text": src_text,
                        "target_text": target_text,
                    })

                continue

            image_path, image_resolution = resolve_image(
                image_id=image_id,
                preferred_image_dir=preferred_image_dir,
                image_index=image_index,
            )

            if image_path is None:
                stats["missing_whole_image"] += 1

                if len(errors) < 500:
                    errors.append({
                        "line_no": physical_line_no,
                        "reason": "missing_whole_image",
                        "image_id": image_id,
                        "expected_preferred_path": str(
                            preferred_image_dir / f"{image_id}.jpg"
                        ),
                    })

                continue

            sample_id = (
                f"wmtvg_{args.target_lang_code}_{args.split}_"
                f"{raw_index:06d}_img{image_id}"
            )

            region_key = make_region_key(
                args.split,
                image_id,
                box,
            )

            region_counter[region_key] += 1

            row = {
                "sample_id": sample_id,
                "base_sample_id": sample_id,

                "source_dataset": "wmt_visual_genome",
                "dataset_variant": (
                    f"{args.target_lang_code}_visual_genome"
                ),
                "split": args.split,

                "target_language": args.target_lang_code,
                "target_lang_name": args.target_lang_name,

                "src_text": src_text,
                "target_text": target_text,
                "ref_text": target_text,

                "image_id": image_id,
                "image_path": str(image_path),
                "image_resolution": image_resolution,

                "image_mode": "whole_image",
                "uses_local_crop": False,

                "raw_sample_index": raw_index,
                "raw_region_box": box,

                "crosslingual_region_key": region_key,
                "crosslingual_region_key_version": (
                    "wmtvg_v4_split_image_bbox"
                ),

                "raw_source_file": raw_file.name,
            }

            fout.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )

            stats["output_rows"] += 1
            stats[f"image_resolution::{image_resolution}"] += 1

    duplicate_region_keys = {
        key: count
        for key, count in region_counter.items()
        if count > 1
    }

    stats["unique_region_keys"] = len(region_counter)
    stats["duplicate_region_keys"] = len(duplicate_region_keys)
    stats["duplicate_region_instances"] = sum(
        count - 1
        for count in duplicate_region_keys.values()
    )

    write_jsonl(error_path, errors)

    omitted_rows = (
        stats["input_rows"] - stats["output_rows"]
    )

    success = (
        omitted_rows == stats["missing_whole_image"]
        and stats["missing_whole_image"] <= args.max_missing_images
        and stats["invalid_field_count"] == 0
        and stats["missing_required_field"] == 0
    )

    summary = {
        "raw_file": str(raw_file),
        "output": str(out_path),
        "target_lang_code": args.target_lang_code,
        "target_lang_name": args.target_lang_name,

        "image_protocol": "whole_image_only",
        "bbox_used_as_model_input": False,
        "max_missing_images_allowed": args.max_missing_images,
        "missing_whole_image_rows_excluded": (
            stats["missing_whole_image"]
        ),

        "crosslingual_region_key": (
            "split + image_id + bbox_x + bbox_y + bbox_width + bbox_height"
        ),
        "crosslingual_region_key_version": (
            "wmtvg_v4_split_image_bbox"
        ),

        "stats": dict(stats),
        "duplicate_region_key_examples": [
            {
                "region_key": key,
                "count": count,
            }
            for key, count in list(
                duplicate_region_keys.items()
            )[:20]
        ],
        "errors_preview_count": len(errors),
        "success": success,
    }

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if not success:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass

        print(json.dumps(summary, ensure_ascii=False, indent=2))
        raise RuntimeError(
            f"Normalization failed for {args.target_lang_code}. "
            f"See {error_path}"
        )

    os.replace(tmp_path, out_path)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[DONE] {out_path}")


if __name__ == "__main__":
    main()
