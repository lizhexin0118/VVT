#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import hashlib
import json
import os
from pathlib import Path

from PIL import Image, ImageOps


EXPECTED_ROWS = 674
CONDITIONS = ("correct", "wrong", "zero")


def die(message: str):
    raise RuntimeError(message)


def read_jsonl(path: Path):
    if not path.is_file():
        die(f"Missing input file: {path}")

    rows = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            obj = json.loads(line)

            if not isinstance(obj, dict):
                die(f"Non-dict row: {path} line={line_no}")

            for key in ("sample_id", "src_text", "target_text", "image_path"):
                value = obj.get(key)

                if not isinstance(value, str) or not value.strip():
                    die(
                        f"Invalid {key} in {path} line={line_no}: "
                        f"{value!r}"
                    )

            rows.append(obj)

    if len(rows) != EXPECTED_ROWS:
        die(
            f"Unexpected row count: {path}; "
            f"expected={EXPECTED_ROWS}, got={len(rows)}"
        )

    sample_ids = [row["sample_id"] for row in rows]

    if len(set(sample_ids)) != len(sample_ids):
        die(f"Duplicate sample_id found in {path}")

    return rows


def check_pair(reference_rows, candidate_rows, label: str):
    if len(reference_rows) != len(candidate_rows):
        die(
            f"{label}: count mismatch "
            f"{len(reference_rows)} != {len(candidate_rows)}"
        )

    for index, (left, right) in enumerate(
        zip(reference_rows, candidate_rows),
        start=1,
    ):
        for key in ("sample_id", "src_text", "target_text"):
            if left[key] != right[key]:
                die(
                    f"{label}: mismatch at row={index}, field={key}; "
                    f"left={left[key]!r}; right={right[key]!r}"
                )


def resize_to_cache(
    input_path: Path,
    image_root: Path,
    max_long_edge: int,
):
    if not input_path.is_file():
        die(f"Image does not exist: {input_path}")

    key = hashlib.sha1(
        str(input_path.resolve()).encode("utf-8")
    ).hexdigest()

    output_path = image_root / f"{key}.jpg"

    if output_path.is_file() and output_path.stat().st_size > 0:
        return output_path

    tmp_path = output_path.with_suffix(".tmp.jpg")

    try:
        with Image.open(input_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")

            width, height = image.size
            long_edge = max(width, height)

            if long_edge > max_long_edge:
                scale = max_long_edge / float(long_edge)

                new_width = max(1, round(width * scale))
                new_height = max(1, round(height * scale))

                image = image.resize(
                    (new_width, new_height),
                    Image.Resampling.LANCZOS,
                )

            image.save(
                tmp_path,
                format="JPEG",
                quality=95,
                optimize=True,
            )

        os.replace(tmp_path, output_path)

    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink()

        raise RuntimeError(
            f"Image conversion failed: {input_path}; {type(exc).__name__}: {exc}"
        ) from exc

    return output_path


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--vcvt-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--max-long-edge", type=int, default=448)

    args = parser.parse_args()

    vcvt_root = Path(args.vcvt_root).resolve()
    output_root = Path(args.output_root).resolve()

    input_root = output_root / "inputs"
    image_root = output_root / "images"

    input_root.mkdir(parents=True, exist_ok=True)
    image_root.mkdir(parents=True, exist_ok=True)

    loaded = {}

    for condition in CONDITIONS:
        path = vcvt_root / condition / "pred.jsonl"

        loaded[condition] = read_jsonl(path)

        print(
            f"[LOAD] condition={condition} "
            f"rows={len(loaded[condition])} "
            f"path={path}",
            flush=True,
        )

    check_pair(
        loaded["correct"],
        loaded["wrong"],
        "correct vs wrong",
    )

    check_pair(
        loaded["correct"],
        loaded["zero"],
        "correct vs zero",
    )

    print(
        "[PAIR_OK] Correct/Wrong/Zero have identical "
        "sample_id/src_text/target_text order",
        flush=True,
    )

    summary = {
        "expected_rows": EXPECTED_ROWS,
        "max_long_edge": args.max_long_edge,
        "conditions": {},
    }

    for condition in CONDITIONS:
        output_rows = []
        cached_paths = set()

        for index, source_row in enumerate(
            loaded[condition],
            start=1,
        ):
            original_image = Path(
                source_row["image_path"]
            ).expanduser()

            cached_image = resize_to_cache(
                input_path=original_image,
                image_root=image_root,
                max_long_edge=args.max_long_edge,
            )

            cached_paths.add(str(cached_image))

            output_rows.append(
                {
                    "sample_id": source_row["sample_id"],
                    "src_text": source_row["src_text"],
                    "source_text": source_row["src_text"],
                    "target_text": source_row["target_text"],
                    "ref_text": source_row.get(
                        "ref_text",
                        source_row["target_text"],
                    ),
                    "image_path": str(cached_image),
                    "target_lang_name": "Hindi",
                    "target_lang_code": "hi",
                    "source_dataset": "M3-AmbigCaps",
                    "split": "nativeclaim_cwz",
                    "condition": condition,
                    "raw_image_path": str(original_image),
                }
            )

            if index % 100 == 0 or index == EXPECTED_ROWS:
                print(
                    f"[PREP] condition={condition} "
                    f"processed={index}/{EXPECTED_ROWS}",
                    flush=True,
                )

        manifest_path = (
            input_root
            / f"m3_hi_nativeclaim_{condition}_image_direct.jsonl"
        )

        write_jsonl(manifest_path, output_rows)

        summary["conditions"][condition] = {
            "rows": len(output_rows),
            "manifest": str(manifest_path),
            "unique_cached_images": len(cached_paths),
        }

        print(
            f"[DONE] condition={condition} "
            f"manifest={manifest_path} "
            f"rows={len(output_rows)} "
            f"unique_cached_images={len(cached_paths)}",
            flush=True,
        )

    audit_path = output_root / "prepare_audit.json"

    audit_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[AUDIT] {audit_path}", flush=True)
    print("[ALL_DONE] M3-HI Image Direct-SFT C/W/Z inputs prepared", flush=True)


if __name__ == "__main__":
    main()
