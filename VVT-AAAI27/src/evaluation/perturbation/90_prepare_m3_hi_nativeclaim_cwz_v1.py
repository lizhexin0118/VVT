#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import copy
import json
import random
from pathlib import Path

from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--native-input", required=True)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument("--expected-native-rows", type=int, default=1000)
    parser.add_argument("--expected-claim-routed-rows", type=int, default=674)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--blank-size", type=int, default=448)

    return parser.parse_args()


def read_jsonl(path):
    rows = []

    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSONL: {path}:{line_no}: {exc}"
                ) from exc

            if not isinstance(row, dict):
                raise RuntimeError(
                    f"Expected JSON object: {path}:{line_no}"
                )

            rows.append(row)

    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def to_int(value):
    try:
        return int(value or 0)
    except Exception:
        return 0


def get_sample_id(row, fallback):
    for key in ["sample_id", "id", "uid", "example_id", "index"]:
        value = row.get(key)

        if value is not None and str(value).strip():
            return str(value).strip()

    return fallback


def build_derangement(image_paths, seed):
    n = len(image_paths)

    if n < 2:
        raise RuntimeError("Need at least 2 rows to construct Wrong Image.")

    if len(set(image_paths)) < 2:
        raise RuntimeError("Need at least 2 unique images to construct Wrong Image.")

    rng = random.Random(seed)

    for _ in range(10000):
        donors = list(range(n))
        rng.shuffle(donors)

        if all(
            image_paths[i] != image_paths[donors[i]]
            for i in range(n)
        ):
            return donors

    raise RuntimeError(
        "Cannot construct a valid wrong-image derangement after 10000 attempts."
    )


def main():
    args = parse_args()

    native_rows = read_jsonl(args.native_input)

    if len(native_rows) != args.expected_native_rows:
        raise RuntimeError(
            f"Expected native rows={args.expected_native_rows}, "
            f"got {len(native_rows)}"
        )

    selected = []

    for index, row in enumerate(native_rows, start=1):
        num_claims = to_int(row.get("num_claims"))
        claim_mode = str(row.get("claim_mode", "")).strip()

        if num_claims <= 0:
            continue

        if claim_mode != "has_visual_claim":
            raise RuntimeError(
                f"Row {index} has num_claims={num_claims} but "
                f"claim_mode={claim_mode!r}"
            )

        claims = row.get("claims")

        if not isinstance(claims, list) or not claims:
            raise RuntimeError(
                f"Row {index} has visual claim mode but empty claims."
            )

        image_path = row.get("image_path")

        if not isinstance(image_path, str) or not image_path.strip():
            raise RuntimeError(
                f"Row {index} has visual claims but no usable image_path."
            )

        image_path = image_path.strip()

        if not Path(image_path).is_file():
            raise RuntimeError(
                f"Row {index} image does not exist: {image_path}"
            )

        selected.append(
            {
                "sample_id": get_sample_id(row, f"row_{index:06d}"),
                "row": copy.deepcopy(row),
                "original_image_path": image_path,
            }
        )

    if len(selected) != args.expected_claim_routed_rows:
        raise RuntimeError(
            f"Expected claim-routed rows={args.expected_claim_routed_rows}, "
            f"got {len(selected)}"
        )

    sample_ids = [item["sample_id"] for item in selected]

    if len(set(sample_ids)) != len(sample_ids):
        raise RuntimeError("Duplicate sample_id in selected claim-routed subset.")

    image_paths = [item["original_image_path"] for item in selected]

    donor_indices = build_derangement(
        image_paths=image_paths,
        seed=args.seed,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    blank_path = (
        output_dir
        / f"blank_gray_{args.blank_size}x{args.blank_size}.png"
    )

    if not blank_path.is_file():
        Image.new(
            "RGB",
            (args.blank_size, args.blank_size),
            (127, 127, 127),
        ).save(blank_path)

    correct_rows = []
    wrong_rows = []
    zero_rows = []
    wrong_mapping = []

    for index, item in enumerate(selected):
        sample_id = item["sample_id"]
        original_image = item["original_image_path"]

        donor = selected[donor_indices[index]]
        wrong_image = donor["original_image_path"]

        if wrong_image == original_image:
            raise RuntimeError(
                f"Wrong-image collision for sample_id={sample_id}"
            )

        correct = copy.deepcopy(item["row"])
        correct["image_path"] = original_image
        correct["cwz_condition"] = "correct"
        correct["cwz_original_image_path"] = original_image
        correct["cwz_seed"] = args.seed

        wrong = copy.deepcopy(item["row"])
        wrong["image_path"] = wrong_image
        wrong["cwz_condition"] = "wrong"
        wrong["cwz_original_image_path"] = original_image
        wrong["cwz_wrong_image_path"] = wrong_image
        wrong["cwz_wrong_donor_sample_id"] = donor["sample_id"]
        wrong["cwz_seed"] = args.seed

        zero = copy.deepcopy(item["row"])
        zero["image_path"] = str(blank_path)
        zero["cwz_condition"] = "zero"
        zero["cwz_original_image_path"] = original_image
        zero["cwz_zero_image_path"] = str(blank_path)
        zero["cwz_seed"] = args.seed

        correct_rows.append(correct)
        wrong_rows.append(wrong)
        zero_rows.append(zero)

        wrong_mapping.append(
            {
                "sample_id": sample_id,
                "original_image_path": original_image,
                "wrong_image_path": wrong_image,
                "wrong_donor_sample_id": donor["sample_id"],
                "zero_image_path": str(blank_path),
                "seed": args.seed,
            }
        )

    write_jsonl(output_dir / "correct.jsonl", correct_rows)
    write_jsonl(output_dir / "wrong.jsonl", wrong_rows)
    write_jsonl(output_dir / "zero.jsonl", zero_rows)
    write_jsonl(
        output_dir / "wrong_image_mapping.jsonl",
        wrong_mapping,
    )

    audit = {
        "dataset": "M3-AmbigCaps",
        "language": "hi",
        "native_input": str(args.native_input),
        "selection_rule": "native_input.num_claims > 0",
        "native_rows": len(native_rows),
        "claim_routed_rows": len(selected),
        "seed": args.seed,
        "blank_image": str(blank_path),
        "correct_manifest": str(output_dir / "correct.jsonl"),
        "wrong_manifest": str(output_dir / "wrong.jsonl"),
        "zero_manifest": str(output_dir / "zero.jsonl"),
        "all_wrong_images_differ_from_original": True,
        "native_claim_fields_preserved": [
            "claim_mode",
            "claims",
            "num_claims",
            "view_id",
            "view_type",
        ],
        "image_field_rewritten": "image_path",
    }

    (output_dir / "manifest.audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("[DONE]")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
