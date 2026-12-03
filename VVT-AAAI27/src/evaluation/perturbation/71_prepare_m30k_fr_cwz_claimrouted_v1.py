#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build Correct / Wrong / Zero Image manifests for Multi30K-FR.

Subset:
    Exact claim-routed subset from final Full VCVT correct-image predictions:
    num_claims > 0

Correct:
    source_i + original_image_i

Wrong:
    source_i + image_j, where j != i and image_j != image_i

Zero:
    source_i + a fixed 448x448 gray RGB image

The source text, reference text, sample ID, and all non-image fields are held fixed.
"""

import argparse
import copy
import json
import random
from pathlib import Path

from PIL import Image


ID_KEYS = [
    "sample_id",
    "id",
    "uid",
    "example_id",
    "index",
]

IMAGE_KEYS = [
    "image_path",
    "reused_backbone_image_path",
    "image",
    "img_path",
    "img",
    "image_file",
    "image_filename",
]


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--vcvt-correct-pred", required=True)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument(
        "--expected-source-rows",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--expected-claim-routed-rows",
        type=int,
        default=880,
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--blank-size", type=int, default=448)

    return parser.parse_args()


def normalize(value):
    return " ".join(str(value or "").strip().split())


def get_sample_id(row, fallback):
    for key in ID_KEYS:
        value = row.get(key)

        if value is not None and str(value).strip():
            return str(value).strip()

    return fallback


def get_image_path(row):
    for key in IMAGE_KEYS:
        value = row.get(key)

        if value is not None and str(value).strip():
            return str(value).strip()

    return ""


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


def as_int(value):
    try:
        return int(value or 0)
    except Exception:
        return 0


def set_image_path(row, image_path):
    # Ensure both common image keys point to the perturbation image.
    row["image_path"] = image_path
    row["reused_backbone_image_path"] = image_path

    # Preserve compatibility with manifests that use another image field.
    for key in IMAGE_KEYS:
        if key in row:
            row[key] = image_path


def build_derangement(image_paths, seed):
    n = len(image_paths)

    if n < 2:
        raise RuntimeError(
            "At least two claim-routed rows are required."
        )

    if len(set(image_paths)) < 2:
        raise RuntimeError(
            "Claim-routed subset has fewer than two distinct image paths."
        )

    rng = random.Random(seed)

    # First try shuffled permutations.
    for _ in range(5000):
        donor_indices = list(range(n))
        rng.shuffle(donor_indices)

        if all(
            image_paths[i] != image_paths[donor_indices[i]]
            for i in range(n)
        ):
            return donor_indices

    # Deterministic cyclic fallback.
    order = list(range(n))
    rng.shuffle(order)

    for shift in range(1, n):
        donors = [None] * n

        for pos, original_index in enumerate(order):
            donors[original_index] = order[
                (pos + shift) % n
            ]

        if all(
            image_paths[i] != image_paths[donors[i]]
            for i in range(n)
        ):
            return donors

    raise RuntimeError(
        "Unable to construct a valid wrong-image derangement."
    )


def main():
    args = parse_args()

    source_manifest = Path(args.source_manifest)
    vcvt_pred = Path(args.vcvt_correct_pred)
    output_dir = Path(args.output_dir)

    if not source_manifest.is_file():
        raise FileNotFoundError(
            f"Missing source manifest: {source_manifest}"
        )

    if not vcvt_pred.is_file():
        raise FileNotFoundError(
            f"Missing final VCVT prediction file: {vcvt_pred}"
        )

    source_rows = read_jsonl(source_manifest)
    pred_rows = read_jsonl(vcvt_pred)

    if len(source_rows) != args.expected_source_rows:
        raise RuntimeError(
            f"Expected source rows={args.expected_source_rows}, "
            f"got {len(source_rows)}."
        )

    if len(pred_rows) != args.expected_source_rows:
        raise RuntimeError(
            f"Expected VCVT prediction rows={args.expected_source_rows}, "
            f"got {len(pred_rows)}."
        )

    source_by_id = {}
    source_order = []

    for row_index, row in enumerate(source_rows, start=1):
        sample_id = get_sample_id(
            row,
            f"source_row_{row_index:06d}",
        )

        if sample_id in source_by_id:
            raise RuntimeError(
                f"Duplicate source sample_id: {sample_id}"
            )

        image_path = get_image_path(row)

        if not image_path:
            raise RuntimeError(
                f"Missing image path: sample_id={sample_id}"
            )

        if not Path(image_path).is_file():
            raise FileNotFoundError(
                f"Image does not exist: sample_id={sample_id}, "
                f"path={image_path}"
            )

        source_by_id[sample_id] = row
        source_order.append(sample_id)

    routed_ids = set()

    for row_index, row in enumerate(pred_rows, start=1):
        sample_id = get_sample_id(
            row,
            f"pred_row_{row_index:06d}",
        )

        if sample_id not in source_by_id:
            raise RuntimeError(
                "VCVT prediction sample_id cannot be found in source "
                f"manifest: {sample_id}"
            )

        if as_int(row.get("num_claims")) > 0:
            routed_ids.add(sample_id)

    if len(routed_ids) != args.expected_claim_routed_rows:
        raise RuntimeError(
            f"Expected claim-routed rows="
            f"{args.expected_claim_routed_rows}, "
            f"got {len(routed_ids)}."
        )

    selected = []

    for sample_id in source_order:
        if sample_id not in routed_ids:
            continue

        row = copy.deepcopy(source_by_id[sample_id])
        image_path = get_image_path(row)

        selected.append(
            {
                "sample_id": sample_id,
                "row": row,
                "original_image_path": image_path,
            }
        )

    if len(selected) != args.expected_claim_routed_rows:
        raise RuntimeError(
            "Selected claim-routed subset size mismatch: "
            f"{len(selected)}"
        )

    image_paths = [
        item["original_image_path"]
        for item in selected
    ]

    donor_indices = build_derangement(
        image_paths=image_paths,
        seed=args.seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    blank_image = (
        output_dir
        / f"blank_gray_{args.blank_size}x{args.blank_size}.png"
    )

    if not blank_image.is_file():
        Image.new(
            "RGB",
            (args.blank_size, args.blank_size),
            (127, 127, 127),
        ).save(blank_image)

    correct_rows = []
    wrong_rows = []
    zero_rows = []
    mapping_rows = []

    for index, item in enumerate(selected):
        sample_id = item["sample_id"]
        original_image = item["original_image_path"]

        donor = selected[donor_indices[index]]
        wrong_image = donor["original_image_path"]

        if wrong_image == original_image:
            raise RuntimeError(
                f"Wrong image collision: sample_id={sample_id}"
            )

        correct = copy.deepcopy(item["row"])
        set_image_path(correct, original_image)
        correct["sample_id"] = sample_id
        correct["cwz_condition"] = "correct"
        correct["cwz_original_image_path"] = original_image
        correct["cwz_seed"] = args.seed

        wrong = copy.deepcopy(item["row"])
        set_image_path(wrong, wrong_image)
        wrong["sample_id"] = sample_id
        wrong["cwz_condition"] = "wrong"
        wrong["cwz_original_image_path"] = original_image
        wrong["cwz_wrong_image_path"] = wrong_image
        wrong["cwz_wrong_donor_sample_id"] = donor["sample_id"]
        wrong["cwz_seed"] = args.seed

        zero = copy.deepcopy(item["row"])
        set_image_path(zero, str(blank_image))
        zero["sample_id"] = sample_id
        zero["cwz_condition"] = "zero"
        zero["cwz_original_image_path"] = original_image
        zero["cwz_zero_image_path"] = str(blank_image)
        zero["cwz_seed"] = args.seed

        correct_rows.append(correct)
        wrong_rows.append(wrong)
        zero_rows.append(zero)

        mapping_rows.append(
            {
                "sample_id": sample_id,
                "original_image_path": original_image,
                "wrong_image_path": wrong_image,
                "wrong_donor_sample_id": donor["sample_id"],
                "zero_image_path": str(blank_image),
                "seed": args.seed,
            }
        )

    correct_path = output_dir / "correct.jsonl"
    wrong_path = output_dir / "wrong.jsonl"
    zero_path = output_dir / "zero.jsonl"
    mapping_path = output_dir / "wrong_image_mapping.jsonl"

    write_jsonl(correct_path, correct_rows)
    write_jsonl(wrong_path, wrong_rows)
    write_jsonl(zero_path, zero_rows)
    write_jsonl(mapping_path, mapping_rows)

    audit = {
        "dataset": "Multi30K",
        "language": "fr",
        "source_manifest": str(source_manifest),
        "vcvt_correct_prediction_file": str(vcvt_pred),
        "source_rows": len(source_rows),
        "claim_routed_rows": len(selected),
        "selection_rule": "num_claims > 0",
        "correct_manifest": str(correct_path),
        "wrong_manifest": str(wrong_path),
        "zero_manifest": str(zero_path),
        "wrong_image_mapping": str(mapping_path),
        "blank_image": str(blank_image),
        "blank_size": args.blank_size,
        "seed": args.seed,
        "all_wrong_images_differ_from_original": True,
    }

    (output_dir / "manifest.audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        "[DONE]",
        json.dumps(audit, ensure_ascii=False, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
