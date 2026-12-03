#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Prepare Correct / Wrong / Zero Image perturbation manifests.

Protocol:
- Select the exact claim-routed subset from an existing Full VCVT
  correct-image prediction file.
- Keep source, reference, claim-related metadata, and sample ID unchanged.
- Correct: original paired image.
- Wrong: deterministic derangement of image paths.
- Zero: one fixed blank RGB image.

This script does NOT run translation. It only creates aligned manifests.
"""

import argparse
import copy
import json
import random
from pathlib import Path

from PIL import Image


IMAGE_KEYS = [
    "reused_backbone_image_path",
    "image_path",
    "image",
    "img_path",
    "img",
    "image_file",
]

ID_KEYS = [
    "sample_id",
    "base_sample_id",
    "id",
    "uid",
    "example_id",
    "_sample_id",
]

ROUTE_BOOL_KEYS = [
    "claim_routed",
    "has_claim",
    "has_visual_claim",
    "is_claim_routed",
    "routed_to_claim",
]

ROUTE_TEXT_KEYS = [
    "route",
    "route_type",
    "routing",
    "routing_type",
    "translation_route",
    "inference_route",
    "branch",
    "decision_route",
]

CLAIM_KEYS = [
    "visual_claims",
    "claims",
    "candidate_claims",
    "selected_claim",
    "claim",
    "claim_text",
    "positive_claim",
    "supported_claim",
]


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--route-predictions", required=True)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument(
        "--expected-routed-rows",
        type=int,
        default=0,
        help="Optional strict expected subset size; 0 disables strict count.",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--blank-size", type=int, default=448)

    return parser.parse_args()


def norm(value):
    return " ".join(str(value or "").strip().split())


def first_value(row, keys):
    for key in keys:
        value = row.get(key)

        if value is not None and str(value).strip():
            return value

    return None


def get_sample_id(row, fallback=""):
    value = first_value(row, ID_KEYS)
    return norm(value) or fallback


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
                    f"Invalid JSONL at {path}:{line_no}: {exc}"
                ) from exc

            if not isinstance(row, dict):
                raise RuntimeError(
                    f"Expected JSON object at {path}:{line_no}"
                )

            rows.append(row)

    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def as_bool(value):
    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        return bool(value)

    text = norm(value).lower()

    if text in {"true", "1", "yes", "y"}:
        return True

    if text in {"false", "0", "no", "n"}:
        return False

    return None


def route_value_from_container(container):
    if not isinstance(container, dict):
        return None

    for key in ROUTE_BOOL_KEYS:
        if key in container:
            parsed = as_bool(container.get(key))

            if parsed is not None:
                return parsed

    for key in ROUTE_TEXT_KEYS:
        if key not in container:
            continue

        value = norm(container.get(key)).lower()
        value = value.replace("-", "_").replace(" ", "_")

        if not value:
            continue

        text_route_terms = {
            "text",
            "text_route",
            "text_only",
            "no_claim",
            "none",
            "no_visual_claim",
        }

        claim_route_terms = {
            "claim",
            "claim_routed",
            "claim_route",
            "evidence",
            "evidence_conditioned",
            "verification_fallback",
            "fallback",
            "visual_claim",
        }

        if value in text_route_terms:
            return False

        if value in claim_route_terms:
            return True

        if "text_route" in value or "no_claim" in value:
            return False

        if (
            "claim" in value
            or "evidence" in value
            or "verification" in value
            or "fallback" in value
        ):
            return True

    return None


def is_claim_routed(row):
    containers = [
        row,
        row.get("routing"),
        row.get("route_info"),
        row.get("diagnostics"),
        row.get("metadata"),
    ]

    for container in containers:
        decision = route_value_from_container(container)

        if decision is not None:
            return decision

    for key in CLAIM_KEYS:
        value = row.get(key)

        if isinstance(value, list) and len(value) > 0:
            return True

        if isinstance(value, dict) and len(value) > 0:
            return True

        if isinstance(value, str) and value.strip():
            return True

    raise RuntimeError(
        "Cannot infer claim-routed status for a prediction row. "
        "Expected a route field or claim field. "
        f"Available keys: {sorted(row.keys())}"
    )


def build_image_derangement(rows, seed):
    n = len(rows)

    if n < 2:
        raise RuntimeError(
            "Need at least two claim-routed samples to construct Wrong Image."
        )

    image_paths = [item["original_image_path"] for item in rows]

    if len(set(image_paths)) < 2:
        raise RuntimeError(
            "Claim-routed subset has fewer than two distinct image paths."
        )

    rng = random.Random(seed)

    for _ in range(10000):
        donors = list(range(n))
        rng.shuffle(donors)

        valid = all(
            image_paths[i] != image_paths[donors[i]]
            for i in range(n)
        )

        if valid:
            return donors

    order = list(range(n))
    rng.shuffle(order)

    for shift in range(1, n):
        donors = [None] * n

        for position, source_index in enumerate(order):
            donor_index = order[(position + shift) % n]
            donors[source_index] = donor_index

        valid = all(
            image_paths[i] != image_paths[donors[i]]
            for i in range(n)
        )

        if valid:
            return donors

    raise RuntimeError(
        "Unable to build a wrong-image derangement with different image paths."
    )


def set_all_image_fields(row, image_path):
    row["image_path"] = image_path
    row["reused_backbone_image_path"] = image_path

    for key in IMAGE_KEYS:
        if key in row:
            row[key] = image_path


def main():
    args = parse_args()

    source_manifest = Path(args.source_manifest)
    route_predictions = Path(args.route_predictions)
    output_dir = Path(args.output_dir)

    if not source_manifest.is_file():
        raise FileNotFoundError(
            f"Missing source manifest: {source_manifest}"
        )

    if not route_predictions.is_file():
        raise FileNotFoundError(
            f"Missing Full VCVT route predictions: {route_predictions}"
        )

    source_rows = read_jsonl(source_manifest)
    route_rows = read_jsonl(route_predictions)

    source_by_id = {}

    for index, row in enumerate(source_rows, start=1):
        sample_id = get_sample_id(row, f"source_row_{index:06d}")

        if sample_id in source_by_id:
            raise RuntimeError(
                f"Duplicate sample_id in source manifest: {sample_id}"
            )

        image_path = get_image_path(row)

        if not image_path:
            raise RuntimeError(
                f"Missing image path in source manifest: sample_id={sample_id}"
            )

        if not Path(image_path).is_file():
            raise FileNotFoundError(
                f"Image does not exist for sample_id={sample_id}: {image_path}"
            )

        source_by_id[sample_id] = row

    routed_ids = []

    for index, row in enumerate(route_rows, start=1):
        sample_id = get_sample_id(row, f"route_row_{index:06d}")

        if sample_id not in source_by_id:
            continue

        if is_claim_routed(row):
            routed_ids.append(sample_id)

    routed_ids = list(dict.fromkeys(routed_ids))

    if not routed_ids:
        raise RuntimeError(
            "No claim-routed samples were selected. "
            "Check route prediction schema and route file."
        )

    if args.expected_routed_rows > 0:
        if len(routed_ids) != args.expected_routed_rows:
            raise RuntimeError(
                f"Expected {args.expected_routed_rows} claim-routed rows, "
                f"got {len(routed_ids)}."
            )

    selected = []

    for sample_id in routed_ids:
        original_row = copy.deepcopy(source_by_id[sample_id])
        original_image_path = get_image_path(original_row)

        selected.append(
            {
                "sample_id": sample_id,
                "row": original_row,
                "original_image_path": original_image_path,
            }
        )

    donors = build_image_derangement(selected, args.seed)

    output_dir.mkdir(parents=True, exist_ok=True)

    blank_path = output_dir / f"blank_gray_{args.blank_size}.png"

    if not blank_path.is_file():
        blank = Image.new(
            "RGB",
            (args.blank_size, args.blank_size),
            (127, 127, 127),
        )
        blank.save(blank_path)

    correct_rows = []
    wrong_rows = []
    zero_rows = []
    mapping_rows = []

    for index, item in enumerate(selected):
        sample_id = item["sample_id"]
        source_row = item["row"]
        original_image = item["original_image_path"]

        donor = selected[donors[index]]
        wrong_image = donor["original_image_path"]

        correct = copy.deepcopy(source_row)
        set_all_image_fields(correct, original_image)
        correct["sample_id"] = sample_id
        correct["cwz_condition"] = "correct"
        correct["cwz_original_image_path"] = original_image
        correct["cwz_seed"] = args.seed

        wrong = copy.deepcopy(source_row)
        set_all_image_fields(wrong, wrong_image)
        wrong["sample_id"] = sample_id
        wrong["cwz_condition"] = "wrong"
        wrong["cwz_original_image_path"] = original_image
        wrong["cwz_wrong_image_path"] = wrong_image
        wrong["cwz_wrong_donor_sample_id"] = donor["sample_id"]
        wrong["cwz_seed"] = args.seed

        zero = copy.deepcopy(source_row)
        set_all_image_fields(zero, str(blank_path))
        zero["sample_id"] = sample_id
        zero["cwz_condition"] = "zero"
        zero["cwz_original_image_path"] = original_image
        zero["cwz_zero_image_path"] = str(blank_path)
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
                "zero_image_path": str(blank_path),
                "seed": args.seed,
            }
        )

    for item in mapping_rows:
        if item["original_image_path"] == item["wrong_image_path"]:
            raise RuntimeError(
                f"Invalid wrong-image mapping: {item['sample_id']}"
            )

    write_jsonl(output_dir / "correct.jsonl", correct_rows)
    write_jsonl(output_dir / "wrong.jsonl", wrong_rows)
    write_jsonl(output_dir / "zero.jsonl", zero_rows)
    write_jsonl(output_dir / "wrong_image_mapping.jsonl", mapping_rows)

    audit = {
        "source_manifest": str(source_manifest),
        "route_predictions": str(route_predictions),
        "selected_claim_routed_rows": len(selected),
        "expected_claim_routed_rows": args.expected_routed_rows,
        "seed": args.seed,
        "blank_image": str(blank_path),
        "blank_size": args.blank_size,
        "correct_manifest": str(output_dir / "correct.jsonl"),
        "wrong_manifest": str(output_dir / "wrong.jsonl"),
        "zero_manifest": str(output_dir / "zero.jsonl"),
        "wrong_mapping": str(output_dir / "wrong_image_mapping.jsonl"),
        "all_wrong_images_differ_from_original": True,
    }

    (output_dir / "manifest.audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        "[DONE]",
        json.dumps(audit, ensure_ascii=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
