#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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

IMAGE_PATH_KEYS = [
    "reused_backbone_image_path",
    "image_path",
    "image_local_path",
    "image_abs_path",
    "image_file",
    "img_path",
    "img",
]


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--native-input", required=True)
    ap.add_argument("--reference-final-pred", required=True)
    ap.add_argument("--existing-image-sft-correct", required=True)
    ap.add_argument("--output-dir", required=True)

    ap.add_argument("--expected-native-rows", type=int, default=1000)
    ap.add_argument("--expected-claim-routed-rows", type=int, default=880)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--blank-size", type=int, default=448)

    return ap.parse_args()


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


def get_sample_id(row, fallback):
    for key in ID_KEYS:
        value = row.get(key)

        if value is not None and str(value).strip():
            return str(value).strip()

    return fallback


def to_int(value):
    try:
        return int(value or 0)
    except Exception:
        return 0


def get_existing_image_path(row):
    for key in IMAGE_PATH_KEYS:
        value = row.get(key)

        if value is None:
            continue

        value = str(value).strip()

        if value and Path(value).is_file():
            return value, key

    raise RuntimeError(
        "Cannot resolve an existing image path from row keys: "
        + ", ".join(sorted(row.keys()))
    )


def set_image_path_fields(row, new_path):
    updated = []

    for key in IMAGE_PATH_KEYS:
        if key in row:
            row[key] = str(new_path)
            updated.append(key)

    if not updated:
        raise RuntimeError(
            "No known image path field exists in native VCVT row. "
            "Cannot safely rewrite image input."
        )

    return updated


def build_derangement(image_paths, seed):
    n = len(image_paths)

    if n < 2:
        raise RuntimeError("Need at least two rows.")

    if len(set(image_paths)) < 2:
        raise RuntimeError("Need at least two distinct image paths.")

    rng = random.Random(seed)

    for _ in range(10000):
        donor_indices = list(range(n))
        rng.shuffle(donor_indices)

        if all(
            image_paths[i] != image_paths[donor_indices[i]]
            for i in range(n)
        ):
            return donor_indices

    order = list(range(n))
    rng.shuffle(order)

    for shift in range(1, n):
        donor_indices = [None] * n

        for position, original_index in enumerate(order):
            donor_indices[original_index] = order[
                (position + shift) % n
            ]

        if all(
            image_paths[i] != image_paths[donor_indices[i]]
            for i in range(n)
        ):
            return donor_indices

    raise RuntimeError("Cannot construct wrong-image derangement.")


def claim_like_keys(row):
    keys = []

    for key in row.keys():
        key_lower = str(key).lower()

        if any(
            token in key_lower
            for token in [
                "claim",
                "view",
                "candidate",
                "visual",
                "evidence",
                "stanza",
            ]
        ):
            keys.append(key)

    return sorted(keys)


def main():
    args = parse_args()

    native_rows = read_jsonl(args.native_input)
    pred_rows = read_jsonl(args.reference_final_pred)
    old_image_sft_rows = read_jsonl(args.existing_image_sft_correct)

    if len(native_rows) != args.expected_native_rows:
        raise RuntimeError(
            f"Native input expected {args.expected_native_rows} rows, "
            f"got {len(native_rows)}"
        )

    if len(pred_rows) != args.expected_native_rows:
        raise RuntimeError(
            f"Reference final prediction expected "
            f"{args.expected_native_rows} rows, got {len(pred_rows)}"
        )

    native_by_id = {}
    native_order = []

    for index, row in enumerate(native_rows, start=1):
        sid = get_sample_id(row, f"native_{index:06d}")

        if sid in native_by_id:
            raise RuntimeError(f"Duplicate native sample_id: {sid}")

        get_existing_image_path(row)

        native_by_id[sid] = row
        native_order.append(sid)

    routed_ids = set()

    for index, row in enumerate(pred_rows, start=1):
        sid = get_sample_id(row, f"pred_{index:06d}")

        if to_int(row.get("num_claims")) > 0:
            routed_ids.add(sid)

    if len(routed_ids) != args.expected_claim_routed_rows:
        raise RuntimeError(
            f"Expected {args.expected_claim_routed_rows} routed rows, "
            f"got {len(routed_ids)}"
        )

    missing_native = sorted(
        sid for sid in routed_ids
        if sid not in native_by_id
    )

    if missing_native:
        raise RuntimeError(
            "Reference routed IDs absent from native input:\n"
            + "\n".join(missing_native[:20])
        )

    selected_ids = [
        sid for sid in native_order
        if sid in routed_ids
    ]

    if len(selected_ids) != args.expected_claim_routed_rows:
        raise RuntimeError(
            f"Selected native routed subset={len(selected_ids)}"
        )

    old_sft_ids = {
        get_sample_id(row, f"old_sft_{index:06d}")
        for index, row in enumerate(old_image_sft_rows, start=1)
    }

    if len(old_sft_ids) != args.expected_claim_routed_rows:
        raise RuntimeError(
            "Existing Image-text SFT correct manifest does not contain "
            f"{args.expected_claim_routed_rows} unique IDs."
        )

    if set(selected_ids) != old_sft_ids:
        only_native = sorted(set(selected_ids) - old_sft_ids)
        only_old = sorted(old_sft_ids - set(selected_ids))

        raise RuntimeError(
            "Native VCVT routed subset differs from existing Image-text SFT "
            "subset. Do not compare them.\n"
            f"Only native: {only_native[:10]}\n"
            f"Only image-sft: {only_old[:10]}"
        )

    items = []

    for sid in selected_ids:
        row = copy.deepcopy(native_by_id[sid])
        image_path, image_key = get_existing_image_path(row)

        items.append(
            {
                "sample_id": sid,
                "row": row,
                "original_image_path": image_path,
                "resolved_image_key": image_key,
            }
        )

    first_claim_keys = claim_like_keys(items[0]["row"])

    if not first_claim_keys:
        raise RuntimeError(
            "Native input unexpectedly has no claim/view/candidate-related "
            "fields. Refusing to construct an invalid VCVT CWZ manifest."
        )

    image_paths = [
        item["original_image_path"]
        for item in items
    ]

    donor_indices = build_derangement(
        image_paths,
        args.seed,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    blank_path = output_dir / f"blank_gray_{args.blank_size}x{args.blank_size}.png"

    if not blank_path.is_file():
        Image.new(
            "RGB",
            (args.blank_size, args.blank_size),
            (127, 127, 127),
        ).save(blank_path)

    correct_rows = []
    wrong_rows = []
    zero_rows = []
    mapping_rows = []

    updated_field_sets = set()

    for index, item in enumerate(items):
        sid = item["sample_id"]
        original_image = item["original_image_path"]

        donor = items[donor_indices[index]]
        wrong_image = donor["original_image_path"]

        if wrong_image == original_image:
            raise RuntimeError(
                f"Wrong image collision: sample_id={sid}"
            )

        correct = copy.deepcopy(item["row"])
        updated_field_sets.add(
            tuple(set_image_path_fields(correct, original_image))
        )
        correct["cwz_condition"] = "correct"
        correct["cwz_original_image_path"] = original_image
        correct["cwz_seed"] = args.seed

        wrong = copy.deepcopy(item["row"])
        updated_field_sets.add(
            tuple(set_image_path_fields(wrong, wrong_image))
        )
        wrong["cwz_condition"] = "wrong"
        wrong["cwz_original_image_path"] = original_image
        wrong["cwz_wrong_image_path"] = wrong_image
        wrong["cwz_wrong_donor_sample_id"] = donor["sample_id"]
        wrong["cwz_seed"] = args.seed

        zero = copy.deepcopy(item["row"])
        updated_field_sets.add(
            tuple(set_image_path_fields(zero, blank_path))
        )
        zero["cwz_condition"] = "zero"
        zero["cwz_original_image_path"] = original_image
        zero["cwz_zero_image_path"] = str(blank_path)
        zero["cwz_seed"] = args.seed

        correct_rows.append(correct)
        wrong_rows.append(wrong)
        zero_rows.append(zero)

        mapping_rows.append(
            {
                "sample_id": sid,
                "original_image_path": original_image,
                "wrong_image_path": wrong_image,
                "wrong_donor_sample_id": donor["sample_id"],
                "zero_image_path": str(blank_path),
                "resolved_native_image_key": item["resolved_image_key"],
                "seed": args.seed,
            }
        )

    write_jsonl(output_dir / "correct.jsonl", correct_rows)
    write_jsonl(output_dir / "wrong.jsonl", wrong_rows)
    write_jsonl(output_dir / "zero.jsonl", zero_rows)
    write_jsonl(
        output_dir / "wrong_image_mapping.jsonl",
        mapping_rows,
    )

    audit = {
        "dataset": "Multi30K",
        "language": "fr",
        "native_input": str(args.native_input),
        "reference_final_prediction": str(args.reference_final_pred),
        "existing_image_sft_correct": str(
            args.existing_image_sft_correct
        ),
        "selection_rule": "reference_final_pred.num_claims > 0",
        "native_rows": len(native_rows),
        "claim_routed_rows": len(selected_ids),
        "seed": args.seed,
        "claim_like_fields_on_native_rows": first_claim_keys,
        "image_path_fields_rewritten": [
            list(fields)
            for fields in sorted(updated_field_sets)
        ],
        "blank_image": str(blank_path),
        "correct_manifest": str(output_dir / "correct.jsonl"),
        "wrong_manifest": str(output_dir / "wrong.jsonl"),
        "zero_manifest": str(output_dir / "zero.jsonl"),
        "all_wrong_images_differ_from_original": True,
        "image_sft_subset_exactly_matches_native_vcvt_subset": True,
    }

    (output_dir / "manifest.audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("[DONE]")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
