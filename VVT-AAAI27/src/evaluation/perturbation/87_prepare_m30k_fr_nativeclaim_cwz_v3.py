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

ANCHOR_IMAGE_KEYS = [
    "image_path",
    "reused_backbone_image_path",
    "image_local_path",
    "image_abs_path",
    "image_file",
    "img_path",
    "img",
]


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--native-input", required=True)
    parser.add_argument("--reference-final-pred", required=True)
    parser.add_argument("--image-anchor-manifest", required=True)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument("--expected-native-rows", type=int, default=1000)
    parser.add_argument("--expected-claim-routed-rows", type=int, default=880)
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


def get_existing_anchor_image_path(row):
    for key in ANCHOR_IMAGE_KEYS:
        value = row.get(key)

        if value is None:
            continue

        path = str(value).strip()

        if path and Path(path).is_file():
            return path, key

    raise RuntimeError(
        "Cannot resolve physical image path from anchor row keys: "
        + ", ".join(sorted(row.keys()))
    )


def rewrite_native_image_path(row, new_path):
    """
    Native VCVT evaluator uses image_path.
    Keep all original claim/view fields unchanged and rewrite only image inputs.
    """
    updated = []

    row["image_path"] = str(new_path)
    updated.append("image_path")

    for key in [
        "reused_backbone_image_path",
        "image_local_path",
        "image_abs_path",
        "image_file",
        "img_path",
        "img",
    ]:
        if key in row:
            row[key] = str(new_path)
            updated.append(key)

    return updated


def build_derangement(image_paths, seed):
    n = len(image_paths)

    if n < 2:
        raise RuntimeError("Need at least two samples for wrong-image mapping.")

    if len(set(image_paths)) < 2:
        raise RuntimeError("Need at least two distinct image paths.")

    rng = random.Random(seed)

    for _ in range(10000):
        donors = list(range(n))
        rng.shuffle(donors)

        if all(
            image_paths[i] != image_paths[donors[i]]
            for i in range(n)
        ):
            return donors

    shuffled = list(range(n))
    rng.shuffle(shuffled)

    for shift in range(1, n):
        donors = [None] * n

        for position, original_index in enumerate(shuffled):
            donors[original_index] = shuffled[
                (position + shift) % n
            ]

        if all(
            image_paths[i] != image_paths[donors[i]]
            for i in range(n)
        ):
            return donors

    raise RuntimeError("Cannot construct a valid wrong-image derangement.")


def claim_related_keys(row):
    keys = []

    for key in row.keys():
        low = str(key).lower()

        if any(
            token in low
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
    anchor_rows = read_jsonl(args.image_anchor_manifest)

    if len(native_rows) != args.expected_native_rows:
        raise RuntimeError(
            f"Expected native rows={args.expected_native_rows}, "
            f"got {len(native_rows)}"
        )

    if len(pred_rows) != args.expected_native_rows:
        raise RuntimeError(
            f"Expected final-pred rows={args.expected_native_rows}, "
            f"got {len(pred_rows)}"
        )

    native_by_id = {}
    native_order = []

    for index, row in enumerate(native_rows, start=1):
        sid = get_sample_id(row, f"native_{index:06d}")

        if sid in native_by_id:
            raise RuntimeError(f"Duplicate native sample_id: {sid}")

        native_by_id[sid] = row
        native_order.append(sid)

    routed_ids = set()

    for index, row in enumerate(pred_rows, start=1):
        sid = get_sample_id(row, f"pred_{index:06d}")

        if to_int(row.get("num_claims")) > 0:
            routed_ids.add(sid)

    if len(routed_ids) != args.expected_claim_routed_rows:
        raise RuntimeError(
            f"Expected claim-routed rows={args.expected_claim_routed_rows}, "
            f"got {len(routed_ids)}"
        )

    anchor_by_id = {}

    for index, row in enumerate(anchor_rows, start=1):
        sid = get_sample_id(row, f"anchor_{index:06d}")

        if sid in anchor_by_id:
            raise RuntimeError(f"Duplicate anchor sample_id: {sid}")

        image_path, image_key = get_existing_anchor_image_path(row)

        anchor_by_id[sid] = {
            "image_path": image_path,
            "image_key": image_key,
        }

    if len(anchor_by_id) != args.expected_claim_routed_rows:
        raise RuntimeError(
            f"Expected {args.expected_claim_routed_rows} anchor rows, "
            f"got {len(anchor_by_id)}"
        )

    missing_native = sorted(
        sid for sid in routed_ids
        if sid not in native_by_id
    )

    if missing_native:
        raise RuntimeError(
            "Routed IDs missing from native manifest:\n"
            + "\n".join(missing_native[:20])
        )

    missing_anchor = sorted(
        sid for sid in routed_ids
        if sid not in anchor_by_id
    )

    if missing_anchor:
        raise RuntimeError(
            "Routed IDs missing from Image-text SFT anchor manifest:\n"
            + "\n".join(missing_anchor[:20])
        )

    selected_ids = [
        sid for sid in native_order
        if sid in routed_ids
    ]

    if len(selected_ids) != args.expected_claim_routed_rows:
        raise RuntimeError(
            f"Selected routed IDs={len(selected_ids)}, "
            f"expected={args.expected_claim_routed_rows}"
        )

    if set(selected_ids) != set(anchor_by_id.keys()):
        only_native = sorted(set(selected_ids) - set(anchor_by_id))
        only_anchor = sorted(set(anchor_by_id) - set(selected_ids))

        raise RuntimeError(
            "Native routed subset and Image-text SFT anchor subset differ.\n"
            f"Only native: {only_native[:10]}\n"
            f"Only anchor: {only_anchor[:10]}"
        )

    first_native = native_by_id[selected_ids[0]]
    native_claim_keys = claim_related_keys(first_native)

    if "claims" not in first_native:
        raise RuntimeError(
            "Native manifest has no `claims` field. "
            "Refusing to build invalid VCVT inputs."
        )

    if not native_claim_keys:
        raise RuntimeError(
            "Native manifest has no claim/view-related fields."
        )

    items = []

    for sid in selected_ids:
        items.append(
            {
                "sample_id": sid,
                "native_row": copy.deepcopy(native_by_id[sid]),
                "original_image_path": anchor_by_id[sid]["image_path"],
                "anchor_image_key": anchor_by_id[sid]["image_key"],
            }
        )

    image_paths = [
        item["original_image_path"]
        for item in items
    ]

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
    mapping_rows = []

    rewritten_sets = set()

    for index, item in enumerate(items):
        sid = item["sample_id"]
        original_image = item["original_image_path"]

        donor = items[donor_indices[index]]
        wrong_image = donor["original_image_path"]

        if wrong_image == original_image:
            raise RuntimeError(
                f"Wrong-image collision: {sid}"
            )

        correct = copy.deepcopy(item["native_row"])
        rewritten_sets.add(
            tuple(rewrite_native_image_path(correct, original_image))
        )
        correct["cwz_condition"] = "correct"
        correct["cwz_original_image_path"] = original_image
        correct["cwz_seed"] = args.seed

        wrong = copy.deepcopy(item["native_row"])
        rewritten_sets.add(
            tuple(rewrite_native_image_path(wrong, wrong_image))
        )
        wrong["cwz_condition"] = "wrong"
        wrong["cwz_original_image_path"] = original_image
        wrong["cwz_wrong_image_path"] = wrong_image
        wrong["cwz_wrong_donor_sample_id"] = donor["sample_id"]
        wrong["cwz_seed"] = args.seed

        zero = copy.deepcopy(item["native_row"])
        rewritten_sets.add(
            tuple(rewrite_native_image_path(zero, blank_path))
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
                "anchor_image_key": item["anchor_image_key"],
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
        "image_anchor_manifest": str(args.image_anchor_manifest),
        "selection_rule": "reference_final_pred.num_claims > 0",
        "native_rows": len(native_rows),
        "claim_routed_rows": len(selected_ids),
        "native_claim_related_fields": native_claim_keys,
        "image_fields_rewritten": [
            list(item)
            for item in sorted(rewritten_sets)
        ],
        "seed": args.seed,
        "blank_image": str(blank_path),
        "correct_manifest": str(output_dir / "correct.jsonl"),
        "wrong_manifest": str(output_dir / "wrong.jsonl"),
        "zero_manifest": str(output_dir / "zero.jsonl"),
        "all_wrong_images_differ_from_original": True,
        "image_sft_anchor_subset_matches_native_routed_subset": True,
    }

    (output_dir / "manifest.audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("[DONE]")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
