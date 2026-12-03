#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from collections import Counter
from pathlib import Path


ROOT = Path(
    "/path/to/VVT/outputs/analysis/"
    "vcvt_four_claim_types_official_test_v1"
)

MANIFEST = ROOT / "selected_prediction_files.json"

KNOWN_TYPE_KEYS = {
    "type",
    "claim_type",
    "category",
    "visual_type",
}

ALIASES = {
    "color",
    "colour",
    "colors",
    "colours",
    "quantity",
    "count",
    "number",
    "numeric",
    "numerical",
    "action",
    "activity",
    "verb",
    "event",
    "relation",
    "relationship",
    "spatial",
    "spatial_relation",
    "spatial-relation",
    "position",
}


def norm(value):
    if value is None:
        return ""
    return " ".join(str(value).strip().split()).lower()


def claims_from_row(row):
    for key in (
        "claims",
        "visual_claims",
        "candidate_claims",
        "stanza_claims",
    ):
        value = row.get(key)

        if isinstance(value, list):
            return value

    claims = []

    value = row.get("verification_outputs")

    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict) and "claim" in item:
                claims.append(item["claim"])

    return claims


def main():
    manifest = json.loads(
        MANIFEST.read_text(encoding="utf-8")
    )

    key_counter = Counter()
    raw_type_counter = Counter()
    object_shape_counter = Counter()
    verification_counter = Counter()

    unknown_examples = []
    string_examples = []

    for run_name, info in manifest.items():
        prediction_file = Path(info["prediction_file"])

        print(
            f"[READ] {run_name}: {prediction_file}",
            flush=True,
        )

        with prediction_file.open(
            "r",
            encoding="utf-8",
        ) as handle:
            for line_number, line in enumerate(handle, 1):
                line = line.strip()

                if not line:
                    continue

                row = json.loads(line)

                verification_outputs = row.get(
                    "verification_outputs"
                )

                if isinstance(verification_outputs, list):
                    for item in verification_outputs:
                        if not isinstance(item, dict):
                            continue

                        for key in (
                            "supported",
                            "decision",
                            "label",
                            "answer",
                            "result",
                        ):
                            if key in item:
                                verification_counter[
                                    f"{key}={norm(item[key])}"
                                ] += 1

                for claim in claims_from_row(row):
                    if isinstance(claim, str):
                        object_shape_counter["string"] += 1

                        if len(string_examples) < 20:
                            string_examples.append(
                                {
                                    "run": run_name,
                                    "line": line_number,
                                    "claim": claim,
                                }
                            )
                        continue

                    if not isinstance(claim, dict):
                        object_shape_counter[
                            type(claim).__name__
                        ] += 1
                        continue

                    keys = tuple(sorted(claim.keys()))
                    object_shape_counter[
                        "dict:" + ",".join(keys)
                    ] += 1

                    for key in claim:
                        key_counter[key] += 1

                    raw_type = ""

                    for key in KNOWN_TYPE_KEYS:
                        if key in claim and norm(claim[key]):
                            raw_type = norm(claim[key])
                            break

                    raw_type_counter[
                        raw_type or "<missing>"
                    ] += 1

                    if (
                        raw_type not in ALIASES
                        and len(unknown_examples) < 50
                    ):
                        unknown_examples.append(
                            {
                                "run": run_name,
                                "line": line_number,
                                "claim": claim,
                            }
                        )

    print()
    print("=" * 90)
    print("CLAIM OBJECT SHAPES")
    print("=" * 90)

    for value, count in object_shape_counter.most_common(30):
        print(f"{count:>8}  {value}")

    print()
    print("=" * 90)
    print("CLAIM DICTIONARY KEYS")
    print("=" * 90)

    for value, count in key_counter.most_common(30):
        print(f"{count:>8}  {value}")

    print()
    print("=" * 90)
    print("RAW TYPE VALUES")
    print("=" * 90)

    for value, count in raw_type_counter.most_common(50):
        print(f"{count:>8}  {value}")

    print()
    print("=" * 90)
    print("VERIFICATION VALUES")
    print("=" * 90)

    for value, count in verification_counter.most_common(50):
        print(f"{count:>8}  {value}")

    output = {
        "claim_object_shapes": dict(object_shape_counter),
        "claim_keys": dict(key_counter),
        "raw_type_values": dict(raw_type_counter),
        "verification_values": dict(verification_counter),
        "unknown_examples": unknown_examples,
        "string_examples": string_examples,
    }

    output_path = ROOT / "claim_schema_diagnostic.json"

    output_path.write_text(
        json.dumps(
            output,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(f"[OUTPUT] {output_path}")


if __name__ == "__main__":
    main()
