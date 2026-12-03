#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


PAPER_TYPES = (
    "color",
    "quantity",
    "action",
    "relation",
)

TRACKED_TYPES = (
    "entity",
    "color",
    "quantity",
    "action",
    "relation",
    "unknown",
)

DISPLAY_NAMES = {
    "entity": "Entity",
    "color": "Color",
    "quantity": "Quantity",
    "action": "Action",
    "relation": "Relation",
    "unknown": "Unknown",
}

EXPECTED_RUNS = {
    "m3:hi": 1000,
    "m3:tr": 1000,
    "m3:lv": 1000,
    "m3:cs": 1000,
    "m3:de": 1000,
    "m3:fr": 1000,

    "m30k:cs": 1000,
    "m30k:de": 1000,
    "m30k:fr": 1000,

    "vg:hi": 1595,
    "vg:ml": 1595,
    "vg:ha": 1595,
    "vg:bn": 1595,
}

# One source-side anchor per dataset.
ANCHOR_RUNS = {
    "m3": "m3:hi",
    "m30k": "m30k:cs",
    "vg": "vg:hi",
}

DATASET_NAMES = {
    "m3": "M3-AmbigCaps",
    "m30k": "Multi30K",
    "vg": "WMT Visual Genome",
}

SOURCE_KEYS = (
    "src_text",
    "source_text",
    "source",
    "src",
    "en",
    "caption",
    "input",
)

CLAIM_LIST_KEYS = (
    "claims",
    "visual_claims",
    "candidate_claims",
    "stanza_claims",
)

SUPPORTED_LIST_KEYS = (
    "supported_claims",
    "verified_claims",
    "evidence_claims",
)


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    return re.sub(
        r"\s+",
        " ",
        str(value).strip(),
    )


def first_nonempty(
    row: Dict[str, Any],
    keys: Iterable[str],
) -> str:
    for key in keys:
        value = clean_text(row.get(key))

        if value:
            return value

    return ""


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSON: {path}:{line_number}: {exc}"
                ) from exc

            if not isinstance(row, dict):
                raise RuntimeError(
                    f"Expected object: {path}:{line_number}"
                )

            rows.append(row)

    return rows


def normalize_claim(claim: Any) -> Dict[str, Any]:
    if isinstance(claim, dict):
        return claim

    if isinstance(claim, str):
        return {
            "type": "unknown",
            "text": claim,
        }

    return {
        "type": "unknown",
        "text": clean_text(claim),
    }


def claim_type(claim: Any) -> str:
    claim = normalize_claim(claim)

    raw_type = clean_text(
        claim.get("type")
        or claim.get("claim_type")
        or claim.get("category")
        or claim.get("visual_type")
    ).lower()

    aliases = {
        "colour": "color",
        "count": "quantity",
        "number": "quantity",
        "activity": "action",
        "spatial": "relation",
        "spatial_relation": "relation",
        "relationship": "relation",
        "object": "entity",
    }

    raw_type = aliases.get(raw_type, raw_type)

    if raw_type in TRACKED_TYPES:
        return raw_type

    return "unknown"


def claim_text(claim: Any) -> str:
    claim = normalize_claim(claim)

    for key in (
        "text",
        "claim_text",
        "claim",
        "phrase",
        "span",
        "source_span",
    ):
        value = clean_text(claim.get(key))

        if value:
            return value

    return ""


def verification_outputs(
    row: Dict[str, Any],
) -> List[Dict[str, Any]]:
    value = row.get("verification_outputs")

    if not isinstance(value, list):
        return []

    return [
        item
        for item in value
        if isinstance(item, dict)
    ]


def candidate_claims(
    row: Dict[str, Any],
) -> List[Dict[str, Any]]:
    for key in CLAIM_LIST_KEYS:
        value = row.get(key)

        if isinstance(value, list):
            return [
                normalize_claim(item)
                for item in value
            ]

    claims = []

    for item in verification_outputs(row):
        if "claim" in item:
            claims.append(
                normalize_claim(item["claim"])
            )

    return claims


def verification_supported(
    item: Dict[str, Any],
) -> bool:
    supported = item.get("supported")

    if isinstance(supported, bool):
        return supported

    decision = clean_text(
        item.get("decision")
    ).upper()

    if decision in {
        "A",
        "SUPPORTED",
        "YES",
        "TRUE",
        "1",
    }:
        return True

    label = clean_text(
        item.get("label")
    ).upper()

    return label == "SUPPORTED"


def supported_claims(
    row: Dict[str, Any],
) -> List[Dict[str, Any]]:
    for key in SUPPORTED_LIST_KEYS:
        value = row.get(key)

        if isinstance(value, list):
            return [
                normalize_claim(item)
                for item in value
            ]

    result = []

    for item in verification_outputs(row):
        if verification_supported(item):
            result.append(
                normalize_claim(item.get("claim"))
            )

    return result


def evidence_route(row: Dict[str, Any]) -> bool:
    mode = clean_text(
        row.get("used_translation_mode")
        or row.get("translation_mode")
        or row.get("route")
        or row.get("mode")
    ).lower()

    if (
        "fallback" in mode
        or "text_only" in mode
        or "text-only" in mode
        or "text_translation" in mode
    ):
        return False

    if (
        "evidence" in mode
        or "verified" in mode
        or "supported" in mode
    ):
        return True

    return bool(supported_claims(row))


def used_claims(
    row: Dict[str, Any],
    max_used_claims: int,
) -> List[Dict[str, Any]]:
    if not evidence_route(row):
        return []

    claims = supported_claims(row)

    if max_used_claims > 0:
        claims = claims[:max_used_claims]

    return claims


def claim_signature(
    row: Dict[str, Any],
) -> Tuple[Tuple[str, str], ...]:
    signature = [
        (
            claim_type(claim),
            claim_text(claim).strip().lower(),
        )
        for claim in candidate_claims(row)
    ]

    return tuple(sorted(signature))


def normalized_source(row: Dict[str, Any]) -> str:
    return first_nonempty(
        row,
        SOURCE_KEYS,
    ).strip().lower()


def safe_div(
    numerator: float,
    denominator: float,
) -> float:
    if denominator == 0:
        return 0.0

    return numerator / denominator


def write_csv(
    path: Path,
    rows: List[Dict[str, Any]],
    fieldnames: List[str],
) -> None:
    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    key: row.get(key, "")
                    for key in fieldnames
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--selection-manifest",
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    parser.add_argument(
        "--max-used-claims",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    manifest_path = Path(
        args.selection_manifest
    ).expanduser().resolve()

    output_dir = Path(
        args.output_dir
    ).expanduser().resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    rows_by_run: Dict[
        str,
        List[Dict[str, Any]],
    ] = {}

    selected_files = {}

    for run_key, expected_rows in EXPECTED_RUNS.items():
        if run_key not in manifest:
            raise KeyError(
                f"Missing run in manifest: {run_key}"
            )

        prediction_file = Path(
            manifest[run_key]["prediction_file"]
        ).expanduser().resolve()

        if not prediction_file.is_file():
            raise FileNotFoundError(
                prediction_file
            )

        rows = read_jsonl(prediction_file)

        if len(rows) != expected_rows:
            raise RuntimeError(
                f"{run_key}: expected {expected_rows} rows, "
                f"got {len(rows)}"
            )

        rows_by_run[run_key] = rows
        selected_files[run_key] = str(
            prediction_file
        )

        print(
            f"[READ] {run_key}: "
            f"rows={len(rows)} "
            f"file={prediction_file}",
            flush=True,
        )

    # ---------------------------------------------------------
    # Verify that claim extraction is consistent across
    # translation directions before using one anchor direction.
    # ---------------------------------------------------------
    consistency = {}

    for dataset, anchor_key in ANCHOR_RUNS.items():
        anchor_rows = rows_by_run[anchor_key]

        # Compare source and claim multisets rather than row order.
        # Some WMT Visual Genome language files contain the same
        # source-side examples in different permutations.
        anchor_source_counter = Counter(
            normalized_source(row)
            for row in anchor_rows
        )

        anchor_claim_counter = Counter(
            (
                normalized_source(row),
                claim_signature(row),
            )
            for row in anchor_rows
        )

        for run_key, rows in rows_by_run.items():
            if not run_key.startswith(dataset + ":"):
                continue

            current_source_counter = Counter(
                normalized_source(row)
                for row in rows
            )

            current_claim_counter = Counter(
                (
                    normalized_source(row),
                    claim_signature(row),
                )
                for row in rows
            )

            source_multiset_difference = (
                sum(
                    (
                        anchor_source_counter
                        - current_source_counter
                    ).values()
                )
                + sum(
                    (
                        current_source_counter
                        - anchor_source_counter
                    ).values()
                )
            )

            claim_multiset_difference = (
                sum(
                    (
                        anchor_claim_counter
                        - current_claim_counter
                    ).values()
                )
                + sum(
                    (
                        current_claim_counter
                        - anchor_claim_counter
                    ).values()
                )
            )

            # Keep row-order diagnostics only for explanation.
            order_source_mismatches = sum(
                normalized_source(anchor_row)
                != normalized_source(current_row)
                for anchor_row, current_row in zip(
                    anchor_rows,
                    rows,
                )
            )

            order_claim_mismatches = sum(
                claim_signature(anchor_row)
                != claim_signature(current_row)
                for anchor_row, current_row in zip(
                    anchor_rows,
                    rows,
                )
            )

            consistency[run_key] = {
                "anchor": anchor_key,
                "rows": len(rows),
                "order_source_mismatches": (
                    order_source_mismatches
                ),
                "order_claim_mismatches": (
                    order_claim_mismatches
                ),
                "source_multiset_difference": (
                    source_multiset_difference
                ),
                "claim_multiset_difference": (
                    claim_multiset_difference
                ),
            }

            print(
                f"[CONSISTENCY] {run_key}: "
                f"order_source_mismatches="
                f"{order_source_mismatches} "
                f"order_claim_mismatches="
                f"{order_claim_mismatches} "
                f"source_multiset_difference="
                f"{source_multiset_difference} "
                f"claim_multiset_difference="
                f"{claim_multiset_difference}",
                flush=True,
            )

            if source_multiset_difference != 0:
                raise RuntimeError(
                    f"{run_key}: source-side example set differs "
                    f"from anchor {anchor_key}; "
                    f"multiset_difference="
                    f"{source_multiset_difference}."
                )

            if claim_multiset_difference != 0:
                raise RuntimeError(
                    f"{run_key}: extracted claim multiset differs "
                    f"from anchor {anchor_key}; "
                    f"multiset_difference="
                    f"{claim_multiset_difference}."
                )

    # ---------------------------------------------------------
    # Four-class source-side distribution.
    # Entity is tracked separately and excluded.
    # ---------------------------------------------------------
    anchor_type_counts = Counter()
    source_instances = 0

    for dataset, anchor_key in ANCHOR_RUNS.items():
        rows = rows_by_run[anchor_key]
        source_instances += len(rows)

        for row in rows:
            for claim in candidate_claims(row):
                anchor_type_counts[
                    claim_type(claim)
                ] += 1

    four_type_total = sum(
        anchor_type_counts[claim_type_name]
        for claim_type_name in PAPER_TYPES
    )

    # ---------------------------------------------------------
    # Verification and actual-use statistics across all
    # 13 translation directions.
    # ---------------------------------------------------------
    extracted = Counter()
    verification_decisions = Counter()
    verified_supported = Counter()
    verified_rejected = Counter()
    actually_used = Counter()

    direction_instances = 0

    for run_key, rows in rows_by_run.items():
        direction_instances += len(rows)

        for row in rows:
            for claim in candidate_claims(row):
                extracted[
                    claim_type(claim)
                ] += 1

            for verification in verification_outputs(row):
                current_claim = normalize_claim(
                    verification.get("claim")
                )

                current_type = claim_type(
                    current_claim
                )

                verification_decisions[
                    current_type
                ] += 1

                if verification_supported(verification):
                    verified_supported[
                        current_type
                    ] += 1
                else:
                    verified_rejected[
                        current_type
                    ] += 1

            for claim in used_claims(
                row,
                args.max_used_claims,
            ):
                actually_used[
                    claim_type(claim)
                ] += 1

    unknown_count = extracted["unknown"]

    if unknown_count != 0:
        raise RuntimeError(
            f"Unknown claim types remain: {unknown_count}"
        )

    paper_rows = []

    for current_type in PAPER_TYPES:
        count = anchor_type_counts[current_type]
        decisions = verification_decisions[
            current_type
        ]
        supported = verified_supported[
            current_type
        ]
        used = actually_used[current_type]
        extracted_count = extracted[
            current_type
        ]

        paper_rows.append(
            {
                "claim_type": DISPLAY_NAMES[
                    current_type
                ],
                "canonical_type": current_type,
                "source_claim_count": count,
                "distribution_pct": (
                    safe_div(
                        count,
                        four_type_total,
                    )
                    * 100
                ),
                "direction_extracted_claims": (
                    extracted_count
                ),
                "verification_decisions": decisions,
                "verified_supported": supported,
                "verified_rejected": (
                    verified_rejected[current_type]
                ),
                "verification_pass_rate_pct": (
                    safe_div(
                        supported,
                        decisions,
                    )
                    * 100
                ),
                "used_for_translation": used,
                "used_among_extracted_pct": (
                    safe_div(
                        used,
                        extracted_count,
                    )
                    * 100
                ),
            }
        )

    diagnostic_rows = []

    for current_type in TRACKED_TYPES:
        diagnostic_rows.append(
            {
                "claim_type": DISPLAY_NAMES[
                    current_type
                ],
                "canonical_type": current_type,
                "source_claim_count": (
                    anchor_type_counts[current_type]
                ),
                "direction_extracted_claims": (
                    extracted[current_type]
                ),
                "verification_decisions": (
                    verification_decisions[
                        current_type
                    ]
                ),
                "verified_supported": (
                    verified_supported[current_type]
                ),
                "verification_pass_rate_pct": (
                    safe_div(
                        verified_supported[
                            current_type
                        ],
                        verification_decisions[
                            current_type
                        ],
                    )
                    * 100
                ),
                "used_for_translation": (
                    actually_used[current_type]
                ),
                "used_among_extracted_pct": (
                    safe_div(
                        actually_used[current_type],
                        extracted[current_type],
                    )
                    * 100
                ),
                "included_in_paper_four_types": (
                    current_type in PAPER_TYPES
                ),
            }
        )

    paper_csv = (
        output_dir
        / "paper_four_claim_types.csv"
    )

    diagnostic_csv = (
        output_dir
        / "all_raw_claim_types_diagnostic.csv"
    )

    write_csv(
        paper_csv,
        paper_rows,
        [
            "claim_type",
            "canonical_type",
            "source_claim_count",
            "distribution_pct",
            "direction_extracted_claims",
            "verification_decisions",
            "verified_supported",
            "verified_rejected",
            "verification_pass_rate_pct",
            "used_for_translation",
            "used_among_extracted_pct",
        ],
    )

    write_csv(
        diagnostic_csv,
        diagnostic_rows,
        list(diagnostic_rows[0].keys()),
    )

    consistency_path = (
        output_dir
        / "cross_direction_consistency.json"
    )

    consistency_path.write_text(
        json.dumps(
            consistency,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {
        "paper_defined_types": list(
            PAPER_TYPES
        ),
        "entity_policy": (
            "Entity is tracked as an auxiliary raw output "
            "type but excluded from the four claim categories "
            "and their distribution denominator."
        ),
        "source_anchor_runs": ANCHOR_RUNS,
        "source_instances": source_instances,
        "direction_instances": direction_instances,
        "four_type_source_claims": four_type_total,
        "auxiliary_entity_source_records": (
            anchor_type_counts["entity"]
        ),
        "unknown_claims": unknown_count,
        "paper_rows": paper_rows,
        "diagnostic_rows": diagnostic_rows,
        "selected_files": selected_files,
        "cross_direction_consistency": consistency,
    }

    summary_path = (
        output_dir
        / "four_claim_types_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    latex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrr}",
        r"\hline",
        (
            r"Claim Type & Distribution "
            r"& Verified & Used \\"
        ),
        r"\hline",
    ]

    for row in paper_rows:
        latex_lines.append(
            f"{row['claim_type']} & "
            f"{row['distribution_pct']:.1f}\\% & "
            f"{row['verification_pass_rate_pct']:.1f}\\% & "
            f"{row['used_among_extracted_pct']:.1f}\\% \\\\"
        )

    latex_lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            (
                r"\caption{Distribution, verification, and "
                r"utilization statistics for the four visual-"
                r"claim types defined in VCVT. Distribution is "
                r"computed over 3,595 source-side test instances; "
                r"verification and usage rates are computed over "
                r"all 13 translation directions.}"
            ),
            r"\label{tab:claim_type_statistics}",
            r"\end{table}",
        ]
    )

    latex_path = (
        output_dir
        / "paper_four_claim_types_table.tex"
    )

    latex_path.write_text(
        "\n".join(latex_lines) + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 96)
    print(
        "VCVT FOUR DEFINED CLAIM TYPES "
        "(ENTITY EXCLUDED)"
    )
    print("=" * 96)
    print(
        f"{'Type':<14}"
        f"{'Count':>12}"
        f"{'Distribution':>18}"
        f"{'Verify Pass':>18}"
        f"{'Used/Extracted':>20}"
    )
    print("-" * 96)

    for row in paper_rows:
        print(
            f"{row['claim_type']:<14}"
            f"{row['source_claim_count']:>12d}"
            f"{row['distribution_pct']:>17.2f}%"
            f"{row['verification_pass_rate_pct']:>17.2f}%"
            f"{row['used_among_extracted_pct']:>19.2f}%"
        )

    print("=" * 96)
    print(
        f"Source-side test instances: {source_instances}"
    )
    print(
        f"Direction instances: {direction_instances}"
    )
    print(
        f"Four-type source claims: {four_type_total}"
    )
    print(
        "Auxiliary Entity records excluded from table: "
        f"{anchor_type_counts['entity']}"
    )
    print(f"Unknown claim types: {unknown_count}")
    print(f"[CSV] {paper_csv}")
    print(f"[LATEX] {latex_path}")
    print(f"[JSON] {summary_path}")


if __name__ == "__main__":
    main()
