#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analyze the four VCVT visual-claim types on official-test outputs.

Expected directions:
  M3-AmbigCaps: HI, TR, LV, CS, DE, FR       6 x 1000
  Multi30K:     CS, DE, FR                    3 x 1000
  WMT VG:       HI, ML, HA, BN                4 x 1595

Four canonical claim types:
  entity, attribute, action, relation
Raw color and quantity labels are merged into attribute.

Outputs:
  1. selected_prediction_files.json
  2. claim_type_distribution_deduplicated.csv
  3. claim_type_direction_instances.csv
  4. route_summary_per_direction.csv
  5. route_summary_per_dataset.csv
  6. raw_claim_type_mapping.csv
  7. paper_claim_type_table.tex
  8. claim_statistics_summary.json

No model or GPU is needed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


EXPECTED_RUNS: Dict[Tuple[str, str], int] = {
    ("m3", "hi"): 1000,
    ("m3", "tr"): 1000,
    ("m3", "lv"): 1000,
    ("m3", "cs"): 1000,
    ("m3", "de"): 1000,
    ("m3", "fr"): 1000,

    ("m30k", "cs"): 1000,
    ("m30k", "de"): 1000,
    ("m30k", "fr"): 1000,

    ("vg", "hi"): 1595,
    ("vg", "ml"): 1595,
    ("vg", "ha"): 1595,
    ("vg", "bn"): 1595,
}

DATASET_NAMES = {
    "m3": "M3-AmbigCaps",
    "m30k": "Multi30K",
    "vg": "WMT Visual Genome",
}

LANGUAGE_NAMES = {
    "hi": "Hindi",
    "tr": "Turkish",
    "lv": "Latvian",
    "cs": "Czech",
    "de": "German",
    "fr": "French",
    "ml": "Malayalam",
    "ha": "Hausa",
    "bn": "Bengali",
}

CANONICAL_TYPES = (
    "entity",
    "attribute",
    "action",
    "relation",
)

TYPE_DISPLAY_NAMES = {
    "entity": "Entity",
    "attribute": "Attribute",
    "action": "Action",
    "relation": "Relation",
    "unknown": "Unknown",
}

TYPE_ALIASES = {
    # Entity
    "entity": "entity",
    "object": "entity",

    # Attribute: merge color and quantity.
    "attribute": "attribute",
    "color": "attribute",
    "colour": "attribute",
    "colors": "attribute",
    "colours": "attribute",
    "quantity": "attribute",
    "count": "attribute",
    "number": "attribute",
    "numeric": "attribute",
    "numerical": "attribute",

    # Action
    "action": "action",
    "activity": "action",
    "verb": "action",
    "event": "action",

    # Relation
    "relation": "relation",
    "relationship": "relation",
    "spatial": "relation",
    "spatial_relation": "relation",
    "spatial-relation": "relation",
    "position": "relation",
}

EXCLUDED_PATH_TERMS = (
    "base_direct",
    "direct_mmt",
    "image_direct",
    "image_text_sft",
    "image-text-sft",
    "text_sft",
    "text-sft",
    "always_evidence",
    "always-evidence",
    "without_",
    "wo_",
    "ablation",
    "counterfactual",
    "diagnostic",
    "perturb",
    "nativeclaim",
    "cwz",
    "correct_wrong_zero",
    "smoke",
    "commute",
    "official_dev",
    "8b",
)

SOURCE_KEYS = (
    "src_text",
    "source_text",
    "source",
    "src",
    "en",
    "caption",
    "input",
)

IMAGE_KEYS = (
    "image_path",
    "reused_backbone_image_path",
    "img_path",
    "image",
    "image_file",
)

ID_KEYS = (
    "sample_id",
    "id",
    "uid",
    "example_id",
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

    return " ".join(str(value).strip().split())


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
                value = json.loads(line)
            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSONL: {path}:{line_number}: {exc}"
                ) from exc

            if not isinstance(value, dict):
                raise RuntimeError(
                    f"Expected JSON object: {path}:{line_number}"
                )

            rows.append(value)

    return rows


def read_first_row(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()

                if not line:
                    continue

                value = json.loads(line)

                return value if isinstance(value, dict) else None

    except Exception:
        return None

    return None


def get_source(row: Dict[str, Any]) -> str:
    return first_nonempty(row, SOURCE_KEYS)


def get_image(row: Dict[str, Any]) -> str:
    return first_nonempty(row, IMAGE_KEYS)


def get_sample_id(
    row: Dict[str, Any],
    fallback: str,
) -> str:
    return first_nonempty(row, ID_KEYS) or fallback


def normalize_raw_type(value: Any) -> str:
    text = clean_text(value).lower()

    text = text.replace(" ", "_")
    text = text.replace("/", "_")

    return text


def get_raw_claim_type(claim: Any) -> str:
    if not isinstance(claim, dict):
        return "missing"

    for key in (
        "type",
        "claim_type",
        "category",
        "visual_type",
    ):
        value = normalize_raw_type(claim.get(key))

        if value:
            return value

    return "missing"


def canonical_claim_type(claim: Any) -> str:
    raw_type = get_raw_claim_type(claim)

    return TYPE_ALIASES.get(raw_type, "unknown")


def claim_text(claim: Any) -> str:
    if isinstance(claim, str):
        return clean_text(claim)

    if not isinstance(claim, dict):
        return ""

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


def normalize_claim_object(claim: Any) -> Dict[str, Any]:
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


def get_verification_outputs(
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


def get_candidate_claims(
    row: Dict[str, Any],
) -> List[Dict[str, Any]]:
    for key in CLAIM_LIST_KEYS:
        value = row.get(key)

        if isinstance(value, list):
            return [
                normalize_claim_object(item)
                for item in value
            ]

    # StableVision evaluator records each candidate inside
    # verification_outputs[i]["claim"].
    claims = []

    for item in get_verification_outputs(row):
        if "claim" in item:
            claims.append(
                normalize_claim_object(item["claim"])
            )

    return claims


def get_supported_claims(
    row: Dict[str, Any],
) -> List[Dict[str, Any]]:
    for key in SUPPORTED_LIST_KEYS:
        value = row.get(key)

        if isinstance(value, list):
            return [
                normalize_claim_object(item)
                for item in value
            ]

    supported = []

    for item in get_verification_outputs(row):
        if verification_is_supported(item):
            supported.append(
                normalize_claim_object(item.get("claim"))
            )

    return supported


def verification_is_supported(
    item: Dict[str, Any],
) -> bool:
    supported = item.get("supported")

    if isinstance(supported, bool):
        return supported

    decision = clean_text(item.get("decision")).upper()

    if decision in {
        "A",
        "SUPPORTED",
        "YES",
        "TRUE",
        "1",
    }:
        return True

    label = clean_text(item.get("label")).upper()

    return label == "SUPPORTED"


def get_used_translation_mode(row: Dict[str, Any]) -> str:
    return clean_text(
        row.get("used_translation_mode")
        or row.get("translation_mode")
        or row.get("route")
        or row.get("mode")
    ).lower()


def is_evidence_translation(row: Dict[str, Any]) -> bool:
    mode = get_used_translation_mode(row)

    if mode:
        if (
            "fallback" in mode
            or "text_translation" in mode
            or "text-only" in mode
            or "text_only" in mode
        ):
            return False

        if (
            "evidence" in mode
            or "verified" in mode
            or "supported" in mode
        ):
            return True

    return bool(get_supported_claims(row))


def get_used_claims(
    row: Dict[str, Any],
    max_used_claims: int,
) -> List[Dict[str, Any]]:
    if not is_evidence_translation(row):
        return []

    supported = get_supported_claims(row)

    if max_used_claims > 0:
        supported = supported[:max_used_claims]

    return supported


def infer_dataset(
    path: Path,
    row: Dict[str, Any],
) -> Optional[str]:
    text = " ".join(
        [
            str(path).lower(),
            clean_text(row.get("dataset")).lower(),
            get_sample_id(row, "").lower(),
        ]
    )

    if (
        "multi30k" in text
        or "m30k" in text
    ):
        return "m30k"

    if (
        "wmtvg" in text
        or "visual_genome" in text
        or "visual-genome" in text
        or re.search(r"(?:^|[/_.-])vg[_-]", text)
    ):
        return "vg"

    if (
        "ambigcaps" in text
        or re.search(r"(?:^|[/_.-])m3[_-]", text)
    ):
        return "m3"

    return None


def infer_language(
    path: Path,
    row: Dict[str, Any],
) -> Optional[str]:
    code = clean_text(
        row.get("target_lang_code")
        or row.get("target_language")
        or row.get("lang")
    ).lower()

    code_aliases = {
        "hin_deva": "hi",
        "tur_latn": "tr",
        "lvs_latn": "lv",
        "ces_latn": "cs",
        "deu_latn": "de",
        "fra_latn": "fr",
        "mal_mlym": "ml",
        "hau_latn": "ha",
        "ben_beng": "bn",
    }

    if code in LANGUAGE_NAMES:
        return code

    if code in code_aliases:
        return code_aliases[code]

    language_name = clean_text(
        row.get("target_lang_name")
    ).lower()

    name_to_code = {
        value.lower(): key
        for key, value in LANGUAGE_NAMES.items()
    }

    if language_name in name_to_code:
        return name_to_code[language_name]

    path_text = str(path).lower()

    for lang in LANGUAGE_NAMES:
        patterns = (
            rf"(?:m3|m30k|vg|wmtvg)[_-]{lang}(?:[/_.-]|$)",
            rf"(?:^|/){lang}(?:[/_.-]|$)",
        )

        if any(
            re.search(pattern, path_text)
            for pattern in patterns
        ):
            return lang

    return None


def is_full_vcvt_candidate(
    path: Path,
    first_row: Dict[str, Any],
) -> bool:
    path_text = str(path).lower()

    if any(
        term in path_text
        for term in EXCLUDED_PATH_TERMS
    ):
        return False

    required_signal_count = sum(
        key in first_row
        for key in (
            "claims",
            "verification_outputs",
            "supported_claims",
            "used_translation_mode",
        )
    )

    if required_signal_count < 2:
        return False

    metadata = " ".join(
        [
            path_text,
            clean_text(first_row.get("method")).lower(),
            clean_text(first_row.get("adapter_path")).lower(),
            clean_text(first_row.get("model_path")).lower(),
        ]
    )

    # VCVT identity is determined primarily by its saved
    # inference fields. The output directory does not always
    # contain the literal string "vcvt".
    return required_signal_count >= 2


def candidate_score(path: Path) -> int:
    text = str(path).lower()
    score = 0

    weights = {
        "vcvt": 20,
        "targetfixed": 20,
        "stablevision_v2": 20,
        "stablevision": 10,
        "ckpt2500": 8,
        "checkpoint-2500": 8,
        "full": 5,
        "official_test": 5,
        "4b": 3,
    }

    for term, weight in weights.items():
        if term in text:
            score += weight

    return score


def candidate_filenames(root: Path) -> Iterable[Path]:
    # Accept pred.jsonl, predictions.jsonl, pred_full.jsonl,
    # predictions_targetfixed.jsonl, and similar result names.
    for path in root.rglob("*.jsonl"):
        name = path.name.lower()

        if "pred" in name:
            yield path


def discover_runs(
    roots: Sequence[Path],
) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    candidates: Dict[
        Tuple[str, str],
        List[Dict[str, Any]],
    ] = defaultdict(list)

    seen_paths = set()

    for root in roots:
        if not root.exists():
            print(
                f"[WARN] Search root does not exist: {root}",
                flush=True,
            )
            continue

        for path in candidate_filenames(root):
            resolved = path.resolve()

            if resolved in seen_paths:
                continue

            seen_paths.add(resolved)

            first_row = read_first_row(resolved)

            if first_row is None:
                continue

            if not is_full_vcvt_candidate(
                resolved,
                first_row,
            ):
                continue

            dataset = infer_dataset(
                resolved,
                first_row,
            )

            language = infer_language(
                resolved,
                first_row,
            )

            key = (dataset, language)

            if key not in EXPECTED_RUNS:
                continue

            candidates[key].append(
                {
                    "path": resolved,
                    "score": candidate_score(resolved),
                    "mtime": resolved.stat().st_mtime,
                }
            )

    for key in candidates:
        candidates[key].sort(
            key=lambda item: (
                item["score"],
                item["mtime"],
            ),
            reverse=True,
        )

    return candidates


def validate_run(
    path: Path,
    expected_rows: int,
) -> List[Dict[str, Any]]:
    rows = read_jsonl(path)

    if len(rows) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} rows, got {len(rows)}"
        )

    seen_ids = set()

    for index, row in enumerate(rows, 1):
        sample_id = get_sample_id(
            row,
            f"row_{index:06d}",
        )

        if sample_id in seen_ids:
            raise RuntimeError(
                f"Duplicate sample ID: {sample_id}"
            )

        seen_ids.add(sample_id)

        if not get_source(row):
            raise RuntimeError(
                f"Missing source at row {index}"
            )

        if "verification_outputs" not in row:
            raise RuntimeError(
                f"Missing verification_outputs at row {index}"
            )

        if "used_translation_mode" not in row:
            raise RuntimeError(
                f"Missing used_translation_mode at row {index}"
            )

    return rows


def select_runs(
    roots: Sequence[Path],
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    discovered = discover_runs(roots)
    selected: Dict[
        Tuple[str, str],
        Dict[str, Any],
    ] = {}

    for key, expected_rows in EXPECTED_RUNS.items():
        dataset, language = key
        candidates = discovered.get(key, [])

        if not candidates:
            raise FileNotFoundError(
                f"No Full VCVT output found for "
                f"{dataset}/{language}"
            )

        errors = []

        for candidate in candidates:
            try:
                rows = validate_run(
                    candidate["path"],
                    expected_rows,
                )

                selected[key] = {
                    **candidate,
                    "rows": rows,
                    "expected_rows": expected_rows,
                }

                print(
                    f"[SELECTED] {dataset}/{language} "
                    f"rows={len(rows)} "
                    f"score={candidate['score']} "
                    f"path={candidate['path']}",
                    flush=True,
                )

                break

            except Exception as exc:
                errors.append(
                    f"{candidate['path']}: {exc}"
                )

                print(
                    f"[REJECT] {dataset}/{language}: "
                    f"{candidate['path']} -> {exc}",
                    flush=True,
                )

        if key not in selected:
            raise RuntimeError(
                f"No valid run for {dataset}/{language}:\n"
                + "\n".join(errors)
            )

    return selected


def source_dedup_key(
    dataset: str,
    row: Dict[str, Any],
) -> str:
    source = get_source(row).lower()
    image_name = Path(get_image(row)).name.lower()

    payload = (
        f"{dataset}\n{source}\n{image_name}"
    ).encode("utf-8")

    return hashlib.sha1(payload).hexdigest()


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


def main() -> int:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        action="append",
        default=[],
        help=(
            "Directory recursively searched for Full VCVT "
            "predictions. May be repeated."
        ),
    )

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    parser.add_argument(
        "--max-used-claims",
        type=int,
        default=3,
        help=(
            "Maximum verified claims actually passed to the "
            "translation prompt."
        ),
    )

    parser.add_argument(
        "--audit-only",
        action="store_true",
    )

    parser.add_argument(
        "--fail-on-unknown-type",
        action="store_true",
    )

    args = parser.parse_args()

    roots = [
        Path(value).expanduser().resolve()
        for value in args.root
    ]

    if not roots:
        roots = [
            Path(
                "/path/to/VVT/outputs/official_test"
            )
        ]

    output_dir = Path(
        args.output_dir
    ).expanduser().resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected = select_runs(roots)

    selection_manifest = {}

    for (dataset, language), item in selected.items():
        selection_manifest[
            f"{dataset}:{language}"
        ] = {
            "dataset": dataset,
            "dataset_name": DATASET_NAMES[dataset],
            "language": language,
            "language_name": LANGUAGE_NAMES[language],
            "prediction_file": str(item["path"]),
            "rows": len(item["rows"]),
            "candidate_score": item["score"],
        }

    selection_path = (
        output_dir
        / "selected_prediction_files.json"
    )

    selection_path.write_text(
        json.dumps(
            selection_manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"[SELECTION MANIFEST] {selection_path}",
        flush=True,
    )

    if args.audit_only:
        print(
            "[AUDIT COMPLETE] All 13 Full VCVT runs passed.",
            flush=True,
        )
        return 0

    # ---------------------------------------------------------
    # Direction-instance statistics
    # ---------------------------------------------------------
    type_stats = {
        claim_type: Counter()
        for claim_type in (
            *CANONICAL_TYPES,
            "unknown",
        )
    }

    raw_type_counter = Counter()
    raw_to_canonical = Counter()

    direction_rows = []
    dataset_route_accumulator = defaultdict(Counter)

    # ---------------------------------------------------------
    # Source-side deduplicated claim distribution
    # ---------------------------------------------------------
    dedup_samples: Dict[str, Dict[str, Any]] = {}
    dedup_claim_conflicts = 0

    for (dataset, language), item in selected.items():
        rows = item["rows"]

        route_counter = Counter()

        for row_index, row in enumerate(rows, 1):
            candidate_claims = get_candidate_claims(row)
            verification_outputs = (
                get_verification_outputs(row)
            )
            used_claims = get_used_claims(
                row,
                args.max_used_claims,
            )

            route_counter["samples"] += 1
            route_counter["candidate_claims"] += len(
                candidate_claims
            )
            route_counter["verified_claims"] += len(
                verification_outputs
            )
            route_counter["used_claims"] += len(
                used_claims
            )

            if candidate_claims:
                route_counter["claim_routed_samples"] += 1
            else:
                route_counter["text_route_samples"] += 1

            if used_claims:
                route_counter[
                    "evidence_conditioned_samples"
                ] += 1
            elif candidate_claims:
                route_counter[
                    "verification_fallback_samples"
                ] += 1

            # Extracted candidates.
            for claim in candidate_claims:
                raw_type = get_raw_claim_type(claim)
                canonical_type = canonical_claim_type(claim)

                raw_type_counter[raw_type] += 1
                raw_to_canonical[
                    (raw_type, canonical_type)
                ] += 1

                type_stats[canonical_type][
                    "extracted"
                ] += 1

            # Verification decisions.
            for verification in verification_outputs:
                claim = normalize_claim_object(
                    verification.get("claim")
                )

                claim_type = canonical_claim_type(claim)

                type_stats[claim_type][
                    "verification_decisions"
                ] += 1

                if verification_is_supported(verification):
                    type_stats[claim_type][
                        "verified_supported"
                    ] += 1
                    route_counter[
                        "supported_decisions"
                    ] += 1
                else:
                    type_stats[claim_type][
                        "verified_rejected"
                    ] += 1
                    route_counter[
                        "rejected_decisions"
                    ] += 1

            # Claims actually supplied to translation.
            for claim in used_claims:
                claim_type = canonical_claim_type(claim)

                type_stats[claim_type][
                    "used_for_translation"
                ] += 1

            # Deduplicate shared English source-side claims.
            dedup_key = source_dedup_key(
                dataset,
                row,
            )

            claim_signature = sorted(
                (
                    canonical_claim_type(claim),
                    claim_text(claim).lower(),
                )
                for claim in candidate_claims
            )

            if dedup_key not in dedup_samples:
                dedup_samples[dedup_key] = {
                    "dataset": dataset,
                    "source": get_source(row),
                    "image": get_image(row),
                    "claims": candidate_claims,
                    "claim_signature": claim_signature,
                }
            elif (
                dedup_samples[dedup_key][
                    "claim_signature"
                ]
                != claim_signature
            ):
                dedup_claim_conflicts += 1

        samples = route_counter["samples"]
        claim_routed = route_counter[
            "claim_routed_samples"
        ]
        evidence_samples = route_counter[
            "evidence_conditioned_samples"
        ]
        fallback_samples = route_counter[
            "verification_fallback_samples"
        ]

        direction_row = {
            "dataset": DATASET_NAMES[dataset],
            "dataset_code": dataset,
            "language": LANGUAGE_NAMES[language],
            "lang": language,
            "samples": samples,
            "claim_routed_samples": claim_routed,
            "claim_routed_rate_pct": (
                safe_div(claim_routed, samples) * 100
            ),
            "text_route_samples": route_counter[
                "text_route_samples"
            ],
            "evidence_conditioned_samples": evidence_samples,
            "evidence_conditioned_rate_pct": (
                safe_div(evidence_samples, samples) * 100
            ),
            "verification_fallback_samples": fallback_samples,
            "fallback_among_claim_routed_pct": (
                safe_div(
                    fallback_samples,
                    claim_routed,
                )
                * 100
            ),
            "candidate_claims": route_counter[
                "candidate_claims"
            ],
            "mean_claims_per_sample": safe_div(
                route_counter["candidate_claims"],
                samples,
            ),
            "verification_decisions": route_counter[
                "verified_claims"
            ],
            "supported_decisions": route_counter[
                "supported_decisions"
            ],
            "verification_pass_rate_pct": (
                safe_div(
                    route_counter[
                        "supported_decisions"
                    ],
                    route_counter[
                        "verified_claims"
                    ],
                )
                * 100
            ),
            "used_claims": route_counter[
                "used_claims"
            ],
            "prediction_file": str(item["path"]),
        }

        direction_rows.append(direction_row)

        dataset_route_accumulator[dataset].update(
            route_counter
        )

    # ---------------------------------------------------------
    # Deduplicated distribution
    # ---------------------------------------------------------
    dedup_type_counts = Counter()
    dedup_samples_by_dataset = Counter()

    for sample in dedup_samples.values():
        dataset = sample["dataset"]
        dedup_samples_by_dataset[dataset] += 1

        for claim in sample["claims"]:
            dedup_type_counts[
                canonical_claim_type(claim)
            ] += 1

    total_dedup_claims = sum(
        dedup_type_counts.values()
    )

    dedup_distribution_rows = []

    for claim_type in (
        *CANONICAL_TYPES,
        "unknown",
    ):
        count = dedup_type_counts[claim_type]

        dedup_distribution_rows.append(
            {
                "claim_type": TYPE_DISPLAY_NAMES[
                    claim_type
                ],
                "canonical_type": claim_type,
                "claim_count": count,
                "distribution_pct": (
                    safe_div(
                        count,
                        total_dedup_claims,
                    )
                    * 100
                ),
                "deduplicated_source_samples": len(
                    dedup_samples
                ),
            }
        )

    # ---------------------------------------------------------
    # Direction-instance type table
    # ---------------------------------------------------------
    total_extracted_instances = sum(
        type_stats[claim_type]["extracted"]
        for claim_type in type_stats
    )

    type_instance_rows = []

    for claim_type in (
        *CANONICAL_TYPES,
        "unknown",
    ):
        values = type_stats[claim_type]

        extracted = values["extracted"]
        decisions = values["verification_decisions"]
        supported = values["verified_supported"]
        rejected = values["verified_rejected"]
        used = values["used_for_translation"]

        type_instance_rows.append(
            {
                "claim_type": TYPE_DISPLAY_NAMES[
                    claim_type
                ],
                "canonical_type": claim_type,
                "extracted_claims": extracted,
                "distribution_pct": (
                    safe_div(
                        extracted,
                        total_extracted_instances,
                    )
                    * 100
                ),
                "verification_decisions": decisions,
                "verified_supported": supported,
                "verified_rejected": rejected,
                "verification_pass_rate_pct": (
                    safe_div(supported, decisions) * 100
                ),
                "used_for_translation": used,
                "use_rate_among_extracted_pct": (
                    safe_div(used, extracted) * 100
                ),
                "use_rate_among_supported_pct": (
                    safe_div(used, supported) * 100
                ),
            }
        )

    # ---------------------------------------------------------
    # Dataset-level routing
    # ---------------------------------------------------------
    dataset_route_rows = []

    for dataset in (
        "m3",
        "m30k",
        "vg",
    ):
        values = dataset_route_accumulator[dataset]

        samples = values["samples"]
        claim_routed = values["claim_routed_samples"]
        evidence_samples = values[
            "evidence_conditioned_samples"
        ]
        fallback_samples = values[
            "verification_fallback_samples"
        ]

        dataset_route_rows.append(
            {
                "dataset": DATASET_NAMES[dataset],
                "dataset_code": dataset,
                "directions": sum(
                    key[0] == dataset
                    for key in EXPECTED_RUNS
                ),
                "direction_instances": samples,
                "source_deduplicated_samples": (
                    dedup_samples_by_dataset[dataset]
                ),
                "claim_routed_samples": claim_routed,
                "claim_routed_rate_pct": (
                    safe_div(claim_routed, samples)
                    * 100
                ),
                "evidence_conditioned_samples": (
                    evidence_samples
                ),
                "evidence_conditioned_rate_pct": (
                    safe_div(
                        evidence_samples,
                        samples,
                    )
                    * 100
                ),
                "verification_fallback_samples": (
                    fallback_samples
                ),
                "fallback_among_claim_routed_pct": (
                    safe_div(
                        fallback_samples,
                        claim_routed,
                    )
                    * 100
                ),
                "candidate_claims": values[
                    "candidate_claims"
                ],
                "mean_claims_per_sample": safe_div(
                    values["candidate_claims"],
                    samples,
                ),
                "verification_pass_rate_pct": (
                    safe_div(
                        values["supported_decisions"],
                        values["verified_claims"],
                    )
                    * 100
                ),
            }
        )

    raw_mapping_rows = [
        {
            "raw_type": raw_type,
            "canonical_type": canonical_type,
            "count": count,
        }
        for (
            raw_type,
            canonical_type,
        ), count in sorted(
            raw_to_canonical.items(),
            key=lambda item: (
                item[0][1],
                item[0][0],
            ),
        )
    ]

    unknown_count = type_stats["unknown"]["extracted"]

    if (
        args.fail_on_unknown_type
        and unknown_count > 0
    ):
        raise RuntimeError(
            f"Found {unknown_count} extracted claims with "
            "unknown claim types. Inspect raw_claim_type_mapping.csv."
        )

    # ---------------------------------------------------------
    # Save CSV files
    # ---------------------------------------------------------
    write_csv(
        output_dir
        / "claim_type_distribution_deduplicated.csv",
        dedup_distribution_rows,
        [
            "claim_type",
            "canonical_type",
            "claim_count",
            "distribution_pct",
            "deduplicated_source_samples",
        ],
    )

    write_csv(
        output_dir
        / "claim_type_direction_instances.csv",
        type_instance_rows,
        [
            "claim_type",
            "canonical_type",
            "extracted_claims",
            "distribution_pct",
            "verification_decisions",
            "verified_supported",
            "verified_rejected",
            "verification_pass_rate_pct",
            "used_for_translation",
            "use_rate_among_extracted_pct",
            "use_rate_among_supported_pct",
        ],
    )

    write_csv(
        output_dir
        / "route_summary_per_direction.csv",
        direction_rows,
        list(direction_rows[0].keys()),
    )

    write_csv(
        output_dir
        / "route_summary_per_dataset.csv",
        dataset_route_rows,
        list(dataset_route_rows[0].keys()),
    )

    write_csv(
        output_dir
        / "raw_claim_type_mapping.csv",
        raw_mapping_rows,
        [
            "raw_type",
            "canonical_type",
            "count",
        ],
    )

    # ---------------------------------------------------------
    # Recommended compact paper table
    # Distribution is source-deduplicated.
    # Verification/use rates are direction-instance statistics.
    # ---------------------------------------------------------
    dedup_by_type = {
        row["canonical_type"]: row
        for row in dedup_distribution_rows
    }

    instance_by_type = {
        row["canonical_type"]: row
        for row in type_instance_rows
    }

    latex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrrr}",
        r"\hline",
        (
            r"Claim Type & Distribution "
            r"& Verified & Used \\"
        ),
        r"\hline",
    ]

    for claim_type in CANONICAL_TYPES:
        distribution = dedup_by_type[
            claim_type
        ]["distribution_pct"]

        pass_rate = instance_by_type[
            claim_type
        ]["verification_pass_rate_pct"]

        use_rate = instance_by_type[
            claim_type
        ]["use_rate_among_extracted_pct"]

        latex_lines.append(
            f"{TYPE_DISPLAY_NAMES[claim_type]} & "
            f"{distribution:.1f}\\% & "
            f"{pass_rate:.1f}\\% & "
            f"{use_rate:.1f}\\% \\\\"
        )

    latex_lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            (
                r"\caption{Distribution and utilization of "
                r"the four visual-claim types. Distribution "
                r"is computed after deduplicating shared "
                r"source--image pairs, while verification and "
                r"usage rates are computed over all translation "
                r"directions.}"
            ),
            r"\label{tab:claim_type_statistics}",
            r"\end{table}",
        ]
    )

    latex_path = (
        output_dir
        / "paper_claim_type_table.tex"
    )

    latex_path.write_text(
        "\n".join(latex_lines) + "\n",
        encoding="utf-8",
    )

    summary = {
        "scope": {
            "datasets": [
                DATASET_NAMES["m3"],
                DATASET_NAMES["m30k"],
                DATASET_NAMES["vg"],
            ],
            "translation_directions": len(
                EXPECTED_RUNS
            ),
            "direction_instances": sum(
                len(item["rows"])
                for item in selected.values()
            ),
            "source_deduplicated_samples": len(
                dedup_samples
            ),
            "source_claim_conflicts": (
                dedup_claim_conflicts
            ),
            "max_used_claims_per_sample": (
                args.max_used_claims
            ),
        },
        "selected_files": selection_manifest,
        "deduplicated_claim_distribution": (
            dedup_distribution_rows
        ),
        "direction_instance_claim_statistics": (
            type_instance_rows
        ),
        "route_summary_per_dataset": (
            dataset_route_rows
        ),
        "route_summary_per_direction": (
            direction_rows
        ),
        "unknown_extracted_claims": unknown_count,
    }

    summary_path = (
        output_dir
        / "claim_statistics_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ---------------------------------------------------------
    # Console summary
    # ---------------------------------------------------------
    print()
    print("=" * 94)
    print(
        "FOUR-TYPE VISUAL CLAIM STATISTICS "
        "(SOURCE-DEDUPLICATED DISTRIBUTION)"
    )
    print("=" * 94)
    print(
        f"{'Type':<14}"
        f"{'Count':>12}"
        f"{'Distribution':>18}"
        f"{'Verify Pass':>18}"
        f"{'Used/Extracted':>20}"
    )
    print("-" * 94)

    for claim_type in CANONICAL_TYPES:
        dedup_row = dedup_by_type[claim_type]
        instance_row = instance_by_type[claim_type]

        print(
            f"{TYPE_DISPLAY_NAMES[claim_type]:<14}"
            f"{dedup_row['claim_count']:>12d}"
            f"{dedup_row['distribution_pct']:>17.2f}%"
            f"{instance_row['verification_pass_rate_pct']:>17.2f}%"
            f"{instance_row['use_rate_among_extracted_pct']:>19.2f}%"
        )

    print("=" * 94)
    print(
        f"Source-deduplicated samples: {len(dedup_samples)}"
    )
    print(
        f"Direction instances: "
        f"{sum(len(item['rows']) for item in selected.values())}"
    )
    print(
        f"Unknown extracted claims: {unknown_count}"
    )
    print(
        f"Deduplication claim conflicts: "
        f"{dedup_claim_conflicts}"
    )
    print(f"[OUTPUT] {output_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
