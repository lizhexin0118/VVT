#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Strict, exact-path scoring for completed native-claim C/W/Z perturbation runs.

Included datasets:
  - M3-HI          : 674 native-claim examples
  - Multi30K-FR    : 880 native-claim examples

Included methods:
  - Full-VCVT
  - Always-Evidence

Included conditions:
  - Correct
  - Wrong
  - Zero

This script:
  1) binds only the four final experiment roots;
  2) excludes all smoke/debug artifacts;
  3) strictly validates sample IDs, source and reference alignment;
  4) computes BLEU, chrF++, local COMET;
  5) computes Correct→Wrong / Correct→Zero degradation;
  6) computes Full-VCVT robustness advantage over Always-Evidence;
  7) computes pair-level COMET bootstrap CIs;
  8) summarizes native-claim routing-related fields when available.

It never modifies any prediction file.
"""

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import sacrebleu


ROOT = Path("/path/to/VVT/outputs/visual_perturbation_v3")

SPECS = {
    "M3-HI": {
        "target_language": "Hindi",
        "target_code": "hi",
        "expected_rows": 674,
        "methods": {
            "Full-VCVT": ROOT / "m3_hi_full_vcvt_nativeclaim_cwz_gpu2_v1",
            "Always-Evidence": ROOT / "m3_hi_always_evidence_nativeclaim_cwz_gpu3_v1",
        },
    },
    "Multi30K-FR": {
        "target_language": "French",
        "target_code": "fr",
        "expected_rows": 880,
        "methods": {
            "Full-VCVT": ROOT / "m30k_fr_full_vcvt_nativeclaim_cwz_gpu0_v3",
            "Always-Evidence": ROOT / "m30k_fr_always_evidence_nativeclaim_cwz_gpu1_v3",
        },
    },
}

CONDITIONS = ["Correct", "Wrong", "Zero"]

FIELD_CANDIDATES = {
    "sample_id": [
        "sample_id",
        "id",
        "pair_id",
        "uid",
        "example_id",
    ],
    "prediction": [
        "prediction",
        "pred",
        "translation",
        "generated_text",
        "output_text",
        "output",
    ],
    "reference": [
        "ref_text",
        "target_text",
        "reference",
        "target",
        "tgt",
        "gold",
    ],
    "source": [
        "src_text",
        "source_text",
        "source",
        "src",
        "input_text",
        "english_text",
        "en",
        "text",
    ],
}


def log(tag: str, *values: Any) -> None:
    print(f"[{tag}]", *values, flush=True)


def json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported JSON type: {type(value).__name__}")


def json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=json_default,
        ),
        encoding="utf-8",
    )


def select_field(row: Dict[str, Any], field_type: str) -> str:
    for key in FIELD_CANDIDATES[field_type]:
        if key in row:
            return key

    keys = sorted(row.keys())

    raise RuntimeError(
        f"Could not resolve {field_type} field. "
        f"Candidates={FIELD_CANDIDATES[field_type]} ; "
        f"available_keys={keys}"
    )


def as_nonempty_string(
    value: Any,
    field_name: str,
    path: Path,
    line_no: int,
) -> str:
    if not isinstance(value, str):
        raise RuntimeError(
            f"Non-string {field_name} in {path} line={line_no}: "
            f"type={type(value).__name__}"
        )

    text = value.strip()

    if not text:
        raise RuntimeError(
            f"Empty {field_name} in {path} line={line_no}"
        )

    return text


def load_prediction_file(
    path: Path,
    expected_rows: int,
) -> Dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"Missing prediction file: {path}")

    records: List[Dict[str, Any]] = []
    selected_fields: Dict[str, str] = {}

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            raw_line = raw_line.strip()

            if not raw_line:
                continue

            try:
                row = json.loads(raw_line)
            except Exception as exc:
                raise RuntimeError(
                    f"JSON parse failure in {path} line={line_no}: {exc}"
                ) from exc

            if not isinstance(row, dict):
                raise RuntimeError(
                    f"Non-object JSON row in {path} line={line_no}"
                )

            if not selected_fields:
                selected_fields = {
                    key: select_field(row, key)
                    for key in [
                        "sample_id",
                        "prediction",
                        "reference",
                        "source",
                    ]
                }

            for required_key, actual_key in selected_fields.items():
                if actual_key not in row:
                    raise RuntimeError(
                        f"Missing resolved field {actual_key!r} "
                        f"for {required_key} in {path} line={line_no}"
                    )

            sample_id = as_nonempty_string(
                str(row[selected_fields["sample_id"]]),
                "sample_id",
                path,
                line_no,
            )

            prediction = as_nonempty_string(
                row[selected_fields["prediction"]],
                "prediction",
                path,
                line_no,
            )

            reference = as_nonempty_string(
                row[selected_fields["reference"]],
                "reference",
                path,
                line_no,
            )

            source = as_nonempty_string(
                row[selected_fields["source"]],
                "source",
                path,
                line_no,
            )

            records.append(
                {
                    "sample_id": sample_id,
                    "prediction": prediction,
                    "reference": reference,
                    "source": source,
                    "raw": row,
                }
            )

    if len(records) != expected_rows:
        raise RuntimeError(
            f"Unexpected row count for {path}: "
            f"expected={expected_rows}, got={len(records)}"
        )

    ids = [record["sample_id"] for record in records]

    if len(set(ids)) != len(ids):
        duplicate_counter = Counter(ids)
        duplicated = [
            item
            for item, count in duplicate_counter.items()
            if count > 1
        ][:10]

        raise RuntimeError(
            f"Duplicate sample IDs in {path}: examples={duplicated}"
        )

    return {
        "path": str(path),
        "records": records,
        "fields": selected_fields,
        "rows": len(records),
    }


def first_sequence_mismatch(
    values_a: List[Any],
    values_b: List[Any],
) -> Tuple[int, Any, Any]:
    for index, (value_a, value_b) in enumerate(
        zip(values_a, values_b),
        start=1,
    ):
        if value_a != value_b:
            return index, value_a, value_b

    return -1, None, None


def require_aligned(
    left: Dict[str, Any],
    right: Dict[str, Any],
    label: str,
) -> None:
    left_records = left["records"]
    right_records = right["records"]

    if len(left_records) != len(right_records):
        raise RuntimeError(
            f"{label}: row count mismatch: "
            f"{len(left_records)} != {len(right_records)}"
        )

    for field in ["sample_id", "source", "reference"]:
        left_values = [
            record[field]
            for record in left_records
        ]

        right_values = [
            record[field]
            for record in right_records
        ]

        if left_values != right_values:
            index, value_left, value_right = first_sequence_mismatch(
                left_values,
                right_values,
            )

            raise RuntimeError(
                f"{label}: {field} mismatch at row={index}; "
                f"left={value_left!r}; right={value_right!r}"
            )


def mean_words(texts: List[str]) -> float:
    if not texts:
        return 0.0

    return float(
        np.mean(
            [
                len(text.split())
                for text in texts
            ]
        )
    )


def compute_bleu_chrf(records: List[Dict[str, Any]]) -> Dict[str, float]:
    predictions = [
        record["prediction"]
        for record in records
    ]

    references = [
        record["reference"]
        for record in records
    ]

    bleu = sacrebleu.corpus_bleu(
        predictions,
        [references],
        tokenize="13a",
    ).score

    chrfpp = sacrebleu.corpus_chrf(
        predictions,
        [references],
        word_order=2,
    ).score

    return {
        "bleu": float(bleu),
        "chrfpp": float(chrfpp),
    }


def extract_comet_result(
    result: Any,
    expected_rows: int,
) -> Tuple[float, List[float]]:
    if hasattr(result, "system_score"):
        system_score = float(result.system_score)
    elif isinstance(result, dict) and "system_score" in result:
        system_score = float(result["system_score"])
    else:
        raise RuntimeError(
            "COMET result has no system_score field"
        )

    if hasattr(result, "scores"):
        raw_scores = result.scores
    elif isinstance(result, dict) and "scores" in result:
        raw_scores = result["scores"]
    else:
        raise RuntimeError(
            "COMET result has no segment scores field"
        )

    scores = [
        float(score)
        for score in raw_scores
    ]

    if len(scores) != expected_rows:
        raise RuntimeError(
            f"COMET segment count mismatch: "
            f"expected={expected_rows}, got={len(scores)}"
        )

    return system_score, scores


def run_comet(
    model: Any,
    records: List[Dict[str, Any]],
    batch_size: int,
    gpus: int,
) -> Tuple[float, List[float]]:
    data = [
        {
            "src": record["source"],
            "mt": record["prediction"],
            "ref": record["reference"],
        }
        for record in records
    ]

    result = model.predict(
        data,
        batch_size=batch_size,
        gpus=gpus,
    )

    return extract_comet_result(
        result,
        expected_rows=len(records),
    )


def int_or_none(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)

    if isinstance(value, int):
        return value

    if isinstance(value, float):
        if math.isfinite(value):
            return int(value)

    if isinstance(value, str):
        try:
            return int(value.strip())
        except Exception:
            return None

    return None


def count_value(
    row: Dict[str, Any],
    numeric_key: str,
    list_key: str,
) -> Any:
    numeric = int_or_none(row.get(numeric_key))

    if numeric is not None:
        return max(0, numeric)

    value = row.get(list_key)

    if isinstance(value, list):
        return len(value)

    if isinstance(value, dict):
        return len(value)

    return None


def route_summary(
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    modes: Counter = Counter()

    claim_counts: List[int] = []
    supported_claim_counts: List[int] = []

    fallback_counter: Counter = Counter()
    reject_counter: Counter = Counter()

    for record in records:
        row = record["raw"]

        mode = row.get("claim_mode")

        if mode is not None:
            modes[str(mode)] += 1

        claims = count_value(
            row,
            "num_claims",
            "claims",
        )

        supported = count_value(
            row,
            "num_supported_claims",
            "supported_claims",
        )

        if claims is not None:
            claim_counts.append(claims)

        if supported is not None:
            supported_claim_counts.append(supported)

        for key in [
            "fallback",
            "fallback_reason",
            "route",
            "route_reason",
            "reject_reason",
            "rejected",
            "evidence_decision",
            "evidence_admission",
        ]:
            if key in row and row[key] is not None:
                value = row[key]

                if "fallback" in key or "route" in key:
                    fallback_counter[f"{key}={value}"] += 1

                if "reject" in key:
                    reject_counter[f"{key}={value}"] += 1

    output: Dict[str, Any] = {
        "rows": len(records),
        "claim_mode_distribution": dict(
            sorted(modes.items())
        ),
        "fallback_or_route_distribution": dict(
            sorted(fallback_counter.items())
        ),
        "reject_distribution": dict(
            sorted(reject_counter.items())
        ),
    }

    if claim_counts:
        output["mean_num_claims"] = float(np.mean(claim_counts))
        output["claim_positive_rate"] = float(
            np.mean(
                [
                    count > 0
                    for count in claim_counts
                ]
            )
        )
        output["total_num_claims"] = int(sum(claim_counts))

    if supported_claim_counts:
        output["mean_num_supported_claims"] = float(
            np.mean(supported_claim_counts)
        )
        output["supported_positive_rate"] = float(
            np.mean(
                [
                    count > 0
                    for count in supported_claim_counts
                ]
            )
        )
        output["total_num_supported_claims"] = int(
            sum(supported_claim_counts)
        )

    if claim_counts and supported_claim_counts:
        total_claims = int(sum(claim_counts))
        total_supported = int(sum(supported_claim_counts))

        if total_claims > 0:
            output["supported_claim_fraction"] = (
                total_supported / total_claims
            )

    return output


def bootstrap_mean_ci(
    values: np.ndarray,
    n_samples: int,
    seed: int,
) -> Dict[str, float]:
    if values.ndim != 1:
        raise RuntimeError(
            f"Expected a 1D vector, got shape={values.shape}"
        )

    if len(values) == 0:
        raise RuntimeError(
            "Cannot bootstrap an empty vector"
        )

    rng = np.random.default_rng(seed)

    means = np.empty(
        n_samples,
        dtype=np.float64,
    )

    n = len(values)

    for index in range(n_samples):
        sampled_indices = rng.integers(
            0,
            n,
            size=n,
        )

        means[index] = float(
            np.mean(values[sampled_indices])
        )

    return {
        "mean": float(np.mean(values)),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "probability_positive": float(
            np.mean(means > 0.0)
        ),
    }


def write_csv(
    path: Path,
    rows: List[Dict[str, Any]],
) -> None:
    if not rows:
        raise RuntimeError(
            f"Refusing to write empty CSV: {path}"
        )

    fieldnames: List[str] = []

    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in rows:
            normalized = {}

            for key in fieldnames:
                value = row.get(key, "")

                if isinstance(
                    value,
                    (dict, list),
                ):
                    value = json.dumps(
                        value,
                        ensure_ascii=False,
                    )

                normalized[key] = value

            writer.writerow(normalized)


def write_markdown(
    path: Path,
    condition_rows: List[Dict[str, Any]],
    perturbation_rows: List[Dict[str, Any]],
    comparison_rows: List[Dict[str, Any]],
) -> None:
    lines: List[str] = []

    lines.append("# Native-Claim C/W/Z Perturbation Statistics")
    lines.append("")
    lines.append(
        "Protocol: native-claim subsets only; smoke outputs are excluded."
    )
    lines.append("")
    lines.append(
        "Metric protocol: sacreBLEU BLEU(tokenize=13a), "
        "sacreBLEU chrF++(word_order=2), "
        "local patched WMT22 COMET-DA."
    )
    lines.append("")

    lines.append("## Condition-level quality")
    lines.append("")
    lines.append(
        "| Dataset | Method | Condition | Rows | BLEU | chrF++ | COMET ×100 |"
    )
    lines.append(
        "| --- | --- | --- | ---: | ---: | ---: | ---: |"
    )

    for row in condition_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["dataset"],
                    row["method"],
                    row["condition"],
                    str(row["rows"]),
                    f"{row['bleu']:.4f}",
                    f"{row['chrfpp']:.4f}",
                    f"{row['comet_x100']:.4f}",
                ]
            )
            + " |"
        )

    lines.append("")
    lines.append("## Visual perturbation robustness")
    lines.append("")
    lines.append(
        "| Dataset | Method | Perturbation | BLEU Drop | chrF++ Drop | "
        "COMET Drop ×100 | COMET 95% CI | Same output rate |"
    )
    lines.append(
        "| --- | --- | --- | ---: | ---: | ---: | --- | ---: |"
    )

    for row in perturbation_rows:
        ci = (
            f"[{row['comet_drop_ci95_low_x100']:.4f}, "
            f"{row['comet_drop_ci95_high_x100']:.4f}]"
        )

        lines.append(
            "| "
            + " | ".join(
                [
                    row["dataset"],
                    row["method"],
                    row["perturbation"],
                    f"{row['bleu_drop']:.4f}",
                    f"{row['chrfpp_drop']:.4f}",
                    f"{row['comet_drop_x100']:.4f}",
                    ci,
                    f"{row['same_translation_rate']:.4f}",
                ]
            )
            + " |"
        )

    lines.append("")
    lines.append("## Full VCVT relative to Always Evidence")
    lines.append("")
    lines.append(
        "Positive robustness advantage means Full VCVT has a smaller "
        "quality drop under the corresponding visual perturbation."
    )
    lines.append("")
    lines.append(
        "| Dataset | Perturbation | Full−Always Correct COMET ×100 | "
        "Robustness advantage ×100 | 95% CI |"
    )
    lines.append(
        "| --- | --- | ---: | ---: | --- |"
    )

    for row in comparison_rows:
        ci = (
            f"[{row['robustness_advantage_ci95_low_x100']:.4f}, "
            f"{row['robustness_advantage_ci95_high_x100']:.4f}]"
        )

        lines.append(
            "| "
            + " | ".join(
                [
                    row["dataset"],
                    row["perturbation"],
                    f"{row['correct_comet_delta_full_minus_always_x100']:.4f}",
                    f"{row['robustness_advantage_comet_x100']:.4f}",
                    ci,
                ]
            )
            + " |"
        )

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    parser.add_argument(
        "--comet-checkpoint",
        required=True,
    )

    parser.add_argument(
        "--comet-batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--comet-gpus",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    comet_checkpoint = Path(args.comet_checkpoint).resolve()

    if not comet_checkpoint.is_file():
        raise RuntimeError(
            f"Missing local COMET checkpoint: {comet_checkpoint}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    log("OUTPUT_DIR", output_dir)
    log("COMET_CHECKPOINT", comet_checkpoint)
    log("BOOTSTRAP_SAMPLES", args.bootstrap_samples)

    bundles: Dict[
        Tuple[str, str, str],
        Dict[str, Any],
    ] = {}

    # ------------------------------------------------------------------
    # A. Exact file loading; no recursive scans and no smoke files.
    # ------------------------------------------------------------------
    for dataset, spec in SPECS.items():
        expected_rows = int(spec["expected_rows"])

        for method, method_root in spec["methods"].items():
            for condition in CONDITIONS:
                lower_condition = condition.lower()

                path = (
                    method_root
                    / lower_condition
                    / "pred.jsonl"
                )

                bundle = load_prediction_file(
                    path=path,
                    expected_rows=expected_rows,
                )

                bundles[
                    (
                        dataset,
                        method,
                        condition,
                    )
                ] = bundle

                log(
                    "LOADED",
                    f"dataset={dataset}",
                    f"method={method}",
                    f"condition={condition}",
                    f"rows={bundle['rows']}",
                    f"path={path}",
                )

    # ------------------------------------------------------------------
    # B. Strict C/W/Z pairing validation, then cross-method validation.
    # ------------------------------------------------------------------
    for dataset in SPECS:
        for method in [
            "Full-VCVT",
            "Always-Evidence",
        ]:
            correct = bundles[
                (
                    dataset,
                    method,
                    "Correct",
                )
            ]

            wrong = bundles[
                (
                    dataset,
                    method,
                    "Wrong",
                )
            ]

            zero = bundles[
                (
                    dataset,
                    method,
                    "Zero",
                )
            ]

            require_aligned(
                correct,
                wrong,
                f"{dataset}/{method}: Correct vs Wrong",
            )

            require_aligned(
                correct,
                zero,
                f"{dataset}/{method}: Correct vs Zero",
            )

            log(
                "PAIR_OK",
                f"dataset={dataset}",
                f"method={method}",
                "C/W/Z IDs, sources, references are aligned",
            )

        full_correct = bundles[
            (
                dataset,
                "Full-VCVT",
                "Correct",
            )
        ]

        always_correct = bundles[
            (
                dataset,
                "Always-Evidence",
                "Correct",
            )
        ]

        require_aligned(
            full_correct,
            always_correct,
            f"{dataset}: Full-VCVT vs Always-Evidence",
        )

        log(
            "CROSS_METHOD_OK",
            f"dataset={dataset}",
            "Full-VCVT and Always-Evidence share the exact native-claim set",
        )

    # ------------------------------------------------------------------
    # C. Load only local COMET checkpoint.
    # ------------------------------------------------------------------
    os.environ.setdefault(
        "HF_HUB_OFFLINE",
        "1",
    )

    os.environ.setdefault(
        "TRANSFORMERS_OFFLINE",
        "1",
    )

    try:
        from comet import load_from_checkpoint
    except Exception as exc:
        raise RuntimeError(
            "Could not import COMET from the active environment"
        ) from exc

    log("COMET", "Loading local checkpoint")

    comet_model = load_from_checkpoint(
        str(comet_checkpoint)
    )

    # ------------------------------------------------------------------
    # D. Condition-level metrics.
    # ------------------------------------------------------------------
    condition_rows: List[Dict[str, Any]] = []
    comet_scores: Dict[
        Tuple[str, str, str],
        np.ndarray,
    ] = {}

    metric_map: Dict[
        Tuple[str, str, str],
        Dict[str, Any],
    ] = {}

    route_rows: List[Dict[str, Any]] = []

    for dataset, spec in SPECS.items():
        for method in [
            "Full-VCT",
            "Always-Evidence",
        ]:
            pass

        for method in [
            "Full-VCVT",
            "Always-Evidence",
        ]:
            for condition in CONDITIONS:
                key = (
                    dataset,
                    method,
                    condition,
                )

                bundle = bundles[key]
                records = bundle["records"]

                corpus_metrics = compute_bleu_chrf(
                    records
                )

                log(
                    "COMET_START",
                    f"dataset={dataset}",
                    f"method={method}",
                    f"condition={condition}",
                    f"rows={len(records)}",
                )

                comet_system, segment_scores = run_comet(
                    model=comet_model,
                    records=records,
                    batch_size=int(
                        args.comet_batch_size
                    ),
                    gpus=int(args.comet_gpus),
                )

                comet_scores[key] = np.asarray(
                    segment_scores,
                    dtype=np.float64,
                )

                row = {
                    "dataset": dataset,
                    "target_language": spec[
                        "target_language"
                    ],
                    "target_code": spec[
                        "target_code"
                    ],
                    "method": method,
                    "condition": condition,
                    "rows": len(records),
                    "prediction_path": bundle["path"],
                    "prediction_field": bundle["fields"][
                        "prediction"
                    ],
                    "reference_field": bundle["fields"][
                        "reference"
                    ],
                    "source_field": bundle["fields"][
                        "source"
                    ],
                    "bleu": corpus_metrics["bleu"],
                    "chrfpp": corpus_metrics["chrfpp"],
                    "comet": float(comet_system),
                    "comet_x100": float(
                        comet_system * 100.0
                    ),
                    "mean_prediction_words": mean_words(
                        [
                            record["prediction"]
                            for record in records
                        ]
                    ),
                    "mean_reference_words": mean_words(
                        [
                            record["reference"]
                            for record in records
                        ]
                    ),
                }

                condition_rows.append(row)
                metric_map[key] = row

                route = route_summary(records)

                route_rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "condition": condition,
                        **route,
                    }
                )

                log(
                    "METRIC",
                    f"dataset={dataset}",
                    f"method={method}",
                    f"condition={condition}",
                    f"BLEU={row['bleu']:.4f}",
                    f"chrFpp={row['chrfpp']:.4f}",
                    f"COMETx100={row['comet_x100']:.4f}",
                )

    # ------------------------------------------------------------------
    # E. Correct→Wrong / Correct→Zero degradation.
    # ------------------------------------------------------------------
    perturbation_rows: List[Dict[str, Any]] = []

    for dataset in SPECS:
        for method in [
            "Full-VCVT",
            "Always-Evidence",
        ]:
            correct_key = (
                dataset,
                method,
                "Correct",
            )

            correct_metrics = metric_map[
                correct_key
            ]

            correct_records = bundles[
                correct_key
            ]["records"]

            correct_predictions = [
                record["prediction"]
                for record in correct_records
            ]

            for perturbation in [
                "Wrong",
                "Zero",
            ]:
                perturbation_key = (
                    dataset,
                    method,
                    perturbation,
                )

                perturbation_metrics = metric_map[
                    perturbation_key
                ]

                perturbation_records = bundles[
                    perturbation_key
                ]["records"]

                perturbation_predictions = [
                    record["prediction"]
                    for record in perturbation_records
                ]

                same_translation_rate = float(
                    np.mean(
                        [
                            correct_prediction
                            == perturbation_prediction
                            for (
                                correct_prediction,
                                perturbation_prediction,
                            ) in zip(
                                correct_predictions,
                                perturbation_predictions,
                            )
                        ]
                    )
                )

                comet_delta = (
                    comet_scores[correct_key]
                    - comet_scores[
                        perturbation_key
                    ]
                )

                comet_ci = bootstrap_mean_ci(
                    values=comet_delta,
                    n_samples=int(
                        args.bootstrap_samples
                    ),
                    seed=(
                        int(args.seed)
                        + (
                            1000
                            if method == "Full-VCVT"
                            else 2000
                        )
                        + (
                            10
                            if perturbation == "Wrong"
                            else 20
                        )
                    ),
                )

                perturbation_rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "perturbation": (
                            f"Correct_to_{perturbation}"
                        ),
                        "rows": len(correct_records),
                        "bleu_correct": correct_metrics[
                            "bleu"
                        ],
                        "bleu_perturbed": perturbation_metrics[
                            "bleu"
                        ],
                        "bleu_drop": (
                            correct_metrics["bleu"]
                            - perturbation_metrics["bleu"]
                        ),
                        "chrfpp_correct": correct_metrics[
                            "chrfpp"
                        ],
                        "chrfpp_perturbed": perturbation_metrics[
                            "chrfpp"
                        ],
                        "chrfpp_drop": (
                            correct_metrics["chrfpp"]
                            - perturbation_metrics[
                                "chrfpp"
                            ]
                        ),
                        "comet_correct": correct_metrics[
                            "comet"
                        ],
                        "comet_perturbed": perturbation_metrics[
                            "comet"
                        ],
                        "comet_drop": float(
                            comet_ci["mean"]
                        ),
                        "comet_drop_x100": float(
                            comet_ci["mean"] * 100.0
                        ),
                        "comet_drop_ci95_low": float(
                            comet_ci["ci95_low"]
                        ),
                        "comet_drop_ci95_high": float(
                            comet_ci["ci95_high"]
                        ),
                        "comet_drop_ci95_low_x100": float(
                            comet_ci["ci95_low"] * 100.0
                        ),
                        "comet_drop_ci95_high_x100": float(
                            comet_ci["ci95_high"] * 100.0
                        ),
                        "comet_drop_probability_positive": float(
                            comet_ci[
                                "probability_positive"
                            ]
                        ),
                        "same_translation_rate": (
                            same_translation_rate
                        ),
                        "changed_translation_rate": float(
                            1.0 - same_translation_rate
                        ),
                    }
                )

    # ------------------------------------------------------------------
    # F. Full-VCVT relative to Always-Evidence.
    # Positive advantage = Full has smaller C→P quality drop.
    # ------------------------------------------------------------------
    comparison_rows: List[Dict[str, Any]] = []

    for dataset in SPECS:
        for perturbation in [
            "Wrong",
            "Zero",
        ]:
            full_correct_key = (
                dataset,
                "Full-VCVT",
                "Correct",
            )

            full_perturbed_key = (
                dataset,
                "Full-VCVT",
                perturbation,
            )

            always_correct_key = (
                dataset,
                "Always-Evidence",
                "Correct",
            )

            always_perturbed_key = (
                dataset,
                "Always-Evidence",
                perturbation,
            )

            full_correct = metric_map[
                full_correct_key
            ]

            full_perturbed = metric_map[
                full_perturbed_key
            ]

            always_correct = metric_map[
                always_correct_key
            ]

            always_perturbed = metric_map[
                always_perturbed_key
            ]

            full_drop = (
                comet_scores[full_correct_key]
                - comet_scores[
                    full_perturbed_key
                ]
            )

            always_drop = (
                comet_scores[always_correct_key]
                - comet_scores[
                    always_perturbed_key
                ]
            )

            robustness_advantage = (
                always_drop - full_drop
            )

            advantage_ci = bootstrap_mean_ci(
                values=robustness_advantage,
                n_samples=int(
                    args.bootstrap_samples
                ),
                seed=(
                    int(args.seed)
                    + (
                        3000
                        if perturbation == "Wrong"
                        else 4000
                    )
                ),
            )

            comparison_rows.append(
                {
                    "dataset": dataset,
                    "perturbation": (
                        f"Correct_to_{perturbation}"
                    ),
                    "rows": int(
                        SPECS[dataset][
                            "expected_rows"
                        ]
                    ),
                    "correct_bleu_delta_full_minus_always": (
                        full_correct["bleu"]
                        - always_correct["bleu"]
                    ),
                    "correct_chrfpp_delta_full_minus_always": (
                        full_correct["chrfpp"]
                        - always_correct[
                            "chrfpp"
                        ]
                    ),
                    "correct_comet_delta_full_minus_always": (
                        full_correct["comet"]
                        - always_correct[
                            "comet"
                        ]
                    ),
                    "correct_comet_delta_full_minus_always_x100": (
                        (
                            full_correct["comet"]
                            - always_correct[
                                "comet"
                            ]
                        )
                        * 100.0
                    ),
                    "robustness_advantage_bleu": (
                        (
                            always_correct["bleu"]
                            - always_perturbed[
                                "bleu"
                            ]
                        )
                        - (
                            full_correct["bleu"]
                            - full_perturbed[
                                "bleu"
                            ]
                        )
                    ),
                    "robustness_advantage_chrfpp": (
                        (
                            always_correct["chrfpp"]
                            - always_perturbed[
                                "chrfpp"
                            ]
                        )
                        - (
                            full_correct["chrfpp"]
                            - full_perturbed[
                                "chrfpp"
                            ]
                        )
                    ),
                    "robustness_advantage_comet": float(
                        advantage_ci["mean"]
                    ),
                    "robustness_advantage_comet_x100": float(
                        advantage_ci["mean"] * 100.0
                    ),
                    "robustness_advantage_ci95_low": float(
                        advantage_ci["ci95_low"]
                    ),
                    "robustness_advantage_ci95_high": float(
                        advantage_ci["ci95_high"]
                    ),
                    "robustness_advantage_ci95_low_x100": float(
                        advantage_ci["ci95_low"] * 100.0
                    ),
                    "robustness_advantage_ci95_high_x100": float(
                        advantage_ci["ci95_high"] * 100.0
                    ),
                    "robustness_advantage_probability_positive": float(
                        advantage_ci[
                            "probability_positive"
                        ]
                    ),
                }
            )

    # ------------------------------------------------------------------
    # G. Save outputs.
    # ------------------------------------------------------------------
    condition_csv = (
        output_dir
        / "condition_metrics_bleu_chrfpp_comet.csv"
    )

    perturbation_csv = (
        output_dir
        / "cwz_perturbation_robustness.csv"
    )

    comparison_csv = (
        output_dir
        / "full_vcvt_vs_always_evidence.csv"
    )

    route_csv = (
        output_dir
        / "nativeclaim_route_summary.csv"
    )

    summary_json = (
        output_dir
        / "nativeclaim_cwz_summary.json"
    )

    report_md = (
        output_dir
        / "nativeclaim_cwz_report.md"
    )

    write_csv(condition_csv, condition_rows)
    write_csv(perturbation_csv, perturbation_rows)
    write_csv(comparison_csv, comparison_rows)
    write_csv(route_csv, route_rows)

    summary = {
        "protocol": {
            "subset": (
                "native-claim evaluation subset only"
            ),
            "smoke_outputs_included": False,
            "metrics": {
                "bleu": (
                    "sacreBLEU BLEU(tokenize=13a)"
                ),
                "chrfpp": (
                    "sacreBLEU chrF(word_order=2)"
                ),
                "comet": (
                    "local patched WMT22 COMET-DA"
                ),
            },
            "bootstrap": {
                "unit": (
                    "paired sentence-level COMET difference"
                ),
                "samples": int(
                    args.bootstrap_samples
                ),
                "seed": int(args.seed),
            },
        },
        "experiment_roots": {
            dataset: {
                "expected_rows": spec[
                    "expected_rows"
                ],
                "methods": {
                    method: str(method_root)
                    for method, method_root in spec[
                        "methods"
                    ].items()
                },
            }
            for dataset, spec in SPECS.items()
        },
        "condition_metrics": condition_rows,
        "perturbation_robustness": perturbation_rows,
        "method_comparison": comparison_rows,
        "route_summary": route_rows,
    }

    json_dump(summary_json, summary)

    write_markdown(
        report_md,
        condition_rows,
        perturbation_rows,
        comparison_rows,
    )

    log("DONE", "Strict native-claim scoring completed")
    log("CONDITION_CSV", condition_csv)
    log("PERTURBATION_CSV", perturbation_csv)
    log("COMPARISON_CSV", comparison_csv)
    log("ROUTE_CSV", route_csv)
    log("SUMMARY_JSON", summary_json)
    log("REPORT_MD", report_md)


if __name__ == "__main__":
    main()
