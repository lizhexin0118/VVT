#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Strict Image-text-SFT native-claim C/W/Z scorer.

Datasets:
  - M3-HI      : expected 674 rows
  - Multi30K-FR: expected 880 rows

This script:
  1. discovers final Image-text-SFT C/W/Z predictions only;
  2. excludes smoke/debug/error artifacts;
  3. validates C/W/Z pairing;
  4. validates the exact subset against Full VCVT Correct outputs;
  5. computes BLEU / chrF++ / local WMT22 COMET;
  6. computes Correct→Wrong / Correct→Zero robustness statistics;
  7. saves CSV / JSON / Markdown reports.

No prediction file is modified.
"""

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import sacrebleu


ROOT = Path("/path/to/VVT/outputs/visual_perturbation_v3")

SPECS = {
    "M3-HI": {
        "expected_rows": 674,
        "target_language": "Hindi",
        "target_code": "hi",
        "full_vcvt_correct": (
            ROOT
            / "m3_hi_full_vcvt_nativeclaim_cwz_gpu2_v1"
            / "correct"
            / "pred.jsonl"
        ),
    },
    "Multi30K-FR": {
        "expected_rows": 880,
        "target_language": "French",
        "target_code": "fr",
        "full_vcvt_correct": (
            ROOT
            / "m30k_fr_full_vcvt_nativeclaim_cwz_gpu0_v3"
            / "correct"
            / "pred.jsonl"
        ),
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

    raise TypeError(
        f"Unsupported JSON type: {type(value).__name__}"
    )


def save_json(path: Path, obj: Any) -> None:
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


def detect_dataset(relative_path: str) -> str:
    relative_path = relative_path.lower()

    if "m3_hi" in relative_path or "m3-hi" in relative_path:
        return "M3-HI"

    if (
        "m30k_fr" in relative_path
        or "m30k-fr" in relative_path
        or "multi30k_fr" in relative_path
        or "multi30k-fr" in relative_path
    ):
        return "Multi30K-FR"

    return "unknown"


def detect_condition(path: Path) -> str:
    parts = [part.lower() for part in path.parts]

    if "correct" in parts:
        return "Correct"

    if "wrong" in parts:
        return "Wrong"

    if "zero" in parts:
        return "Zero"

    return "unknown"


def is_image_text_sft_path(relative_path: str) -> bool:
    value = relative_path.lower()

    candidates = [
        "image_text_sft",
        "image-text-sft",
        "image_text-sft",
        "image-text_sft",
        "imagetextsft",
    ]

    return any(token in value for token in candidates)


def is_excluded_path(relative_path: str) -> bool:
    value = relative_path.lower()

    excluded_tokens = [
        "/smoke",
        "smoke_",
        "_smoke",
        "/debug",
        "debug_",
        "_debug",
        "errors.jsonl",
        "/errors/",
        "_audit",
        "/audit/",
        "artifact_audit",
    ]

    return any(token in value for token in excluded_tokens)


def discover_predictions(
    root: Path,
    output_dir: Path,
) -> Dict[Tuple[str, str], List[Path]]:
    discovered: Dict[Tuple[str, str], List[Path]] = defaultdict(list)

    for path in sorted(root.rglob("*.jsonl")):
        if output_dir in path.parents:
            continue

        if path.name not in {"pred.jsonl", "predictions.jsonl"}:
            continue

        relative_path = path.relative_to(root).as_posix()

        if not is_image_text_sft_path(relative_path):
            continue

        if is_excluded_path(relative_path):
            continue

        dataset = detect_dataset(relative_path)
        condition = detect_condition(path)

        if dataset == "unknown" or condition == "unknown":
            continue

        discovered[(dataset, condition)].append(path)

    return discovered


def show_discovery(
    discovered: Dict[Tuple[str, str], List[Path]],
) -> None:
    print("=" * 140)
    print("[IMAGE-TEXT-SFT DISCOVERY]")
    print("=" * 140)

    for dataset in SPECS:
        for condition in CONDITIONS:
            paths = discovered.get((dataset, condition), [])

            print(
                f"[DISCOVER] dataset={dataset} "
                f"condition={condition} "
                f"count={len(paths)}"
            )

            for path in paths:
                print(f"  - {path}")

    print("=" * 140)


def resolve_field(
    row: Dict[str, Any],
    field_type: str,
) -> str:
    for key in FIELD_CANDIDATES[field_type]:
        if key in row:
            return key

    raise RuntimeError(
        f"Cannot resolve {field_type}. "
        f"Available keys={sorted(row.keys())}"
    )


def require_text(
    value: Any,
    field_name: str,
    path: Path,
    line_number: int,
) -> str:
    if not isinstance(value, str):
        raise RuntimeError(
            f"Non-string {field_name} in {path} "
            f"line={line_number}: {type(value).__name__}"
        )

    value = value.strip()

    if not value:
        raise RuntimeError(
            f"Empty {field_name} in {path} "
            f"line={line_number}"
        )

    return value


def load_predictions(
    path: Path,
    expected_rows: int,
) -> Dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"Missing prediction file: {path}")

    fields = None
    records: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()

            if not line:
                continue

            row = json.loads(line)

            if not isinstance(row, dict):
                raise RuntimeError(
                    f"Non-dict JSON line in {path} "
                    f"line={line_number}"
                )

            if fields is None:
                fields = {
                    "sample_id": resolve_field(row, "sample_id"),
                    "prediction": resolve_field(row, "prediction"),
                    "reference": resolve_field(row, "reference"),
                    "source": resolve_field(row, "source"),
                }

            sample_id = require_text(
                str(row[fields["sample_id"]]),
                "sample_id",
                path,
                line_number,
            )

            prediction = require_text(
                row[fields["prediction"]],
                "prediction",
                path,
                line_number,
            )

            reference = require_text(
                row[fields["reference"]],
                "reference",
                path,
                line_number,
            )

            source = require_text(
                row[fields["source"]],
                "source",
                path,
                line_number,
            )

            records.append(
                {
                    "sample_id": sample_id,
                    "prediction": prediction,
                    "reference": reference,
                    "source": source,
                }
            )

    if fields is None:
        raise RuntimeError(f"Empty prediction file: {path}")

    if len(records) != expected_rows:
        raise RuntimeError(
            f"Unexpected row count for {path}: "
            f"expected={expected_rows}, got={len(records)}"
        )

    sample_ids = [row["sample_id"] for row in records]

    if len(set(sample_ids)) != len(sample_ids):
        duplicates = [
            sample_id
            for sample_id, count in Counter(sample_ids).items()
            if count > 1
        ][:10]

        raise RuntimeError(
            f"Duplicate sample IDs in {path}: {duplicates}"
        )

    return {
        "path": str(path),
        "fields": fields,
        "records": records,
        "rows": len(records),
    }


def check_alignment(
    left: Dict[str, Any],
    right: Dict[str, Any],
    label: str,
) -> None:
    left_records = left["records"]
    right_records = right["records"]

    if len(left_records) != len(right_records):
        raise RuntimeError(
            f"{label}: row mismatch "
            f"{len(left_records)} != {len(right_records)}"
        )

    for field in ["sample_id", "source", "reference"]:
        for index, (left_row, right_row) in enumerate(
            zip(left_records, right_records),
            start=1,
        ):
            if left_row[field] != right_row[field]:
                raise RuntimeError(
                    f"{label}: {field} mismatch at row={index}; "
                    f"left={left_row[field]!r}; "
                    f"right={right_row[field]!r}"
                )


def compute_text_metrics(
    records: List[Dict[str, Any]],
) -> Dict[str, float]:
    predictions = [
        row["prediction"]
        for row in records
    ]

    references = [
        row["reference"]
        for row in records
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


def run_comet(
    model: Any,
    records: List[Dict[str, Any]],
    batch_size: int,
    gpus: int,
) -> Tuple[float, np.ndarray]:
    data = [
        {
            "src": row["source"],
            "mt": row["prediction"],
            "ref": row["reference"],
        }
        for row in records
    ]

    result = model.predict(
        data,
        batch_size=batch_size,
        gpus=gpus,
    )

    system_score = float(result.system_score)

    segment_scores = np.asarray(
        [float(score) for score in result.scores],
        dtype=np.float64,
    )

    if len(segment_scores) != len(records):
        raise RuntimeError(
            f"COMET segment mismatch: "
            f"expected={len(records)}, got={len(segment_scores)}"
        )

    return system_score, segment_scores


def bootstrap_ci(
    values: np.ndarray,
    bootstrap_samples: int,
    seed: int,
) -> Dict[str, float]:
    if values.ndim != 1 or len(values) == 0:
        raise RuntimeError(
            f"Invalid bootstrap values shape={values.shape}"
        )

    rng = np.random.default_rng(seed)
    n = len(values)

    sampled_means = np.empty(
        bootstrap_samples,
        dtype=np.float64,
    )

    for index in range(bootstrap_samples):
        sample_indices = rng.integers(
            0,
            n,
            size=n,
        )

        sampled_means[index] = float(
            values[sample_indices].mean()
        )

    return {
        "mean": float(values.mean()),
        "ci95_low": float(np.quantile(sampled_means, 0.025)),
        "ci95_high": float(np.quantile(sampled_means, 0.975)),
        "probability_positive": float(
            np.mean(sampled_means > 0.0)
        ),
    }


def write_csv(
    path: Path,
    rows: List[Dict[str, Any]],
) -> None:
    if not rows:
        raise RuntimeError(f"Empty CSV rows: {path}")

    columns: List[str] = []

    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def write_markdown(
    path: Path,
    condition_rows: List[Dict[str, Any]],
    perturbation_rows: List[Dict[str, Any]],
) -> None:
    lines = [
        "# Image-text-SFT Native-Claim C/W/Z Statistics",
        "",
        "Protocol: strict native-claim subsets only; smoke/debug outputs excluded.",
        "",
        "## C/W/Z condition metrics",
        "",
        "| Dataset | Condition | Rows | BLEU | chrF++ | COMET ×100 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]

    for row in condition_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["dataset"],
                    row["condition"],
                    str(row["rows"]),
                    f"{row['bleu']:.4f}",
                    f"{row['chrfpp']:.4f}",
                    f"{row['comet_x100']:.4f}",
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Correct→Wrong / Correct→Zero robustness",
            "",
            "| Dataset | Perturbation | BLEU Drop | chrF++ Drop | COMET Drop ×100 | COMET 95% CI | Same Translation Rate |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: |",
        ]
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
        default=None,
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

    parser.add_argument(
        "--discover-only",
        action="store_true",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    discovered = discover_predictions(
        root=ROOT,
        output_dir=output_dir,
    )

    show_discovery(discovered)

    discovery_json = output_dir / "image_text_sft_discovery.json"

    save_json(
        discovery_json,
        {
            f"{dataset}::{condition}": [
                str(path)
                for path in paths
            ]
            for (dataset, condition), paths in discovered.items()
        },
    )

    log("DISCOVERY_JSON", discovery_json)

    if args.discover_only:
        log("DONE", "Discovery only; no scoring executed")
        return

    resolved_paths: Dict[Tuple[str, str], Path] = {}

    for dataset in SPECS:
        for condition in CONDITIONS:
            candidates = discovered.get((dataset, condition), [])

            if len(candidates) != 1:
                raise RuntimeError(
                    f"Expected exactly one final Image-text-SFT prediction "
                    f"for dataset={dataset}, condition={condition}; "
                    f"found={len(candidates)}. "
                    f"Inspect {discovery_json}"
                )

            resolved_paths[(dataset, condition)] = candidates[0]

    if not args.comet_checkpoint:
        raise RuntimeError(
            "--comet-checkpoint is required for scoring"
        )

    comet_checkpoint = Path(args.comet_checkpoint).resolve()

    if not comet_checkpoint.is_file():
        raise RuntimeError(
            f"Missing local COMET checkpoint: {comet_checkpoint}"
        )

    bundles: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for dataset, spec in SPECS.items():
        expected_rows = int(spec["expected_rows"])

        for condition in CONDITIONS:
            bundle = load_predictions(
                path=resolved_paths[(dataset, condition)],
                expected_rows=expected_rows,
            )

            bundles[(dataset, condition)] = bundle

            log(
                "LOADED",
                f"dataset={dataset}",
                f"condition={condition}",
                f"rows={bundle['rows']}",
                f"path={bundle['path']}",
            )

        correct = bundles[(dataset, "Correct")]
        wrong = bundles[(dataset, "Wrong")]
        zero = bundles[(dataset, "Zero")]

        check_alignment(
            correct,
            wrong,
            f"{dataset}: Image-text-SFT Correct vs Wrong",
        )

        check_alignment(
            correct,
            zero,
            f"{dataset}: Image-text-SFT Correct vs Zero",
        )

        full_vcvt_correct = load_predictions(
            path=Path(spec["full_vcvt_correct"]),
            expected_rows=expected_rows,
        )

        check_alignment(
            full_vcvt_correct,
            correct,
            f"{dataset}: Full VCVT vs Image-text-SFT",
        )

        log(
            "PAIR_OK",
            f"dataset={dataset}",
            "Image-text-SFT C/W/Z and Full VCVT subset are exactly aligned",
        )

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from comet import load_from_checkpoint

    log("COMET_LOAD", comet_checkpoint)

    comet_model = load_from_checkpoint(
        str(comet_checkpoint)
    )

    metric_rows: List[Dict[str, Any]] = []
    comet_segments: Dict[Tuple[str, str], np.ndarray] = {}
    metric_map: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for dataset, spec in SPECS.items():
        for condition in CONDITIONS:
            key = (dataset, condition)
            bundle = bundles[key]
            records = bundle["records"]

            text_metrics = compute_text_metrics(records)

            log(
                "COMET_START",
                f"dataset={dataset}",
                f"condition={condition}",
                f"rows={len(records)}",
            )

            comet_score, segments = run_comet(
                model=comet_model,
                records=records,
                batch_size=int(args.comet_batch_size),
                gpus=int(args.comet_gpus),
            )

            row = {
                "dataset": dataset,
                "target_language": spec["target_language"],
                "target_code": spec["target_code"],
                "method": "Image-text-SFT",
                "condition": condition,
                "rows": len(records),
                "prediction_path": bundle["path"],
                "prediction_field": bundle["fields"]["prediction"],
                "reference_field": bundle["fields"]["reference"],
                "source_field": bundle["fields"]["source"],
                "bleu": text_metrics["bleu"],
                "chrfpp": text_metrics["chrfpp"],
                "comet": float(comet_score),
                "comet_x100": float(comet_score * 100.0),
            }

            metric_rows.append(row)
            metric_map[key] = row
            comet_segments[key] = segments

            log(
                "METRIC",
                f"dataset={dataset}",
                f"condition={condition}",
                f"BLEU={row['bleu']:.4f}",
                f"chrFpp={row['chrfpp']:.4f}",
                f"COMETx100={row['comet_x100']:.4f}",
            )

    perturbation_rows: List[Dict[str, Any]] = []

    for dataset in SPECS:
        correct_records = bundles[(dataset, "Correct")]["records"]
        correct_predictions = [
            row["prediction"]
            for row in correct_records
        ]

        for perturbation in ["Wrong", "Zero"]:
            perturbation_records = bundles[
                (dataset, perturbation)
            ]["records"]

            perturbation_predictions = [
                row["prediction"]
                for row in perturbation_records
            ]

            same_rate = float(
                np.mean(
                    [
                        left == right
                        for left, right in zip(
                            correct_predictions,
                            perturbation_predictions,
                        )
                    ]
                )
            )

            comet_drop = (
                comet_segments[(dataset, "Correct")]
                - comet_segments[(dataset, perturbation)]
            )

            ci = bootstrap_ci(
                values=comet_drop,
                bootstrap_samples=int(args.bootstrap_samples),
                seed=(
                    int(args.seed)
                    + (100 if dataset == "M3-HI" else 200)
                    + (10 if perturbation == "Wrong" else 20)
                ),
            )

            correct_metrics = metric_map[(dataset, "Correct")]
            perturbation_metrics = metric_map[
                (dataset, perturbation)
            ]

            perturbation_rows.append(
                {
                    "dataset": dataset,
                    "method": "Image-text-SFT",
                    "perturbation": f"Correct_to_{perturbation}",
                    "rows": len(correct_records),
                    "bleu_correct": correct_metrics["bleu"],
                    "bleu_perturbed": perturbation_metrics["bleu"],
                    "bleu_drop": (
                        correct_metrics["bleu"]
                        - perturbation_metrics["bleu"]
                    ),
                    "chrfpp_correct": correct_metrics["chrfpp"],
                    "chrfpp_perturbed": perturbation_metrics["chrfpp"],
                    "chrfpp_drop": (
                        correct_metrics["chrfpp"]
                        - perturbation_metrics["chrfpp"]
                    ),
                    "comet_correct": correct_metrics["comet"],
                    "comet_perturbed": perturbation_metrics["comet"],
                    "comet_drop": ci["mean"],
                    "comet_drop_x100": ci["mean"] * 100.0,
                    "comet_drop_ci95_low": ci["ci95_low"],
                    "comet_drop_ci95_high": ci["ci95_high"],
                    "comet_drop_ci95_low_x100": ci["ci95_low"] * 100.0,
                    "comet_drop_ci95_high_x100": ci["ci95_high"] * 100.0,
                    "comet_drop_probability_positive": ci["probability_positive"],
                    "same_translation_rate": same_rate,
                    "changed_translation_rate": 1.0 - same_rate,
                }
            )

    condition_csv = (
        output_dir
        / "image_text_sft_condition_metrics_bleu_chrfpp_comet.csv"
    )

    perturbation_csv = (
        output_dir
        / "image_text_sft_cwz_perturbation_robustness.csv"
    )

    summary_json = (
        output_dir
        / "image_text_sft_nativeclaim_cwz_summary.json"
    )

    report_md = (
        output_dir
        / "image_text_sft_nativeclaim_cwz_report.md"
    )

    write_csv(condition_csv, metric_rows)
    write_csv(perturbation_csv, perturbation_rows)

    save_json(
        summary_json,
        {
            "protocol": {
                "subset": "native-claim only",
                "smoke_debug_outputs_excluded": True,
                "metrics": {
                    "bleu": "sacreBLEU BLEU(tokenize=13a)",
                    "chrfpp": "sacreBLEU chrF(word_order=2)",
                    "comet": "local patched WMT22 COMET-DA",
                },
                "bootstrap_samples": int(args.bootstrap_samples),
                "seed": int(args.seed),
            },
            "discovered_prediction_paths": {
                f"{dataset}::{condition}": str(
                    resolved_paths[(dataset, condition)]
                )
                for dataset in SPECS
                for condition in CONDITIONS
            },
            "condition_metrics": metric_rows,
            "perturbation_robustness": perturbation_rows,
        },
    )

    write_markdown(
        report_md,
        metric_rows,
        perturbation_rows,
    )

    log("DONE", "Image-text-SFT native-claim C/W/Z scoring completed")
    log("CONDITION_CSV", condition_csv)
    log("PERTURBATION_CSV", perturbation_csv)
    log("SUMMARY_JSON", summary_json)
    log("REPORT_MD", report_md)


if __name__ == "__main__":
    main()
