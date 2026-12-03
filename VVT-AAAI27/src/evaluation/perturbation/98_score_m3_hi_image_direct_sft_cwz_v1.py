#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import sacrebleu


EXPECTED_ROWS = 674

ID_KEYS = [
    "sample_id",
    "id",
    "uid",
    "pair_id",
    "example_id",
]

SRC_KEYS = [
    "src_text",
    "source_text",
    "source",
    "src",
    "input_text",
    "english_text",
    "en",
    "text",
]

REF_KEYS = [
    "ref_text",
    "target_text",
    "reference",
    "target",
    "tgt",
    "gold",
]

PRED_KEYS = [
    "prediction",
    "pred",
    "translation",
    "generated_text",
    "output_text",
    "output",
]


def log(tag, *items):
    print(f"[{tag}]", *items, flush=True)


def clean_text(value, field, path, line_no):
    if value is None:
        raise RuntimeError(
            f"Missing {field}: path={path}, line={line_no}"
        )

    value = str(value).strip()

    if not value:
        raise RuntimeError(
            f"Empty {field}: path={path}, line={line_no}"
        )

    return value


def resolve_field(row, candidates, field, path, line_no):
    for key in candidates:
        if key in row:
            return clean_text(
                row[key],
                field=field,
                path=path,
                line_no=line_no,
            ), key

    raise RuntimeError(
        f"Cannot find {field}: path={path}, line={line_no}, "
        f"available_keys={sorted(row.keys())}"
    )


def load_jsonl(path):
    path = Path(path).resolve()

    if not path.is_file():
        raise RuntimeError(f"Missing prediction file: {path}")

    rows = []
    field_map = None

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                raw = json.loads(line)
            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSON: path={path}, line={line_no}; {exc}"
                ) from exc

            if not isinstance(raw, dict):
                raise RuntimeError(
                    f"Expected dict JSON row: path={path}, line={line_no}"
                )

            sample_id, id_key = resolve_field(
                raw, ID_KEYS, "sample_id", path, line_no
            )

            source, src_key = resolve_field(
                raw, SRC_KEYS, "source", path, line_no
            )

            reference, ref_key = resolve_field(
                raw, REF_KEYS, "reference", path, line_no
            )

            prediction, pred_key = resolve_field(
                raw, PRED_KEYS, "prediction", path, line_no
            )

            if field_map is None:
                field_map = {
                    "sample_id": id_key,
                    "source": src_key,
                    "reference": ref_key,
                    "prediction": pred_key,
                }

            rows.append(
                {
                    "sample_id": sample_id,
                    "source": source,
                    "reference": reference,
                    "prediction": prediction,
                }
            )

    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_ROWS} rows, got {len(rows)}: {path}"
        )

    ids = [row["sample_id"] for row in rows]

    if len(set(ids)) != len(ids):
        raise RuntimeError(f"Duplicate sample_id found: {path}")

    return rows, field_map


def assert_same_examples(left, right, label):
    if len(left) != len(right):
        raise RuntimeError(
            f"{label}: row mismatch {len(left)} != {len(right)}"
        )

    for index, (a, b) in enumerate(zip(left, right), start=1):
        for key in ("sample_id", "source", "reference"):
            if a[key] != b[key]:
                raise RuntimeError(
                    f"{label}: mismatch at row={index}, field={key}; "
                    f"left={a[key]!r}; right={b[key]!r}"
                )


def calc_text_metrics(rows):
    preds = [row["prediction"] for row in rows]
    refs = [row["reference"] for row in rows]

    bleu = sacrebleu.corpus_bleu(
        preds,
        [refs],
        tokenize="13a",
    ).score

    chrfpp = sacrebleu.corpus_chrf(
        preds,
        [refs],
        word_order=2,
    ).score

    return float(bleu), float(chrfpp)


def calc_comet(model, rows, batch_size, gpus):
    data = [
        {
            "src": row["source"],
            "mt": row["prediction"],
            "ref": row["reference"],
        }
        for row in rows
    ]

    result = model.predict(
        data,
        batch_size=batch_size,
        gpus=gpus,
    )

    segment_scores = np.asarray(
        [float(x) for x in result.scores],
        dtype=np.float64,
    )

    if len(segment_scores) != len(rows):
        raise RuntimeError(
            f"COMET score count mismatch: "
            f"expected={len(rows)}, got={len(segment_scores)}"
        )

    return float(result.system_score), segment_scores


def bootstrap_mean_ci(values, samples, seed):
    values = np.asarray(values, dtype=np.float64)

    if values.ndim != 1 or len(values) == 0:
        raise RuntimeError("Invalid bootstrap values")

    rng = np.random.default_rng(seed)
    n = len(values)

    means = np.empty(samples, dtype=np.float64)

    for i in range(samples):
        indices = rng.integers(0, n, size=n)
        means[i] = values[indices].mean()

    return {
        "mean": float(values.mean()),
        "low": float(np.quantile(means, 0.025)),
        "high": float(np.quantile(means, 0.975)),
        "p_positive": float(np.mean(means > 0.0)),
    }


def write_csv(path, rows):
    path = Path(path)

    if not rows:
        raise RuntimeError(f"No rows to write: {path}")

    columns = []

    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--correct", required=True)
    parser.add_argument("--wrong", required=True)
    parser.add_argument("--zero", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--comet-checkpoint", required=True)
    parser.add_argument("--comet-batch-size", type=int, default=4)
    parser.add_argument("--comet-gpus", type=int, default=1)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    comet_checkpoint = Path(args.comet_checkpoint).resolve()

    if not comet_checkpoint.is_file():
        raise RuntimeError(
            f"Missing COMET checkpoint: {comet_checkpoint}"
        )

    bundles = {}

    for condition, path in [
        ("Correct", args.correct),
        ("Wrong", args.wrong),
        ("Zero", args.zero),
    ]:
        rows, field_map = load_jsonl(path)

        bundles[condition] = {
            "rows": rows,
            "path": str(Path(path).resolve()),
            "field_map": field_map,
        }

        log(
            "LOAD",
            f"condition={condition}",
            f"rows={len(rows)}",
            f"fields={field_map}",
            f"path={Path(path).resolve()}",
        )

    assert_same_examples(
        bundles["Correct"]["rows"],
        bundles["Wrong"]["rows"],
        "Correct vs Wrong",
    )

    assert_same_examples(
        bundles["Correct"]["rows"],
        bundles["Zero"]["rows"],
        "Correct vs Zero",
    )

    log(
        "PAIR_OK",
        "Correct/Wrong/Zero sample_id/source/reference are perfectly aligned",
    )

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from comet import load_from_checkpoint

    log("COMET_LOAD", comet_checkpoint)

    model = load_from_checkpoint(str(comet_checkpoint))

    condition_results = []
    segment_scores = {}
    metrics = {}

    for condition in ["Correct", "Wrong", "Zero"]:
        rows = bundles[condition]["rows"]

        bleu, chrfpp = calc_text_metrics(rows)

        log(
            "COMET_START",
            f"condition={condition}",
            f"rows={len(rows)}",
        )

        comet, segment = calc_comet(
            model=model,
            rows=rows,
            batch_size=int(args.comet_batch_size),
            gpus=int(args.comet_gpus),
        )

        avg = (bleu + chrfpp + comet * 100.0) / 3.0

        result = {
            "dataset": "M3-HI",
            "target_language": "Hindi",
            "target_code": "hi",
            "method": "Image Direct-SFT",
            "condition": condition,
            "rows": len(rows),
            "prediction_path": bundles[condition]["path"],
            "bleu": bleu,
            "chrfpp": chrfpp,
            "comet": comet,
            "comet_x100": comet * 100.0,
            "avg": avg,
        }

        metrics[condition] = result
        segment_scores[condition] = segment
        condition_results.append(result)

        log(
            "METRIC",
            f"condition={condition}",
            f"BLEU={bleu:.4f}",
            f"chrFpp={chrfpp:.4f}",
            f"COMETx100={comet * 100.0:.4f}",
            f"Avg={avg:.4f}",
        )

    robustness_results = []

    correct_preds = [
        row["prediction"]
        for row in bundles["Correct"]["rows"]
    ]

    for condition, seed_offset in [
        ("Wrong", 100),
        ("Zero", 200),
    ]:
        perturbed_preds = [
            row["prediction"]
            for row in bundles[condition]["rows"]
        ]

        same_rate = float(np.mean([
            a == b
            for a, b in zip(correct_preds, perturbed_preds)
        ]))

        comet_drop = (
            segment_scores["Correct"]
            - segment_scores[condition]
        )

        ci = bootstrap_mean_ci(
            comet_drop,
            samples=int(args.bootstrap_samples),
            seed=int(args.seed) + seed_offset,
        )

        robustness_results.append(
            {
                "dataset": "M3-HI",
                "target_language": "Hindi",
                "target_code": "hi",
                "method": "Image Direct-SFT",
                "perturbation": f"Correct_to_{condition}",
                "rows": EXPECTED_ROWS,
                "bleu_correct": metrics["Correct"]["bleu"],
                "bleu_perturbed": metrics[condition]["bleu"],
                "bleu_drop": (
                    metrics["Correct"]["bleu"]
                    - metrics[condition]["bleu"]
                ),
                "chrfpp_correct": metrics["Correct"]["chrfpp"],
                "chrfpp_perturbed": metrics[condition]["chrfpp"],
                "chrfpp_drop": (
                    metrics["Correct"]["chrfpp"]
                    - metrics[condition]["chrfpp"]
                ),
                "comet_correct": metrics["Correct"]["comet"],
                "comet_perturbed": metrics[condition]["comet"],
                "comet_drop": ci["mean"],
                "comet_drop_x100": ci["mean"] * 100.0,
                "comet_drop_ci95_low": ci["low"],
                "comet_drop_ci95_high": ci["high"],
                "comet_drop_ci95_low_x100": ci["low"] * 100.0,
                "comet_drop_ci95_high_x100": ci["high"] * 100.0,
                "comet_drop_probability_positive": ci["p_positive"],
                "same_translation_rate": same_rate,
                "changed_translation_rate": 1.0 - same_rate,
            }
        )

    condition_csv = (
        output_dir
        / "condition_metrics_bleu_chrfpp_comet.csv"
    )

    robustness_csv = (
        output_dir
        / "cwz_perturbation_robustness.csv"
    )

    summary_json = (
        output_dir
        / "m3_hi_image_direct_sft_cwz_summary.json"
    )

    write_csv(condition_csv, condition_results)
    write_csv(robustness_csv, robustness_results)

    summary = {
        "dataset": "M3-HI",
        "target_language": "Hindi",
        "target_code": "hi",
        "method": "Image Direct-SFT",
        "expected_rows_per_condition": EXPECTED_ROWS,
        "metric_protocol": {
            "bleu": "sacreBLEU BLEU(tokenize=13a)",
            "chrfpp": "sacreBLEU chrF(word_order=2)",
            "comet": "local wmt22-comet-da",
            "avg": "(BLEU + chrF++ + COMETx100) / 3",
        },
        "comet_checkpoint": str(comet_checkpoint),
        "condition_metrics": condition_results,
        "perturbation_robustness": robustness_results,
    }

    summary_json.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    log("DONE", "M3-HI Image Direct-SFT C/W/Z scoring completed")
    log("CONDITION_CSV", condition_csv)
    log("ROBUSTNESS_CSV", robustness_csv)
    log("SUMMARY_JSON", summary_json)


if __name__ == "__main__":
    main()
