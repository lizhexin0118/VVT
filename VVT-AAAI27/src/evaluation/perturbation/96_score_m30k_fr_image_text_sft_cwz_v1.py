#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import sacrebleu


EXPECTED_ROWS = 880

ID_KEYS = ["sample_id", "id", "pair_id", "uid", "example_id"]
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


def find_key(row, candidates, name):
    for key in candidates:
        if key in row:
            return key

    raise RuntimeError(
        f"Cannot find {name}; available={sorted(row.keys())}"
    )


def valid_text(value, name, path, line_no):
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError(
            f"Invalid {name}: path={path}, line={line_no}, value={value!r}"
        )

    return value.strip()


def load_jsonl(path):
    path = Path(path)

    if not path.is_file():
        raise RuntimeError(f"Missing file: {path}")

    rows = []
    fields = None

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            row = json.loads(line)

            if not isinstance(row, dict):
                raise RuntimeError(
                    f"Non-dict JSON: path={path}, line={line_no}"
                )

            if fields is None:
                fields = {
                    "id": find_key(row, ID_KEYS, "sample_id"),
                    "src": find_key(row, SRC_KEYS, "source"),
                    "ref": find_key(row, REF_KEYS, "reference"),
                    "pred": find_key(row, PRED_KEYS, "prediction"),
                }

            rows.append(
                {
                    "sample_id": valid_text(
                        str(row.get(fields["id"], "")),
                        "sample_id",
                        path,
                        line_no,
                    ),
                    "source": valid_text(
                        row.get(fields["src"]),
                        "source",
                        path,
                        line_no,
                    ),
                    "reference": valid_text(
                        row.get(fields["ref"]),
                        "reference",
                        path,
                        line_no,
                    ),
                    "prediction": valid_text(
                        row.get(fields["pred"]),
                        "prediction",
                        path,
                        line_no,
                    ),
                }
            )

    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_ROWS} rows, got {len(rows)}: {path}"
        )

    ids = [row["sample_id"] for row in rows]

    if len(set(ids)) != len(ids):
        raise RuntimeError(f"Duplicate sample_id: {path}")

    return rows, fields


def assert_alignment(left, right, label):
    if len(left) != len(right):
        raise RuntimeError(
            f"{label}: row count mismatch {len(left)} vs {len(right)}"
        )

    for index, (a, b) in enumerate(zip(left, right), start=1):
        for key in ["sample_id", "source", "reference"]:
            if a[key] != b[key]:
                raise RuntimeError(
                    f"{label}: mismatch at row={index}, field={key}; "
                    f"left={a[key]!r}, right={b[key]!r}"
                )


def text_metrics(rows):
    hyps = [row["prediction"] for row in rows]
    refs = [row["reference"] for row in rows]

    bleu = sacrebleu.corpus_bleu(
        hyps,
        [refs],
        tokenize="13a",
    ).score

    chrfpp = sacrebleu.corpus_chrf(
        hyps,
        [refs],
        word_order=2,
    ).score

    return float(bleu), float(chrfpp)


def comet_metrics(model, rows, batch_size, gpus):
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
        [float(score) for score in result.scores],
        dtype=np.float64,
    )

    if len(segment_scores) != len(rows):
        raise RuntimeError(
            f"COMET rows mismatch: expected={len(rows)}, got={len(segment_scores)}"
        )

    return float(result.system_score), segment_scores


def bootstrap_ci(values, n_samples, seed):
    values = np.asarray(values, dtype=np.float64)

    rng = np.random.default_rng(seed)
    n = len(values)

    means = np.empty(n_samples, dtype=np.float64)

    for i in range(n_samples):
        indices = rng.integers(0, n, size=n)
        means[i] = values[indices].mean()

    return {
        "mean": float(values.mean()),
        "low": float(np.quantile(means, 0.025)),
        "high": float(np.quantile(means, 0.975)),
        "p_positive": float(np.mean(means > 0.0)),
    }


def write_csv(path, rows):
    columns = []

    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)

    with Path(path).open("w", encoding="utf-8", newline="") as f:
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

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = Path(args.comet_checkpoint)

    if not checkpoint.is_file():
        raise RuntimeError(f"Missing COMET checkpoint: {checkpoint}")

    bundles = {}

    for condition, path in [
        ("Correct", args.correct),
        ("Wrong", args.wrong),
        ("Zero", args.zero),
    ]:
        rows, fields = load_jsonl(path)

        bundles[condition] = {
            "rows": rows,
            "path": str(Path(path).resolve()),
            "fields": fields,
        }

        log(
            "LOAD",
            f"condition={condition}",
            f"rows={len(rows)}",
            f"fields={fields}",
        )

    assert_alignment(
        bundles["Correct"]["rows"],
        bundles["Wrong"]["rows"],
        "Correct vs Wrong",
    )

    assert_alignment(
        bundles["Correct"]["rows"],
        bundles["Zero"]["rows"],
        "Correct vs Zero",
    )

    log(
        "PAIR_OK",
        "Correct/Wrong/Zero sample_id/source/reference are identical",
    )

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from comet import load_from_checkpoint

    log("COMET_LOAD", checkpoint)

    model = load_from_checkpoint(str(checkpoint))

    condition_rows = []
    segment_scores = {}
    metrics = {}

    for condition in ["Correct", "Wrong", "Zero"]:
        rows = bundles[condition]["rows"]

        bleu, chrfpp = text_metrics(rows)

        log(
            "COMET_START",
            f"condition={condition}",
            f"rows={len(rows)}",
        )

        comet, segment_score = comet_metrics(
            model=model,
            rows=rows,
            batch_size=args.comet_batch_size,
            gpus=args.comet_gpus,
        )

        result = {
            "dataset": "Multi30K-FR",
            "target_language": "French",
            "target_code": "fr",
            "method": "Image-text-SFT",
            "condition": condition,
            "rows": len(rows),
            "prediction_path": bundles[condition]["path"],
            "bleu": bleu,
            "chrfpp": chrfpp,
            "comet": comet,
            "comet_x100": comet * 100.0,
        }

        condition_rows.append(result)
        metrics[condition] = result
        segment_scores[condition] = segment_score

        log(
            "METRIC",
            f"condition={condition}",
            f"BLEU={bleu:.4f}",
            f"chrFpp={chrfpp:.4f}",
            f"COMETx100={comet * 100.0:.4f}",
        )

    robustness_rows = []

    correct_predictions = [
        row["prediction"]
        for row in bundles["Correct"]["rows"]
    ]

    for condition, seed_offset in [("Wrong", 10), ("Zero", 20)]:
        perturbed_predictions = [
            row["prediction"]
            for row in bundles[condition]["rows"]
        ]

        same_rate = float(np.mean([
            left == right
            for left, right in zip(
                correct_predictions,
                perturbed_predictions,
            )
        ]))

        drop = (
            segment_scores["Correct"]
            - segment_scores[condition]
        )

        ci = bootstrap_ci(
            drop,
            n_samples=args.bootstrap_samples,
            seed=args.seed + seed_offset,
        )

        robustness_rows.append(
            {
                "dataset": "Multi30K-FR",
                "method": "Image-text-SFT",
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

    condition_csv = output_dir / "condition_metrics_bleu_chrfpp_comet.csv"
    robustness_csv = output_dir / "cwz_perturbation_robustness.csv"
    summary_json = output_dir / "image_text_sft_m30k_fr_summary.json"

    write_csv(condition_csv, condition_rows)
    write_csv(robustness_csv, robustness_rows)

    summary_json.write_text(
        json.dumps(
            {
                "dataset": "Multi30K-FR",
                "method": "Image-text-SFT",
                "comet_checkpoint": str(checkpoint.resolve()),
                "condition_metrics": condition_rows,
                "perturbation_robustness": robustness_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    log("DONE", "Multi30K-FR Image-text-SFT C/W/Z scoring completed")
    log("CONDITION_CSV", condition_csv)
    log("ROBUSTNESS_CSV", robustness_csv)
    log("SUMMARY_JSON", summary_json)


if __name__ == "__main__":
    main()
