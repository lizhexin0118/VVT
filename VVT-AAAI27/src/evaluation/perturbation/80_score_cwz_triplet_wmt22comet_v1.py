#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import json
from pathlib import Path

import torch


CONDITIONS = ["correct", "wrong", "zero"]

SOURCE_KEYS = [
    "src_text",
    "source_text",
    "source",
    "src",
    "english",
    "en",
    "input_text",
    "sentence",
]

REFERENCE_KEYS = [
    "ref_text",
    "reference_text",
    "reference",
    "ref",
    "target_text",
    "target",
    "gold",
    "label",
]

PREDICTION_KEYS = [
    "prediction",
    "pred_text",
    "prediction_text",
    "generated_text",
    "hypothesis",
    "hyp",
    "translation",
    "output_text",
    "output",
]

ID_KEYS = [
    "sample_id",
    "id",
    "uid",
    "example_id",
    "index",
]

NESTED_KEYS = [
    "metadata",
    "meta",
    "input",
    "example",
    "record",
    "data",
]


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--input-root", required=True)
    ap.add_argument("--prediction-filename", required=True)
    ap.add_argument("--output-root", required=True)

    ap.add_argument("--method", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--lang", required=True)

    ap.add_argument("--expected-rows", required=True, type=int)

    ap.add_argument("--comet-checkpoint", required=True)
    ap.add_argument("--comet-batch-size", type=int, default=4)

    return ap.parse_args()


def norm_text(value):
    return " ".join(str(value or "").strip().split())


def iter_scopes(row):
    yield row

    for key in NESTED_KEYS:
        value = row.get(key)

        if isinstance(value, dict):
            yield value


def get_text(row, keys):
    for scope in iter_scopes(row):
        for key in keys:
            value = scope.get(key)

            if isinstance(value, str) and value.strip():
                return norm_text(value)

    return ""


def get_id(row, fallback):
    for scope in iter_scopes(row):
        for key in ID_KEYS:
            value = scope.get(key)

            if value is not None and str(value).strip():
                return str(value).strip()

    return fallback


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


def load_samples(pred_path, expected_rows):
    rows = read_jsonl(pred_path)

    if len(rows) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} prediction rows, got {len(rows)}: "
            f"{pred_path}"
        )

    samples = []
    malformed = []

    for index, row in enumerate(rows, start=1):
        sid = get_id(row, f"row_{index:06d}")

        src = get_text(row, SOURCE_KEYS)
        ref = get_text(row, REFERENCE_KEYS)
        pred = get_text(row, PREDICTION_KEYS)

        if not src or not ref or not pred:
            malformed.append(
                {
                    "row_index": index,
                    "sample_id": sid,
                    "has_source": bool(src),
                    "has_reference": bool(ref),
                    "has_prediction": bool(pred),
                    "keys": sorted(row.keys()),
                }
            )
            continue

        samples.append(
            {
                "sample_id": sid,
                "source": src,
                "reference": ref,
                "prediction": pred,
                "raw": row,
            }
        )

    if malformed:
        raise RuntimeError(
            "Cannot extract source/reference/prediction. "
            + json.dumps(malformed[:10], ensure_ascii=False, indent=2)
        )

    return samples


def compute_bleu_chrf(samples):
    from sacrebleu.metrics import BLEU, CHRF

    hyps = [item["prediction"] for item in samples]
    refs = [item["reference"] for item in samples]

    bleu = BLEU(tokenize="13a").corpus_score(
        hyps,
        [refs],
    ).score

    chrfpp = CHRF(word_order=2).corpus_score(
        hyps,
        [refs],
    ).score

    return float(bleu), float(chrfpp)


def load_comet(checkpoint):
    from comet import load_from_checkpoint

    checkpoint = Path(checkpoint)

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Missing local COMET checkpoint: {checkpoint}"
        )

    print(f"[COMET_LOAD] {checkpoint}", flush=True)

    model = load_from_checkpoint(str(checkpoint))
    model.eval()

    return model


def comet_predict(model, data, batch_size):
    attempts = [
        {
            "batch_size": batch_size,
            "gpus": 1,
            "progress_bar": True,
        },
        {
            "batch_size": batch_size,
            "accelerator": "gpu",
            "devices": 1,
            "progress_bar": True,
        },
        {
            "batch_size": batch_size,
            "gpus": 1,
        },
    ]

    last_error = None

    for kwargs in attempts:
        try:
            print(
                "[COMET_CALL]",
                json.dumps(kwargs),
                flush=True,
            )
            return model.predict(data, **kwargs)
        except TypeError as exc:
            last_error = exc

    raise RuntimeError(
        "COMET predict API is incompatible with all supported call styles."
    ) from last_error


def extract_scores(result, expected_rows):
    if isinstance(result, dict):
        scores = result.get("scores")
    else:
        scores = getattr(result, "scores", None)

    if scores is None:
        raise RuntimeError(
            "COMET result does not contain per-sample scores."
        )

    scores = [float(value) for value in scores]

    if len(scores) != expected_rows:
        raise RuntimeError(
            f"COMET returned {len(scores)} scores, expected {expected_rows}."
        )

    return scores


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Launch with CUDA_VISIBLE_DEVICES=2."
        )

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)

    output_root.mkdir(parents=True, exist_ok=True)

    prepared = {}

    print("=" * 110)
    print("[PREFLIGHT] Checking Correct / Wrong / Zero predictions.")
    print("=" * 110)

    for condition in CONDITIONS:
        pred_path = input_root / condition / args.prediction_filename

        if not pred_path.is_file():
            raise FileNotFoundError(
                f"Missing {condition} prediction file: {pred_path}"
            )

        samples = load_samples(
            pred_path,
            args.expected_rows,
        )

        bleu, chrfpp = compute_bleu_chrf(samples)

        prepared[condition] = {
            "pred_path": pred_path,
            "samples": samples,
            "bleu": bleu,
            "chrfpp": chrfpp,
        }

        print(
            "[PRECHECK]",
            json.dumps(
                {
                    "condition": condition,
                    "rows": len(samples),
                    "bleu": bleu,
                    "chrfpp": chrfpp,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    print("[PREFLIGHT_OK] All three conditions are complete.", flush=True)

    model = load_comet(args.comet_checkpoint)

    metric_rows = []

    for condition in CONDITIONS:
        item = prepared[condition]
        samples = item["samples"]

        comet_data = [
            {
                "src": sample["source"],
                "mt": sample["prediction"],
                "ref": sample["reference"],
            }
            for sample in samples
        ]

        print("=" * 110)
        print(
            f"[COMET_START] method={args.method} condition={condition} "
            f"n={len(comet_data)}",
            flush=True,
        )

        result = comet_predict(
            model,
            comet_data,
            args.comet_batch_size,
        )

        comet_scores = extract_scores(
            result,
            args.expected_rows,
        )

        comet = sum(comet_scores) / len(comet_scores)
        comet_x100 = comet * 100.0

        avg = (
            item["bleu"]
            + item["chrfpp"]
            + comet_x100
        ) / 3.0

        out_dir = output_root / condition
        out_dir.mkdir(parents=True, exist_ok=True)

        with_comet_rows = []

        for sample, score in zip(samples, comet_scores):
            row = dict(sample["raw"])
            row["comet_wmt22_da"] = float(score)
            with_comet_rows.append(row)

        write_jsonl(
            out_dir / "pred_with_comet_wmt22da.jsonl",
            with_comet_rows,
        )

        metrics = {
            "method": args.method,
            "dataset": args.dataset,
            "lang": args.lang,
            "condition": condition,
            "n": args.expected_rows,
            "prediction_path": str(item["pred_path"]),
            "bleu": float(item["bleu"]),
            "chrfpp": float(item["chrfpp"]),
            "comet_wmt22_da": float(comet),
            "comet_wmt22_da_x100": float(comet_x100),
            "avg_three_metrics": float(avg),
            "metric_protocol": {
                "bleu": "sacreBLEU BLEU(tokenize=13a)",
                "chrfpp": "sacreBLEU chrF(word_order=2)",
                "comet": "local patched WMT22-COMET-DA",
                "avg": "(BLEU + chrF++ + COMET_x100) / 3",
            },
        }

        (out_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        metric_rows.append(metrics)

        print(
            "[COMET_DONE]",
            json.dumps(metrics, ensure_ascii=False),
            flush=True,
        )

        torch.cuda.empty_cache()

    csv_path = output_root / "cwz_metrics.csv"

    fields = [
        "method",
        "dataset",
        "lang",
        "condition",
        "n",
        "bleu",
        "chrfpp",
        "comet_wmt22_da",
        "comet_wmt22_da_x100",
        "avg_three_metrics",
        "prediction_path",
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in metric_rows:
            writer.writerow(
                {
                    **row,
                    "bleu": f"{row['bleu']:.6f}",
                    "chrfpp": f"{row['chrfpp']:.6f}",
                    "comet_wmt22_da": f"{row['comet_wmt22_da']:.8f}",
                    "comet_wmt22_da_x100": f"{row['comet_wmt22_da_x100']:.6f}",
                    "avg_three_metrics": f"{row['avg_three_metrics']:.6f}",
                }
            )

    summary = {
        "method": args.method,
        "dataset": args.dataset,
        "lang": args.lang,
        "rows_per_condition": args.expected_rows,
        "metrics": metric_rows,
        "csv": str(csv_path),
    }

    (output_root / "cwz_metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=" * 110)
    print("[FINAL_TABLE]")
    print("condition\tBLEU\tchrF++\tCOMET_x100\tAvg")

    for row in metric_rows:
        print(
            f"{row['condition']}\t"
            f"{row['bleu']:.4f}\t"
            f"{row['chrfpp']:.4f}\t"
            f"{row['comet_wmt22_da_x100']:.4f}\t"
            f"{row['avg_three_metrics']:.4f}",
            flush=True,
        )

    print(f"[CSV] {csv_path}", flush=True)
    print(f"[SUMMARY] {output_root / 'cwz_metrics_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
