#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Score completed Qwen3-VL-8B Full VCVT M3 translations with BLEU and COMET."""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

import sacrebleu
import torch
from comet import load_from_checkpoint

LANGS = ["hi", "tr", "lv", "cs", "de", "fr"]


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def first_text(row: dict[str, Any], keys: Iterable[str]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.strip().split())
    return ""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception as exception:
                raise RuntimeError(
                    f"Invalid JSONL: {path}:{line_number}: {exception}"
                ) from exception
            if not isinstance(row, dict):
                raise RuntimeError(
                    f"JSONL row is not an object: {path}:{line_number}"
                )
            rows.append(row)
    return rows


def prediction_file(pred_root: Path, lang: str) -> Path:
    direct_candidates = [
        pred_root / f"m3_{lang}" / "predictions.jsonl",
        pred_root / lang / "predictions.jsonl",
        pred_root / f"m3-{lang}" / "predictions.jsonl",
    ]
    for path in direct_candidates:
        if path.is_file():
            return path

    recursive = sorted(pred_root.glob(f"**/m3_{lang}/predictions.jsonl"))
    if len(recursive) == 1:
        return recursive[0]
    if not recursive:
        raise FileNotFoundError(
            f"No predictions.jsonl found for {lang} under {pred_root}"
        )
    raise RuntimeError(
        f"Multiple prediction files found for {lang} under {pred_root}:\n"
        + "\n".join(str(path) for path in recursive)
    )


def is_excluded_path(path: Path) -> bool:
    value = str(path).lower()
    excluded = [
        "image_text_sft",
        "image-text-sft",
        "image_direct",
        "runtime",
        "visual_perturbation",
        "smoke",
        "invalid",
        "failed",
        "nan",
        "oom",
    ]
    return any(token in value for token in excluded)


def discover_pred_root(search_root: Path) -> Path:
    candidates: list[tuple[float, Path]] = []
    for hi_path in search_root.glob("**/m3_hi/predictions.jsonl"):
        root = hi_path.parent.parent
        root_text = str(root).lower()
        if "qwen3vl8b" not in root_text and "qwen3-vl-8b" not in root_text:
            continue
        if "vcvt" not in root_text:
            continue
        if is_excluded_path(root):
            continue

        mtimes: list[float] = []
        complete = True
        for lang in LANGS:
            path = root / f"m3_{lang}" / "predictions.jsonl"
            if not path.is_file():
                complete = False
                break
            mtimes.append(path.stat().st_mtime)
        if complete:
            candidates.append((max(mtimes), root))

    if not candidates:
        nearby = sorted(search_root.glob("**/m3_hi/predictions.jsonl"))
        preview = "\n".join(str(path) for path in nearby[-30:])
        raise RuntimeError(
            "No complete six-language Qwen3-VL-8B VCVT prediction root "
            f"found under {search_root}.\nNearby m3_hi prediction files:\n{preview}"
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    log("[DISCOVERY CANDIDATES]")
    for mtime, root in candidates[:10]:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime))
        log(f"  {stamp}  {root}")

    selected = candidates[0][1]
    log(f"[AUTO SELECTED PRED ROOT] {selected}")
    return selected


def parse_rows(
    rows: list[dict[str, Any]], path: Path
) -> tuple[list[str], list[str], list[str]]:
    sources: list[str] = []
    predictions: list[str] = []
    references: list[str] = []
    problems: list[dict[str, Any]] = []

    for index, row in enumerate(rows):
        source = first_text(
            row, ["src_text", "source_text", "source", "src", "input"]
        )
        prediction = first_text(
            row,
            ["prediction", "pred", "hypothesis", "translation", "output_text"],
        )
        reference = first_text(
            row,
            ["ref_text", "target_text", "reference", "target", "tgt_text", "tgt"],
        )

        if not source or not prediction or not reference:
            problems.append(
                {
                    "row_index": index,
                    "sample_id": row.get("sample_id"),
                    "missing_source": not bool(source),
                    "missing_prediction": not bool(prediction),
                    "missing_reference": not bool(reference),
                    "keys": sorted(row.keys()),
                }
            )
            if len(problems) >= 20:
                break

        sources.append(source)
        predictions.append(prediction)
        references.append(reference)

    if problems:
        raise RuntimeError(
            f"Required fields missing in {path}:\n"
            + json.dumps(problems, ensure_ascii=False, indent=2)
        )
    if not predictions:
        raise RuntimeError(f"No valid predictions in {path}")
    return sources, predictions, references


def comet_predict(model, data: list[dict[str, str]], batch_size: int):
    signature = inspect.signature(model.predict)
    parameters = signature.parameters
    kwargs: dict[str, Any] = {"batch_size": batch_size}

    if "num_workers" in parameters:
        kwargs["num_workers"] = 0
    if "progress_bar" in parameters:
        kwargs["progress_bar"] = True
    if "gpus" in parameters:
        kwargs["gpus"] = 1
    else:
        if "accelerator" in parameters:
            kwargs["accelerator"] = "gpu"
        if "devices" in parameters:
            kwargs["devices"] = 1

    log(f"[COMET PREDICT KWARGS] {kwargs}")
    result = model.predict(data, **kwargs)

    if hasattr(result, "system_score"):
        return float(result.system_score), list(getattr(result, "scores", []))
    if isinstance(result, dict) and "system_score" in result:
        return float(result["system_score"]), list(result.get("scores", []))
    if isinstance(result, (tuple, list)) and len(result) >= 2:
        first, second = result[0], result[1]
        if isinstance(second, (float, int)):
            return float(second), list(first)
        if isinstance(first, (float, int)):
            return float(first), list(second)
    raise RuntimeError(
        f"Unsupported COMET prediction return type: {type(result)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-root", default="auto")
    parser.add_argument(
        "--search-root", default="/path/to/VVT/outputs"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--comet-checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--expected-rows", type=int, default=1000)
    args = parser.parse_args()

    pred_root = (
        discover_pred_root(Path(args.search_root))
        if args.pred_root == "auto"
        else Path(args.pred_root)
    )
    if not pred_root.is_dir():
        raise FileNotFoundError(pred_root)

    comet_checkpoint = Path(args.comet_checkpoint)
    if not comet_checkpoint.is_file():
        raise FileNotFoundError(comet_checkpoint)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log("=" * 100)
    log("[QWEN3-VL-8B FULL VCVT M3 SCORING]")
    log(f"[PRED ROOT] {pred_root}")
    log(f"[OUTPUT] {output_dir}")
    log(f"[COMET CHECKPOINT] {comet_checkpoint}")
    log(f"[CUDA VISIBLE DEVICES] {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    log(f"[TORCH CUDA AVAILABLE] {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"[LOGICAL CUDA DEVICE] {torch.cuda.current_device()}")
        log(f"[GPU NAME] {torch.cuda.get_device_name(0)}")
    log("=" * 100)

    parsed: dict[str, dict[str, Any]] = {}
    for lang in LANGS:
        path = prediction_file(pred_root, lang)
        rows = read_jsonl(path)
        if args.expected_rows > 0 and len(rows) != args.expected_rows:
            raise RuntimeError(
                f"{lang}: expected {args.expected_rows} rows, "
                f"found {len(rows)} in {path}"
            )

        sources, predictions, references = parse_rows(rows, path)
        bleu = sacrebleu.corpus_bleu(
            predictions, [references], tokenize="13a"
        ).score

        parsed[lang] = {
            "prediction_path": str(path),
            "rows": len(rows),
            "sources": sources,
            "predictions": predictions,
            "references": references,
            "BLEU": float(bleu),
        }
        log(f"[BLEU] {lang}: rows={len(rows)} BLEU={bleu:.4f}")

    log("[LOAD COMET]")
    comet_model = load_from_checkpoint(str(comet_checkpoint))
    log("[COMET MODEL READY]")

    summary_rows: list[dict[str, Any]] = []
    for lang in LANGS:
        item = parsed[lang]
        comet_data = [
            {"src": source, "mt": prediction, "ref": reference}
            for source, prediction, reference in zip(
                item["sources"], item["predictions"], item["references"]
            )
        ]

        log(f"[COMET START] {lang}, rows={len(comet_data)}")
        system_score, sentence_scores = comet_predict(
            comet_model, comet_data, args.batch_size
        )
        log(f"[COMET DONE] {lang}: COMET={system_score:.6f}")

        sentence_output = output_dir / f"m3_{lang}_sentence_scores.jsonl"
        with sentence_output.open("w", encoding="utf-8") as file:
            for index, (source, prediction, reference) in enumerate(
                zip(
                    item["sources"],
                    item["predictions"],
                    item["references"],
                )
            ):
                file.write(
                    json.dumps(
                        {
                            "row_index": index,
                            "src": source,
                            "mt": prediction,
                            "ref": reference,
                            "comet": (
                                float(sentence_scores[index])
                                if index < len(sentence_scores)
                                else None
                            ),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        metrics = {
            "language": lang,
            "rows": item["rows"],
            "BLEU": item["BLEU"],
            "COMET": float(system_score),
            "prediction_path": item["prediction_path"],
            "comet_checkpoint": str(comet_checkpoint),
            "bleu_tokenizer": "13a",
        }
        with (output_dir / f"m3_{lang}_metrics.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(metrics, file, ensure_ascii=False, indent=2)
        summary_rows.append(metrics)

    macro_bleu = sum(row["BLEU"] for row in summary_rows) / len(summary_rows)
    macro_comet = sum(row["COMET"] for row in summary_rows) / len(summary_rows)

    summary = {
        "method": "Qwen3-VL-8B Full VCVT",
        "dataset": "M3-AmbigCaps",
        "pred_root": str(pred_root),
        "languages": LANGS,
        "results": summary_rows,
        "macro_average": {"BLEU": macro_bleu, "COMET": macro_comet},
    }
    with (output_dir / "m3_sixlangs_bleu_comet_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    csv_path = output_dir / "m3_sixlangs_bleu_comet.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["language", "rows", "BLEU", "COMET"]
        )
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(
                {
                    "language": row["language"],
                    "rows": row["rows"],
                    "BLEU": f"{row['BLEU']:.6f}",
                    "COMET": f"{row['COMET']:.6f}",
                }
            )
        writer.writerow(
            {
                "language": "macro_avg",
                "rows": sum(row["rows"] for row in summary_rows),
                "BLEU": f"{macro_bleu:.6f}",
                "COMET": f"{macro_comet:.6f}",
            }
        )

    log("=" * 100)
    log("[FINAL RESULTS]")
    for row in summary_rows:
        log(
            f"{row['language']}: BLEU={row['BLEU']:.4f}, "
            f"COMET={row['COMET']:.6f}"
        )
    log(f"macro_avg: BLEU={macro_bleu:.4f}, COMET={macro_comet:.6f}")
    log(f"[CSV] {csv_path}")
    log(f"[JSON] {output_dir / 'm3_sixlangs_bleu_comet_summary.json'}")
    log("=" * 100)


if __name__ == "__main__":
    main()
