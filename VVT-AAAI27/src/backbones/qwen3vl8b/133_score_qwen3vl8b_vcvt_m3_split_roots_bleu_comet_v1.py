#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Score the six completed Qwen3-VL-8B Full VCVT M3 translations.

The six language results are stored in split roots:
  HI:
    /path/to/VVT/outputs/official_test/
    qwen3vl8b_vcvt_hi_a15_lr1e5_ckpt2500_gpu0_v1
  CS:
    /path/to/VVT/outputs/official_test/
    qwen3vl8b_vcvt_cs_a15_lr1e5_ckpt2500_gpu3_v1
  TR/FR/DE:
    /path/to/VVT/outputs/official_test_8b/
    qwen3vl8b_vcvt_m3_tr_fr_de_gpu1_v1
  LV:
    /path/to/VVT/outputs/official_test_8b/
    qwen3vl8b_vcvt_m3_lv_a15_lr1e5_ckpt2500_gpu0_v1

Fallback roots are used only when a primary root does not contain a
complete 1000-row prediction file.
"""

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

PRIMARY_ROOTS = {
    "hi": [
        Path(
            "/path/to/VVT/outputs/official_test/"
            "qwen3vl8b_vcvt_hi_a15_lr1e5_ckpt2500_gpu0_v1"
        ),
    ],
    "cs": [
        Path(
            "/path/to/VVT/outputs/official_test/"
            "qwen3vl8b_vcvt_cs_a15_lr1e5_ckpt2500_gpu3_v1"
        ),
    ],
    "lv": [
        Path(
            "/path/to/VVT/outputs/official_test_8b/"
            "qwen3vl8b_vcvt_m3_lv_a15_lr1e5_ckpt2500_gpu0_v1"
        ),
    ],
    "tr": [
        Path(
            "/path/to/VVT/outputs/official_test_8b/"
            "qwen3vl8b_vcvt_m3_tr_fr_de_gpu1_v1"
        ),
    ],
    "de": [
        Path(
            "/path/to/VVT/outputs/official_test_8b/"
            "qwen3vl8b_vcvt_m3_tr_fr_de_gpu1_v1"
        ),
    ],
    "fr": [
        Path(
            "/path/to/VVT/outputs/official_test_8b/"
            "qwen3vl8b_vcvt_m3_tr_fr_de_gpu1_v1"
        ),
    ],
}

FALLBACK_ROOTS = {
    "hi": [
        Path(
            "/path/to/VVT/outputs/official_test_8b/"
            "qwen3vl8b_vcvt_m3_fourlangs_ckpt2500_v1"
        ),
    ],
    "cs": [
        Path(
            "/path/to/VVT/outputs/official_test_8b/"
            "qwen3vl8b_vcvt_m3_fourlangs_ckpt2500_v1"
        ),
    ],
    "lv": [
        Path(
            "/path/to/VVT/outputs/official_test_8b/"
            "qwen3vl8b_vcvt_m3_fourlangs_ckpt2500_v1"
        ),
    ],
    "tr": [
        Path(
            "/path/to/VVT/outputs/official_test_8b/"
            "qwen3vl8b_vcvt_m3_fourlangs_ckpt2500_v1"
        ),
    ],
    "de": [
        Path(
            "/path/to/VVT/outputs/official_test_8b/"
            "qwen3vl8b_vcvt_m3_de_fr_ckpt2500_gpu0_v1"
        ),
    ],
    "fr": [
        Path(
            "/path/to/VVT/outputs/official_test_8b/"
            "qwen3vl8b_vcvt_m3_de_fr_ckpt2500_gpu0_v1"
        ),
    ],
}

PRED_KEYS = [
    "prediction",
    "pred",
    "mt",
    "hypothesis",
    "translation",
    "output_text",
    "generated_text",
    "generated_translation",
]
SRC_KEYS = [
    "src_text",
    "source_text",
    "source",
    "src",
    "input_text",
]
REF_KEYS = [
    "ref_text",
    "target_text",
    "reference",
    "ref",
    "target",
    "tgt_text",
    "tgt",
]

EXCLUDED_FILE_TOKENS = [
    "error",
    "score",
    "metric",
    "audit",
    "summary",
    "sentence",
    "with_comet",
]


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


def language_evidence(path: Path, rows: list[dict[str, Any]]) -> str:
    candidates: list[str] = [str(path).lower()]

    for row in rows[:10]:
        for key in [
            "target_lang_code",
            "target_language",
            "lang",
            "language",
            "sample_id",
            "eval_task",
            "model_label",
            "adapter_path",
        ]:
            value = row.get(key)
            if isinstance(value, str):
                candidates.append(value.lower())

    text = " ".join(candidates)

    for lang in LANGS:
        patterns = [
            f"m3_{lang}",
            f"m3-{lang}",
            f"_{lang}_",
            f"/{lang}/",
            f"_{lang}/",
            f"target_lang_code\": \"{lang}",
        ]
        if any(pattern in text for pattern in patterns):
            return lang

    # Explicit language names as a final fallback.
    names = {
        "hi": "hindi",
        "tr": "turkish",
        "lv": "latvian",
        "cs": "czech",
        "de": "german",
        "fr": "french",
    }
    for lang, name in names.items():
        if name in text:
            return lang

    return ""


def candidate_jsonl_files(root: Path) -> list[Path]:
    if not root.is_dir():
        return []

    files: list[Path] = []
    for path in root.rglob("*.jsonl"):
        lower_name = path.name.lower()
        if any(token in lower_name for token in EXCLUDED_FILE_TOKENS):
            continue
        files.append(path)

    return sorted(files)


def validate_prediction_rows(
    path: Path,
    expected_lang: str,
    expected_rows: int,
) -> tuple[list[dict[str, Any]], str]:
    rows = read_jsonl(path)

    if expected_rows > 0 and len(rows) != expected_rows:
        return rows, f"row_count={len(rows)}"

    detected_lang = language_evidence(path, rows)
    if detected_lang and detected_lang != expected_lang:
        return rows, f"detected_lang={detected_lang}"

    if not rows:
        return rows, "empty"

    first = rows[0]
    pred = first_text(first, PRED_KEYS)
    src = first_text(first, SRC_KEYS)
    ref = first_text(first, REF_KEYS)

    if not pred:
        return rows, f"missing_prediction; keys={sorted(first.keys())}"
    if not src:
        return rows, f"missing_source; keys={sorted(first.keys())}"
    if not ref:
        return rows, f"missing_reference; keys={sorted(first.keys())}"

    return rows, "ok"


def resolve_prediction(
    lang: str,
    expected_rows: int,
) -> tuple[Path, list[dict[str, Any]], str]:
    roots = [
        ("primary", root)
        for root in PRIMARY_ROOTS[lang]
    ] + [
        ("fallback", root)
        for root in FALLBACK_ROOTS[lang]
    ]

    diagnostics: list[str] = []

    for root_kind, root in roots:
        if not root.is_dir():
            diagnostics.append(f"{root_kind}: missing root: {root}")
            continue

        files = candidate_jsonl_files(root)
        if not files:
            diagnostics.append(f"{root_kind}: no candidate JSONL: {root}")
            continue

        valid: list[tuple[float, Path, list[dict[str, Any]]]] = []

        for path in files:
            rows, status = validate_prediction_rows(
                path=path,
                expected_lang=lang,
                expected_rows=expected_rows,
            )
            diagnostics.append(
                f"{root_kind}: {path}: {status}"
            )
            if status == "ok":
                valid.append((path.stat().st_mtime, path, rows))

        if valid:
            valid.sort(key=lambda item: item[0], reverse=True)
            _, path, rows = valid[0]
            return path, rows, root_kind

    raise RuntimeError(
        f"Could not resolve a complete VCVT prediction file for {lang}.\n"
        + "\n".join(diagnostics)
    )


def parse_rows(
    rows: list[dict[str, Any]],
    path: Path,
) -> tuple[list[str], list[str], list[str]]:
    sources: list[str] = []
    predictions: list[str] = []
    references: list[str] = []
    problems: list[dict[str, Any]] = []

    for index, row in enumerate(rows):
        source = first_text(row, SRC_KEYS)
        prediction = first_text(row, PRED_KEYS)
        reference = first_text(row, REF_KEYS)

        if not source or not prediction or not reference:
            problems.append(
                {
                    "row_index": index,
                    "sample_id": row.get("sample_id"),
                    "source_missing": not bool(source),
                    "prediction_missing": not bool(prediction),
                    "reference_missing": not bool(reference),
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
            f"Missing fields in {path}:\n"
            + json.dumps(problems, ensure_ascii=False, indent=2)
        )

    return sources, predictions, references


def comet_predict(model, data: list[dict[str, str]], batch_size: int):
    signature = inspect.signature(model.predict)
    params = signature.parameters
    kwargs: dict[str, Any] = {"batch_size": batch_size}

    if "num_workers" in params:
        kwargs["num_workers"] = 0
    if "progress_bar" in params:
        kwargs["progress_bar"] = True

    if "gpus" in params:
        kwargs["gpus"] = 1
    else:
        if "accelerator" in params:
            kwargs["accelerator"] = "gpu"
        if "devices" in params:
            kwargs["devices"] = 1

    log(f"[COMET KWARGS] {kwargs}")
    result = model.predict(data, **kwargs)

    if hasattr(result, "system_score"):
        return (
            float(result.system_score),
            [float(value) for value in getattr(result, "scores", [])],
        )

    if isinstance(result, dict) and "system_score" in result:
        return (
            float(result["system_score"]),
            [float(value) for value in result.get("scores", [])],
        )

    if isinstance(result, (tuple, list)) and len(result) >= 2:
        first, second = result[0], result[1]
        if isinstance(second, (int, float)):
            return float(second), [float(value) for value in first]
        if isinstance(first, (int, float)):
            return float(first), [float(value) for value in second]

    raise RuntimeError(
        f"Unsupported COMET result type: {type(result)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--comet-checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--expected-rows", type=int, default=1000)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    comet_checkpoint = Path(args.comet_checkpoint)
    if not comet_checkpoint.is_file():
        raise FileNotFoundError(comet_checkpoint)

    log("=" * 110)
    log("[METHOD] Qwen3-VL-8B Full VCVT")
    log("[DATASET] M3-AmbigCaps")
    log("[LANGUAGES] hi tr lv cs de fr")
    log(f"[CUDA_VISIBLE_DEVICES] {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    log("=" * 110)

    resolved: dict[str, dict[str, Any]] = {}

    for lang in LANGS:
        path, rows, root_kind = resolve_prediction(
            lang=lang,
            expected_rows=args.expected_rows,
        )
        sources, predictions, references = parse_rows(rows, path)

        bleu = sacrebleu.corpus_bleu(
            predictions,
            [references],
            tokenize="13a",
        ).score

        resolved[lang] = {
            "path": path,
            "root_kind": root_kind,
            "rows": len(rows),
            "sources": sources,
            "predictions": predictions,
            "references": references,
            "bleu": float(bleu),
        }

        log(
            f"[RESOLVED] {lang}: rows={len(rows)} "
            f"source={root_kind} path={path}"
        )
        log(f"[BLEU] {lang}: {bleu:.6f}")

    log(f"[LOAD COMET] {comet_checkpoint}")
    comet_model = load_from_checkpoint(str(comet_checkpoint))
    log("[COMET MODEL READY]")

    summary_rows: list[dict[str, Any]] = []

    for lang in LANGS:
        item = resolved[lang]
        data = [
            {"src": src, "mt": mt, "ref": ref}
            for src, mt, ref in zip(
                item["sources"],
                item["predictions"],
                item["references"],
            )
        ]

        log(f"[COMET START] {lang}: rows={len(data)}")
        comet_raw, sentence_scores = comet_predict(
            comet_model,
            data,
            args.batch_size,
        )
        log(
            f"[COMET DONE] {lang}: "
            f"raw={comet_raw:.8f}, x100={comet_raw * 100:.4f}"
        )

        sentence_path = (
            output_dir / f"m3_{lang}_sentence_comet.jsonl"
        )
        with sentence_path.open("w", encoding="utf-8") as file:
            for index, (src, mt, ref) in enumerate(
                zip(
                    item["sources"],
                    item["predictions"],
                    item["references"],
                )
            ):
                score = (
                    sentence_scores[index]
                    if index < len(sentence_scores)
                    else None
                )
                file.write(
                    json.dumps(
                        {
                            "row_index": index,
                            "src": src,
                            "mt": mt,
                            "ref": ref,
                            "comet": score,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        metrics = {
            "language": lang,
            "rows": item["rows"],
            "BLEU": item["bleu"],
            "COMET_raw": comet_raw,
            "COMET_x100": comet_raw * 100.0,
            "prediction_path": str(item["path"]),
            "root_kind": item["root_kind"],
        }
        summary_rows.append(metrics)

        with (
            output_dir / f"m3_{lang}_metrics.json"
        ).open("w", encoding="utf-8") as file:
            json.dump(
                metrics,
                file,
                ensure_ascii=False,
                indent=2,
            )

    macro_bleu = sum(row["BLEU"] for row in summary_rows) / len(
        summary_rows
    )
    macro_comet_raw = sum(
        row["COMET_raw"] for row in summary_rows
    ) / len(summary_rows)

    csv_path = output_dir / "m3_sixlangs_bleu_comet.csv"
    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "language",
                "rows",
                "BLEU",
                "COMET_raw",
                "COMET_x100",
                "prediction_path",
            ],
        )
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)
        writer.writerow(
            {
                "language": "macro_avg",
                "rows": sum(row["rows"] for row in summary_rows),
                "BLEU": macro_bleu,
                "COMET_raw": macro_comet_raw,
                "COMET_x100": macro_comet_raw * 100.0,
                "prediction_path": "",
            }
        )

    summary = {
        "method": "Qwen3-VL-8B Full VCVT",
        "dataset": "M3-AmbigCaps",
        "languages": LANGS,
        "results": summary_rows,
        "macro_average": {
            "BLEU": macro_bleu,
            "COMET_raw": macro_comet_raw,
            "COMET_x100": macro_comet_raw * 100.0,
        },
        "comet_checkpoint": str(comet_checkpoint),
        "bleu_tokenizer": "13a",
    }

    json_path = output_dir / "m3_sixlangs_bleu_comet_summary.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    log("=" * 110)
    log("[FINAL RESULTS]")
    for row in summary_rows:
        log(
            f"{row['language']}: "
            f"BLEU={row['BLEU']:.4f}, "
            f"COMET={row['COMET_x100']:.4f}"
        )
    log(
        f"macro_avg: BLEU={macro_bleu:.4f}, "
        f"COMET={macro_comet_raw * 100.0:.4f}"
    )
    log(f"[CSV] {csv_path}")
    log(f"[JSON] {json_path}")
    log("=" * 110)


if __name__ == "__main__":
    main()
