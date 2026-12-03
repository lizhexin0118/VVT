#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import json
import math
import re
from pathlib import Path

import torch


ROOT = Path("/path/to/VVT")
EXPECTED_ROWS = 1000

RUNS = {
    "de": {
        "name": "German",
        "dir": (
            ROOT
            / "outputs/official_test"
            / "image_direct_sft_m30k_direct_gpu2_resize448_v3"
            / "m30k_de"
        ),
    },
    "fr": {
        "name": "French",
        "dir": (
            ROOT
            / "outputs/official_test"
            / "image_direct_sft_m30k_direct_gpu2_resize448_v3"
            / "m30k_fr"
        ),
    },
    "cs": {
        "name": "Czech",
        "dir": (
            ROOT
            / "outputs/official_test"
            / "image_direct_sft_m30k_direct_gpu2_resize448_v3"
            / "m30k_cs"
        ),
    },
}

SOURCE_KEYS = [
    "src_text",
    "source_text",
    "source",
    "src",
    "en",
    "english",
    "input",
]

REFERENCE_KEYS = [
    "ref_text",
    "reference",
    "target_text",
    "target",
    "gold",
    "ref",
]

PREDICTION_KEYS = [
    "prediction",
    "pred_text",
    "prediction_text",
    "generated_text",
    "hypothesis",
    "hyp",
    "mt",
    "output",
    "output_text",
    "translation",
]

ID_KEYS = [
    "sample_id",
    "id",
    "uid",
    "example_id",
]


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-root",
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
        "--force-lexical-rescore",
        action="store_true",
    )

    return parser.parse_args()


def norm_text(value):
    return " ".join(str(value or "").strip().split())


def first_text(row, keys):
    for key in keys:
        value = row.get(key)

        if isinstance(value, str) and value.strip():
            return norm_text(value)

    return ""


def get_sample_id(row, fallback):
    return first_text(row, ID_KEYS) or fallback


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    rows = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSONL: {path}:{line_no}: {exc}"
                )

            if not isinstance(row, dict):
                raise RuntimeError(
                    f"Expected JSON object: {path}:{line_no}"
                )

            rows.append(row)

    return rows


def require_complete_audit(lang, run_dir):
    audit_path = run_dir / "predictions.audit.json"

    if not audit_path.is_file():
        raise FileNotFoundError(
            f"M30K-{lang}: missing audit file: {audit_path}"
        )

    x = read_json(audit_path)

    complete = x.get("complete") is True
    expected = int(x.get("expected_rows", -1))
    predicted = int(x.get("prediction_rows", -1))
    missing = int(x.get("missing_rows", -1))
    unresolved = int(x.get("unresolved_error_rows", -1))

    ok = (
        complete
        and expected == EXPECTED_ROWS
        and predicted == EXPECTED_ROWS
        and missing == 0
        and unresolved == 0
    )

    if not ok:
        raise RuntimeError(
            f"M30K-{lang}: incomplete official predictions:\n"
            + json.dumps({
                "audit_path": str(audit_path),
                "complete": complete,
                "expected_rows": expected,
                "prediction_rows": predicted,
                "missing_rows": missing,
                "unresolved_error_rows": unresolved,
            }, ensure_ascii=False, indent=2)
        )


def normalize_key(key):
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def numeric_from_value(value):
    if isinstance(value, (int, float)):
        value = float(value)

        if math.isfinite(value):
            return value

    if isinstance(value, dict):
        for key in ["score", "value", "corpus_score"]:
            candidate = value.get(key)

            if isinstance(candidate, (int, float)):
                candidate = float(candidate)

                if math.isfinite(candidate):
                    return candidate

    return None


def find_metric(obj, aliases):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if normalize_key(key) in aliases:
                number = numeric_from_value(value)

                if number is not None:
                    return number

        for value in obj.values():
            found = find_metric(value, aliases)

            if found is not None:
                return found

    if isinstance(obj, list):
        for value in obj:
            found = find_metric(value, aliases)

            if found is not None:
                return found

    return None


def lexical_from_evaluator(score_path):
    if not score_path.is_file():
        return None

    raw = read_json(score_path)

    bleu = find_metric(
        raw,
        aliases={
            "bleu",
            "sacrebleu",
            "corpusbleu",
        },
    )

    chrfpp = find_metric(
        raw,
        aliases={
            "chrf",
            "chrfpp",
            "chrf2",
            "corpuschrf",
        },
    )

    if bleu is None or chrfpp is None:
        return None

    return {
        "bleu": float(bleu),
        "chrfpp": float(chrfpp),
        "source": "existing_predictions.score.json",
    }


def lexical_fallback(predictions, references):
    from sacrebleu.metrics import BLEU, CHRF

    bleu_metric = BLEU(tokenize="13a")
    chrf_metric = CHRF(word_order=2)

    bleu = bleu_metric.corpus_score(
        predictions,
        [references],
    ).score

    chrfpp = chrf_metric.corpus_score(
        predictions,
        [references],
    ).score

    return {
        "bleu": float(bleu),
        "chrfpp": float(chrfpp),
        "source": "fallback_sacrebleu_tokenize13a_chrfpp",
    }


def load_samples(lang, run_dir):
    pred_path = run_dir / "predictions.jsonl"

    if not pred_path.is_file():
        raise FileNotFoundError(
            f"M30K-{lang}: missing predictions: {pred_path}"
        )

    rows = read_jsonl(pred_path)

    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(
            f"M30K-{lang}: expected {EXPECTED_ROWS} predictions, "
            f"got {len(rows)}"
        )

    samples = []
    seen_ids = set()
    errors = []

    for idx, row in enumerate(rows, start=1):
        sample_id = get_sample_id(
            row,
            f"m30k_{lang}_{idx:06d}",
        )

        src = first_text(row, SOURCE_KEYS)
        ref = first_text(row, REFERENCE_KEYS)
        mt = first_text(row, PREDICTION_KEYS)

        if sample_id in seen_ids:
            errors.append({
                "row_index": idx,
                "sample_id": sample_id,
                "reason": "duplicate_sample_id",
            })
            continue

        seen_ids.add(sample_id)

        if not src:
            errors.append({
                "row_index": idx,
                "sample_id": sample_id,
                "reason": "missing_source",
                "keys": sorted(row.keys()),
            })

        if not ref:
            errors.append({
                "row_index": idx,
                "sample_id": sample_id,
                "reason": "missing_reference",
                "keys": sorted(row.keys()),
            })

        if not mt:
            errors.append({
                "row_index": idx,
                "sample_id": sample_id,
                "reason": "missing_prediction",
                "keys": sorted(row.keys()),
            })

        if src and ref and mt:
            samples.append({
                "sample_id": sample_id,
                "src": src,
                "ref": ref,
                "mt": mt,
            })

    if errors:
        raise RuntimeError(
            f"M30K-{lang}: malformed prediction rows:\n"
            + json.dumps(errors[:10], ensure_ascii=False, indent=2)
        )

    if len(samples) != EXPECTED_ROWS:
        raise RuntimeError(
            f"M30K-{lang}: valid samples={len(samples)}, "
            f"expected={EXPECTED_ROWS}"
        )

    return samples


def load_local_comet(checkpoint_path):
    from comet import load_from_checkpoint

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Missing patched COMET checkpoint: {checkpoint_path}"
        )

    print(
        f"[COMET] Loading patched local checkpoint: {checkpoint_path}",
        flush=True,
    )

    model = load_from_checkpoint(str(checkpoint_path))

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
        {
            "batch_size": batch_size,
        },
    ]

    last_type_error = None

    for kwargs in attempts:
        try:
            print(
                "[COMET_PREDICT_KWARGS]",
                json.dumps(kwargs),
                flush=True,
            )

            return model.predict(data, **kwargs)

        except TypeError as exc:
            last_type_error = exc

    raise RuntimeError(
        "Cannot call COMET predict() with supported API variants."
    ) from last_type_error


def get_system_score(result):
    if isinstance(result, dict):
        score = result.get("system_score")
        scores = result.get("scores")
    else:
        score = getattr(result, "system_score", None)
        scores = getattr(result, "scores", None)

    if score is not None:
        return float(score)

    if scores:
        return float(sum(float(x) for x in scores) / len(scores))

    raise RuntimeError(
        "COMET output contains neither system_score nor scores."
    )


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Launch with CUDA_VISIBLE_DEVICES=1."
        )

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    prepared = {}

    for lang in ["de", "fr", "cs"]:
        run_dir = RUNS[lang]["dir"]

        print("=" * 110, flush=True)
        print(
            f"[PREPARE] M30K-{lang} ({RUNS[lang]['name']})",
            flush=True,
        )
        print(f"[RUN_DIR] {run_dir}", flush=True)

        require_complete_audit(lang, run_dir)

        samples = load_samples(lang, run_dir)

        predictions = [x["mt"] for x in samples]
        references = [x["ref"] for x in samples]

        lexical = None

        if not args.force_lexical_rescore:
            lexical = lexical_from_evaluator(
                run_dir / "predictions.score.json"
            )

        if lexical is None:
            lexical = lexical_fallback(
                predictions,
                references,
            )

        prepared[lang] = {
            "samples": samples,
            "lexical": lexical,
            "run_dir": run_dir,
        }

        print(
            "[LEXICAL]",
            json.dumps({
                "lang": lang,
                "n": len(samples),
                "bleu": lexical["bleu"],
                "chrfpp": lexical["chrfpp"],
                "source": lexical["source"],
            }, ensure_ascii=False),
            flush=True,
        )

    model = load_local_comet(args.comet_checkpoint)

    results = []

    for lang in ["de", "fr", "cs"]:
        samples = prepared[lang]["samples"]

        comet_data = [
            {
                "src": item["src"],
                "mt": item["mt"],
                "ref": item["ref"],
            }
            for item in samples
        ]

        print("=" * 110, flush=True)
        print(
            f"[COMET_START] M30K-{lang} "
            f"({RUNS[lang]['name']}), n={len(comet_data)}",
            flush=True,
        )

        prediction_result = comet_predict(
            model=model,
            data=comet_data,
            batch_size=args.comet_batch_size,
        )

        comet_score = get_system_score(prediction_result)
        lexical = prepared[lang]["lexical"]

        row = {
            "lang": lang,
            "language_name": RUNS[lang]["name"],
            "n": len(comet_data),
            "bleu": float(lexical["bleu"]),
            "chrfpp": float(lexical["chrfpp"]),
            "comet_wmt22_da": float(comet_score),
            "comet_wmt22_da_x100": float(comet_score * 100.0),
            "lexical_metric_source": lexical["source"],
            "run_dir": str(prepared[lang]["run_dir"]),
        }

        results.append(row)

        per_lang_path = output_root / f"m30k_{lang}_metrics.json"

        per_lang_path.write_text(
            json.dumps(row, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print(
            "[COMET_DONE]",
            json.dumps(row, ensure_ascii=False),
            flush=True,
        )

        torch.cuda.empty_cache()

    macro = {
        "languages": len(results),
        "total_samples": sum(x["n"] for x in results),
        "macro_bleu": sum(x["bleu"] for x in results) / len(results),
        "macro_chrfpp": (
            sum(x["chrfpp"] for x in results) / len(results)
        ),
        "macro_comet_wmt22_da": (
            sum(x["comet_wmt22_da"] for x in results) / len(results)
        ),
        "macro_comet_wmt22_da_x100": (
            sum(x["comet_wmt22_da_x100"] for x in results)
            / len(results)
        ),
    }

    csv_path = (
        output_root
        / "m30k_three_langs_bleu_chrfpp_comet.csv"
    )

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "lang",
                "language_name",
                "n",
                "bleu",
                "chrfpp",
                "comet_wmt22_da",
                "comet_wmt22_da_x100",
                "lexical_metric_source",
                "run_dir",
            ],
        )

        writer.writeheader()

        for row in results:
            writer.writerow(row)

    summary = {
        "comet_checkpoint": str(args.comet_checkpoint),
        "per_language": results,
        "macro_average": macro,
        "metric_protocol": {
            "bleu_chrfpp": (
                "Prefer evaluator predictions.score.json; otherwise "
                "fallback to sacreBLEU BLEU(tokenize=13a) and chrF++."
            ),
            "comet": "patched local wmt22-comet-da",
        },
    }

    summary_path = (
        output_root
        / "m30k_three_langs_bleu_chrfpp_comet_summary.json"
    )

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=" * 110, flush=True)
    print("[FINAL_TABLE]", flush=True)
    print(
        "lang\tlanguage\tn\tBLEU\tchrF++\tCOMET\tCOMET_x100",
        flush=True,
    )

    for row in results:
        print(
            f"{row['lang']}\t"
            f"{row['language_name']}\t"
            f"{row['n']}\t"
            f"{row['bleu']:.4f}\t"
            f"{row['chrfpp']:.4f}\t"
            f"{row['comet_wmt22_da']:.6f}\t"
            f"{row['comet_wmt22_da_x100']:.4f}",
            flush=True,
        )

    print(
        "macro\tALL\t"
        f"{macro['total_samples']}\t"
        f"{macro['macro_bleu']:.4f}\t"
        f"{macro['macro_chrfpp']:.4f}\t"
        f"{macro['macro_comet_wmt22_da']:.6f}\t"
        f"{macro['macro_comet_wmt22_da_x100']:.4f}",
        flush=True,
    )

    print("=" * 110, flush=True)
    print(f"[CSV] {csv_path}", flush=True)
    print(f"[SUMMARY] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
