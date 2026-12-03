#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Score M3 six-language Image Direct-SFT official-test predictions.

Metrics:
  - BLEU
  - chrF++
  - COMET: Unbabel/wmt22-comet-da

BLEU / chrF++ are preferentially read from the evaluator-generated
predictions.score.json, ensuring consistency with the original evaluator.
If unavailable, the script falls back to sacreBLEU corpus scoring.

COMET runs on the visible GPU. Set CUDA_VISIBLE_DEVICES=1 externally
to use physical GPU 1.
"""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import torch


ROOT = Path("/path/to/VVT")

EXPECTED_ROWS = 1000

RUNS = {
    "hi": {
        "name": "Hindi",
        "dir": (
            ROOT
            / "outputs/official_test"
            / "image_direct_sft_m3_direct_gpu3_resize448_v3"
            / "m3_hi"
        ),
    },
    "tr": {
        "name": "Turkish",
        "dir": (
            ROOT
            / "outputs/official_test"
            / "image_direct_sft_m3_direct_gpu0_resize448_v3"
            / "m3_tr"
        ),
    },
    "cs": {
        "name": "Czech",
        "dir": (
            ROOT
            / "outputs/official_test"
            / "image_direct_sft_m3_direct_gpu0_resize448_v3"
            / "m3_cs"
        ),
    },
    "de": {
        "name": "German",
        "dir": (
            ROOT
            / "outputs/official_test"
            / "image_direct_sft_m3_direct_gpu0_resize448_v3"
            / "m3_de"
        ),
    },
    "fr": {
        "name": "French",
        "dir": (
            ROOT
            / "outputs/official_test"
            / "image_direct_sft_m3_direct_gpu0_resize448_v3"
            / "m3_fr"
        ),
    },
    "lv": {
        "name": "Latvian",
        "dir": (
            ROOT
            / "outputs/official_test"
            / "image_direct_sft_m3_direct_gpu0_resize448_v3"
            / "m3_lv"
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
        default=str(
            ROOT
            / "outputs/official_test"
            / "m3_image_direct_sft_metrics_wmt22comet_gpu1_v1"
        ),
    )

    parser.add_argument(
        "--comet-model",
        default="Unbabel/wmt22-comet-da",
    )

    parser.add_argument(
        "--comet-batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--force-lexical-rescore",
        action="store_true",
        help=(
            "Ignore predictions.score.json and recompute BLEU / chrF++ "
            "from predictions."
        ),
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
                    f"Non-object JSONL row: {path}:{line_no}"
                )

            rows.append(row)

    return rows


def require_complete_audit(lang, run_dir):
    audit_path = run_dir / "predictions.audit.json"

    if not audit_path.is_file():
        raise FileNotFoundError(
            f"[FATAL] M3-{lang}: missing audit file: {audit_path}"
        )

    audit = read_json(audit_path)

    expected = int(audit.get("expected_rows", -1))
    predicted = int(audit.get("prediction_rows", -1))
    missing = int(audit.get("missing_rows", -1))
    unresolved = int(audit.get("unresolved_error_rows", -1))
    complete = audit.get("complete") is True

    if not (
        complete
        and expected == EXPECTED_ROWS
        and predicted == EXPECTED_ROWS
        and missing == 0
        and unresolved == 0
    ):
        raise RuntimeError(
            f"[FATAL] M3-{lang}: incomplete official predictions.\n"
            + json.dumps({
                "audit_path": str(audit_path),
                "complete": complete,
                "expected_rows": expected,
                "prediction_rows": predicted,
                "missing_rows": missing,
                "unresolved_error_rows": unresolved,
            }, ensure_ascii=False, indent=2)
        )

    return audit


def normalize_metric_key(key):
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def find_numeric_metric(obj, wanted_keys):
    if isinstance(obj, dict):
        for key, value in obj.items():
            normalized_key = normalize_metric_key(key)

            if normalized_key in wanted_keys:
                if isinstance(value, (int, float)):
                    if math.isfinite(float(value)):
                        return float(value)

        for value in obj.values():
            found = find_numeric_metric(value, wanted_keys)

            if found is not None:
                return found

    elif isinstance(obj, list):
        for value in obj:
            found = find_numeric_metric(value, wanted_keys)

            if found is not None:
                return found

    return None


def lexical_from_existing_score(score_path):
    if not score_path.is_file():
        return None

    raw = read_json(score_path)

    bleu = find_numeric_metric(
        raw,
        wanted_keys={
            "bleu",
            "sacrebleu",
            "corpusbleu",
        },
    )

    chrf = find_numeric_metric(
        raw,
        wanted_keys={
            "chrf",
            "chrfpp",
            "chrf2",
            "corpuschrf",
        },
    )

    if bleu is None or chrf is None:
        return None

    return {
        "bleu": bleu,
        "chrfpp": chrf,
        "source": "existing_predictions.score.json",
        "raw_score_file": str(score_path),
    }


def lexical_fallback(predictions, refs):
    try:
        from sacrebleu.metrics import BLEU, CHRF
    except Exception as exc:
        raise RuntimeError(
            "No valid predictions.score.json was found and sacrebleu "
            "fallback is unavailable."
        ) from exc

    bleu_metric = BLEU(tokenize="13a")
    chrf_metric = CHRF(word_order=2)

    bleu = bleu_metric.corpus_score(
        predictions,
        [refs],
    ).score

    chrfpp = chrf_metric.corpus_score(
        predictions,
        [refs],
    ).score

    return {
        "bleu": float(bleu),
        "chrfpp": float(chrfpp),
        "source": "fallback_sacrebleu_tokenize13a_chrfpp",
        "raw_score_file": None,
    }


def load_language_samples(lang, run_dir):
    pred_path = run_dir / "predictions.jsonl"

    if not pred_path.is_file():
        raise FileNotFoundError(
            f"[FATAL] M3-{lang}: missing predictions: {pred_path}"
        )

    rows = read_jsonl(pred_path)

    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(
            f"[FATAL] M3-{lang}: expected {EXPECTED_ROWS} prediction rows, "
            f"got {len(rows)}: {pred_path}"
        )

    samples = []
    seen_ids = set()
    errors = []

    for index, row in enumerate(rows, start=1):
        sample_id = get_sample_id(row, f"m3_{lang}_{index:06d}")

        src = first_text(row, SOURCE_KEYS)
        ref = first_text(row, REFERENCE_KEYS)
        mt = first_text(row, PREDICTION_KEYS)

        if sample_id in seen_ids:
            errors.append({
                "row_index": index,
                "sample_id": sample_id,
                "reason": "duplicate_sample_id",
            })
            continue

        seen_ids.add(sample_id)

        if not src:
            errors.append({
                "row_index": index,
                "sample_id": sample_id,
                "reason": "missing_source_text",
                "keys": sorted(row.keys()),
            })

        if not ref:
            errors.append({
                "row_index": index,
                "sample_id": sample_id,
                "reason": "missing_reference_text",
                "keys": sorted(row.keys()),
            })

        if not mt:
            errors.append({
                "row_index": index,
                "sample_id": sample_id,
                "reason": "missing_prediction_text",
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
            f"[FATAL] M3-{lang}: invalid prediction fields.\n"
            + json.dumps(errors[:10], ensure_ascii=False, indent=2)
        )

    if len(samples) != EXPECTED_ROWS:
        raise RuntimeError(
            f"[FATAL] M3-{lang}: valid samples={len(samples)}, "
            f"expected={EXPECTED_ROWS}"
        )

    return samples


def get_comet_model(model_name):
    """
    Load the already-patched local WMT22 COMET checkpoint.

    This avoids comet.download_model() and any Hugging Face lookup.
    """
    from pathlib import Path
    from comet import load_from_checkpoint

    local_ckpt = Path(r"/path/to/VVT/cache/comet_patched/wmt22-comet-da/checkpoints/model.local_encoder.ckpt")

    if not local_ckpt.is_file():
        raise FileNotFoundError(
            f"Missing patched local COMET checkpoint: {local_ckpt}"
        )

    print(
        f"[COMET] Loading patched local checkpoint: {local_ckpt}",
        flush=True,
    )

    model = load_from_checkpoint(str(local_ckpt))

    return model, str(local_ckpt)

def run_comet(model, data, batch_size):
    variants = [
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

    for kwargs in variants:
        try:
            print(
                "[COMET_PREDICT_KWARGS]",
                json.dumps(kwargs),
                flush=True,
            )

            result = model.predict(data, **kwargs)
            return result

        except TypeError as exc:
            last_type_error = exc

    raise RuntimeError(
        "Unable to call COMET model.predict with available API variants."
    ) from last_type_error


def comet_system_score(result):
    if isinstance(result, dict):
        system_score = result.get("system_score")
        scores = result.get("scores")

    else:
        system_score = getattr(result, "system_score", None)
        scores = getattr(result, "scores", None)

    if system_score is not None:
        return float(system_score)

    if scores is not None and len(scores) > 0:
        return float(sum(float(x) for x in scores) / len(scores))

    raise RuntimeError(
        "COMET output does not contain system_score or scores."
    )


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Run with CUDA_VISIBLE_DEVICES=1."
        )

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    run_meta = {
        "metric_protocol": {
            "bleu_chrfpp": (
                "Read evaluator predictions.score.json when available; "
                "otherwise fallback to sacreBLEU BLEU(tokenize=13a) and "
                "chrF++ (word_order=2)."
            ),
            "comet": args.comet_model,
            "comet_batch_size": args.comet_batch_size,
            "physical_gpu_mapping": (
                "CUDA_VISIBLE_DEVICES externally controls the physical GPU."
            ),
        },
        "languages": {},
    }

    prepared = {}

    for lang in ["hi", "tr", "cs", "de", "fr", "lv"]:
        lang_name = RUNS[lang]["name"]
        run_dir = RUNS[lang]["dir"]

        print("=" * 110, flush=True)
        print(
            f"[PREPARE] M3-{lang} ({lang_name})",
            flush=True,
        )
        print(f"[RUN_DIR] {run_dir}", flush=True)

        require_complete_audit(lang, run_dir)

        samples = load_language_samples(lang, run_dir)

        predictions = [x["mt"] for x in samples]
        references = [x["ref"] for x in samples]

        score_path = run_dir / "predictions.score.json"

        lexical = None

        if not args.force_lexical_rescore:
            lexical = lexical_from_existing_score(score_path)

        if lexical is None:
            lexical = lexical_fallback(
                predictions=predictions,
                refs=references,
            )

        prepared[lang] = {
            "samples": samples,
            "lexical": lexical,
            "run_dir": run_dir,
        }

        run_meta["languages"][lang] = {
            "language_name": lang_name,
            "run_dir": str(run_dir),
            "prediction_file": str(run_dir / "predictions.jsonl"),
            "lexical_metric_source": lexical["source"],
            "bleu": lexical["bleu"],
            "chrfpp": lexical["chrfpp"],
            "n": len(samples),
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

    model, comet_checkpoint = get_comet_model(args.comet_model)

    run_meta["comet_checkpoint"] = comet_checkpoint

    results = []

    for lang in ["hi", "tr", "cs", "de", "fr", "lv"]:
        lang_name = RUNS[lang]["name"]
        data = [
            {
                "src": item["src"],
                "mt": item["mt"],
                "ref": item["ref"],
            }
            for item in prepared[lang]["samples"]
        ]

        print("=" * 110, flush=True)
        print(
            f"[COMET_START] M3-{lang} ({lang_name}), n={len(data)}",
            flush=True,
        )

        result = run_comet(
            model=model,
            data=data,
            batch_size=args.comet_batch_size,
        )

        comet_score = comet_system_score(result)

        lexical = prepared[lang]["lexical"]

        row = {
            "lang": lang,
            "language_name": lang_name,
            "n": len(data),
            "bleu": float(lexical["bleu"]),
            "chrfpp": float(lexical["chrfpp"]),
            "comet_wmt22_da": float(comet_score),
            "comet_wmt22_da_x100": float(comet_score * 100.0),
            "lexical_metric_source": lexical["source"],
            "run_dir": str(prepared[lang]["run_dir"]),
        }

        results.append(row)

        per_lang_path = output_root / f"m3_{lang}_metrics.json"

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
        "macro_chrfpp": sum(x["chrfpp"] for x in results) / len(results),
        "macro_comet_wmt22_da": (
            sum(x["comet_wmt22_da"] for x in results) / len(results)
        ),
        "macro_comet_wmt22_da_x100": (
            sum(x["comet_wmt22_da_x100"] for x in results) / len(results)
        ),
    }

    csv_path = output_root / "m3_sixlangs_bleu_chrfpp_comet.csv"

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
        "run_meta": run_meta,
        "per_language": results,
        "macro_average": macro,
    }

    summary_path = output_root / "m3_sixlangs_bleu_chrfpp_comet_summary.json"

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
