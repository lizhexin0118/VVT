#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Official evaluation for Qwen3-VL Text-only SFT adapters.

Inference:
    English source text -> target translation

No image is loaded or passed to the model.
No claim / verification / evidence / gate is used.

Outputs:
    predictions.jsonl
    errors.jsonl
    predictions.audit.json
    predictions.score.json   (BLEU + chrF++)
"""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, BitsAndBytesConfig

try:
    from transformers import Qwen3VLForConditionalGeneration as ModelClass
except ImportError:
    from transformers import AutoModelForVision2Seq as ModelClass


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

ID_KEYS = [
    "sample_id",
    "id",
    "uid",
    "example_id",
]


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--input", required=True)

    parser.add_argument("--output", required=True)
    parser.add_argument("--error-output", required=True)
    parser.add_argument("--audit-output", required=True)
    parser.add_argument("--score-output", required=True)

    parser.add_argument("--model-label", required=True)
    parser.add_argument("--target-lang-name", required=True)
    parser.add_argument("--target-lang-code", required=True)

    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--max-new-tokens", type=int, default=128)

    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--device-map", default="single")

    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--require-complete", action="store_true")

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


def load_official_inputs(input_path):
    raw_rows = read_jsonl(input_path)

    samples = []
    seen_ids = set()
    problems = []

    for row_index, row in enumerate(raw_rows, start=1):
        sample_id = get_sample_id(
            row,
            f"row_{row_index:06d}",
        )

        src_text = first_text(row, SOURCE_KEYS)
        ref_text = first_text(row, REFERENCE_KEYS)

        if sample_id in seen_ids:
            problems.append({
                "row_index": row_index,
                "sample_id": sample_id,
                "reason": "duplicate_sample_id",
            })
            continue

        seen_ids.add(sample_id)

        if not src_text:
            problems.append({
                "row_index": row_index,
                "sample_id": sample_id,
                "reason": "missing_source_text",
                "keys": sorted(row.keys()),
            })
            continue

        if not ref_text:
            problems.append({
                "row_index": row_index,
                "sample_id": sample_id,
                "reason": "missing_reference_text",
                "keys": sorted(row.keys()),
            })
            continue

        samples.append({
            "sample_id": sample_id,
            "src_text": src_text,
            "ref_text": ref_text,
        })

    if problems:
        raise RuntimeError(
            "Official input audit failed:\n"
            + json.dumps(
                problems[:20],
                ensure_ascii=False,
                indent=2,
            )
        )

    return samples


def build_messages(src_text, target_lang_name):
    return [
        {
            "role": "system",
            "content": (
                "You are a professional machine translation system. "
                "Output only the translation. Do not add explanations."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Translate the following English sentence into "
                f"{target_lang_name}.\n\n"
                f"English: {src_text}"
            ),
        },
    ]


def clean_prediction(text):
    text = str(text or "")

    for marker in [
        "<|im_end|>",
        "<|endoftext|>",
        "</s>",
    ]:
        text = text.replace(marker, " ")

    return norm_text(text)


def load_existing_predictions(output_path, valid_ids):
    if not output_path.is_file():
        return {}

    rows = read_jsonl(output_path)
    predictions = {}

    for row_index, row in enumerate(rows, start=1):
        sample_id = get_sample_id(
            row,
            f"existing_{row_index:06d}",
        )

        if sample_id not in valid_ids:
            raise RuntimeError(
                f"Existing prediction contains unknown sample_id: "
                f"{sample_id}"
            )

        if sample_id in predictions:
            raise RuntimeError(
                f"Duplicate sample_id in existing predictions: "
                f"{sample_id}"
            )

        pred = first_text(
            row,
            [
                "prediction",
                "pred_text",
                "prediction_text",
                "generated_text",
                "hypothesis",
                "output",
                "translation",
            ],
        )

        if not pred:
            raise RuntimeError(
                f"Existing prediction is empty: sample_id={sample_id}"
            )

        predictions[sample_id] = row

    return predictions


def load_model_and_tokenizer(args):
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    model_kwargs = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
        "torch_dtype": (
            torch.float16
            if args.fp16
            else torch.float32
        ),
    }

    if args.load_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        # CUDA_VISIBLE_DEVICES maps physical GPU 1 to process-local cuda:0.
        model_kwargs["device_map"] = {"": 0}

    model = ModelClass.from_pretrained(
        args.model_path,
        **model_kwargs,
    )

    if not args.load_4bit:
        model = model.to(torch.device("cuda:0"))

    model = PeftModel.from_pretrained(
        model,
        args.adapter_path,
        is_trainable=False,
    )

    model.eval()

    try:
        model.config.use_cache = True
    except Exception:
        pass

    return model, tokenizer


def generate_one(
    model,
    tokenizer,
    src_text,
    target_lang_name,
    max_length,
    max_new_tokens,
):
    messages = build_messages(
        src_text,
        target_lang_name,
    )

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )

    device = torch.device("cuda:0")

    encoded = {
        key: value.to(device)
        for key, value in encoded.items()
    }

    input_length = encoded["input_ids"].shape[1]

    if input_length >= max_length:
        raise RuntimeError(
            f"Prompt reaches max_length={max_length}; "
            "no generation budget remains."
        )

    with torch.inference_mode():
        generated_ids = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    output_ids = generated_ids[:, input_length:]

    prediction = tokenizer.batch_decode(
        output_ids,
        skip_special_tokens=True,
    )[0]

    prediction = clean_prediction(prediction)

    if not prediction:
        raise RuntimeError("Model generated an empty translation.")

    return prediction


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = Path(str(path) + ".tmp")

    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    os.replace(tmp_path, path)


def build_audit(samples, predictions, error_attempts):
    expected_ids = [x["sample_id"] for x in samples]
    expected_set = set(expected_ids)
    predicted_set = set(predictions.keys())

    missing_ids = [
        sample_id
        for sample_id in expected_ids
        if sample_id not in predicted_set
    ]

    unexpected_ids = sorted(predicted_set - expected_set)

    audit = {
        "mode": "text_only_sft",
        "expected_rows": len(samples),
        "prediction_rows": len(predictions),
        "missing_rows": len(missing_ids),
        "unresolved_error_rows": len(missing_ids),
        "error_attempt_rows": error_attempts,
        "unexpected_prediction_rows": len(unexpected_ids),
        "missing_sample_ids_head": missing_ids[:50],
        "unexpected_sample_ids_head": unexpected_ids[:50],
        "complete": (
            len(missing_ids) == 0
            and len(unexpected_ids) == 0
        ),
    }

    return audit


def score_predictions(samples, predictions):
    try:
        from sacrebleu.metrics import BLEU, CHRF
    except Exception as exc:
        raise RuntimeError(
            "sacrebleu is unavailable in this environment."
        ) from exc

    ordered_hypotheses = []
    ordered_references = []

    for sample in samples:
        sample_id = sample["sample_id"]

        pred_row = predictions[sample_id]

        hypothesis = first_text(
            pred_row,
            [
                "prediction",
                "pred_text",
                "prediction_text",
                "generated_text",
                "hypothesis",
                "output",
                "translation",
            ],
        )

        ordered_hypotheses.append(hypothesis)
        ordered_references.append(sample["ref_text"])

    bleu_metric = BLEU(tokenize="13a")
    chrf_metric = CHRF(word_order=2)

    bleu = bleu_metric.corpus_score(
        ordered_hypotheses,
        [ordered_references],
    ).score

    chrfpp = chrf_metric.corpus_score(
        ordered_hypotheses,
        [ordered_references],
    ).score

    return {
        "n": len(samples),
        "bleu": float(bleu),
        "chrfpp": float(chrfpp),
        "metric_protocol": {
            "bleu": "sacrebleu BLEU(tokenize=13a)",
            "chrfpp": "sacrebleu chrF(word_order=2)",
        },
    }


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    input_path = Path(args.input)
    output_path = Path(args.output)
    error_path = Path(args.error_output)
    audit_path = Path(args.audit_output)
    score_path = Path(args.score_output)

    for path in [
        output_path,
        error_path,
        audit_path,
        score_path,
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Missing official input file: {input_path}"
        )

    if not Path(args.adapter_path).joinpath(
        "adapter_config.json"
    ).is_file():
        raise FileNotFoundError(
            f"Missing LoRA adapter checkpoint: {args.adapter_path}"
        )

    samples = load_official_inputs(input_path)

    expected_ids = {
        sample["sample_id"]
        for sample in samples
    }

    if not args.resume:
        for path in [
            output_path,
            error_path,
            audit_path,
            score_path,
        ]:
            path.unlink(missing_ok=True)

    predictions = load_existing_predictions(
        output_path=output_path,
        valid_ids=expected_ids,
    )

    print(
        "[START]",
        json.dumps({
            "mode": "text_only_sft",
            "model_label": args.model_label,
            "target_lang_name": args.target_lang_name,
            "target_lang_code": args.target_lang_code,
            "official_input": str(input_path),
            "expected_rows": len(samples),
            "existing_predictions": len(predictions),
            "physical_gpu_visible_as": "cuda:0",
        }, ensure_ascii=False),
        flush=True,
    )

    model, tokenizer = load_model_and_tokenizer(args)

    error_attempts = 0

    with output_path.open(
        "a",
        encoding="utf-8",
    ) as pred_f, error_path.open(
        "a",
        encoding="utf-8",
    ) as err_f:
        for row_index, sample in enumerate(samples, start=1):
            sample_id = sample["sample_id"]

            if sample_id in predictions:
                continue

            try:
                prediction = generate_one(
                    model=model,
                    tokenizer=tokenizer,
                    src_text=sample["src_text"],
                    target_lang_name=args.target_lang_name,
                    max_length=args.max_length,
                    max_new_tokens=args.max_new_tokens,
                )

                record = {
                    "sample_id": sample_id,
                    "row_index": row_index,
                    "src_text": sample["src_text"],
                    "ref_text": sample["ref_text"],
                    "prediction": prediction,
                    "target_lang_name": args.target_lang_name,
                    "target_lang_code": args.target_lang_code,
                    "mode": "text_only_sft",
                }

                pred_f.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                    ) + "\n"
                )

                pred_f.flush()

                predictions[sample_id] = record

            except Exception as exc:
                error_attempts += 1

                error_record = {
                    "sample_id": sample_id,
                    "row_index": row_index,
                    "src_text": sample["src_text"],
                    "ref_text": sample["ref_text"],
                    "error_type": type(exc).__name__,
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }

                err_f.write(
                    json.dumps(
                        error_record,
                        ensure_ascii=False,
                    ) + "\n"
                )

                err_f.flush()

                print(
                    "[ERROR]",
                    json.dumps({
                        "sample_id": sample_id,
                        "row_index": row_index,
                        "error_type": type(exc).__name__,
                        "error": repr(exc),
                    }, ensure_ascii=False),
                    flush=True,
                )

            if (
                row_index % 20 == 0
                or row_index == len(samples)
            ):
                print(
                    "[PROGRESS]",
                    json.dumps({
                        "processed": row_index,
                        "expected": len(samples),
                        "predicted": len(predictions),
                        "error_attempts": error_attempts,
                    }, ensure_ascii=False),
                    flush=True,
                )

    audit = build_audit(
        samples=samples,
        predictions=predictions,
        error_attempts=error_attempts,
    )

    write_json(audit_path, audit)

    print(
        "[AUDIT]",
        json.dumps(audit, ensure_ascii=False),
        flush=True,
    )

    if not audit["complete"]:
        if args.require_complete:
            raise RuntimeError(
                "Official evaluation incomplete: "
                + json.dumps(audit, ensure_ascii=False)
            )

        return

    score = score_predictions(
        samples=samples,
        predictions=predictions,
    )

    score.update({
        "model_label": args.model_label,
        "mode": "text_only_sft",
        "target_lang_name": args.target_lang_name,
        "target_lang_code": args.target_lang_code,
        "official_input": str(input_path),
    })

    write_json(score_path, score)

    print(
        "[SCORE]",
        json.dumps(score, ensure_ascii=False),
        flush=True,
    )

    print(
        "[DONE]",
        json.dumps({
            "complete": True,
            "prediction_rows": len(predictions),
            "output": str(output_path),
            "audit": str(audit_path),
            "score": str(score_path),
        }, ensure_ascii=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
