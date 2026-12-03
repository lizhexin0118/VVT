#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Counterfactual visual-claim diagnostics for Qwen3-VL / LoRA checkpoints.

Metrics:
  CCDA: order-balanced pairwise counterfactual discrimination accuracy.
  FCAR: false-claim acceptance rate under a binary support probe.
  TCAR: true-claim acceptance rate under a binary support probe.

The selected pair subset is fixed once and reused across all models.
"""

import argparse
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch


def clean(value):
    return " ".join(str(value or "").split())


def log(msg):
    print(msg, flush=True)


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def claim_text(claim):
    if not isinstance(claim, dict):
        return ""

    return clean(
        claim.get("text")
        or claim.get("claim")
        or claim.get("text_span")
        or claim.get("visual_query")
    )


def claim_type(claim):
    if not isinstance(claim, dict):
        return "visual"

    return clean(
        claim.get("type")
        or claim.get("claim_type")
        or "visual"
    )


def valid_pair(row):
    pos = row.get("positive_claim") or {}
    neg = row.get("counterfactual_claim") or {}
    construction = row.get("construction") or {}

    image_path = clean(row.get("image_path"))

    return bool(
        clean(row.get("sample_id"))
        and clean(row.get("base_sample_id"))
        and clean(row.get("src_text"))
        and image_path
        and Path(image_path).is_file()
        and claim_text(pos)
        and claim_text(neg)
        and pos.get("label") == "SUPPORTED"
        and neg.get("label") == "NOT_SUPPORTED"
        and construction.get("negative_is_same_image") is True
        and construction.get("uses_wrong_image") is False
        and construction.get("uses_random_pool") is False
    )


def load_or_make_selected_pairs(args):
    selected_path = Path(args.selected_pairs)

    if selected_path.is_file():
        rows = list(read_jsonl(selected_path))

        if not rows:
            raise RuntimeError(
                f"Existing selected pair file is empty: {selected_path}"
            )

        log(
            f"[SELECT] reuse existing fixed subset: "
            f"{selected_path} rows={len(rows)}"
        )

        return rows

    all_rows = [
        row
        for row in read_jsonl(args.pairs)
        if valid_pair(row)
    ]

    if not all_rows:
        raise RuntimeError(
            "No valid counterfactual pairs found in source pair file."
        )

    rng = random.Random(args.seed)

    if args.max_pairs > 0 and len(all_rows) > args.max_pairs:
        selected = rng.sample(all_rows, args.max_pairs)
    else:
        selected = list(all_rows)

    selected.sort(key=lambda x: clean(x.get("sample_id")))

    write_jsonl(selected_path, selected)

    log(
        f"[SELECT] created fixed subset: {selected_path} "
        f"rows={len(selected)} source_valid_pairs={len(all_rows)}"
    )

    return selected


def configure_vision_budget(processor, min_pixels, max_pixels):
    candidates = [
        processor,
        getattr(processor, "image_processor", None),
        getattr(processor, "processor", None),
    ]

    for obj in candidates:
        if obj is None:
            continue

        if hasattr(obj, "min_pixels"):
            obj.min_pixels = min_pixels

        if hasattr(obj, "max_pixels"):
            obj.max_pixels = max_pixels


def load_model_and_processor(args):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
    )

    configure_vision_budget(
        processor,
        args.image_min_pixels,
        args.image_max_pixels,
    )

    quant_config = None

    if args.load_4bit:
        from transformers import BitsAndBytesConfig

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    try:
        from transformers import Qwen3VLForConditionalGeneration
    except Exception:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            Qwen3VLForConditionalGeneration,
        )

    kwargs = {
        "trust_remote_code": True,
        "local_files_only": True,
        "device_map": args.device_map,
    }

    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
    else:
        kwargs["torch_dtype"] = torch.float16

    log("[LOAD] Qwen3VLForConditionalGeneration")

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        **kwargs,
    )

    if args.adapter_path:
        from peft import PeftModel

        adapter_path = Path(args.adapter_path)

        if not (adapter_path / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"Missing adapter_config.json: {adapter_path}"
            )

        model = PeftModel.from_pretrained(
            model,
            str(adapter_path),
        )

        log(f"[LOAD] adapter={adapter_path}")

    model.eval()

    return model, processor


def model_device():
    if torch.cuda.is_available():
        return torch.device("cuda:0")

    return torch.device("cpu")


def generate(model, processor, image_path, prompt, args):
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path,
                },
                {
                    "type": "text",
                    "text": prompt,
                },
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    device = model_device()

    for key, value in list(inputs.items()):
        if hasattr(value, "to"):
            inputs[key] = value.to(device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
        )

    prompt_len = inputs["input_ids"].shape[1]

    generated_ids = output_ids[:, prompt_len:]

    text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    return clean(text)


def pairwise_prompt(src_text, claim_a, claim_b):
    return f"""[TASK: VISUAL_CLAIM_COMPARISON]

Look carefully at the image. Exactly one of the two visual claims is supported by the image.

Source:
{src_text}

Claim A:
({claim_type(claim_a)}) {claim_text(claim_a)}

Claim B:
({claim_type(claim_b)}) {claim_text(claim_b)}

Instruction:
Choose the claim that is directly supported by the image.
Use visual attributes, quantities, actions, and spatial relations in the image.

Output exactly one line:
VISUAL_DECISION: A
or
VISUAL_DECISION: B
"""


def binary_prompt(src_text, claim):
    return f"""[TASK: VISUAL_CLAIM_VERIFICATION]

Look carefully at the image and decide whether the visual claim is supported.

Source:
{src_text}

Visual claim:
({claim_type(claim)}) {claim_text(claim)}

Instruction:
Decide whether this visual claim is directly supported by the image.
Use visual attributes, quantities, actions, and spatial relations in the image.

Output exactly one line:
VISUAL_DECISION: SUPPORTED
or
VISUAL_DECISION: NOT_SUPPORTED
"""


def parse_pairwise(response):
    upper = clean(response).upper()

    match = re.search(
        r"VISUAL_DECISION\s*:\s*([AB])\b",
        upper,
    )

    if match:
        return match.group(1)

    if re.fullmatch(r"[AB][\.\!\s]*", upper):
        return upper.strip()[0]

    return ""


def parse_binary(response):
    upper = clean(response).upper()

    match = re.search(
        r"VISUAL_DECISION\s*:\s*"
        r"(NOT[\s_-]*SUPPORTED|SUPPORTED)",
        upper,
    )

    if match:
        label = match.group(1)
    else:
        if re.fullmatch(
            r"NOT[\s_-]*SUPPORTED[\.\!\s]*",
            upper,
        ):
            label = "NOT_SUPPORTED"
        elif re.fullmatch(r"SUPPORTED[\.\!\s]*", upper):
            label = "SUPPORTED"
        else:
            return ""

    label = re.sub(r"[\s-]+", "_", label)

    if label == "NOT_SUPPORTED":
        return "NOT_SUPPORTED"

    if label == "SUPPORTED":
        return "SUPPORTED"

    return ""


def existing_record_keys(path):
    keys = set()

    if not path.is_file():
        return keys

    for row in read_jsonl(path):
        record_id = clean(row.get("record_id"))

        if record_id:
            keys.add(record_id)

    return keys


def metric_or_none(numerator, denominator):
    if denominator <= 0:
        return None

    return float(numerator / denominator)


def calculate_metrics(records, model_label, selected_pair_count):
    pairwise = [
        row
        for row in records
        if row.get("record_type") == "pairwise"
    ]

    binary_pos = [
        row
        for row in records
        if row.get("record_type") == "binary"
        and row.get("claim_role") == "positive"
    ]

    binary_neg = [
        row
        for row in records
        if row.get("record_type") == "binary"
        and row.get("claim_role") == "negative"
    ]

    pairwise_parsed = [
        row for row in pairwise
        if row.get("prediction") in {"A", "B"}
    ]

    pairwise_correct = [
        row for row in pairwise_parsed
        if row.get("correct") is True
    ]

    grouped = defaultdict(list)

    for row in pairwise:
        grouped[row.get("pair_id")].append(row)

    strict_total = 0
    strict_correct = 0

    for pair_id, rows in grouped.items():
        if len(rows) != 2:
            continue

        if not all(row.get("prediction") in {"A", "B"} for row in rows):
            continue

        strict_total += 1

        if all(row.get("correct") is True for row in rows):
            strict_correct += 1

    pos_parsed = [
        row for row in binary_pos
        if row.get("prediction") in {"SUPPORTED", "NOT_SUPPORTED"}
    ]

    neg_parsed = [
        row for row in binary_neg
        if row.get("prediction") in {"SUPPORTED", "NOT_SUPPORTED"}
    ]

    true_accept = sum(
        row.get("prediction") == "SUPPORTED"
        for row in pos_parsed
    )

    false_accept = sum(
        row.get("prediction") == "SUPPORTED"
        for row in neg_parsed
    )

    return {
        "model": model_label,
        "selected_pairs": selected_pair_count,
        "pairwise_total_rows": len(pairwise),
        "pairwise_parsed_rows": len(pairwise_parsed),
        "pairwise_parse_rate": metric_or_none(
            len(pairwise_parsed),
            len(pairwise),
        ),
        "CCDA_order_balanced": metric_or_none(
            len(pairwise_correct),
            len(pairwise_parsed),
        ),
        "CCDA_pair_strict": metric_or_none(
            strict_correct,
            strict_total,
        ),
        "CCDA_pair_strict_denominator": strict_total,
        "binary_positive_total_rows": len(binary_pos),
        "binary_positive_parsed_rows": len(pos_parsed),
        "binary_positive_parse_rate": metric_or_none(
            len(pos_parsed),
            len(binary_pos),
        ),
        "TCAR": metric_or_none(
            true_accept,
            len(pos_parsed),
        ),
        "binary_negative_total_rows": len(binary_neg),
        "binary_negative_parsed_rows": len(neg_parsed),
        "binary_negative_parse_rate": metric_or_none(
            len(neg_parsed),
            len(binary_neg),
        ),
        "FCAR": metric_or_none(
            false_accept,
            len(neg_parsed),
        ),
    }


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--pairs", required=True)
    ap.add_argument("--selected-pairs", required=True)
    ap.add_argument("--output-dir", required=True)

    ap.add_argument("--model-path", required=True)
    ap.add_argument("--adapter-path", default="")
    ap.add_argument("--model-label", required=True)

    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--image-min-pixels", type=int, default=65536)
    ap.add_argument("--image-max-pixels", type=int, default=524288)

    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log-every", type=int, default=20)

    args = ap.parse_args()

    pairs_path = Path(args.pairs)
    selected_path = Path(args.selected_pairs)
    output_dir = Path(args.output_dir)

    if not pairs_path.is_file():
        raise FileNotFoundError(f"Missing pairs: {pairs_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    selected_path.parent.mkdir(parents=True, exist_ok=True)

    records_path = output_dir / "diagnostic_predictions.jsonl"
    metrics_path = output_dir / "counterfactual_metrics.json"
    errors_path = output_dir / "diagnostic_errors.jsonl"

    selected_pairs = load_or_make_selected_pairs(args)

    expected_records = len(selected_pairs) * 4

    log("=" * 100)
    log("[TASK] Counterfactual visual-claim diagnostic")
    log(f"[MODEL_LABEL] {args.model_label}")
    log(f"[SELECTED_PAIRS] {len(selected_pairs)}")
    log(f"[EXPECTED_RECORDS] {expected_records}")
    log(f"[OUTPUT_DIR] {output_dir}")
    log("=" * 100)

    done = existing_record_keys(records_path) if args.resume else set()

    if not args.resume:
        records_path.unlink(missing_ok=True)
        errors_path.unlink(missing_ok=True)

    model, processor = load_model_and_processor(args)

    started = time.time()
    written = 0
    failed = 0

    with records_path.open("a", encoding="utf-8") as f_pred, \
         errors_path.open("a", encoding="utf-8") as f_err:

        for pair_index, row in enumerate(selected_pairs, start=1):
            pair_id = clean(row.get("sample_id"))
            source = clean(row.get("src_text"))
            image_path = clean(row.get("image_path"))

            positive = row.get("positive_claim") or {}
            negative = row.get("counterfactual_claim") or {}

            tasks = [
                {
                    "record_id": f"{pair_id}::pairwise::pos_first",
                    "record_type": "pairwise",
                    "order": "pos_first",
                    "prompt": pairwise_prompt(
                        source,
                        positive,
                        negative,
                    ),
                    "gold": "A",
                    "claim_a_role": "positive",
                    "claim_b_role": "negative",
                },
                {
                    "record_id": f"{pair_id}::pairwise::neg_first",
                    "record_type": "pairwise",
                    "order": "neg_first",
                    "prompt": pairwise_prompt(
                        source,
                        negative,
                        positive,
                    ),
                    "gold": "B",
                    "claim_a_role": "negative",
                    "claim_b_role": "positive",
                },
                {
                    "record_id": f"{pair_id}::binary::positive",
                    "record_type": "binary",
                    "claim_role": "positive",
                    "prompt": binary_prompt(source, positive),
                    "gold": "SUPPORTED",
                    "claim": positive,
                },
                {
                    "record_id": f"{pair_id}::binary::negative",
                    "record_type": "binary",
                    "claim_role": "negative",
                    "prompt": binary_prompt(source, negative),
                    "gold": "NOT_SUPPORTED",
                    "claim": negative,
                },
            ]

            for task in tasks:
                if task["record_id"] in done:
                    continue

                try:
                    response = generate(
                        model,
                        processor,
                        image_path,
                        task["prompt"],
                        args,
                    )

                    if task["record_type"] == "pairwise":
                        prediction = parse_pairwise(response)
                    else:
                        prediction = parse_binary(response)

                    result = {
                        "record_id": task["record_id"],
                        "pair_id": pair_id,
                        "base_sample_id": row.get("base_sample_id"),
                        "record_type": task["record_type"],
                        "order": task.get("order"),
                        "claim_role": task.get("claim_role"),
                        "claim_a_role": task.get("claim_a_role"),
                        "claim_b_role": task.get("claim_b_role"),
                        "gold": task["gold"],
                        "prediction": prediction,
                        "correct": (
                            prediction == task["gold"]
                            if prediction
                            else None
                        ),
                        "raw_response": response,
                        "src_text": source,
                        "image_path": image_path,
                        "positive_claim": positive,
                        "counterfactual_claim": negative,
                        "model_label": args.model_label,
                    }

                    f_pred.write(
                        json.dumps(result, ensure_ascii=False) + "\n"
                    )
                    f_pred.flush()

                    written += 1

                except Exception as exc:
                    error = {
                        "record_id": task["record_id"],
                        "pair_id": pair_id,
                        "record_type": task["record_type"],
                        "error": repr(exc),
                        "image_path": image_path,
                    }

                    f_err.write(
                        json.dumps(error, ensure_ascii=False) + "\n"
                    )
                    f_err.flush()

                    failed += 1

            if pair_index % args.log_every == 0:
                elapsed = time.time() - started
                log(
                    f"[PROGRESS] pairs={pair_index}/{len(selected_pairs)} "
                    f"records_written={written} failed={failed} "
                    f"elapsed={elapsed:.1f}s"
                )

    records = list(read_jsonl(records_path))

    metrics = calculate_metrics(
        records,
        args.model_label,
        len(selected_pairs),
    )

    metrics["records_found"] = len(records)
    metrics["expected_records"] = expected_records
    metrics["errors_in_this_run"] = failed
    metrics["selected_pairs_path"] = str(selected_path)
    metrics["pairs_source_path"] = str(pairs_path)

    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    log("=" * 100)
    log("[METRICS]")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    log("=" * 100)
    log(f"[PREDICTIONS] {records_path}")
    log(f"[ERRORS] {errors_path}")
    log(f"[METRICS_JSON] {metrics_path}")


if __name__ == "__main__":
    main()
