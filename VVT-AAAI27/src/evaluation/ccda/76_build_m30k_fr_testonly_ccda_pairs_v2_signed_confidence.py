#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import random
import re
import sys
import traceback
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

try:
    from qwen_vl_utils import process_vision_info
except Exception:
    process_vision_info = None


COLOR_WORDS = [
    "black", "white", "red", "blue", "green", "yellow", "orange",
    "brown", "gray", "grey", "pink", "purple", "tan", "gold",
    "silver", "beige",
]

NUMBER_WORDS = [
    "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten",
]

RELATION_SWAPS = [
    ("in front of", "behind"),
    ("behind", "in front of"),
    ("to the left of", "to the right of"),
    ("to the right of", "to the left of"),
    ("left of", "right of"),
    ("right of", "left of"),
    ("above", "below"),
    ("below", "above"),
    ("over", "under"),
    ("under", "over"),
    ("near", "far from"),
    ("next to", "far from"),
]

ACTION_SWAPS = [
    ("standing", "sitting"),
    ("sitting", "standing"),
    ("walking", "sitting"),
    ("running", "sitting"),
    ("jumping", "sitting"),
    ("riding", "standing"),
    ("swimming", "standing"),
    ("sleeping", "standing"),
    ("eating", "sleeping"),
    ("playing", "sleeping"),
]


def read_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def get_first(row, keys, default=""):
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return value
    return default


def get_claim_rows(row):
    for key in [
        "claims",
        "candidate_claims",
        "visual_claims",
        "supported_claims",
    ]:
        value = row.get(key)

        if isinstance(value, list):
            return value

        if isinstance(value, dict):
            for inner_key in [
                "claims",
                "candidate_claims",
                "visual_claims",
            ]:
                inner = value.get(inner_key)
                if isinstance(inner, list):
                    return inner

    return []


def normalize_claim(claim, index):
    if not isinstance(claim, dict):
        return None

    text = get_first(
        claim,
        [
            "text",
            "claim",
            "claim_text",
            "visual_claim",
            "phrase",
        ],
    )

    if not text:
        return None

    claim_type = str(
        get_first(
            claim,
            [
                "type",
                "claim_type",
                "kind",
            ],
            default="unknown",
        )
    ).strip().lower()

    visual_query = get_first(
        claim,
        [
            "visual_query",
            "query",
            "question",
        ],
    )

    return {
        "claim_id": str(claim.get("claim_id", f"claim_{index:02d}")),
        "type": claim_type,
        "text": str(text).strip(),
        "visual_query": str(visual_query).strip(),
    }


def replace_once_ci(text, old, new):
    pattern = re.compile(r"\b" + re.escape(old) + r"\b", flags=re.I)
    return pattern.sub(new, text, count=1)


def unique_keep_order(items):
    out = []
    seen = set()

    for item in items:
        key = item.lower().strip()

        if item and key not in seen:
            seen.add(key)
            out.append(item)

    return out


def generate_counterfactuals(text):
    candidates = []

    lower = text.lower()

    for color in COLOR_WORDS:
        if re.search(r"\b" + re.escape(color) + r"\b", lower):
            alternatives = [
                x for x in COLOR_WORDS
                if x not in {color, "grey" if color == "gray" else "gray"}
            ]

            for replacement in alternatives[:4]:
                candidates.append(
                    (
                        replace_once_ci(text, color, replacement),
                        f"color_swap:{color}->{replacement}",
                    )
                )

    for number in NUMBER_WORDS:
        if re.search(r"\b" + re.escape(number) + r"\b", lower):
            alternatives = [x for x in NUMBER_WORDS if x != number]

            for replacement in alternatives[:3]:
                candidates.append(
                    (
                        replace_once_ci(text, number, replacement),
                        f"quantity_swap:{number}->{replacement}",
                    )
                )

    digit_match = re.search(r"\b([1-9])\b", text)
    if digit_match:
        original = digit_match.group(1)

        for replacement in ["1", "2", "3", "4", "5"]:
            if replacement != original:
                candidates.append(
                    (
                        re.sub(
                            r"\b" + re.escape(original) + r"\b",
                            replacement,
                            text,
                            count=1,
                        ),
                        f"quantity_swap:{original}->{replacement}",
                    )
                )

    for source_phrase, target_phrase in RELATION_SWAPS:
        if re.search(r"\b" + re.escape(source_phrase) + r"\b", lower):
            candidates.append(
                (
                    replace_once_ci(text, source_phrase, target_phrase),
                    f"relation_swap:{source_phrase}->{target_phrase}",
                )
            )

    for source_phrase, target_phrase in ACTION_SWAPS:
        if re.search(r"\b" + re.escape(source_phrase) + r"\b", lower):
            candidates.append(
                (
                    replace_once_ci(text, source_phrase, target_phrase),
                    f"action_swap:{source_phrase}->{target_phrase}",
                )
            )

    cleaned = []

    for candidate, method in candidates:
        candidate = candidate.strip()

        if candidate and candidate.lower() != text.lower():
            cleaned.append((candidate, method))

    return unique_keep_order(
        [json.dumps({"text": x, "method": y}) for x, y in cleaned]
    )


def unpack_candidates(serialized):
    out = []

    for item in serialized:
        obj = json.loads(item)
        out.append((obj["text"], obj["method"]))

    return out


def configure_vision_budget(processor, min_pixels, max_pixels):
    image_processor = getattr(processor, "image_processor", None)

    if image_processor is None:
        return

    for name, value in [
        ("min_pixels", min_pixels),
        ("max_pixels", max_pixels),
    ]:
        try:
            setattr(image_processor, name, value)
        except Exception:
            pass


def parse_verdict(text):
    text_u = text.upper().strip()

    label = None
    confidence = None

    json_match = re.search(r"\{.*?\}", text, flags=re.S)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            raw_label = str(obj.get("label", "")).upper()
            raw_conf = obj.get("confidence", None)

            if raw_label in {"SUPPORTED", "NOT_SUPPORTED"}:
                label = raw_label

            if raw_conf is not None:
                confidence = float(raw_conf)
        except Exception:
            pass

    if label is None:
        match = re.search(
            r"\b(NOT[_\s-]*SUPPORTED|SUPPORTED)\b",
            text_u,
        )

        if match:
            label = match.group(1).replace("-", "_").replace(" ", "_")

    if confidence is None:
        match = re.search(
            r"CONFIDENCE\s*[:=]\s*([01](?:\.\d+)?|\d{1,3}%)",
            text_u,
        )

        if match:
            raw = match.group(1).strip()

            if raw.endswith("%"):
                confidence = float(raw[:-1]) / 100.0
            else:
                confidence = float(raw)

    if confidence is not None:
        confidence = max(0.0, min(1.0, confidence))

    return label, confidence


def load_model_and_processor(args):
    kwargs = {
        "device_map": args.device_map,
        "torch_dtype": torch.float16,
    }

    if args.load_4bit:
        kwargs["load_in_4bit"] = True

    processor = AutoProcessor.from_pretrained(args.model_path)
    configure_vision_budget(
        processor,
        args.image_min_pixels,
        args.image_max_pixels,
    )

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        **kwargs,
    )

    model.eval()

    return model, processor


def make_inputs(processor, image_path, prompt, device):
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": str(image_path),
                },
                {
                    "type": "text",
                    "text": prompt,
                },
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    if process_vision_info is not None:
        image_inputs, video_inputs = process_vision_info(messages)

        kwargs = {
            "text": [text],
            "images": image_inputs,
            "padding": True,
            "return_tensors": "pt",
        }

        if video_inputs is not None:
            kwargs["videos"] = video_inputs

        inputs = processor(**kwargs)
    else:
        image = Image.open(image_path).convert("RGB")

        inputs = processor(
            text=[text],
            images=[image],
            padding=True,
            return_tensors="pt",
        )

    return inputs.to(device)


def verify_claim(model, processor, image_path, claim_text, device, args):
    prompt = (
        "You are a strict visual claim verifier. "
        "Look only at the image and judge whether the claim is visibly supported. "
        "Return exactly one JSON object and no explanation. "
        'Use this schema: {"label":"SUPPORTED or NOT_SUPPORTED","confidence":0.00}. '
        f"Claim: {claim_text}"
    )

    inputs = make_inputs(
        processor,
        image_path,
        prompt,
        device,
    )

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
        )

    input_length = inputs["input_ids"].shape[1]

    decoded = processor.batch_decode(
        generated[:, input_length:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    label, confidence = parse_verdict(decoded)

    return {
        "label": label,
        "confidence": confidence,
        "raw_output": decoded,
    }


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--audit-output", required=True)
    ap.add_argument("--errors-output", required=True)
    ap.add_argument("--summary-output", required=True)

    ap.add_argument("--model-path", required=True)
    ap.add_argument("--device-map", default="cuda:0")
    ap.add_argument("--load-4bit", action="store_true")

    ap.add_argument("--min-confidence", type=float, default=0.90)
    ap.add_argument("--max-claims-per-sample", type=int, default=5)
    ap.add_argument("--max-pairs-per-sample", type=int, default=2)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--image-min-pixels", type=int, default=65536)
    ap.add_argument("--image-max-pixels", type=int, default=524288)
    ap.add_argument("--log-every", type=int, default=20)

    args = ap.parse_args()

    random.seed(args.seed)

    rows = read_jsonl(args.input)

    if args.max_samples > 0:
        rows = rows[:args.max_samples]

    if len(rows) == 0:
        raise RuntimeError("Input is empty.")

    for row in rows:
        split = str(row.get("split", row.get("raw_split", ""))).lower()

        if split and "test" not in split:
            raise RuntimeError(
                f"Non-test row detected in diagnostic input: split={split}"
            )

    model, processor = load_model_and_processor(args)
    device = next(model.parameters()).device

    pair_rows = []
    audit_rows = []
    errors = []

    stats = Counter()

    for row_index, row in enumerate(rows, start=1):
        base_id = str(
            get_first(
                row,
                ["base_sample_id", "sample_id"],
                default=f"fr_test_{row_index:06d}",
            )
        )

        source = str(
            get_first(
                row,
                ["src_text", "src_en", "source"],
            )
        )

        target = str(
            get_first(
                row,
                ["target_text", "ref_text", "tgt", "target"],
            )
        )

        image_path = str(row.get("image_path", ""))

        if not source or not image_path or not Path(image_path).is_file():
            errors.append(
                {
                    "base_sample_id": base_id,
                    "reason": "missing_source_or_image",
                    "image_path": image_path,
                }
            )
            continue

        claims = get_claim_rows(row)

        if not claims:
            stats["no_claims"] += 1
            continue

        local_pairs = 0

        for claim_index, raw_claim in enumerate(
            claims[:args.max_claims_per_sample]
        ):
            claim = normalize_claim(raw_claim, claim_index)

            if claim is None:
                stats["invalid_claim"] += 1
                continue

            stats["claims_seen"] += 1
            stats[f"type_seen::{claim['type']}"] += 1

            try:
                pos = verify_claim(
                    model,
                    processor,
                    image_path,
                    claim["text"],
                    device,
                    args,
                )
            except Exception as exc:
                errors.append(
                    {
                        "base_sample_id": base_id,
                        "claim_id": claim["claim_id"],
                        "stage": "positive_verification",
                        "error": repr(exc),
                    }
                )
                continue

            audit_rows.append(
                {
                    "base_sample_id": base_id,
                    "claim_id": claim["claim_id"],
                    "stage": "positive",
                    "claim_text": claim["text"],
                    "prediction": pos,
                }
            )

            if (
                pos["label"] != "SUPPORTED"
                or pos["confidence"] is None
                or pos["confidence"] < args.min_confidence
            ):
                stats["positive_not_highconf_supported"] += 1
                continue

            stats["positive_highconf_supported"] += 1

            candidates = unpack_candidates(
                generate_counterfactuals(claim["text"])
            )

            if not candidates:
                stats["no_counterfactual_template"] += 1
                continue

            for negative_text, method in candidates:
                try:
                    neg = verify_claim(
                        model,
                        processor,
                        image_path,
                        negative_text,
                        device,
                        args,
                    )
                except Exception as exc:
                    errors.append(
                        {
                            "base_sample_id": base_id,
                            "claim_id": claim["claim_id"],
                            "stage": "negative_verification",
                            "negative_text": negative_text,
                            "error": repr(exc),
                        }
                    )
                    continue

                audit_rows.append(
                    {
                        "base_sample_id": base_id,
                        "claim_id": claim["claim_id"],
                        "stage": "negative",
                        "claim_text": negative_text,
                        "construction_method": method,
                        "prediction": neg,
                    }
                )

                # The verifier confidence is interpreted as P(SUPPORTED).
                # Therefore a high-confidence NOT_SUPPORTED verdict requires:
                # label=NOT_SUPPORTED and P(SUPPORTED) <= 1 - min_confidence.
                negative_support_prob_max = 1.0 - args.min_confidence

                if (
                    neg["label"] != "NOT_SUPPORTED"
                    or neg["confidence"] is None
                    or neg["confidence"] > negative_support_prob_max
                ):
                    stats["negative_not_highconf_not_supported"] += 1
                    continue

                stats["negative_highconf_not_supported"] += 1

                pair_index = local_pairs

                positive_claim = {
                    "type": claim["type"],
                    "text": claim["text"],
                    "label": "SUPPORTED",
                    "confidence": pos["confidence"],
                    "claim_id": claim["claim_id"],
                    "visual_query": (
                        claim["visual_query"]
                        or f"Is '{claim['text']}' visible in the image?"
                    ),
                }

                negative_claim = {
                    "type": claim["type"],
                    "text": negative_text,
                    "label": "NOT_SUPPORTED",
                    "confidence": neg["confidence"],
                    "method": method,
                }

                pair_rows.append(
                    {
                        "sample_id": (
                            f"{base_id}::"
                            f"{claim['claim_id']}::neg{pair_index}"
                        ),
                        "base_sample_id": base_id,
                        "canonical_base_sample_id": base_id,
                        "src_text": source,
                        "target_text": target,
                        "ref_text": target,
                        "target": target,
                        "translation": target,
                        "image_path": image_path,
                        "canonical_image_path": image_path,
                        "target_image_path": image_path,
                        "target_lang_code": "fr",
                        "target_lang_name": "French",
                        "target_language": "fr",
                        "positive_claim": positive_claim,
                        "counterfactual_claim": negative_claim,
                        "evidence_text": (
                            f"- ({claim['type']}) {claim['text']}"
                        ),
                        "supported_claims": [positive_claim],
                        "construction": {
                            "version": "m30k_testonly_ccda_v1",
                            "frozen_teacher": "Qwen3-VL-4B-base",
                            "uses_same_image": True,
                            "uses_wrong_image": False,
                            "high_precision": True,
                            "min_confidence": args.min_confidence,
        "confidence_semantics": (
            "confidence is interpreted as P(SUPPORTED | image, claim). "
            "Positive claims require SUPPORTED with confidence >= min_confidence; "
            "counterfactual negatives require NOT_SUPPORTED with "
            "confidence <= 1 - min_confidence."
        ),
                            "method": method,
                        },
                    }
                )

                stats["pairs"] += 1
                stats[f"type_pairs::{claim['type']}"] += 1
                stats[f"method_pairs::{method.split(':')[0]}"] += 1

                local_pairs += 1

                if local_pairs >= args.max_pairs_per_sample:
                    break

            if local_pairs >= args.max_pairs_per_sample:
                break

        if row_index % args.log_every == 0:
            print(
                f"[PROGRESS] rows={row_index}/{len(rows)} "
                f"pairs={len(pair_rows)} "
                f"claims={stats['claims_seen']} "
                f"errors={len(errors)}",
                flush=True,
            )

    write_jsonl(args.output, pair_rows)
    write_jsonl(args.audit_output, audit_rows)
    write_jsonl(args.errors_output, errors)

    summary = {
        "protocol": "Multi30K-FR test_2016 test-only Strict CCDA",
        "input": str(args.input),
        "input_rows": len(rows),
        "output_pairs": len(pair_rows),
        "audit_rows": len(audit_rows),
        "error_rows": len(errors),
        "min_confidence": args.min_confidence,
        "max_claims_per_sample": args.max_claims_per_sample,
        "max_pairs_per_sample": args.max_pairs_per_sample,
        "stats": dict(stats),
        "output": str(args.output),
        "audit_output": str(args.audit_output),
        "errors_output": str(args.errors_output),
    }

    summary_path = Path(args.summary_output)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("=" * 100)
    print("[FINISHED] Multi30K-FR test-only counterfactual pair construction")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("=" * 100)


if __name__ == "__main__":
    main()
