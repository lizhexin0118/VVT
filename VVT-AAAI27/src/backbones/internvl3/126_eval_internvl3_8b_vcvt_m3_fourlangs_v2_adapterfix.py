#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
126_eval_internvl3_8b_vcvt_m3_fourlangs_v2_adapterfix.py

InternVL3-8B Full VCVT inference for one M3 language.

Flow:
  no claim -> source-only translation
  has claims -> verify each claim with image
  supported claim(s) -> source + verified textual evidence translation
  no supported claim -> source-only fallback

The image is used only for claim verification.
"""

import argparse
import json
import os
import re
import sys
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path

VENDOR = Path("/path/to/VVT/vendor_internvl3")
if VENDOR.is_dir():
    sys.path.insert(0, str(VENDOR))

import torch
import torchvision.transforms as T
from PIL import Image
from peft import PeftModel
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig


LANG_NAMES = {
    "hi": "Hindi",
    "tr": "Turkish",
    "lv": "Latvian",
    "cs": "Czech",
    "de": "German",
    "fr": "French",
}

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def norm(x):
    return " ".join(str(x or "").strip().split())


def first(row, keys):
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def get_src(row):
    return norm(first(row, ["src_text", "source", "source_text", "en", "caption"]))


def get_ref(row):
    return norm(first(row, ["ref_text", "target_text", "reference", "target"]))


def get_image(row):
    return first(row, ["image_path", "image", "img_path", "img", "image_file"])


def clean_claims(raw_claims, max_claims):
    output, seen = [], set()
    if not isinstance(raw_claims, list):
        return output

    for raw in raw_claims:
        if isinstance(raw, str):
            ctype, text = "visual", norm(raw)
        elif isinstance(raw, dict):
            ctype = norm(
                raw.get("type")
                or raw.get("claim_type")
                or raw.get("category")
                or "visual"
            )
            text = norm(
                raw.get("text")
                or raw.get("claim")
                or raw.get("phrase")
                or raw.get("text_span")
                or raw.get("query")
            )
        else:
            continue

        if not text:
            continue
        key = (ctype.lower(), text.lower())
        if key in seen:
            continue
        seen.add(key)
        output.append({"type": ctype, "text": text})
        if max_claims > 0 and len(output) >= max_claims:
            break
    return output


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                raise RuntimeError(f"bad JSON: {path}:{line_no}: {exc}") from exc
    return rows


def done_ids(path):
    ids = set()
    if not os.path.isfile(path):
        return ids
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                sid = row.get("sample_id") or row.get("view_id")
                if sid is not None:
                    ids.add(str(sid))
            except Exception:
                pass
    return ids


def text_prompt(src, lang_name):
    return (
        "[TASK: TEXT_TRANSLATION]\n\n"
        f"Translate the English sentence into {lang_name}.\n\n"
        f"Source:\n{src}\n\n"
        "Instruction:\n"
        "Translate based only on the source sentence. "
        "Do not add information that is not stated in the source sentence. "
        f"Produce only the {lang_name} translation."
    )


def evidence_prompt(src, claims, lang_name):
    evidence = "\n".join(
        f"- ({claim['type']}) {claim['text']}" for claim in claims
    )
    return (
        "[TASK: EVIDENCE_TRANSLATION]\n\n"
        f"Translate the English sentence into {lang_name}.\n\n"
        f"Source:\n{src}\n\n"
        "Verified visual evidence:\n"
        f"{evidence}\n\n"
        "Instruction:\n"
        "Use the verified visual evidence only if it helps resolve translation ambiguity. "
        "Do not add information that is not stated in the source sentence. "
        f"Produce only the {lang_name} translation."
    )


def verify_prompt(src, claim):
    return (
        "[TASK: VISUAL_CLAIM_VERIFICATION]\n\n"
        "Look at the image and decide whether the candidate visual claim is supported.\n\n"
        f"Source:\n{src}\n\n"
        "Image:\nThe image is provided as visual context.\n\n"
        "Candidate visual claims about the same visually verifiable entity:\n"
        f"A. ({claim.get('type', 'visual')}) {claim.get('text', '')}\n"
        "B. The image does not support claim A.\n\n"
        "Instruction:\n"
        "Choose A only if claim A is visually supported by the image. "
        "Choose B if claim A is unsupported, unclear, or not visually verifiable in the image.\n\n"
        "Output format:\n"
        "VISUAL_DECISION: A or B"
    )


def parse_decision(text):
    text = str(text or "").strip()
    match = re.search(r"VISUAL_DECISION\s*:\s*([AB])\b", text, re.I)
    if match:
        return match.group(1).upper()
    match = re.search(r"^\s*([AB])\b", text, re.I)
    if match:
        return match.group(1).upper()

    positive = re.search(r"\b(supported|support|yes|true)\b", text, re.I)
    negative = re.search(
        r"\b(not\s+supported|unsupported|no|false)\b", text, re.I
    )
    return "A" if positive and not negative else "B"


def clean_translation(text, lang_name):
    text = str(text or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    text = re.sub(r"^```(?:text)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(r"^TRANSLATION\s*:\s*", "", text, flags=re.I)
    text = re.sub(
        rf"^{re.escape(lang_name)}\s+translation\s*:\s*",
        "",
        text,
        flags=re.I,
    )
    text = re.sub(r"^Translation\s*:\s*", "", text, flags=re.I)
    return norm(text)


def image_transform(image_size):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB")),
        T.Resize(
            (image_size, image_size),
            interpolation=InterpolationMode.BICUBIC,
        ),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD),
    ])


def load_image(path, image_size, dtype, device):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        tensor = image_transform(image_size)(image).unsqueeze(0)
    return tensor.to(device=device, dtype=dtype, non_blocking=True)


def find_chat_model(peft_model):
    candidates = [peft_model]
    try:
        candidates.append(peft_model.get_base_model())
    except Exception:
        pass

    base_model = getattr(peft_model, "base_model", None)
    if base_model is not None:
        candidates.append(base_model)
        candidates.append(getattr(base_model, "model", None))

    for candidate in candidates:
        if candidate is not None and callable(getattr(candidate, "chat", None)):
            return candidate
    raise RuntimeError("InternVL chat() was not found after loading PEFT adapter")


def load_model(model_path, adapter_path):
    """
    Load the InternVL3 base model and attach the LoRA adapter to
    base_model.language_model.

    The training script applies PEFT to the language model only. Loading the
    same checkpoint onto the entire InternVL wrapper changes the expected key
    prefix and causes every LoRA tensor to be reported as missing. Such a run
    would effectively use the unadapted base model, so missing-adapter warnings
    are treated as fatal here.
    """
    if not os.path.isdir(model_path):
        raise FileNotFoundError(model_path)

    adapter_config = os.path.join(adapter_path, "adapter_config.json")
    if not os.path.isfile(adapter_config):
        raise FileNotFoundError(adapter_config)

    adapter_weights = [
        os.path.join(adapter_path, "adapter_model.safetensors"),
        os.path.join(adapter_path, "adapter_model.bin"),
    ]
    if not any(os.path.isfile(path) for path in adapter_weights):
        raise FileNotFoundError(
            f"adapter weights not found under: {adapter_path}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_fast=False,
        local_files_only=True,
    )

    qconf = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    base_model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
        quantization_config=qconf,
        device_map={"": 0},
    ).eval()

    language_model = getattr(base_model, "language_model", None)
    if language_model is None:
        raise RuntimeError(
            "InternVL3 base model has no language_model attribute"
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        language_model = PeftModel.from_pretrained(
            language_model,
            adapter_path,
            is_trainable=False,
        ).eval()

    adapter_warnings = [
        str(item.message)
        for item in caught
        if (
            "missing adapter keys" in str(item.message).lower()
            or "unexpected adapter keys" in str(item.message).lower()
        )
    ]
    if adapter_warnings:
        raise RuntimeError(
            "LoRA adapter did not load cleanly onto language_model: "
            + " | ".join(adapter_warnings[:3])
        )

    base_model.language_model = language_model
    base_model.eval()

    lora_tensor_names = [
        name
        for name, _ in base_model.language_model.named_parameters()
        if "lora_A" in name or "lora_B" in name
    ]
    if not lora_tensor_names:
        raise RuntimeError(
            "No LoRA tensors found after loading the adapter"
        )

    expected_lora_tensors = 392
    if len(lora_tensor_names) != expected_lora_tensors:
        raise RuntimeError(
            "Unexpected LoRA tensor count after loading: "
            f"got={len(lora_tensor_names)}, "
            f"expected={expected_lora_tensors}"
        )

    chat_model = base_model
    if not callable(getattr(chat_model, "chat", None)):
        raise RuntimeError("InternVL3 base model has no callable chat()")

    device = next(chat_model.parameters()).device
    vision_model = getattr(chat_model, "vision_model", None)
    if vision_model is not None:
        vision_dtype = next(vision_model.parameters()).dtype
    else:
        vision_dtype = torch.float16

    log(
        "[ADAPTER LOAD OK] "
        f"target=language_model "
        f"lora_tensors={len(lora_tensor_names)}"
    )
    log(
        f"[MODEL READY] class={chat_model.__class__.__name__} "
        f"device={device} vision_dtype={vision_dtype}"
    )

    return base_model.language_model, chat_model, tokenizer, device, vision_dtype


def generate(chat_model, tokenizer, prompt, pixel_values, max_new_tokens):
    question = f"<image>\n{prompt}" if pixel_values is not None else prompt
    generation_config = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "num_beams": 1,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        ),
    }
    with torch.inference_mode():
        response = chat_model.chat(
            tokenizer,
            pixel_values,
            question,
            generation_config,
            history=None,
            return_history=False,
        )
    if isinstance(response, tuple):
        response = response[0]
    return str(response or "").strip()


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lang", required=True, choices=sorted(LANG_NAMES))
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-claims", type=int, default=5)
    parser.add_argument("--max-supported", type=int, default=3)
    parser.add_argument("--verify-max-new-tokens", type=int, default=16)
    parser.add_argument("--translate-max-new-tokens", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    lang_name = LANG_NAMES[args.lang]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_path = output_dir / "predictions.jsonl"
    error_path = output_dir / "errors.jsonl"
    summary_path = output_dir / "run_summary.json"
    route_path = output_dir / "route_summary.json"

    rows = [
        row for row in read_jsonl(args.input)
        if get_src(row) and get_ref(row)
    ]
    if args.max_samples > 0:
        rows = rows[:args.max_samples]

    missing = []
    for row in rows:
        claims = clean_claims(
            row.get("claims") or row.get("visual_claims"),
            args.max_claims,
        )
        if claims and not os.path.isfile(get_image(row)):
            missing.append((row.get("sample_id"), get_image(row)))
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} claim-bearing rows have missing images; "
            f"first={missing[:5]}"
        )

    completed_ids = done_ids(str(pred_path)) if args.resume else set()
    mode = "a" if args.resume else "w"

    log("=" * 100)
    log(f"[LANG] {args.lang}/{lang_name}")
    log(f"[INPUT] {args.input}")
    log(f"[ROWS] {len(rows)}")
    log(f"[ADAPTER] {args.adapter_path}")
    log(f"[OUTPUT] {output_dir}")
    log(f"[RESUME DONE] {len(completed_ids)}")
    log("=" * 100)

    peft_model, chat_model, tokenizer, device, vision_dtype = load_model(
        args.model_path,
        args.adapter_path,
    )

    ok = failed = 0
    route_counts = Counter()
    decision_counts = Counter()
    start = time.time()

    with open(pred_path, mode, encoding="utf-8") as pred_writer, \
         open(error_path, mode, encoding="utf-8") as error_writer:

        for row_index, row in enumerate(rows):
            sample_id = str(
                row.get("sample_id")
                or row.get("view_id")
                or f"{args.lang}_{row_index:06d}"
            )
            if sample_id in completed_ids:
                continue

            src = get_src(row)
            ref = get_ref(row)
            image_path = get_image(row)
            claims = clean_claims(
                row.get("claims") or row.get("visual_claims"),
                args.max_claims,
            )

            try:
                verification_outputs = []
                supported_claims = []

                if not claims:
                    translation_prompt = text_prompt(src, lang_name)
                    raw_translation = generate(
                        chat_model,
                        tokenizer,
                        translation_prompt,
                        None,
                        args.translate_max_new_tokens,
                    )
                    used_mode = "text_translation"
                    route = "source_only_no_claim"
                else:
                    pixel_values = load_image(
                        image_path,
                        args.image_size,
                        vision_dtype,
                        device,
                    )

                    for claim_index, claim in enumerate(claims, 1):
                        raw_verify = generate(
                            chat_model,
                            tokenizer,
                            verify_prompt(src, claim),
                            pixel_values,
                            args.verify_max_new_tokens,
                        )
                        decision = parse_decision(raw_verify)
                        is_supported = decision == "A"
                        decision_counts[decision] += 1
                        verification_outputs.append({
                            "idx": claim_index,
                            "claim": claim,
                            "raw_output": raw_verify,
                            "decision": decision,
                            "supported": is_supported,
                        })
                        if is_supported:
                            supported_claims.append(claim)

                    del pixel_values
                    supported_claims = supported_claims[:args.max_supported]

                    if supported_claims:
                        translation_prompt = evidence_prompt(
                            src, supported_claims, lang_name
                        )
                        used_mode = "verified_evidence_translation"
                        route = "verified_evidence_translation"
                    else:
                        translation_prompt = text_prompt(src, lang_name)
                        used_mode = "fallback_text_translation"
                        route = "fallback_text_translation"

                    raw_translation = generate(
                        chat_model,
                        tokenizer,
                        translation_prompt,
                        None,
                        args.translate_max_new_tokens,
                    )

                prediction = clean_translation(raw_translation, lang_name)
                if not prediction:
                    raise RuntimeError("empty prediction")

                output_row = {
                    "sample_id": sample_id,
                    "view_id": row.get("view_id", ""),
                    "claim_mode": (
                        "has_visual_claim" if claims else "no_visual_claim"
                    ),
                    "used_translation_mode": used_mode,
                    "route": route,
                    "src_text": src,
                    "target_text": ref,
                    "ref_text": ref,
                    "prediction": prediction,
                    "image_path": image_path,
                    "claims": claims,
                    "supported_claims": supported_claims,
                    "num_claims": len(claims),
                    "num_supported_claims": len(supported_claims),
                    "verification_outputs": verification_outputs,
                    "translation_prompt": translation_prompt,
                    "raw_translation": raw_translation,
                    "target_lang_code": args.lang,
                    "target_lang_name": lang_name,
                    "model_path": args.model_path,
                    "adapter_path": args.adapter_path,
                    "checkpoint": Path(args.adapter_path).name,
                }
                pred_writer.write(
                    json.dumps(output_row, ensure_ascii=False) + "\n"
                )
                pred_writer.flush()
                route_counts[route] += 1
                ok += 1

            except Exception as exc:
                failed += 1
                error_writer.write(json.dumps({
                    "row_index": row_index,
                    "sample_id": sample_id,
                    "src_text": src,
                    "ref_text": ref,
                    "image_path": image_path,
                    "claims": claims,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }, ensure_ascii=False) + "\n")
                error_writer.flush()
                log(
                    f"[ERROR] row={row_index} id={sample_id} "
                    f"{type(exc).__name__}: {exc}"
                )

            done = ok + failed
            if done % args.log_every == 0:
                log(
                    f"[PROGRESS] done={done} ok={ok} failed={failed} "
                    f"routes={dict(route_counts)} "
                    f"elapsed_min={(time.time()-start)/60:.2f}"
                )

    del peft_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    all_rows = read_jsonl(str(pred_path))
    final_routes = Counter(row.get("route", "unknown") for row in all_rows)
    all_verifications = [
        item
        for row in all_rows
        for item in row.get("verification_outputs", [])
    ]
    final_decisions = Counter(
        item.get("decision", "unknown") for item in all_verifications
    )

    write_json(summary_path, {
        "lang": args.lang,
        "target_lang_name": lang_name,
        "model_path": args.model_path,
        "adapter_path": args.adapter_path,
        "input_path": args.input,
        "output_dir": str(output_dir),
        "expected_rows": len(rows),
        "prediction_rows": len(all_rows),
        "errors_this_run": failed,
        "elapsed_seconds_this_run": time.time() - start,
        "decode": {
            "do_sample": False,
            "num_beams": 1,
            "image_size": args.image_size,
            "max_claims": args.max_claims,
            "max_supported": args.max_supported,
            "verify_max_new_tokens": args.verify_max_new_tokens,
            "translate_max_new_tokens": args.translate_max_new_tokens,
        },
    })
    write_json(route_path, {
        "total_rows": len(all_rows),
        "route_counts": dict(final_routes),
        "route_rates": {
            key: value / max(1, len(all_rows))
            for key, value in final_routes.items()
        },
        "verification_calls": len(all_verifications),
        "average_verification_calls_per_input": (
            len(all_verifications) / max(1, len(all_rows))
        ),
        "verification_decisions": dict(final_decisions),
        "supported_claims": sum(
            len(row.get("supported_claims", [])) for row in all_rows
        ),
    })

    log("=" * 100)
    log("[INFERENCE COMPLETE]")
    log(f"[ROWS] {len(all_rows)}/{len(rows)}")
    log(f"[ROUTES] {dict(final_routes)}")
    log(f"[PRED] {pred_path}")
    log(f"[ERROR] {error_path}")
    log(f"[SUMMARY] {summary_path}")
    log(f"[ROUTES] {route_path}")
    log("=" * 100)


if __name__ == "__main__":
    main()
