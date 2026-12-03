#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Official-test evaluator for Qwen3-VL-4B Image Direct-SFT LoRA checkpoints.

Inference contract:
    English source + whole image -> target-language translation

This evaluator deliberately does NOT use VCVT claim extraction, visual
verification, evidence prompts, or selective fallback. It is the fair
always-image Direct-SFT baseline.
"""

import argparse
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

try:
    from transformers import BitsAndBytesConfig
except Exception:
    BitsAndBytesConfig = None

try:
    from peft import PeftModel
except Exception:
    PeftModel = None

try:
    from qwen_vl_utils import process_vision_info
except Exception:
    process_vision_info = None

try:
    import sacrebleu
except Exception:
    sacrebleu = None


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def norm(x: Any) -> str:
    return " ".join(str(x or "").strip().split())


def first(row: Dict[str, Any], keys: List[str]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def get_id(row: Dict[str, Any], fallback: str) -> str:
    return norm(first(row, [
        "sample_id", "base_sample_id", "id", "uid", "example_id",
        "row_index_nonempty",
    ])) or fallback


def get_src(row: Dict[str, Any]) -> str:
    return norm(first(row, [
        "src_text", "source", "source_text", "src", "en", "en_text",
        "english", "caption", "input",
    ]))


def get_ref(row: Dict[str, Any]) -> str:
    return norm(first(row, [
        "ref_text", "target_text", "reference", "target", "translation",
        "tgt_text", "tgt",
    ]))


def get_img(row: Dict[str, Any]) -> str:
    return norm(first(row, [
        "image_path", "reused_backbone_image_path", "img_path", "img",
        "image_file", "image_name", "filename",
    ]))


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                raise RuntimeError(f"Invalid JSONL at {path}:{line_no}: {exc}")
    return rows


def direct_prompt(src: str, lang: str) -> str:
    # This is the Direct-MMT / Image Direct-SFT prompt: no VCVT claims, no gate.
    return (
        "[TASK: DIRECT_MULTIMODAL_TRANSLATION]\n\n"
        f"Translate the English sentence into {lang}.\n\n"
        f"Source:\n{src}\n\n"
        "Image:\n"
        "The image is provided as visual context.\n\n"
        "Instruction:\n"
        "Use the image only when it helps resolve ambiguity in the source sentence. "
        "Do not add information that is not supported by the source sentence or image. "
        f"Produce only the {lang} translation."
    )


def build_messages(prompt: str, image_path: str, min_pixels: int, max_pixels: int):
    return [{
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": image_path,
                "min_pixels": min_pixels,
                "max_pixels": max_pixels,
            },
            {"type": "text", "text": prompt},
        ],
    }]


def fallback_image_inputs(messages):
    images = []
    for msg in messages:
        for item in msg.get("content", []):
            if item.get("type") != "image":
                continue
            image_path = item.get("image")
            if not image_path or not os.path.isfile(image_path):
                raise FileNotFoundError(f"Image missing: {image_path}")
            with Image.open(image_path) as image:
                images.append(image.convert("RGB"))
    return images or None


def prepare_inputs(processor, messages, device):
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    kwargs = {
        "text": [text],
        "padding": True,
        "return_tensors": "pt",
    }

    if process_vision_info is not None:
        image_inputs, video_inputs = process_vision_info(messages)
        if image_inputs is not None:
            kwargs["images"] = image_inputs
        if video_inputs is not None:
            kwargs["videos"] = video_inputs
    else:
        images = fallback_image_inputs(messages)
        if images is not None:
            kwargs["images"] = images

    return processor(**kwargs).to(device)


def load_model(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")
    if PeftModel is None:
        raise RuntimeError("peft is unavailable in this Python environment.")

    dtype = torch.bfloat16 if args.bf16 else torch.float16
    device_map = {"": 0} if args.device_map == "single" else "auto"
    qconf = None

    if args.load_4bit:
        if BitsAndBytesConfig is None:
            raise RuntimeError("BitsAndBytesConfig is unavailable for --load-4bit.")
        qconf = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    if not os.path.isfile(os.path.join(args.adapter_path, "adapter_config.json")):
        raise FileNotFoundError(
            f"Adapter config missing: {args.adapter_path}/adapter_config.json"
        )

    log(f"[LOAD] processor={args.model_path}")
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
    )

    log(
        f"[LOAD] base={args.model_path} adapter={args.adapter_path} "
        f"load_4bit={args.load_4bit} device_map={device_map} dtype={dtype}"
    )
    base = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=dtype,
        quantization_config=qconf,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )

    model = PeftModel.from_pretrained(base, args.adapter_path, is_trainable=False)
    model.eval()
    device = torch.device("cuda:0")
    log(f"[LOAD_DONE] device={device}")
    return model, processor, device


def generate_one(model, processor, src, image_path, args, device):
    prompt = direct_prompt(src, args.target_lang_name)
    messages = build_messages(
        prompt,
        image_path,
        args.image_min_pixels,
        args.image_max_pixels,
    )
    inputs = prepare_inputs(processor, messages, device)
    input_len = inputs["input_ids"].shape[-1]

    kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0,
        "pad_token_id": processor.tokenizer.eos_token_id,
    }
    if args.temperature > 0:
        kwargs["temperature"] = args.temperature
        kwargs["top_p"] = args.top_p

    with torch.no_grad():
        outputs = model.generate(**inputs, **kwargs)

    pred = processor.batch_decode(
        outputs[:, input_len:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return clean_pred(pred, args.target_lang_name), prompt


def clean_pred(text: str, lang: str) -> str:
    text = str(text or "").strip()
    text = re.sub(r"^\s*translation\s*:\s*", "", text, flags=re.I)
    text = re.sub(rf"^\s*{re.escape(lang)}\s+translation\s*:\s*", "", text, flags=re.I)
    return norm(text)


def completed_ids(pred_path: str) -> set:
    done = set()
    if not os.path.isfile(pred_path):
        return done
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                sid = str(row.get("sample_id") or "")
                if sid:
                    done.add(sid)
            except Exception:
                pass
    return done


def audit(pred_path: str, err_path: str, expected_ids: List[str], audit_path: str):
    pred_rows = []
    pred_ids = []
    if os.path.isfile(pred_path):
        with open(pred_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    pred_rows.append(row)
                    pred_ids.append(str(row.get("sample_id") or ""))

    error_ids = set()
    error_rows = 0
    if os.path.isfile(err_path):
        with open(err_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    error_rows += 1
                    try:
                        error_ids.add(str(json.loads(line).get("sample_id") or ""))
                    except Exception:
                        pass

    expected_set = set(expected_ids)
    pred_set = set(pred_ids)
    missing = sorted(expected_set - pred_set)
    duplicate = len(pred_ids) - len(pred_set)
    unresolved = sorted((error_ids & expected_set) - pred_set)

    result = {
        "expected_rows": len(expected_ids),
        "prediction_rows": len(pred_rows),
        "unique_prediction_ids": len(pred_set),
        "duplicate_prediction_rows": duplicate,
        "missing_rows": len(missing),
        "first_missing_ids": missing[:20],
        "error_log_rows": error_rows,
        "unresolved_error_rows": len(unresolved),
        "first_unresolved_error_ids": unresolved[:20],
        "complete": (
            len(pred_rows) == len(expected_ids)
            and len(pred_set) == len(expected_ids)
            and duplicate == 0
            and len(missing) == 0
            and len(unresolved) == 0
        ),
    }
    Path(audit_path).parent.mkdir(parents=True, exist_ok=True)
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def score_if_complete(pred_path: str, score_path: str):
    if sacrebleu is None:
        return
    preds, refs = [], []
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            preds.append(norm(row.get("prediction")))
            refs.append(norm(row.get("ref_text")))
    if not preds:
        return
    result = {
        "n": len(preds),
        "BLEU": sacrebleu.corpus_bleu(preds, [refs], tokenize="13a").score,
        "chrF++": sacrebleu.corpus_chrf(preds, [refs], word_order=2).score,
    }
    with open(score_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    log(f"[SCORE] {json.dumps(result, ensure_ascii=False)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--error-output", default="")
    parser.add_argument("--audit-output", default="")
    parser.add_argument("--score-output", default="")
    parser.add_argument("--model-label", default="Qwen3-VL-4B Image Direct-SFT")
    parser.add_argument("--target-lang-name", required=True)
    parser.add_argument("--target-lang-code", required=True)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--image-min-pixels", type=int, default=65536)
    parser.add_argument("--image-max-pixels", type=int, default=262144)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--device-map", choices=["single", "auto"], default="single")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    if args.fp16 and args.bf16:
        raise ValueError("Use only one of --fp16 / --bf16.")
    if not args.fp16 and not args.bf16:
        args.fp16 = True
    if args.image_min_pixels > args.image_max_pixels:
        raise ValueError("image-min-pixels cannot exceed image-max-pixels.")

    if not args.error_output:
        args.error_output = args.output + ".errors.jsonl"
    if not args.audit_output:
        args.audit_output = args.output.replace(".jsonl", ".audit.json")
    if not args.score_output:
        args.score_output = args.output.replace(".jsonl", ".score.json")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.error_output).parent.mkdir(parents=True, exist_ok=True)

    raw_rows = read_jsonl(args.input)
    selected = []
    validation = Counter()

    for idx, row in enumerate(raw_rows, 1):
        sid = get_id(row, f"row_{idx:06d}")
        src, ref, image_path = get_src(row), get_ref(row), get_img(row)
        if not src:
            validation["missing_src"] += 1
        elif not ref:
            validation["missing_ref"] += 1
        elif not image_path:
            validation["missing_image_field"] += 1
        elif not os.path.isfile(image_path):
            validation["image_not_found"] += 1
        else:
            selected.append({
                "sample_id": sid,
                "row_index": idx,
                "src_text": src,
                "ref_text": ref,
                "image_path": image_path,
            })

    if validation:
        raise RuntimeError(
            f"Official-test input validation failed: {dict(validation)}"
        )

    if args.max_samples > 0:
        if args.shuffle:
            random.Random(args.seed).shuffle(selected)
        selected = selected[:args.max_samples]

    expected_ids = [row["sample_id"] for row in selected]
    if len(expected_ids) != len(set(expected_ids)):
        raise RuntimeError("Input has duplicate sample_id values.")

    log(
        f"[INPUT] rows={len(raw_rows)} selected={len(selected)} "
        f"lang={args.target_lang_code} input={args.input}"
    )
    log(
        "[PROTOCOL] Image Direct-SFT: source + whole image -> translation; "
        "no claim, no visual verification, no evidence prompt, no fallback."
    )

    done = completed_ids(args.output) if args.resume else set()
    if done:
        log(f"[RESUME] completed_predictions={len(done)}")

    model, processor, device = load_model(args)
    stats = Counter()
    started = time.time()
    mode = "a" if args.resume else "w"

    with open(args.output, mode, encoding="utf-8") as fout, \
         open(args.error_output, mode, encoding="utf-8") as ferr:
        for seen, row in enumerate(tqdm(selected, desc="image-direct-sft-eval"), 1):
            sid = row["sample_id"]
            if sid in done:
                stats["resume_skipped"] += 1
                continue
            try:
                pred, prompt = generate_one(
                    model, processor, row["src_text"], row["image_path"], args, device
                )
                out = {
                    "sample_id": sid,
                    "_row_idx": row["row_index"],
                    "src_text": row["src_text"],
                    "ref_text": row["ref_text"],
                    "target_text": row["ref_text"],
                    "image_path": row["image_path"],
                    "prediction": pred,
                    "target_lang_name": args.target_lang_name,
                    "target_lang_code": args.target_lang_code,
                    "model_label": args.model_label,
                    "model_path": args.model_path,
                    "adapter_path": args.adapter_path,
                    "inference_mode": "image_direct_sft_whole_image_translation",
                    "prompt": prompt,
                }
                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                fout.flush()
                stats["ok"] += 1
            except Exception as exc:
                err = {
                    "sample_id": sid,
                    "_row_idx": row["row_index"],
                    "error": repr(exc),
                    "src_text": row["src_text"],
                    "image_path": row["image_path"],
                }
                ferr.write(json.dumps(err, ensure_ascii=False) + "\n")
                ferr.flush()
                stats["failed"] += 1

            if seen % args.log_every == 0:
                rate = (stats["ok"] + stats["failed"]) / max(time.time() - started, 1e-6)
                log(
                    f"[PROGRESS] seen={seen}/{len(selected)} ok={stats['ok']} "
                    f"failed={stats['failed']} resume_skipped={stats['resume_skipped']} "
                    f"speed={rate:.4f}/s"
                )

    result = audit(args.output, args.error_output, expected_ids, args.audit_output)
    log(f"[AUDIT] {json.dumps(result, ensure_ascii=False)}")
    if result["complete"]:
        score_if_complete(args.output, args.score_output)
        log("[DONE] official test completed")
    else:
        log("[INCOMPLETE] official test has missing predictions or unresolved errors")
        if args.require_complete:
            raise SystemExit(3)


if __name__ == "__main__":
    main()
