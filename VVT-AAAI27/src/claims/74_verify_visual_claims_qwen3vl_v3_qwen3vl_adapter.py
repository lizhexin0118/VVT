# AUTO-GENERATED QWEN3-VL ADAPTER-AWARE VERIFIER
# Uses Qwen3VLForConditionalGeneration directly.
# Supports optional --adapter-path for LoRA checkpoints.
#
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_verify_visual_claims_qwen3vl_v2_fast.py

Fast/compact Qwen3-VL verifier for visual claim verification.
Compared with v1:
  - shorter prompt
  - smaller default max_new_tokens
  - optional image downscaling / max_pixels for qwen_vl_utils
  - same resume/progress/error behavior

Input row expected fields:
  sample_id, src_text, image_path, visual_claims_to_verify
"""

import argparse
import json
import os
import re
import time
import traceback
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
import torch


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def jd(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def read_done_ids(path: str) -> set:
    done = set()
    if not path or not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                sid = row.get("sample_id") or row.get("id") or row.get("uid")
                if sid is not None:
                    done.add(str(sid))
            except Exception:
                pass
    return done


def get_image_path(row: Dict[str, Any]) -> Optional[str]:
    for k in ["image_path", "img_path", "image", "image_file", "image_filename", "img"]:
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def open_image(path: str, resize_long_edge: int = 0) -> Image.Image:
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if resize_long_edge and resize_long_edge > 0:
        w, h = img.size
        m = max(w, h)
        if m > resize_long_edge:
            scale = resize_long_edge / float(m)
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            img = img.resize((nw, nh), Image.BICUBIC)
    return img


def normalize_label(x: Any) -> str:
    x = str(x or "").strip().upper().replace("-", "_")
    if x in {"SUPPORTED", "SUPPORT", "YES", "TRUE", "VISIBLE", "PRESENT"}:
        return "SUPPORTED"
    if x in {"NOT_SUPPORTED", "UNSUPPORTED", "NOT SUPPORT", "NO", "FALSE", "ABSENT", "NOT_VISIBLE", "NOT VISIBLE"}:
        return "NOT_SUPPORTED"
    return "UNCERTAIN"


def clamp_conf(x: Any, default: float = 0.5) -> float:
    try:
        v = float(x)
    except Exception:
        return default
    if v > 1.0 and v <= 100.0:
        v /= 100.0
    return max(0.0, min(1.0, v))


def strip_code_fence(s: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", s or "", flags=re.S | re.I).strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    text = strip_code_fence(text)
    if not text:
        return None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        cand = text[start:end + 1]
        cand = re.sub(r",\s*([}\]])", r"\1", cand)
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def build_prompt(src_text: str, claims: List[Dict[str, Any]]) -> str:
    lines = []
    for i, c in enumerate(claims):
        cid = str(c.get("claim_id") or f"claim_{i:02d}")
        ctype = str(c.get("type") or "entity")
        span = str(c.get("text_span") or "").strip()
        lines.append(f"{cid}\t{ctype}\t{span}")
    block = "\n".join(lines)
    return f"""Verify each claim using ONLY the image. Be conservative.
Labels: SUPPORTED, NOT_SUPPORTED, UNCERTAIN.
Do not use the sentence as proof. Do not guess identity, time, biography, or abstract events.

Source: {src_text}

Claims, one per line: claim_id<TAB>type<TAB>text
{block}

Return JSON only, no prose:
{{"claims":[{{"claim_id":"claim_00","label":"SUPPORTED|NOT_SUPPORTED|UNCERTAIN","confidence":0.0}}]}}
""".strip()


def load_model_and_processor(args):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
    )

    quant_config = None

    if args.load_4bit:
        try:
            from transformers import BitsAndBytesConfig

            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        except Exception as e:
            log(
                f"[WARN] BitsAndBytesConfig unavailable; "
                f"fallback fp16. err={e}"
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

    log("[INFO] loading Qwen3VLForConditionalGeneration")

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        **kwargs,
    )

    model.eval()

    log("[OK] loaded Qwen3VLForConditionalGeneration")

    return model, processor

def build_messages(prompt: str, image_path: Optional[str], max_pixels: int) -> List[Dict[str, Any]]:
    if image_path:
        item = {"type": "image", "image": image_path}
        if max_pixels and max_pixels > 0:
            item["max_pixels"] = int(max_pixels)
        return [{"role": "user", "content": [item, {"type": "text", "text": prompt}]}]
    return [{"role": "user", "content": prompt}]


def first_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except Exception:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def prepare_inputs(processor, prompt: str, image_path: Optional[str], args, device: torch.device):
    messages = build_messages(prompt, image_path, args.max_pixels)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    try:
        from qwen_vl_utils import process_vision_info
        image_inputs, video_inputs = process_vision_info(messages)
        kwargs = {"text": [text], "padding": True, "return_tensors": "pt"}
        if image_inputs is not None:
            kwargs["images"] = image_inputs
        if video_inputs is not None:
            kwargs["videos"] = video_inputs
        inputs = processor(**kwargs)
    except Exception:
        if image_path:
            img = open_image(image_path, args.resize_long_edge)
            inputs = processor(text=[text], images=[img], padding=True, return_tensors="pt")
        else:
            inputs = processor(text=[text], padding=True, return_tensors="pt")
    for k, v in list(inputs.items()):
        if torch.is_tensor(v):
            inputs[k] = v.to(device)
    return inputs


def generate_response(model, processor, prompt: str, image_path: str, args) -> str:
    device = first_device(model)
    inputs = prepare_inputs(processor, prompt, image_path, args, device)
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            eos_token_id=getattr(processor.tokenizer, "eos_token_id", None),
            pad_token_id=getattr(processor.tokenizer, "eos_token_id", None),
        )
    input_len = inputs["input_ids"].shape[-1]
    gen_ids = out_ids[:, input_len:]
    return processor.batch_decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()


def normalize_verified(obj: Optional[Dict[str, Any]], raw_claims: List[Dict[str, Any]], threshold: float):
    pred = {}
    parsed_ok = obj is not None and isinstance(obj.get("claims"), list)
    if parsed_ok:
        for p in obj.get("claims", []):
            if isinstance(p, dict) and p.get("claim_id") is not None:
                pred[str(p.get("claim_id"))] = p

    verified = []
    for i, c in enumerate(raw_claims):
        cid = str(c.get("claim_id") or f"claim_{i:02d}")
        p = pred.get(cid, {})
        label = normalize_label(p.get("label", "UNCERTAIN"))
        conf = clamp_conf(p.get("confidence", 0.5 if label == "UNCERTAIN" else 0.7))
        item = {
            "claim_id": cid,
            "type": c.get("type", "entity"),
            "text_span": c.get("text_span", ""),
            "visual_query": c.get("visual_query", ""),
            "label": label,
            "confidence": conf,
        }
        if "reason" in p:
            item["reason"] = str(p.get("reason") or "")[:180]
        verified.append(item)
    supported = [c for c in verified if c["label"] == "SUPPORTED" and float(c["confidence"]) >= threshold]
    return verified, supported, parsed_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--error-output", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--adapter-path", default="", help="Optional LoRA checkpoint.")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--support-threshold", type=float, default=0.70)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--max-pixels", type=int, default=401408, help="Qwen-VL image max_pixels; 0 disables.")
    ap.add_argument("--resize-long-edge", type=int, default=640, help="Fallback PIL resize long edge.")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    os.makedirs(os.path.dirname(args.error_output), exist_ok=True)
    done = read_done_ids(args.output) if args.resume else set()
    if done:
        log(f"[RESUME] loaded done ids: {len(done)}")

    log(f"[LOAD] model={args.model_path}")
    model, processor = load_model_and_processor(args)

    if args.adapter_path:
        from peft import PeftModel

        adapter = os.path.abspath(args.adapter_path)

        if not os.path.isfile(
            os.path.join(adapter, "adapter_config.json")
        ):
            raise FileNotFoundError(
                f"Missing adapter_config.json: {adapter}"
            )

        model = PeftModel.from_pretrained(model, adapter)
        model.eval()

        log(f"[LOAD] adapter={adapter}")

    seen = processed = ok = skipped = failed = parse_fail = 0
    label_counts = Counter()
    type_supported = Counter()
    t0 = time.time()

    with open(args.input, "r", encoding="utf-8") as f, \
         open(args.output, "a" if args.resume else "w", encoding="utf-8") as w, \
         open(args.error_output, "a" if args.resume else "w", encoding="utf-8") as ew:
        for line_idx, line in enumerate(f):
            if line_idx < args.start_index:
                continue
            if not line.strip():
                continue
            if args.max_samples is not None and processed >= args.max_samples:
                break
            seen += 1
            try:
                row = json.loads(line)
            except Exception as e:
                failed += 1
                ew.write(jd({"line_idx": line_idx, "error": f"json_load_failed: {e}"}) + "\n")
                ew.flush()
                continue

            sid = str(row.get("sample_id") or row.get("id") or row.get("uid") or f"line_{line_idx}")
            if args.resume and sid in done:
                continue
            processed += 1

            src = row.get("src_text") or row.get("source") or row.get("src") or ""
            image_path = get_image_path(row)
            claims = row.get("visual_claims_to_verify") or row.get("visual_claims") or []
            base = {"sample_id": sid, "src_text": src, "image_path": image_path, "num_input_claims": len(claims)}

            if not claims:
                skipped += 1
                out = dict(base, verification_status="skipped_no_claim", verified_claims=[], supported_claims=[], raw_response="")
                w.write(jd(out) + "\n"); w.flush(); continue
            if not image_path or not os.path.exists(image_path):
                skipped += 1
                out = dict(base, verification_status="skipped_no_image", verified_claims=[], supported_claims=[], raw_response="", missing_image_path=image_path)
                w.write(jd(out) + "\n"); w.flush(); continue

            try:
                prompt = build_prompt(str(src), claims)
                raw = generate_response(model, processor, prompt, image_path, args)
                obj = extract_json_object(raw)
                verified, supported, parsed_ok = normalize_verified(obj, claims, args.support_threshold)
                if not parsed_ok:
                    parse_fail += 1
                    ew.write(jd({"sample_id": sid, "line_idx": line_idx, "error": "failed_parse", "raw_response": raw}) + "\n")
                    ew.flush()
                for c in verified:
                    label_counts[c.get("label", "UNCERTAIN")] += 1
                for c in supported:
                    type_supported[c.get("type", "unknown")] += 1
                out = dict(base)
                out.update({
                    "verification_status": "ok" if parsed_ok else "failed_parse",
                    "support_threshold": args.support_threshold,
                    "verified_claims": verified,
                    "supported_claims": supported,
                    "num_supported_claims": len(supported),
                    "raw_response": raw,
                    "verifier_version": "qwen3vl_v2_fast",
                })
                w.write(jd(out) + "\n"); w.flush(); ok += 1
            except Exception as e:
                failed += 1
                err = {"sample_id": sid, "line_idx": line_idx, "error": repr(e), "traceback": traceback.format_exc()[-4000:]}
                ew.write(jd(err) + "\n"); ew.flush()
                out = dict(base, verification_status="failed_runtime", verified_claims=[], supported_claims=[], raw_response="", error=repr(e))
                w.write(jd(out) + "\n"); w.flush()

            if processed % args.log_every == 0:
                elapsed = time.time() - t0
                spd = processed / max(elapsed, 1e-6)
                log(f"[PROGRESS] processed={processed} ok={ok} skipped={skipped} failed={failed} parse_fail={parse_fail} elapsed={elapsed:.1f}s speed={spd:.3f}/s labels={dict(label_counts)} supported_types={dict(type_supported)}")

    elapsed = time.time() - t0
    log("DONE")
    log(f"seen={seen} processed={processed} ok={ok} skipped={skipped} failed={failed} parse_fail={parse_fail}")
    log(f"label_counts={dict(label_counts)}")
    log(f"supported_type_counts={dict(type_supported)}")
    log(f"output={args.output}")
    log(f"errors={args.error_output}")
    log(f"elapsed_seconds={elapsed:.2f}")


if __name__ == "__main__":
    main()
