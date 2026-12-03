#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_verify_visual_claims_qwen3vl_v1.py

Purpose
-------
Verify Stanza-extracted source-side visual-verifiable claims against the paired image
using an offline Qwen3-VL model.

Input JSONL row expected fields:
  - sample_id
  - src_text
  - image_path
  - visual_claims_to_verify: list of {claim_id, type, text_span, visual_query, ...}

Output JSONL row fields:
  - sample_id, src_text, image_path
  - verification_status: ok / skipped_no_image / skipped_no_claim / failed_parse / failed_runtime
  - verified_claims: list of {claim_id, type, text_span, label, confidence, visual_evidence, reason}
  - supported_claims: subset label==SUPPORTED and confidence>=threshold
  - raw_response

Designed for offline server use. It supports resume, progress logging, 4-bit loading,
and robust parsing of imperfect JSON responses.
"""

import argparse
import json
import os
import re
import sys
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
                continue
    return done


def safe_json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def get_image_path(row: Dict[str, Any]) -> Optional[str]:
    for k in ["image_path", "img_path", "image", "image_file", "image_filename", "img"]:
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def open_image(path: str) -> Image.Image:
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def normalize_label(x: str) -> str:
    x = str(x or "").strip().upper()
    if x in {"SUPPORT", "SUPPORTED", "YES", "TRUE", "VISIBLE", "PRESENT"}:
        return "SUPPORTED"
    if x in {"NOT_SUPPORTED", "NOT SUPPORT", "UNSUPPORTED", "NO", "FALSE", "ABSENT", "NOT_VISIBLE", "NOT VISIBLE"}:
        return "NOT_SUPPORTED"
    return "UNCERTAIN"


def clamp_conf(x: Any) -> float:
    try:
        v = float(x)
    except Exception:
        return 0.5
    if v > 1.0 and v <= 100.0:
        v = v / 100.0
    return max(0.0, min(1.0, v))


def strip_code_fence(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    text = strip_code_fence(text)

    # Remove Qwen-style thinking block if present.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()

    # Direct parse.
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Parse first balanced-ish JSON object.
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidate = text[start:end + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    # Repair common trailing commas.
    if start >= 0 and end > start:
        candidate = text[start:end + 1]
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    return None


def build_prompt(src_text: str, claims: List[Dict[str, Any]]) -> str:
    claim_lines = []
    for c in claims:
        cid = str(c.get("claim_id") or f"claim_{len(claim_lines):02d}")
        ctype = str(c.get("type") or "entity")
        span = str(c.get("text_span") or "").strip()
        query = str(c.get("visual_query") or "").strip()
        claim_lines.append(f"- claim_id: {cid}; type: {ctype}; text_span: {span}; visual_query: {query}")

    claims_block = "\n".join(claim_lines)
    return f"""You are verifying whether source-side translation-relevant visual claims are supported by the image.

Task:
For each claim, decide whether the image supports it.

Labels:
- SUPPORTED: the claim is clearly visible or strongly supported by the image.
- NOT_SUPPORTED: the image clearly contradicts the claim or the claimed object/attribute/relation/action is absent.
- UNCERTAIN: the image is ambiguous, too small, occluded, or cannot verify the claim.

Important rules:
1. Verify only visual evidence. Do not use world knowledge or guess from the sentence.
2. Do not infer invisible events, biography, time, identity, or abstract meanings.
3. Be conservative. Use UNCERTAIN when the image does not clearly show the claim.
4. Return JSON only. Do not include explanations outside JSON.

Source sentence:
{src_text}

Claims:
{claims_block}

Return exactly this JSON schema:
{{
  "claims": [
    {{
      "claim_id": "claim_00",
      "label": "SUPPORTED | NOT_SUPPORTED | UNCERTAIN",
      "confidence": 0.0,
      "visual_evidence": "short visible evidence or empty",
      "reason": "very short reason"
    }}
  ]
}}
""".strip()


def load_model_and_processor(args):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
    )

    model = None
    last_err = None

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
            log(f"[WARN] BitsAndBytesConfig unavailable; fallback to fp16. err={e}")
            quant_config = None

    class_names = [
        "AutoModelForImageTextToText",
        "AutoModelForVision2Seq",
        "AutoModelForCausalLM",
    ]

    import transformers
    for cname in class_names:
        cls = getattr(transformers, cname, None)
        if cls is None:
            continue
        try:
            kwargs = dict(
                trust_remote_code=True,
                local_files_only=True,
                device_map=args.device_map,
            )
            if quant_config is not None:
                kwargs["quantization_config"] = quant_config
            else:
                kwargs["torch_dtype"] = torch.float16

            log(f"[INFO] trying model class: {cname}")
            model = cls.from_pretrained(args.model_path, **kwargs)
            log(f"[OK] loaded model with {cname}")
            break
        except Exception as e:
            last_err = e
            log(f"[WARN] failed with {cname}: {repr(e)}")

    if model is None:
        raise RuntimeError(f"Failed to load model from {args.model_path}. Last error: {last_err}")

    model.eval()
    return model, processor


def build_messages(prompt: str, image_path: Optional[str]) -> List[Dict[str, Any]]:
    if image_path:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
    return [{"role": "user", "content": prompt}]


def prepare_inputs(processor, prompt: str, image_path: Optional[str], device: torch.device):
    messages = build_messages(prompt, image_path)

    # First try qwen_vl_utils if installed, which is the official path for Qwen-VL style processors.
    try:
        from qwen_vl_utils import process_vision_info
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        kwargs = {"text": [text], "padding": True, "return_tensors": "pt"}
        if image_inputs is not None:
            kwargs["images"] = image_inputs
        if video_inputs is not None:
            kwargs["videos"] = video_inputs
        inputs = processor(**kwargs)
    except Exception:
        # Generic fallback for most HF multimodal processors.
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if image_path:
            img = open_image(image_path)
            inputs = processor(text=[text], images=[img], padding=True, return_tensors="pt")
        else:
            inputs = processor(text=[text], padding=True, return_tensors="pt")

    # device_map=auto usually places tensors as needed, but input tensors should be on first model device.
    for k, v in list(inputs.items()):
        if torch.is_tensor(v):
            inputs[k] = v.to(device)
    return inputs


def get_first_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except Exception:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def generate_response(model, processor, prompt: str, image_path: str, args) -> str:
    device = get_first_device(model)
    inputs = prepare_inputs(processor, prompt, image_path, device)

    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

    input_len = inputs["input_ids"].shape[-1]
    gen_ids = out_ids[:, input_len:]
    text = processor.batch_decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return text.strip()


def normalize_verified_claims(
    obj: Optional[Dict[str, Any]],
    raw_claims: List[Dict[str, Any]],
    support_threshold: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]:
    raw_by_id = {}
    for i, c in enumerate(raw_claims):
        cid = str(c.get("claim_id") or f"claim_{i:02d}")
        raw_by_id[cid] = c

    parsed_ok = obj is not None and isinstance(obj.get("claims"), list)
    pred_by_id = {}
    if parsed_ok:
        for p in obj.get("claims", []):
            if not isinstance(p, dict):
                continue
            cid = str(p.get("claim_id") or "").strip()
            if cid:
                pred_by_id[cid] = p

    verified = []
    for i, c in enumerate(raw_claims):
        cid = str(c.get("claim_id") or f"claim_{i:02d}")
        p = pred_by_id.get(cid, {})
        label = normalize_label(p.get("label", "UNCERTAIN"))
        conf = clamp_conf(p.get("confidence", 0.5 if label == "UNCERTAIN" else 0.7))
        item = {
            "claim_id": cid,
            "type": c.get("type", "entity"),
            "text_span": c.get("text_span", ""),
            "visual_query": c.get("visual_query", ""),
            "label": label,
            "confidence": conf,
            "visual_evidence": str(p.get("visual_evidence", "") or "")[:300],
            "reason": str(p.get("reason", "") or "")[:300],
        }
        verified.append(item)

    supported = [
        c for c in verified
        if c.get("label") == "SUPPORTED" and float(c.get("confidence", 0.0)) >= support_threshold
    ]
    return verified, supported, parsed_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="verification input JSONL from 02_build_visual_verification_inputs_v1.py")
    ap.add_argument("--output", required=True)
    ap.add_argument("--error-output", required=True)
    ap.add_argument("--model-path", required=True, help="local Qwen3-VL model directory")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--support-threshold", type=float, default=0.70)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--device-map", default="auto")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    os.makedirs(os.path.dirname(args.error_output), exist_ok=True)

    done_ids = read_done_ids(args.output) if args.resume else set()
    if done_ids:
        log(f"[RESUME] loaded done ids: {len(done_ids)}")

    log(f"[LOAD] model={args.model_path}")
    model, processor = load_model_and_processor(args)

    seen = 0
    processed = 0
    ok = 0
    skipped = 0
    failed = 0
    parsed_fail = 0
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
                ew.write(safe_json_dumps({"line_idx": line_idx, "error": f"json_load_failed: {e}"}) + "\n")
                ew.flush()
                continue

            sid = str(row.get("sample_id") or row.get("id") or row.get("uid") or f"line_{line_idx}")
            if args.resume and sid in done_ids:
                continue

            processed += 1
            src_text = row.get("src_text") or row.get("source") or row.get("src") or ""
            image_path = get_image_path(row)
            claims = row.get("visual_claims_to_verify") or row.get("visual_claims") or []

            base_out = {
                "sample_id": sid,
                "src_text": src_text,
                "image_path": image_path,
                "num_input_claims": len(claims),
            }

            if not claims:
                skipped += 1
                out = dict(base_out)
                out.update({
                    "verification_status": "skipped_no_claim",
                    "verified_claims": [],
                    "supported_claims": [],
                    "raw_response": "",
                })
                w.write(safe_json_dumps(out) + "\n")
                w.flush()
                continue

            if not image_path or not os.path.exists(image_path):
                skipped += 1
                out = dict(base_out)
                out.update({
                    "verification_status": "skipped_no_image",
                    "verified_claims": [],
                    "supported_claims": [],
                    "raw_response": "",
                    "missing_image_path": image_path,
                })
                w.write(safe_json_dumps(out) + "\n")
                w.flush()
                continue

            try:
                prompt = build_prompt(str(src_text), claims)
                raw_response = generate_response(model, processor, prompt, image_path, args)
                obj = extract_json_object(raw_response)
                verified, supported, parsed_ok = normalize_verified_claims(obj, claims, args.support_threshold)

                if not parsed_ok:
                    parsed_fail += 1

                for c in verified:
                    label_counts[c.get("label", "UNCERTAIN")] += 1
                for c in supported:
                    type_supported[c.get("type", "unknown")] += 1

                out = dict(base_out)
                out.update({
                    "verification_status": "ok" if parsed_ok else "failed_parse",
                    "support_threshold": args.support_threshold,
                    "verified_claims": verified,
                    "supported_claims": supported,
                    "num_supported_claims": len(supported),
                    "raw_response": raw_response,
                })
                w.write(safe_json_dumps(out) + "\n")
                w.flush()
                ok += 1

                if not parsed_ok:
                    ew.write(safe_json_dumps({
                        "sample_id": sid,
                        "line_idx": line_idx,
                        "error": "failed_parse",
                        "raw_response": raw_response,
                    }) + "\n")
                    ew.flush()

            except Exception as e:
                failed += 1
                err = {
                    "sample_id": sid,
                    "line_idx": line_idx,
                    "error": repr(e),
                    "traceback": traceback.format_exc()[-4000:],
                }
                ew.write(safe_json_dumps(err) + "\n")
                ew.flush()

                out = dict(base_out)
                out.update({
                    "verification_status": "failed_runtime",
                    "verified_claims": [],
                    "supported_claims": [],
                    "raw_response": "",
                    "error": repr(e),
                })
                w.write(safe_json_dumps(out) + "\n")
                w.flush()

            if processed % args.log_every == 0:
                elapsed = time.time() - t0
                log(
                    f"[PROGRESS] processed={processed} ok={ok} skipped={skipped} failed={failed} "
                    f"parse_fail={parsed_fail} elapsed={elapsed:.1f}s "
                    f"labels={dict(label_counts)} supported_types={dict(type_supported)}"
                )

    elapsed = time.time() - t0
    log("DONE")
    log(f"seen={seen} processed={processed} ok={ok} skipped={skipped} failed={failed} parse_fail={parsed_fail}")
    log(f"label_counts={dict(label_counts)}")
    log(f"supported_type_counts={dict(type_supported)}")
    log(f"output={args.output}")
    log(f"errors={args.error_output}")
    log(f"elapsed_seconds={elapsed:.2f}")


if __name__ == "__main__":
    main()
