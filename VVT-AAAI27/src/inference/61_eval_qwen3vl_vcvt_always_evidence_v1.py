#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
30_eval_qwen3vl_vcvt_aligned_dev_v1.py

VCVT-aligned dev evaluation.

Aligned inference logic:
  1) no_visual_claim:
       TEXT_TRANSLATION: source -> translation

  2) has_visual_claim:
       a. VISUAL_CLAIM_VERIFICATION:
          source + image + each candidate Stanza claim -> supported / unsupported
       b. EVIDENCE_TRANSLATION:
          source + verified visual evidence -> translation
       c. If no claim is verified:
          fallback to TEXT_TRANSLATION.

Important:
  - Image is only used in the verification step.
  - Translation step does not use raw image input.
  - This matches VCVT training better than direct source+image+claims -> translation.

Expected input:
  JSONL rows from 26_build_selective_stanza_claim_eval_v2_mixed.py, containing:
    sample_id, claim_mode, src_text, target_text/ref_text, image_path, claims

Output:
  JSONL with prediction, verification_outputs, supported_claims, used_translation_mode.
  Optional score JSON with groups: all, has_visual_claim, no_visual_claim,
  verified_evidence, fallback_text.
"""

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from tqdm import tqdm

try:
    import sacrebleu
except Exception:
    sacrebleu = None

from transformers import AutoProcessor, AutoModelForImageTextToText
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


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str):
    print(f"[{now()}] {msg}", flush=True)


def norm(x: Any) -> str:
    return " ".join(str(x or "").strip().split())


def first(row: Dict[str, Any], keys: List[str]) -> str:
    for k in keys:
        v = row.get(k)
        if v is not None and str(v).strip():
            return str(v)
    return ""


def get_src(row: Dict[str, Any]) -> str:
    return norm(first(row, ["src_text", "source", "source_text", "en", "caption", "input"]))


def get_ref(row: Dict[str, Any]) -> str:
    return norm(first(row, ["target_text", "ref_text", "reference", "target", "translation", "hi", "tr"]))


def get_img(row: Dict[str, Any]) -> str:
    return first(row, ["image_path", "image", "img_path", "img", "image_file"])


def claim_text(c: Any) -> str:
    if isinstance(c, str):
        return norm(c)
    if not isinstance(c, dict):
        return ""
    return norm(c.get("text") or c.get("claim") or c.get("phrase") or c.get("text_span") or c.get("query") or "")


def claim_type(c: Any) -> str:
    if isinstance(c, str):
        return "visual"
    if not isinstance(c, dict):
        return "visual"
    return norm(c.get("type") or c.get("claim_type") or c.get("category") or "visual")


def clean_claims(claims: Any, max_claims: int) -> List[Dict[str, str]]:
    out, seen = [], set()
    if not isinstance(claims, list):
        return out
    for c in claims:
        typ, txt = claim_type(c), claim_text(c)
        if not txt:
            continue
        key = (typ.lower(), txt.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append({"type": typ, "text": txt})
        if max_claims and len(out) >= max_claims:
            break
    return out


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def done_keys(path: str) -> set:
    if not os.path.exists(path):
        return set()
    keys = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                keys.add(str(r.get("view_id") or r.get("sample_id") or len(keys)))
            except Exception:
                pass
    return keys


def text_translation_prompt(src: str, lang: str) -> str:
    return (
        "[TASK: TEXT_TRANSLATION]\n\n"
        f"Translate the English sentence into {lang}.\n\n"
        f"Source:\n{src}\n\n"
        "Instruction:\n"
        "Translate based only on the source sentence. "
        "Do not add information that is not stated in the source sentence. "
        f"Produce only the {lang} translation."
    )


def evidence_translation_prompt(src: str, claims: List[Dict[str, str]], lang: str) -> str:
    lines = []
    for c in claims:
        lines.append(f"- ({c.get('type', 'visual')}) {c.get('text', '')}")
    ev = "\n".join(lines) if lines else "- None"
    return (
        "[TASK: EVIDENCE_TRANSLATION]\n\n"
        f"Translate the English sentence into {lang}.\n\n"
        f"Source:\n{src}\n\n"
        "Verified visual evidence:\n"
        f"{ev}\n\n"
        "Instruction:\n"
        "Use the verified visual evidence only if it helps resolve translation ambiguity. "
        "Do not add information that is not stated in the source sentence. "
        f"Produce only the {lang} translation."
    )


def verify_single_claim_prompt(src: str, claim: Dict[str, str]) -> str:
    # A/B format deliberately mirrors VCVT training's VISUAL_DECISION: A/B target.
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


def apply_chat_template(
    prompt: str,
    image_path: Optional[str],
    args,
) -> List[Dict[str, Any]]:
    """
    Build one authoritative Qwen3-VL conversation.

    The same message object is passed directly to
    processor.apply_chat_template(tokenize=True), so text-side image
    tokens and vision-side image features are generated together.
    """
    has_img = bool(image_path) and os.path.isfile(str(image_path))

    if has_img:
        content = [
            {
                "type": "image",
                "image": str(image_path),
                "min_pixels": int(args.image_min_pixels),
                "max_pixels": int(args.image_max_pixels),
            },
            {
                "type": "text",
                "text": prompt,
            },
        ]
    else:
        content = [
            {
                "type": "text",
                "text": prompt,
            }
        ]

    return [{"role": "user", "content": content}]


def configure_processor_vision_budget(processor, args):
    """
    Restrict image pixel/token budget before inference.

    Qwen3-VL uses approximately 32x32 image pixels per compressed
    visual token. max_pixels=524288 is about 512 visual tokens.
    """
    image_processor = getattr(processor, "image_processor", None)

    if image_processor is None:
        return

    try:
        image_processor.size = {
            "longest_edge": int(args.image_max_pixels),
            "shortest_edge": int(args.image_min_pixels),
        }
    except Exception as exc:
        log(f"[WARN] cannot set image_processor.size: {repr(exc)}")

    for attr, value in [
        ("max_pixels", int(args.image_max_pixels)),
        ("min_pixels", int(args.image_min_pixels)),
    ]:
        if hasattr(image_processor, attr):
            try:
                setattr(image_processor, attr, value)
            except Exception:
                pass

    log(
        "[VISION_BUDGET] "
        f"min_pixels={args.image_min_pixels} "
        f"max_pixels={args.image_max_pixels}"
    )


def prepare_inputs(processor, messages: List[Dict[str, Any]], device):
    """
    Use the official Qwen3-VL processor path.

    Do NOT separately call qwen_vl_utils.process_vision_info().
    Do NOT manually construct image placeholders.
    """
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    if "token_type_ids" in inputs:
        inputs.pop("token_type_ids")

    return inputs.to(device)


def generate_one(
    model,
    processor,
    prompt: str,
    image_path: Optional[str],
    args,
    max_new_tokens: int,
) -> str:
    messages = apply_chat_template(prompt, image_path, args)

    inputs = prepare_inputs(
        processor,
        messages,
        next(model.parameters()).device,
    )

    input_len = inputs["input_ids"].shape[-1]

    # Critical: never truncate input_ids after multimodal preprocessing.
    # Truncating only input_ids destroys the one-to-one correspondence
    # between image placeholders and visual features.
    if input_len > args.max_length:
        raise RuntimeError(
            "multimodal_input_too_long: "
            f"input_len={input_len}, max_length={args.max_length}. "
            "Increase --max-length or lower --image-max-pixels."
        )

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=args.temperature > 0,
        temperature=args.temperature if args.temperature > 0 else None,
        top_p=args.top_p if args.temperature > 0 else None,
        pad_token_id=processor.tokenizer.eos_token_id,
    )
    gen_kwargs = {
        key: value
        for key, value in gen_kwargs.items()
        if value is not None
    }

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    new_tokens = output_ids[:, input_len:]

    return processor.batch_decode(
        new_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


def parse_visual_decision(text: str) -> str:
    s = str(text or "").strip()
    # Prefer explicit output format.
    m = re.search(r"VISUAL_DECISION\s*:\s*([AB])\b", s, flags=re.I)
    if m:
        return m.group(1).upper()
    # Then any standalone A/B near the beginning.
    m = re.search(r"^\s*([AB])\b", s, flags=re.I)
    if m:
        return m.group(1).upper()
    # Conservative fallback.
    if re.search(r"\b(supported|support|yes|true)\b", s, flags=re.I) and not re.search(r"\bnot\s+supported|unsupported|no\b", s, flags=re.I):
        return "A"
    return "B"


def clean_pred(s: str, lang: str) -> str:
    s = str(s or "").strip()
    s = re.sub(r"TRANSLATION\s*:\s*", "", s, flags=re.I | re.S).strip()
    s = re.sub(rf"^{re.escape(lang)}\s+translation\s*:\s*", "", s, flags=re.I).strip()
    s = re.sub(r"^Translation\s*:\s*", "", s, flags=re.I).strip()
    return norm(s)


def score_group(rows: List[Dict[str, str]]) -> Dict[str, Any]:
    preds = [r["pred"] for r in rows]
    refs = [r["ref"] for r in rows]
    exact = sum(1 for p, r in zip(preds, refs) if p == r)
    out = {
        "n": len(rows),
        "nonempty_pred": sum(1 for p in preds if p),
        "nonempty_rate": sum(1 for p in preds if p) / max(1, len(rows)),
        "exact_match": exact,
        "exact_match_rate": exact / max(1, len(rows)),
        "avg_pred_chars": sum(len(p) for p in preds) / max(1, len(preds)),
        "avg_ref_chars": sum(len(r) for r in refs) / max(1, len(refs)),
    }
    if sacrebleu is not None and rows:
        out["BLEU"] = sacrebleu.corpus_bleu(preds, [refs], tokenize="13a").score
        out["chrF++"] = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
    else:
        out["BLEU"] = None
        out["chrF++"] = None
    return out


def score_outputs(pred_path: str, output_path: str):
    rows = []
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append({
                "claim_mode": r.get("claim_mode", "unknown"),
                "used_translation_mode": r.get("used_translation_mode", "unknown"),
                "pred": clean_pred(r.get("prediction", ""), r.get("target_lang_name", "Hindi")),
                "ref": norm(r.get("target_text") or r.get("ref_text") or ""),
            })
    groups = defaultdict(list)
    groups["all"] = rows
    for r in rows:
        groups[r["claim_mode"]].append(r)
        groups[r["used_translation_mode"]].append(r)
    result = {
        "pred_path": pred_path,
        "total_rows": len(rows),
        "by_group": {k: score_group(v) for k, v in groups.items()},
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as w:
        json.dump(result, w, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def select_rows(rows: List[Dict[str, Any]], args) -> List[Dict[str, Any]]:
    rows = [r for r in rows if get_src(r) and get_ref(r)]
    if args.max_samples and args.max_samples > 0:
        if args.shuffle:
            rng = random.Random(args.seed)
            rng.shuffle(rows)
        rows = rows[: args.max_samples]
    return rows


def load_model(args):
    dtype = torch.float16 if args.fp16 else (torch.bfloat16 if args.bf16 else None)
    qconf = None
    if args.load_4bit:
        if BitsAndBytesConfig is None:
            raise RuntimeError("BitsAndBytesConfig unavailable; cannot --load-4bit")
        qconf = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16 if not args.bf16 else torch.bfloat16,
        )
    device_map = {"": 0} if args.device_map == "single" else "auto"
    log(f"[LOAD] processor={args.model_path}")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    configure_processor_vision_budget(processor, args)
    log(f"[LOAD] model={args.model_path} device_map={device_map}")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=dtype,
        quantization_config=qconf,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    if args.adapter_path:
        if PeftModel is None:
            raise RuntimeError("peft is not installed; cannot load adapter")
        log(f"[LOAD] adapter={args.adapter_path}")
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()
    log(f"[INFO] model_device={next(model.parameters()).device}")
    return model, processor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--adapter-path", default="")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--error-output", default="")
    ap.add_argument("--score-output", default="")
    ap.add_argument("--target-lang-name", default="Hindi")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--max-claims-per-sample", type=int, default=5)
    ap.add_argument("--max-supported-claims", type=int, default=3)
    ap.add_argument(
        "--always-evidence",
        action="store_true",
        help=(
            "Bypass visual verification. For each has_visual_claim "
            "sample, force the first max-supported-claims candidates "
            "into evidence translation."
        ),
    )
    ap.add_argument("--verify-max-new-tokens", type=int, default=32)
    ap.add_argument("--translate-max-new-tokens", type=int, default=128)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--resize-long-edge", type=int, default=560)
    ap.add_argument(
        "--image-min-pixels",
        type=int,
        default=65536,
    )
    ap.add_argument(
        "--image-max-pixels",
        type=int,
        default=524288,
    )
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--device-map", default="single", choices=["single", "auto"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--print-each", action="store_true")
    args = ap.parse_args()

    if not args.error_output:
        args.error_output = args.output + ".errors.jsonl"
    if not args.score_output:
        args.score_output = args.output.replace(".jsonl", ".score.json")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.error_output).parent.mkdir(parents=True, exist_ok=True)

    rows = select_rows(read_jsonl(args.input), args)
    log(f"[INFO] selected_rows={len(rows)} input={args.input}")
    done = done_keys(args.output) if args.resume else set()
    if done:
        log(f"[INFO] resume_done={len(done)}")

    model, processor = load_model(args)
    stats = Counter()
    t0 = time.time()

    with open(args.output, "a" if args.resume else "w", encoding="utf-8") as w, open(args.error_output, "a" if args.resume else "w", encoding="utf-8") as ew:
        for i, row in enumerate(tqdm(rows, desc="vcvt-aligned"), start=1):
            key = str(row.get("view_id") or row.get("sample_id") or i)
            if key in done:
                stats["skipped"] += 1
                continue
            try:
                src = get_src(row)
                ref = get_ref(row)
                img = get_img(row)
                claim_mode = row.get("claim_mode") or ("has_visual_claim" if row.get("claims") else "no_visual_claim")
                claims = clean_claims(row.get("claims", []), args.max_claims_per_sample)

                verification_outputs = []
                supported = []
                used_mode = "text_translation"

                # Always-Evidence ablation: bypass the verifier and
                # force unverified Stanza candidates into the same
                # evidence-translation branch used by full VCVT.
                if (
                    args.always_evidence
                    and claim_mode == "has_visual_claim"
                    and claims
                ):
                    supported = claims[: args.max_supported_claims]
                    verification_outputs = [
                        {
                            "idx": ci,
                            "claim": claim,
                            "raw_output": "BYPASSED_ALWAYS_EVIDENCE",
                            "decision": "FORCED",
                            "supported": True,
                        }
                        for ci, claim in enumerate(supported, start=1)
                    ]

                # Verify only when there are claims and a usable image.
                if (
                    (not args.always_evidence)
                    and claim_mode == "has_visual_claim"
                    and claims
                    and img
                    and os.path.exists(img)
                ):
                    for ci, c in enumerate(claims, start=1):
                        vp = verify_single_claim_prompt(src, c)
                        vo = generate_one(model, processor, vp, img, args, args.verify_max_new_tokens)
                        dec = parse_visual_decision(vo)
                        rec = {"idx": ci, "claim": c, "raw_output": vo, "decision": dec, "supported": dec == "A"}
                        verification_outputs.append(rec)
                        if dec == "A":
                            supported.append(c)
                        if args.max_supported_claims and len(supported) >= args.max_supported_claims:
                            break

                if supported:
                    tp = evidence_translation_prompt(src, supported[: args.max_supported_claims], args.target_lang_name)
                    pred = generate_one(model, processor, tp, None, args, args.translate_max_new_tokens)
                    used_mode = (
                        "always_evidence_translation"
                        if args.always_evidence
                        else "verified_evidence_translation"
                    )
                else:
                    tp = text_translation_prompt(src, args.target_lang_name)
                    pred = generate_one(model, processor, tp, None, args, args.translate_max_new_tokens)
                    used_mode = "fallback_text_translation" if claim_mode == "has_visual_claim" else "text_translation"

                out = {
                    "sample_id": row.get("sample_id"),
                    "view_id": row.get("view_id") or key,
                    "claim_mode": claim_mode,
                    "used_translation_mode": used_mode,
                    "src_text": src,
                    "target_text": ref,
                    "ref_text": ref,
                    "image_path": img,
                    "claims": claims,
                    "supported_claims": supported,
                    "num_claims": len(claims),
                    "num_supported_claims": len(supported),
                    "verification_outputs": verification_outputs,
                    "translation_prompt": tp,
                    "prediction": pred,
                    "target_lang_name": args.target_lang_name,
                    "adapter_path": args.adapter_path,
                    "always_evidence": bool(args.always_evidence),
                }
                w.write(json.dumps(out, ensure_ascii=False) + "\n")
                w.flush()
                stats["ok"] += 1
                stats[f"claim_mode::{claim_mode}"] += 1
                stats[f"used::{used_mode}"] += 1
            except Exception as e:
                err = dict(row)
                err["error"] = repr(e)
                ew.write(json.dumps(err, ensure_ascii=False) + "\n")
                ew.flush()
                stats["failed"] += 1

            if i % args.log_every == 0:
                elapsed = time.time() - t0
                speed = (stats["ok"] + stats["failed"]) / max(1e-6, elapsed)
                log(f"[PROGRESS] seen={i}/{len(rows)} ok={stats['ok']} failed={stats['failed']} skipped={stats['skipped']} speed={speed:.3f}/s stats={dict(stats)}")

    log(f"[DONE] stats={dict(stats)} output={args.output} errors={args.error_output}")
    if args.score_output:
        log(f"[SCORE] {args.score_output}")
        score_outputs(args.output, args.score_output)


if __name__ == "__main__":
    main()
