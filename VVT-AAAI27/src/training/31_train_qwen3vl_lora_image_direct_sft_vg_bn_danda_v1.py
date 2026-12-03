#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Image Direct-SFT matched baseline for VCVT.
Objective: source + whole image -> target-language translation.
No claim verification loss, no evidence loss, no selective gate.
"""
import argparse
import importlib.util
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

# U+0964/U+0965 are shared Indic danda punctuation; do not treat them as Hindi leakage.
# VG-BN: U+0964/U+0965 are shared Indic danda punctuation used normally in Bengali; do not treat them as Hindi leakage.
DEVANAGARI_RE = re.compile(r"[\u0900-\u0963\u0966-\u097F]")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def norm(x):
    return " ".join(str(x or "").strip().split())


def first(row, keys):
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return value
    return ""


def load_helper(path):
    spec = importlib.util.spec_from_file_location("tavr_helper", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_jsonl(path, max_samples=0):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if max_samples and len(rows) >= max_samples:
                    break
    return rows


def get_id(row, fallback):
    return norm(first(row, [
        "sample_id", "base_sample_id", "id", "uid", "example_id",
        "row_index_nonempty",
    ])) or fallback


def get_src(row):
    return norm(first(row, [
        "src_text", "source", "source_text", "src", "en", "en_text",
        "english", "caption", "input",
    ]))


def get_tgt(row):
    return norm(first(row, [
        "target_text", "ref_text", "tgt", "tgt_text", "reference",
        "target", "translation", "translation_text",
    ]))


def get_img(row):
    value = first(row, [
        "reused_backbone_image_path", "image_path", "img_path",
        "image_file", "image_name", "filename", "image", "img",
    ])
    return str(value).strip() if isinstance(value, str) else ""


def valid_row(row):
    return bool(get_src(row) and get_tgt(row) and get_img(row))


def direct_prompt(row, lang):
    return (
        "[TASK: DIRECT_MULTIMODAL_TRANSLATION]\n\n"
        f"Translate the English sentence into {lang}.\n\n"
        f"Source:\n{get_src(row)}\n\n"
        "Image:\nThe image is provided as visual context.\n\n"
        "Instruction:\n"
        "Use the image only when it helps resolve ambiguity in the source "
        "sentence. Do not add information that is not supported by the source "
        "sentence or image. "
        f"Produce only the {lang} translation."
    )


def get_batch(rows, idx, batch_size):
    output = []
    for _ in range(batch_size):
        output.append(rows[idx % len(rows)])
        idx += 1
    return output, idx


def latest_ckpt(out_dir):
    p = Path(out_dir)
    if not p.exists():
        return None
    ckpts = [x for x in p.iterdir() if x.is_dir() and re.fullmatch(r"checkpoint-\d+", x.name)]
    if not ckpts:
        return None
    return str(sorted(ckpts, key=lambda x: int(x.name.split("-")[-1]))[-1])


def ckpt_step(path):
    match = re.search(r"checkpoint-(\d+)$", str(path).rstrip("/"))
    return int(match.group(1)) if match else 0


def audit_rows(rows, args):
    errors, stats = [], Counter()
    code = args.target_lang_code.lower()
    for i, row in enumerate(rows, 1):
        sid = get_id(row, f"row_{i:06d}")
        src, tgt, img = get_src(row), get_tgt(row), get_img(row)
        stats["rows"] += 1
        if not src:
            errors.append({"row_index": i, "sample_id": sid, "reason": "missing_source"})
        if not tgt:
            errors.append({"row_index": i, "sample_id": sid, "reason": "missing_target"})
        if not img:
            errors.append({"row_index": i, "sample_id": sid, "reason": "missing_image_path"})
        elif not os.path.isfile(img):
            errors.append({"row_index": i, "sample_id": sid, "reason": "image_not_found", "image_path": img})
        if code != "hi" and tgt and DEVANAGARI_RE.search(tgt):
            errors.append({"row_index": i, "sample_id": sid, "reason": "non_hi_target_contains_devanagari"})
    report = {
        "target_lang_name": args.target_lang_name,
        "target_lang_code": code,
        "stats": dict(stats),
        "problem_count": len(errors),
        "first_problems": errors[:20],
        "examples": [{"sample_id": get_id(r, f"row_{j:06d}"), "src": get_src(r), "target": get_tgt(r), "image_path": get_img(r)} for j, r in enumerate(rows[:2], 1)],
    }
    log(f"[AUDIT] {json.dumps(report, ensure_ascii=False)}")
    if errors:
        raise RuntimeError("Image Direct-SFT data audit failed: " + json.dumps(errors[0], ensure_ascii=False))


def direct_loss(helper, model, processor, rows, args, device):
    return helper.nll_loss(
        model,
        processor,
        [direct_prompt(r, args.target_lang_name) for r in rows],
        [get_tgt(r) for r in rows],
        [get_img(r) for r in rows],
        args,
        device,
    )


@torch.no_grad()
def evaluate(helper, model, processor, rows, args, device):
    model.eval()
    vals, idx = [], 0
    n = min(args.eval_n, len(rows))
    for _ in range(0, n, max(1, args.per_device_eval_batch_size)):
        batch, idx = get_batch(rows, idx, max(1, args.per_device_eval_batch_size))
        loss = direct_loss(helper, model, processor, batch, args, device)
        if loss is not None:
            vals.append(float(loss.detach().cpu()))
    model.train()
    return {"n": n, "direct_image_translation_nll": sum(vals) / max(1, len(vals))}


def save_ckpt(model, processor, optimizer, scheduler, args, state, step):
    ckpt = Path(args.output_dir) / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt))
    try:
        processor.save_pretrained(str(ckpt))
    except Exception:
        pass
    torch.save(optimizer.state_dict(), ckpt / "optimizer.pt")
    torch.save(scheduler.state_dict(), ckpt / "scheduler.pt")
    (ckpt / "trainer_state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[SAVE] {ckpt}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tavr-script", default=str(Path(__file__).with_name("shared_qwen3vl_helpers.py")))
    p.add_argument("--model-path", required=True)
    p.add_argument("--init-adapter-path", default="")
    p.add_argument("--train-file", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--target-lang-name", required=True)
    p.add_argument("--target-lang-code", required=True)
    p.add_argument("--max-train-samples", type=int, default=0)
    p.add_argument("--max-updates", type=int, default=2500)
    p.add_argument("--per-device-train-batch-size", type=int, default=4)
    p.add_argument("--per-device-eval-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup-ratio", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-length", type=int, default=768)
    p.add_argument("--resize-long-edge", type=int, default=448)
    p.add_argument("--load-4bit", action="store_true")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--freeze-visual", action="store_true")
    p.add_argument("--device-map", default="single")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-target-modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    p.add_argument("--train-lora-modules", default="")
    p.add_argument("--logging-steps", type=int, default=20)
    p.add_argument("--eval-steps", type=int, default=500)
    p.add_argument("--eval-n", type=int, default=200)
    p.add_argument("--save-steps", type=int, default=500)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume-from-checkpoint", default="")
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.target_lang_name = norm(args.target_lang_name)
    args.target_lang_code = norm(args.target_lang_code).lower()
    if not args.target_lang_name or not args.target_lang_code:
        raise ValueError("--target-lang-name and --target-lang-code are required")
    if args.fp16 and args.bf16:
        raise ValueError("Use only one of --fp16 or --bf16")

    helper = load_helper(args.tavr_script)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    raw_rows = read_jsonl(args.train_file, args.max_train_samples)
    rows = [r for r in raw_rows if valid_row(r)]
    if not rows:
        raise RuntimeError("No valid source+image+target train rows")
    audit_rows(rows, args)
    if args.shuffle:
        random.Random(args.seed).shuffle(rows)

    checkpoint = args.resume_from_checkpoint or (latest_ckpt(args.output_dir) if args.resume else None)
    adapter_path = checkpoint or args.init_adapter_path
    log("[BASELINE] Image Direct-SFT / always-whole-image translation")
    log(f"[INFO] rows raw={len(raw_rows)} valid={len(rows)}")
    log(f"[INFO] init_adapter={adapter_path or 'NONE_FROM_BASE'}")
    log("[INFO] objective=L_direct_image_translation; no verify; no evidence; no selective gate")

    model, processor = helper.load_model_processor(args, adapter_path)
    device = next(model.parameters()).device
    params = [x for x in model.parameters() if x.requires_grad]
    if not params:
        raise RuntimeError("No trainable parameters")
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * args.max_updates), args.max_updates)

    idx, update = 0, 0
    if checkpoint:
        state = helper.load_train_state(checkpoint, optimizer, scheduler)
        idx = int(state.get("train_idx", 0))
        update = int(state.get("global_update", ckpt_step(checkpoint)))
        log(f"[RESUME] train_idx={idx} update={update}")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    run_loss = 0.0
    run_count = 0
    grad = 0
    started = time.time()
    bar = tqdm(total=args.max_updates, initial=update, desc="updates")

    while update < args.max_updates:
        batch, idx = get_batch(rows, idx, args.per_device_train_batch_size)
        loss = direct_loss(helper, model, processor, batch, args, device)
        if loss is None:
            raise RuntimeError("Direct image translation loss is None")
        (loss / args.gradient_accumulation_steps).backward()
        run_loss += float(loss.detach().cpu())
        run_count += 1
        grad += 1
        if grad < args.gradient_accumulation_steps:
            continue
        if args.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        grad = 0; update += 1; bar.update(1)
        if update % args.logging_steps == 0:
            log(f"[LOG] update={update}/{args.max_updates} direct_image_nll={run_loss/max(1,run_count):.4f} lr={scheduler.get_last_lr()[0]:.2e} elapsed={(time.time()-started)/60:.1f}m")
            run_loss = 0.0; run_count = 0
        if args.eval_steps > 0 and update % args.eval_steps == 0:
            log(f"[EVAL] update={update} metrics={json.dumps(evaluate(helper, model, processor, rows, args, device), ensure_ascii=False)}")
        if args.save_steps > 0 and update % args.save_steps == 0:
            save_ckpt(model, processor, optimizer, scheduler, args, {
                "global_update": update, "train_idx": idx,
                "target_lang_name": args.target_lang_name,
                "target_lang_code": args.target_lang_code,
                "objective": "L_direct_image_translation",
                "baseline": "image_direct_sft", "time": now(),
            }, update)

    bar.close()
    log(f"[FINAL_EVAL] {json.dumps(evaluate(helper, model, processor, rows, args, device), ensure_ascii=False)}")
    model.save_pretrained(args.output_dir)
    try:
        processor.save_pretrained(args.output_dir)
    except Exception:
        pass
    (Path(args.output_dir) / "trainer_state.json").write_text(json.dumps({
        "global_update": update, "train_idx": idx,
        "target_lang_name": args.target_lang_name,
        "target_lang_code": args.target_lang_code,
        "objective": "L_direct_image_translation", "baseline": "image_direct_sft",
        "final": True, "time": now(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[SAVE_FINAL] {args.output_dir}")
    log("[DONE]")


if __name__ == "__main__":
    main()
