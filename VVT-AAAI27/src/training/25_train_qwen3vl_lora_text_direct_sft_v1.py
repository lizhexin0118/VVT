#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
25_train_qwen3vl_lora_text_direct_sft_v1.py

Text-only Direct-SFT for Qwen3-VL-4B.

Input JSONL:
  prompt, target_text
or:
  src_text, target_text

No image is loaded.
Output is a LoRA adapter directory.

For TR:
  init from base Qwen3-VL-4B
  save to /path/to/VVT/runs/qwen3vl4b_direct_tr_trainfull_v1
"""

import argparse
import json
import math
import random
import re
import shutil
import time
from pathlib import Path

import torch
from tqdm import tqdm

from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    AutoModelForVision2Seq,
    get_linear_schedule_with_warmup,
)

try:
    from transformers import BitsAndBytesConfig
except Exception:
    BitsAndBytesConfig = None

from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training


def ts():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(x):
    print(f"[{ts()}] {x}", flush=True)


def norm(x):
    return " ".join(str(x or "").strip().split())


def read_jsonl(path, max_samples=0):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if max_samples and len(rows) >= max_samples:
                    break
    return rows


def get_src(r):
    return norm(r.get("src_text") or r.get("source") or r.get("source_text") or "")


def get_tgt(r):
    return norm(r.get("target_text") or r.get("ref_text") or r.get("reference") or "")


def default_prompt(src, target_lang_name):
    return (
        f"Translate the English sentence into {target_lang_name}.\n\n"
        f"Source:\n{src}\n\n"
        "Instruction:\n"
        "Translate based only on the source sentence. "
        "Do not add information that is not stated in the source sentence. "
        f"Produce only the {target_lang_name} translation."
    )


def get_prompt(r, target_lang_name):
    p = r.get("prompt")
    if p and str(p).strip():
        return str(p)
    return default_prompt(get_src(r), target_lang_name)


def valid_row(r):
    return bool(get_tgt(r) and (r.get("prompt") or get_src(r)))


def ckpt_step(path):
    m = re.search(r"checkpoint-(\d+)$", str(path).rstrip("/"))
    return int(m.group(1)) if m else -1


def find_latest_checkpoint(output_dir):
    p = Path(output_dir)
    if not p.exists():
        return None
    cks = [x for x in p.iterdir() if x.is_dir() and re.match(r"checkpoint-\d+$", x.name)]
    if not cks:
        return None
    cks.sort(key=lambda x: ckpt_step(str(x)))
    return str(cks[-1])


def cleanup_checkpoints(output_dir, keep):
    if keep <= 0:
        return
    p = Path(output_dir)
    cks = [x for x in p.iterdir() if x.is_dir() and re.match(r"checkpoint-\d+$", x.name)]
    cks.sort(key=lambda x: ckpt_step(str(x)))
    while len(cks) > keep:
        old = cks.pop(0)
        log(f"[CLEAN] remove old checkpoint: {old}")
        shutil.rmtree(old, ignore_errors=True)


def tok_from_processor(processor):
    tok = getattr(processor, "tokenizer", None) or processor
    if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token
    return tok


def apply_chat_template(processor, prompt):
    if hasattr(processor, "apply_chat_template"):
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        try:
            return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            return prompt + "\n"
    return prompt + "\n"


def to_device(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def make_batch(processor, rows, args, device):
    tok = tok_from_processor(processor)
    eos = getattr(tok, "eos_token", None) or ""

    prompt_texts = []
    full_texts = []

    for r in rows:
        prompt = apply_chat_template(processor, get_prompt(r, args.target_lang_name))
        target = get_tgt(r)
        prompt_texts.append(prompt)
        full_texts.append(prompt + target + eos)

    model_inputs = processor(
        text=full_texts,
        padding=True,
        truncation=True,
        max_length=args.max_length,
        return_tensors="pt",
    )

    prompt_inputs = processor(
        text=prompt_texts,
        padding=True,
        truncation=True,
        max_length=args.max_length,
        return_tensors="pt",
    )

    labels = model_inputs["input_ids"].clone()
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is not None:
        labels[labels == pad_id] = -100

    prompt_lens = prompt_inputs["attention_mask"].sum(dim=1).tolist()
    for i, plen in enumerate(prompt_lens):
        labels[i, : min(int(plen), labels.shape[1])] = -100

    if (labels != -100).sum().item() == 0:
        return None

    model_inputs["labels"] = labels
    return to_device(model_inputs, device)


def loss_on_rows(model, processor, rows, args, device):
    batch = make_batch(processor, rows, args, device)
    if batch is None:
        return None
    return model(**batch).loss


def load_base_model(args):
    dtype = torch.float16 if args.fp16 else (torch.bfloat16 if args.bf16 else torch.float32)

    qconf = None
    if args.load_4bit:
        if BitsAndBytesConfig is None:
            raise RuntimeError("BitsAndBytesConfig unavailable")
        qconf = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    kwargs = {"trust_remote_code": True, "torch_dtype": dtype}
    if qconf is not None:
        kwargs["quantization_config"] = qconf
    if args.device_map == "single":
        kwargs["device_map"] = {"": 0}
    elif args.device_map:
        kwargs["device_map"] = args.device_map

    last = None
    for cls in [AutoModelForImageTextToText, AutoModelForVision2Seq]:
        try:
            log(f"[LOAD] trying {cls.__name__}")
            return cls.from_pretrained(args.model_path, **kwargs)
        except Exception as e:
            last = e
            log(f"[WARN] {cls.__name__} failed: {repr(e)[:240]}")
    raise last


def freeze_visual(model):
    frozen = 0
    for n, p in model.named_parameters():
        low = n.lower()
        if any(k in low for k in ["visual", "vision", "vision_tower", "mm_projector", "multi_modal_projector"]):
            if p.requires_grad:
                p.requires_grad = False
                frozen += p.numel()
    return frozen


def load_model_processor(args, adapter_path):
    log(f"[LOAD] processor={args.model_path}")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

    log(f"[LOAD] model={args.model_path}")
    model = load_base_model(args)

    if args.load_4bit:
        try:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.gradient_checkpointing)
        except TypeError:
            model = prepare_model_for_kbit_training(model)

    if args.gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass
        try:
            model.config.use_cache = False
        except Exception:
            pass

    if adapter_path:
        log(f"[LOAD] adapter={adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
    else:
        target_modules = [x.strip() for x in args.lora_target_modules.split(",") if x.strip()]
        cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=target_modules,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, cfg)

    if args.freeze_visual:
        frozen = freeze_visual(model)
        log(f"[INFO] freeze_visual frozen_params={frozen}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"[INFO] trainable_params={trainable} total_params={total} ratio={trainable/max(1,total):.6f}")

    return model, processor


def save_checkpoint(model, processor, optimizer, scheduler, args, state, step):
    ck = Path(args.output_dir) / f"checkpoint-{step}"
    ck.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ck))
    try:
        processor.save_pretrained(str(ck))
    except Exception:
        pass
    torch.save(optimizer.state_dict(), ck / "optimizer.pt")
    torch.save(scheduler.state_dict(), ck / "scheduler.pt")
    with open(ck / "trainer_state.json", "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    log(f"[SAVE] {ck}")
    cleanup_checkpoints(args.output_dir, args.save_total_limit)


def load_train_state(ckpt, optimizer, scheduler):
    st = {}
    sp = Path(ckpt) / "trainer_state.json"
    if sp.exists():
        st = json.load(open(sp, "r", encoding="utf-8"))
        log(f"[RESUME] state={sp}")
    op = Path(ckpt) / "optimizer.pt"
    if op.exists():
        optimizer.load_state_dict(torch.load(op, map_location="cpu"))
        log(f"[RESUME] optimizer={op}")
    sc = Path(ckpt) / "scheduler.pt"
    if sc.exists():
        scheduler.load_state_dict(torch.load(sc, map_location="cpu"))
        log(f"[RESUME] scheduler={sc}")
    return st


@torch.no_grad()
def evaluate(model, processor, rows, args, device):
    model.eval()
    vals = []
    bs = max(1, args.per_device_eval_batch_size)
    for i in range(0, len(rows), bs):
        loss = loss_on_rows(model, processor, rows[i:i+bs], args, device)
        if loss is not None:
            vals.append(float(loss.detach().cpu()))
    model.train()
    return {"n": len(rows), "loss": sum(vals) / max(1, len(vals)), "valid_batches": len(vals)}


def train(args):
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    ckpt = args.resume_from_checkpoint or (find_latest_checkpoint(args.output_dir) if args.resume else None)
    adapter = ckpt if ckpt else args.init_adapter_path

    raw_train = read_jsonl(args.train_file, args.max_train_samples)
    raw_dev = read_jsonl(args.dev_file, args.max_dev_samples) if args.dev_file else []

    train_rows = [r for r in raw_train if valid_row(r)]
    dev_rows = [r for r in raw_dev if valid_row(r)]

    if not train_rows:
        raise RuntimeError("No valid training rows. Check prompt/src_text and target_text.")

    rng = random.Random(args.seed)
    if args.shuffle:
        rng.shuffle(train_rows)

    log(f"[INFO] train_file={args.train_file}")
    log(f"[INFO] dev_file={args.dev_file}")
    log(f"[INFO] raw_train={len(raw_train)} valid_train={len(train_rows)}")
    log(f"[INFO] raw_dev={len(raw_dev)} valid_dev={len(dev_rows)}")
    log(f"[INFO] init_adapter={adapter}")
    log(f"[INFO] target_lang_name={args.target_lang_name}")
    log(f"[INFO] bs={args.per_device_train_batch_size} grad_accum={args.gradient_accumulation_steps}")
    log(f"[INFO] lr={args.learning_rate} max_updates={args.max_updates} epochs={args.num_train_epochs}")

    model, processor = load_model_processor(args, adapter)
    device = next(model.parameters()).device
    log(f"[INFO] model_device={device}")

    optim_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(optim_params, lr=args.learning_rate, weight_decay=args.weight_decay)

    batches_per_epoch = math.ceil(len(train_rows) / max(1, args.per_device_train_batch_size))
    updates_per_epoch = math.ceil(batches_per_epoch / max(1, args.gradient_accumulation_steps))

    if args.max_updates > 0:
        total_updates = args.max_updates
        total_epochs = max(1, math.ceil(total_updates / max(1, updates_per_epoch)))
    else:
        total_epochs = max(1, int(math.ceil(args.num_train_epochs)))
        total_updates = max(1, int(updates_per_epoch * args.num_train_epochs))

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        int(args.warmup_ratio * total_updates),
        total_updates,
    )

    start_epoch = 0
    row_idx = 0
    global_update = 0

    if ckpt:
        st = load_train_state(ckpt, optimizer, scheduler)
        start_epoch = int(st.get("epoch", 0))
        row_idx = int(st.get("row_idx", 0))
        global_update = int(st.get("global_update", ckpt_step(ckpt)))
        log(f"[RESUME] epoch={start_epoch} row_idx={row_idx} update={global_update}")

    model.train()
    optimizer.zero_grad(set_to_none=True)

    running_loss = 0.0
    running_count = 0
    grad_count = 0
    t0 = time.time()
    stop = False

    for epoch in range(start_epoch, total_epochs):
        if epoch > start_epoch:
            row_idx = 0
            if args.shuffle_each_epoch:
                rng.shuffle(train_rows)

        pbar = tqdm(total=len(train_rows), initial=row_idx, desc=f"epoch {epoch+1}/{total_epochs}")

        while row_idx < len(train_rows):
            if args.max_updates > 0 and global_update >= args.max_updates:
                stop = True
                break

            mb = train_rows[row_idx: row_idx + args.per_device_train_batch_size]
            next_idx = row_idx + len(mb)

            loss = loss_on_rows(model, processor, mb, args, device)
            if loss is None:
                log(f"[WARN] skip microbatch row_idx={row_idx}")
                row_idx = next_idx
                pbar.update(len(mb))
                continue

            (loss / args.gradient_accumulation_steps).backward()
            running_loss += float(loss.detach().cpu())
            running_count += 1
            grad_count += 1

            if grad_count >= args.gradient_accumulation_steps or next_idx >= len(train_rows):
                if args.max_grad_norm and args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(optim_params, args.max_grad_norm)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                grad_count = 0
                global_update += 1

                if global_update % args.logging_steps == 0:
                    avg_loss = running_loss / max(1, running_count)
                    elapsed = (time.time() - t0) / 60
                    log(
                        f"[LOG] update={global_update}/{total_updates} epoch={epoch+1} "
                        f"seen={next_idx}/{len(train_rows)} loss={avg_loss:.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={elapsed:.1f}m"
                    )
                    running_loss = 0.0
                    running_count = 0

                if args.eval_steps > 0 and dev_rows and global_update % args.eval_steps == 0:
                    metrics = evaluate(model, processor, dev_rows, args, device)
                    log(f"[EVAL] update={global_update} metrics={json.dumps(metrics, ensure_ascii=False)}")

                if args.save_steps > 0 and global_update % args.save_steps == 0:
                    state = {
                        "global_update": global_update,
                        "epoch": epoch,
                        "row_idx": next_idx,
                        "train_file": args.train_file,
                        "dev_file": args.dev_file,
                        "target_lang_name": args.target_lang_name,
                        "time": ts(),
                    }
                    save_checkpoint(model, processor, optimizer, scheduler, args, state, global_update)

            row_idx = next_idx
            pbar.update(len(mb))

        pbar.close()
        if stop:
            break

    if dev_rows:
        log(f"[FINAL_EVAL] {json.dumps(evaluate(model, processor, dev_rows, args, device), ensure_ascii=False)}")

    model.save_pretrained(args.output_dir)
    try:
        processor.save_pretrained(args.output_dir)
    except Exception:
        pass

    with open(Path(args.output_dir) / "trainer_state.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "global_update": global_update,
                "epoch": epoch if "epoch" in locals() else 0,
                "row_idx": row_idx,
                "train_file": args.train_file,
                "dev_file": args.dev_file,
                "target_lang_name": args.target_lang_name,
                "time": ts(),
                "final": True,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    log(f"[SAVE_FINAL] {args.output_dir}")
    log("[DONE]")


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model-path", required=True)
    ap.add_argument("--init-adapter-path", default="")
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--dev-file", default="")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--target-lang-name", default="Turkish")

    ap.add_argument("--max-train-samples", type=int, default=0)
    ap.add_argument("--max-dev-samples", type=int, default=0)

    ap.add_argument("--num-train-epochs", type=float, default=1.0)
    ap.add_argument("--max-updates", type=int, default=2500)

    ap.add_argument("--per-device-train-batch-size", type=int, default=4)
    ap.add_argument("--per-device-eval-batch-size", type=int, default=1)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=4)

    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--warmup-ratio", type=float, default=0.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)

    ap.add_argument("--max-length", type=int, default=768)

    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--freeze-visual", action="store_true")
    ap.add_argument("--device-map", default="single")

    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-target-modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")

    ap.add_argument("--logging-steps", type=int, default=20)
    ap.add_argument("--eval-steps", type=int, default=500)
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--save-total-limit", type=int, default=3)

    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--resume-from-checkpoint", default="")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--shuffle-each-epoch", action="store_true")
    ap.add_argument("--seed", type=int, default=42)

    return ap.parse_args()


if __name__ == "__main__":
    train(parse_args())
