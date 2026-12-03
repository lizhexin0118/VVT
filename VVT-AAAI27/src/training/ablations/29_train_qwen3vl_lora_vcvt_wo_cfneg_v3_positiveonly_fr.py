# AUTO-GENERATED TRAINER
# Multi30K French ablation: w/o Counterfactual Negatives
#
# This file is based on the verified full multilingual trainer and adds
# positive-only verification overrides before main() execution.
#
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
29_train_qwen3vl_lora_vcvt_from_base_v2_multilang_safe.py

VCVT training with explicit target-language supervision safeguards.

Tasks:
1) TEXT_TRANSLATION: source -> target-language translation
2) VISUAL_CLAIM_VERIFICATION: source + image + claim A/B -> A/B
3) EVIDENCE_TRANSLATION: source + verified evidence -> target-language translation

Critical safety guarantees:
- Pair samples use target_target_text / pair_target_text before target_text.
- Legacy Hindi/other-language targets are never selected through hard-coded fallbacks.
- Non-Hindi runs fail before training if a pair target contains Devanagari.
- Pair files must explicitly state target_lang_code and target_target_text by default.

Loss:
L = (1-alpha)*0.5*(L_text + L_evidence) + alpha*L_verify
"""

import argparse
import importlib.util
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup


DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def load_helper(path):
    spec = importlib.util.spec_from_file_location("tavr_helper", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def norm(x):
    return " ".join(str(x or "").strip().split())


def first(row, keys):
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return value
    return ""


def read_jsonl(path, max_samples=0):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if max_samples and len(rows) >= max_samples:
                    break
    return rows


def get_src(row):
    return norm(first(
        row,
        ["src_text", "source", "source_text", "en", "caption", "input"],
    ))


def get_text_tgt(row):
    """
    Text-only training rows are expected to contain canonical target fields.
    No language-specific fallback is allowed.
    """
    return norm(first(
        row,
        [
            "target_text", "ref_text", "tgt", "tgt_text",
            "reference", "target", "translation", "translation_text",
        ],
    ))


def get_pair_tgt(row):
    """
    Pair data must use explicit target-language text. The explicit fields are
    ranked before generic target_text so Hindi provenance can never override
    the real target label.
    """
    return norm(first(
        row,
        [
            "target_target_text", "pair_target_text",
            "target_text", "ref_text", "tgt", "tgt_text",
            "reference", "target", "translation", "translation_text",
        ],
    ))


def get_img(row):
    return str(first(
        row,
        ["image_path", "image", "img_path", "img", "image_file"],
    ))


def as_claim(claim):
    if isinstance(claim, str):
        return {"type": "visual", "text": claim}
    return claim or {}


def get_pos_claim(row):
    return as_claim(first(
        row,
        ["positive_claim", "positive", "supported_claim", "true_claim", "pos_claim"],
    ))


def get_neg_claim(row):
    return as_claim(first(
        row,
        ["counterfactual_claim", "false_claim", "negative_claim", "neg_claim"],
    ))


def claim_text(claim):
    if isinstance(claim, str):
        return norm(claim)
    if not isinstance(claim, dict):
        return ""
    return norm(
        claim.get("text")
        or claim.get("claim")
        or claim.get("phrase")
        or claim.get("text_span")
        or claim.get("query")
        or ""
    )


def claim_type(claim):
    if isinstance(claim, str):
        return "visual"
    if not isinstance(claim, dict):
        return "visual"
    return norm(
        claim.get("type")
        or claim.get("claim_type")
        or claim.get("category")
        or "visual"
    )


def valid_text(row):
    return bool(get_src(row) and get_text_tgt(row))


def valid_pair(row):
    return bool(
        get_src(row)
        and get_pair_tgt(row)
        and get_img(row)
        and claim_text(get_pos_claim(row))
        and claim_text(get_neg_claim(row))
    )


def dedup_pairs(rows):
    seen = set()
    out = []

    for row in rows:
        key = (
            str(row.get("sample_id", "")),
            get_src(row),
            get_pair_tgt(row),
            get_img(row),
            claim_type(get_pos_claim(row)),
            claim_text(get_pos_claim(row)),
            claim_type(get_neg_claim(row)),
            claim_text(get_neg_claim(row)),
        )

        if key in seen:
            continue

        seen.add(key)
        out.append(row)

    return out


def prompt_text(row, lang_name):
    return (
        "[TASK: TEXT_TRANSLATION]\n\n"
        f"Translate the English sentence into {lang_name}.\n\n"
        f"Source:\n{get_src(row)}\n\n"
        "Instruction:\n"
        "Translate based only on the source sentence. "
        "Do not add information that is not stated in the source sentence. "
        f"Produce only the {lang_name} translation."
    )


def prompt_evidence(row, lang_name):
    claim = get_pos_claim(row)

    return (
        "[TASK: EVIDENCE_TRANSLATION]\n\n"
        f"Translate the English sentence into {lang_name}.\n\n"
        f"Source:\n{get_src(row)}\n\n"
        "Verified visual evidence:\n"
        f"- ({claim_type(claim)}) {claim_text(claim)}\n\n"
        "Instruction:\n"
        "Use the verified visual evidence only if it helps resolve translation ambiguity. "
        "Do not add information that is not stated in the source sentence. "
        f"Produce only the {lang_name} translation."
    )


def verify_prompt_target(row, swap):
    pos_claim = get_pos_claim(row)
    neg_claim = get_neg_claim(row)

    pos_type, pos_text = claim_type(pos_claim), claim_text(pos_claim)
    neg_type, neg_text = claim_type(neg_claim), claim_text(neg_claim)

    if swap:
        a_type, a_text, b_type, b_text, decision = (
            neg_type, neg_text, pos_type, pos_text, "B"
        )
    else:
        a_type, a_text, b_type, b_text, decision = (
            pos_type, pos_text, neg_type, neg_text, "A"
        )

    prompt = (
        "[TASK: VISUAL_CLAIM_VERIFICATION]\n\n"
        "Look at the image and decide which candidate visual claim is supported.\n\n"
        f"Source:\n{get_src(row)}\n\n"
        "Image:\nThe image is provided as visual context.\n\n"
        "Candidate visual claims about the same visually verifiable entity:\n"
        f"A. ({a_type}) {a_text}\n"
        f"B. ({b_type}) {b_text}\n\n"
        "Instruction:\n"
        "Choose the claim that is visually supported by the image. "
        "Rely on the image for visual attributes, actions, quantities, and relations.\n\n"
        "Output format:\n"
        "VISUAL_DECISION: A or B"
    )

    return prompt, f"VISUAL_DECISION: {decision}"


def get_batch(rows, idx, batch_size):
    out = []
    total = len(rows)

    for _ in range(batch_size):
        out.append(rows[idx % total])
        idx += 1

    return out, idx


def latest_ckpt(out_dir):
    path = Path(out_dir)

    if not path.exists():
        return None

    checkpoints = [
        child for child in path.iterdir()
        if child.is_dir() and re.match(r"checkpoint-\d+$", child.name)
    ]

    if not checkpoints:
        return None

    checkpoints.sort(key=lambda x: int(x.name.split("-")[-1]))
    return str(checkpoints[-1])


def ckpt_step(path):
    match = re.search(r"checkpoint-(\d+)$", str(path).rstrip("/"))
    return int(match.group(1)) if match else 0


def audit_training_data(text_rows, pair_rows, args):
    """
    Fail fast before model loading when supervision language is wrong.
    """
    target_code = norm(args.target_lang_code).lower()
    target_name = norm(args.target_lang_name)

    problems = []
    stats = Counter()

    for index, row in enumerate(text_rows, start=1):
        target = get_text_tgt(row)
        stats["text_rows"] += 1

        if not target:
            problems.append({
                "split": "text",
                "row_index": index,
                "reason": "missing_target",
            })

        if target_code != "hi" and DEVANAGARI_RE.search(target):
            problems.append({
                "split": "text",
                "row_index": index,
                "reason": "non_hi_target_contains_devanagari",
                "sample_id": row.get("sample_id", ""),
                "target_text": target,
            })

    for index, row in enumerate(pair_rows, start=1):
        target = get_pair_tgt(row)
        explicit_target = norm(
            row.get("target_target_text")
            or row.get("pair_target_text")
            or ""
        )
        row_lang_code = norm(row.get("target_lang_code", "")).lower()
        row_lang_name = norm(row.get("target_lang_name", ""))

        stats["pair_rows"] += 1

        if not target:
            problems.append({
                "split": "pair",
                "row_index": index,
                "reason": "missing_pair_target",
                "sample_id": row.get("sample_id", ""),
            })

        if not args.allow_legacy_pair_target and not explicit_target:
            problems.append({
                "split": "pair",
                "row_index": index,
                "reason": "missing_explicit_target_target_text",
                "sample_id": row.get("sample_id", ""),
            })

        if not args.allow_missing_pair_lang_code and row_lang_code != target_code:
            problems.append({
                "split": "pair",
                "row_index": index,
                "reason": "target_lang_code_mismatch_or_missing",
                "sample_id": row.get("sample_id", ""),
                "expected": target_code,
                "actual": row_lang_code,
            })

        if row_lang_name and row_lang_name.casefold() != target_name.casefold():
            problems.append({
                "split": "pair",
                "row_index": index,
                "reason": "target_lang_name_mismatch",
                "sample_id": row.get("sample_id", ""),
                "expected": target_name,
                "actual": row_lang_name,
            })

        if target_code != "hi" and DEVANAGARI_RE.search(target):
            problems.append({
                "split": "pair",
                "row_index": index,
                "reason": "non_hi_target_contains_devanagari",
                "sample_id": row.get("sample_id", ""),
                "target_text": target,
            })

        if explicit_target and target and explicit_target != target:
            problems.append({
                "split": "pair",
                "row_index": index,
                "reason": "explicit_target_not_used",
                "sample_id": row.get("sample_id", ""),
            })

    sample_text = [
        {
            "sample_id": row.get("sample_id", ""),
            "target": get_text_tgt(row),
        }
        for row in text_rows[:2]
    ]

    sample_pair = [
        {
            "sample_id": row.get("sample_id", ""),
            "target_lang_code": row.get("target_lang_code", ""),
            "target_target_text": row.get("target_target_text", ""),
            "used_pair_target": get_pair_tgt(row),
        }
        for row in pair_rows[:2]
    ]

    report = {
        "target_lang_name": target_name,
        "target_lang_code": target_code,
        "stats": dict(stats),
        "problem_count": len(problems),
        "first_problems": problems[:20],
        "text_examples": sample_text,
        "pair_examples": sample_pair,
    }

    log(f"[AUDIT] {json.dumps(report, ensure_ascii=False)}")

    if problems:
        raise RuntimeError(
            "Training-data language audit failed. "
            "Do not train with this file. "
            f"first_problem={json.dumps(problems[0], ensure_ascii=False)}"
        )


def loss_text(helper, model, processor, rows, args, device):
    return helper.nll_loss(
        model,
        processor,
        [prompt_text(row, args.target_lang_name) for row in rows],
        [get_text_tgt(row) for row in rows],
        None,
        args,
        device,
    )


def loss_evidence(helper, model, processor, rows, args, device):
    return helper.nll_loss(
        model,
        processor,
        [prompt_evidence(row, args.target_lang_name) for row in rows],
        [get_pair_tgt(row) for row in rows],
        None,
        args,
        device,
    )


def loss_verify(helper, model, processor, rows, swaps, args, device):
    prompts, targets, images = [], [], []

    for row, swap in zip(rows, swaps):
        prompt, target = verify_prompt_target(row, swap)
        prompts.append(prompt)
        targets.append(target)
        images.append(get_img(row))

    return helper.nll_loss(
        model, processor, prompts, targets, images, args, device
    )


@torch.no_grad()
def evaluate(helper, model, processor, text_rows, pair_rows, args, device):
    model.eval()

    values = {"total": [], "text": [], "evidence": [], "verify": []}
    rng = random.Random(args.seed + 999)

    text_idx = 0
    pair_idx = 0
    batch_size = max(1, args.per_device_eval_batch_size)
    n = min(args.eval_n, len(text_rows), len(pair_rows))

    for _ in range(0, n, batch_size):
        text_batch, text_idx = get_batch(text_rows, text_idx, batch_size)
        evidence_batch, _ = get_batch(pair_rows, pair_idx, batch_size)
        verify_batch, pair_idx = get_batch(pair_rows, pair_idx, batch_size)
        swaps = [bool(rng.randint(0, 1)) for _ in verify_batch]

        loss_t = loss_text(
            helper, model, processor, text_batch, args, device
        )
        loss_e = loss_evidence(
            helper, model, processor, evidence_batch, args, device
        )
        loss_v = loss_verify(
            helper, model, processor, verify_batch, swaps, args, device
        )

        total = None

        if loss_t is not None:
            values["text"].append(float(loss_t.detach().cpu()))
            term = (1 - args.alpha) * 0.5 * loss_t
            total = term if total is None else total + term

        if loss_e is not None:
            values["evidence"].append(float(loss_e.detach().cpu()))
            term = (1 - args.alpha) * 0.5 * loss_e
            total = term if total is None else total + term

        if loss_v is not None:
            values["verify"].append(float(loss_v.detach().cpu()))
            term = args.alpha * loss_v
            total = term if total is None else total + term

        if total is not None:
            values["total"].append(float(total.detach().cpu()))

    model.train()

    return {
        "n": n,
        "alpha": args.alpha,
        "total": sum(values["total"]) / max(1, len(values["total"])),
        "text": sum(values["text"]) / max(1, len(values["text"])),
        "evidence": sum(values["evidence"]) / max(1, len(values["evidence"])),
        "verify": sum(values["verify"]) / max(1, len(values["verify"])),
    }


def save_ckpt(model, processor, optimizer, scheduler, args, state, step):
    checkpoint = Path(args.output_dir) / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(checkpoint))

    try:
        processor.save_pretrained(str(checkpoint))
    except Exception:
        pass

    torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
    torch.save(scheduler.state_dict(), checkpoint / "scheduler.pt")

    with (checkpoint / "trainer_state.json").open("w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    log(f"[SAVE] {checkpoint}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tavr-script",
        default=str(Path(__file__).with_name("shared_qwen3vl_helpers.py")),
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--init-adapter-path", default="")
    parser.add_argument("--text-train-file", required=True)
    parser.add_argument("--pair-train-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--target-lang-name", required=True)
    parser.add_argument("--target-lang-code", required=True)

    parser.add_argument("--max-text-samples", type=int, default=0)
    parser.add_argument("--max-pair-samples", type=int, default=0)
    parser.add_argument("--dedup-pairs", action="store_true")
    parser.add_argument(
        "--allow-legacy-pair-target",
        action="store_true",
        help="Disable the explicit target_target_text/pair_target_text requirement.",
    )
    parser.add_argument(
        "--allow-missing-pair-lang-code",
        action="store_true",
        help="Disable target_lang_code equality checking for pair rows.",
    )

    parser.add_argument("--max-updates", type=int, default=2500)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--resize-long-edge", type=int, default=448)
    parser.add_argument("--alpha", type=float, default=0.15)

    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--freeze-visual", action="store_true")
    parser.add_argument("--device-map", default="single")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--train-lora-modules", default="")

    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--eval-n", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--save-total-limit", type=int, default=5)

    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-from-checkpoint", default="")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    args.target_lang_name = norm(args.target_lang_name)
    args.target_lang_code = norm(args.target_lang_code).lower()

    if not args.target_lang_name or not args.target_lang_code:
        raise ValueError("--target-lang-name and --target-lang-code are required.")

    helper = load_helper(args.tavr_script)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    text_raw = read_jsonl(args.text_train_file, args.max_text_samples)
    pair_raw = read_jsonl(args.pair_train_file, args.max_pair_samples)

    text_rows = [row for row in text_raw if valid_text(row)]
    pair_rows = [row for row in pair_raw if valid_pair(row)]

    if args.dedup_pairs:
        before = len(pair_rows)
        pair_rows = dedup_pairs(pair_rows)
        log(f"[INFO] dedup_pairs before={before} after={len(pair_rows)}")

    if not text_rows:
        raise RuntimeError("No valid text rows.")
    if not pair_rows:
        raise RuntimeError("No valid pair rows.")

    audit_training_data(text_rows, pair_rows, args)

    rng = random.Random(args.seed)

    if args.shuffle:
        rng.shuffle(text_rows)
        rng.shuffle(pair_rows)

    checkpoint = (
        args.resume_from_checkpoint
        or (latest_ckpt(args.output_dir) if args.resume else None)
    )
    adapter_path = checkpoint or args.init_adapter_path

    log(f"[INFO] target_lang_name={args.target_lang_name}")
    log(f"[INFO] target_lang_code={args.target_lang_code}")
    log(f"[INFO] text rows raw={len(text_raw)} valid={len(text_rows)}")
    log(f"[INFO] pair rows raw={len(pair_raw)} valid={len(pair_rows)}")
    log(f"[INFO] init_adapter={adapter_path if adapter_path else 'NONE_FROM_BASE'}")
    log(
        "[INFO] objective=(1-alpha)*0.5*(L_text+L_evidence)+alpha*L_verify, "
        f"alpha={args.alpha}"
    )
    log(
        "[INFO] EVIDENCE_TRANSLATION labels use target_target_text / "
        "pair_target_text before target_text."
    )
    log("[INFO] no raw image translation loss; image is only used for visual verification")

    model, processor = helper.load_model_processor(args, adapter_path)
    device = next(model.parameters()).device

    params = [param for param in model.parameters() if param.requires_grad]

    optimizer = torch.optim.AdamW(
        params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        int(args.warmup_ratio * args.max_updates),
        args.max_updates,
    )

    text_idx = 0
    pair_idx = 0
    update = 0

    if checkpoint:
        state = helper.load_train_state(checkpoint, optimizer, scheduler)
        text_idx = int(state.get("text_idx", 0))
        pair_idx = int(state.get("pair_idx", 0))
        update = int(state.get("global_update", ckpt_step(checkpoint)))
        log(
            f"[RESUME] text_idx={text_idx} pair_idx={pair_idx} update={update}"
        )

    model.train()
    optimizer.zero_grad(set_to_none=True)

    running = {
        "total": 0.0,
        "text": 0.0,
        "evidence": 0.0,
        "verify": 0.0,
    }
    count = {key: 0 for key in running}

    grad = 0
    start_time = time.time()

    pbar = tqdm(total=args.max_updates, initial=update, desc="updates")

    while update < args.max_updates:
        batch_size = args.per_device_train_batch_size

        text_batch, text_idx = get_batch(text_rows, text_idx, batch_size)
        evidence_batch, _ = get_batch(pair_rows, pair_idx, batch_size)
        verify_batch, pair_idx = get_batch(pair_rows, pair_idx, batch_size)

        swaps = [bool(rng.randint(0, 1)) for _ in verify_batch]

        loss_t = loss_text(
            helper, model, processor, text_batch, args, device
        )
        loss_e = loss_evidence(
            helper, model, processor, evidence_batch, args, device
        )
        loss_v = loss_verify(
            helper, model, processor, verify_batch, swaps, args, device
        )

        total = None

        if loss_t is not None:
            term = (1 - args.alpha) * 0.5 * loss_t
            total = term if total is None else total + term
            running["text"] += float(loss_t.detach().cpu())
            count["text"] += 1

        if loss_e is not None:
            term = (1 - args.alpha) * 0.5 * loss_e
            total = term if total is None else total + term
            running["evidence"] += float(loss_e.detach().cpu())
            count["evidence"] += 1

        if loss_v is not None:
            term = args.alpha * loss_v
            total = term if total is None else total + term
            running["verify"] += float(loss_v.detach().cpu())
            count["verify"] += 1

        if total is None:
            continue

        (total / args.gradient_accumulation_steps).backward()
        running["total"] += float(total.detach().cpu())
        count["total"] += 1
        grad += 1

        if grad < args.gradient_accumulation_steps:
            continue

        if args.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)

        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        grad = 0
        update += 1
        pbar.update(1)

        if update % args.logging_steps == 0:
            avg = {
                key: running[key] / max(1, count[key])
                for key in running
            }

            log(
                f"[LOG] update={update}/{args.max_updates} "
                f"loss={avg['total']:.4f} "
                f"text={avg['text']:.4f} "
                f"evidence={avg['evidence']:.4f} "
                f"verify={avg['verify']:.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} "
                f"elapsed={(time.time()-start_time)/60:.1f}m"
            )

            running = {key: 0.0 for key in running}
            count = {key: 0 for key in running}

        if args.eval_steps > 0 and update % args.eval_steps == 0:
            metrics = evaluate(
                helper,
                model,
                processor,
                text_rows,
                pair_rows,
                args,
                device,
            )
            log(
                f"[EVAL] update={update} "
                f"metrics={json.dumps(metrics, ensure_ascii=False)}"
            )

        if args.save_steps > 0 and update % args.save_steps == 0:
            save_ckpt(
                model,
                processor,
                optimizer,
                scheduler,
                args,
                {
                    "global_update": update,
                    "text_idx": text_idx,
                    "pair_idx": pair_idx,
                    "alpha": args.alpha,
                    "target_lang_name": args.target_lang_name,
                    "target_lang_code": args.target_lang_code,
                    "time": now(),
                },
                update,
            )

    pbar.close()

    metrics = evaluate(
        helper,
        model,
        processor,
        text_rows,
        pair_rows,
        args,
        device,
    )
    log(f"[FINAL_EVAL] {json.dumps(metrics, ensure_ascii=False)}")

    model.save_pretrained(args.output_dir)

    try:
        processor.save_pretrained(args.output_dir)
    except Exception:
        pass

    with (Path(args.output_dir) / "trainer_state.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            {
                "global_update": update,
                "text_idx": text_idx,
                "pair_idx": pair_idx,
                "alpha": args.alpha,
                "target_lang_name": args.target_lang_name,
                "target_lang_code": args.target_lang_code,
                "objective": (
                    "(1-alpha)*0.5*(L_text+L_evidence)+alpha*L_verify"
                ),
                "final": True,
                "time": now(),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    log(f"[SAVE_FINAL] {args.output_dir}")
    log("[DONE]")




# ==============================================================================
# AUTO-GENERATED ABLATION OVERRIDES
# Ablation: w/o Counterfactual Negatives
#
# Objective remains:
#   (1 - alpha) * 0.5 * (L_text + L_evidence) + alpha * L_verify_positive
#
# The full trainer's A/B counterfactual verification loss is replaced by
# a positive-only SUPPORTED verification loss.
# ==============================================================================

def _wocf_clean(value):
    return " ".join(str(value or "").split())


def valid_pair(row):
    positive = get_pos_claim(row)

    return bool(
        get_src(row)
        and get_pair_tgt(row)
        and get_img(row)
        and _wocf_clean(positive.get("text"))
        and _wocf_clean(positive.get("label")) == "SUPPORTED"
    )


def dedup_pairs(rows):
    seen = set()
    output = []

    for row in rows:
        positive = get_pos_claim(row)

        key = (
            _wocf_clean(
                row.get("base_sample_id")
                or row.get("sample_id")
            ),
            get_src(row),
            get_pair_tgt(row),
            get_img(row),
            _wocf_clean(positive.get("type")),
            _wocf_clean(positive.get("text")),
        )

        if key in seen:
            continue

        seen.add(key)
        output.append(row)

    return output


def verify_prompt_target(row, swap=False):
    positive = get_pos_claim(row)

    claim_type_value = _wocf_clean(
        positive.get("type")
        or "visual"
    )

    claim_text_value = _wocf_clean(
        positive.get("text")
    )

    prompt = f"""[TASK: VISUAL_CLAIM_VERIFICATION]

Look carefully at the image and decide whether the visual claim is supported.

Source:
{get_src(row)}

Visual claim:
({claim_type_value}) {claim_text_value}

Instruction:
Decide whether the visual claim is directly supported by the image.
Use image-grounded attributes, quantities, actions, and relations only.

Output exactly one line:
VISUAL_DECISION: SUPPORTED
or
VISUAL_DECISION: NOT_SUPPORTED
"""

    return prompt, "VISUAL_DECISION: SUPPORTED"


def loss_verify(helper, model, processor, rows, swaps, args, device):
    prompts = []
    targets = []
    images = []

    for row in rows:
        prompt, target = verify_prompt_target(row)

        prompts.append(prompt)
        targets.append(target)
        images.append(get_img(row))

    return helper.nll_loss(
        model,
        processor,
        prompts,
        targets,
        images,
        args,
        device,
    )


def audit_training_data(text_rows, pair_rows, args):
    expected_code = _wocf_clean(
        getattr(args, "target_lang_code", "")
    ).lower()

    expected_name = _wocf_clean(
        getattr(args, "target_lang_name", "")
    ).lower()

    text_bad = []
    pair_bad = []

    for idx, row in enumerate(text_rows):
        actual_code = _wocf_clean(
            row.get("target_language")
            or row.get("target_lang_code")
        ).lower()

        actual_name = _wocf_clean(
            row.get("target_lang_name")
        ).lower()

        target = _wocf_clean(
            row.get("target_text")
            or row.get("ref_text")
            or row.get("tgt")
        )

        ok = (
            actual_code == expected_code
            and actual_name == expected_name
            and bool(target)
        )

        if not ok and len(text_bad) < 5:
            text_bad.append(
                {
                    "row_index": idx,
                    "sample_id": row.get("sample_id"),
                    "actual_code": actual_code,
                    "actual_name": actual_name,
                    "target_text": target,
                }
            )

    negative_keys = {
        "counterfactual_claim",
        "false_claim",
        "negative_claim",
        "neg_claim",
        "false",
        "negative",
    }

    for idx, row in enumerate(pair_rows):
        actual_code = _wocf_clean(
            row.get("target_lang_code")
            or row.get("target_language")
        ).lower()

        actual_name = _wocf_clean(
            row.get("target_lang_name")
        ).lower()

        target = _wocf_clean(
            row.get("target_target_text")
            or row.get("pair_target_text")
            or row.get("target_text")
        )

        positive = row.get("positive_claim") or {}

        found_negative_keys = sorted(
            negative_keys.intersection(row.keys())
        )

        ok = (
            actual_code == expected_code
            and actual_name == expected_name
            and bool(target)
            and _wocf_clean(
                positive.get("label")
            ) == "SUPPORTED"
            and bool(
                _wocf_clean(positive.get("text"))
            )
            and not found_negative_keys
            and _wocf_clean(
                row.get("verification_training_mode")
            ) == "positive_only"
            and _wocf_clean(
                row.get("ablation_name")
            ) == "w/o_counterfactual_negatives"
        )

        if not ok and len(pair_bad) < 5:
            pair_bad.append(
                {
                    "row_index": idx,
                    "sample_id": row.get("sample_id"),
                    "actual_code": actual_code,
                    "actual_name": actual_name,
                    "target_text": target,
                    "positive_label": positive.get("label"),
                    "negative_keys": found_negative_keys,
                    "verification_training_mode": row.get(
                        "verification_training_mode"
                    ),
                    "ablation_name": row.get(
                        "ablation_name"
                    ),
                }
            )

    report = {
        "target_lang_code": expected_code,
        "target_lang_name": expected_name,
        "text_rows": len(text_rows),
        "pair_rows": len(pair_rows),
        "text_problem_count": len(text_bad),
        "pair_problem_count": len(pair_bad),
        "text_examples": text_bad,
        "pair_examples": pair_bad,
    }

    print("[TRAIN_DATA_AUDIT]", report, flush=True)

    if text_bad or pair_bad:
        raise RuntimeError(
            "Positive-only training-data audit failed. "
            f"report={report}"
        )

    print(
        "[PASS] Positive-only French training data audit passed.",
        flush=True,
    )

if __name__ == "__main__":
    main()
