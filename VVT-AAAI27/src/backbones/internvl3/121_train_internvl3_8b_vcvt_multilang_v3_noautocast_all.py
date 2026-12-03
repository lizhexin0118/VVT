#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
InternVL3-8B multilingual Full VCVT QLoRA trainer.

Training objective:
    L = (1 - alpha) * 0.5 * (L_text + L_evidence)
        + alpha * L_verify

Branches:
    L_text:
        source-only translation.

    L_evidence:
        source + verified textual evidence translation.
        No raw image is provided to this branch.

    L_verify:
        same-image positive/counterfactual claim A/B discrimination.

Model adaptation:
    - 4-bit NF4 base model.
    - LoRA only on language_model:
        q_proj, k_proj, v_proj, o_proj,
        gate_proj, up_proj, down_proj.
    - vision_model and mlp1 are frozen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import (
    AutoModel,
    AutoTokenizer,
    BitsAndBytesConfig,
)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="InternVL3-8B multilingual Full VCVT QLoRA training."
    )

    parser.add_argument("--model-path", required=True)
    parser.add_argument("--text-train", required=True)
    parser.add_argument("--pair-train", required=True)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument("--target-lang-code", required=True)
    parser.add_argument("--target-lang-name", required=True)

    parser.add_argument("--max-updates", type=int, default=2500)
    parser.add_argument(
        "--per-device-train-batch-size",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=16,
    )

    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    parser.add_argument("--alpha", type=float, default=0.15)

    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)

    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--max-num-patches", type=int, default=1)

    parser.add_argument("--eval-size", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=20)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--resume",
        default="auto",
        help="'auto', 'none', or an explicit checkpoint directory.",
    )

    parser.add_argument(
        "--audit-all-images",
        action="store_true",
    )

    return parser.parse_args()


def timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    print(f"[{timestamp()}] {message}", flush=True)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            line = line.strip()

            if not line:
                continue

            try:
                value = json.loads(line)
            except Exception as exception:
                raise RuntimeError(
                    f"Invalid JSONL: {path}:{line_number}: {exception}"
                ) from exception

            if not isinstance(value, dict):
                raise RuntimeError(
                    f"JSONL row is not an object: {path}:{line_number}"
                )

            rows.append(value)

    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(
            value,
            file,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    os.replace(temporary, path)


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(
                value,
                ensure_ascii=False,
                default=str,
            )
            + "\n"
        )


def first_text(
    row: dict[str, Any],
    keys: Iterable[str],
) -> str:
    for key in keys:
        value = row.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def normalize_text(value: str) -> str:
    return " ".join(value.strip().split())


def contains_devanagari(value: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", value))


def deduplicate_pairs(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[str] = set()

    for index, row in enumerate(rows):
        sample_id = first_text(
            row,
            ["sample_id", "id"],
        )

        key = sample_id or f"__row_{index}"

        if key in seen:
            continue

        seen.add(key)
        output.append(row)

    return output


def claim_text(value: Any) -> str:
    if isinstance(value, dict):
        return first_text(
            value,
            ["text", "claim", "value"],
        )

    if isinstance(value, str):
        return value.strip()

    return ""


def get_pair_target(row: dict[str, Any]) -> str:
    return first_text(
        row,
        [
            "target_target_text",
            "pair_target_text",
            "target_text",
            "ref_text",
        ],
    )


def get_text_target(row: dict[str, Any]) -> str:
    return first_text(
        row,
        [
            "target_text",
            "target_target_text",
            "ref_text",
            "tgt_text",
            "tgt",
        ],
    )


def audit_training_data(
    text_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    target_lang_code: str,
    target_lang_name: str,
    audit_all_images: bool,
) -> None:
    problems: list[dict[str, Any]] = []

    text_prefix = f"m3ambigcaps_{target_lang_code}_train_"

    for index, row in enumerate(text_rows):
        sample_id = first_text(row, ["sample_id", "id"])
        source = first_text(row, ["src_text", "source_text", "source"])
        target = get_text_target(row)
        prompt = first_text(row, ["prompt"])

        if not sample_id:
            problems.append(
                {
                    "split": "text",
                    "row_index": index,
                    "reason": "missing_sample_id",
                }
            )

        elif text_prefix not in sample_id:
            problems.append(
                {
                    "split": "text",
                    "row_index": index,
                    "reason": "sample_id_language_mismatch",
                    "sample_id": sample_id,
                    "expected_fragment": text_prefix,
                }
            )

        if not source:
            problems.append(
                {
                    "split": "text",
                    "row_index": index,
                    "reason": "missing_source",
                    "sample_id": sample_id,
                }
            )

        if not target:
            problems.append(
                {
                    "split": "text",
                    "row_index": index,
                    "reason": "missing_target",
                    "sample_id": sample_id,
                }
            )

        if not prompt:
            problems.append(
                {
                    "split": "text",
                    "row_index": index,
                    "reason": "missing_prompt",
                    "sample_id": sample_id,
                }
            )

        if (
            target_lang_code != "hi"
            and contains_devanagari(target)
        ):
            problems.append(
                {
                    "split": "text",
                    "row_index": index,
                    "reason": "unexpected_devanagari",
                    "sample_id": sample_id,
                }
            )

        if len(problems) >= 100:
            break

    image_rows_to_check = (
        pair_rows
        if audit_all_images
        else pair_rows[: min(500, len(pair_rows))]
    )

    missing_images: list[str] = []

    for row in image_rows_to_check:
        image_path = first_text(row, ["image_path"])

        if not image_path or not Path(image_path).is_file():
            missing_images.append(image_path)

            if len(missing_images) >= 20:
                break

    if missing_images:
        problems.append(
            {
                "split": "pair",
                "reason": "missing_image_files",
                "count_preview": len(missing_images),
                "paths": missing_images,
            }
        )

    for index, row in enumerate(pair_rows):
        sample_id = first_text(row, ["sample_id", "id"])
        language_code = first_text(
            row,
            [
                "target_lang_code",
                "target_language",
            ],
        )
        language_name = first_text(
            row,
            ["target_lang_name"],
        )

        source = first_text(
            row,
            ["src_text", "source_text", "source"],
        )
        target = get_pair_target(row)
        evidence = first_text(row, ["evidence_text"])
        positive = claim_text(row.get("positive_claim"))
        counterfactual = claim_text(
            row.get("counterfactual_claim")
        )
        image_path = first_text(row, ["image_path"])

        if language_code != target_lang_code:
            problems.append(
                {
                    "split": "pair",
                    "row_index": index,
                    "reason": "target_lang_code_mismatch",
                    "sample_id": sample_id,
                    "expected": target_lang_code,
                    "actual": language_code,
                }
            )

        if language_name and language_name != target_lang_name:
            problems.append(
                {
                    "split": "pair",
                    "row_index": index,
                    "reason": "target_lang_name_mismatch",
                    "sample_id": sample_id,
                    "expected": target_lang_name,
                    "actual": language_name,
                }
            )

        if not source:
            problems.append(
                {
                    "split": "pair",
                    "row_index": index,
                    "reason": "missing_source",
                    "sample_id": sample_id,
                }
            )

        if not target:
            problems.append(
                {
                    "split": "pair",
                    "row_index": index,
                    "reason": "missing_target",
                    "sample_id": sample_id,
                }
            )

        if not evidence:
            problems.append(
                {
                    "split": "pair",
                    "row_index": index,
                    "reason": "missing_evidence",
                    "sample_id": sample_id,
                }
            )

        if not positive:
            problems.append(
                {
                    "split": "pair",
                    "row_index": index,
                    "reason": "missing_positive_claim",
                    "sample_id": sample_id,
                }
            )

        if not counterfactual:
            problems.append(
                {
                    "split": "pair",
                    "row_index": index,
                    "reason": "missing_counterfactual_claim",
                    "sample_id": sample_id,
                }
            )

        if not image_path:
            problems.append(
                {
                    "split": "pair",
                    "row_index": index,
                    "reason": "missing_image_path",
                    "sample_id": sample_id,
                }
            )

        explicit_targets = []

        for key in [
            "target_text",
            "target_target_text",
            "pair_target_text",
            "ref_text",
        ]:
            value = row.get(key)

            if isinstance(value, str) and value.strip():
                explicit_targets.append(
                    (key, normalize_text(value))
                )

        if explicit_targets:
            unique_targets = {
                value
                for _, value in explicit_targets
            }

            if len(unique_targets) != 1:
                problems.append(
                    {
                        "split": "pair",
                        "row_index": index,
                        "reason": "explicit_target_fields_mismatch",
                        "sample_id": sample_id,
                        "targets": explicit_targets,
                    }
                )

        if (
            target_lang_code != "hi"
            and contains_devanagari(target)
        ):
            problems.append(
                {
                    "split": "pair",
                    "row_index": index,
                    "reason": "unexpected_devanagari",
                    "sample_id": sample_id,
                }
            )

        if len(problems) >= 100:
            break

    audit = {
        "target_lang_code": target_lang_code,
        "target_lang_name": target_lang_name,
        "text_rows": len(text_rows),
        "pair_rows": len(pair_rows),
        "audit_all_images": audit_all_images,
        "problem_count": len(problems),
        "first_problems": problems[:20],
    }

    log(
        "[AUDIT] "
        + json.dumps(
            audit,
            ensure_ascii=False,
        )
    )

    if problems:
        raise RuntimeError(
            "Training data audit failed. "
            "See the printed AUDIT record."
        )


def deterministic_subset(
    rows: list[dict[str, Any]],
    size: int,
    seed: int,
) -> list[dict[str, Any]]:
    if size <= 0:
        return []

    if size >= len(rows):
        return list(rows)

    generator = random.Random(seed)
    indices = list(range(len(rows)))
    generator.shuffle(indices)

    return [
        rows[index]
        for index in indices[:size]
    ]


def find_closest_aspect_ratio(
    aspect_ratio: float,
    target_ratios: list[tuple[int, int]],
    width: int,
    height: int,
    image_size: int,
) -> tuple[int, int]:
    best_ratio = target_ratios[0]
    best_difference = float("inf")
    image_area = width * height

    for ratio in target_ratios:
        target_aspect = ratio[0] / ratio[1]
        difference = abs(aspect_ratio - target_aspect)

        if difference < best_difference:
            best_difference = difference
            best_ratio = ratio

        elif difference == best_difference:
            target_area = (
                image_size
                * image_size
                * ratio[0]
                * ratio[1]
            )

            if image_area > 0.5 * target_area:
                best_ratio = ratio

    return best_ratio


def dynamic_preprocess(
    image: Image.Image,
    image_size: int,
    max_num: int,
    min_num: int = 1,
    use_thumbnail: bool = True,
) -> list[Image.Image]:
    width, height = image.size
    aspect_ratio = width / max(height, 1)

    ratios = {
        (columns, rows)
        for number in range(min_num, max_num + 1)
        for columns in range(1, number + 1)
        for rows in range(1, number + 1)
        if min_num <= columns * rows <= max_num
    }

    target_ratios = sorted(
        ratios,
        key=lambda value: value[0] * value[1],
    )

    columns, rows = find_closest_aspect_ratio(
        aspect_ratio=aspect_ratio,
        target_ratios=target_ratios,
        width=width,
        height=height,
        image_size=image_size,
    )

    target_width = image_size * columns
    target_height = image_size * rows

    resized = image.resize(
        (target_width, target_height),
        resample=Image.Resampling.BICUBIC,
    )

    patches: list[Image.Image] = []

    for block_index in range(columns * rows):
        left = (
            block_index % columns
        ) * image_size
        top = (
            block_index // columns
        ) * image_size

        patches.append(
            resized.crop(
                (
                    left,
                    top,
                    left + image_size,
                    top + image_size,
                )
            )
        )

    if use_thumbnail and len(patches) > 1:
        patches.append(
            image.resize(
                (image_size, image_size),
                resample=Image.Resampling.BICUBIC,
            )
        )

    return patches


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(
        image.convert("RGB"),
        dtype=np.float32,
    )

    array = array / 255.0

    tensor = torch.from_numpy(array).permute(
        2,
        0,
        1,
    )

    mean = torch.tensor(
        IMAGENET_MEAN,
        dtype=torch.float32,
    ).view(3, 1, 1)

    std = torch.tensor(
        IMAGENET_STD,
        dtype=torch.float32,
    ).view(3, 1, 1)

    return (tensor - mean) / std


def load_image(
    path: Path,
    image_size: int,
    max_num_patches: int,
) -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("RGB")

        patches = dynamic_preprocess(
            image=image,
            image_size=image_size,
            max_num=max_num_patches,
            use_thumbnail=True,
        )

    return torch.stack(
        [
            pil_to_tensor(patch)
            for patch in patches
        ]
    )


def render_user_prefix(
    tokenizer: Any,
    user_text: str,
) -> str:
    messages = [
        {
            "role": "user",
            "content": user_text,
        }
    ]

    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    except Exception:
        return (
            "<|im_start|>user\n"
            f"{user_text}"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )


def get_end_token_id(tokenizer: Any) -> int:
    token_id = tokenizer.convert_tokens_to_ids(
        "<|im_end|>"
    )

    if (
        isinstance(token_id, int)
        and token_id >= 0
        and token_id != tokenizer.unk_token_id
    ):
        return token_id

    if tokenizer.eos_token_id is None:
        raise RuntimeError(
            "Tokenizer has neither <|im_end|> nor eos_token_id."
        )

    return int(tokenizer.eos_token_id)


def encode_supervised_example(
    tokenizer: Any,
    user_text: str,
    answer_text: str,
    max_length: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    prefix_text = render_user_prefix(
        tokenizer,
        user_text,
    )

    prefix_ids = tokenizer(
        prefix_text,
        add_special_tokens=False,
    ).input_ids

    answer_ids = tokenizer(
        answer_text,
        add_special_tokens=False,
    ).input_ids

    end_id = get_end_token_id(tokenizer)

    input_ids = (
        list(prefix_ids)
        + list(answer_ids)
        + [end_id]
    )

    labels = (
        [-100] * len(prefix_ids)
        + list(answer_ids)
        + [end_id]
    )

    if len(input_ids) > max_length:
        raise RuntimeError(
            "Tokenized training example exceeds max_length: "
            f"length={len(input_ids)}, max_length={max_length}"
        )

    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=device,
    )

    label_tensor = torch.tensor(
        [labels],
        dtype=torch.long,
        device=device,
    )

    attention_mask = torch.ones_like(
        input_tensor,
        dtype=torch.long,
        device=device,
    )

    return {
        "input_ids": input_tensor,
        "attention_mask": attention_mask,
        "labels": label_tensor,
    }


def build_text_prompt(
    row: dict[str, Any],
    target_lang_name: str,
) -> tuple[str, str]:
    prompt = first_text(row, ["prompt"])
    source = first_text(
        row,
        ["src_text", "source_text", "source"],
    )
    target = get_text_target(row)

    if not prompt:
        prompt = (
            f"Translate the English sentence into "
            f"{target_lang_name}.\n\n"
            f"Source:\n{source}\n\n"
            "Instruction:\n"
            "Translate based only on the source sentence. "
            "Output only the translation."
        )

    return prompt, target


def build_evidence_prompt(
    row: dict[str, Any],
    target_lang_name: str,
) -> tuple[str, str]:
    source = first_text(
        row,
        ["src_text", "source_text", "source"],
    )
    evidence = first_text(row, ["evidence_text"])
    target = get_pair_target(row)

    prompt = (
        f"Translate the English sentence into "
        f"{target_lang_name}.\n\n"
        f"Source:\n{source}\n\n"
        "Verified visual evidence:\n"
        f"{evidence}\n\n"
        "Instruction:\n"
        "Use the verified evidence only when it helps resolve "
        "a detail in the source sentence. "
        "Do not add information beyond the source and the "
        "verified evidence. "
        "Output only the translation."
    )

    return prompt, target


def stable_binary_choice(
    sample_id: str,
    seed: int,
) -> bool:
    value = (
        f"{seed}::{sample_id}"
    ).encode("utf-8")

    digest = hashlib.sha256(value).digest()

    return bool(digest[0] % 2)


def build_verify_prompt(
    row: dict[str, Any],
    seed: int,
) -> tuple[str, str]:
    sample_id = first_text(
        row,
        ["sample_id", "id"],
    )
    source = first_text(
        row,
        ["src_text", "source_text", "source"],
    )

    positive = claim_text(
        row.get("positive_claim")
    )
    counterfactual = claim_text(
        row.get("counterfactual_claim")
    )

    swap = stable_binary_choice(
        sample_id=sample_id,
        seed=seed,
    )

    if swap:
        claim_a = counterfactual
        claim_b = positive
        answer = "B"
    else:
        claim_a = positive
        claim_b = counterfactual
        answer = "A"

    prompt = (
        "<image>\n"
        "Determine which statement is supported by the image.\n\n"
        f"Source sentence:\n{source}\n\n"
        f"Statement A:\n{claim_a}\n\n"
        f"Statement B:\n{claim_b}\n\n"
        "Answer with only A or B."
    )

    return prompt, answer


def expand_image_tokens(
    prompt: str,
    number_patches: int,
    number_image_tokens_per_patch: int,
) -> str:
    replacement = (
        IMG_START_TOKEN
        + IMG_CONTEXT_TOKEN
        * (
            number_patches
            * number_image_tokens_per_patch
        )
        + IMG_END_TOKEN
    )

    if "<image>" not in prompt:
        prompt = "<image>\n" + prompt

    return prompt.replace(
        "<image>",
        replacement,
        1,
    )


def require_finite_scalar(
    name: str,
    value: torch.Tensor,
) -> torch.Tensor:
    detached = value.detach()

    if detached.numel() != 1:
        raise RuntimeError(
            f"{name} must be scalar, shape={tuple(detached.shape)}"
        )

    scalar = float(
        detached.float().cpu().item()
    )

    if not math.isfinite(scalar):
        raise FloatingPointError(
            f"Non-finite scalar detected: {name}={scalar}"
        )

    return value


def compute_language_loss(
    model: Any,
    tokenizer: Any,
    prompt: str,
    target: str,
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Compute the Text/Evidence causal-LM loss.

    InternVL3-8B text-only forward is numerically unstable when
    forced through an outer FP16 autocast context. The diagnostic
    confirmed that the same 4-bit model is stable when CUDA autocast
    is disabled for the language-model forward.

    The model remains 4-bit NF4 with FP16 linear compute. Only the
    surrounding CUDA autocast is disabled here. Final CE is computed
    from FP32 logits.
    """

    encoded = encode_supervised_example(
        tokenizer=tokenizer,
        user_text=prompt,
        answer_text=target,
        max_length=max_length,
        device=device,
    )

    labels = encoded["labels"]

    supervised_tokens = int(
        (
            labels[:, 1:] != -100
        ).sum().item()
    )

    if supervised_tokens <= 0:
        raise RuntimeError(
            "Language branch contains no supervised target tokens."
        )

    # This inner context overrides any outer FP16 autocast context.
    with torch.autocast(
        device_type="cuda",
        enabled=False,
    ):
        output = model.language_model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            use_cache=False,
            return_dict=True,
        )

        logits = output.logits

        shift_logits = (
            logits[:, :-1, :]
            .contiguous()
            .float()
        )

        shift_labels = (
            labels[:, 1:]
            .contiguous()
        )

        loss = F.cross_entropy(
            shift_logits.view(
                -1,
                shift_logits.size(-1),
            ),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="mean",
        )

    if not bool(
        torch.isfinite(loss.detach()).item()
    ):
        with torch.no_grad():
            finite_ratio = float(
                torch.isfinite(logits)
                .float()
                .mean()
                .item()
            )

        raise FloatingPointError(
            "Non-finite language loss: "
            f"loss={loss.detach().float().cpu().item()}, "
            f"logits_finite_ratio={finite_ratio:.8f}, "
            f"sequence_length={encoded['input_ids'].shape[1]}, "
            f"supervised_tokens={supervised_tokens}"
        )

    return loss


def compute_verify_loss(
    model: Any,
    tokenizer: Any,
    row: dict[str, Any],
    max_length: int,
    image_size: int,
    max_num_patches: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Compute visual verification loss using the complete InternVL
    forward path.

    InternVL3-8B produces non-finite logits when its complete visual
    forward is wrapped by an outer FP16 autocast context. Diagnostics
    confirmed that disabling the outer autocast produces finite FP32
    logits and a finite loss while retaining the 4-bit NF4 model and
    FP16 bitsandbytes linear compute.
    """

    image_path = Path(
        first_text(row, ["image_path"])
    )

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Verification image does not exist: {image_path}"
        )

    pixel_values = load_image(
        path=image_path,
        image_size=image_size,
        max_num_patches=max_num_patches,
    )

    number_patches = int(
        pixel_values.shape[0]
    )

    prompt, answer = build_verify_prompt(
        row=row,
        seed=seed,
    )

    expanded_prompt = expand_image_tokens(
        prompt=prompt,
        number_patches=number_patches,
        number_image_tokens_per_patch=int(
            model.num_image_token
        ),
    )

    encoded = encode_supervised_example(
        tokenizer=tokenizer,
        user_text=expanded_prompt,
        answer_text=answer,
        max_length=max_length,
        device=device,
    )

    labels = encoded["labels"]

    supervised_tokens = int(
        (
            labels[:, 1:] != -100
        ).sum().item()
    )

    if supervised_tokens <= 0:
        raise RuntimeError(
            "Verify branch contains no supervised target tokens."
        )

    actual_image_tokens = int(
        (
            encoded["input_ids"]
            == model.img_context_token_id
        ).sum().item()
    )

    expected_image_tokens = (
        number_patches
        * int(model.num_image_token)
    )

    if actual_image_tokens != expected_image_tokens:
        raise RuntimeError(
            "Image token count mismatch: "
            f"actual={actual_image_tokens}, "
            f"expected={expected_image_tokens}, "
            f"sample_id={row.get('sample_id')}"
        )

    pixel_values = pixel_values.to(
        device=device,
        dtype=torch.float16,
        non_blocking=True,
    )

    image_flags = torch.ones(
        (number_patches, 1),
        dtype=torch.long,
        device=device,
    )

    # Override any outer FP16 autocast context.
    with torch.autocast(
        device_type="cuda",
        enabled=False,
    ):
        output = model(
            pixel_values=pixel_values,
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            image_flags=image_flags,
            labels=None,
            use_cache=False,
            return_dict=True,
        )

        logits = output.logits

        shift_logits = (
            logits[:, :-1, :]
            .contiguous()
            .float()
        )

        shift_labels = (
            labels[:, 1:]
            .contiguous()
        )

        loss = F.cross_entropy(
            shift_logits.view(
                -1,
                shift_logits.size(-1),
            ),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="mean",
        )

    if not bool(
        torch.isfinite(loss.detach()).item()
    ):
        with torch.no_grad():
            finite_ratio = float(
                torch.isfinite(logits)
                .float()
                .mean()
                .item()
            )

        raise FloatingPointError(
            "Non-finite verification loss: "
            f"loss={loss.detach().float().cpu().item()}, "
            f"logits_finite_ratio={finite_ratio:.8f}, "
            f"sequence_length={encoded['input_ids'].shape[1]}, "
            f"supervised_tokens={supervised_tokens}, "
            f"sample_id={row.get('sample_id')}"
        )

    return require_finite_scalar(
        "verify_loss",
        loss,
    )


def resolve_resume_checkpoint(
    output_dir: Path,
    resume_value: str,
) -> Path | None:
    normalized = resume_value.strip().lower()

    if normalized in {"", "none", "false", "no"}:
        return None

    if normalized != "auto":
        checkpoint = Path(resume_value)

        if not checkpoint.is_dir():
            raise FileNotFoundError(
                f"Resume checkpoint does not exist: {checkpoint}"
            )

        return checkpoint

    candidates: list[tuple[int, Path]] = []

    for path in output_dir.glob("checkpoint-*"):
        if not path.is_dir():
            continue

        match = re.fullmatch(
            r"checkpoint-(\d+)",
            path.name,
        )

        if not match:
            continue

        if not (path / "adapter_config.json").is_file():
            continue

        if not (path / "training_state.pt").is_file():
            continue

        candidates.append(
            (int(match.group(1)), path)
        )

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    return candidates[0][1]


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    max_updates: int,
    warmup_steps: int,
) -> LambdaLR:
    def lr_lambda(current_step: int) -> float:
        if (
            warmup_steps > 0
            and current_step < warmup_steps
        ):
            return float(current_step + 1) / float(
                max(1, warmup_steps)
            )

        remaining = max_updates - current_step
        denominator = max(
            1,
            max_updates - warmup_steps,
        )

        return max(
            0.0,
            float(remaining) / float(denominator),
        )

    return LambdaLR(
        optimizer,
        lr_lambda=lr_lambda,
    )


def set_training_mode(model: Any) -> None:
    model.train()

    model.vision_model.eval()
    model.mlp1.eval()

    for parameter in model.vision_model.parameters():
        parameter.requires_grad = False

    for parameter in model.mlp1.parameters():
        parameter.requires_grad = False


def save_checkpoint(
    model: Any,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    scaler: torch.cuda.amp.GradScaler,
    output_dir: Path,
    optimizer_step: int,
    train_generator: random.Random,
    configuration: dict[str, Any],
) -> Path:
    destination = (
        output_dir
        / f"checkpoint-{optimizer_step}"
    )

    temporary = (
        output_dir
        / (
            f".checkpoint-{optimizer_step}"
            f".tmp-{os.getpid()}"
        )
    )

    if temporary.exists():
        shutil.rmtree(temporary)

    temporary.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.language_model.save_pretrained(
        temporary,
        safe_serialization=True,
    )

    tokenizer.save_pretrained(temporary)

    training_state = {
        "optimizer_step": optimizer_step,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "train_generator_state": (
            train_generator.getstate()
        ),
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.get_rng_state(),
        "cuda_random_state": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
        "configuration": configuration,
    }

    torch.save(
        training_state,
        temporary / "training_state.pt",
    )

    write_json(
        temporary / "checkpoint_metadata.json",
        {
            "optimizer_step": optimizer_step,
            "saved_at": timestamp(),
            **configuration,
        },
    )

    if destination.exists():
        shutil.rmtree(destination)

    os.replace(temporary, destination)

    write_json(
        output_dir / "latest_checkpoint.json",
        {
            "checkpoint": str(destination),
            "optimizer_step": optimizer_step,
            "saved_at": timestamp(),
        },
    )

    log(
        f"[CHECKPOINT SAVED] {destination}"
    )

    return destination


@torch.no_grad()
def evaluate_losses(
    model: Any,
    tokenizer: Any,
    text_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    target_lang_name: str,
    alpha: float,
    max_length: int,
    image_size: int,
    max_num_patches: int,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    if not text_rows or not pair_rows:
        return {}

    model.eval()

    text_losses: list[float] = []
    evidence_losses: list[float] = []
    verify_losses: list[float] = []

    number_examples = max(
        len(text_rows),
        len(pair_rows),
    )

    for index in range(number_examples):
        text_row = text_rows[
            index % len(text_rows)
        ]
        pair_row = pair_rows[
            index % len(pair_rows)
        ]

        text_prompt, text_target = build_text_prompt(
            row=text_row,
            target_lang_name=target_lang_name,
        )

        evidence_prompt, evidence_target = (
            build_evidence_prompt(
                row=pair_row,
                target_lang_name=target_lang_name,
            )
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):
            text_loss = compute_language_loss(
                model=model,
                tokenizer=tokenizer,
                prompt=text_prompt,
                target=text_target,
                max_length=max_length,
                device=device,
            )

            evidence_loss = compute_language_loss(
                model=model,
                tokenizer=tokenizer,
                prompt=evidence_prompt,
                target=evidence_target,
                max_length=max_length,
                device=device,
            )

            verify_loss = compute_verify_loss(
                model=model,
                tokenizer=tokenizer,
                row=pair_row,
                max_length=max_length,
                image_size=image_size,
                max_num_patches=max_num_patches,
                seed=seed,
                device=device,
            )

        text_losses.append(
            float(text_loss.detach().cpu())
        )
        evidence_losses.append(
            float(evidence_loss.detach().cpu())
        )
        verify_losses.append(
            float(verify_loss.detach().cpu())
        )

        del text_loss
        del evidence_loss
        del verify_loss

    mean_text = float(
        np.mean(text_losses)
    )
    mean_evidence = float(
        np.mean(evidence_losses)
    )
    mean_verify = float(
        np.mean(verify_losses)
    )

    total = (
        (1.0 - alpha)
        * 0.5
        * (
            mean_text
            + mean_evidence
        )
        + alpha
        * mean_verify
    )

    set_training_mode(model)

    return {
        "eval_text_loss": mean_text,
        "eval_evidence_loss": mean_evidence,
        "eval_verify_loss": mean_verify,
        "eval_total_loss": total,
    }


def main() -> None:
    args = parse_args()

    if args.per_device_train_batch_size != 1:
        raise ValueError(
            "This T4-safe trainer currently requires "
            "--per-device-train-batch-size 1."
        )

    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError(
            f"alpha must be in [0, 1], got {args.alpha}"
        )

    if args.max_num_patches < 1:
        raise ValueError(
            "max_num_patches must be at least 1."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    model_path = Path(args.model_path)
    text_train_path = Path(args.text_train)
    pair_train_path = Path(args.pair_train)
    output_dir = Path(args.output_dir)

    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(
            f"Missing model config: {model_path}/config.json"
        )

    if not text_train_path.is_file():
        raise FileNotFoundError(
            f"Missing text training data: {text_train_path}"
        )

    if not pair_train_path.is_file():
        raise FileNotFoundError(
            f"Missing pair training data: {pair_train_path}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    complete_file = (
        output_dir
        / "training_complete.json"
    )

    if (
        args.resume.strip().lower() == "auto"
        and complete_file.is_file()
    ):
        completion = json.loads(
            complete_file.read_text(
                encoding="utf-8"
            )
        )

        completed_step = int(
            completion.get(
                "optimizer_step",
                0,
            )
        )

        if completed_step >= args.max_updates:
            log(
                "[ALREADY COMPLETE] "
                f"optimizer_step={completed_step}"
            )
            return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    log("[LOAD DATA] text")
    text_rows = read_jsonl(
        text_train_path
    )

    log("[LOAD DATA] pairs")
    original_pair_rows = read_jsonl(
        pair_train_path
    )

    pair_rows = deduplicate_pairs(
        original_pair_rows
    )

    log(
        "[PAIR DEDUP] "
        f"before={len(original_pair_rows)} "
        f"after={len(pair_rows)}"
    )

    audit_training_data(
        text_rows=text_rows,
        pair_rows=pair_rows,
        target_lang_code=args.target_lang_code,
        target_lang_name=args.target_lang_name,
        audit_all_images=args.audit_all_images,
    )

    eval_text_rows = deterministic_subset(
        rows=text_rows,
        size=min(
            args.eval_size,
            len(text_rows),
        ),
        seed=args.seed + 101,
    )

    eval_pair_rows = deterministic_subset(
        rows=pair_rows,
        size=min(
            args.eval_size,
            len(pair_rows),
        ),
        seed=args.seed + 202,
    )

    configuration = {
        "model_path": str(model_path),
        "text_train": str(text_train_path),
        "pair_train": str(pair_train_path),
        "output_dir": str(output_dir),
        "target_lang_code": args.target_lang_code,
        "target_lang_name": args.target_lang_name,
        "text_rows": len(text_rows),
        "pair_rows_before_dedup": len(
            original_pair_rows
        ),
        "pair_rows_after_dedup": len(pair_rows),
        "max_updates": args.max_updates,
        "per_device_train_batch_size": (
            args.per_device_train_batch_size
        ),
        "gradient_accumulation_steps": (
            args.gradient_accumulation_steps
        ),
        "effective_batch_size": (
            args.per_device_train_batch_size
            * args.gradient_accumulation_steps
        ),
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "max_grad_norm": args.max_grad_norm,
        "alpha": args.alpha,
        "text_weight": (
            (1.0 - args.alpha) * 0.5
        ),
        "evidence_weight": (
            (1.0 - args.alpha) * 0.5
        ),
        "verify_weight": args.alpha,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "max_length": args.max_length,
        "image_size": args.image_size,
        "max_num_patches": args.max_num_patches,
        "eval_size": args.eval_size,
        "eval_every": args.eval_every,
        "save_every": args.save_every,
        "log_every": args.log_every,
        "seed": args.seed,
        "physical_cuda_visible_devices": (
            os.environ.get(
                "CUDA_VISIBLE_DEVICES",
                "",
            )
        ),
        "created_at": timestamp(),
    }

    write_json(
        output_dir / "training_config.json",
        configuration,
    )

    resume_checkpoint = (
        resolve_resume_checkpoint(
            output_dir=output_dir,
            resume_value=args.resume,
        )
    )

    log("=" * 100)
    log("[INTERNVL3-8B MULTILINGUAL FULL VCVT]")
    log(f"[LANG] {args.target_lang_code}/{args.target_lang_name}")
    log(f"[MODEL] {model_path}")
    log(f"[TEXT] {text_train_path}")
    log(f"[PAIR] {pair_train_path}")
    log(f"[OUTPUT] {output_dir}")
    log(
        "[LOSS] "
        f"{configuration['text_weight']:.3f} L_text + "
        f"{configuration['evidence_weight']:.3f} L_evidence + "
        f"{configuration['verify_weight']:.3f} L_verify"
    )
    log(
        "[BATCH] "
        f"{args.per_device_train_batch_size} x "
        f"{args.gradient_accumulation_steps} = "
        f"{configuration['effective_batch_size']}"
    )
    log(f"[LR] {args.learning_rate}")
    log(f"[MAX UPDATES] {args.max_updates}")
    log(f"[RESUME] {resume_checkpoint}")
    log("=" * 100)

    log("[LOAD TOKENIZER]")

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        trust_remote_code=True,
        local_files_only=True,
        use_fast=False,
    )

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    log("[LOAD INTERNVL3-8B IN 4-BIT]")

    model = AutoModel.from_pretrained(
        str(model_path),
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
        quantization_config=quantization_config,
        device_map={"": 0},
        dtype=torch.float16,
        use_flash_attn=False,
    )

    device = torch.device("cuda:0")

    context_token_id = (
        tokenizer.convert_tokens_to_ids(
            IMG_CONTEXT_TOKEN
        )
    )

    if (
        not isinstance(context_token_id, int)
        or context_token_id < 0
        or context_token_id
        == tokenizer.unk_token_id
    ):
        raise RuntimeError(
            f"Tokenizer does not contain {IMG_CONTEXT_TOKEN}."
        )

    model.img_context_token_id = (
        context_token_id
    )

    if not hasattr(model, "num_image_token"):
        raise RuntimeError(
            "InternVL model does not expose num_image_token."
        )

    log(
        "[IMAGE TOKENS] "
        f"num_image_token={model.num_image_token}, "
        f"max_num_patches={args.max_num_patches}"
    )

    for parameter in model.parameters():
        parameter.requires_grad = False

    model.language_model = (
        prepare_model_for_kbit_training(
            model.language_model,
            use_gradient_checkpointing=True,
        )
    )

    try:
        model.language_model.config.use_cache = False
    except Exception:
        pass

    try:
        model.config.use_cache = False
    except Exception:
        pass

    if resume_checkpoint is not None:
        log(
            "[LOAD TRAINABLE ADAPTER] "
            f"{resume_checkpoint}"
        )

        model.language_model = (
            PeftModel.from_pretrained(
                model.language_model,
                str(resume_checkpoint),
                is_trainable=True,
            )
        )

    else:
        lora_configuration = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )

        model.language_model = get_peft_model(
            model.language_model,
            lora_configuration,
        )

    try:
        model.language_model.enable_input_require_grads()
    except Exception:
        pass

    for parameter in model.vision_model.parameters():
        parameter.requires_grad = False

    for parameter in model.mlp1.parameters():
        parameter.requires_grad = False

    trainable_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]

    invalid_trainable_names = [
        name
        for name, _ in trainable_parameters
        if (
            not name.startswith("language_model.")
            or "lora_" not in name
        )
    ]

    if invalid_trainable_names:
        raise RuntimeError(
            "Unexpected trainable parameters outside "
            "language_model LoRA:\n"
            + "\n".join(
                invalid_trainable_names[:50]
            )
        )

    if any(
        parameter.requires_grad
        for parameter in model.vision_model.parameters()
    ):
        raise RuntimeError(
            "vision_model is not fully frozen."
        )

    if any(
        parameter.requires_grad
        for parameter in model.mlp1.parameters()
    ):
        raise RuntimeError(
            "mlp1 is not fully frozen."
        )

    number_trainable = sum(
        parameter.numel()
        for _, parameter in trainable_parameters
    )

    number_total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    log(
        "[TRAINABLE PARAMETERS] "
        f"{number_trainable:,} / {number_total:,} "
        f"({100.0 * number_trainable / number_total:.4f}%)"
    )

    log(
        "[TRAINABLE TENSORS] "
        f"{len(trainable_parameters)}"
    )

    model.to(device)
    set_training_mode(model)

    optimizer = AdamW(
        [
            parameter
            for _, parameter in trainable_parameters
        ],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    scheduler = build_scheduler(
        optimizer=optimizer,
        max_updates=args.max_updates,
        warmup_steps=args.warmup_steps,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=True,
        init_scale=128.0,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=2000,
    )

    optimizer_step = 0
    train_generator = random.Random(
        args.seed + 303
    )

    if resume_checkpoint is not None:
        state_path = (
            resume_checkpoint
            / "training_state.pt"
        )

        if not state_path.is_file():
            raise FileNotFoundError(
                f"Missing resume state: {state_path}"
            )

        log(f"[LOAD TRAINING STATE] {state_path}")

        training_state = torch.load(
            state_path,
            map_location="cpu",
            weights_only=False,
        )

        optimizer.load_state_dict(
            training_state["optimizer"]
        )
        scheduler.load_state_dict(
            training_state["scheduler"]
        )
        scaler.load_state_dict(
            training_state["scaler"]
        )

        optimizer_step = int(
            training_state["optimizer_step"]
        )

        train_generator.setstate(
            training_state[
                "train_generator_state"
            ]
        )

        if "python_random_state" in training_state:
            random.setstate(
                training_state[
                    "python_random_state"
                ]
            )

        if "numpy_random_state" in training_state:
            np.random.set_state(
                training_state[
                    "numpy_random_state"
                ]
            )

        if "torch_random_state" in training_state:
            torch.set_rng_state(
                training_state[
                    "torch_random_state"
                ]
            )

        if (
            torch.cuda.is_available()
            and training_state.get(
                "cuda_random_state"
            )
            is not None
        ):
            torch.cuda.set_rng_state_all(
                training_state[
                    "cuda_random_state"
                ]
            )

        log(
            f"[RESUMED] optimizer_step={optimizer_step}"
        )

    metrics_path = (
        output_dir
        / "training_metrics.jsonl"
    )

    text_weight = (
        (1.0 - args.alpha) * 0.5
    )
    evidence_weight = (
        (1.0 - args.alpha) * 0.5
    )
    verify_weight = args.alpha

    optimizer.zero_grad(set_to_none=True)

    start_time = time.time()
    last_saved_step = 0
    consecutive_overflows = 0

    while optimizer_step < args.max_updates:
        accumulated_text = 0.0
        accumulated_evidence = 0.0
        accumulated_verify = 0.0

        micro_start = time.time()

        for _ in range(
            args.gradient_accumulation_steps
        ):
            text_row = text_rows[
                train_generator.randrange(
                    len(text_rows)
                )
            ]

            pair_row = pair_rows[
                train_generator.randrange(
                    len(pair_rows)
                )
            ]

            text_prompt, text_target = (
                build_text_prompt(
                    row=text_row,
                    target_lang_name=(
                        args.target_lang_name
                    ),
                )
            )

            evidence_prompt, evidence_target = (
                build_evidence_prompt(
                    row=pair_row,
                    target_lang_name=(
                        args.target_lang_name
                    ),
                )
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):
                text_loss = compute_language_loss(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=text_prompt,
                    target=text_target,
                    max_length=args.max_length,
                    device=device,
                )

            scaled_text_loss = (
                text_weight
                * text_loss
                / args.gradient_accumulation_steps
            )

            scaler.scale(
                scaled_text_loss
            ).backward()

            accumulated_text += float(
                text_loss.detach().cpu()
            )

            del text_loss
            del scaled_text_loss

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):
                evidence_loss = compute_language_loss(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=evidence_prompt,
                    target=evidence_target,
                    max_length=args.max_length,
                    device=device,
                )

            scaled_evidence_loss = (
                evidence_weight
                * evidence_loss
                / args.gradient_accumulation_steps
            )

            scaler.scale(
                scaled_evidence_loss
            ).backward()

            accumulated_evidence += float(
                evidence_loss.detach().cpu()
            )

            del evidence_loss
            del scaled_evidence_loss

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):
                verify_loss = compute_verify_loss(
                    model=model,
                    tokenizer=tokenizer,
                    row=pair_row,
                    max_length=args.max_length,
                    image_size=args.image_size,
                    max_num_patches=(
                        args.max_num_patches
                    ),
                    seed=args.seed,
                    device=device,
                )

            scaled_verify_loss = (
                verify_weight
                * verify_loss
                / args.gradient_accumulation_steps
            )

            scaler.scale(
                scaled_verify_loss
            ).backward()

            accumulated_verify += float(
                verify_loss.detach().cpu()
            )

            del verify_loss
            del scaled_verify_loss

        scaler.unscale_(optimizer)

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            [
                parameter
                for _, parameter in trainable_parameters
            ],
            max_norm=args.max_grad_norm,
        )

        gradient_norm_value = float(
            gradient_norm.detach().float().cpu().item()
            if isinstance(
                gradient_norm,
                torch.Tensor,
            )
            else gradient_norm
        )

        if not math.isfinite(gradient_norm_value):
            raise FloatingPointError(
                "Non-finite gradient norm detected before "
                f"optimizer step: {gradient_norm_value}"
            )

        previous_scale = scaler.get_scale()

        scaler.step(optimizer)
        scaler.update()

        current_scale = scaler.get_scale()

        optimizer.zero_grad(set_to_none=True)

        update_was_skipped = (
            current_scale < previous_scale
        )

        if update_was_skipped:
            consecutive_overflows += 1

            log(
                "[FP16 OVERFLOW] "
                "Optimizer update skipped; "
                f"consecutive={consecutive_overflows}/8."
            )

            if consecutive_overflows >= 8:
                raise FloatingPointError(
                    "Eight consecutive FP16 optimizer overflows. "
                    "Training is terminated to prevent an infinite loop."
                )

            continue

        consecutive_overflows = 0

        scheduler.step()
        optimizer_step += 1

        mean_text = (
            accumulated_text
            / args.gradient_accumulation_steps
        )
        mean_evidence = (
            accumulated_evidence
            / args.gradient_accumulation_steps
        )
        mean_verify = (
            accumulated_verify
            / args.gradient_accumulation_steps
        )

        total_loss = (
            text_weight * mean_text
            + evidence_weight * mean_evidence
            + verify_weight * mean_verify
        )

        elapsed = time.time() - start_time
        update_seconds = (
            time.time() - micro_start
        )

        learning_rate = float(
            optimizer.param_groups[0]["lr"]
        )

        peak_memory_gb = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        metric_row = {
            "optimizer_step": optimizer_step,
            "text_loss": mean_text,
            "evidence_loss": mean_evidence,
            "verify_loss": mean_verify,
            "total_loss": total_loss,
            "learning_rate": learning_rate,
            "gradient_norm": gradient_norm_value,
            "fp16_scale": float(current_scale),
            "update_seconds": update_seconds,
            "elapsed_seconds": elapsed,
            "peak_memory_gb": peak_memory_gb,
            "timestamp": timestamp(),
        }

        append_jsonl(
            metrics_path,
            metric_row,
        )

        if (
            optimizer_step == 1
            or optimizer_step
            % args.log_every
            == 0
            or optimizer_step
            == args.max_updates
        ):
            log(
                "[TRAIN] "
                f"step={optimizer_step}/{args.max_updates} "
                f"total={total_loss:.6f} "
                f"text={mean_text:.6f} "
                f"evidence={mean_evidence:.6f} "
                f"verify={mean_verify:.6f} "
                f"lr={learning_rate:.8g} "
                f"grad={metric_row['gradient_norm']:.4f} "
                f"peak_mem={peak_memory_gb:.3f}GB "
                f"update_sec={update_seconds:.2f}"
            )

        if (
            args.eval_every > 0
            and (
                optimizer_step
                % args.eval_every
                == 0
                or optimizer_step
                == args.max_updates
            )
        ):
            log(
                "[EVAL START] "
                f"step={optimizer_step}, "
                f"examples={len(eval_text_rows)}"
            )

            evaluation = evaluate_losses(
                model=model,
                tokenizer=tokenizer,
                text_rows=eval_text_rows,
                pair_rows=eval_pair_rows,
                target_lang_name=(
                    args.target_lang_name
                ),
                alpha=args.alpha,
                max_length=args.max_length,
                image_size=args.image_size,
                max_num_patches=(
                    args.max_num_patches
                ),
                seed=args.seed,
                device=device,
            )

            evaluation_row = {
                "optimizer_step": optimizer_step,
                **evaluation,
                "timestamp": timestamp(),
            }

            append_jsonl(
                output_dir
                / "evaluation_metrics.jsonl",
                evaluation_row,
            )

            log(
                "[EVAL DONE] "
                + " ".join(
                    f"{key}={value:.6f}"
                    for key, value
                    in evaluation.items()
                )
            )

            torch.cuda.empty_cache()

        if (
            args.save_every > 0
            and (
                optimizer_step
                % args.save_every
                == 0
                or optimizer_step
                == args.max_updates
            )
        ):
            save_checkpoint(
                model=model,
                tokenizer=tokenizer,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                output_dir=output_dir,
                optimizer_step=optimizer_step,
                train_generator=train_generator,
                configuration=configuration,
            )

            last_saved_step = optimizer_step

    if last_saved_step != optimizer_step:
        save_checkpoint(
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            output_dir=output_dir,
            optimizer_step=optimizer_step,
            train_generator=train_generator,
            configuration=configuration,
        )

    final_dir = output_dir / "final"

    if final_dir.exists():
        shutil.rmtree(final_dir)

    model.language_model.save_pretrained(
        final_dir,
        safe_serialization=True,
    )

    tokenizer.save_pretrained(final_dir)

    model.language_model.save_pretrained(
        output_dir,
        safe_serialization=True,
    )

    tokenizer.save_pretrained(output_dir)

    completion = {
        "status": "complete",
        "optimizer_step": optimizer_step,
        "max_updates": args.max_updates,
        "completed_at": timestamp(),
        "elapsed_seconds": time.time() - start_time,
        "final_adapter": str(final_dir),
        "root_adapter": str(output_dir),
        "checkpoint": str(
            output_dir
            / f"checkpoint-{optimizer_step}"
        ),
        **configuration,
    }

    write_json(
        complete_file,
        completion,
    )

    log("=" * 100)
    log("[TRAINING COMPLETE]")
    log(f"[STEP] {optimizer_step}")
    log(f"[ROOT ADAPTER] {output_dir}")
    log(f"[FINAL ADAPTER] {final_dir}")
    log(
        "[CHECKPOINT] "
        f"{output_dir}/checkpoint-{optimizer_step}"
    )
    log("=" * 100)


if __name__ == "__main__":
    main()
