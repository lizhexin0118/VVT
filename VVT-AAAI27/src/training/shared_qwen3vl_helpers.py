"""Shared Qwen3-VL training helpers used by VVT and Image-Text-SFT.

The original training scripts expect a helper module exposing:
  - load_model_processor(args, adapter_path)
  - load_train_state(checkpoint, optimizer, scheduler)
  - nll_loss(model, processor, prompts, targets, image_paths, args, device)

The model-loading and checkpoint-resume routines are delegated to the
repository's matched Text-SFT trainer to keep model setup consistent.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
from PIL import Image


_TEXT_TRAINER_PATH = Path(__file__).with_name(
    "25_train_qwen3vl_lora_text_direct_sft_v1.py"
)
_TEXT_TRAINER_MODULE = None


def _text_trainer():
    global _TEXT_TRAINER_MODULE
    if _TEXT_TRAINER_MODULE is None:
        spec = importlib.util.spec_from_file_location(
            "vvt_text_sft_shared_loader", _TEXT_TRAINER_PATH
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load shared Text-SFT trainer: {_TEXT_TRAINER_PATH}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _TEXT_TRAINER_MODULE = module
    return _TEXT_TRAINER_MODULE


def load_model_processor(args, adapter_path: str = ""):
    """Load the base model/processor and attach or initialize the LoRA adapter."""
    return _text_trainer().load_model_processor(args, adapter_path)


def load_train_state(checkpoint, optimizer, scheduler):
    """Restore trainer state, optimizer state, and scheduler state."""
    return _text_trainer().load_train_state(checkpoint, optimizer, scheduler)


def _tokenizer(processor):
    tok = getattr(processor, "tokenizer", None) or processor
    if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token
    return tok


def _load_image(path: str, resize_long_edge: int) -> Optional[Image.Image]:
    if not path:
        return None
    try:
        with Image.open(path) as im:
            image = im.convert("RGB")
        if resize_long_edge and resize_long_edge > 0:
            width, height = image.size
            long_edge = max(width, height)
            if long_edge > resize_long_edge:
                scale = resize_long_edge / float(long_edge)
                new_size = (
                    max(1, int(width * scale)),
                    max(1, int(height * scale)),
                )
                resampling = getattr(Image, "Resampling", Image)
                image = image.resize(new_size, resampling.BICUBIC)
        return image
    except Exception as exc:
        raise RuntimeError(f"Unable to load training image '{path}': {exc}") from exc


def _chat_text(processor, prompt: str, has_image: bool) -> str:
    if hasattr(processor, "apply_chat_template"):
        if has_image:
            content = [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ]
        else:
            content = [{"type": "text", "text": prompt}]
        messages = [{"role": "user", "content": content}]
        try:
            return processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            pass
    return prompt + "\n"


def _to_device(batch, device):
    return {
        key: (value.to(device) if torch.is_tensor(value) else value)
        for key, value in batch.items()
    }


def _make_lm_batch(
    processor,
    prompts: Sequence[str],
    targets: Sequence[str],
    image_paths: Optional[Sequence[str]],
    args,
    device,
):
    if len(prompts) != len(targets):
        raise ValueError(
            f"prompts/targets length mismatch: {len(prompts)} != {len(targets)}"
        )
    if image_paths is not None and len(image_paths) != len(prompts):
        raise ValueError(
            f"prompts/image_paths length mismatch: {len(prompts)} != {len(image_paths)}"
        )

    tok = _tokenizer(processor)
    eos = getattr(tok, "eos_token", None) or ""
    use_images = image_paths is not None and any(str(path or "").strip() for path in image_paths)

    prompt_texts = []
    full_texts = []
    images = []

    if use_images:
        for prompt, target, image_path in zip(prompts, targets, image_paths):
            image = _load_image(str(image_path or ""), int(args.resize_long_edge))
            rendered_prompt = _chat_text(processor, str(prompt), has_image=True)
            prompt_texts.append(rendered_prompt)
            full_texts.append(rendered_prompt + str(target).strip() + eos)
            images.append(image)

        model_inputs = processor(
            text=full_texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=int(args.max_length),
            return_tensors="pt",
        )
        prompt_inputs = processor(
            text=prompt_texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=int(args.max_length),
            return_tensors="pt",
        )
    else:
        for prompt, target in zip(prompts, targets):
            rendered_prompt = _chat_text(processor, str(prompt), has_image=False)
            prompt_texts.append(rendered_prompt)
            full_texts.append(rendered_prompt + str(target).strip() + eos)

        model_inputs = processor(
            text=full_texts,
            padding=True,
            truncation=True,
            max_length=int(args.max_length),
            return_tensors="pt",
        )
        prompt_inputs = processor(
            text=prompt_texts,
            padding=True,
            truncation=True,
            max_length=int(args.max_length),
            return_tensors="pt",
        )

    labels = model_inputs["input_ids"].clone()
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is not None:
        labels[labels == pad_id] = -100

    prompt_lengths = prompt_inputs["attention_mask"].sum(dim=1).tolist()
    for index, prompt_length in enumerate(prompt_lengths):
        labels[index, : min(int(prompt_length), labels.shape[1])] = -100

    if (labels != -100).sum().item() == 0:
        return None

    model_inputs["labels"] = labels
    return _to_device(model_inputs, device)


def nll_loss(model, processor, prompts, targets, image_paths, args, device):
    """Compute target-token NLL for text-only or image-conditioned batches."""
    batch = _make_lm_batch(
        processor, prompts, targets, image_paths, args, device
    )
    if batch is None:
        return None
    return model(**batch).loss
