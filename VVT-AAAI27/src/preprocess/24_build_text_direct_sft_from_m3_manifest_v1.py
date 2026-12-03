#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
24_build_text_direct_sft_from_m3_manifest_v1.py

Build text-only Direct-SFT data from M3-AmbigCaps manifest.

For TR:
  Source English -> Turkish translation

Output:
  train.full.jsonl
  dev_dummy_200.jsonl

Fields:
  sample_id, view_id, view_type, src_text, target_text, ref_text, image_path=None, prompt
"""

import argparse
import json
from pathlib import Path


def norm(x):
    return " ".join(str(x or "").strip().split())


def first_nonempty(row, keys):
    for k in keys:
        v = row.get(k)
        if v is not None and str(v).strip():
            return v
    return ""


def build_prompt(src, target_lang_name):
    return (
        f"Translate the English sentence into {target_lang_name}.\n\n"
        f"Source:\n{src}\n\n"
        "Instruction:\n"
        "Translate based only on the source sentence. "
        "Do not add information that is not stated in the source sentence. "
        f"Produce only the {target_lang_name} translation."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--output-name", default="train.full.jsonl")
    ap.add_argument("--dev-name", default="dev_dummy_200.jsonl")
    ap.add_argument("--dev-size", type=int, default=200)
    ap.add_argument("--max-samples", type=int, default=0)

    ap.add_argument("--target-lang-name", default="Turkish")
    ap.add_argument("--src-field", default="")
    ap.add_argument("--target-field", default="")

    args = ap.parse_args()

    src_keys = [args.src_field] if args.src_field else []
    src_keys += ["src_text", "source", "source_text", "en", "caption", "input"]

    tgt_keys = [args.target_field] if args.target_field else []
    tgt_keys += ["target_text", "ref_text", "reference", "target", "translation", "tr", "turkish"]

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    out_path = str(Path(args.out_dir) / args.output_name)
    dev_path = str(Path(args.out_dir) / args.dev_name)

    rows = []
    total = 0
    kept = 0
    missing_src = 0
    missing_tgt = 0

    with open(args.manifest, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            total += 1
            if args.max_samples and total > args.max_samples:
                break

            src = norm(first_nonempty(raw, src_keys))
            tgt = norm(first_nonempty(raw, tgt_keys))

            if not src:
                missing_src += 1
                continue
            if not tgt:
                missing_tgt += 1
                continue

            sid = str(first_nonempty(raw, ["sample_id", "id", "uid"]) or f"m3_tr_train_{kept:06d}")

            row = {
                "sample_id": sid,
                "view_id": sid + "::text_direct_sft",
                "view_type": "text_preservation_no_image",
                "src_text": src,
                "target_text": tgt,
                "ref_text": tgt,
                "image_path": None,
                "prompt": build_prompt(src, args.target_lang_name),
            }
            rows.append(row)
            kept += 1

    with open(out_path, "w", encoding="utf-8") as w:
        for r in rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(dev_path, "w", encoding="utf-8") as w:
        for r in rows[: min(args.dev_size, len(rows))]:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("manifest =", args.manifest)
    print("out_path =", out_path)
    print("dev_path =", dev_path)
    print("total_seen =", total)
    print("kept =", kept)
    print("missing_src =", missing_src)
    print("missing_tgt =", missing_tgt)
    if rows:
        print("first_sample_id =", rows[0]["sample_id"])
        print("first_src =", rows[0]["src_text"][:120])
        print("first_tgt =", rows[0]["target_text"][:120])


if __name__ == "__main__":
    main()
