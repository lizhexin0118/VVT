#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
22_build_selective_stanza_claim_image_eval_v1.py

Build selective image+claim dev eval input.

User target:
  - Every dev sample still uses image input.
  - If Stanza extracts visual-verifiable claims/entities:
      Source + Image + candidate visual claims -> translation
  - If no visual-verifiable claims/entities:
      Source + Image -> direct translation
  - Split rows by claim_mode for scoring:
      claim_mode = has_visual_claim / no_visual_claim

Compatible with 07_generate_qwen3vl_vcct_predictions_v2_safe.py:
  view_type is set to positive_correct_image_supported_claims for all rows,
  so the old generator will actually load images.
"""

import argparse
import json
import os
from pathlib import Path
from collections import Counter


def norm(x):
    return " ".join(str(x or "").strip().split())


def first(row, keys):
    for k in keys:
        v = row.get(k)
        if v is not None and str(v).strip():
            return v
    return ""


def get_id(row, fallback):
    return str(first(row, ["sample_id", "id", "uid", "image_id"]) or fallback)


def get_src(row):
    return norm(first(row, ["src_text", "source", "source_text", "en", "caption", "input"]))


def get_tgt(row):
    return norm(first(row, ["target_text", "ref_text", "reference", "target", "translation", "hi"]))


def get_img(row):
    return str(first(row, ["image_path", "image", "img_path", "img", "image_file"]))


def claim_text(c):
    if isinstance(c, str):
        return norm(c)
    if not isinstance(c, dict):
        return ""
    return norm(c.get("text") or c.get("claim") or c.get("phrase") or c.get("text_span") or c.get("query") or "")


def claim_type(c):
    if isinstance(c, str):
        return "visual"
    if not isinstance(c, dict):
        return "visual"
    return norm(c.get("type") or c.get("claim_type") or c.get("category") or "visual")


def extract_claims_from_row(row):
    """
    Robustly extract claims from different versions of stanza outputs.
    Supports:
      claims / visual_claims / filtered_claims / candidate_claims
      type-specific keys: entity/color/quantity/relation/action
      verification_inputs-like rows
    """
    out = []

    # Common list fields.
    for key in ["claims", "visual_claims", "filtered_claims", "candidate_claims", "supported_claims"]:
        v = row.get(key)
        if isinstance(v, list):
            for c in v:
                t = claim_text(c)
                if t:
                    out.append({"type": claim_type(c), "text": t})
        elif isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, list):
                    for c in vv:
                        t = claim_text(c)
                        if t:
                            out.append({"type": claim_type(c) if isinstance(c, dict) else str(kk), "text": t})

    # Type-specific list fields.
    for key in ["entity", "entities", "color", "colors", "quantity", "quantities", "relation", "relations", "action", "actions"]:
        v = row.get(key)
        if isinstance(v, list):
            typ = key.rstrip("s")
            for c in v:
                t = claim_text(c)
                if t:
                    out.append({"type": typ, "text": t})

    # Single claim row.
    t = claim_text(row)
    typ = claim_type(row)
    if t and ("claim" in row or "query" in row or "text_span" in row):
        out.append({"type": typ, "text": t})

    # De-duplicate while preserving order.
    seen = set()
    clean = []
    for c in out:
        typ = norm(c.get("type") or "visual")
        txt = norm(c.get("text") or "")
        if not txt:
            continue
        key = (typ.lower(), txt.lower())
        if key in seen:
            continue
        seen.add(key)
        clean.append({"type": typ, "text": txt})
    return clean


def load_manifest(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            sid = get_id(r, f"row_{i:06d}")
            rows.append((sid, r))
    return rows


def load_claims(path):
    by_id = {}
    by_src = {}
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            sid = get_id(r, f"claim_{i:06d}")
            src = get_src(r)
            claims = extract_claims_from_row(r)

            if claims:
                by_id.setdefault(sid, []).extend(claims)
                if src:
                    by_src.setdefault(src, []).extend(claims)

    def dedup_map(mp):
        out = {}
        for k, claims in mp.items():
            seen = set()
            clean = []
            for c in claims:
                key = (str(c.get("type","")).lower(), str(c.get("text","")).lower())
                if key in seen:
                    continue
                seen.add(key)
                clean.append(c)
            out[k] = clean
        return out

    return dedup_map(by_id), dedup_map(by_src), n


def claim_prompt(src, claims, max_claims):
    claims = claims[:max_claims]
    lines = []
    for idx, c in enumerate(claims, 1):
        lines.append(f"{idx}. ({c.get('type','visual')}) {c.get('text','')}")
    claim_block = "\n".join(lines)

    return (
        "Translate the English sentence into Hindi.\n\n"
        f"Source:\n{src}\n\n"
        "Image:\nThe image is provided as visual context.\n\n"
        "Candidate visual-verifiable claims automatically extracted from the source sentence:\n"
        f"{claim_block}\n\n"
        "Instruction:\n"
        "Check the candidate visual claims against the image before using them. "
        "Use a claim only if it is visually supported and helps resolve translation ambiguity. "
        "Ignore claims that are unsupported or irrelevant. "
        "Do not add information that is not stated in the source sentence. "
        "Produce only the Hindi translation."
    )


def no_claim_prompt(src):
    return (
        "Translate the English sentence into Hindi.\n\n"
        f"Source:\n{src}\n\n"
        "Image:\nThe image is provided as visual context.\n\n"
        "No reliable visual-verifiable claim was extracted from the source sentence.\n\n"
        "Instruction:\n"
        "Translate mainly based on the source sentence. "
        "Use the image only as weak context if it is clearly helpful. "
        "Do not add information that is not stated in the source sentence. "
        "Produce only the Hindi translation."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--stanza-claims", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-claims", type=int, default=5)
    ap.add_argument("--check-image-exists", action="store_true")
    ap.add_argument("--skip-missing-image", action="store_true")
    args = ap.parse_args()

    manifest = load_manifest(args.manifest)
    claims_by_id, claims_by_src, claim_rows = load_claims(args.stanza_claims)

    out_rows = []
    stats = Counter()

    for i, (sid, r) in enumerate(manifest):
        src = get_src(r)
        tgt = get_tgt(r)
        img = get_img(r)

        if not src or not tgt:
            stats["skip_missing_src_or_tgt"] += 1
            continue
        if not img:
            stats["missing_img"] += 1
            if args.skip_missing_image:
                continue
        if args.check_image_exists and img and not os.path.exists(img):
            stats["nonexist_img"] += 1
            if args.skip_missing_image:
                continue

        claims = claims_by_id.get(sid) or claims_by_src.get(src) or []
        has_claim = len(claims) > 0
        claim_mode = "has_visual_claim" if has_claim else "no_visual_claim"

        if has_claim:
            prompt = claim_prompt(src, claims, args.max_claims)
            stats["has_visual_claim"] += 1
        else:
            prompt = no_claim_prompt(src)
            stats["no_visual_claim"] += 1

        out_rows.append({
            "sample_id": sid,
            "view_id": f"{sid}::selective_stanza_claim_image::{claim_mode}",
            # Important: keep this old view_type so existing generator loads images.
            "view_type": "positive_correct_image_supported_claims",
            "eval_task": "selective_stanza_claim_image",
            "claim_mode": claim_mode,
            "num_claims": len(claims),
            "claims": claims[:args.max_claims],
            "src_text": src,
            "target_text": tgt,
            "ref_text": tgt,
            "image_path": img,
            "prompt": prompt,
        })

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as w:
        for r in out_rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("manifest_rows =", len(manifest))
    print("stanza_claim_rows =", claim_rows)
    print("output_rows =", len(out_rows))
    for k, v in sorted(stats.items()):
        print(f"{k} = {v}")
    print("output =", args.output)
    if out_rows:
        print("first_claim_mode =", out_rows[0]["claim_mode"])
        print("first_num_claims =", out_rows[0]["num_claims"])
        print("first_view_type =", out_rows[0]["view_type"])
        print("first_image_path =", out_rows[0]["image_path"])


if __name__ == "__main__":
    main()
