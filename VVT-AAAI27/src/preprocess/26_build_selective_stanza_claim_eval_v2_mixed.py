#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
26_build_selective_stanza_claim_eval_v2_mixed.py

Correct selective dev input:
- no_visual_claim: Source only -> translation, view_type=text_preservation_no_image, no image.
- has_visual_claim: Source + Image + Stanza claims -> translation, view_type=positive_correct_image_supported_claims, with image.

This fixes the previous issue: all rows were forced to use image input.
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
    return norm(first(row, ["target_text", "ref_text", "reference", "target", "translation", "hi", "tr"]))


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
    out = []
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

    for key in ["entity", "entities", "color", "colors", "quantity", "quantities", "relation", "relations", "action", "actions"]:
        v = row.get(key)
        if isinstance(v, list):
            typ = key.rstrip("s")
            for c in v:
                t = claim_text(c)
                if t:
                    out.append({"type": typ, "text": t})

    if any(k in row for k in ["claim", "query", "text_span"]):
        t = claim_text(row)
        if t:
            out.append({"type": claim_type(row), "text": t})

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

    def dedup(mp):
        out = {}
        for k, claims in mp.items():
            seen = set()
            clean = []
            for c in claims:
                kk = (str(c.get("type", "")).lower(), str(c.get("text", "")).lower())
                if kk in seen:
                    continue
                seen.add(kk)
                clean.append(c)
            out[k] = clean
        return out

    return dedup(by_id), dedup(by_src), n


def text_only_prompt(src, target_lang_name):
    return (
        f"Translate the English sentence into {target_lang_name}.\n\n"
        f"Source:\n{src}\n\n"
        "Instruction:\n"
        "Translate based only on the source sentence. "
        "Do not add information that is not stated in the source sentence. "
        f"Produce only the {target_lang_name} translation."
    )


def claim_image_prompt(src, claims, max_claims, target_lang_name):
    lines = []
    for i, c in enumerate(claims[:max_claims], 1):
        lines.append(f"{i}. ({c.get('type', 'visual')}) {c.get('text', '')}")
    claim_block = "\n".join(lines)

    return (
        f"Translate the English sentence into {target_lang_name}.\n\n"
        f"Source:\n{src}\n\n"
        "Image:\nThe image is provided as visual context.\n\n"
        "Candidate visual-verifiable claims automatically extracted from the source sentence:\n"
        f"{claim_block}\n\n"
        "Instruction:\n"
        "Check the candidate visual claims against the image before using them. "
        "Use a claim only if it is visually supported and helps resolve translation ambiguity. "
        "Ignore unsupported or irrelevant claims. "
        "Do not add information that is not stated in the source sentence. "
        f"Produce only the {target_lang_name} translation."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--stanza-claims", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--target-lang-name", default="Hindi")
    ap.add_argument("--max-claims", type=int, default=5)
    ap.add_argument("--check-image-exists", action="store_true")
    ap.add_argument("--skip-missing-image-for-claim", action="store_true")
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

        claims = claims_by_id.get(sid) or claims_by_src.get(src) or []
        has_claim = len(claims) > 0

        if has_claim:
            if not img:
                stats["claim_missing_img"] += 1
                if args.skip_missing_image_for_claim:
                    continue
            if args.check_image_exists and img and (not os.path.exists(img)):
                stats["claim_nonexist_img"] += 1
                if args.skip_missing_image_for_claim:
                    continue

            claim_mode = "has_visual_claim"
            view_type = "positive_correct_image_supported_claims"
            image_path = img
            prompt = claim_image_prompt(src, claims, args.max_claims, args.target_lang_name)
            stats["has_visual_claim"] += 1
        else:
            claim_mode = "no_visual_claim"
            view_type = "text_preservation_no_image"
            image_path = None
            prompt = text_only_prompt(src, args.target_lang_name)
            stats["no_visual_claim"] += 1

        out_rows.append({
            "sample_id": sid,
            "view_id": f"{sid}::selective_claim_v2::{claim_mode}",
            "view_type": view_type,
            "eval_task": "selective_stanza_claim_v2_mixed",
            "claim_mode": claim_mode,
            "num_claims": len(claims),
            "claims": claims[:args.max_claims],
            "src_text": src,
            "target_text": tgt,
            "ref_text": tgt,
            "image_path": image_path,
            "prompt": prompt,
        })

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as w:
        for row in out_rows:
            w.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("manifest_rows =", len(manifest))
    print("stanza_claim_rows =", claim_rows)
    print("output_rows =", len(out_rows))
    for k, v in sorted(stats.items()):
        print(f"{k} = {v}")
    print("output =", args.output)
    if out_rows:
        print("first_claim_mode =", out_rows[0]["claim_mode"])
        print("first_view_type =", out_rows[0]["view_type"])
        print("first_image_path =", out_rows[0]["image_path"])


if __name__ == "__main__":
    main()
