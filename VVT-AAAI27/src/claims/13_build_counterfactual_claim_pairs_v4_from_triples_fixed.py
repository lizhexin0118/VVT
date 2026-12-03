#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
13_build_counterfactual_claim_pairs_v4_from_triples_fixed.py

Fix for current vcct_triples_v1.jsonl structure:
- supported_claims use field "text_span" rather than "text"/"claim".
- source/target/image may be nested under views.positive / views.text / views.wrong.
- builds counterfactual claim pairs for SAVER-MT CF-rank training.

Output:
  pairs.full.jsonl
  dev_dummy_200.jsonl
  cf_pairs_summary_v4.json
  skipped_examples_v4.jsonl
"""

import argparse
import json
import random
import re
from pathlib import Path
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple


def norm(x: Any) -> str:
    return " ".join(str(x or "").strip().split())


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    with open(path, "w", encoding="utf-8") as w:
        for r in rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")


def first_nonempty(*xs):
    for x in xs:
        if isinstance(x, str) and x.strip():
            return x.strip()
        if x not in (None, "", [], {}):
            return x
    return None


def parse_source_from_prompt(prompt: str) -> str:
    if not prompt:
        return ""
    # Common format:
    # Translate ...
    # Source:
    # xxx
    #
    # Verified visual evidence:
    m = re.search(r"Source:\s*(.*?)\n\s*\n", prompt, flags=re.I | re.S)
    if m:
        return norm(m.group(1))
    m = re.search(r"Source:\s*(.*?)(?:Verified visual evidence:|Instruction:|$)", prompt, flags=re.I | re.S)
    if m:
        return norm(m.group(1))
    return ""


def recursive_find(obj: Any, keys: List[str]) -> Optional[Any]:
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and obj[k] not in (None, "", [], {}):
                return obj[k]
        for v in obj.values():
            got = recursive_find(v, keys)
            if got not in (None, "", [], {}):
                return got
    elif isinstance(obj, list):
        for v in obj:
            got = recursive_find(v, keys)
            if got not in (None, "", [], {}):
                return got
    return None


def choose_view(row: Dict[str, Any]) -> Dict[str, Any]:
    views = row.get("views")
    if isinstance(views, dict):
        for k in ["positive", "pos", "correct", "text", "zero", "wrong"]:
            if isinstance(views.get(k), dict):
                return views[k]
    if isinstance(views, list) and views:
        for v in views:
            if isinstance(v, dict) and "positive" in str(v.get("view_type", "")).lower():
                return v
        for v in views:
            if isinstance(v, dict):
                return v
    return row


def get_base_fields(row: Dict[str, Any]) -> Dict[str, str]:
    v = choose_view(row)
    prompt = first_nonempty(row.get("prompt"), v.get("prompt"), recursive_find(row, ["prompt"])) or ""

    src = first_nonempty(
        row.get("src_text"), row.get("source_text"), row.get("source"),
        v.get("src_text"), v.get("source_text"), v.get("source"),
    )
    if not src:
        src = parse_source_from_prompt(str(prompt))

    tgt = first_nonempty(
        row.get("target_text"), row.get("ref_text"), row.get("target"), row.get("translation"),
        v.get("target_text"), v.get("ref_text"), v.get("target"), v.get("translation"),
        recursive_find(row, ["target_text", "ref_text", "target", "translation"]),
    )

    img = first_nonempty(
        row.get("image_path"), row.get("crop_image_path"), row.get("boxed_image_path"),
        v.get("image_path"), v.get("crop_image_path"), v.get("boxed_image_path"),
        recursive_find(row, ["image_path", "crop_image_path", "boxed_image_path"]),
    )

    sid = first_nonempty(row.get("sample_id"), v.get("sample_id"), row.get("id"), v.get("id"))
    if not sid:
        sid = f"row_{abs(hash(norm(src))) % 10**12}"

    return {
        "sample_id": str(sid),
        "src_text": norm(src),
        "target_text": norm(tgt),
        "image_path": str(img or ""),
    }


def claim_type(c: Dict[str, Any]) -> str:
    return str(first_nonempty(c.get("type"), c.get("claim_type"), c.get("category"), c.get("tag")) or "").lower().strip()


def claim_label(c: Dict[str, Any]) -> str:
    s = str(first_nonempty(c.get("label"), c.get("status"), c.get("verification"), c.get("verdict"), c.get("answer")) or "").upper().strip()
    if "NOT" in s and "SUPPORT" in s:
        return "NOT_SUPPORTED"
    if "UNCERTAIN" in s or "UNSURE" in s:
        return "UNCERTAIN"
    if "SUPPORT" in s or s in {"YES", "TRUE"}:
        return "SUPPORTED"
    return s


def claim_text(c: Dict[str, Any]) -> str:
    # Important: current file uses "text_span".
    s = first_nonempty(
        c.get("text_span"),
        c.get("span_text"),
        c.get("source_span"),
        c.get("claim_text"),
        c.get("claim"),
        c.get("text"),
        c.get("span"),
        c.get("phrase"),
        c.get("visual_query"),
        c.get("query"),
    )
    s = norm(s)
    # Do not use full visual query if a shorter span exists. If only query exists, strip it.
    s = re.sub(r"^is\s+(there\s+)?(a|an)?\s*visible\s+", "", s, flags=re.I).strip(" ?")
    s = re.sub(r"\s+visible\s+in\s+the\s+image\??$", "", s, flags=re.I).strip(" ?")
    return s


def get_supported_claims(row: Dict[str, Any], allowed: set, min_conf: float) -> List[Dict[str, Any]]:
    raw_claims = []
    if isinstance(row.get("supported_claims"), list):
        raw_claims.extend([c for c in row["supported_claims"] if isinstance(c, dict)])

    # fallback: nested supported_claims
    if not raw_claims:
        got = recursive_find(row, ["supported_claims"])
        if isinstance(got, list):
            raw_claims.extend([c for c in got if isinstance(c, dict)])

    out = []
    seen = set()
    for c in raw_claims:
        typ = claim_type(c)
        lab = claim_label(c)
        txt = claim_text(c)
        try:
            conf = float(c.get("confidence", c.get("score", c.get("prob", 1.0))))
        except Exception:
            conf = 1.0

        if typ not in allowed:
            continue
        if lab and lab != "SUPPORTED":
            continue
        if conf < min_conf:
            continue
        if not txt:
            continue

        key = (typ, txt.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "type": typ,
            "text": txt,
            "label": "SUPPORTED",
            "confidence": conf,
            "claim_id": c.get("claim_id", ""),
            "visual_query": c.get("visual_query", ""),
        })
    return out


COLOR_MAP = {
    "white": "black", "black": "white", "red": "blue", "blue": "red",
    "green": "yellow", "yellow": "green", "brown": "white", "gray": "black",
    "grey": "black", "orange": "blue", "pink": "blue", "purple": "yellow",
    "gold": "silver", "silver": "gold",
}

ACTION_MAP = {
    "smiling": "not smiling", "running": "standing", "walking": "standing",
    "standing": "sitting", "sitting": "standing", "holding": "not holding",
    "wearing": "not wearing", "riding": "standing beside", "playing": "not playing",
    "jumping": "standing", "posing": "not posing", "looking": "not looking",
    "eating": "not eating", "drinking": "not drinking", "sleeping": "awake",
    "celebrating": "not celebrating", "dancing": "not dancing", "surfing": "standing",
    "skateboarding": "standing", "skiing": "standing", "swimming": "standing",
}

REL_MAP = {
    r"\bon\b": "beside",
    r"\bunder\b": "on",
    r"\babove\b": "below",
    r"\bbelow\b": "above",
    r"\bbeside\b": "on",
    r"\bnext to\b": "far from",
    r"\bin front of\b": "behind",
    r"\bbehind\b": "in front of",
    r"\bwith\b": "without",
    r"\bnear\b": "far from",
    r"\binside\b": "outside",
    r"\boutside\b": "inside",
}


def pluralize(noun: str) -> str:
    noun = noun.strip()
    if not noun:
        return noun
    if noun.endswith("y") and len(noun) > 1 and noun[-2].lower() not in "aeiou":
        return noun[:-1] + "ies"
    if noun.endswith(("s", "x", "ch", "sh")):
        return noun + "es"
    return noun + "s"


def make_cf(typ: str, txt: str) -> Optional[Tuple[str, str]]:
    typ = typ.lower()
    txt = norm(txt)
    if not txt:
        return None

    if typ == "quantity":
        m = re.search(r"\b(one|1|a|an)\s+([A-Za-z][A-Za-z\-]*)\b", txt, flags=re.I)
        if m:
            noun = m.group(2)
            cf = re.sub(r"\b(one|1|a|an)\s+" + re.escape(noun) + r"\b", "two " + pluralize(noun), txt, count=1, flags=re.I)
            return norm(cf), "quantity_one_to_two"
        m = re.search(r"\b(two|2)\s+([A-Za-z][A-Za-z\-]*)\b", txt, flags=re.I)
        if m:
            noun = m.group(2)
            singular = noun[:-1] if noun.endswith("s") else noun
            cf = re.sub(r"\b(two|2)\s+" + re.escape(noun) + r"\b", "one " + singular, txt, count=1, flags=re.I)
            return norm(cf), "quantity_two_to_one"
        return "two " + txt, "quantity_prefix_two"

    if typ == "color":
        for a, b in COLOR_MAP.items():
            if re.search(r"\b" + re.escape(a) + r"\b", txt, flags=re.I):
                cf = re.sub(r"\b" + re.escape(a) + r"\b", b, txt, count=1, flags=re.I)
                if cf.lower() != txt.lower():
                    return norm(cf), "color_swap"
        return None

    if typ == "action":
        for a, b in ACTION_MAP.items():
            if re.search(r"\b" + re.escape(a) + r"\b", txt, flags=re.I):
                cf = re.sub(r"\b" + re.escape(a) + r"\b", b, txt, count=1, flags=re.I)
                if cf.lower() != txt.lower():
                    return norm(cf), "action_swap"
        # If action phrase is short, use negation as fallback.
        if len(txt.split()) <= 5:
            return "not " + txt, "action_negate"
        return None

    if typ == "relation":
        for pattern, repl in REL_MAP.items():
            if re.search(pattern, txt, flags=re.I):
                cf = re.sub(pattern, repl, txt, count=1, flags=re.I)
                if cf.lower() != txt.lower():
                    return norm(cf), "relation_swap"
        return None

    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triples", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-confidence", type=float, default=0.70)
    ap.add_argument("--types", default="color,quantity,action,relation")
    ap.add_argument("--max-pairs-per-sample", type=int, default=2)
    ap.add_argument("--max-evidence", type=int, default=5)
    ap.add_argument("--dummy-dev-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-missing-image", action="store_true")
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    allowed = {x.strip().lower() for x in args.types.split(",") if x.strip()}
    pairs = []
    skipped = []
    stats = Counter()
    pair_types = Counter()
    cf_methods = Counter()

    for idx, row in enumerate(read_jsonl(args.triples)):
        if args.max_rows and idx >= args.max_rows:
            break
        stats["seen_triples_rows"] += 1

        base = get_base_fields(row)
        if not base["src_text"] or not base["target_text"] or (not base["image_path"] and not args.allow_missing_image):
            stats["missing_src_tgt_or_image"] += 1
            if len(skipped) < 300:
                skipped.append({
                    "reason": "missing_src_tgt_or_image",
                    "idx": idx,
                    "keys": list(row.keys()),
                    "base": base,
                    "views_keys": list(row.get("views", {}).keys()) if isinstance(row.get("views"), dict) else None,
                    "row_preview": str(row)[:1500],
                })
            continue

        claims = get_supported_claims(row, allowed, args.min_confidence)
        if not claims:
            stats["no_supported_allowed_claims"] += 1
            if len(skipped) < 300:
                skipped.append({
                    "reason": "no_supported_allowed_claims",
                    "idx": idx,
                    "keys": list(row.keys()),
                    "base": base,
                    "supported_claims_preview": row.get("supported_claims", [])[:5] if isinstance(row.get("supported_claims"), list) else None,
                    "row_preview": str(row)[:1500],
                })
            continue

        type_priority = {"quantity": 0, "color": 1, "relation": 2, "action": 3}
        claims.sort(key=lambda c: type_priority.get(c["type"], 99))
        evidence_claims = claims[: args.max_evidence]
        evidence_text = "\n".join([f"- ({c['type']}) {c['text']}" for c in evidence_claims])

        made = 0
        for c in claims:
            cf = make_cf(c["type"], c["text"])
            if not cf:
                stats["cannot_make_cf"] += 1
                continue
            cf_text, method = cf
            if not cf_text or cf_text.lower() == c["text"].lower():
                stats["bad_cf"] += 1
                continue

            out = {
                "sample_id": f"{base['sample_id']}::cf{made}",
                "base_sample_id": base["sample_id"],
                "src_text": base["src_text"],
                "target_text": base["target_text"],
                "image_path": base["image_path"],
                "positive_claim": {
                    "type": c["type"],
                    "text": c["text"],
                    "label": "SUPPORTED",
                    "confidence": c["confidence"],
                },
                "counterfactual_claim": {
                    "type": c["type"],
                    "text": cf_text,
                    "label": "NOT_SUPPORTED",
                    "method": method,
                },
                "evidence_text": evidence_text,
                "supported_claims": evidence_claims,
            }
            pairs.append(out)
            pair_types[c["type"]] += 1
            cf_methods[method] += 1
            made += 1
            if made >= args.max_pairs_per_sample:
                break

        if made:
            stats["samples_with_pairs"] += 1
        else:
            stats["no_cf_pair_made"] += 1
            if len(skipped) < 300:
                skipped.append({
                    "reason": "no_cf_pair_made",
                    "idx": idx,
                    "base": base,
                    "claims": claims[:10],
                })

    random.shuffle(pairs)
    dev = pairs[:min(args.dummy_dev_size, len(pairs))]

    pairs_path = out_dir / "pairs.full.jsonl"
    dev_path = out_dir / "dev_dummy_200.jsonl"
    skipped_path = out_dir / "skipped_examples_v4.jsonl"
    summary_path = out_dir / "cf_pairs_summary_v4.json"

    write_jsonl(str(pairs_path), pairs)
    write_jsonl(str(dev_path), dev)
    write_jsonl(str(skipped_path), skipped)

    summary = {
        "triples": args.triples,
        "out_dir": str(out_dir),
        "min_confidence": args.min_confidence,
        "allowed_types": sorted(allowed),
        "max_pairs_per_sample": args.max_pairs_per_sample,
        "stats": dict(stats),
        "pair_type_counts": dict(pair_types),
        "cf_method_counts": dict(cf_methods),
        "pairs": len(pairs),
        "dev_dummy": len(dev),
        "pairs_path": str(pairs_path),
        "dummy_dev_path": str(dev_path),
        "skipped_examples_path": str(skipped_path),
    }
    with open(summary_path, "w", encoding="utf-8") as w:
        json.dump(summary, w, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
