#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
27_score_selective_claim_eval_v2_with_input.py

Score selective claim mixed eval.

Use --input to recover claim_mode because the old generator may not preserve custom fields.
Groups:
  all / has_visual_claim / no_visual_claim
"""

import argparse
import json
import re
from collections import defaultdict

try:
    import sacrebleu
except Exception:
    sacrebleu = None


def norm(x):
    return " ".join(str(x or "").strip().split())


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def pred_text(row):
    for k in ["prediction", "pred", "output", "translation", "generated_text", "text"]:
        v = row.get(k)
        if v is not None and str(v).strip():
            s = str(v).strip()
            m = re.search(r"TRANSLATION\s*:\s*(.*)", s, flags=re.IGNORECASE | re.DOTALL)
            if m:
                s = m.group(1).strip()
            s = re.sub(r"^Hindi translation\s*:\s*", "", s, flags=re.IGNORECASE).strip()
            s = re.sub(r"^Turkish translation\s*:\s*", "", s, flags=re.IGNORECASE).strip()
            s = re.sub(r"^Translation\s*:\s*", "", s, flags=re.IGNORECASE).strip()
            return norm(s)
    return ""


def score(rows):
    preds = [r["pred"] for r in rows]
    refs = [r["ref"] for r in rows]
    exact = sum(1 for p, r in zip(preds, refs) if p == r)
    nonempty = sum(1 for p in preds if p)
    out = {
        "n": len(rows),
        "nonempty_pred": nonempty,
        "nonempty_rate": nonempty / max(1, len(rows)),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    inp = load_jsonl(args.input)
    pred = load_jsonl(args.pred)

    if len(inp) != len(pred):
        print(f"[WARN] input rows={len(inp)} pred rows={len(pred)}; align by order up to min length.")

    n = min(len(inp), len(pred))
    merged = []
    for i in range(n):
        ir = inp[i]
        pr = pred[i]
        merged.append({
            "claim_mode": ir.get("claim_mode", "unknown"),
            "view_type": ir.get("view_type", "unknown"),
            "pred": pred_text(pr),
            "ref": norm(ir.get("ref_text") or ir.get("target_text") or ""),
        })

    groups = defaultdict(list)
    groups["all"] = merged
    for r in merged:
        groups[r["claim_mode"]].append(r)

    result = {
        "input_path": args.input,
        "pred_path": args.pred,
        "total_rows": n,
        "by_group": {k: score(v) for k, v in groups.items()},
    }

    with open(args.output, "w", encoding="utf-8") as w:
        json.dump(result, w, ensure_ascii=False, indent=2)

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
