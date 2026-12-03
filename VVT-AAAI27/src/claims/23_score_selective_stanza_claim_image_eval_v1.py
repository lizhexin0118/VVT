#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
23_score_selective_stanza_claim_image_eval_v1.py

Score selective stanza-claim image eval outputs.

Groups by:
  - all
  - claim_mode: has_visual_claim / no_visual_claim

This scorer is robust to predictions that contain prefixes like:
  TRANSLATION: ...
  VISUAL_DECISION: A
  TRANSLATION: ...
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


def strip_pred(x):
    s = str(x or "").strip()

    # If model outputs TRANSLATION: xxx, keep xxx.
    m = re.search(r"TRANSLATION\s*:\s*(.*)", s, flags=re.IGNORECASE | re.DOTALL)
    if m:
        s = m.group(1).strip()

    # Remove common prefixes.
    s = re.sub(r"^Hindi translation\s*:\s*", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"^Translation\s*:\s*", "", s, flags=re.IGNORECASE).strip()
    return norm(s)


def get_pred(row):
    for k in ["prediction", "pred", "output", "translation", "generated_text"]:
        v = row.get(k)
        if v is not None and str(v).strip():
            return strip_pred(v)
    return ""


def get_ref(row):
    for k in ["ref_text", "target_text", "reference", "target", "ref_translation"]:
        v = row.get(k)
        if v is not None and str(v).strip():
            # target_text here is plain translation for this eval.
            return norm(v)
    return ""


def score_group(rows):
    preds = [get_pred(r) for r in rows]
    refs = [get_ref(r) for r in rows]

    nonempty = sum(1 for p in preds if p)
    exact = sum(1 for p, r in zip(preds, refs) if p == r)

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
    ap.add_argument("--pred", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    rows = []
    with open(args.pred, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    groups = defaultdict(list)
    groups["all"] = rows
    for r in rows:
        groups[r.get("claim_mode", "unknown")].append(r)

    res = {
        "pred_path": args.pred,
        "total_rows": len(rows),
        "by_group": {k: score_group(v) for k, v in groups.items()},
    }

    with open(args.output, "w", encoding="utf-8") as w:
        json.dump(res, w, ensure_ascii=False, indent=2)

    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
