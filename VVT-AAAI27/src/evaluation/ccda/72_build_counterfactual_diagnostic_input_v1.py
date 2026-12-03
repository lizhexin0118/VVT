#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build fixed, position-balanced counterfactual claim diagnostics."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path


def norm(x):
    return " ".join(str(x or "").split())


def claim_text(c):
    if isinstance(c, str):
        return norm(c)
    if not isinstance(c, dict):
        return ""
    return norm(c.get("text") or c.get("text_span") or c.get("claim") or c.get("phrase"))


def claim_type(c):
    if not isinstance(c, dict):
        return "visual"
    return norm(c.get("type") or c.get("claim_type") or "visual")


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def valid(row):
    sid = norm(row.get("sample_id"))
    src = norm(row.get("src_text") or row.get("source_text") or row.get("source"))
    image = norm(row.get("image_path") or row.get("image"))
    pos = row.get("positive_claim") or {}
    neg = row.get("counterfactual_claim") or {}
    construction = row.get("construction") or {}
    return (
        sid and src and image and Path(image).is_file()
        and claim_text(pos) and claim_text(neg)
        and str(pos.get("label") or "SUPPORTED").upper() == "SUPPORTED"
        and str(neg.get("label") or "NOT_SUPPORTED").upper() == "NOT_SUPPORTED"
        and construction.get("negative_is_same_image", True) is True
        and construction.get("uses_wrong_image", False) is False
        and construction.get("uses_random_pool", False) is False
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--selected-output", required=True)
    ap.add_argument("--verification-input-output", required=True)
    ap.add_argument("--summary-output", required=True)
    ap.add_argument("--max-pairs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = list(read_jsonl(args.pairs))
    usable = [r for r in raw if valid(r)]
    usable.sort(key=lambda r: norm(r.get("sample_id")))
    rng = random.Random(args.seed)
    rng.shuffle(usable)
    selected = usable[:args.max_pairs] if args.max_pairs > 0 else usable

    in_rows = []
    tc = Counter()
    for row in selected:
        sid = norm(row["sample_id"])
        src = norm(row.get("src_text") or row.get("source_text") or row.get("source"))
        image = norm(row.get("image_path") or row.get("image"))
        pos = row.get("positive_claim") or {}
        neg = row.get("counterfactual_claim") or {}
        typ = claim_type(pos)
        tc[typ] += 1

        for orient, ordered in [
            ("pos_first", [("pos", pos), ("neg", neg)]),
            ("neg_first", [("neg", neg), ("pos", pos)]),
        ]:
            claims = [
                {
                    "claim_id": cid,
                    "type": claim_type(claim),
                    "text_span": claim_text(claim),
                    "visual_query": claim_text(claim),
                }
                for cid, claim in ordered
            ]
            in_rows.append({
                "sample_id": f"{sid}::diag::{orient}",
                "diagnostic_pair_id": sid,
                "diagnostic_orientation": orient,
                "src_text": src,
                "image_path": image,
                "visual_claims_to_verify": claims,
            })

    write_jsonl(args.selected_output, selected)
    write_jsonl(args.verification_input_output, in_rows)

    summary = {
        "source_pairs": args.pairs,
        "raw_pair_rows": len(raw),
        "valid_pair_rows": len(usable),
        "selected_pairs": len(selected),
        "verification_rows": len(in_rows),
        "seed": args.seed,
        "max_pairs": args.max_pairs,
        "claim_type_counts": dict(tc),
        "selected_output": args.selected_output,
        "verification_input_output": args.verification_input_output,
    }
    Path(args.summary_output).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not selected:
        raise RuntimeError("No valid held-out counterfactual pairs selected.")

if __name__ == "__main__":
    main()
