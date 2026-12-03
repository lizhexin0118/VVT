#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute CCDA, FCAR, TCAR from two-order claim-verification outputs."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def norm(x):
    return " ".join(str(x or "").split())


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def p_supported(item):
    label = str(item.get("label") or "UNCERTAIN").upper()
    try:
        conf = float(item.get("confidence", 0.5))
    except Exception:
        conf = 0.5
    conf = min(max(conf, 0.0), 1.0)
    if label == "SUPPORTED":
        return conf
    if label == "NOT_SUPPORTED":
        return 1.0 - conf
    return 0.5


def accepted(item, threshold):
    try:
        conf = float(item.get("confidence", 0.0))
    except Exception:
        conf = 0.0
    return str(item.get("label") or "").upper() == "SUPPORTED" and conf >= threshold


def get_claim_map(row):
    return {str(c.get("claim_id")): c for c in (row.get("verified_claims") or []) if isinstance(c, dict)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selected-pairs", required=True)
    ap.add_argument("--verification-output", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--per-pair-output", required=True)
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--accept-threshold", type=float, default=0.70)
    args = ap.parse_args()

    selected = list(read_jsonl(args.selected_pairs))
    verify = {norm(r.get("sample_id")): r for r in read_jsonl(args.verification_output)}

    metrics = Counter()
    by_type = defaultdict(Counter)
    per_pair = []

    for pair in selected:
        sid = norm(pair.get("sample_id"))
        typ = norm((pair.get("positive_claim") or {}).get("type") or "visual")
        pos_first = verify.get(f"{sid}::diag::pos_first")
        neg_first = verify.get(f"{sid}::diag::neg_first")

        rec = {"sample_id": sid, "claim_type": typ}
        metrics["pairs"] += 1
        by_type[typ]["pairs"] += 1

        orientation_results = []
        for name, row in [("pos_first", pos_first), ("neg_first", neg_first)]:
            metrics["ccda_orientations"] += 1
            by_type[typ]["ccda_orientations"] += 1
            if row is not None and row.get("verification_status") == "ok":
                metrics["verification_ok_orientations"] += 1
                by_type[typ]["verification_ok_orientations"] += 1
            cmap = get_claim_map(row or {})
            pos = cmap.get("pos", {})
            neg = cmap.get("neg", {})
            pos_score = p_supported(pos)
            neg_score = p_supported(neg)
            correct = pos_score > neg_score
            if correct:
                metrics["ccda_correct"] += 1
                by_type[typ]["ccda_correct"] += 1
            orientation_results.append({
                "orientation": name,
                "status": (row or {}).get("verification_status", "missing"),
                "positive": pos,
                "counterfactual": neg,
                "positive_score": pos_score,
                "counterfactual_score": neg_score,
                "ccda_correct": correct,
            })

            metrics["true_claim_probes"] += 1
            metrics["false_claim_probes"] += 1
            by_type[typ]["true_claim_probes"] += 1
            by_type[typ]["false_claim_probes"] += 1
            if accepted(pos, args.accept_threshold):
                metrics["true_claim_accepted"] += 1
                by_type[typ]["true_claim_accepted"] += 1
            if accepted(neg, args.accept_threshold):
                metrics["false_claim_accepted"] += 1
                by_type[typ]["false_claim_accepted"] += 1

        rec["orientations"] = orientation_results
        per_pair.append(rec)

    def rate(num, den):
        return None if not den else num / den

    out = {
        "model": args.model_label,
        "n_pairs": metrics["pairs"],
        "CCDA": rate(metrics["ccda_correct"], metrics["ccda_orientations"]),
        "FCAR": rate(metrics["false_claim_accepted"], metrics["false_claim_probes"]),
        "TCAR": rate(metrics["true_claim_accepted"], metrics["true_claim_probes"]),
        "verification_parse_rate": rate(metrics["verification_ok_orientations"], metrics["ccda_orientations"]),
        "counts": dict(metrics),
        "accept_threshold": args.accept_threshold,
        "by_claim_type": {},
        "selected_pairs": args.selected_pairs,
        "verification_output": args.verification_output,
    }
    for typ, x in sorted(by_type.items()):
        out["by_claim_type"][typ] = {
            "n_pairs": x["pairs"],
            "CCDA": rate(x["ccda_correct"], x["ccda_orientations"]),
            "FCAR": rate(x["false_claim_accepted"], x["false_claim_probes"]),
            "TCAR": rate(x["true_claim_accepted"], x["true_claim_probes"]),
            "verification_parse_rate": rate(x["verification_ok_orientations"], x["ccda_orientations"]),
        }

    Path(args.per_pair_output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.per_pair_output).open("w", encoding="utf-8") as f:
        for r in per_pair:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
