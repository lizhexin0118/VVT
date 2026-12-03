#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compatibility adapter:

Stanza v5 output:
    visual_claims

Old high-value filter expects:
    visual_claims_to_verify

This script preserves every original field and only adds:
    visual_claims_to_verify
    num_claims_to_verify
    claim_adapter_version
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path


ALLOWED_TYPES = {"color", "quantity", "relation", "action", "entity"}


def norm(value):
    return re.sub(r"\s+", " ", str(value or "").strip())


def normalize_claim(claim):
    if not isinstance(claim, dict):
        return None

    claim_type = norm(claim.get("type", "entity")).lower()

    if claim_type not in ALLOWED_TYPES:
        return None

    text_span = norm(
        claim.get("text_span")
        or claim.get("text")
        or claim.get("span")
        or claim.get("claim")
    )

    if not text_span:
        return None

    out = dict(claim)
    out["type"] = claim_type
    out["text_span"] = text_span

    # Old verifier can use visual_query if it exists.
    # For Stanza-only claims, text_span is a valid fallback query.
    if not norm(out.get("visual_query")):
        out["visual_query"] = text_span

    return out


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", required=True)

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    summary_path = Path(args.summary_output)

    if not input_path.is_file():
        raise FileNotFoundError(f"Missing input: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    type_counts = Counter()

    with input_path.open("r", encoding="utf-8") as rf, \
         output_path.open("w", encoding="utf-8") as wf:

        for line_no, line in enumerate(rf, start=1):
            if not line.strip():
                continue

            stats["input_rows"] += 1
            row = json.loads(line)

            raw_claims = row.get("visual_claims") or []
            adapted_claims = []
            seen = set()

            for claim in raw_claims:
                normalized = normalize_claim(claim)

                if normalized is None:
                    stats["dropped_invalid_claims"] += 1
                    continue

                key = (
                    normalized["type"],
                    normalized["text_span"].casefold(),
                )

                if key in seen:
                    stats["dropped_duplicate_claims"] += 1
                    continue

                seen.add(key)
                adapted_claims.append(normalized)
                type_counts[normalized["type"]] += 1

            out = dict(row)
            out["visual_claims_to_verify"] = adapted_claims
            out["num_claims_to_verify"] = len(adapted_claims)
            out["claim_adapter_version"] = (
                "stanza_v5_to_old_highvalue_filter_v1"
            )

            wf.write(json.dumps(out, ensure_ascii=False) + "\n")

            stats["output_rows"] += 1
            stats["input_claims"] += len(raw_claims)
            stats["output_claims"] += len(adapted_claims)

            if adapted_claims:
                stats["rows_with_claims"] += 1
            else:
                stats["rows_without_claims"] += 1

    summary = {
        "input": str(input_path),
        "output": str(output_path),
        "adapter": "stanza_v5_to_old_highvalue_filter_v1",
        "stats": dict(stats),
        "claim_type_counts": dict(type_counts),
    }

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
