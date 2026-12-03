#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path


def clean(value):
    return " ".join(str(value or "").split())


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def pick(row, keys):
    for key in keys:
        value = row.get(key)
        if value is not None and clean(value):
            return clean(value)
    return ""


def get_claims(row):
    for key in (
        "visual_claims",
        "claims",
        "visual_claims_to_verify",
        "claims_to_verify",
    ):
        value = row.get(key)
        if isinstance(value, list):
            return value
    return []


def get_id(row):
    return pick(row, ("sample_id", "base_sample_id", "id"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--stanza-claims", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--error-output", required=True)
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    claim_path = Path(args.stanza_claims)
    output_path = Path(args.output)
    error_path = Path(args.error_output)

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    if not claim_path.is_file():
        raise FileNotFoundError(f"Missing Stanza claims: {claim_path}")

    claims_by_id = {}

    for row in read_jsonl(claim_path):
        sid = get_id(row)
        if sid:
            claims_by_id[sid] = row

    stats = {
        "manifest_rows_seen": 0,
        "written_rows": 0,
        "claim_rows_loaded": len(claims_by_id),
        "matched_claim_rows": 0,
        "missing_claim_rows": 0,
        "missing_source_or_target": 0,
        "missing_image": 0,
    }

    errors = []
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as fout:
        for idx, manifest_row in enumerate(read_jsonl(manifest_path), start=1):
            stats["manifest_rows_seen"] += 1

            sample_id = get_id(manifest_row)
            base_id = clean(manifest_row.get("base_sample_id")) or sample_id

            src = pick(
                manifest_row,
                ("src_text", "source_text", "source", "src"),
            )

            tgt = pick(
                manifest_row,
                ("target_text", "ref_text", "reference", "target", "tgt"),
            )

            image_path = pick(
                manifest_row,
                ("image_path", "image", "img_path"),
            )

            claim_row = (
                claims_by_id.get(sample_id)
                or claims_by_id.get(base_id)
            )

            if claim_row is None:
                stats["missing_claim_rows"] += 1
                claims = []
            else:
                stats["matched_claim_rows"] += 1
                claims = get_claims(claim_row)

            if not sample_id or not src or not tgt:
                stats["missing_source_or_target"] += 1
                errors.append({
                    "row_index": idx,
                    "reason": "missing_sample_id_source_or_target",
                    "sample_id": sample_id,
                    "src_text": src,
                    "target_text": tgt,
                })
                continue

            if not image_path or not Path(image_path).is_file():
                stats["missing_image"] += 1
                errors.append({
                    "row_index": idx,
                    "reason": "missing_image_path",
                    "sample_id": sample_id,
                    "image_path": image_path,
                })
                continue

            out = dict(manifest_row)

            out["sample_id"] = sample_id
            out["base_sample_id"] = base_id
            out["src_text"] = src
            out["target_text"] = tgt
            out["ref_text"] = tgt
            out["image_path"] = image_path

            out["target_language"] = "hi"
            out["target_lang_code"] = "hi"
            out["target_lang_name"] = "Hindi"

            # 双字段兼容 StableVision evaluator 的不同读取分支。
            out["visual_claims"] = claims
            out["claims"] = claims

            out["claim_input_source"] = "stanza_v5"
            out["claim_mode"] = (
                "has_visual_claim"
                if claims
                else "no_visual_claim"
            )

            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            stats["written_rows"] += 1

    with error_path.open("w", encoding="utf-8") as f:
        for row in errors:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("=" * 100)
    print("[M3-HI OFFICIAL TEST VCVT INPUT]")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"[OUTPUT] {output_path}")
    print(f"[ERRORS] {error_path}")
    print("=" * 100)

    if stats["written_rows"] != 1000:
        raise RuntimeError(
            f"Expected 1000 clean test rows, got {stats['written_rows']}"
        )


if __name__ == "__main__":
    main()
