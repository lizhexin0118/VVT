#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

SRC_KEYS = [
    "src_text", "source", "source_text", "src",
    "en", "en_text", "english", "caption", "input",
]

ID_KEYS = [
    "sample_id", "base_sample_id", "id",
    "uid", "example_id", "image_id",
    "row_index_nonempty",
]

IMG_KEYS = [
    "reused_backbone_image_path",
    "image_path", "image", "img_path", "img",
    "image_file", "image_name", "filename",
]

REF_KEYS = [
    "ref_text", "target_text", "reference",
    "target", "translation", "tgt_text", "tgt",
]


def norm(x):
    return re.sub(r"\s+", " ", str(x or "").strip())


def first(row, keys):
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return value
    return ""


def get_src(row):
    return norm(first(row, SRC_KEYS))


def get_id(row, fallback=""):
    return norm(first(row, ID_KEYS)) or fallback


def get_img(row):
    return norm(first(row, IMG_KEYS))


def get_ref(row):
    return norm(first(row, REF_KEYS))


def claim_text(c):
    if isinstance(c, str):
        return norm(c)

    if not isinstance(c, dict):
        return ""

    return norm(
        c.get("text")
        or c.get("claim")
        or c.get("phrase")
        or c.get("text_span")
        or c.get("query")
        or ""
    )


def claim_type(c):
    if not isinstance(c, dict):
        return "visual"

    return norm(
        c.get("type")
        or c.get("claim_type")
        or c.get("category")
        or "visual"
    )


def clean_claims(raw_claims, max_claims):
    out = []
    seen = set()

    for claim in raw_claims if isinstance(raw_claims, list) else []:
        text = claim_text(claim)

        if not text:
            continue

        typ = claim_type(claim)
        key = (typ.lower(), text.lower())

        if key in seen:
            continue

        seen.add(key)
        out.append({
            "type": typ,
            "text": text,
        })

        if max_claims and len(out) >= max_claims:
            break

    return out


def image_name(path):
    return Path(norm(path)).name if norm(path) else ""


def canonical_image_name(path):
    name = image_name(path)

    return re.sub(
        r"^m3ambigcaps_(?:hi|tr|cs|de|fr|lv)_test_",
        "",
        name,
    )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--stanza-claims", required=True)
    ap.add_argument("--target-manifest", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--target-lang-name", required=True)
    ap.add_argument("--max-claims", type=int, default=5)
    ap.add_argument("--check-image-exists", action="store_true")

    args = ap.parse_args()

    claim_path = Path(args.stanza_claims)
    manifest_path = Path(args.target_manifest)
    output_path = Path(args.output)

    errors_path = output_path.with_suffix(
        output_path.suffix + ".alignment_errors.jsonl"
    )

    summary_path = output_path.with_suffix(
        output_path.suffix + ".alignment_summary.json"
    )

    if not claim_path.is_file():
        raise FileNotFoundError(f"Missing Stanza claims: {claim_path}")

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing target manifest: {manifest_path}")

    claims_by_src = defaultdict(list)
    claims_by_src_img = defaultdict(list)

    claim_rows = 0

    with open(claim_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            row = json.loads(line)
            claim_rows += 1

            src = get_src(row)

            claims = clean_claims(
                row.get("visual_claims")
                or row.get("claims")
                or [],
                args.max_claims,
            )

            if not src or not claims:
                continue

            image_path = get_img(row)

            claims_by_src[src].extend(claims)

            if image_path:
                claims_by_src_img[
                    (src, image_name(image_path))
                ].extend(claims)

                claims_by_src_img[
                    (src, canonical_image_name(image_path))
                ].extend(claims)

    def dedup_claim_map(mapping):
        out = {}

        for key, claims in mapping.items():
            out[key] = clean_claims(claims, args.max_claims)

        return out

    claims_by_src = dedup_claim_map(claims_by_src)
    claims_by_src_img = dedup_claim_map(claims_by_src_img)

    manifest_by_src = defaultdict(list)
    manifest_rows = []

    with open(manifest_path, "r", encoding="utf-8") as f:
        for index, line in enumerate(f, start=1):
            if not line.strip():
                continue

            row = json.loads(line)

            sid = get_id(row, f"row_{index:06d}")
            src = get_src(row)
            ref = get_ref(row)
            image_path = get_img(row)

            rec = {
                "index": index,
                "raw": row,
                "sample_id": sid,
                "src": src,
                "ref": ref,
                "image_path": image_path,
            }

            manifest_rows.append(rec)

            if src:
                manifest_by_src[src].append(rec)

    stats = Counter()
    errors = []
    rows_out = []

    for rec in manifest_rows:
        stats["target_rows_seen"] += 1

        sid = rec["sample_id"]
        src = rec["src"]
        ref = rec["ref"]
        image_path = rec["image_path"]

        if not src or not ref:
            stats["skip_missing_source_or_ref"] += 1

            errors.append({
                "sample_id": sid,
                "reason": "missing_source_or_ref",
            })

            continue

        if args.check_image_exists and (
            not image_path or not os.path.isfile(image_path)
        ):
            stats["skip_missing_image"] += 1

            errors.append({
                "sample_id": sid,
                "reason": "missing_image",
                "image_path": image_path,
            })

            continue

        same_source_rows = manifest_by_src[src]

        if len(same_source_rows) == 1:
            claims = claims_by_src.get(src, [])
            alignment_method = "unique_source"
            stats["matched_unique_source"] += 1
        else:
            exact_claims = claims_by_src_img.get(
                (src, image_name(image_path)),
                [],
            )

            canonical_claims = claims_by_src_img.get(
                (src, canonical_image_name(image_path)),
                [],
            )

            claims = exact_claims or canonical_claims
            alignment_method = "source_plus_image"
            stats["matched_source_plus_image"] += 1

        claim_mode = (
            "has_visual_claim"
            if claims
            else "no_visual_claim"
        )

        output_image_path = image_path if claims else None

        rows_out.append({
            "sample_id": sid,
            "view_id": (
                f"{sid}::base_vcvt_pipeline::{claim_mode}"
            ),
            "view_type": "base_vcvt_pipeline_verified_evidence",
            "eval_task": "base_qwen3vl4b_vcvt_pipeline_official_test",
            "claim_mode": claim_mode,
            "num_claims": len(claims),
            "claims": claims,
            "src_text": src,
            "target_text": ref,
            "ref_text": ref,
            "image_path": output_image_path,
            "target_lang_name": args.target_lang_name,
            "claim_alignment_method": alignment_method,
        })

        stats["output_rows"] += 1
        stats[f"claim_mode::{claim_mode}"] += 1

    if stats["output_rows"] != stats["target_rows_seen"]:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(errors_path, "w", encoding="utf-8") as f:
            for err in errors[:500]:
                f.write(
                    json.dumps(err, ensure_ascii=False) + "\n"
                )

        raise RuntimeError(
            f"Build incomplete: output_rows={stats['output_rows']} / "
            f"target_rows_seen={stats['target_rows_seen']}. "
            f"See {errors_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for row in rows_out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "stanza_claims": str(claim_path),
        "target_manifest": str(manifest_path),
        "output": str(output_path),
        "target_lang_name": args.target_lang_name,
        "claim_rows": claim_rows,
        "alignment_policy": (
            "unique source; duplicated source uses source+image filename"
        ),
        "no_claim_policy": "source-only fallback",
        "stats": dict(stats),
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
