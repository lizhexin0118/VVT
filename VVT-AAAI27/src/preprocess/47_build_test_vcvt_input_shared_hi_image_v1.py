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


def image_name(path):
    path = norm(path)
    return Path(path).name if path else ""


def canonical_image_name(path):
    name = image_name(path)

    return re.sub(
        r"^m3ambigcaps_(?:hi|tr|cs|de|fr|lv)_test_",
        "",
        name,
    )


def claim_text(item):
    if isinstance(item, str):
        return norm(item)

    if not isinstance(item, dict):
        return ""

    return norm(
        item.get("text")
        or item.get("claim")
        or item.get("phrase")
        or item.get("text_span")
        or item.get("query")
        or ""
    )


def claim_type(item):
    if not isinstance(item, dict):
        return "visual"

    return norm(
        item.get("type")
        or item.get("claim_type")
        or item.get("category")
        or "visual"
    )


def clean_claims(raw, max_claims):
    output = []
    seen = set()

    for item in raw if isinstance(raw, list) else []:
        text = claim_text(item)

        if not text:
            continue

        typ = claim_type(item)
        key = (typ.lower(), text.lower())

        if key in seen:
            continue

        seen.add(key)
        output.append({
            "type": typ,
            "text": text,
        })

        if max_claims > 0 and len(output) >= max_claims:
            break

    return output


def read_jsonl(path):
    rows = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    return rows


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--hi-test-manifest", required=True)
    parser.add_argument("--stanza-claims", required=True)
    parser.add_argument("--target-test-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-lang-name", required=True)
    parser.add_argument("--max-claims", type=int, default=5)

    args = parser.parse_args()

    hi_manifest_path = Path(args.hi_test_manifest)
    claims_path = Path(args.stanza_claims)
    target_manifest_path = Path(args.target_test_manifest)
    output_path = Path(args.output)

    errors_path = output_path.with_suffix(
        output_path.suffix + ".alignment_errors.jsonl"
    )
    summary_path = output_path.with_suffix(
        output_path.suffix + ".alignment_summary.json"
    )

    for path in [hi_manifest_path, claims_path, target_manifest_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")

    # ---------------------------------------------------------
    # 1. HI test：英文 source -> 可读取的共享图像
    # ---------------------------------------------------------
    hi_by_source = defaultdict(list)

    for line_idx, row in enumerate(read_jsonl(hi_manifest_path), start=1):
        sid = get_id(row, f"hi_row_{line_idx:06d}")
        src = get_src(row)
        img = get_img(row)

        if not src:
            continue

        hi_by_source[src].append({
            "sample_id": sid,
            "src": src,
            "image_path": img,
        })

    # ---------------------------------------------------------
    # 2. Stanza claims：英文 source -> claims
    # ---------------------------------------------------------
    claims_by_source = defaultdict(list)

    for row in read_jsonl(claims_path):
        src = get_src(row)

        if not src:
            continue

        claims = clean_claims(
            row.get("visual_claims")
            or row.get("claims")
            or [],
            args.max_claims,
        )

        if claims:
            claims_by_source[src].extend(claims)

    for src in list(claims_by_source.keys()):
        claims_by_source[src] = clean_claims(
            claims_by_source[src],
            args.max_claims,
        )

    # ---------------------------------------------------------
    # 3. Target test：目标参考译文 + HI 共享图像 + claims
    # ---------------------------------------------------------
    stats = Counter()
    errors = []
    outputs = []

    for row_idx, target_row in enumerate(
        read_jsonl(target_manifest_path),
        start=1,
    ):
        stats["target_rows_seen"] += 1

        target_sid = get_id(target_row, f"target_row_{row_idx:06d}")
        src = get_src(target_row)
        ref = get_ref(target_row)
        target_img = get_img(target_row)

        if not src or not ref:
            stats["skip_missing_source_or_ref"] += 1
            errors.append({
                "sample_id": target_sid,
                "reason": "missing_source_or_ref",
            })
            continue

        hi_candidates = hi_by_source.get(src, [])
        chosen_hi = None
        image_alignment_method = ""

        if len(hi_candidates) == 1:
            chosen_hi = hi_candidates[0]
            image_alignment_method = "unique_source"
            stats["matched_hi_unique_source"] += 1

        elif len(hi_candidates) > 1:
            target_canon = canonical_image_name(target_img)

            matches = [
                item for item in hi_candidates
                if canonical_image_name(item["image_path"]) == target_canon
            ]

            if len(matches) == 1:
                chosen_hi = matches[0]
                image_alignment_method = "source_plus_canonical_image"
                stats["matched_hi_source_plus_image"] += 1

        if chosen_hi is None:
            stats["skip_no_hi_image_match"] += 1
            errors.append({
                "sample_id": target_sid,
                "reason": "no_hi_image_match",
                "src_text": src,
                "target_image_path": target_img,
                "hi_candidate_count": len(hi_candidates),
            })
            continue

        shared_image = chosen_hi["image_path"]

        if not shared_image or not os.path.isfile(shared_image):
            stats["skip_shared_hi_image_missing"] += 1
            errors.append({
                "sample_id": target_sid,
                "reason": "shared_hi_image_missing",
                "shared_hi_image_path": shared_image,
            })
            continue

        claims = claims_by_source.get(src, [])
        claim_mode = (
            "has_visual_claim"
            if claims
            else "no_visual_claim"
        )

        outputs.append({
            "sample_id": target_sid,
            "base_sample_id": target_sid,
            "view_id": (
                f"{target_sid}::base_vcvt_pipeline::{claim_mode}"
            ),
            "view_type": "base_vcvt_pipeline_verified_evidence",
            "eval_task": "base_qwen3vl4b_vcvt_pipeline_official_test",
            "claim_mode": claim_mode,
            "num_claims": len(claims),
            "claims": claims,
            "src_text": src,
            "target_text": ref,
            "ref_text": ref,
            "image_path": shared_image,
            "target_lang_name": args.target_lang_name,
            "image_source": "hi_test_shared_backbone",
            "hi_image_sample_id": chosen_hi["sample_id"],
            "image_alignment_method": image_alignment_method,
        })

        stats["output_rows"] += 1
        stats[f"claim_mode::{claim_mode}"] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(errors_path, "w", encoding="utf-8") as f:
        for err in errors[:1000]:
            f.write(json.dumps(err, ensure_ascii=False) + "\n")

    if stats["output_rows"] != stats["target_rows_seen"]:
        raise RuntimeError(
            f"Build incomplete: output_rows={stats['output_rows']} / "
            f"target_rows_seen={stats['target_rows_seen']}. "
            f"See {errors_path}"
        )

    with open(output_path, "w", encoding="utf-8") as f:
        for row in outputs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "hi_test_manifest": str(hi_manifest_path),
        "stanza_claims": str(claims_path),
        "target_test_manifest": str(target_manifest_path),
        "output": str(output_path),
        "target_lang_name": args.target_lang_name,
        "image_policy": (
            "always use existing shared HI test image path"
        ),
        "claim_policy": (
            "reuse English Stanza claims by source sentence"
        ),
        "stats": dict(stats),
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
