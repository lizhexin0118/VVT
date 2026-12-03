#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Align canonical Multi30K English-image claim pairs to a target-language
training manifest.

Canonical pair fields retained:
  - src_text
  - image / positive_claim / counterfactual_claim / supported_claims
  - visual evidence and same-image counterfactual construction

Fields replaced with target-language values:
  - sample_id / base_sample_id
  - image_path
  - target_text / ref_text / tgt / target / translation
  - target_target_text / pair_target_text
  - target_lang_name / target_lang_code / target_language

The original canonical French target remains only in:
  canonical_target_text
"""

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path


SRC_KEYS = [
    "src_text", "source", "source_text", "src",
    "en", "en_text", "english", "caption",
]

ID_KEYS = [
    "base_sample_id", "sample_id", "id",
    "uid", "example_id",
]

IMG_KEYS = [
    "image_path", "image", "img_path",
    "image_file", "image_name", "filename",
]

TGT_KEYS = [
    "target_text", "ref_text", "tgt", "tgt_text",
    "target", "reference", "translation",
    "translation_text",
]


def clean_text(value):
    return re.sub(r"\s+", " ", str(value or "").strip())


def pick(row, keys):
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return value
    return ""


def get_source(row):
    return clean_text(pick(row, SRC_KEYS))


def norm_source(value):
    return clean_text(value).casefold()


def get_id(row):
    return clean_text(pick(row, ID_KEYS))


def get_image(row):
    return clean_text(pick(row, IMG_KEYS))


def get_target(row):
    return clean_text(pick(row, TGT_KEYS))


def image_name(path):
    return Path(clean_text(path)).name


def image_stem(path):
    return Path(image_name(path)).stem.casefold()


def get_image_id(row):
    direct = clean_text(
        row.get("image_id")
        or row.get("img_id")
        or row.get("imageid")
    )

    if direct:
        return direct

    stem = image_stem(get_image(row))
    m = re.search(r"(\d+)$", stem)

    return m.group(1) if m else ""


def get_raw_index(row):
    direct = clean_text(
        row.get("raw_sample_index")
        or row.get("sample_index")
        or row.get("index")
    )

    if direct:
        return direct

    sample_id = get_id(row)
    m = re.search(r"_train_(\d+)_img", sample_id)

    return m.group(1) if m else ""


def make_target_sample_id(
    canonical_sample_id,
    canonical_base_id,
    target_base_id,
):
    canonical_sample_id = clean_text(canonical_sample_id)
    canonical_base_id = clean_text(canonical_base_id)
    target_base_id = clean_text(target_base_id)

    if canonical_sample_id.startswith(canonical_base_id):
        suffix = canonical_sample_id[len(canonical_base_id):]
        return target_base_id + suffix

    if "::" in canonical_sample_id:
        return target_base_id + "::" + canonical_sample_id.split("::", 1)[1]

    return target_base_id


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--canonical-pairs", required=True)
    parser.add_argument("--target-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target-lang-name", required=True)
    parser.add_argument("--target-lang-code", required=True)

    args = parser.parse_args()

    canonical_pairs = Path(args.canonical_pairs)
    target_manifest = Path(args.target_manifest)
    out_dir = Path(args.out_dir)

    if not canonical_pairs.is_file():
        raise FileNotFoundError(
            f"Canonical pair file not found: {canonical_pairs}"
        )

    if not target_manifest.is_file():
        raise FileNotFoundError(
            f"Target manifest not found: {target_manifest}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    out_pairs = out_dir / "pairs.full.jsonl"
    out_tmp = out_dir / "pairs.full.jsonl.tmp"
    out_errors = out_dir / "alignment_errors_preview.jsonl"
    out_summary = out_dir / "alignment_summary.json"

    target_by_source = defaultdict(list)
    manifest_rows = 0

    with target_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            row = json.loads(line)
            manifest_rows += 1

            source = get_source(row)
            target = get_target(row)

            if source and target:
                target_by_source[norm_source(source)].append(row)

    stats = Counter()
    errors = []

    with canonical_pairs.open("r", encoding="utf-8") as fin, \
         out_tmp.open("w", encoding="utf-8") as fout:

        for line_no, line in enumerate(fin, start=1):
            if not line.strip():
                continue

            canonical_row = json.loads(line)
            stats["canonical_pairs_seen"] += 1

            source = get_source(canonical_row)
            canonical_id = clean_text(
                canonical_row.get("sample_id", "")
            )
            canonical_base_id = get_id(canonical_row)
            canonical_image = get_image(canonical_row)

            candidates = target_by_source.get(norm_source(source), [])

            target_row = None
            alignment_method = None

            # 1. Source is unique in target training manifest.
            if len(candidates) == 1:
                target_row = candidates[0]
                alignment_method = "unique_source"

            # 2. Repeated English source: resolve by exact filename.
            elif len(candidates) > 1:
                canonical_name = image_name(canonical_image)

                exact_matches = [
                    row for row in candidates
                    if image_name(get_image(row)) == canonical_name
                ]

                if len(exact_matches) == 1:
                    target_row = exact_matches[0]
                    alignment_method = "source_plus_exact_image"

            # 3. Resolve repeated source by numeric image ID.
            if target_row is None and len(candidates) > 1:
                canonical_image_id = get_image_id(canonical_row)

                if canonical_image_id:
                    id_matches = [
                        row for row in candidates
                        if get_image_id(row) == canonical_image_id
                    ]

                    if len(id_matches) == 1:
                        target_row = id_matches[0]
                        alignment_method = "source_plus_image_id"

            # 4. Last safe fallback: source + raw train index.
            if target_row is None and len(candidates) > 1:
                canonical_index = get_raw_index(canonical_row)

                if canonical_index:
                    index_matches = [
                        row for row in candidates
                        if get_raw_index(row) == canonical_index
                    ]

                    if len(index_matches) == 1:
                        target_row = index_matches[0]
                        alignment_method = "source_plus_raw_index"

            if target_row is None:
                stats["skip_unresolved"] += 1

                if len(errors) < 200:
                    errors.append({
                        "line_no": line_no,
                        "reason": "unresolved_source_image_alignment",
                        "canonical_sample_id": canonical_id,
                        "canonical_base_sample_id": canonical_base_id,
                        "src_text": source,
                        "canonical_image_path": canonical_image,
                        "candidate_count": len(candidates),
                    })

                continue

            target_id = get_id(target_row)
            target_image = get_image(target_row)
            target_text = get_target(target_row)

            if not target_id or not target_image or not target_text:
                stats["skip_missing_target_fields"] += 1

                if len(errors) < 200:
                    errors.append({
                        "line_no": line_no,
                        "reason": "target_missing_id_image_or_text",
                        "canonical_sample_id": canonical_id,
                        "target_base_sample_id": target_id,
                        "target_image_path": target_image,
                        "target_text": target_text,
                    })

                continue

            out = dict(canonical_row)

            # Canonical FR information is retained only for audit.
            out["canonical_sample_id"] = canonical_id
            out["canonical_base_sample_id"] = canonical_base_id
            out["canonical_image_path"] = canonical_image
            out["canonical_target_text"] = clean_text(
                canonical_row.get("target_text")
                or canonical_row.get("ref_text")
                or ""
            )

            # Target-language identity and alignment trace.
            out["target_base_sample_id"] = target_id
            out["target_image_path"] = target_image
            out["target_target_text"] = target_text
            out["pair_target_text"] = target_text
            out["target_lang_name"] = args.target_lang_name
            out["target_lang_code"] = args.target_lang_code
            out["target_language"] = args.target_lang_code
            out["alignment_method"] = alignment_method

            # These are the actual fields read by training.
            out["sample_id"] = make_target_sample_id(
                canonical_id,
                canonical_base_id,
                target_id,
            )
            out["base_sample_id"] = target_id
            out["src_text"] = get_source(target_row)
            out["image_path"] = target_image

            # Critical target replacement.
            out["target_text"] = target_text
            out["ref_text"] = target_text
            out["tgt"] = target_text
            out["target"] = target_text
            out["translation"] = target_text

            # Keep image aliases synchronized where present.
            for key in (
                "image",
                "img_path",
                "image_file",
                "image_name",
                "filename",
            ):
                if key in out:
                    out[key] = target_image

            fout.write(
                json.dumps(out, ensure_ascii=False) + "\n"
            )

            stats["aligned_pairs"] += 1
            stats[f"alignment_method:{alignment_method}"] += 1

    write_jsonl(out_errors, errors)

    total = stats["canonical_pairs_seen"]
    aligned = stats["aligned_pairs"]

    if aligned != total:
        try:
            out_tmp.unlink()
        except FileNotFoundError:
            pass

        raise RuntimeError(
            f"Alignment incomplete: aligned={aligned} / total={total}. "
            f"See: {out_errors}"
        )

    os.replace(out_tmp, out_pairs)

    summary = {
        "canonical_pairs": str(canonical_pairs),
        "target_manifest": str(target_manifest),
        "out_pairs": str(out_pairs),
        "target_lang_name": args.target_lang_name,
        "target_lang_code": args.target_lang_code,
        "manifest_rows": manifest_rows,
        "target_unique_sources": len(target_by_source),
        "matching_policy": (
            "unique source; otherwise source plus exact image filename, "
            "numeric image ID, or raw train index"
        ),
        "stats": dict(stats),
    }

    out_summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n[DONE] {out_pairs}")


if __name__ == "__main__":
    main()
