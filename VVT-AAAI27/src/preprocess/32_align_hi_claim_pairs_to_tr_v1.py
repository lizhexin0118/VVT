#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
32_align_hi_claim_pairs_to_tr_v1.py

Reuse language-invariant English-image visual claim pairs built on M3-AmbigCaps En->Hi
for En->Tr training by strictly aligning them to the Turkish manifest.

What is reused:
  - positive_claim / counterfactual_claim / supported_claims / evidence_text
  These are English visual claims about the same source image and do not depend on
  the target language.

What is replaced from the Turkish manifest:
  - base_sample_id
  - sample_id
  - src_text (canonical Turkish-manifest English source)
  - target_text / ref_text (Turkish reference)
  - image_path (Turkish-manifest image path)

Safety policy (fail closed):
  1) Match by (sample_id + normalized English source + image signature), or
  2) Match by a unique (normalized English source + image signature).
  No source-only matching is used.

Outputs:
  pairs.full.jsonl
  dev_dummy_200.jsonl
  alignment_summary.json
  skipped_hi_pairs_preview.jsonl
"""

import argparse
import copy
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def norm(x: Any) -> str:
    return " ".join(str(x or "").strip().split())


def norm_key(x: Any) -> str:
    return norm(x).casefold()


def first_nonempty(row: Dict[str, Any], keys: Iterable[str]) -> Any:
    for k in keys:
        v = row.get(k)
        if v is not None and str(v).strip():
            return v
    return ""


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if line.strip():
                try:
                    yield line_no, json.loads(line)
                except Exception as e:
                    raise RuntimeError(f"Bad JSON at {path}:{line_no}: {e}") from e


def image_signature(row: Dict[str, Any]) -> str:
    # Explicit image IDs are strongest when present.
    explicit = first_nonempty(row, ["image_id", "img_id", "image_uid", "image_name"])
    if explicit:
        return "id:" + norm_key(explicit)

    path = first_nonempty(row, ["image_path", "image", "img_path", "img", "image_file"])
    if not path:
        return ""
    # Paths can differ across language directories. Use filename stem only.
    p = Path(str(path))
    stem = p.stem.strip().casefold()
    return "file:" + stem if stem else ""


def get_manifest_record(raw: Dict[str, Any], index: int) -> Dict[str, str]:
    sid = str(first_nonempty(raw, ["sample_id", "id", "uid", "instance_id"]) or f"tr_row_{index:09d}")
    src = norm(first_nonempty(raw, ["src_text", "source", "source_text", "en", "caption", "input"]))
    tgt = norm(first_nonempty(raw, ["target_text", "ref_text", "reference", "target", "translation", "tr", "turkish"]))
    img = str(first_nonempty(raw, ["image_path", "image", "img_path", "img", "image_file"]) or "")
    sig = image_signature(raw)
    return {
        "sample_id": sid,
        "src_text": src,
        "target_text": tgt,
        "image_path": img,
        "image_sig": sig,
    }


def get_hi_pair_record(pair: Dict[str, Any]) -> Dict[str, str]:
    base_sid = str(first_nonempty(pair, ["base_sample_id", "origin_sample_id", "source_sample_id"]) or "")
    pair_sid = str(first_nonempty(pair, ["sample_id", "id"]) or "")
    src = norm(first_nonempty(pair, ["src_text", "source", "source_text", "en", "caption", "input"]))
    img = str(first_nonempty(pair, ["image_path", "image", "img_path", "img", "image_file"]) or "")
    sig = image_signature(pair)
    return {
        "base_sample_id": base_sid,
        "pair_sample_id": pair_sid,
        "src_text": src,
        "image_path": img,
        "image_sig": sig,
    }


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hi-pairs", required=True, help="Hindi-derived English-image claim pairs.full.jsonl")
    ap.add_argument("--tr-manifest", required=True, help="M3 En->Tr train manifest JSONL")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-lang-name", default="Turkish")
    ap.add_argument("--dev-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-pairs", type=int, default=0, help="For smoke tests only; 0 means all.")
    ap.add_argument("--dry-run", action="store_true", help="Only print summary; write no aligned pairs.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Build strict Turkish-manifest indices.
    by_id: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    by_src_img: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    manifest_count = 0
    manifest_valid = 0
    manifest_bad = 0

    for idx, raw in read_jsonl(args.tr_manifest):
        manifest_count += 1
        rec = get_manifest_record(raw, idx)
        if not rec["src_text"] or not rec["target_text"] or not rec["image_path"] or not rec["image_sig"]:
            manifest_bad += 1
            continue
        manifest_valid += 1
        by_id[rec["sample_id"]].append(rec)
        by_src_img[(norm_key(rec["src_text"]), rec["image_sig"])].append(rec)

    aligned: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    stats = Counter()
    used_pair_ids = Counter()

    for row_no, pair in read_jsonl(args.hi_pairs):
        stats["hi_pairs_seen"] += 1
        if args.max_pairs and stats["hi_pairs_seen"] > args.max_pairs:
            break

        h = get_hi_pair_record(pair)
        if not h["base_sample_id"] or not h["src_text"] or not h["image_sig"]:
            stats["skip_missing_hi_alignment_key"] += 1
            if len(skipped) < 300:
                skipped.append({"reason": "missing_hi_alignment_key", "row_no": row_no, "record": h})
            continue

        target: Optional[Dict[str, str]] = None
        mode = ""

        # First: exact base sample id, source, and image signature. Fail closed if it is ambiguous.
        candidates = by_id.get(h["base_sample_id"], [])
        exact = [
            x for x in candidates
            if norm_key(x["src_text"]) == norm_key(h["src_text"]) and x["image_sig"] == h["image_sig"]
        ]
        if len(exact) == 1:
            target = exact[0]
            mode = "id+source+image"
        elif len(exact) > 1:
            stats["skip_ambiguous_id_source_image"] += 1
            if len(skipped) < 300:
                skipped.append({"reason": "ambiguous_id_source_image", "row_no": row_no, "record": h, "n": len(exact)})
            continue
        else:
            # Second: unique English-source + image pairing. This covers language-specific sample IDs.
            src_img = by_src_img.get((norm_key(h["src_text"]), h["image_sig"]), [])
            if len(src_img) == 1:
                target = src_img[0]
                mode = "source+image"
            elif len(src_img) > 1:
                stats["skip_ambiguous_source_image"] += 1
                if len(skipped) < 300:
                    skipped.append({"reason": "ambiguous_source_image", "row_no": row_no, "record": h, "n": len(src_img)})
                continue
            else:
                stats["skip_no_strict_tr_match"] += 1
                if len(skipped) < 300:
                    skipped.append({"reason": "no_strict_tr_match", "row_no": row_no, "record": h})
                continue

        item = copy.deepcopy(pair)
        old_pair_id = h["pair_sample_id"]
        old_base_id = h["base_sample_id"]

        suffix = ""
        if old_pair_id.startswith(old_base_id):
            suffix = old_pair_id[len(old_base_id):]
        if not suffix:
            suffix = f"::aligned_pair{row_no:09d}"

        new_pair_id = target["sample_id"] + suffix
        used_pair_ids[new_pair_id] += 1
        if used_pair_ids[new_pair_id] > 1:
            new_pair_id += f"::dup{used_pair_ids[new_pair_id] - 1}"

        item["sample_id"] = new_pair_id
        item["base_sample_id"] = target["sample_id"]
        item["src_text"] = target["src_text"]
        item["target_text"] = target["target_text"]
        item["ref_text"] = target["target_text"]
        item["image_path"] = target["image_path"]
        item["source_pair_sample_id"] = old_pair_id
        item["source_base_sample_id"] = old_base_id
        item["claim_alignment"] = {
            "version": "hi_to_tr_v1_strict",
            "source_claim_pairs": str(args.hi_pairs),
            "target_manifest": str(args.tr_manifest),
            "match_mode": mode,
            "english_source_exact": True,
            "image_signature_exact": True,
            "reused_visual_claims": True,
            "target_language": args.target_lang_name,
        }
        construction = item.get("construction")
        if not isinstance(construction, dict):
            construction = {}
        construction.update({
            "target_language": args.target_lang_name,
            "claim_annotation_reused_across_target_languages": True,
            "alignment_version": "hi_to_tr_v1_strict",
        })
        item["construction"] = construction

        aligned.append(item)
        stats["aligned_pairs"] += 1
        stats[f"match_{mode}"] += 1

    # Deterministic dummy dev, matching the old builder convention.
    shuffled = list(aligned)
    random.Random(args.seed).shuffle(shuffled)
    dev = shuffled[: min(args.dev_size, len(shuffled))]

    summary = {
        "hi_pairs": args.hi_pairs,
        "tr_manifest": args.tr_manifest,
        "out_dir": str(out_dir),
        "target_language": args.target_lang_name,
        "matching_policy": ["id+source+image", "unique_source+image"],
        "source_only_matching": False,
        "manifest_rows_seen": manifest_count,
        "manifest_valid_rows": manifest_valid,
        "manifest_skipped_missing_required_fields": manifest_bad,
        "stats": dict(stats),
        "aligned_pairs": len(aligned),
        "aligned_base_samples": len({x["base_sample_id"] for x in aligned}),
        "dummy_dev": len(dev),
        "dry_run": bool(args.dry_run),
    }

    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    pairs_path = out_dir / "pairs.full.jsonl"
    dev_path = out_dir / "dev_dummy_200.jsonl"
    summary_path = out_dir / "alignment_summary.json"
    skipped_path = out_dir / "skipped_hi_pairs_preview.jsonl"

    write_jsonl(pairs_path, aligned)
    write_jsonl(dev_path, dev)
    write_jsonl(skipped_path, skipped)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"pairs_path = {pairs_path}")
    print(f"dev_path = {dev_path}")
    print(f"summary_path = {summary_path}")
    print(f"skipped_path = {skipped_path}")


if __name__ == "__main__":
    main()
