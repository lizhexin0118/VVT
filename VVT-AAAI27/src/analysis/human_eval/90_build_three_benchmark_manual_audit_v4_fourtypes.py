#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VCVT three-benchmark manual audit builder.

Sampling unit:
    source-image instance

Sampling:
    M3-AmbigCaps:       ceil(1000 * rate)
    Multi30K:           ceil(1000 * rate)
    WMT Visual Genome:  ceil(1595 * rate)

Outputs:
    1. sampled_instances.csv
       One row per sampled source-image instance.

    2. claim_level_annotation.csv
       One row per extracted claim. All claims from sampled
       claim-bearing instances are retained.

    3. no_claim_annotation.csv
       One row per sampled no-claim instance, for checking
       extraction false negatives.

    4. audit_view.html
       Displays images, sources, and claims.

    5. annotation_guidelines.txt
    6. sampling_summary.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


IMAGE_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

# Only audit the four claim types used for counterfactual construction
# and reported in the paper.
ALLOWED_CLAIM_TYPES = {
    "color",
    "quantity",
    "action",
    "relation",
}

CLAIM_TYPE_ALIASES = {
    "colour": "color",
    "number": "quantity",
    "count": "quantity",
    "numeric": "quantity",
    "verb": "action",
    "spatial": "relation",
    "spatial_relation": "relation",
    "spatial-relation": "relation",
}

SOURCE_KEYS = [
    "src_text",
    "source_text",
    "source",
    "src",
    "english",
    "en_text",
    "sentence",
    "caption",
]

ID_KEYS = [
    "sample_id",
    "id",
    "instance_id",
    "example_id",
    "uid",
]


def first_nonempty(
    row: Dict[str, Any],
    keys: Iterable[str],
) -> Any:
    for key in keys:
        value = row.get(key)
        if value not in (None, "", [], {}):
            return value
    return None


def get_source(row: Dict[str, Any]) -> str:
    value = first_nonempty(row, SOURCE_KEYS)
    return str(value or "").strip()


def get_sample_id(row: Dict[str, Any]) -> str:
    value = first_nonempty(row, ID_KEYS)
    return str(value or "").split("::", 1)[0].strip()


def get_image_id(sample_id: str) -> str:
    """
    Examples:
      m3ambigcaps_hi_test_..._img44744 -> 44744
      m30k_fr_test2016_..._img1007129816 -> 1007129816
      wmtvg_hi_test_..._img780 -> 780
    """
    match = re.search(
        r"_img([^_:]+)(?:::.*)?$",
        str(sample_id or ""),
    )

    return match.group(1) if match else ""


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"{path}: invalid JSON at line "
                    f"{line_number}: {exc}"
                ) from exc

            if isinstance(row, dict):
                rows.append(row)

    return rows


def extract_claims(
    row: Dict[str, Any],
) -> List[Dict[str, str]]:
    """
    Expected eval-input format:
      "claims": [
        {"type": "color", "text": "an orange hat"},
        ...
      ]
    """
    raw_claims = row.get("claims", [])

    if not isinstance(raw_claims, list):
        return []

    claims: List[Dict[str, str]] = []
    seen = set()

    for item in raw_claims:
        if isinstance(item, str):
            claim_type = ""
            claim_text = item.strip()

        elif isinstance(item, dict):
            claim_type = str(
                item.get("type")
                or item.get("claim_type")
                or item.get("category")
                or ""
            ).strip()

            claim_text = str(
                item.get("text")
                or item.get("text_span")
                or item.get("claim")
                or item.get("claim_text")
                or item.get("visual_claim")
                or ""
            ).strip()

        else:
            continue

        if not claim_text:
            continue

        normalized_type = (
            claim_type.strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )

        normalized_type = CLAIM_TYPE_ALIASES.get(
            normalized_type,
            normalized_type,
        )

        # Exclude entity and all claim types outside the four
        # counterfactual-enabled categories used in the paper.
        if normalized_type not in ALLOWED_CLAIM_TYPES:
            continue

        claim_type = normalized_type

        dedup_key = (
            claim_type,
            " ".join(claim_text.lower().split()),
        )

        if dedup_key in seen:
            continue

        seen.add(dedup_key)

        claims.append({
            "claim_type": claim_type,
            "claim_text": claim_text,
        })

    return claims


def image_index_keys(path: Path) -> set[str]:
    """
    Build multiple lookup keys for each image.

    Example file names:
      44744.jpg
      image_44744.jpg
      test-44744-img.jpg
    """
    stem = path.stem.lower()
    keys = {
        stem,
        stem.lstrip("0") or "0",
    }

    for number in re.findall(r"\d+", stem):
        keys.add(number)
        keys.add(number.lstrip("0") or "0")

    for prefix in (
        "img",
        "img_",
        "image",
        "image_",
        "photo",
        "photo_",
    ):
        if stem.startswith(prefix):
            stripped = stem[len(prefix):].lstrip("_-")

            if stripped:
                keys.add(stripped)
                keys.add(stripped.lstrip("0") or "0")

    return keys


def build_image_index(
    image_root: Path,
) -> Dict[str, List[Path]]:
    if not image_root.is_dir():
        raise FileNotFoundError(
            f"Image root does not exist: {image_root}"
        )

    index: Dict[str, List[Path]] = defaultdict(list)
    image_count = 0

    for path in image_root.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue

        resolved = path.resolve()
        image_count += 1

        for key in image_index_keys(resolved):
            index[key].append(resolved)

    print(f"[IMAGE ROOT] {image_root}")
    print(f"[IMAGE FILES] {image_count}")

    if image_count == 0:
        raise RuntimeError(
            f"No image files found under {image_root}"
        )

    return index


def resolve_image(
    row: Dict[str, Any],
    image_root: Path,
    image_index: Dict[str, List[Path]],
) -> Path:
    """
    Always returns one resolved Path or raises an error.
    """

    raw_path = row.get("image_path")

    # 1. Existing absolute image path.
    if raw_path:
        path = Path(str(raw_path)).expanduser()

        if path.is_file():
            return path.resolve()

        candidate = image_root / path.name

        if candidate.is_file():
            return candidate.resolve()

    # 2. Recover from sample_id image ID.
    sample_id = get_sample_id(row)

    # First use the complete sample ID as the exact filename stem.
    # This is required for M3 files such as:
    # m3ambigcaps_hi_test_000725_idx000724_img569.jpg
    exact_matches = []

    for suffix in IMAGE_SUFFIXES:
        candidate = image_root / f"{sample_id}{suffix}"

        if candidate.is_file():
            exact_matches.append(candidate.resolve())

    if not exact_matches:
        exact_matches = [
            candidate.resolve()
            for candidate in image_root.rglob(f"{sample_id}.*")
            if candidate.is_file()
            and candidate.suffix.lower() in IMAGE_SUFFIXES
        ]

    exact_matches = list(dict.fromkeys(exact_matches))

    if len(exact_matches) == 1:
        return exact_matches[0]

    if len(exact_matches) > 1:
        raise RuntimeError(
            f"Multiple exact sample-ID image matches for "
            f"sample_id={sample_id}: "
            f"{[str(path) for path in exact_matches]}"
        )

    image_id = get_image_id(sample_id)

    if not image_id:
        raise RuntimeError(
            f"Cannot extract image ID from sample_id={sample_id}"
        )

    normalized_id = image_id.lower()
    stripped_id = normalized_id.lstrip("0") or "0"

    candidate_keys = [
        normalized_id,
        stripped_id,
        f"img{normalized_id}",
        f"img_{normalized_id}",
        f"image{normalized_id}",
        f"image_{normalized_id}",
    ]

    matches: List[Path] = []
    seen = set()

    for key in candidate_keys:
        for candidate in image_index.get(key, []):
            if candidate in seen:
                continue

            seen.add(candidate)
            matches.append(candidate)

    # Prefer exact filename stem.
    exact_matches = [
        path
        for path in matches
        if path.stem.lower() in {
            normalized_id,
            stripped_id,
            f"img{normalized_id}",
            f"img_{normalized_id}",
            f"image{normalized_id}",
            f"image_{normalized_id}",
        }
    ]

    if len(exact_matches) == 1:
        return exact_matches[0]

    if len(matches) == 1:
        return matches[0]

    if not matches:
        raise RuntimeError(
            f"No image matched sample_id={sample_id}, "
            f"image_id={image_id}, root={image_root}"
        )

    raise RuntimeError(
        f"Ambiguous image match for sample_id={sample_id}, "
        f"image_id={image_id}, matches="
        f"{[str(path) for path in matches[:20]]}"
    )


def prepare_dataset(
    dataset_name: str,
    eval_path: Path,
    image_root: Path,
    expected_rows: int,
) -> List[Dict[str, Any]]:
    rows = load_jsonl(eval_path)

    if len(rows) != expected_rows:
        raise RuntimeError(
            f"{dataset_name}: expected {expected_rows} rows, "
            f"found {len(rows)} in {eval_path}"
        )

    sample_ids = [get_sample_id(row) for row in rows]

    if len(set(sample_ids)) != expected_rows:
        raise RuntimeError(
            f"{dataset_name}: duplicate or missing sample IDs. "
            f"rows={len(rows)}, unique={len(set(sample_ids))}"
        )

    image_index = build_image_index(image_root)

    prepared: List[Dict[str, Any]] = []
    errors = []

    for row_index, row in enumerate(rows, 1):
        source_text = get_source(row)
        sample_id = get_sample_id(row)
        claims = extract_claims(row)

        if not source_text:
            errors.append({
                "row": row_index,
                "sample_id": sample_id,
                "reason": "missing_source",
            })
            continue

        try:
            image_path = resolve_image(
                row=row,
                image_root=image_root,
                image_index=image_index,
            )
        except Exception as exc:
            errors.append({
                "row": row_index,
                "sample_id": sample_id,
                "reason": str(exc),
            })
            continue

        prepared.append({
            "dataset": dataset_name,
            "sample_id": sample_id,
            "source_text": source_text,
            "image_path": str(image_path),
            "claim_mode": str(
                row.get("claim_mode") or ""
            ),
            "num_claims": len(claims),
            "claims": claims,
        })

    print("=" * 100)
    print(f"[DATASET] {dataset_name}")
    print(f"[ROWS] {len(rows)}")
    print(f"[PREPARED] {len(prepared)}")
    print(
        f"[HAS CLAIM] "
        f"{sum(bool(row['claims']) for row in prepared)}"
    )
    print(
        f"[NO CLAIM] "
        f"{sum(not row['claims'] for row in prepared)}"
    )
    print(f"[ERRORS] {len(errors)}")
    print("=" * 100)

    if errors:
        raise RuntimeError(
            f"{dataset_name}: {len(errors)} rows could not "
            f"be prepared.\nFirst errors:\n"
            f"{json.dumps(errors[:20], ensure_ascii=False, indent=2)}"
        )

    return prepared


def copy_image(
    source_path: Path,
    image_dir: Path,
    audit_id: str,
) -> str:
    suffix = source_path.suffix.lower() or ".jpg"

    digest = hashlib.md5(
        str(source_path).encode("utf-8")
    ).hexdigest()[:10]

    destination = (
        image_dir
        / f"{audit_id}_{digest}{suffix}"
    )

    if not destination.is_file():
        shutil.copy2(source_path, destination)

    return str(Path("images") / destination.name)


def write_csv(
    path: Path,
    rows: List[Dict[str, Any]],
) -> None:
    if not rows:
        return

    fieldnames = list(rows[0].keys())

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--m3-eval", required=True)
    parser.add_argument("--m3-image-root", required=True)

    parser.add_argument("--m30k-eval", required=True)
    parser.add_argument("--m30k-image-root", required=True)

    parser.add_argument("--vg-eval", required=True)
    parser.add_argument("--vg-image-root", required=True)

    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--rate", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20260714)

    args = parser.parse_args()

    if not 0.0 < args.rate <= 1.0:
        raise ValueError("--rate must be in (0, 1].")

    output_dir = Path(
        args.output_dir
    ).expanduser().resolve()

    image_dir = output_dir / "images"

    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)

    dataset_specs = [
        {
            "dataset": "M3-AmbigCaps",
            "eval": Path(
                args.m3_eval
            ).expanduser().resolve(),
            "image_root": Path(
                args.m3_image_root
            ).expanduser().resolve(),
            "expected": 1000,
        },
        {
            "dataset": "Multi30K",
            "eval": Path(
                args.m30k_eval
            ).expanduser().resolve(),
            "image_root": Path(
                args.m30k_image_root
            ).expanduser().resolve(),
            "expected": 1000,
        },
        {
            "dataset": "WMT-Visual-Genome",
            "eval": Path(
                args.vg_eval
            ).expanduser().resolve(),
            "image_root": Path(
                args.vg_image_root
            ).expanduser().resolve(),
            "expected": 1595,
        },
    ]

    sampled_instances: List[Dict[str, Any]] = []

    for spec in dataset_specs:
        prepared = prepare_dataset(
            dataset_name=spec["dataset"],
            eval_path=spec["eval"],
            image_root=spec["image_root"],
            expected_rows=spec["expected"],
        )

        sample_size = math.ceil(
            len(prepared) * args.rate
        )

        selected = rng.sample(
            prepared,
            sample_size,
        )

        print(
            f"[SAMPLED] {spec['dataset']}: "
            f"{sample_size}/{len(prepared)}"
        )

        sampled_instances.extend(selected)

    # Randomize display order while preserving reproducibility.
    rng.shuffle(sampled_instances)

    instance_rows: List[Dict[str, Any]] = []
    claim_rows: List[Dict[str, Any]] = []
    no_claim_rows: List[Dict[str, Any]] = []

    html_claim_rows: List[str] = []
    html_no_claim_rows: List[str] = []

    for instance_index, instance in enumerate(
        sampled_instances,
        1,
    ):
        audit_instance_id = f"I{instance_index:04d}"

        local_image_path = copy_image(
            source_path=Path(instance["image_path"]),
            image_dir=image_dir,
            audit_id=audit_instance_id,
        )

        instance_rows.append({
            "audit_instance_id": audit_instance_id,
            "dataset": instance["dataset"],
            "sample_id": instance["sample_id"],
            "source_text": instance["source_text"],
            "image_original_path": instance["image_path"],
            "image_local_path": local_image_path,
            "claim_mode": instance["claim_mode"],
            "num_extracted_claims": instance["num_claims"],
            "all_claims_json": json.dumps(
                instance["claims"],
                ensure_ascii=False,
            ),
        })

        image_tag = (
            f'<img src="{html.escape(local_image_path)}" '
            f'style="max-width:340px;max-height:260px;">'
        )

        if instance["claims"]:
            for claim_index, claim in enumerate(
                instance["claims"],
                1,
            ):
                audit_claim_id = (
                    f"{audit_instance_id}_C{claim_index:02d}"
                )

                claim_rows.append({
                    "audit_claim_id": audit_claim_id,
                    "audit_instance_id": audit_instance_id,
                    "dataset": instance["dataset"],
                    "sample_id": instance["sample_id"],
                    "source_text": instance["source_text"],
                    "image_local_path": local_image_path,
                    "claim_type": claim["claim_type"],
                    "claim_text": claim["claim_text"],

                    # Manual annotation fields.
                    "ann_source_grounded": "",
                    "ann_atomic_well_formed": "",
                    "ann_visually_verifiable": "",
                    "ann_image_support": "",
                    "ann_notes": "",
                    "annotator": "",
                })

                html_claim_rows.append(f"""
                <tr>
                  <td>{html.escape(audit_claim_id)}</td>
                  <td>{html.escape(instance["dataset"])}</td>
                  <td>{image_tag}</td>
                  <td>{html.escape(instance["source_text"])}</td>
                  <td>{html.escape(claim["claim_type"])}</td>
                  <td><b>{html.escape(claim["claim_text"])}</b></td>
                </tr>
                """)

        else:
            no_claim_rows.append({
                "audit_instance_id": audit_instance_id,
                "dataset": instance["dataset"],
                "sample_id": instance["sample_id"],
                "source_text": instance["source_text"],
                "image_local_path": local_image_path,

                # Manual annotation fields.
                "ann_missed_useful_claim": "",
                "ann_proposed_missed_claim": "",
                "ann_notes": "",
                "annotator": "",
            })

            html_no_claim_rows.append(f"""
            <tr>
              <td>{html.escape(audit_instance_id)}</td>
              <td>{html.escape(instance["dataset"])}</td>
              <td>{image_tag}</td>
              <td>{html.escape(instance["source_text"])}</td>
            </tr>
            """)

    instance_csv = output_dir / "sampled_instances.csv"
    claim_csv = output_dir / "claim_level_annotation.csv"
    no_claim_csv = output_dir / "no_claim_annotation.csv"

    write_csv(instance_csv, instance_rows)
    write_csv(claim_csv, claim_rows)
    write_csv(no_claim_csv, no_claim_rows)

    summary = {
        "seed": args.seed,
        "sampling_rate": args.rate,
        "sampled_instance_count": len(instance_rows),
        "claim_annotation_row_count": len(claim_rows),
        "no_claim_annotation_row_count": len(no_claim_rows),

        "dataset_instance_counts": dict(Counter(
            row["dataset"]
            for row in instance_rows
        )),

        "dataset_claim_counts": dict(Counter(
            row["dataset"]
            for row in claim_rows
        )),

        "claim_type_counts": dict(Counter(
            row["claim_type"] or "UNKNOWN"
            for row in claim_rows
        )),

        "dataset_no_claim_counts": dict(Counter(
            row["dataset"]
            for row in no_claim_rows
        )),
    }

    summary_path = output_dir / "sampling_summary.json"

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    guideline_path = (
        output_dir / "annotation_guidelines.txt"
    )

    guideline_path.write_text(
        """VCVT Manual Audit Guidelines — Four Counterfactual Claim Types

A. Claim-level rows

1. ann_source_grounded
   Y = The claim is directly stated or clearly entailed
       by the English source.
   N = The claim adds, changes, or contradicts source content.
   U = Unclear.

2. ann_atomic_well_formed
   Y = The claim is a clear and understandable local statement.
   N = The claim is incomplete, malformed, duplicated in an
       unusable way, or semantically incoherent.
   U = Unclear.

3. ann_visually_verifiable
   Y = The image could reasonably confirm or reject the claim.
   N = The claim concerns information that is not visually
       observable from the image.
   U = The image is cropped, unclear, or insufficient.

4. ann_image_support
   SUPPORTED = The visible image supports the claim.
   NOT_SUPPORTED = The visible image contradicts the claim.
   UNCERTAIN = The image does not permit a confident judgment.

B. No-claim rows

5. ann_missed_useful_claim
   Y = The English source contains at least one clear and useful
       color, quantity, action, or relation claim that the
       extractor missed.
   N = No clear useful visually verifiable claim is present.
   U = Unclear.

6. ann_proposed_missed_claim
   If ann_missed_useful_claim=Y, write one English claim that
   should have been extracted.

General rules

- Use only the English source and visible image.
- Do not use the reference translation.
- Do not infer hidden identities, intentions, causes, or events.
- For each row, choose one permitted label exactly.
""",
        encoding="utf-8",
    )

    html_path = output_dir / "audit_view.html"

    html_path.write_text(
        f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>VCVT Four-Type Manual Audit</title>
<style>
body {{
    font-family: Arial, sans-serif;
    margin: 20px;
}}
table {{
    border-collapse: collapse;
    width: 100%;
    margin-bottom: 40px;
}}
th, td {{
    border: 1px solid #999;
    padding: 8px;
    vertical-align: top;
}}
th {{
    background: #eeeeee;
    position: sticky;
    top: 0;
}}
tr:nth-child(even) {{
    background: #fafafa;
}}
</style>
</head>
<body>

<h1>VCVT Four-Type Manual Claim Audit</h1>

<p>
Sampled instances: {len(instance_rows)}<br>
Claim-level annotation rows: {len(claim_rows)}<br>
No-claim annotation rows: {len(no_claim_rows)}
</p>

<h2>Extracted Claims</h2>

<table>
<thead>
<tr>
  <th>Claim ID</th>
  <th>Dataset</th>
  <th>Image</th>
  <th>English Source</th>
  <th>Claim Type</th>
  <th>Extracted Claim</th>
</tr>
</thead>
<tbody>
{''.join(html_claim_rows)}
</tbody>
</table>

<h2>No-Claim Instances</h2>

<table>
<thead>
<tr>
  <th>Instance ID</th>
  <th>Dataset</th>
  <th>Image</th>
  <th>English Source</th>
</tr>
</thead>
<tbody>
{''.join(html_no_claim_rows)}
</tbody>
</table>

</body>
</html>
""",
        encoding="utf-8",
    )

    print("=" * 100)
    print("[DONE]")
    print(f"[OUTPUT DIR] {output_dir}")
    print(f"[INSTANCE CSV] {instance_csv}")
    print(f"[CLAIM CSV] {claim_csv}")
    print(f"[NO-CLAIM CSV] {no_claim_csv}")
    print(f"[HTML] {html_path}")
    print(f"[GUIDELINES] {guideline_path}")
    print(f"[SUMMARY] {summary_path}")
    print(f"[IMAGES] {image_dir}")
    print("-" * 100)
    print(
        f"[SAMPLED INSTANCES] "
        f"{len(instance_rows)}"
    )
    print(
        f"[CLAIM ANNOTATION ROWS] "
        f"{len(claim_rows)}"
    )
    print(
        f"[NO-CLAIM ANNOTATION ROWS] "
        f"{len(no_claim_rows)}"
    )
    print(
        f"[DATASET COUNTS] "
        f"{summary['dataset_instance_counts']}"
    )
    print(
        f"[CLAIM TYPES] "
        f"{summary['claim_type_counts']}"
    )
    print("=" * 100)


if __name__ == "__main__":
    main()
