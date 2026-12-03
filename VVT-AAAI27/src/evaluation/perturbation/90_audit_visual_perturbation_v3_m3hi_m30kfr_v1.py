#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Read-only audit for completed visual perturbation V3 outputs.

Targets:
  - M3-HI
  - Multi30K-FR
  - Full VCVT
  - Always Evidence
  - Correct / Wrong / Zero image interventions

This script never changes prediction files.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional


PRED_KEYS = [
    "prediction",
    "pred",
    "translation",
    "generated_text",
    "output_text",
    "output",
    "mt",
]

REF_KEYS = [
    "ref_text",
    "target_text",
    "reference",
    "target",
    "tgt",
    "gold",
]

ID_KEYS = [
    "sample_id",
    "pair_id",
    "id",
    "uid",
    "example_id",
]


def log(tag: str, *values: Any) -> None:
    print(f"[{tag}]", *values, flush=True)


def read_jsonl_stats(path: Path) -> Dict[str, Any]:
    total_rows = 0
    parse_errors = 0
    key_counter: Counter = Counter()

    string_nonempty: Dict[str, int] = Counter()
    string_seen: Dict[str, int] = Counter()

    id_values: Dict[str, List[str]] = defaultdict(list)

    route_fields: Counter = Counter()
    preview: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            total_rows += 1

            try:
                row = json.loads(line)
            except Exception:
                parse_errors += 1
                continue

            if not isinstance(row, dict):
                parse_errors += 1
                continue

            if len(preview) < 2:
                preview.append(row)

            for key, value in row.items():
                key_counter[key] += 1

                lower_key = str(key).lower()

                if any(
                    token in lower_key
                    for token in [
                        "claim",
                        "route",
                        "evidence",
                        "gate",
                        "admit",
                        "fallback",
                        "reject",
                        "reason",
                        "verify",
                    ]
                ):
                    route_fields[key] += 1

                if isinstance(value, str):
                    string_seen[key] += 1

                    if value.strip():
                        string_nonempty[key] += 1

                if key in ID_KEYS and value is not None:
                    id_values[key].append(str(value))

    def select_field(candidates: List[str]) -> Optional[str]:
        ranked = []

        for key in candidates:
            if key in key_counter:
                ranked.append(
                    (
                        string_nonempty.get(key, 0),
                        string_seen.get(key, 0),
                        key,
                    )
                )

        if not ranked:
            return None

        ranked.sort(reverse=True)

        return ranked[0][2]

    pred_key = select_field(PRED_KEYS)
    ref_key = select_field(REF_KEYS)

    id_key = None

    for key in ID_KEYS:
        if key in key_counter and len(id_values[key]) > 0:
            id_key = key
            break

    id_sequence = id_values.get(id_key, []) if id_key else []

    sequence_sha256 = None

    if id_sequence:
        joined = "\n".join(id_sequence).encode("utf-8")
        sequence_sha256 = hashlib.sha256(joined).hexdigest()

    prediction_nonempty = 0

    if pred_key is not None:
        prediction_nonempty = int(string_nonempty.get(pred_key, 0))

    ref_nonempty = 0

    if ref_key is not None:
        ref_nonempty = int(string_nonempty.get(ref_key, 0))

    prediction_like = (
        parse_errors == 0
        and total_rows > 0
        and pred_key is not None
        and prediction_nonempty > 0
        and ref_key is not None
        and ref_nonempty > 0
        and id_key is not None
        and len(id_sequence) == total_rows
    )

    return {
        "path": str(path),
        "rows": total_rows,
        "parse_errors": parse_errors,
        "fields": sorted(key_counter.keys()),
        "prediction_key": pred_key,
        "prediction_nonempty": prediction_nonempty,
        "reference_key": ref_key,
        "reference_nonempty": ref_nonempty,
        "id_key": id_key,
        "id_count": len(id_sequence),
        "id_unique_count": len(set(id_sequence)),
        "id_sequence_sha256": sequence_sha256,
        "route_related_fields": sorted(route_fields.keys()),
        "prediction_like": prediction_like,
        "preview_keys": [
            sorted(x.keys())
            for x in preview
        ],
    }


def classify_path(root: Path, path: Path) -> Dict[str, str]:
    rel = path.relative_to(root).as_posix().lower()

    if "m3_hi" in rel or "m3-hi" in rel:
        dataset = "M3-HI"
    elif "m30k_fr" in rel or "m30k-fr" in rel or "multi30k" in rel:
        dataset = "Multi30K-FR"
    else:
        dataset = "unknown"

    if "always_evidence" in rel or "alwaysevidence" in rel:
        method = "Always-Evidence"
    elif "full_vcvt" in rel or "fullvcvt" in rel:
        method = "Full-VCVT"
    else:
        method = "unknown"

    if re.search(r"(^|[/_.-])correct([/_.-]|$)", rel):
        condition = "Correct"
    elif re.search(r"(^|[/_.-])wrong([/_.-]|$)", rel):
        condition = "Wrong"
    elif re.search(r"(^|[/_.-])zero([/_.-]|$)", rel):
        condition = "Zero"
    else:
        condition = "unknown"

    return {
        "dataset": dataset,
        "method": method,
        "condition": condition,
        "relative_path": rel,
    }


def summarize_json(path: Path) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "path": str(path),
        "kind": "json",
    }

    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        result["parse_error"] = f"{type(exc).__name__}: {exc}"
        return result

    if isinstance(obj, dict):
        result["top_level_type"] = "dict"
        result["top_level_keys"] = sorted(obj.keys())

        for key in [
            "complete",
            "expected_rows",
            "prediction_rows",
            "missing_rows",
            "unresolved_error_rows",
            "rows",
            "errors",
        ]:
            if key in obj:
                result[key] = obj[key]

    elif isinstance(obj, list):
        result["top_level_type"] = "list"
        result["list_length"] = len(obj)
    else:
        result["top_level_type"] = type(obj).__name__

    return result


def write_markdown(
    output_path: Path,
    root: Path,
    jsonl_stats: List[Dict[str, Any]],
    json_stats: List[Dict[str, Any]],
    prediction_candidates: List[Dict[str, Any]],
    pair_checks: List[Dict[str, Any]],
) -> None:
    lines: List[str] = []

    lines.append("# Visual Perturbation V3 Artifact Audit")
    lines.append("")
    lines.append(f"- Root: `{root}`")
    lines.append("")

    lines.append("## Prediction-like JSONL candidates")
    lines.append("")
    lines.append(
        "| Dataset | Method | Condition | Rows | Pred nonempty | Ref nonempty | Unique IDs | ID order SHA256 | Relative path |"
    )
    lines.append(
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |"
    )

    for item in prediction_candidates:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item["dataset"]),
                    str(item["method"]),
                    str(item["condition"]),
                    str(item["rows"]),
                    str(item["prediction_nonempty"]),
                    str(item["reference_nonempty"]),
                    str(item["id_unique_count"]),
                    str(item["id_sequence_sha256"] or ""),
                    f"`{item['relative_path']}`",
                ]
            )
            + " |"
        )

    lines.append("")
    lines.append("## Pair alignment checks")
    lines.append("")
    lines.append(
        "| Dataset | Method | C/W/Z candidates | All conditions present | Same row count | Same ID order |"
    )
    lines.append(
        "| --- | --- | --- | --- | --- | --- |"
    )

    for item in pair_checks:
        lines.append(
            "| "
            + " | ".join(
                [
                    item["dataset"],
                    item["method"],
                    item["candidate_summary"],
                    str(item["all_conditions_present"]),
                    str(item["same_row_count"]),
                    str(item["same_id_order"]),
                ]
            )
            + " |"
        )

    lines.append("")
    lines.append("## All JSONL inventory")
    lines.append("")

    for item in jsonl_stats:
        lines.append(f"### `{item['relative_path']}`")
        lines.append("")
        lines.append(f"- Rows: `{item['rows']}`")
        lines.append(f"- Parse errors: `{item['parse_errors']}`")
        lines.append(f"- Prediction-like: `{item['prediction_like']}`")
        lines.append(f"- Prediction field: `{item['prediction_key']}`")
        lines.append(f"- Reference field: `{item['reference_key']}`")
        lines.append(f"- ID field: `{item['id_key']}`")
        lines.append(f"- Route-related fields: `{item['route_related_fields']}`")
        lines.append("")

    lines.append("## JSON audit inventory")
    lines.append("")

    for item in json_stats:
        lines.append(f"### `{item['relative_path']}`")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(item, ensure_ascii=False, indent=2))
        lines.append("```")
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        required=True,
        help="Visual perturbation V3 root.",
    )

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    parser.add_argument(
        "--expected-rows",
        type=int,
        default=1000,
    )

    args = parser.parse_args()

    root = Path(args.root).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not root.is_dir():
        raise RuntimeError(f"Missing root directory: {root}")

    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_files = sorted(
        path
        for path in root.rglob("*.jsonl")
        if output_dir not in path.parents
    )

    json_files = sorted(
        path
        for path in root.rglob("*.json")
        if output_dir not in path.parents
    )

    log("ROOT", root)
    log("JSONL_FILES", len(jsonl_files))
    log("JSON_FILES", len(json_files))

    jsonl_stats: List[Dict[str, Any]] = []

    for path in jsonl_files:
        result = read_jsonl_stats(path)
        result.update(classify_path(root, path))
        result["expected_rows"] = int(args.expected_rows)
        result["rows_match_expected"] = (
            result["rows"] == int(args.expected_rows)
        )
        jsonl_stats.append(result)

    json_stats: List[Dict[str, Any]] = []

    for path in json_files:
        result = summarize_json(path)
        result.update(classify_path(root, path))
        result["relative_path"] = path.relative_to(root).as_posix()
        json_stats.append(result)

    prediction_candidates = [
        item
        for item in jsonl_stats
        if item["prediction_like"]
    ]

    grouped: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)

    for item in prediction_candidates:
        key = (
            item["dataset"],
            item["method"],
        )
        grouped[key].append(item)

    pair_checks: List[Dict[str, Any]] = []

    for (dataset, method), items in sorted(grouped.items()):
        by_condition: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for item in items:
            by_condition[item["condition"]].append(item)

        condition_counts = {
            condition: len(by_condition.get(condition, []))
            for condition in ["Correct", "Wrong", "Zero"]
        }

        unique_condition_items = {
            condition: by_condition[condition][0]
            for condition in ["Correct", "Wrong", "Zero"]
            if len(by_condition.get(condition, [])) == 1
        }

        all_conditions_present = (
            all(
                condition_counts[condition] == 1
                for condition in ["Correct", "Wrong", "Zero"]
            )
        )

        same_row_count = False
        same_id_order = False

        if all_conditions_present:
            selected = [
                unique_condition_items["Correct"],
                unique_condition_items["Wrong"],
                unique_condition_items["Zero"],
            ]

            same_row_count = len(
                {
                    item["rows"]
                    for item in selected
                }
            ) == 1

            same_id_order = len(
                {
                    item["id_sequence_sha256"]
                    for item in selected
                }
            ) == 1

        candidate_summary = (
            f"C={condition_counts['Correct']}, "
            f"W={condition_counts['Wrong']}, "
            f"Z={condition_counts['Zero']}"
        )

        pair_checks.append(
            {
                "dataset": dataset,
                "method": method,
                "candidate_summary": candidate_summary,
                "all_conditions_present": all_conditions_present,
                "same_row_count": same_row_count,
                "same_id_order": same_id_order,
            }
        )

    json_report = {
        "root": str(root),
        "expected_rows": int(args.expected_rows),
        "jsonl_files": jsonl_stats,
        "json_files": json_stats,
        "prediction_candidates": prediction_candidates,
        "pair_checks": pair_checks,
    }

    report_json = output_dir / "visual_perturbation_v3_artifact_audit.json"
    report_md = output_dir / "visual_perturbation_v3_artifact_audit.md"

    report_json.write_text(
        json.dumps(json_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    write_markdown(
        report_md,
        root,
        jsonl_stats,
        json_stats,
        prediction_candidates,
        pair_checks,
    )

    log("PREDICTION_CANDIDATES", len(prediction_candidates))

    for item in prediction_candidates:
        log(
            "CANDIDATE",
            f"dataset={item['dataset']}",
            f"method={item['method']}",
            f"condition={item['condition']}",
            f"rows={item['rows']}",
            f"pred_nonempty={item['prediction_nonempty']}",
            f"id_unique={item['id_unique_count']}",
            f"path={item['relative_path']}",
        )

    for item in pair_checks:
        log(
            "PAIR_CHECK",
            f"dataset={item['dataset']}",
            f"method={item['method']}",
            f"candidates={item['candidate_summary']}",
            f"all_conditions_present={item['all_conditions_present']}",
            f"same_rows={item['same_row_count']}",
            f"same_id_order={item['same_id_order']}",
        )

    log("REPORT_JSON", report_json)
    log("REPORT_MD", report_md)


if __name__ == "__main__":
    main()
