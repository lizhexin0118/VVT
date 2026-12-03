#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

try:
    import xlsxwriter
except ImportError as exc:
    raise SystemExit(
        "[ERROR] 当前Python环境缺少xlsxwriter。\n"
        "请切换到服务器上已有xlsxwriter的Python环境。\n"
        f"原始错误：{exc}"
    )


IMAGE_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

ALLOWED_TYPES = {
    "color",
    "quantity",
    "action",
    "relation",
}

TYPE_ALIASES = {
    "colour": "color",
    "number": "quantity",
    "count": "quantity",
    "numeric": "quantity",
    "verb": "action",
    "spatial": "relation",
    "spatial_relation": "relation",
    "spatial-relation": "relation",
}

TYPE_ZH = {
    "color": "颜色",
    "quantity": "数量",
    "action": "动作",
    "relation": "关系",
}

ID_KEYS = [
    "sample_id",
    "id",
    "instance_id",
    "example_id",
    "uid",
]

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

IMAGE_KEYS = [
    "image_path",
    "img_path",
    "image_file",
    "image_filename",
    "image",
    "img",
]

POSITIVE_KEYS = [
    "positive_claim",
    "supported_claim",
    "claim_positive",
    "pos_claim",
    "claim_pos",
    "true_claim",
    "original_claim",
    "claim_plus",
    "c_plus",
    "positive_statement",
]

NEGATIVE_KEYS = [
    "counterfactual_claim",
    "negative_claim",
    "unsupported_claim",
    "claim_negative",
    "neg_claim",
    "claim_neg",
    "false_claim",
    "corrupted_claim",
    "claim_minus",
    "c_minus",
    "counterfactual_statement",
]

A_KEYS = [
    "claim_a",
    "candidate_a",
    "option_a",
    "statement_a",
]

B_KEYS = [
    "claim_b",
    "candidate_b",
    "option_b",
    "statement_b",
]

LABEL_KEYS = [
    "correct_answer",
    "supported_option",
    "answer",
    "gold_label",
    "label",
    "target",
]

TYPE_KEYS = [
    "claim_type",
    "positive_claim_type",
    "counterfactual_type",
    "cf_type",
    "mutation_type",
    "replacement_type",
    "visual_type",
    "category",
    "type",
]

CLAIM_TEXT_KEYS = [
    "text",
    "text_span",
    "claim",
    "claim_text",
    "visual_claim",
    "statement",
    "value",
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


def recursive_find(
    value: Any,
    keys: set[str],
) -> Any:
    if isinstance(value, dict):
        for key in keys:
            item = value.get(key)

            if item not in (None, "", [], {}):
                return item

        for item in value.values():
            result = recursive_find(item, keys)

            if result not in (None, "", [], {}):
                return result

    elif isinstance(value, list):
        for item in value:
            result = recursive_find(item, keys)

            if result not in (None, "", [], {}):
                return result

    return None


def value_to_text(value: Any) -> str:
    if value is None or isinstance(
        value,
        (bool, int, float),
    ):
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, dict):
        nested = first_nonempty(
            value,
            CLAIM_TEXT_KEYS,
        )

        if nested is None:
            nested = recursive_find(
                value,
                set(CLAIM_TEXT_KEYS),
            )

        return str(nested or "").strip()

    return ""


def get_text(
    row: Dict[str, Any],
    keys: List[str],
) -> str:
    value = first_nonempty(row, keys)

    if value is None:
        value = recursive_find(row, set(keys))

    if isinstance(value, (dict, list)):
        return value_to_text(value)

    return str(value or "").strip()


def get_sample_id(row: Dict[str, Any]) -> str:
    value = first_nonempty(row, ID_KEYS)

    if value is None:
        value = recursive_find(
            row,
            set(ID_KEYS),
        )

    return (
        str(value or "")
        .split("::", 1)[0]
        .strip()
    )


def get_source_id(row: Dict[str, Any]) -> str:
    sample_id = get_sample_id(row)

    if sample_id:
        return sample_id

    payload = (
        get_text(row, SOURCE_KEYS)
        + "\t"
        + get_text(row, IMAGE_KEYS)
    )

    return hashlib.sha1(
        payload.encode("utf-8")
    ).hexdigest()


def normalize_type(value: str) -> str:
    text = (
        str(value or "")
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    return TYPE_ALIASES.get(text, text)


def get_claim_type(
    row: Dict[str, Any],
) -> str:
    # 优先检查顶层类型字段。
    for key in TYPE_KEYS:
        value = row.get(key)

        if isinstance(value, str) and value.strip():
            normalized = normalize_type(value)

            if (
                normalized in ALLOWED_TYPES
                or normalized == "entity"
            ):
                return normalized

    # 再检查正声明对象中的类型。
    positive_obj = first_nonempty(
        row,
        POSITIVE_KEYS,
    )

    if isinstance(positive_obj, dict):
        value = first_nonempty(
            positive_obj,
            TYPE_KEYS,
        )

        if value:
            return normalize_type(str(value))

    value = recursive_find(
        row,
        set(TYPE_KEYS),
    )

    return normalize_type(
        str(value or "")
    )


def interpret_ab_label(value: Any) -> str:
    text = str(value or "").strip().upper()

    if text in {
        "A",
        "OPTION_A",
        "CLAIM_A",
        "0",
        "FIRST",
    }:
        return "A"

    if text in {
        "B",
        "OPTION_B",
        "CLAIM_B",
        "1",
        "SECOND",
    }:
        return "B"

    return ""


def get_positive_negative(
    row: Dict[str, Any],
) -> Tuple[str, str]:
    positive = value_to_text(
        first_nonempty(
            row,
            POSITIVE_KEYS,
        )
    )

    negative = value_to_text(
        first_nonempty(
            row,
            NEGATIVE_KEYS,
        )
    )

    if positive and negative:
        return positive, negative

    # 兼容A/B形式。
    claim_a = value_to_text(
        first_nonempty(row, A_KEYS)
    )

    claim_b = value_to_text(
        first_nonempty(row, B_KEYS)
    )

    label = interpret_ab_label(
        first_nonempty(row, LABEL_KEYS)
    )

    if claim_a and claim_b and label == "A":
        return claim_a, claim_b

    if claim_a and claim_b and label == "B":
        return claim_b, claim_a

    return "", ""


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        for line_number, line in enumerate(
            handle,
            1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"{path}: 第{line_number}行JSON错误：{exc}"
                ) from exc

            if isinstance(row, dict):
                rows.append(row)

    return rows


def build_image_index(
    image_root: Path,
) -> Dict[str, List[Path]]:
    if not image_root.is_dir():
        raise FileNotFoundError(
            f"图片目录不存在：{image_root}"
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

        stem = path.stem

        keys = {
            stem,
            stem.lower(),
            stem.lstrip("0") or "0",
        }

        for number in re.findall(
            r"\d+",
            stem,
        ):
            keys.add(number)
            keys.add(
                number.lstrip("0") or "0"
            )

        for key in keys:
            index[key].append(resolved)

    print(f"[IMAGE ROOT] {image_root}")
    print(f"[IMAGE FILES] {image_count}")

    if image_count == 0:
        raise RuntimeError(
            f"图片目录中没有可用图片：{image_root}"
        )

    return index


def get_image_id(sample_id: str) -> str:
    match = re.search(
        r"_img([^_:]+)(?:::.*)?$",
        sample_id,
    )

    return match.group(1) if match else ""


def resolve_image(
    row: Dict[str, Any],
    image_root: Path,
    image_index: Dict[str, List[Path]],
) -> Path:
    raw_path = get_text(row, IMAGE_KEYS)

    # 1. 优先使用文件中的现成路径。
    if raw_path:
        path = Path(raw_path).expanduser()

        if path.is_file():
            return path.resolve()

        candidate = image_root / path.name

        if candidate.is_file():
            return candidate.resolve()

    sample_id = get_sample_id(row)

    # 2. 优先完整sample_id文件名。
    exact_matches = []

    for suffix in IMAGE_SUFFIXES:
        candidate = (
            image_root
            / f"{sample_id}{suffix}"
        )

        if candidate.is_file():
            exact_matches.append(
                candidate.resolve()
            )

    if not exact_matches:
        exact_matches = [
            candidate.resolve()
            for candidate in image_root.rglob(
                f"{sample_id}.*"
            )
            if candidate.is_file()
            and candidate.suffix.lower()
            in IMAGE_SUFFIXES
        ]

    exact_matches = list(
        dict.fromkeys(exact_matches)
    )

    if len(exact_matches) == 1:
        return exact_matches[0]

    if len(exact_matches) > 1:
        raise RuntimeError(
            f"完整sample_id匹配到多张图片：{sample_id}"
        )

    # 3. 再根据_img后面的图片ID恢复。
    image_id = get_image_id(sample_id)

    keys = []

    if image_id:
        keys = [
            image_id,
            image_id.lstrip("0") or "0",
        ]

    matches: List[Path] = []
    seen = set()

    for key in keys:
        for candidate in image_index.get(
            key,
            [],
        ):
            if candidate in seen:
                continue

            seen.add(candidate)
            matches.append(candidate)

    if len(matches) == 1:
        return matches[0]

    if not matches:
        raise RuntimeError(
            f"无法恢复图片：sample_id={sample_id}, "
            f"image_id={image_id}"
        )

    raise RuntimeError(
        f"图片匹配不唯一：sample_id={sample_id}, "
        f"image_id={image_id}, "
        f"matches={[str(path) for path in matches[:10]]}"
    )


def parse_named_path(
    value: str,
) -> Tuple[str, Path]:
    if "=" not in value:
        raise ValueError(
            "参数必须使用 数据集名称=/路径 格式："
            f"{value}"
        )

    name, raw_path = value.split("=", 1)

    return (
        name.strip(),
        Path(raw_path).expanduser().resolve(),
    )


def prepare_pairs(
    dataset: str,
    pair_path: Path,
    image_root: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows = load_jsonl(pair_path)
    image_index = build_image_index(image_root)

    prepared: List[Dict[str, Any]] = []
    stats = Counter()
    error_examples: List[Dict[str, Any]] = []

    for row_number, row in enumerate(
        rows,
        1,
    ):
        claim_type = get_claim_type(row)

        # 只保留论文中的四类。
        if claim_type not in ALLOWED_TYPES:
            stats[
                f"skip_type::{claim_type or 'unknown'}"
            ] += 1
            continue

        positive, negative = (
            get_positive_negative(row)
        )

        if not positive or not negative:
            stats["skip_missing_pair"] += 1

            if len(error_examples) < 10:
                error_examples.append({
                    "row": row_number,
                    "sample_id": get_sample_id(row),
                    "reason": (
                        "missing_positive_or_negative"
                    ),
                    "top_level_keys": sorted(
                        row.keys()
                    ),
                })

            continue

        try:
            image_path = resolve_image(
                row,
                image_root,
                image_index,
            )
        except Exception as exc:
            stats["skip_image_error"] += 1

            if len(error_examples) < 10:
                error_examples.append({
                    "row": row_number,
                    "sample_id": get_sample_id(row),
                    "reason": str(exc),
                })

            continue

        prepared.append({
            "dataset": dataset,
            "sample_id": get_sample_id(row),
            "source_id": get_source_id(row),
            "source_text": get_text(
                row,
                SOURCE_KEYS,
            ),
            "image_path": str(image_path),
            "claim_type": claim_type,
            "positive_claim": positive,
            "counterfactual_claim": negative,
        })

        stats[
            f"parsed_type::{claim_type}"
        ] += 1

    # 去除完全重复的反事实对。
    unique: Dict[
        Tuple[str, str, str],
        Dict[str, Any],
    ] = {}

    for row in prepared:
        key = (
            row["source_id"],
            " ".join(
                row["positive_claim"]
                .lower()
                .split()
            ),
            " ".join(
                row["counterfactual_claim"]
                .lower()
                .split()
            ),
        )

        unique.setdefault(key, row)

    prepared = list(unique.values())

    audit = {
        "dataset": dataset,
        "pair_path": str(pair_path),
        "image_root": str(image_root),
        "raw_rows": len(rows),
        "parsed_unique_pairs": len(prepared),
        "stats": dict(stats),
        "first_errors": error_examples,
    }

    print("=" * 100)
    print(f"[DATASET] {dataset}")
    print(f"[RAW ROWS] {len(rows)}")
    print(
        "[PARSED UNIQUE FOUR-TYPE PAIRS] "
        f"{len(prepared)}"
    )
    print(f"[STATS] {dict(stats)}")
    print("=" * 100)

    if not prepared:
        raise RuntimeError(
            f"{dataset}没有解析出任何四类反事实声明对。\n"
            f"{json.dumps(error_examples[:5], ensure_ascii=False, indent=2)}"
        )

    return prepared, audit


def one_pair_per_source(
    rows: List[Dict[str, Any]],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    shuffled = list(rows)
    rng.shuffle(shuffled)

    selected = []
    used_sources = set()

    for row in shuffled:
        source_id = row["source_id"]

        if source_id in used_sources:
            continue

        used_sources.add(source_id)
        selected.append(row)

    return selected


def balanced_type_sample(
    rows: List[Dict[str, Any]],
    sample_size: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    groups = {
        claim_type: []
        for claim_type in [
            "color",
            "quantity",
            "action",
            "relation",
        ]
    }

    for row in rows:
        groups[
            row["claim_type"]
        ].append(row)

    for values in groups.values():
        rng.shuffle(values)

    selected = []
    base_quota = sample_size // 4

    for claim_type in [
        "color",
        "quantity",
        "action",
        "relation",
    ]:
        take = min(
            base_quota,
            len(groups[claim_type]),
        )

        selected.extend(
            groups[claim_type][:take]
        )

        groups[claim_type] = (
            groups[claim_type][take:]
        )

    leftovers = []

    for values in groups.values():
        leftovers.extend(values)

    rng.shuffle(leftovers)

    selected.extend(
        leftovers[
            :max(0, sample_size - len(selected))
        ]
    )

    if len(selected) < sample_size:
        raise RuntimeError(
            f"只有{len(selected)}个唯一source反事实对，"
            f"无法抽取{sample_size}个。"
        )

    rng.shuffle(selected)

    return selected


def image_dimensions(
    path: Path,
) -> Tuple[int, int]:
    try:
        with path.open("rb") as handle:
            header = handle.read(32)

            # PNG
            if header.startswith(
                b"\x89PNG\r\n\x1a\n"
            ):
                return struct.unpack(
                    ">II",
                    header[16:24],
                )

            # JPEG
            if header[:2] == b"\xff\xd8":
                handle.seek(2)

                while True:
                    marker_start = handle.read(1)

                    if not marker_start:
                        break

                    if marker_start != b"\xff":
                        continue

                    marker = handle.read(1)

                    while marker == b"\xff":
                        marker = handle.read(1)

                    if marker in {
                        b"\xd8",
                        b"\xd9",
                    }:
                        continue

                    length_bytes = handle.read(2)

                    if len(length_bytes) != 2:
                        break

                    length = struct.unpack(
                        ">H",
                        length_bytes,
                    )[0]

                    if marker in {
                        b"\xc0", b"\xc1", b"\xc2",
                        b"\xc3", b"\xc5", b"\xc6",
                        b"\xc7", b"\xc9", b"\xca",
                        b"\xcb", b"\xcd", b"\xce",
                        b"\xcf",
                    }:
                        data = handle.read(5)

                        height, width = struct.unpack(
                            ">HH",
                            data[1:5],
                        )

                        return width, height

                    handle.seek(length - 2, 1)

    except Exception:
        pass

    return 1000, 700


def copy_image(
    source: Path,
    image_dir: Path,
    audit_id: str,
) -> Path:
    digest = hashlib.md5(
        str(source).encode("utf-8")
    ).hexdigest()[:10]

    suffix = source.suffix.lower() or ".jpg"

    destination = (
        image_dir
        / f"{audit_id}_{digest}{suffix}"
    )

    if not destination.is_file():
        shutil.copy2(
            source,
            destination,
        )

    return destination


def write_workbook(
    rows: List[Dict[str, Any]],
    output_xlsx: Path,
) -> None:
    workbook = xlsxwriter.Workbook(
        str(output_xlsx)
    )

    workbook.set_calc_mode("auto")

    header_fmt = workbook.add_format({
        "bold": True,
        "font_color": "white",
        "bg_color": "#1F4E78",
        "border": 1,
        "align": "center",
        "valign": "vcenter",
        "text_wrap": True,
        "font_name": "Microsoft YaHei",
        "font_size": 10,
    })

    text_fmt = workbook.add_format({
        "border": 1,
        "valign": "vcenter",
        "text_wrap": True,
        "font_name": "Microsoft YaHei",
        "font_size": 10,
    })

    center_fmt = workbook.add_format({
        "border": 1,
        "align": "center",
        "valign": "vcenter",
        "text_wrap": True,
        "font_name": "Microsoft YaHei",
        "font_size": 10,
    })

    title_fmt = workbook.add_format({
        "bold": True,
        "font_color": "white",
        "bg_color": "#1F4E78",
        "align": "center",
        "valign": "vcenter",
        "font_name": "Microsoft YaHei",
        "font_size": 15,
    })

    section_fmt = workbook.add_format({
        "bold": True,
        "bg_color": "#D9EAF7",
        "border": 1,
        "valign": "vcenter",
        "text_wrap": True,
        "font_name": "Microsoft YaHei",
    })

    percent_fmt = workbook.add_format({
        "num_format": "0.00%",
        "border": 1,
        "align": "center",
    })

    valid_fmt = workbook.add_format({
        "bg_color": "#E2F0D9",
        "font_color": "#006100",
    })

    invalid_fmt = workbook.add_format({
        "bg_color": "#FCE4D6",
        "font_color": "#9C0006",
    })

    uncertain_fmt = workbook.add_format({
        "bg_color": "#FFF2CC",
        "font_color": "#7F6000",
    })

    # ==============================================================
    # 人工标注主表
    # ==============================================================

    worksheet = workbook.add_worksheet(
        "反事实声明人工评估"
    )

    worksheet.hide_gridlines(2)
    worksheet.freeze_panes(1, 0)

    headers = [
        "评估编号",
        "数据集",
        "样本编号",
        "图片",
        "英文源句",
        "声明类型",
        "正声明",
        "反事实声明",
        "正声明是否来自源句",
        "正声明是否被图片支持",
        "反事实是否自然通顺",
        "是否只改变一个视觉要素",
        "是否保持同一声明类型",
        "反事实是否被图片支持",
        "自动联合判定",
        "备注",
        "标注员",
        "原图片路径",
    ]

    for column, header in enumerate(headers):
        worksheet.write(
            0,
            column,
            header,
            header_fmt,
        )

    worksheet.autofilter(
        0,
        0,
        len(rows),
        len(headers) - 1,
    )

    widths = [
        13, 22, 40, 38, 50, 12,
        38, 38, 21, 23, 22, 24,
        23, 25, 16, 32, 12, 12,
    ]

    for column, width in enumerate(widths):
        worksheet.set_column(
            column,
            column,
            width,
        )

    worksheet.set_column(
        17,
        17,
        None,
        None,
        {"hidden": True},
    )

    worksheet.set_row(0, 34)

    for row_index, row in enumerate(
        rows,
        start=1,
    ):
        excel_row = row_index + 1

        worksheet.set_row(
            row_index,
            125,
        )

        values = [
            row["audit_id"],
            row["dataset"],
            row["sample_id"],
            "",
            row["source_text"],
            TYPE_ZH[row["claim_type"]],
            row["positive_claim"],
            row["counterfactual_claim"],
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            row["image_original_path"],
        ]

        center_columns = {
            0, 1, 5, 8, 9, 10,
            11, 12, 13, 14, 16,
        }

        for column, value in enumerate(values):
            worksheet.write(
                row_index,
                column,
                value,
                (
                    center_fmt
                    if column in center_columns
                    else text_fmt
                ),
            )

        formula = (
            f'=IF(COUNTA(I{excel_row}:N{excel_row})<6,"",'
            f'IF(AND('
            f'I{excel_row}="是",'
            f'J{excel_row}="支持",'
            f'K{excel_row}="是",'
            f'L{excel_row}="是",'
            f'M{excel_row}="是",'
            f'N{excel_row}="不支持"'
            f'),"有效",'
            f'IF(OR('
            f'I{excel_row}="不确定",'
            f'J{excel_row}="不确定",'
            f'K{excel_row}="不确定",'
            f'L{excel_row}="不确定",'
            f'M{excel_row}="不确定",'
            f'N{excel_row}="不确定"'
            f'),"不确定","无效")))'
        )

        worksheet.write_formula(
            row_index,
            14,
            formula,
            center_fmt,
        )

        image_path = Path(
            row["image_local_path"]
        )

        width, height = image_dimensions(
            image_path
        )

        scale = min(
            260 / max(width, 1),
            155 / max(height, 1),
            1.0,
        )

        worksheet.insert_image(
            row_index,
            3,
            str(image_path),
            {
                "x_scale": scale,
                "y_scale": scale,
                "x_offset": 5,
                "y_offset": 5,
                "object_position": 1,
                "description": row["audit_id"],
            },
        )

    yes_no_unknown = {
        "validate": "list",
        "source": [
            "是",
            "否",
            "不确定",
        ],
    }

    support_options = {
        "validate": "list",
        "source": [
            "支持",
            "不支持",
            "不确定",
        ],
    }

    for column in [
        8,
        10,
        11,
        12,
    ]:
        worksheet.data_validation(
            1,
            column,
            len(rows),
            column,
            yes_no_unknown,
        )

    for column in [
        9,
        13,
    ]:
        worksheet.data_validation(
            1,
            column,
            len(rows),
            column,
            support_options,
        )

    worksheet.conditional_format(
        1,
        14,
        len(rows),
        14,
        {
            "type": "text",
            "criteria": "containing",
            "value": "有效",
            "format": valid_fmt,
        },
    )

    worksheet.conditional_format(
        1,
        14,
        len(rows),
        14,
        {
            "type": "text",
            "criteria": "containing",
            "value": "无效",
            "format": invalid_fmt,
        },
    )

    worksheet.conditional_format(
        1,
        14,
        len(rows),
        14,
        {
            "type": "text",
            "criteria": "containing",
            "value": "不确定",
            "format": uncertain_fmt,
        },
    )

    # ==============================================================
    # 中文填写说明
    # ==============================================================

    guide = workbook.add_worksheet("填写说明")
    guide.hide_gridlines(2)

    guide.set_column("A:A", 28)
    guide.set_column("B:B", 100)

    guide.merge_range(
        "A1:B1",
        "VCVT 反事实声明对人工评估说明",
        title_fmt,
    )

    guide.set_row(0, 32)

    instructions = [
        (
            "评估范围",
            "仅评估颜色、数量、动作、关系四类反事实声明，"
            "实体声明已自动过滤。",
        ),
        (
            "正声明是否来自源句",
            "是：英文源句明确表达或可靠蕴含；"
            "否：正声明增加、修改或违背源句；"
            "不确定：无法判断。",
        ),
        (
            "正声明是否被图片支持",
            "支持：图片明确支持；"
            "不支持：图片明确冲突；"
            "不确定：图片无法确认或反驳。",
        ),
        (
            "反事实是否自然通顺",
            "是：语法自然、清晰且可理解；"
            "否：残缺、语法错误或语义混乱；"
            "不确定：无法判断。",
        ),
        (
            "是否只改变一个视觉要素",
            "是：只修改一个颜色、数量、动作或关系要素；"
            "否：同时修改多个要素或大幅改写。",
        ),
        (
            "是否保持同一声明类型",
            "是：正声明与反事实声明属于同一类型；"
            "否：反事实改变成另一种语义类型。",
        ),
        (
            "反事实是否被图片支持",
            "有效反事实的预期结果是不支持。"
            "看不清或无法判断时标不确定，不要标为不支持。",
        ),
        (
            "自动联合判定",
            "只有同时满足：来自源句=是、"
            "正声明图片支持=支持、"
            "反事实自然=是、"
            "最小改变=是、"
            "同类型=是、"
            "反事实图片支持=不支持，"
            "才自动判定为有效。",
        ),
        (
            "标注要求",
            "只查看英文源句和图片，不查看目标语言译文；"
            "不要推测图片中不可见的身份、意图、原因或事件。",
        ),
    ]

    for row_index, (
        title,
        description,
    ) in enumerate(
        instructions,
        start=1,
    ):
        guide.write(
            row_index,
            0,
            title,
            section_fmt,
        )

        guide.write(
            row_index,
            1,
            description,
            text_fmt,
        )

        guide.set_row(
            row_index,
            48,
        )

    # ==============================================================
    # 自动统计页
    # ==============================================================

    summary = workbook.add_worksheet(
        "统计结果"
    )

    summary.hide_gridlines(2)

    summary.set_column("A:A", 34)
    summary.set_column("B:B", 18)
    summary.set_column("D:D", 24)
    summary.set_column("E:E", 14)
    summary.set_column("F:F", 18)

    summary.merge_range(
        "A1:B1",
        "总体人工评估指标",
        title_fmt,
    )

    summary.write_row(
        "A2",
        [
            "指标",
            "结果",
        ],
        header_fmt,
    )

    last_excel_row = len(rows) + 1
    data_sheet = "'反事实声明人工评估'"

    metrics = [
        (
            "总抽样反事实对数",
            (
                f'=COUNTA('
                f'{data_sheet}!$A$2:$A${last_excel_row})'
            ),
            center_fmt,
        ),
        (
            "已完成联合判定数",
            (
                f'=COUNTIF('
                f'{data_sheet}!$O$2:$O${last_excel_row},'
                f'"<>")'
            ),
            center_fmt,
        ),
        (
            "正声明源句忠实率",
            (
                f'=IFERROR('
                f'COUNTIF({data_sheet}!$I$2:$I${last_excel_row},"是")/'
                f'(COUNTIF({data_sheet}!$I$2:$I${last_excel_row},"是")+'
                f'COUNTIF({data_sheet}!$I$2:$I${last_excel_row},"否")),'
                f'"")'
            ),
            percent_fmt,
        ),
        (
            "正声明图片支持率",
            (
                f'=IFERROR('
                f'COUNTIF({data_sheet}!$J$2:$J${last_excel_row},"支持")/'
                f'(COUNTIF({data_sheet}!$J$2:$J${last_excel_row},"支持")+'
                f'COUNTIF({data_sheet}!$J$2:$J${last_excel_row},"不支持")),'
                f'"")'
            ),
            percent_fmt,
        ),
        (
            "反事实自然通顺率",
            (
                f'=IFERROR('
                f'COUNTIF({data_sheet}!$K$2:$K${last_excel_row},"是")/'
                f'(COUNTIF({data_sheet}!$K$2:$K${last_excel_row},"是")+'
                f'COUNTIF({data_sheet}!$K$2:$K${last_excel_row},"否")),'
                f'"")'
            ),
            percent_fmt,
        ),
        (
            "最小单要素改变率",
            (
                f'=IFERROR('
                f'COUNTIF({data_sheet}!$L$2:$L${last_excel_row},"是")/'
                f'(COUNTIF({data_sheet}!$L$2:$L${last_excel_row},"是")+'
                f'COUNTIF({data_sheet}!$L$2:$L${last_excel_row},"否")),'
                f'"")'
            ),
            percent_fmt,
        ),
        (
            "同类型保持率",
            (
                f'=IFERROR('
                f'COUNTIF({data_sheet}!$M$2:$M${last_excel_row},"是")/'
                f'(COUNTIF({data_sheet}!$M$2:$M${last_excel_row},"是")+'
                f'COUNTIF({data_sheet}!$M$2:$M${last_excel_row},"否")),'
                f'"")'
            ),
            percent_fmt,
        ),
        (
            "反事实图片不支持率",
            (
                f'=IFERROR('
                f'COUNTIF({data_sheet}!$N$2:$N${last_excel_row},"不支持")/'
                f'(COUNTIF({data_sheet}!$N$2:$N${last_excel_row},"支持")+'
                f'COUNTIF({data_sheet}!$N$2:$N${last_excel_row},"不支持")),'
                f'"")'
            ),
            percent_fmt,
        ),
        (
            "联合有效反事实对比例",
            (
                f'=IFERROR('
                f'COUNTIF({data_sheet}!$O$2:$O${last_excel_row},"有效")/'
                f'COUNTA({data_sheet}!$A$2:$A${last_excel_row}),'
                f'"")'
            ),
            percent_fmt,
        ),
    ]

    for row_index, (
        name,
        formula,
        cell_format,
    ) in enumerate(
        metrics,
        start=2,
    ):
        summary.write(
            row_index,
            0,
            name,
            text_fmt,
        )

        summary.write_formula(
            row_index,
            1,
            formula,
            cell_format,
        )

    summary.write_row(
        "D2",
        [
            "声明类型",
            "抽样数",
            "联合有效率",
        ],
        header_fmt,
    )

    for excel_row, claim_type_zh in enumerate(
        [
            "颜色",
            "数量",
            "动作",
            "关系",
        ],
        start=3,
    ):
        summary.write(
            excel_row - 1,
            3,
            claim_type_zh,
            text_fmt,
        )

        summary.write_formula(
            excel_row - 1,
            4,
            (
                f'=COUNTIF('
                f'{data_sheet}!$F$2:$F${last_excel_row},'
                f'D{excel_row})'
            ),
            center_fmt,
        )

        summary.write_formula(
            excel_row - 1,
            5,
            (
                f'=IFERROR('
                f'COUNTIFS('
                f'{data_sheet}!$F$2:$F${last_excel_row},D{excel_row},'
                f'{data_sheet}!$O$2:$O${last_excel_row},"有效")/'
                f'COUNTIF('
                f'{data_sheet}!$F$2:$F${last_excel_row},D{excel_row}),'
                f'"")'
            ),
            percent_fmt,
        )

    workbook.close()


def write_sample_jsonl(
    rows: List[Dict[str, Any]],
    path: Path,
) -> None:
    with path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        for row in rows:
            payload = {
                key: value
                for key, value in row.items()
                if key != "image_local_path"
            }

            handle.write(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                )
                + "\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help=(
            "数据集名称=/path/to/pairs.full.jsonl"
        ),
    )

    parser.add_argument(
        "--image-root",
        action="append",
        required=True,
        help=(
            "数据集名称=/path/to/images"
        ),
    )

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    parser.add_argument(
        "--n-per-dataset",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20260714,
    )

    args = parser.parse_args()

    pair_paths = dict(
        parse_named_path(value)
        for value in args.input
    )

    image_roots = dict(
        parse_named_path(value)
        for value in args.image_root
    )

    if set(pair_paths) != set(image_roots):
        raise RuntimeError(
            "--input与--image-root的数据集名称必须完全一致。\n"
            f"input={sorted(pair_paths)}\n"
            f"image_root={sorted(image_roots)}"
        )

    output_dir = Path(
        args.output_dir
    ).expanduser().resolve()

    image_dir = output_dir / "images"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rng = random.Random(args.seed)

    sampled: List[Dict[str, Any]] = []
    parse_audits = []

    for dataset in pair_paths:
        if not pair_paths[dataset].is_file():
            raise FileNotFoundError(
                pair_paths[dataset]
            )

        pairs, audit = prepare_pairs(
            dataset,
            pair_paths[dataset],
            image_roots[dataset],
        )

        parse_audits.append(audit)

        pairs = one_pair_per_source(
            pairs,
            rng,
        )

        selected = balanced_type_sample(
            pairs,
            args.n_per_dataset,
            rng,
        )

        sampled.extend(selected)

        print(
            f"[SAMPLED] {dataset}: "
            f"{len(selected)}/{len(pairs)} "
            "unique-source pairs"
        )

        print(
            "[TYPE COUNTS]",
            dict(Counter(
                row["claim_type"]
                for row in selected
            )),
        )

    rng.shuffle(sampled)

    final_rows = []

    for index, row in enumerate(
        sampled,
        1,
    ):
        audit_id = f"CF{index:04d}"

        local_image = copy_image(
            Path(row["image_path"]),
            image_dir,
            audit_id,
        )

        final_rows.append({
            **row,
            "audit_id": audit_id,
            "image_original_path": (
                row["image_path"]
            ),
            "image_local_path": str(
                local_image
            ),
        })

    output_xlsx = (
        output_dir
        / "反事实声明人工评估_中文含图片.xlsx"
    )

    write_workbook(
        final_rows,
        output_xlsx,
    )

    sample_jsonl = (
        output_dir
        / "counterfactual_pair_sample.jsonl"
    )

    write_sample_jsonl(
        final_rows,
        sample_jsonl,
    )

    summary = {
        "seed": args.seed,
        "n_per_dataset": args.n_per_dataset,
        "total": len(final_rows),
        "dataset_counts": dict(Counter(
            row["dataset"]
            for row in final_rows
        )),
        "claim_type_counts": dict(Counter(
            row["claim_type"]
            for row in final_rows
        )),
        "parse_audits": parse_audits,
    }

    summary_path = (
        output_dir
        / "sampling_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 100)
    print("[DONE]")
    print(f"[XLSX] {output_xlsx}")
    print(f"[SAMPLE JSONL] {sample_jsonl}")
    print(f"[SUMMARY] {summary_path}")
    print(f"[TOTAL] {len(final_rows)}")
    print(
        "[DATASET COUNTS]",
        summary["dataset_counts"],
    )
    print(
        "[TYPE COUNTS]",
        summary["claim_type_counts"],
    )
    print("=" * 100)


if __name__ == "__main__":
    main()
