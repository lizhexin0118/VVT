#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import struct
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

ALLOWED_TYPES = {
    "color",
    "quantity",
    "action",
    "relation",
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
    "pair_id",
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
    "input_text",
]

IMAGE_KEYS = [
    "image_path",
    "img_path",
    "image_file",
    "image_filename",
    "image",
    "img",
    "image_name",
]

POSITIVE_KEYS = [
    "positive_claim",
    "positive_claim_text",
    "supported_claim",
    "supported_claim_text",
    "claim_positive",
    "claim_pos",
    "pos_claim",
    "pos_text",
    "true_claim",
    "original_claim",
    "claim_plus",
    "c_plus",
    "c_pos",
    "positive_statement",
    "positive",
]

NEGATIVE_KEYS = [
    "counterfactual_claim",
    "counterfactual_claim_text",
    "counterfactual_text",
    "negative_claim",
    "negative_claim_text",
    "negative_text",
    "unsupported_claim",
    "unsupported_claim_text",
    "claim_negative",
    "claim_neg",
    "neg_claim",
    "neg_text",
    "false_claim",
    "wrong_claim",
    "corrupted_claim",
    "claim_minus",
    "c_minus",
    "c_neg",
    "counterfactual_statement",
    "negative",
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
    "claim_category",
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
    "content",
]


def xml_escape(value: Any) -> str:
    return html.escape(str(value or ""), quote=False)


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
    if value is None:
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

    if isinstance(value, dict):
        return value_to_text(value)

    return str(value or "").strip()


def get_sample_id(row: Dict[str, Any]) -> str:
    value = first_nonempty(row, ID_KEYS)

    if value is None:
        value = recursive_find(row, set(ID_KEYS))

    return (
        str(value or "")
        .split("::", 1)[0]
        .strip()
    )


def normalize_claim_type(value: str) -> str:
    text = (
        str(value or "")
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    if "colour" in text or "color" in text:
        return "color"

    if (
        "quantity" in text
        or "count" in text
        or "number" in text
        or "numeric" in text
    ):
        return "quantity"

    if "action" in text or "verb" in text:
        return "action"

    if (
        "relation" in text
        or "spatial" in text
        or "position" in text
    ):
        return "relation"

    return text


def get_claim_type(row: Dict[str, Any]) -> str:
    for key in TYPE_KEYS:
        value = row.get(key)

        if isinstance(value, str) and value.strip():
            normalized = normalize_claim_type(value)

            if normalized in ALLOWED_TYPES:
                return normalized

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
            normalized = normalize_claim_type(
                str(value)
            )

            if normalized in ALLOWED_TYPES:
                return normalized

    value = recursive_find(
        row,
        set(TYPE_KEYS),
    )

    return normalize_claim_type(
        str(value or "")
    )


def interpret_ab_label(value: Any) -> str:
    text = str(value or "").strip().upper()

    if text in {
        "A",
        "OPTION_A",
        "CLAIM_A",
        "FIRST",
        "0",
    }:
        return "A"

    if text in {
        "B",
        "OPTION_B",
        "CLAIM_B",
        "SECOND",
        "1",
    }:
        return "B"

    return ""


def get_positive_negative(
    row: Dict[str, Any],
) -> Tuple[str, str]:
    positive_value = first_nonempty(
        row,
        POSITIVE_KEYS,
    )

    if positive_value is None:
        positive_value = recursive_find(
            row,
            set(POSITIVE_KEYS),
        )

    negative_value = first_nonempty(
        row,
        NEGATIVE_KEYS,
    )

    if negative_value is None:
        negative_value = recursive_find(
            row,
            set(NEGATIVE_KEYS),
        )

    positive = value_to_text(positive_value)
    negative = value_to_text(negative_value)

    if positive and negative:
        return positive, negative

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


def get_source_key(row: Dict[str, Any]) -> str:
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


def get_image_id(sample_id: str) -> str:
    match = re.search(
        r"_img([^_:]+)(?:::.*)?$",
        sample_id,
    )

    return match.group(1) if match else ""


def image_index_keys(path: Path) -> set[str]:
    stem = path.stem

    keys = {
        stem,
        stem.lower(),
        stem.lstrip("0") or "0",
    }

    for number in re.findall(r"\d+", stem):
        keys.add(number)
        keys.add(number.lstrip("0") or "0")

    return keys


def build_image_index(
    image_root: Path,
) -> Dict[str, List[Path]]:
    if not image_root.is_dir():
        raise FileNotFoundError(
            f"图片目录不存在：{image_root}"
        )

    index: Dict[str, List[Path]] = defaultdict(list)
    count = 0

    for path in image_root.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue

        resolved = path.resolve()
        count += 1

        for key in image_index_keys(path):
            index[key].append(resolved)

    print(f"[IMAGE ROOT] {image_root}")
    print(f"[IMAGE FILES] {count}")

    if count == 0:
        raise RuntimeError(
            f"图片目录中没有JPG/PNG图片：{image_root}"
        )

    return index


def resolve_image(
    row: Dict[str, Any],
    image_root: Path,
    image_index: Dict[str, List[Path]],
) -> Path:
    raw_path = get_text(row, IMAGE_KEYS)

    if raw_path:
        path = Path(raw_path).expanduser()

        if path.is_file():
            return path.resolve()

        candidate = image_root / path.name

        if candidate.is_file():
            return candidate.resolve()

        matches = image_index.get(path.stem, [])

        if len(matches) == 1:
            return matches[0]

    sample_id = get_sample_id(row)

    if sample_id:
        exact_matches = image_index.get(
            sample_id,
            [],
        )

        if len(exact_matches) == 1:
            return exact_matches[0]

    image_id = get_image_id(sample_id)

    if image_id:
        matches = []

        for key in {
            image_id,
            image_id.lstrip("0") or "0",
        }:
            matches.extend(
                image_index.get(key, [])
            )

        matches = list(dict.fromkeys(matches))

        exact_suffix_matches = [
            path
            for path in matches
            if path.stem.endswith(
                f"_img{image_id}"
            )
        ]

        if len(exact_suffix_matches) == 1:
            return exact_suffix_matches[0]

        if len(matches) == 1:
            return matches[0]

    raise RuntimeError(
        f"无法唯一恢复图片：sample_id={sample_id}, "
        f"raw_image={raw_path}"
    )


def prepare_pairs(
    dataset: str,
    pair_path: Path,
    image_root: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw_rows = load_jsonl(pair_path)
    image_index = build_image_index(image_root)

    prepared: List[Dict[str, Any]] = []
    stats = Counter()
    first_errors = []

    for row_number, row in enumerate(
        raw_rows,
        1,
    ):
        claim_type = get_claim_type(row)

        if claim_type not in ALLOWED_TYPES:
            stats[
                f"过滤类型::{claim_type or 'UNKNOWN'}"
            ] += 1
            continue

        positive, negative = (
            get_positive_negative(row)
        )

        if not positive or not negative:
            stats["缺少正负声明"] += 1

            if len(first_errors) < 10:
                first_errors.append({
                    "row": row_number,
                    "sample_id": get_sample_id(row),
                    "reason": "无法识别正声明或反事实声明",
                    "keys": sorted(row.keys()),
                })

            continue

        try:
            image_path = resolve_image(
                row,
                image_root,
                image_index,
            )
        except Exception as exc:
            stats["图片无法匹配"] += 1

            if len(first_errors) < 10:
                first_errors.append({
                    "row": row_number,
                    "sample_id": get_sample_id(row),
                    "reason": str(exc),
                })

            continue

        prepared.append({
            "dataset": dataset,
            "sample_id": get_sample_id(row),
            "source_key": get_source_key(row),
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
            f"有效类型::{claim_type}"
        ] += 1

    unique: Dict[
        Tuple[str, str, str],
        Dict[str, Any],
    ] = {}

    for row in prepared:
        key = (
            row["source_key"],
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
        "pair_file": str(pair_path),
        "image_root": str(image_root),
        "raw_rows": len(raw_rows),
        "parsed_unique_fourtype_pairs": len(prepared),
        "stats": dict(stats),
        "first_errors": first_errors,
    }

    print("=" * 100)
    print(f"[DATASET] {dataset}")
    print(f"[RAW ROWS] {len(raw_rows)}")
    print(
        "[PARSED UNIQUE FOUR-TYPE PAIRS]",
        len(prepared),
    )
    print("[TYPE COUNTS]", dict(Counter(
        row["claim_type"]
        for row in prepared
    )))
    print("[OTHER STATS]", dict(stats))
    print("=" * 100)

    if not prepared:
        raise RuntimeError(
            f"{dataset}未解析出有效的四类反事实声明对。\n"
            + json.dumps(
                first_errors,
                ensure_ascii=False,
                indent=2,
            )
        )

    return prepared, audit


def one_pair_per_source(
    rows: List[Dict[str, Any]],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    shuffled = list(rows)
    rng.shuffle(shuffled)

    selected = []
    used = set()

    for row in shuffled:
        source_key = row["source_key"]

        if source_key in used:
            continue

        used.add(source_key)
        selected.append(row)

    return selected


def balanced_sample(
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
        groups[row["claim_type"]].append(row)

    for values in groups.values():
        rng.shuffle(values)

    selected = []
    quota = sample_size // 4

    for claim_type in [
        "color",
        "quantity",
        "action",
        "relation",
    ]:
        take = min(
            quota,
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
            :sample_size - len(selected)
        ]
    )

    if len(selected) < sample_size:
        raise RuntimeError(
            f"只能获得{len(selected)}个唯一source反事实对，"
            f"不足{sample_size}个。"
        )

    rng.shuffle(selected)

    return selected


def parse_named_path(
    value: str,
) -> Tuple[str, Path]:
    if "=" not in value:
        raise ValueError(
            f"参数必须是 数据集名称=/路径：{value}"
        )

    name, raw_path = value.split("=", 1)

    return (
        name.strip(),
        Path(raw_path).expanduser().resolve(),
    )


def image_size(path: Path) -> Tuple[int, int]:
    suffix = path.suffix.lower()

    if suffix == ".png":
        with path.open("rb") as handle:
            header = handle.read(24)

        if header.startswith(
            b"\x89PNG\r\n\x1a\n"
        ):
            width, height = struct.unpack(
                ">II",
                header[16:24],
            )
            return width, height

    if suffix in {".jpg", ".jpeg"}:
        with path.open("rb") as handle:
            if handle.read(2) != b"\xff\xd8":
                return 1000, 700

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

                handle.seek(
                    max(length - 2, 0),
                    1,
                )

    return 1000, 700


def column_letter(index: int) -> str:
    result = ""

    while index:
        index, remainder = divmod(
            index - 1,
            26,
        )
        result = chr(
            65 + remainder
        ) + result

    return result


def inline_cell(
    ref: str,
    value: Any,
    style: int = 2,
) -> str:
    return (
        f'<c r="{ref}" s="{style}" t="inlineStr">'
        f'<is><t xml:space="preserve">'
        f'{xml_escape(value)}'
        f'</t></is></c>'
    )


def formula_cell(
    ref: str,
    formula: str,
    style: int = 3,
) -> str:
    return (
        f'<c r="{ref}" s="{style}">'
        f'<f>{xml_escape(formula)}</f>'
        f'<v></v></c>'
    )


def build_styles_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <numFmts count="0"/>
  <fonts count="4">
    <font>
      <sz val="11"/>
      <name val="Calibri"/>
      <family val="2"/>
    </font>
    <font>
      <b/>
      <color rgb="FFFFFFFF"/>
      <sz val="10"/>
      <name val="Microsoft YaHei"/>
    </font>
    <font>
      <sz val="10"/>
      <name val="Microsoft YaHei"/>
    </font>
    <font>
      <b/>
      <sz val="10"/>
      <name val="Microsoft YaHei"/>
    </font>
  </fonts>
  <fills count="4">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill>
      <patternFill patternType="solid">
        <fgColor rgb="FF1F4E78"/>
        <bgColor indexed="64"/>
      </patternFill>
    </fill>
    <fill>
      <patternFill patternType="solid">
        <fgColor rgb="FFD9EAF7"/>
        <bgColor indexed="64"/>
      </patternFill>
    </fill>
  </fills>
  <borders count="2">
    <border>
      <left/><right/><top/><bottom/><diagonal/>
    </border>
    <border>
      <left style="thin"><color rgb="FFB7B7B7"/></left>
      <right style="thin"><color rgb="FFB7B7B7"/></right>
      <top style="thin"><color rgb="FFB7B7B7"/></top>
      <bottom style="thin"><color rgb="FFB7B7B7"/></bottom>
      <diagonal/>
    </border>
  </borders>
  <cellStyleXfs count="1">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>
  </cellStyleXfs>
  <cellXfs count="7">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
    <xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0"
        applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1">
      <alignment horizontal="center" vertical="center" wrapText="1"/>
    </xf>
    <xf numFmtId="0" fontId="2" fillId="0" borderId="1" xfId="0"
        applyFont="1" applyBorder="1" applyAlignment="1">
      <alignment horizontal="left" vertical="center" wrapText="1"/>
    </xf>
    <xf numFmtId="0" fontId="2" fillId="0" borderId="1" xfId="0"
        applyFont="1" applyBorder="1" applyAlignment="1">
      <alignment horizontal="center" vertical="center" wrapText="1"/>
    </xf>
    <xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0"
        applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1">
      <alignment horizontal="center" vertical="center"/>
    </xf>
    <xf numFmtId="0" fontId="3" fillId="3" borderId="1" xfId="0"
        applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1">
      <alignment horizontal="left" vertical="center" wrapText="1"/>
    </xf>
    <xf numFmtId="10" fontId="2" fillId="0" borderId="1" xfId="0"
        applyNumberFormat="1" applyFont="1" applyBorder="1"
        applyAlignment="1">
      <alignment horizontal="center" vertical="center"/>
    </xf>
  </cellXfs>
  <cellStyles count="1">
    <cellStyle name="Normal" xfId="0" builtinId="0"/>
  </cellStyles>
  <dxfs count="0"/>
  <tableStyles count="0"
      defaultTableStyle="TableStyleMedium2"
      defaultPivotStyle="PivotStyleLight16"/>
</styleSheet>
"""


def build_main_sheet_xml(
    rows: List[Dict[str, Any]],
) -> str:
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

    widths = [
        13, 23, 42, 38, 52, 12,
        40, 40, 22, 23, 22, 25,
        23, 25, 16, 34, 12, 12,
    ]

    column_xml = []

    for index, width in enumerate(
        widths,
        start=1,
    ):
        hidden = ' hidden="1"' if index == 18 else ""

        column_xml.append(
            f'<col min="{index}" max="{index}" '
            f'width="{width}" customWidth="1"{hidden}/>'
        )

    sheet_rows = []

    header_cells = []

    for column, value in enumerate(
        headers,
        start=1,
    ):
        header_cells.append(
            inline_cell(
                f"{column_letter(column)}1",
                value,
                1,
            )
        )

    sheet_rows.append(
        '<row r="1" ht="30" customHeight="1">'
        + "".join(header_cells)
        + "</row>"
    )

    center_columns = {
        1, 2, 6, 9, 10, 11,
        12, 13, 14, 15, 17,
    }

    for row_index, row in enumerate(
        rows,
        start=2,
    ):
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
            row["image_path"],
        ]

        cells = []

        for column, value in enumerate(
            values,
            start=1,
        ):
            reference = (
                f"{column_letter(column)}"
                f"{row_index}"
            )

            if column == 15:
                formula = (
                    f'IF(COUNTA(I{row_index}:N{row_index})<6,"",'
                    f'IF(AND('
                    f'I{row_index}="是",'
                    f'J{row_index}="支持",'
                    f'K{row_index}="是",'
                    f'L{row_index}="是",'
                    f'M{row_index}="是",'
                    f'N{row_index}="不支持"'
                    f'),"有效",'
                    f'IF(OR('
                    f'I{row_index}="不确定",'
                    f'J{row_index}="不确定",'
                    f'K{row_index}="不确定",'
                    f'L{row_index}="不确定",'
                    f'M{row_index}="不确定",'
                    f'N{row_index}="不确定"'
                    f'),"不确定","无效")))'
                )

                cells.append(
                    formula_cell(
                        reference,
                        formula,
                        3,
                    )
                )
            else:
                style = (
                    3
                    if column in center_columns
                    else 2
                )

                cells.append(
                    inline_cell(
                        reference,
                        value,
                        style,
                    )
                )

        sheet_rows.append(
            f'<row r="{row_index}" '
            f'ht="125" customHeight="1">'
            + "".join(cells)
            + "</row>"
        )

    last_row = len(rows) + 1

    yes_no_formula = (
        "&quot;是,否,不确定&quot;"
    )

    support_formula = (
        "&quot;支持,不支持,不确定&quot;"
    )

    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet
  xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
  xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <dimension ref="A1:R{last_row}"/>
  <sheetViews>
    <sheetView workbookViewId="0">
      <pane ySplit="1" topLeftCell="A2"
            activePane="bottomLeft" state="frozen"/>
    </sheetView>
  </sheetViews>
  <sheetFormatPr defaultRowHeight="15"/>
  <cols>
    {''.join(column_xml)}
  </cols>
  <sheetData>
    {''.join(sheet_rows)}
  </sheetData>
  <autoFilter ref="A1:R{last_row}"/>
  <dataValidations count="2">
    <dataValidation type="list" allowBlank="1"
        showErrorMessage="1"
        errorTitle="无效选项"
        error="请从下拉菜单中选择固定选项"
        sqref="I2:I{last_row} K2:M{last_row}">
      <formula1>{yes_no_formula}</formula1>
    </dataValidation>
    <dataValidation type="list" allowBlank="1"
        showErrorMessage="1"
        errorTitle="无效选项"
        error="请从下拉菜单中选择固定选项"
        sqref="J2:J{last_row} N2:N{last_row}">
      <formula1>{support_formula}</formula1>
    </dataValidation>
  </dataValidations>
  <drawing r:id="rId1"/>
  <pageMargins left="0.7" right="0.7"
      top="0.75" bottom="0.75"
      header="0.3" footer="0.3"/>
</worksheet>
"""


def build_guide_sheet_xml() -> str:
    rows = [
        (
            "评估范围",
            "仅评估颜色、数量、动作、关系四类反事实声明。实体声明不进入本次人工评估。",
        ),
        (
            "正声明是否来自源句",
            "是：英文源句明确表达或可靠蕴含正声明；否：正声明增加、修改或违背源句；不确定：无法判断。",
        ),
        (
            "正声明是否被图片支持",
            "支持：图片明确支持正声明；不支持：图片明确冲突；不确定：图片无法确认或反驳。",
        ),
        (
            "反事实是否自然通顺",
            "是：反事实声明语法自然、清晰、可理解；否：残缺、语法错误或语义混乱；不确定：无法判断。",
        ),
        (
            "是否只改变一个视觉要素",
            "是：只修改一个颜色、数量、动作或关系要素；否：修改多个要素或大幅改写；不确定：无法判断。",
        ),
        (
            "是否保持同一声明类型",
            "是：正声明和反事实声明属于同一类型；否：反事实改变为另一类语义；不确定：无法判断。",
        ),
        (
            "反事实是否被图片支持",
            "有效反事实的预期标签为“不支持”。图片模糊、遮挡或无法判断时应选择“不确定”，不能直接标为“不支持”。",
        ),
        (
            "自动联合判定",
            "同时满足：来自源句=是、正声明图片支持=支持、反事实自然=是、单要素改变=是、同类型=是、反事实图片支持=不支持，才判定为有效。",
        ),
        (
            "标注要求",
            "只查看英文源句和图片，不查看目标语言译文；不要推测图片中不可见的身份、意图、原因或事件。",
        ),
        (
            "结果解释",
            "本次采用每个数据集100对、四类尽量均衡的分层抽样。总体结果应称为类型均衡的人工审计结果，并同时报告各类型结果。",
        ),
    ]

    sheet_rows = [
        '<row r="1" ht="32" customHeight="1">'
        + inline_cell(
            "A1",
            "VCVT反事实声明人工评估说明",
            4,
        )
        + "</row>"
    ]

    for row_index, (
        title,
        description,
    ) in enumerate(
        rows,
        start=2,
    ):
        sheet_rows.append(
            f'<row r="{row_index}" '
            f'ht="48" customHeight="1">'
            + inline_cell(
                f"A{row_index}",
                title,
                5,
            )
            + inline_cell(
                f"B{row_index}",
                description,
                2,
            )
            + "</row>"
        )

    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <dimension ref="A1:B{len(rows) + 1}"/>
  <sheetViews>
    <sheetView workbookViewId="0"/>
  </sheetViews>
  <sheetFormatPr defaultRowHeight="15"/>
  <cols>
    <col min="1" max="1" width="28" customWidth="1"/>
    <col min="2" max="2" width="100" customWidth="1"/>
  </cols>
  <sheetData>
    {''.join(sheet_rows)}
  </sheetData>
  <mergeCells count="1">
    <mergeCell ref="A1:B1"/>
  </mergeCells>
  <pageMargins left="0.7" right="0.7"
      top="0.75" bottom="0.75"
      header="0.3" footer="0.3"/>
</worksheet>
"""


def build_summary_sheet_xml(
    rows: List[Dict[str, Any]],
) -> str:
    last_row = len(rows) + 1
    sheet = "'反事实声明人工评估'"

    metrics = [
        (
            "总抽样反事实对数",
            f"COUNTA({sheet}!$A$2:$A${last_row})",
            3,
        ),
        (
            "已完成人工评估数",
            f'COUNTIF({sheet}!$O$2:$O${last_row},"<>")',
            3,
        ),
        (
            "正声明源句忠实率",
            (
                f'IFERROR('
                f'COUNTIF({sheet}!$I$2:$I${last_row},"是")/'
                f'(COUNTIF({sheet}!$I$2:$I${last_row},"是")+'
                f'COUNTIF({sheet}!$I$2:$I${last_row},"否")),"")'
            ),
            6,
        ),
        (
            "正声明图片支持率",
            (
                f'IFERROR('
                f'COUNTIF({sheet}!$J$2:$J${last_row},"支持")/'
                f'(COUNTIF({sheet}!$J$2:$J${last_row},"支持")+'
                f'COUNTIF({sheet}!$J$2:$J${last_row},"不支持")),"")'
            ),
            6,
        ),
        (
            "反事实自然通顺率",
            (
                f'IFERROR('
                f'COUNTIF({sheet}!$K$2:$K${last_row},"是")/'
                f'(COUNTIF({sheet}!$K$2:$K${last_row},"是")+'
                f'COUNTIF({sheet}!$K$2:$K${last_row},"否")),"")'
            ),
            6,
        ),
        (
            "最小单要素改变率",
            (
                f'IFERROR('
                f'COUNTIF({sheet}!$L$2:$L${last_row},"是")/'
                f'(COUNTIF({sheet}!$L$2:$L${last_row},"是")+'
                f'COUNTIF({sheet}!$L$2:$L${last_row},"否")),"")'
            ),
            6,
        ),
        (
            "同类型保持率",
            (
                f'IFERROR('
                f'COUNTIF({sheet}!$M$2:$M${last_row},"是")/'
                f'(COUNTIF({sheet}!$M$2:$M${last_row},"是")+'
                f'COUNTIF({sheet}!$M$2:$M${last_row},"否")),"")'
            ),
            6,
        ),
        (
            "反事实图片不支持率",
            (
                f'IFERROR('
                f'COUNTIF({sheet}!$N$2:$N${last_row},"不支持")/'
                f'(COUNTIF({sheet}!$N$2:$N${last_row},"支持")+'
                f'COUNTIF({sheet}!$N$2:$N${last_row},"不支持")),"")'
            ),
            6,
        ),
        (
            "联合有效反事实对比例",
            (
                f'IFERROR('
                f'COUNTIF({sheet}!$O$2:$O${last_row},"有效")/'
                f'COUNTA({sheet}!$A$2:$A${last_row}),"")'
            ),
            6,
        ),
    ]

    sheet_rows = [
        '<row r="1" ht="32" customHeight="1">'
        + inline_cell(
            "A1",
            "总体人工评估指标",
            4,
        )
        + "</row>",
        '<row r="2">'
        + inline_cell("A2", "指标", 1)
        + inline_cell("B2", "结果", 1)
        + inline_cell("D2", "声明类型", 1)
        + inline_cell("E2", "抽样数", 1)
        + inline_cell("F2", "联合有效率", 1)
        + "</row>",
    ]

    for excel_row, (
        name,
        formula,
        style,
    ) in enumerate(
        metrics,
        start=3,
    ):
        sheet_rows.append(
            f'<row r="{excel_row}">'
            + inline_cell(
                f"A{excel_row}",
                name,
                2,
            )
            + formula_cell(
                f"B{excel_row}",
                formula,
                style,
            )
            + "</row>"
        )

    for excel_row, claim_type in enumerate(
        ["颜色", "数量", "动作", "关系"],
        start=3,
    ):
        sample_formula = (
            f'COUNTIF('
            f'{sheet}!$F$2:$F${last_row},'
            f'D{excel_row})'
        )

        valid_formula = (
            f'IFERROR('
            f'COUNTIFS('
            f'{sheet}!$F$2:$F${last_row},D{excel_row},'
            f'{sheet}!$O$2:$O${last_row},"有效")/'
            f'COUNTIF('
            f'{sheet}!$F$2:$F${last_row},D{excel_row}),'
            f'"")'
        )

        sheet_rows.append(
            f'<row r="{excel_row}">'
            + inline_cell(
                f"D{excel_row}",
                claim_type,
                2,
            )
            + formula_cell(
                f"E{excel_row}",
                sample_formula,
                3,
            )
            + formula_cell(
                f"F{excel_row}",
                valid_formula,
                6,
            )
            + "</row>"
        )

    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <dimension ref="A1:F11"/>
  <sheetViews>
    <sheetView workbookViewId="0"/>
  </sheetViews>
  <sheetFormatPr defaultRowHeight="20"/>
  <cols>
    <col min="1" max="1" width="34" customWidth="1"/>
    <col min="2" max="2" width="18" customWidth="1"/>
    <col min="3" max="3" width="4" customWidth="1"/>
    <col min="4" max="4" width="20" customWidth="1"/>
    <col min="5" max="5" width="14" customWidth="1"/>
    <col min="6" max="6" width="18" customWidth="1"/>
  </cols>
  <sheetData>
    {''.join(sheet_rows)}
  </sheetData>
  <mergeCells count="1">
    <mergeCell ref="A1:B1"/>
  </mergeCells>
  <pageMargins left="0.7" right="0.7"
      top="0.75" bottom="0.75"
      header="0.3" footer="0.3"/>
</worksheet>
"""


def build_drawing_xml(
    rows: List[Dict[str, Any]],
) -> Tuple[str, str]:
    anchors = []
    relationships = []

    for index, row in enumerate(
        rows,
        start=1,
    ):
        image_path = Path(row["image_path"])
        width, height = image_size(image_path)

        scale = min(
            260 / max(width, 1),
            155 / max(height, 1),
            1.0,
        )

        display_width = int(width * scale)
        display_height = int(height * scale)

        cx = display_width * 9525
        cy = display_height * 9525

        drawing_row = index

        anchors.append(f"""
<xdr:oneCellAnchor>
  <xdr:from>
    <xdr:col>3</xdr:col>
    <xdr:colOff>47625</xdr:colOff>
    <xdr:row>{drawing_row}</xdr:row>
    <xdr:rowOff>47625</xdr:rowOff>
  </xdr:from>
  <xdr:ext cx="{cx}" cy="{cy}"/>
  <xdr:pic>
    <xdr:nvPicPr>
      <xdr:cNvPr id="{index}" name="图片{index}"/>
      <xdr:cNvPicPr>
        <a:picLocks noChangeAspect="1"/>
      </xdr:cNvPicPr>
    </xdr:nvPicPr>
    <xdr:blipFill>
      <a:blip r:embed="rId{index}"/>
      <a:stretch><a:fillRect/></a:stretch>
    </xdr:blipFill>
    <xdr:spPr>
      <a:xfrm>
        <a:off x="0" y="0"/>
        <a:ext cx="{cx}" cy="{cy}"/>
      </a:xfrm>
      <a:prstGeom prst="rect">
        <a:avLst/>
      </a:prstGeom>
    </xdr:spPr>
  </xdr:pic>
  <xdr:clientData/>
</xdr:oneCellAnchor>
""")

        extension = image_path.suffix.lower().lstrip(".")

        relationships.append(
            f'<Relationship Id="rId{index}" '
            f'Type="http://schemas.openxmlformats.org/'
            f'officeDocument/2006/relationships/image" '
            f'Target="../media/image{index}.{extension}"/>'
        )

    drawing_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<xdr:wsDr
  xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"
  xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
  xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  {''.join(anchors)}
</xdr:wsDr>
"""

    drawing_rels = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  {''.join(relationships)}
</Relationships>
"""

    return drawing_xml, drawing_rels


def write_xlsx(
    rows: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    drawing_xml, drawing_rels = (
        build_drawing_xml(rows)
    )

    now = datetime.now(
        timezone.utc
    ).replace(
        microsecond=0
    ).isoformat().replace(
        "+00:00",
        "Z",
    )

    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="jpg" ContentType="image/jpeg"/>
  <Default Extension="jpeg" ContentType="image/jpeg"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/xl/workbook.xml"
      ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml"
      ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet2.xml"
      ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet3.xml"
      ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/styles.xml"
      ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
  <Override PartName="/xl/drawings/drawing1.xml"
      ContentType="application/vnd.openxmlformats-officedocument.drawing+xml"/>
  <Override PartName="/docProps/core.xml"
      ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml"
      ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>
"""

    package_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
      Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
      Target="xl/workbook.xml"/>
  <Relationship Id="rId2"
      Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties"
      Target="docProps/core.xml"/>
  <Relationship Id="rId3"
      Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties"
      Target="docProps/app.xml"/>
</Relationships>
"""

    workbook_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook
  xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
  xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <bookViews>
    <workbookView xWindow="0" yWindow="0"
        windowWidth="24000" windowHeight="15000"/>
  </bookViews>
  <sheets>
    <sheet name="反事实声明人工评估" sheetId="1" r:id="rId1"/>
    <sheet name="填写说明" sheetId="2" r:id="rId2"/>
    <sheet name="统计结果" sheetId="3" r:id="rId3"/>
  </sheets>
  <calcPr calcId="191029"
      fullCalcOnLoad="1"
      forceFullCalc="1"/>
</workbook>
"""

    workbook_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
      Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"
      Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2"
      Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"
      Target="worksheets/sheet2.xml"/>
  <Relationship Id="rId3"
      Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"
      Target="worksheets/sheet3.xml"/>
  <Relationship Id="rId4"
      Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles"
      Target="styles.xml"/>
</Relationships>
"""

    sheet1_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
      Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing"
      Target="../drawings/drawing1.xml"/>
</Relationships>
"""

    core_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties
  xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
  xmlns:dc="http://purl.org/dc/elements/1.1/"
  xmlns:dcterms="http://purl.org/dc/terms/"
  xmlns:dcmitype="http://purl.org/dc/dcmitype/"
  xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>VCVT反事实声明人工评估</dc:title>
  <dc:creator>VCVT</dc:creator>
  <cp:lastModifiedBy>VCVT</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>
  <dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>
</cp:coreProperties>
"""

    app_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties
  xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
  xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Microsoft Excel Compatible</Application>
  <DocSecurity>0</DocSecurity>
  <ScaleCrop>false</ScaleCrop>
  <HeadingPairs>
    <vt:vector size="2" baseType="variant">
      <vt:variant><vt:lpstr>工作表</vt:lpstr></vt:variant>
      <vt:variant><vt:i4>3</vt:i4></vt:variant>
    </vt:vector>
  </HeadingPairs>
  <TitlesOfParts>
    <vt:vector size="3" baseType="lpstr">
      <vt:lpstr>反事实声明人工评估</vt:lpstr>
      <vt:lpstr>填写说明</vt:lpstr>
      <vt:lpstr>统计结果</vt:lpstr>
    </vt:vector>
  </TitlesOfParts>
</Properties>
"""

    with zipfile.ZipFile(
        output_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:
        archive.writestr(
            "[Content_Types].xml",
            content_types,
        )
        archive.writestr(
            "_rels/.rels",
            package_rels,
        )
        archive.writestr(
            "xl/workbook.xml",
            workbook_xml,
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            workbook_rels,
        )
        archive.writestr(
            "xl/styles.xml",
            build_styles_xml(),
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            build_main_sheet_xml(rows),
        )
        archive.writestr(
            "xl/worksheets/sheet2.xml",
            build_guide_sheet_xml(),
        )
        archive.writestr(
            "xl/worksheets/sheet3.xml",
            build_summary_sheet_xml(rows),
        )
        archive.writestr(
            "xl/worksheets/_rels/sheet1.xml.rels",
            sheet1_rels,
        )
        archive.writestr(
            "xl/drawings/drawing1.xml",
            drawing_xml,
        )
        archive.writestr(
            "xl/drawings/_rels/drawing1.xml.rels",
            drawing_rels,
        )
        archive.writestr(
            "docProps/core.xml",
            core_xml,
        )
        archive.writestr(
            "docProps/app.xml",
            app_xml,
        )

        for index, row in enumerate(
            rows,
            start=1,
        ):
            image_path = Path(row["image_path"])
            extension = (
                image_path.suffix
                .lower()
                .lstrip(".")
            )

            archive.write(
                image_path,
                f"xl/media/image{index}.{extension}",
            )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="数据集名称=/path/to/pairs.full.jsonl",
    )

    parser.add_argument(
        "--image-root",
        action="append",
        required=True,
        help="数据集名称=/path/to/image/root",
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
            "--input与--image-root中的数据集名称必须一致。\n"
            f"input={sorted(pair_paths)}\n"
            f"image_root={sorted(image_roots)}"
        )

    output_dir = Path(
        args.output_dir
    ).expanduser().resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rng = random.Random(args.seed)

    sampled_rows: List[Dict[str, Any]] = []
    parse_audits = []

    for dataset in pair_paths:
        pair_path = pair_paths[dataset]
        image_root = image_roots[dataset]

        if not pair_path.is_file():
            raise FileNotFoundError(pair_path)

        pairs, audit = prepare_pairs(
            dataset,
            pair_path,
            image_root,
        )

        parse_audits.append(audit)

        unique_source_pairs = (
            one_pair_per_source(
                pairs,
                rng,
            )
        )

        selected = balanced_sample(
            unique_source_pairs,
            args.n_per_dataset,
            rng,
        )

        sampled_rows.extend(selected)

        print(
            f"[SAMPLED] {dataset}: "
            f"{len(selected)}/"
            f"{len(unique_source_pairs)}"
        )

        print(
            "[SAMPLED TYPE COUNTS]",
            dict(Counter(
                row["claim_type"]
                for row in selected
            )),
        )

    rng.shuffle(sampled_rows)

    for index, row in enumerate(
        sampled_rows,
        start=1,
    ):
        row["audit_id"] = f"CF{index:04d}"

    output_xlsx = (
        output_dir
        / "反事实声明人工评估_中文含图片.xlsx"
    )

    write_xlsx(
        sampled_rows,
        output_xlsx,
    )

    sample_jsonl = (
        output_dir
        / "counterfactual_pair_sample.jsonl"
    )

    with sample_jsonl.open(
        "w",
        encoding="utf-8",
    ) as handle:
        for row in sampled_rows:
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = {
        "seed": args.seed,
        "sampling_strategy": (
            "Each dataset samples 100 unique source-image "
            "pairs with approximately balanced color, quantity, "
            "action, and relation types."
        ),
        "n_per_dataset": args.n_per_dataset,
        "total": len(sampled_rows),
        "dataset_counts": dict(Counter(
            row["dataset"]
            for row in sampled_rows
        )),
        "claim_type_counts": dict(Counter(
            row["claim_type"]
            for row in sampled_rows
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
    print("[XLSX]", output_xlsx)
    print("[SAMPLE JSONL]", sample_jsonl)
    print("[SUMMARY]", summary_path)
    print("[TOTAL]", len(sampled_rows))
    print(
        "[DATASET COUNTS]",
        summary["dataset_counts"],
    )
    print(
        "[CLAIM TYPE COUNTS]",
        summary["claim_type_counts"],
    )
    print("=" * 100)


if __name__ == "__main__":
    main()
