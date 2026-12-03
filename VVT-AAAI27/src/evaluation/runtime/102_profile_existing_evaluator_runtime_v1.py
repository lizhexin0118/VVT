#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Profile an existing evaluator without modifying its inference logic.

The target evaluator must expose:
    generate_one(...)
    main()

Measured:
- generation latency with CUDA synchronization
- verification / translation latency for VCVT
- generated token counts
- CUDA peak allocated and reserved memory
- route-level latency
"""

import argparse
import csv
import functools
import importlib.util
import inspect
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSONL: {path}:{line_no}: {exc}"
                ) from exc
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract_text(result: Any) -> str:
    if isinstance(result, str):
        return result

    if isinstance(result, dict):
        for key in (
            "prediction",
            "text",
            "output",
            "generated_text",
            "translation",
        ):
            value = result.get(key)
            if isinstance(value, str):
                return value

    if isinstance(result, (list, tuple)):
        for value in result:
            if isinstance(value, str):
                return value
            if isinstance(value, dict):
                text = extract_text(value)
                if text:
                    return text

    return ""


def token_count(codec: Any, text: str) -> int:
    if not text or codec is None:
        return 0

    tokenizer = getattr(codec, "tokenizer", codec)

    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
        return len(ids)
    except Exception:
        pass

    try:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_attention_mask=False,
        )
        ids = encoded.get("input_ids", [])
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return len(ids)
    except Exception:
        return 0


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0

    values = sorted(values)

    if len(values) == 1:
        return float(values[0])

    position = (len(values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return float(values[lower])

    weight = position - lower
    return float(
        values[lower] * (1.0 - weight)
        + values[upper] * weight
    )


def summarize_values(values: List[float]) -> Dict[str, float]:
    if not values:
        return {
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "min": 0.0,
            "max": 0.0,
        }

    return {
        "mean": float(statistics.mean(values)),
        "std": float(statistics.pstdev(values))
        if len(values) > 1 else 0.0,
        "median": float(statistics.median(values)),
        "p95": percentile(values, 0.95),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def infer_max_new_tokens(
    bound_arguments: Dict[str, Any],
) -> Optional[int]:
    direct = bound_arguments.get("max_new_tokens")
    if direct is not None:
        try:
            return int(direct)
        except Exception:
            pass

    for object_name in ("args", "config"):
        obj = bound_arguments.get(object_name)
        if obj is None:
            continue

        value = getattr(obj, "max_new_tokens", None)
        if value is not None:
            try:
                return int(value)
            except Exception:
                pass

    return None


def get_codec(bound_arguments: Dict[str, Any]) -> Any:
    for key in ("processor", "tokenizer"):
        if key in bound_arguments:
            return bound_arguments[key]
    return None


def classify_route(
    prediction_row: Dict[str, Any],
    method: str,
) -> str:
    if method != "vcvt":
        return method

    claims = (
        prediction_row.get("claims")
        or prediction_row.get("visual_claims")
        or []
    )

    try:
        num_claims = int(
            prediction_row.get("num_claims", len(claims))
        )
    except Exception:
        num_claims = len(claims)

    mode = str(
        prediction_row.get("used_translation_mode", "")
    ).strip()

    if num_claims == 0:
        return "no_claim_text"

    if mode == "verified_evidence_translation":
        return "verified_evidence"

    return "rejected_claim_text"


class RuntimeRecorder:
    def __init__(
        self,
        method: str,
        warmup_samples: int,
        verify_max_new_tokens: int,
    ):
        self.method = method
        self.warmup_samples = warmup_samples
        self.verify_max_new_tokens = verify_max_new_tokens

        self.records: List[Dict[str, Any]] = []

        self.pending_verify_ms = 0.0
        self.pending_verify_tokens = 0
        self.pending_verify_calls = 0

        self.failed_calls = 0
        self.memory_reset_done = False

    def reset_pending(self) -> None:
        self.pending_verify_ms = 0.0
        self.pending_verify_tokens = 0
        self.pending_verify_calls = 0

    def classify_call(
        self,
        bound_arguments: Dict[str, Any],
    ) -> str:
        if self.method != "vcvt":
            return "translation"

        max_new_tokens = infer_max_new_tokens(bound_arguments)

        if max_new_tokens == self.verify_max_new_tokens:
            return "verification"

        return "translation"

    def record_success(
        self,
        call_kind: str,
        elapsed_ms: float,
        generated_tokens: int,
    ) -> None:
        if call_kind == "verification":
            self.pending_verify_ms += elapsed_ms
            self.pending_verify_tokens += generated_tokens
            self.pending_verify_calls += 1
            return

        sample_index = len(self.records) + 1
        total_ms = self.pending_verify_ms + elapsed_ms

        record = {
            "sample_index": sample_index,
            "verification_calls": self.pending_verify_calls,
            "verification_time_ms": self.pending_verify_ms,
            "translation_time_ms": elapsed_ms,
            "total_inference_time_ms": total_ms,
            "verification_output_tokens":
                self.pending_verify_tokens,
            "translation_output_tokens": generated_tokens,
            "total_output_tokens":
                self.pending_verify_tokens + generated_tokens,
            "is_warmup":
                sample_index <= self.warmup_samples,
        }

        self.records.append(record)
        self.reset_pending()

        if (
            sample_index == self.warmup_samples
            and torch.cuda.is_available()
        ):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self.memory_reset_done = True
            print(
                "[RUNTIME] warmup complete; "
                "CUDA peak-memory counters reset",
                flush=True,
            )


def import_target_module(path: Path):
    sys.path.insert(0, str(path.parent))

    module_name = (
        "runtime_target_"
        + path.stem.replace("-", "_").replace(".", "_")
    )

    spec = importlib.util.spec_from_file_location(
        module_name,
        str(path),
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import evaluator: {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        required=True,
        choices=["text_sft", "image_text_sft", "vcvt"],
    )
    parser.add_argument("--evaluator", required=True)
    parser.add_argument("--prediction-output", required=True)
    parser.add_argument("--profile-dir", required=True)
    parser.add_argument("--warmup-samples", type=int, default=20)
    parser.add_argument(
        "--verify-max-new-tokens",
        type=int,
        default=32,
    )
    parser.add_argument(
        "evaluator_args",
        nargs=argparse.REMAINDER,
    )
    args = parser.parse_args()

    evaluator = Path(args.evaluator).resolve()
    prediction_output = Path(
        args.prediction_output
    ).resolve()
    profile_dir = Path(args.profile_dir).resolve()
    profile_dir.mkdir(parents=True, exist_ok=True)

    if not evaluator.is_file():
        raise FileNotFoundError(
            f"Evaluator not found: {evaluator}"
        )

    forwarded_args = list(args.evaluator_args)
    if forwarded_args and forwarded_args[0] == "--":
        forwarded_args = forwarded_args[1:]

    module = import_target_module(evaluator)

    if not hasattr(module, "generate_one"):
        public_functions = sorted(
            name
            for name, value in vars(module).items()
            if callable(value) and not name.startswith("_")
        )
        raise RuntimeError(
            "Target evaluator has no generate_one(). "
            f"Available callables: {public_functions}"
        )

    if not hasattr(module, "main"):
        raise RuntimeError(
            f"Target evaluator has no main(): {evaluator}"
        )

    original_generate_one = module.generate_one
    original_signature = inspect.signature(
        original_generate_one
    )

    recorder = RuntimeRecorder(
        method=args.method,
        warmup_samples=args.warmup_samples,
        verify_max_new_tokens=args.verify_max_new_tokens,
    )

    @functools.wraps(original_generate_one)
    def profiled_generate_one(*call_args, **call_kwargs):
        try:
            bound = original_signature.bind_partial(
                *call_args,
                **call_kwargs,
            )
            bound_arguments = dict(bound.arguments)
        except Exception:
            bound_arguments = {}

        call_kind = recorder.classify_call(bound_arguments)
        codec = get_codec(bound_arguments)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()

        try:
            result = original_generate_one(
                *call_args,
                **call_kwargs,
            )
        except Exception:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            recorder.failed_calls += 1
            raise

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000.0

        generated_text = extract_text(result)
        generated_tokens = token_count(
            codec,
            generated_text,
        )

        recorder.record_success(
            call_kind=call_kind,
            elapsed_ms=elapsed_ms,
            generated_tokens=generated_tokens,
        )

        return result

    module.generate_one = profiled_generate_one

    print("=" * 88, flush=True)
    print("[RUNTIME PROFILE]", flush=True)
    print(f"method={args.method}", flush=True)
    print(f"evaluator={evaluator}", flush=True)
    print(
        f"prediction_output={prediction_output}",
        flush=True,
    )
    print(
        f"warmup_samples={args.warmup_samples}",
        flush=True,
    )
    print(
        f"verify_max_new_tokens="
        f"{args.verify_max_new_tokens}",
        flush=True,
    )
    print(
        f"physical_cuda_visible_devices="
        f"{os.environ.get('CUDA_VISIBLE_DEVICES', '')}",
        flush=True,
    )
    print("=" * 88, flush=True)

    sys.argv = [str(evaluator)] + forwarded_args
    module.main()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    if recorder.pending_verify_calls:
        raise RuntimeError(
            "VCVT ended with verification calls but no final "
            "translation call. "
            f"pending={recorder.pending_verify_calls}"
        )

    if not prediction_output.is_file():
        raise FileNotFoundError(
            "Prediction output was not created: "
            f"{prediction_output}"
        )

    prediction_rows = read_jsonl(prediction_output)

    if len(prediction_rows) != len(recorder.records):
        raise RuntimeError(
            "Prediction/runtime row mismatch: "
            f"predictions={len(prediction_rows)} "
            f"runtime_records={len(recorder.records)}. "
            "Check errors.jsonl and ensure fresh output files "
            "were used."
        )

    profiled_rows = []

    for runtime_row, prediction_row in zip(
        recorder.records,
        prediction_rows,
    ):
        row = dict(runtime_row)
        row["sample_id"] = str(
            prediction_row.get(
                "sample_id",
                prediction_row.get(
                    "base_sample_id",
                    f"row_{runtime_row['sample_index']:06d}",
                ),
            )
        )
        row["route"] = classify_route(
            prediction_row,
            args.method,
        )
        row["num_claims"] = prediction_row.get(
            "num_claims",
            len(
                prediction_row.get("claims")
                or prediction_row.get("visual_claims")
                or []
            ),
        )
        row["num_supported_claims"] = (
            prediction_row.get(
                "num_supported_claims",
                len(
                    prediction_row.get(
                        "supported_claims"
                    )
                    or []
                ),
            )
        )
        profiled_rows.append(row)

    measured_rows = [
        row
        for row in profiled_rows
        if not row["is_warmup"]
    ]

    if not measured_rows:
        raise RuntimeError(
            "No measured rows remain after warmup. "
            f"rows={len(profiled_rows)}, "
            f"warmup={args.warmup_samples}"
        )

    total_ms = [
        float(row["total_inference_time_ms"])
        for row in measured_rows
    ]
    verify_ms = [
        float(row["verification_time_ms"])
        for row in measured_rows
    ]
    translate_ms = [
        float(row["translation_time_ms"])
        for row in measured_rows
    ]

    total_seconds = sum(total_ms) / 1000.0
    total_tokens = sum(
        int(row["total_output_tokens"])
        for row in measured_rows
    )

    if torch.cuda.is_available():
        peak_allocated_gb = (
            torch.cuda.max_memory_allocated() / 1024**3
        )
        peak_reserved_gb = (
            torch.cuda.max_memory_reserved() / 1024**3
        )
        gpu_name = torch.cuda.get_device_name(0)
    else:
        peak_allocated_gb = 0.0
        peak_reserved_gb = 0.0
        gpu_name = "cpu"

    route_groups = defaultdict(list)
    for row in measured_rows:
        route_groups[row["route"]].append(row)

    route_summary = {}

    for route, rows in sorted(route_groups.items()):
        route_total = [
            float(row["total_inference_time_ms"])
            for row in rows
        ]
        route_verify = [
            float(row["verification_time_ms"])
            for row in rows
        ]
        route_translate = [
            float(row["translation_time_ms"])
            for row in rows
        ]

        route_summary[route] = {
            "n": len(rows),
            "share": len(rows) / len(measured_rows),
            "verification_calls_mean": float(
                statistics.mean(
                    int(row["verification_calls"])
                    for row in rows
                )
            ),
            "total_time_ms": summarize_values(
                route_total
            ),
            "verification_time_ms": summarize_values(
                route_verify
            ),
            "translation_time_ms": summarize_values(
                route_translate
            ),
        }

    total_stats = summarize_values(total_ms)
    verify_stats = summarize_values(verify_ms)
    translate_stats = summarize_values(translate_ms)

    summary = {
        "method": args.method,
        "evaluator": str(evaluator),
        "prediction_output": str(prediction_output),
        "gpu_name": gpu_name,
        "cuda_visible_devices": os.environ.get(
            "CUDA_VISIBLE_DEVICES",
            "",
        ),
        "warmup_samples": args.warmup_samples,
        "total_prediction_rows": len(profiled_rows),
        "profiled_rows": len(measured_rows),
        "failed_generate_calls": recorder.failed_calls,
        "latency_ms": total_stats,
        "verification_latency_ms": verify_stats,
        "translation_latency_ms": translate_stats,
        "throughput_samples_per_second":
            len(measured_rows) / total_seconds,
        "generated_tokens_per_second":
            total_tokens / total_seconds
            if total_seconds > 0 else 0.0,
        "average_total_output_tokens":
            total_tokens / len(measured_rows),
        "average_verification_calls": float(
            statistics.mean(
                int(row["verification_calls"])
                for row in measured_rows
            )
        ),
        "peak_memory_allocated_gb":
            float(peak_allocated_gb),
        "peak_memory_reserved_gb":
            float(peak_reserved_gb),
        "route_summary": route_summary,
    }

    write_jsonl(
        profile_dir / "profile_samples.jsonl",
        profiled_rows,
    )

    with (
        profile_dir / "profile_summary.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=2,
        )

    csv_path = profile_dir / "profile_summary.csv"
    fieldnames = [
        "row_type",
        "method",
        "route",
        "n",
        "share",
        "latency_mean_ms",
        "latency_std_ms",
        "latency_median_ms",
        "latency_p95_ms",
        "verification_mean_ms",
        "translation_mean_ms",
        "verification_calls_mean",
        "throughput_samples_per_second",
        "peak_memory_allocated_gb",
        "peak_memory_reserved_gb",
    ]

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        writer.writerow({
            "row_type": "overall",
            "method": args.method,
            "route": "overall",
            "n": len(measured_rows),
            "share": 1.0,
            "latency_mean_ms": total_stats["mean"],
            "latency_std_ms": total_stats["std"],
            "latency_median_ms":
                total_stats["median"],
            "latency_p95_ms": total_stats["p95"],
            "verification_mean_ms":
                verify_stats["mean"],
            "translation_mean_ms":
                translate_stats["mean"],
            "verification_calls_mean":
                summary["average_verification_calls"],
            "throughput_samples_per_second":
                summary[
                    "throughput_samples_per_second"
                ],
            "peak_memory_allocated_gb":
                peak_allocated_gb,
            "peak_memory_reserved_gb":
                peak_reserved_gb,
        })

        for route, route_data in route_summary.items():
            writer.writerow({
                "row_type": "route",
                "method": args.method,
                "route": route,
                "n": route_data["n"],
                "share": route_data["share"],
                "latency_mean_ms":
                    route_data[
                        "total_time_ms"
                    ]["mean"],
                "latency_std_ms":
                    route_data[
                        "total_time_ms"
                    ]["std"],
                "latency_median_ms":
                    route_data[
                        "total_time_ms"
                    ]["median"],
                "latency_p95_ms":
                    route_data[
                        "total_time_ms"
                    ]["p95"],
                "verification_mean_ms":
                    route_data[
                        "verification_time_ms"
                    ]["mean"],
                "translation_mean_ms":
                    route_data[
                        "translation_time_ms"
                    ]["mean"],
                "verification_calls_mean":
                    route_data[
                        "verification_calls_mean"
                    ],
                "throughput_samples_per_second":
                    "",
                "peak_memory_allocated_gb": "",
                "peak_memory_reserved_gb": "",
            })

    print("=" * 88, flush=True)
    print("[RUNTIME DONE]", flush=True)
    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    print(
        f"[OUTPUT] "
        f"{profile_dir / 'profile_samples.jsonl'}",
        flush=True,
    )
    print(
        f"[OUTPUT] "
        f"{profile_dir / 'profile_summary.json'}",
        flush=True,
    )
    print(f"[OUTPUT] {csv_path}", flush=True)


if __name__ == "__main__":
    main()
