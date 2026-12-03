#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Profile an existing evaluator without changing its generation "
            "logic. Per-sample latency is measured around the evaluator's "
            "main tqdm loop."
        )
    )

    parser.add_argument(
        "--method",
        required=True,
        choices=["text_sft", "image_text_sft", "vcvt"],
    )
    parser.add_argument("--evaluator", required=True)
    parser.add_argument("--profile-dir", required=True)
    parser.add_argument("--prediction-output", required=True)
    parser.add_argument("--warmup-samples", type=int, default=20)

    parser.add_argument(
        "evaluator_args",
        nargs=argparse.REMAINDER,
        help="Arguments passed unchanged to the evaluator after --.",
    )

    return parser.parse_args()


def synchronize_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class LatencyMeter:
    def __init__(self) -> None:
        self.latencies_seconds: list[float] = []
        self.active = False
        self.start_time: Optional[float] = None
        self.bound = False

    def start_sample(self) -> None:
        synchronize_cuda()
        self.start_time = time.perf_counter()
        self.active = True

    def finish_sample(self) -> None:
        if not self.active or self.start_time is None:
            return

        synchronize_cuda()

        elapsed = time.perf_counter() - self.start_time
        self.latencies_seconds.append(elapsed)

        self.active = False
        self.start_time = None

    def finalize(self) -> None:
        self.finish_sample()


class ProfiledIterator(Iterator[Any]):
    def __init__(
        self,
        iterator: Iterable[Any],
        meter: LatencyMeter,
    ) -> None:
        self.iterator = iter(iterator)
        self.original = iterator
        self.meter = meter

    def __iter__(self) -> "ProfiledIterator":
        return self

    def __next__(self) -> Any:
        self.meter.finish_sample()

        item = next(self.iterator)

        self.meter.start_sample()
        return item

    def __len__(self) -> int:
        try:
            return len(self.original)  # type: ignore[arg-type]
        except Exception:
            raise TypeError("Wrapped iterator has no length.")

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)


def percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        return 0.0

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * percentile_value
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    fraction = position - lower

    return (
        ordered[lower] * (1.0 - fraction)
        + ordered[upper] * fraction
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    if not path.is_file():
        return rows

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            line = line.strip()

            if not line:
                continue

            try:
                value = json.loads(line)
            except Exception as exception:
                raise RuntimeError(
                    f"Invalid JSONL at {path}:{line_number}: {exception}"
                ) from exception

            if isinstance(value, dict):
                rows.append(value)

    return rows


def compute_verify_calls(
    method: str,
    prediction_rows: list[dict[str, Any]],
) -> tuple[int, float]:
    if method != "vcvt":
        return 0, 0.0

    total_calls = 0

    for row in prediction_rows:
        verification_outputs = row.get("verification_outputs")

        if isinstance(verification_outputs, list):
            total_calls += len(verification_outputs)
            continue

        num_claims = row.get("num_claims", 0)

        try:
            total_calls += int(num_claims or 0)
        except Exception:
            pass

    per_sample = (
        total_calls / len(prediction_rows)
        if prediction_rows
        else 0.0
    )

    return total_calls, per_sample


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(
            value,
            file,
            ensure_ascii=False,
            indent=2,
        )

    os.replace(temporary, path)


def main() -> None:
    args = parse_args()

    evaluator_path = Path(args.evaluator)
    profile_dir = Path(args.profile_dir)
    prediction_output = Path(args.prediction_output)

    if not evaluator_path.is_file():
        raise FileNotFoundError(
            f"Missing evaluator: {evaluator_path}"
        )

    evaluator_args = list(args.evaluator_args)

    if evaluator_args and evaluator_args[0] == "--":
        evaluator_args = evaluator_args[1:]

    profile_dir.mkdir(parents=True, exist_ok=True)

    module_name = (
        "runtime_profiled_"
        + evaluator_path.stem
        + "_"
        + str(os.getpid())
    )

    specification = importlib.util.spec_from_file_location(
        module_name,
        evaluator_path,
    )

    if specification is None or specification.loader is None:
        raise RuntimeError(
            f"Cannot import evaluator: {evaluator_path}"
        )

    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)

    if not hasattr(module, "main"):
        raise RuntimeError(
            f"Evaluator has no main(): {evaluator_path}"
        )

    meter = LatencyMeter()

    original_tqdm_object = getattr(module, "tqdm", None)
    restored_mode = None

    if callable(original_tqdm_object):
        original_tqdm_function = original_tqdm_object

        def profiled_tqdm(
            iterable: Optional[Iterable[Any]] = None,
            *positional: Any,
            **keyword: Any,
        ) -> Any:
            progress = original_tqdm_function(
                iterable,
                *positional,
                **keyword,
            )

            if (
                iterable is not None
                and not meter.bound
            ):
                meter.bound = True
                return ProfiledIterator(progress, meter)

            return progress

        module.tqdm = profiled_tqdm
        restored_mode = "callable"

    elif (
        original_tqdm_object is not None
        and hasattr(original_tqdm_object, "tqdm")
    ):
        original_tqdm_function = original_tqdm_object.tqdm

        def profiled_tqdm(
            iterable: Optional[Iterable[Any]] = None,
            *positional: Any,
            **keyword: Any,
        ) -> Any:
            progress = original_tqdm_function(
                iterable,
                *positional,
                **keyword,
            )

            if (
                iterable is not None
                and not meter.bound
            ):
                meter.bound = True
                return ProfiledIterator(progress, meter)

            return progress

        original_tqdm_object.tqdm = profiled_tqdm
        restored_mode = "module"

    else:
        raise RuntimeError(
            "Evaluator does not expose a patchable tqdm loop."
        )

    original_argv = list(sys.argv)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    process_start = time.perf_counter()

    try:
        sys.argv = [
            str(evaluator_path),
            *evaluator_args,
        ]

        module.main()

    finally:
        meter.finalize()
        sys.argv = original_argv

        if restored_mode == "callable":
            module.tqdm = original_tqdm_object
        elif restored_mode == "module":
            original_tqdm_object.tqdm = original_tqdm_function

    synchronize_cuda()

    process_seconds = time.perf_counter() - process_start

    all_latencies_ms = [
        value * 1000.0
        for value in meter.latencies_seconds
    ]

    warmup = max(0, int(args.warmup_samples))

    if len(all_latencies_ms) <= warmup:
        raise RuntimeError(
            "Not enough profiled samples: "
            f"total={len(all_latencies_ms)}, warmup={warmup}"
        )

    measured_latencies_ms = all_latencies_ms[warmup:]

    measured_seconds = (
        sum(measured_latencies_ms) / 1000.0
    )

    mean_latency_ms = statistics.mean(
        measured_latencies_ms
    )

    latency_std_ms = (
        statistics.stdev(measured_latencies_ms)
        if len(measured_latencies_ms) > 1
        else 0.0
    )

    throughput = (
        len(measured_latencies_ms) / measured_seconds
        if measured_seconds > 0
        else 0.0
    )

    peak_memory_gb = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )

    prediction_rows = read_jsonl(prediction_output)

    verify_calls_total, verify_calls_per_sample = (
        compute_verify_calls(
            args.method,
            prediction_rows,
        )
    )

    sample_records = []

    for index, latency_ms in enumerate(
        all_latencies_ms,
        start=1,
    ):
        sample_records.append(
            {
                "sample_index": index,
                "latency_ms": latency_ms,
                "is_warmup": index <= warmup,
                "is_measured": index > warmup,
            }
        )

    samples_output = profile_dir / "profile_samples.jsonl"

    with samples_output.open("w", encoding="utf-8") as file:
        for row in sample_records:
            file.write(
                json.dumps(row, ensure_ascii=False)
                + "\n"
            )

    summary = {
        "method": args.method,
        "evaluator": str(evaluator_path),
        "prediction_output": str(prediction_output),
        "profiled_samples_total": len(all_latencies_ms),
        "warmup_samples": warmup,
        "measured_samples": len(measured_latencies_ms),
        "prediction_rows": len(prediction_rows),
        "latency_mean_ms": mean_latency_ms,
        "latency_std_ms": latency_std_ms,
        "latency_p50_ms": percentile(
            measured_latencies_ms,
            0.50,
        ),
        "latency_p95_ms": percentile(
            measured_latencies_ms,
            0.95,
        ),
        "throughput_samples_s": throughput,
        "peak_memory_gb": peak_memory_gb,
        "verify_calls_total": verify_calls_total,
        "verify_calls_per_sample": verify_calls_per_sample,
        "measured_seconds": measured_seconds,
        "process_seconds_including_model_load": process_seconds,
        "physical_cuda_visible_devices": os.environ.get(
            "CUDA_VISIBLE_DEVICES",
            "",
        ),
    }

    summary_json = profile_dir / "profile_summary.json"
    summary_csv = profile_dir / "profile_summary.csv"

    write_json(summary_json, summary)

    with summary_csv.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(summary.keys()),
        )
        writer.writeheader()
        writer.writerow(summary)

    print("=" * 104)
    print("[RUNTIME PROFILE COMPLETE]")
    print(f"method={args.method}")
    print(f"profiled_samples={len(all_latencies_ms)}")
    print(f"warmup_samples={warmup}")
    print(f"measured_samples={len(measured_latencies_ms)}")
    print(f"prediction_rows={len(prediction_rows)}")
    print(f"latency_mean_ms={mean_latency_ms:.4f}")
    print(f"latency_p95_ms={summary['latency_p95_ms']:.4f}")
    print(f"throughput_samples_s={throughput:.6f}")
    print(f"peak_memory_gb={peak_memory_gb:.4f}")
    print(f"verify_calls_per_sample={verify_calls_per_sample:.6f}")
    print(f"[OUTPUT] {samples_output}")
    print(f"[OUTPUT] {summary_json}")
    print(f"[OUTPUT] {summary_csv}")
    print("=" * 104)


if __name__ == "__main__":
    main()
