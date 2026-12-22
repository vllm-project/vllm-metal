# SPDX-License-Identifier: Apache-2.0
"""Run the docs/benchmarking-macos.md serving workload and summarize the results.

The weekly benchmark workflow runs it once per model with a fixed KV pool, so
the numbers compare across weeks. Each run records available memory and swap
next to the numbers, because a pool larger than free memory slows serving.
A run fails when any request fails.

    python -m tools.benchmark.serving_benchmark run --model Qwen/Qwen3-0.6B \
        --output-dir results/kv-8gib --kv-cache-memory-bytes 8589934592
    python -m tools.benchmark.serving_benchmark summary results --title Qwen3-0.6B
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

from tools.check_parity import local_checkpoint, serving

GIB = 2**30
MAX_MODEL_LEN = 9216
# A KV pool larger than free memory can make each output token many times slower.
BENCH_TIMEOUT_S = 600
SERVE_ARGS = ["--served-model-name", "bench", "--max-num-batched-tokens", "2048"]
BENCH_ARGS = [
    "--served-model-name", "bench", "--backend", "openai",
    "--endpoint", "/v1/completions", "--dataset-name", "random",
    "--random-input-len", "8192", "--random-output-len", "128",
    "--random-range-ratio", "0", "--num-prompts", "8", "--num-warmups", "2",
    "--request-rate", "inf", "--max-concurrency", "1", "--ignore-eos",
    "--temperature", "0", "--seed", "713",
    "--percentile-metrics", "ttft,tpot,e2el", "--metric-percentiles", "50,95,99",
    "--save-result", "--save-detailed",
]  # fmt: skip


def memory() -> dict[str, float]:
    return {
        "available_gib": psutil.virtual_memory().available / GIB,
        "swap_used_gib": psutil.swap_memory().used / GIB,
    }


def run(model: str, output_dir: Path, kv_cache_memory_bytes: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = local_checkpoint(model)
    env = os.environ | {"VLLM_ENABLE_V1_MULTIPROCESSING": "1"}
    serve_args = SERVE_ARGS + ["--kv-cache-memory-bytes", str(kv_cache_memory_bytes)]
    record = {"before_start": memory()}
    started = time.monotonic()
    with serving(
        model,
        MAX_MODEL_LEN,
        1,
        None,
        output_dir / "server.log",
        env,
        extra_args=serve_args,
    ) as base_url:
        record["startup_s"] = time.monotonic() - started
        record["after_start"] = memory()
        try:
            subprocess.run(
                [sys.executable, "-m", "vllm.entrypoints.cli.main", "bench", "serve"]
                + ["--model", model, "--base-url", base_url.removesuffix("/v1")]
                + BENCH_ARGS
                + ["--result-dir", str(output_dir), "--result-filename", "result.json"],
                check=True,
                env=env,
                timeout=BENCH_TIMEOUT_S,
            )
        finally:
            # Before the server exits, so swap still counts its pages.
            record["after_bench"] = memory()
            (output_dir / "memory.json").write_text(json.dumps(record, indent=1) + "\n")
    # vllm bench serve exits 0 even when requests fail.
    result = json.loads((output_dir / "result.json").read_text())
    if result["failed"]:
        sys.exit(f"{result['failed']} of {result['num_prompts']} requests failed")


def summarize(directory: Path, *, title: str) -> str:
    lines = [
        f"### {title}",
        "\n8 prompts, 8192 input and 128 output tokens, one at a time "
        "(docs/benchmarking-macos.md).\n",
        "| Run | Startup (s) | TTFT p50 (ms) | TPOT p50 (ms) | Output tok/s "
        "| Available at start (GiB) | Swap used, start → end (GiB) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for run_dir in sorted(path for path in directory.iterdir() if path.is_dir()):
        result_path, memory_path = run_dir / "result.json", run_dir / "memory.json"
        if not memory_path.exists():
            lines.append(f"| {run_dir.name} | Missing | | | | | |")
            continue
        record = json.loads(memory_path.read_text())
        start, end = record["before_start"], record["after_bench"]
        result = json.loads(result_path.read_text()) if result_path.exists() else None
        if result is None:
            metrics = "No result | |"
        elif result["failed"]:
            metrics = f"{result['failed']} of {result['num_prompts']} failed | |"
        else:
            metrics = (
                f"{result['median_ttft_ms']:.0f} | {result['median_tpot_ms']:.2f} "
                f"| {result['output_throughput']:.1f}"
            )
        lines.append(
            f"| {run_dir.name} | {record['startup_s']:.0f} | {metrics} "
            f"| {start['available_gib']:.1f} "
            f"| {start['swap_used_gib']:.1f} → {end['swap_used_gib']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run_parser = actions.add_parser("run")
    run_parser.add_argument("--model", required=True)
    run_parser.add_argument("--output-dir", type=Path, required=True)
    run_parser.add_argument("--kv-cache-memory-bytes", type=int, required=True)
    summary_parser = actions.add_parser("summary")
    summary_parser.add_argument("directory", type=Path)
    summary_parser.add_argument("--title", required=True)
    args = parser.parse_args()
    if args.action == "run":
        run(args.model, args.output_dir, args.kv_cache_memory_bytes)
    else:
        print(summarize(args.directory, title=args.title))


if __name__ == "__main__":
    main()
