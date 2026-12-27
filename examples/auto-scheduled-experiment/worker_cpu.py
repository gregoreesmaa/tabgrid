#!/usr/bin/env python3
"""Self-contained TabGrid Python shard worker for heterogeneous experiments.

Reads shard identity from TABGRID_SHARD_INDEX and TABGRID_SHARD_COUNT (with
optional CLI overrides) and writes structured JSON metrics to
$TABGRID_RESULT_DIR/result.json so TabGrid captures them as `structuredResult`.

Computes the exact same deterministic 32-bit Mulberry32 Monte Carlo Pi shard
workload as `worker_browser.mjs` so Python CLI, Desktop WebGPU, iOS Safari, and
Linux WASM-SIMD workers produce bit-identical shard counts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def mulberry32(seed: int):
    """Deterministic 32-bit Mulberry32 PRNG matching worker_browser.mjs."""
    state = seed & 0xFFFFFFFF

    def next_f64() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
        t = (t + ((t ^ (t >> 7)) * (61 | t))) ^ t
        t &= 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return next_f64


def run_shard(shard: int, shard_count: int, seed: int, samples: int) -> dict[str, object]:
    """Execute one deterministic Monte Carlo Pi shard."""
    rng = mulberry32(seed)
    started = time.perf_counter()
    inside_circle = 0

    for _ in range(samples):
        x = rng()
        y = rng()
        if x * x + y * y <= 1.0:
            inside_circle += 1

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    pi_estimate = (4.0 * inside_circle) / float(samples)

    return {
        "backend": "python-cli",
        "shard": shard,
        "shardCount": shard_count,
        "seed": seed,
        "samples": samples,
        "insideCircle": inside_circle,
        "piEstimate": pi_estimate,
        "elapsedMs": elapsed_ms,
    }


def parse_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description="TabGrid deterministic shard worker (Python)")
    parser.add_argument("--shard", type=int, default=parse_int_env("TABGRID_SHARD_INDEX", 0))
    parser.add_argument("--shards", type=int, default=parse_int_env("TABGRID_SHARD_COUNT", 1))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--samples", type=int, default=parse_int_env("TABGRID_SAMPLES", 250_000))
    args = parser.parse_args()

    shard = max(0, args.shard)
    shard_count = max(1, args.shards)
    seed = args.seed if args.seed is not None else parse_int_env("TABGRID_SEED", 4200 + shard + 1)
    samples = max(1, args.samples)

    result = run_shard(shard=shard, shard_count=shard_count, seed=seed, samples=samples)

    result_dir = os.environ.get("TABGRID_RESULT_DIR", "").strip()
    if result_dir:
        out_path = Path(result_dir) / "result.json"
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(
        f"shard={shard}/{shard_count} seed={seed} samples={samples} "
        f"inside_circle={result['insideCircle']} pi={result['piEstimate']:.6f} "
        f"elapsed_ms={result['elapsedMs']}"
    )
    if not result_dir:
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
