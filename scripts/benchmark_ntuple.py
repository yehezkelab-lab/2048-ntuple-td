"""Benchmark N-Tuple TD performance and exact tile reach rates."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.live_ui_agent import format_duration, run_fast_local_games
from src.ntuple_td import has_c_backend

TARGET_TILES: tuple[int, ...] = (2048, 4096, 8192, 16384, 32768)
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "models" / "ntuple_td_6t_backoff_g1_2m5.npz"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "bests" / "benchmark_summary.json"


def summarize_benchmark_results(
    results: list[dict[str, Any]],
    *,
    wall_elapsed_s: float,
    weights_path: Path,
    lookahead_depth: int,
    ntuple_endgame_16384: bool,
    adaptive_depth: bool,
    seed: int | None,
) -> dict[str, Any]:
    """Compute aggregate score, throughput, and tile reach-rate metrics."""
    if not results:
        raise ValueError("Cannot summarize empty benchmark results.")

    n_games = len(results)
    scores = [int(r["score"]) for r in results]
    max_tiles = [int(r["max_tile"]) for r in results]
    steps = [int(r["steps"]) for r in results]
    total_steps = sum(steps)
    elapsed = max(1e-6, float(wall_elapsed_s))

    reach_rates: dict[str, dict[str, float | int]] = {}
    for tile in TARGET_TILES:
        count = sum(1 for t in max_tiles if t >= tile)
        reach_rates[str(tile)] = {
            "count": count,
            "pct": round(100.0 * count / float(n_games), 2),
        }

    dist_counter = Counter(max_tiles)
    max_tile_distribution = {
        str(tile): dist_counter[tile] for tile in sorted(dist_counter)
    }

    flags = [
        "--evaluator ntuple",
        f"--ntuple-weights {weights_path}",
        f"--lookahead-depth {lookahead_depth}",
    ]
    if ntuple_endgame_16384:
        flags.append("--ntuple-endgame-16384")
    if adaptive_depth:
        flags.append("--adaptive-depth")

    return {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "weights": str(weights_path),
        "c_backend": bool(has_c_backend()),
        "lookahead_depth": int(lookahead_depth),
        "ntuple_endgame_16384": bool(ntuple_endgame_16384),
        "adaptive_depth": bool(adaptive_depth),
        "seed": seed,
        "flags": " ".join(flags),
        "games": n_games,
        "avg_score": round(float(np.mean(scores)), 2),
        "median_score": round(float(np.median(scores)), 2),
        "min_score": int(min(scores)),
        "max_score": int(max(scores)),
        "total_steps": int(total_steps),
        "wall_elapsed_s": round(elapsed, 2),
        "wall_elapsed_formatted": format_duration(elapsed),
        "moves_per_sec": round(float(total_steps) / elapsed, 2),
        "reach_rates": reach_rates,
        "max_tile_distribution": max_tile_distribution,
    }


def print_benchmark_summary(summary: dict[str, Any]) -> None:
    """Print a concise console report of the benchmark summary."""
    print("\n=== N-Tuple TD Benchmark Summary ===")
    print(f"Weights       : {summary['weights']} (C backend: {summary['c_backend']})")
    print(f"Flags         : {summary['flags']} (seed={summary['seed']})")
    print(f"Total Games   : {summary['games']}")
    print(
        f"Scores        : Avg {summary['avg_score']:.1f} | "
        f"Median {summary['median_score']:.1f} | "
        f"Min {summary['min_score']} | Max {summary['max_score']}"
    )
    print(
        f"Throughput    : {summary['total_steps']} moves in "
        f"{summary['wall_elapsed_formatted']} ({summary['moves_per_sec']:.2f} moves/s)"
    )
    print("Tile Reach Rates:")
    for tile in TARGET_TILES:
        entry = summary["reach_rates"][str(tile)]
        print(
            f"  >= {tile:>5}: {entry['count']:>3}/{summary['games']} ({entry['pct']:>6.2f}%)"
        )
    print(f"Max Tile Dist : {summary['max_tile_distribution']}")


def run_benchmark(
    *,
    games: int = 50,
    seed: int | None = 100,
    ntuple_weights: Path = DEFAULT_WEIGHTS_PATH,
    lookahead_depth: int = 4,
    ntuple_endgame_16384: bool = True,
    adaptive_depth: bool = True,
    output_path: Path = DEFAULT_SUMMARY_PATH,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run N fast local games, summarize reach rates, and save JSON summary."""
    if games <= 0:
        raise ValueError("--games must be positive for benchmarking.")
    if not ntuple_weights.exists():
        raise FileNotFoundError(
            f"N-tuple weights file not found: {ntuple_weights}. "
            "Run .\\scripts\\setup_weights.ps1 first."
        )

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="2048_bench_") as tmp_dir:
        results = run_fast_local_games(
            games=games,
            lookahead_depth=lookahead_depth,
            evaluator="ntuple",
            ntuple_weights_path=ntuple_weights,
            ntuple_endgame_16384=ntuple_endgame_16384,
            adaptive_depth=adaptive_depth,
            seed=seed,
            max_steps=max_steps,
            bests_dir=Path(tmp_dir),
        )
    wall_elapsed_s = time.perf_counter() - t0

    summary = summarize_benchmark_results(
        results,
        wall_elapsed_s=wall_elapsed_s,
        weights_path=ntuple_weights,
        lookahead_depth=lookahead_depth,
        ntuple_endgame_16384=ntuple_endgame_16384,
        adaptive_depth=adaptive_depth,
        seed=seed,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print_benchmark_summary(summary)
    print(f"Saved JSON summary to: {output_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark N-Tuple TD 2048 performance and tile reach rates."
    )
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument(
        "--ntuple-weights",
        type=Path,
        default=DEFAULT_WEIGHTS_PATH,
    )
    parser.add_argument("--lookahead-depth", type=int, default=4)
    parser.add_argument(
        "--ntuple-endgame-16384",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--adaptive-depth",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--output",
        "--summary-path",
        dest="output_path",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
    )
    parser.add_argument("--max-steps", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        games=args.games,
        seed=args.seed,
        ntuple_weights=args.ntuple_weights,
        lookahead_depth=args.lookahead_depth,
        ntuple_endgame_16384=args.ntuple_endgame_16384,
        adaptive_depth=args.adaptive_depth,
        output_path=args.output_path,
        max_steps=args.max_steps,
    )
