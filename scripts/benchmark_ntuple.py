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

from src.env_2048 import Env2048
from src.live_ui_agent import (
    choose_best_valid_action,
    format_duration,
    resolve_ntuple_evaluator,
    run_fast_local_games,
)
from src.ntuple_td import board_to_exponents_bitboard, has_c_backend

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
    prob_cutoff: float = 0.0,
    ntuple_stage_8k: Path | None = None,
    ntuple_stage_16k: Path | None = None,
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
    count_8192 = int(reach_rates["8192"]["count"])
    count_16384 = int(reach_rates["16384"]["count"])
    conv_8k_to_16k = (
        float(count_16384) / float(count_8192) if count_8192 > 0 else 0.0
    )

    flags = [
        "--evaluator ntuple",
        f"--ntuple-weights {weights_path}",
        f"--lookahead-depth {lookahead_depth}",
    ]
    if ntuple_endgame_16384:
        flags.append("--ntuple-endgame-16384")
    if adaptive_depth:
        flags.append("--adaptive-depth")
    if float(prob_cutoff) > 0.0:
        flags.append(f"--prob-cutoff {float(prob_cutoff)}")
    if ntuple_stage_8k is not None:
        flags.append(f"--ntuple-stage-8k {ntuple_stage_8k}")
    if ntuple_stage_16k is not None:
        flags.append(f"--ntuple-stage-16k {ntuple_stage_16k}")

    return {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "weights": str(weights_path),
        "stage_8k": str(ntuple_stage_8k) if ntuple_stage_8k is not None else None,
        "stage_16k": str(ntuple_stage_16k) if ntuple_stage_16k is not None else None,
        "c_backend": bool(has_c_backend()),
        "lookahead_depth": int(lookahead_depth),
        "ntuple_endgame_16384": bool(ntuple_endgame_16384),
        "adaptive_depth": bool(adaptive_depth),
        "prob_cutoff": float(prob_cutoff),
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
        "conv_8k_to_16k": conv_8k_to_16k,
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
    c8k = int(summary["reach_rates"]["8192"]["count"])
    c16k = int(summary["reach_rates"]["16384"]["count"])
    conv = float(summary.get("conv_8k_to_16k", 0.0))
    print(f"Conv 8k->16k  : {c16k}/{c8k} ({100.0 * conv:.2f}% | conv_8k_to_16k={conv:.4f})")
    print(f"Max Tile Dist : {summary['max_tile_distribution']}")


def _run_games_with_8k4k_capture(
    *,
    games: int,
    ntuple_weights: Path,
    lookahead_depth: int,
    ntuple_endgame_16384: bool,
    adaptive_depth: bool,
    prob_cutoff: float = 0.0,
    ntuple_stage_8k: Path | None = None,
    ntuple_stage_16k: Path | None = None,
    seed: int | None,
    max_steps: int | None,
    max_saved_states: int,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Run N local games while capturing deduplicated 8192+4096 uint64 bitboards."""
    stage_kw: dict[str, Any] = {}
    if ntuple_stage_8k is not None:
        stage_kw["ntuple_stage_8k_path"] = ntuple_stage_8k
    if ntuple_stage_16k is not None:
        stage_kw["ntuple_stage_16k_path"] = ntuple_stage_16k
    active_eval, active_ntuple = resolve_ntuple_evaluator(
        "ntuple", ntuple_weights, **stage_kw
    )
    env = Env2048(seed=seed)
    results: list[dict[str, Any]] = []
    captured: dict[int, None] = {}

    for idx in range(games):
        game_idx = idx + 1
        game_seed = None if seed is None else seed + idx
        board = env.reset(seed=game_seed)
        steps = 0
        start_time = time.perf_counter()

        while not env.is_game_over():
            if max_steps is not None and steps >= max_steps:
                break
            extra_kw = {"prob_cutoff": float(prob_cutoff)} if float(prob_cutoff) > 0.0 else {}
            action = choose_best_valid_action(
                None,
                board,
                lookahead_depth=lookahead_depth,
                evaluator=active_eval,
                ntuple_evaluator=active_ntuple,
                ntuple_endgame_16384=ntuple_endgame_16384,
                adaptive_depth=adaptive_depth,
                **extra_kw,
            )
            if action is None:
                break
            board, _, _, info = env.step(action)
            if not info["moved"]:
                continue
            steps += 1
            if len(captured) < max_saved_states:
                flat_sorted = np.sort(board.ravel())
                if int(flat_sorted[-1]) >= 8192 and int(flat_sorted[-2]) >= 4096:
                    if not env.is_game_over():
                        captured[int(board_to_exponents_bitboard(board))] = None

        elapsed = max(1e-6, time.perf_counter() - start_time)
        flat_sorted = np.sort(board.ravel())
        max_tile = int(flat_sorted[-1])
        second_max_tile = int(flat_sorted[-2])
        empty_cells = int(np.sum(board == 0))
        score = int(env.score)
        print(
            f"Fast Local (game {game_idx}/{games}) -> "
            f"Score: {score} | Max Tile: {max_tile} | "
            f"2nd Max: {second_max_tile} | Empty: {empty_cells} | "
            f"Moves: {steps} | Time: {format_duration(elapsed)} ({steps / elapsed:.1f} moves/s)"
        )
        results.append(
            {
                "game": game_idx,
                "score": score,
                "max_tile": max_tile,
                "second_max_tile": second_max_tile,
                "empty_cells": empty_cells,
                "steps": steps,
            }
        )

    return results, np.array(list(captured.keys()), dtype=np.uint64)


def _write_incremental_outputs(
    results: list[dict[str, Any]],
    *,
    output_path: Path,
    games_log_path: Path,
    wall_elapsed_s: float,
    weights_path: Path,
    lookahead_depth: int,
    ntuple_endgame_16384: bool,
    adaptive_depth: bool,
    seed: int | None,
    prob_cutoff: float,
    ntuple_stage_8k: Path | None,
    ntuple_stage_16k: Path | None,
    latest_game: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Flush latest game row to .games.jsonl and update running summary JSON atomically."""
    if latest_game is not None:
        games_log_path.parent.mkdir(parents=True, exist_ok=True)
        with games_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(latest_game) + "\n")
            fh.flush()

    summary = summarize_benchmark_results(
        results,
        wall_elapsed_s=wall_elapsed_s,
        weights_path=weights_path,
        lookahead_depth=lookahead_depth,
        ntuple_endgame_16384=ntuple_endgame_16384,
        adaptive_depth=adaptive_depth,
        seed=seed,
        prob_cutoff=float(prob_cutoff),
        ntuple_stage_8k=ntuple_stage_8k,
        ntuple_stage_16k=ntuple_stage_16k,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tmp_out.replace(output_path)
    return summary


def run_benchmark(
    *,
    games: int = 50,
    seed: int | None = 100,
    ntuple_weights: Path = DEFAULT_WEIGHTS_PATH,
    lookahead_depth: int = 4,
    ntuple_endgame_16384: bool = True,
    adaptive_depth: bool = True,
    prob_cutoff: float = 0.0,
    ntuple_stage_8k: Path | None = None,
    ntuple_stage_16k: Path | None = None,
    output_path: Path = DEFAULT_SUMMARY_PATH,
    max_steps: int | None = None,
    save_8k_4k_states: Path | None = None,
    max_saved_states: int = 50_000,
    max_minutes: float | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run N fast local games with per-game JSON flushing and save JSON summary."""
    if games <= 0:
        raise ValueError("--games must be positive for benchmarking.")
    if float(prob_cutoff) < 0.0:
        raise ValueError("--prob-cutoff must be >= 0.0.")
    if max_saved_states <= 0:
        raise ValueError("--max-saved-states must be positive.")
    if max_minutes is not None and float(max_minutes) <= 0.0:
        raise ValueError("--max-minutes must be positive when set.")
    if not ntuple_weights.exists():
        raise FileNotFoundError(
            f"N-tuple weights file not found: {ntuple_weights}. "
            "Run .\\scripts\\setup_weights.ps1 first."
        )

    games_log_path = output_path.with_suffix(".games.jsonl")
    t0 = time.perf_counter()
    deadline = None if max_minutes is None else (t0 + float(max_minutes) * 60.0)
    captured_states: np.ndarray | None = None
    summary: dict[str, Any] | None = None

    if save_8k_4k_states is not None:
        results, captured_states = _run_games_with_8k4k_capture(
            games=games,
            ntuple_weights=ntuple_weights,
            lookahead_depth=lookahead_depth,
            ntuple_endgame_16384=ntuple_endgame_16384,
            adaptive_depth=adaptive_depth,
            prob_cutoff=float(prob_cutoff),
            ntuple_stage_8k=ntuple_stage_8k,
            ntuple_stage_16k=ntuple_stage_16k,
            seed=seed,
            max_steps=max_steps,
            max_saved_states=int(max_saved_states),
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
            prob_cutoff=float(prob_cutoff),
            ntuple_stage_8k=ntuple_stage_8k,
            ntuple_stage_16k=ntuple_stage_16k,
        )
        if captured_states is not None:
            save_8k_4k_states.parent.mkdir(parents=True, exist_ok=True)
            np.save(save_8k_4k_states, captured_states)
            summary["saved_8k_4k_states"] = {
                "path": str(save_8k_4k_states),
                "count": int(captured_states.size),
                "cap": int(max_saved_states),
            }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    else:
        results: list[dict[str, Any]] = []
        prior_elapsed = 0.0
        if resume and games_log_path.exists():
            for line in games_log_path.read_text(encoding="utf-8").splitlines():
                line_s = line.strip()
                if line_s:
                    row = json.loads(line_s)
                    results.append(row)
                    prior_elapsed += float(row.get("elapsed", 0.0))
        elif games_log_path.exists():
            games_log_path.unlink()

        stage_kw: dict[str, Any] = {}
        if ntuple_stage_8k is not None:
            stage_kw["ntuple_stage_8k_path"] = ntuple_stage_8k
        if ntuple_stage_16k is not None:
            stage_kw["ntuple_stage_16k_path"] = ntuple_stage_16k
        _, preloaded_ntuple = resolve_ntuple_evaluator(
            "ntuple", ntuple_weights, **stage_kw
        )

        extra_kw: dict[str, Any] = {}
        if float(prob_cutoff) > 0.0:
            extra_kw["prob_cutoff"] = float(prob_cutoff)

        with tempfile.TemporaryDirectory(prefix="2048_bench_") as tmp_dir:
            for idx in range(len(results), games):
                if deadline is not None and idx > len(results) and time.perf_counter() >= deadline:
                    print(
                        f"Reached --max-minutes={max_minutes}; stopping cleanly after {len(results)}/{games} games.",
                        flush=True,
                    )
                    break
                game_seed = None if seed is None else int(seed) + idx
                one = run_fast_local_games(
                    games=1,
                    lookahead_depth=lookahead_depth,
                    evaluator="ntuple",
                    ntuple_weights_path=ntuple_weights,
                    ntuple_evaluator=preloaded_ntuple,
                    ntuple_endgame_16384=ntuple_endgame_16384,
                    adaptive_depth=adaptive_depth,
                    seed=game_seed,
                    max_steps=max_steps,
                    bests_dir=Path(tmp_dir),
                    **extra_kw,
                )
                row = dict(one[0])
                row["game"] = idx + 1
                results.append(row)
                summary = _write_incremental_outputs(
                    results,
                    output_path=output_path,
                    games_log_path=games_log_path,
                    wall_elapsed_s=prior_elapsed + (time.perf_counter() - t0),
                    weights_path=ntuple_weights,
                    lookahead_depth=lookahead_depth,
                    ntuple_endgame_16384=ntuple_endgame_16384,
                    adaptive_depth=adaptive_depth,
                    seed=seed,
                    prob_cutoff=float(prob_cutoff),
                    ntuple_stage_8k=ntuple_stage_8k,
                    ntuple_stage_16k=ntuple_stage_16k,
                    latest_game=row,
                )
        if summary is None and results:
            summary = _write_incremental_outputs(
                results,
                output_path=output_path,
                games_log_path=games_log_path,
                wall_elapsed_s=prior_elapsed + (time.perf_counter() - t0),
                weights_path=ntuple_weights,
                lookahead_depth=lookahead_depth,
                ntuple_endgame_16384=ntuple_endgame_16384,
                adaptive_depth=adaptive_depth,
                seed=seed,
                prob_cutoff=float(prob_cutoff),
                ntuple_stage_8k=ntuple_stage_8k,
                ntuple_stage_16k=ntuple_stage_16k,
            )

    if summary is None:
        raise RuntimeError("No games completed during benchmark run.")

    print_benchmark_summary(summary)
    if save_8k_4k_states is not None and captured_states is not None:
        print(
            f"Saved {int(captured_states.size)} unique 8192+4096 uint64 states "
            f"(cap={int(max_saved_states)}) to: {save_8k_4k_states}"
        )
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
        "--prob-cutoff",
        type=float,
        default=0.0,
        help="Cumulative branch spawn probability cutoff in Expectimax chance nodes (0.0 disables override).",
    )
    parser.add_argument(
        "--ntuple-stage-8k",
        type=Path,
        default=None,
        help="Optional N-tuple checkpoint (.npz) used for boards with max_tile >= 8192.",
    )
    parser.add_argument(
        "--ntuple-stage-16k",
        type=Path,
        default=None,
        help="Optional N-tuple checkpoint (.npz) used for boards with max_tile >= 16384.",
    )
    parser.add_argument(
        "--output",
        "--summary-path",
        dest="output_path",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--save-8k-4k-states",
        type=Path,
        default=None,
        help="Optional .npy path to save deduplicated uint64 bitboards with max>=8192 and 2nd>=4096.",
    )
    parser.add_argument(
        "--max-saved-states",
        type=int,
        default=50_000,
        help="Maximum unique 8192+4096 bitboards saved when --save-8k-4k-states is set.",
    )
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
        prob_cutoff=args.prob_cutoff,
        ntuple_stage_8k=args.ntuple_stage_8k,
        ntuple_stage_16k=args.ntuple_stage_16k,
        output_path=args.output_path,
        max_steps=args.max_steps,
        save_8k_4k_states=args.save_8k_4k_states,
        max_saved_states=args.max_saved_states,
        max_minutes=args.max_minutes,
        resume=args.resume,
    )
