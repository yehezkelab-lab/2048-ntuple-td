"""Offline collector for 8192+4096 endgame starting bitboards."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env_2048 import Env2048
from src.live_ui_agent import choose_adaptive_depth, resolve_ntuple_evaluator
from src.ntuple_td import (
    DEFAULT_NTUPLE_WEIGHTS_PATH,
    NTupleTDEvaluator,
    board_to_exponents_bitboard,
)

DEFAULT_COLLECTOR_WEIGHTS = PROJECT_ROOT / "models" / "ntuple_td_6t_backoff_g1_2m5.npz"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "models" / "endgame_8k_states.npy"


def _collect_seed_worker(
    args_tuple: tuple[str, int, int, int, int, int, int, float, str | None, str | None]
) -> dict[str, Any]:
    """Run one seeded game and collect uint64 bitboards meeting tile thresholds."""
    (
        weights_str,
        game_seed,
        depth,
        sample_interval,
        min_empty,
        min_tile,
        sample_interval_16k,
        prob_cutoff,
        stage_8k_str,
        stage_16k_str,
    ) = args_tuple
    _, ev = resolve_ntuple_evaluator(
        "ntuple",
        Path(weights_str),
        ntuple_stage_8k_path=Path(stage_8k_str) if stage_8k_str else None,
        ntuple_stage_16k_path=Path(stage_16k_str) if stage_16k_str else None,
    )
    assert ev is not None
    env = Env2048(seed=game_seed)
    board = env.reset(seed=game_seed)

    states: list[int] = []
    states_16k_cnt = 0
    steps = 0
    last_recorded_step = -sample_interval
    last_16k_step = -sample_interval_16k
    reached_8k4k = False
    reached_16k = False

    while not env.is_game_over():
        eff_depth = choose_adaptive_depth(
            board,
            base_depth=depth,
            max_depth=8 if (prob_cutoff > 0.0 or depth > 6) else 6,
        )
        bb = board_to_exponents_bitboard(board)
        extra_kw = {"prob_cutoff": float(prob_cutoff)} if prob_cutoff > 0.0 else {}
        action, _ = ev.select_best_move_bitboard(
            bb,
            depth=eff_depth,
            endgame_depth5=True,
            endgame_16384=True,
            **extra_kw,
        )
        if action < 0:
            break
        board, _, _, info = env.step(action)
        if not info["moved"]:
            break
        steps += 1
        flat_sorted = np.sort(board.ravel())
        cur_max = int(flat_sorted[-1])
        second_max = int(flat_sorted[-2])
        if cur_max >= 8192 and second_max >= 4096:
            reached_8k4k = True
        if cur_max >= 16384:
            reached_16k = True
        if env.is_game_over():
            continue
        empty_cnt = int(np.sum(board == 0))
        if empty_cnt < min_empty:
            continue

        if cur_max >= 16384 and (steps - last_16k_step) >= sample_interval_16k:
            states.append(int(board_to_exponents_bitboard(board)))
            states_16k_cnt += 1
            last_16k_step = steps
        elif min_tile <= 8192 and cur_max >= 8192 and second_max >= 4096:
            if len(states) == 0 or (steps - last_recorded_step) >= sample_interval:
                states.append(int(board_to_exponents_bitboard(board)))
                last_recorded_step = steps

    flat_sorted = np.sort(board.ravel())
    return {
        "seed": game_seed,
        "score": int(env.score),
        "max_tile": int(flat_sorted[-1]),
        "second_max": int(flat_sorted[-2]),
        "steps": steps,
        "reached_8k4k": reached_8k4k,
        "reached_16k": reached_16k,
        "states_16k": states_16k_cnt,
        "states": states,
    }


def collect_endgame_states(
    *,
    weights_path: Path = DEFAULT_COLLECTOR_WEIGHTS,
    games: int = 180,
    seed: int = 1000,
    lookahead_depth: int = 4,
    sample_interval: int = 10,
    min_empty: int = 1,
    min_tile: int = 8192,
    sample_interval_16k: int = 2,
    prob_cutoff: float = 0.0,
    ntuple_stage_8k: Path | None = None,
    ntuple_stage_16k: Path | None = None,
    merge_from: list[Path] | None = None,
    workers: int = 6,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Collect unique endgame bitboards across seeded games and save as uint64 .npy."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    t0 = time.perf_counter()
    tasks = [
        (
            str(weights_path),
            int(seed + i),
            int(lookahead_depth),
            int(sample_interval),
            int(min_empty),
            int(min_tile),
            int(sample_interval_16k),
            float(prob_cutoff),
            str(ntuple_stage_8k) if ntuple_stage_8k is not None else None,
            str(ntuple_stage_16k) if ntuple_stage_16k is not None else None,
        )
        for i in range(games)
    ]

    unique_states: dict[int, None] = {}
    if merge_from:
        for src_path in merge_from:
            if Path(src_path).exists():
                loaded = np.asarray(np.load(src_path, allow_pickle=False), dtype=np.uint64).ravel()
                for bb_int in loaded:
                    b = int(bb_int)
                    mx_exp = max(((b >> (4 * k)) & 0xF) for k in range(16))
                    if (1 << mx_exp) >= int(min_tile):
                        unique_states[b] = None

    games_8k4k = 0
    games_16k = 0
    done = 0

    def _consume(res: dict[str, Any]) -> None:
        nonlocal done, games_8k4k, games_16k
        done += 1
        if res["reached_8k4k"]:
            games_8k4k += 1
        if res.get("reached_16k"):
            games_16k += 1
        for bb in res["states"]:
            unique_states[bb] = None
        if done % 10 == 0 or done == games:
            print(
                f"Collected {done}/{games} games | 8k+4k={games_8k4k} | 16k+={games_16k} | "
                f"unique_states={len(unique_states)} | elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    if workers <= 1:
        for task in tasks:
            _consume(_collect_seed_worker(task))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_collect_seed_worker, task) for task in tasks]
            for fut in as_completed(futures):
                _consume(fut.result())

    arr = np.array(list(unique_states.keys()), dtype=np.uint64)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, arr)
    n_16k = sum(
        1 for b in arr if max((((int(b) >> (4 * k)) & 0xF) for k in range(16))) >= 14
    )
    print(
        f"Saved {arr.size} unique uint64 states ({n_16k} >=16384) from "
        f"{games_8k4k}/{games} 8k+4k & {games_16k}/{games} 16k+ games "
        f"to {output_path} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect endgame bitboards (8192+4096 and/or 16384+) for low-LR TD fine-tuning."
    )
    parser.add_argument("--ntuple-weights", type=Path, default=DEFAULT_COLLECTOR_WEIGHTS)
    parser.add_argument("--games", type=int, default=180)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--lookahead-depth", type=int, default=4)
    parser.add_argument("--sample-interval", type=int, default=10)
    parser.add_argument("--sample-interval-16k", type=int, default=2)
    parser.add_argument("--min-empty", type=int, default=1)
    parser.add_argument("--min-tile", type=int, default=8192)
    parser.add_argument("--prob-cutoff", type=float, default=0.0)
    parser.add_argument("--ntuple-stage-8k", type=Path, default=None)
    parser.add_argument("--ntuple-stage-16k", type=Path, default=None)
    parser.add_argument("--merge-from", type=Path, nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    collect_endgame_states(
        weights_path=args.ntuple_weights,
        games=args.games,
        seed=args.seed,
        lookahead_depth=args.lookahead_depth,
        sample_interval=args.sample_interval,
        min_empty=args.min_empty,
        min_tile=args.min_tile,
        sample_interval_16k=args.sample_interval_16k,
        prob_cutoff=args.prob_cutoff,
        ntuple_stage_8k=args.ntuple_stage_8k,
        ntuple_stage_16k=args.ntuple_stage_16k,
        merge_from=args.merge_from,
        workers=args.workers,
        output_path=args.output,
    )
