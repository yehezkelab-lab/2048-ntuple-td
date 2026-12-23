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
from src.live_ui_agent import choose_adaptive_depth
from src.ntuple_td import (
    DEFAULT_NTUPLE_WEIGHTS_PATH,
    NTupleTDEvaluator,
    board_to_exponents_bitboard,
)

DEFAULT_COLLECTOR_WEIGHTS = PROJECT_ROOT / "models" / "ntuple_td_6t_backoff_g1_2m5.npz"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "models" / "endgame_8k_states.npy"


def _collect_seed_worker(args_tuple: tuple[str, int, int, int, int]) -> dict[str, Any]:
    """Run one seeded game and collect uint64 bitboards with >= 8192 and 2nd >= 4096."""
    weights_str, game_seed, depth, sample_interval, min_empty = args_tuple
    ev = NTupleTDEvaluator.load(Path(weights_str))
    env = Env2048(seed=game_seed)
    board = env.reset(seed=game_seed)

    states: list[int] = []
    steps = 0
    last_recorded_step = -sample_interval
    reached_8k4k = False

    while not env.is_game_over():
        eff_depth = choose_adaptive_depth(board, base_depth=depth)
        bb = board_to_exponents_bitboard(board)
        action, _ = ev.select_best_move_bitboard(
            bb,
            depth=eff_depth,
            endgame_depth5=True,
            endgame_16384=True,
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
            empty_cnt = int(np.sum(board == 0))
            if (
                empty_cnt >= min_empty
                and not env.is_game_over()
                and (len(states) == 0 or (steps - last_recorded_step) >= sample_interval)
            ):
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
    workers: int = 6,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Collect unique 8192+4096 bitboards across seeded games and save as uint64 .npy."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    t0 = time.perf_counter()
    tasks = [
        (str(weights_path), int(seed + i), int(lookahead_depth), int(sample_interval), int(min_empty))
        for i in range(games)
    ]

    unique_states: dict[int, None] = {}
    games_8k4k = 0
    done = 0

    if workers <= 1:
        for task in tasks:
            res = _collect_seed_worker(task)
            done += 1
            if res["reached_8k4k"]:
                games_8k4k += 1
            for bb in res["states"]:
                unique_states[bb] = None
            if done % 10 == 0 or done == games:
                print(
                    f"Collected {done}/{games} games | 8192+4096 games={games_8k4k} | "
                    f"unique_states={len(unique_states)} | elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_collect_seed_worker, task) for task in tasks]
            for fut in as_completed(futures):
                res = fut.result()
                done += 1
                if res["reached_8k4k"]:
                    games_8k4k += 1
                for bb in res["states"]:
                    unique_states[bb] = None
                if done % 10 == 0 or done == games:
                    print(
                        f"Collected {done}/{games} games | 8192+4096 games={games_8k4k} | "
                        f"unique_states={len(unique_states)} | elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )

    arr = np.array(list(unique_states.keys()), dtype=np.uint64)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, arr)
    print(
        f"Saved {arr.size} unique 8192+4096 uint64 states from {games_8k4k}/{games} games "
        f"to {output_path} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect 8192+4096 endgame bitboards for low-LR TD fine-tuning."
    )
    parser.add_argument("--ntuple-weights", type=Path, default=DEFAULT_COLLECTOR_WEIGHTS)
    parser.add_argument("--games", type=int, default=180)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--lookahead-depth", type=int, default=4)
    parser.add_argument("--sample-interval", type=int, default=10)
    parser.add_argument("--min-empty", type=int, default=1)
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
        workers=args.workers,
        output_path=args.output,
    )
