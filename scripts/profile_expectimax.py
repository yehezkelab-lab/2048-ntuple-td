"""Profile C Expectimax move latency across 2048 tile stages (<4096, 4096, 8192, 16384)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.live_ui_agent import choose_adaptive_depth
from src.ntuple_td import NTupleTDEvaluator, board_to_exponents_bitboard

DEFAULT_WEIGHTS = PROJECT_ROOT / "models" / "ntuple_td_6t_backoff_g1_2m5.npz"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts" / "expectimax_profile.json"


def _make_probe_boards() -> list[tuple[str, np.ndarray]]:
    return [
        (
            "lt4096_mid_e6",
            np.array(
                [[2048, 512, 128, 32], [256, 64, 32, 16], [8, 4, 0, 0], [0, 0, 0, 0]],
                dtype=np.int64,
            ),
        ),
        (
            "4096_open_e6",
            np.array(
                [[4096, 1024, 256, 64], [512, 128, 32, 16], [8, 4, 0, 0], [0, 0, 0, 0]],
                dtype=np.int64,
            ),
        ),
        (
            "4096_tight_e3",
            np.array(
                [[4096, 2048, 512, 128], [256, 128, 64, 32], [16, 8, 4, 2], [2, 0, 0, 0]],
                dtype=np.int64,
            ),
        ),
        (
            "8192_open_e6",
            np.array(
                [[8192, 1024, 256, 64], [512, 128, 32, 16], [8, 4, 0, 0], [0, 0, 0, 0]],
                dtype=np.int64,
            ),
        ),
        (
            "8192_4096_e6",
            np.array(
                [[8192, 4096, 512, 128], [256, 128, 32, 16], [8, 4, 0, 0], [0, 0, 0, 0]],
                dtype=np.int64,
            ),
        ),
        (
            "8192_4096_e3",
            np.array(
                [[8192, 4096, 2048, 512], [256, 128, 64, 32], [16, 8, 4, 2], [2, 0, 0, 0]],
                dtype=np.int64,
            ),
        ),
        (
            "8192_4096_e2",
            np.array(
                [[8192, 4096, 2048, 1024], [512, 256, 128, 64], [32, 16, 8, 4], [2, 2, 0, 0]],
                dtype=np.int64,
            ),
        ),
        (
            "16384_4096_e5",
            np.array(
                [[16384, 4096, 1024, 256], [512, 128, 64, 32], [16, 8, 4, 0], [0, 0, 0, 0]],
                dtype=np.int64,
            ),
        ),
        (
            "16384_8192_e3",
            np.array(
                [[16384, 8192, 2048, 512], [256, 128, 64, 32], [16, 8, 4, 2], [2, 0, 0, 0]],
                dtype=np.int64,
            ),
        ),
        (
            "16384_8192_e2",
            np.array(
                [[16384, 8192, 4096, 1024], [512, 256, 128, 64], [32, 16, 8, 4], [2, 2, 0, 0]],
                dtype=np.int64,
            ),
        ),
    ]


def profile_stages(
    weights_path: Path = DEFAULT_WEIGHTS,
    output_path: Path = DEFAULT_OUTPUT,
    repeats: int = 5,
) -> dict[str, Any]:
    ev = NTupleTDEvaluator.load(weights_path)
    rows: list[dict[str, Any]] = []
    for name, board in _make_probe_boards():
        bb = board_to_exponents_bitboard(board)
        empty_cnt = int(np.sum(board == 0))
        flat = np.sort(board.ravel())
        max_tile = int(flat[-1])
        second_max = int(flat[-2])
        adaptive_d = choose_adaptive_depth(board, base_depth=4)

        # Warmup once
        act, val = ev.select_best_move_bitboard(
            bb, depth=adaptive_d, endgame_depth5=True, endgame_16384=True
        )

        times_ms: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            ev.select_best_move_bitboard(
                bb, depth=adaptive_d, endgame_depth5=True, endgame_16384=True
            )
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        mean_ms = float(np.mean(times_ms))
        rows.append(
            {
                "stage": name,
                "max_tile": max_tile,
                "second_max": second_max,
                "empty_cells": empty_cnt,
                "adaptive_depth": adaptive_d,
                "action": act,
                "value": round(val, 2),
                "mean_ms": round(mean_ms, 2),
                "min_ms": round(float(np.min(times_ms)), 2),
                "max_ms": round(float(np.max(times_ms)), 2),
                "moves_per_sec": round(1000.0 / max(1e-6, mean_ms), 2),
            }
        )
        print(
            f"{name:16s} | max={max_tile:5d} 2nd={second_max:4d} empty={empty_cnt} "
            f"d_adapt={adaptive_d} | mean={mean_ms:7.2f} ms ({1000.0/mean_ms:6.2f} moves/s)"
        )

    payload = {
        "weights": str(weights_path),
        "c_backend": ev.using_c_backend,
        "repeats": repeats,
        "rows": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    profile_stages()
