"""Afterstate N-tuple Temporal-Difference evaluator and self-play trainer for 2048."""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

# Ensure project root is importable when invoked as `python src/ntuple_td.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fast_2048 import (
    board_to_bitboard,
    spawn_random_bitboard,
    step_bitboard,
    valid_moves_bitboard,
)

DEFAULT_NTUPLE_WEIGHTS_PATH = PROJECT_ROOT / "models" / "ntuple_td.npz"
DEFAULT_C_DLL_PATH = Path(__file__).resolve().parent / "c_ntuple_td.dll"

_C_FLOAT_P = ctypes.POINTER(ctypes.c_float)
_C_FLOAT_PP = ctypes.POINTER(_C_FLOAT_P)
_C_INT_P = ctypes.POINTER(ctypes.c_int)
_C_UINT8_P = ctypes.POINTER(ctypes.c_uint8)
_C_INT32_P = ctypes.POINTER(ctypes.c_int32)
_C_UINT32_P = ctypes.POINTER(ctypes.c_uint32)
_C_UINT64_P = ctypes.POINTER(ctypes.c_uint64)
_C_DOUBLE_P = ctypes.POINTER(ctypes.c_double)


class NTupleStageC(ctypes.Structure):
    """C descriptor mirroring NTupleStageC in src/c_ntuple_td.c."""

    _fields_ = [
        ("min_exp", ctypes.c_int),
        ("num_tuples", ctypes.c_int),
        ("backoff_split", ctypes.c_int),
        ("max_exp", ctypes.c_int),
        ("tables", _C_FLOAT_PP),
        ("tuple_lens", _C_INT_P),
        ("sym_shifts", _C_UINT8_P),
    ]


def _load_c_backend(dll_path: Path = DEFAULT_C_DLL_PATH) -> ctypes.CDLL | None:
    """Load the compiled C N-tuple TD DLL via ctypes if present, else return None."""
    if not dll_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(dll_path))
        lib.init_tables_c.argtypes = []
        lib.init_tables_c.restype = None

        lib.step_bitboard_c.argtypes = [ctypes.c_uint64, ctypes.c_int, _C_UINT32_P]
        lib.step_bitboard_c.restype = ctypes.c_uint64

        lib.eval_afterstate_c.argtypes = [
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            _C_FLOAT_PP,
            _C_INT_P,
            _C_UINT8_P,
        ]
        lib.eval_afterstate_c.restype = ctypes.c_double

        lib.update_afterstate_c.argtypes = [
            ctypes.c_uint64,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            _C_FLOAT_PP,
            _C_INT_P,
            _C_UINT8_P,
        ]
        lib.update_afterstate_c.restype = ctypes.c_double

        lib.train_ntuple_batch_c.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            _C_FLOAT_PP,
            _C_INT_P,
            _C_UINT8_P,
            _C_INT32_P,
            _C_INT32_P,
            _C_INT32_P,
            _C_INT32_P,
        ]
        lib.train_ntuple_batch_c.restype = ctypes.c_int

        if hasattr(lib, "train_ntuple_batch_replay_c"):
            lib.train_ntuple_batch_replay_c.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                _C_FLOAT_PP,
                _C_INT_P,
                _C_UINT8_P,
                _C_UINT64_P,
                ctypes.c_int,
                ctypes.c_double,
                _C_INT32_P,
                _C_INT32_P,
                _C_INT32_P,
                _C_INT32_P,
            ]
            lib.train_ntuple_batch_replay_c.restype = ctypes.c_int

        lib.expectimax_best_move_c.argtypes = [
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_uint32,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            _C_FLOAT_PP,
            _C_INT_P,
            _C_UINT8_P,
            _C_DOUBLE_P,
        ]
        lib.expectimax_best_move_c.restype = ctypes.c_int

        if hasattr(lib, "expectimax_best_move_staged_c"):
            lib.expectimax_best_move_staged_c.argtypes = [
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_uint32,
                ctypes.c_double,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(NTupleStageC),
                _C_DOUBLE_P,
            ]
            lib.expectimax_best_move_staged_c.restype = ctypes.c_int

        if hasattr(lib, "expectimax_best_move_staged_prob_c"):
            lib.expectimax_best_move_staged_prob_c.argtypes = [
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_uint32,
                ctypes.c_double,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(NTupleStageC),
                ctypes.c_double,
                _C_DOUBLE_P,
            ]
            lib.expectimax_best_move_staged_prob_c.restype = ctypes.c_int

        if hasattr(lib, "expectimax_best_move_staged_budget_c"):
            lib.expectimax_best_move_staged_budget_c.argtypes = [
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_uint32,
                ctypes.c_double,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(NTupleStageC),
                ctypes.c_double,
                ctypes.c_int64,
                _C_DOUBLE_P,
                _C_INT_P,
            ]
            lib.expectimax_best_move_staged_budget_c.restype = ctypes.c_int

        lib.init_tables_c()
        return lib
    except OSError:
        return None


_C_LIB: ctypes.CDLL | None = _load_c_backend()


def has_c_backend() -> bool:
    """Return True when src/c_ntuple_td.dll is loaded and available."""
    return _C_LIB is not None


def step_bitboard_c_wrapper(bb: int, action: int) -> tuple[int, int]:
    """Call native C step_bitboard_c when loaded, falling back to Python fast_2048."""
    if _C_LIB is None:
        return step_bitboard(bb, action)
    rew = ctypes.c_uint32(0)
    next_bb = int(_C_LIB.step_bitboard_c(ctypes.c_uint64(bb), int(action), ctypes.byref(rew)))
    return next_bb, int(rew.value)

# Compact 4- and 5-cell tuple templates (legacy layout, ~5.5 MB RAM, compatible with ntuple_td_c1m.npz).
COMPACT_NTUPLE_TEMPLATES: tuple[tuple[tuple[int, int], ...], ...] = (
    ((0, 0), (0, 1), (0, 2), (0, 3)),
    ((1, 0), (1, 1), (1, 2), (1, 3)),
    ((0, 0), (0, 1), (1, 0), (1, 1)),
    ((0, 0), (0, 1), (0, 2), (1, 0)),
    ((0, 0), (0, 1), (0, 2), (1, 2), (1, 1)),
)

# Standard Yeh et al. / Matsuzaki 4x6-tuple layout (4 tables x 16^6 x 4B = 256 MB RAM).
# Covers outer/inner 2x3 boxes and outer/inner 4-cell lines + adjacent pairs under exact 8-fold D4 symmetry.
SIX_TUPLE_TEMPLATES: tuple[tuple[tuple[int, int], ...], ...] = (
    ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)),
    ((1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)),
    ((0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)),
    ((1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1)),
)

# Dense 4-tuple sub-patterns used as coarse backoff inside '6tuple_backoff' (~1.0 MB RAM).
FOUR_TUPLE_BACKOFF_TEMPLATES: tuple[tuple[tuple[int, int], ...], ...] = (
    ((0, 0), (0, 1), (0, 2), (0, 3)),
    ((1, 0), (1, 1), (1, 2), (1, 3)),
    ((0, 0), (0, 1), (1, 0), (1, 1)),
    ((0, 0), (0, 1), (0, 2), (1, 0)),
)

# Combined 4x4-tuple + 4x6-tuple two-stage residual layout (257 MB RAM total):
# Dense 4-tuples provide trained fallback estimates when high-tile (4096+/8192+) 6-tuples are unseen (0.0).
SIX_TUPLE_BACKOFF_TEMPLATES: tuple[tuple[tuple[int, int], ...], ...] = (
    *FOUR_TUPLE_BACKOFF_TEMPLATES,
    *SIX_TUPLE_TEMPLATES,
)

# Extended v2 layout: 6x4-tuple coarse + 6x6-tuple fine residual (~385.5 MB RAM per stage).
# Adds central 2x2 / T-4-tuples and corner 3-2-1 triangle + serpentine edge-turn 6-tuples.
FOUR_TUPLE_V2_BACKOFF_TEMPLATES: tuple[tuple[tuple[int, int], ...], ...] = (
    *FOUR_TUPLE_BACKOFF_TEMPLATES,
    ((1, 1), (1, 2), (2, 1), (2, 2)),
    ((0, 0), (0, 1), (1, 1), (2, 1)),
)

SIX_TUPLE_V2_TEMPLATES: tuple[tuple[tuple[int, int], ...], ...] = (
    *SIX_TUPLE_TEMPLATES,
    ((0, 0), (0, 1), (0, 2), (1, 2), (1, 3), (2, 3)),
    ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0)),
)

SIX_TUPLE_V2_BACKOFF_TEMPLATES: tuple[tuple[tuple[int, int], ...], ...] = (
    *FOUR_TUPLE_V2_BACKOFF_TEMPLATES,
    *SIX_TUPLE_V2_TEMPLATES,
)

BACKOFF_LAYOUT_SPLITS: dict[str, int] = {
    "6tuple_backoff": len(FOUR_TUPLE_BACKOFF_TEMPLATES),
    "6tuple_v2_backoff": len(FOUR_TUPLE_V2_BACKOFF_TEMPLATES),
}

NTUPLE_LAYOUTS: dict[str, tuple[tuple[tuple[int, int], ...], ...]] = {
    "compact": COMPACT_NTUPLE_TEMPLATES,
    "6tuple": SIX_TUPLE_TEMPLATES,
    "6tuple_backoff": SIX_TUPLE_BACKOFF_TEMPLATES,
    "6tuple_v2_backoff": SIX_TUPLE_V2_BACKOFF_TEMPLATES,
}

DEFAULT_NTUPLE_TEMPLATES = COMPACT_NTUPLE_TEMPLATES


def _infer_layout_name(
    tuples: tuple[tuple[tuple[int, int], ...], ...],
) -> str:
    for name, template in NTUPLE_LAYOUTS.items():
        if tuples == template:
            return name
    return "custom"


def _dihedral_coords(r: int, c: int, sym_idx: int) -> tuple[int, int]:
    """Map (r, c) in a 4x4 grid under symmetry index 0..7 (D4 dihedral group)."""
    if sym_idx >= 4:
        c = 3 - c
    rot = sym_idx & 3
    for _ in range(rot):
        r, c = c, 3 - r
    return r, c


def _build_symmetry_shifts(
    tuples: Sequence[tuple[tuple[int, int], ...]],
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Precompute bitboard nibble shifts for every (tuple, 8-dihedral symmetry) pair."""
    all_shifts: list[tuple[tuple[int, ...], ...]] = []
    for coords in tuples:
        sym_groups: list[tuple[int, ...]] = []
        for sym_idx in range(8):
            shifts = []
            for r, c in coords:
                sr, sc = _dihedral_coords(r, c, sym_idx)
                pos = (sr << 2) | sc
                shifts.append((15 - pos) << 2)
            sym_groups.append(tuple(shifts))
        all_shifts.append(tuple(sym_groups))
    return tuple(all_shifts)


def board_to_exponents_bitboard(board: np.ndarray) -> int:
    """Pack a 4x4 tile-value board into a 64-bit exponent bitboard (clamping >32768 to 15)."""
    bb = board_to_bitboard(board)
    if bb is not None:
        return bb
    packed = 0
    for r in range(4):
        for c in range(4):
            val = int(board[r, c])
            exp = min(15, val.bit_length() - 1) if val > 0 else 0
            packed = (packed << 4) | exp
    return packed


def _random_initial_bitboard(rng: np.random.Generator) -> int:
    bb = spawn_random_bitboard(0, rng)
    return spawn_random_bitboard(bb, rng)


class NTupleTDEvaluator:
    """Symmetric 8-fold N-tuple afterstate value function trained via TD(0) / TD(lambda)."""

    def __init__(
        self,
        tuples: Sequence[Sequence[Sequence[int]]] | None = None,
        *,
        layout: str | None = None,
        max_exp: int = 15,
        backoff_split: int | None = None,
        weights: Sequence[np.ndarray] | None = None,
        metadata: dict[str, Any] | None = None,
        use_c: bool = True,
        endgame_evaluator: "NTupleTDEvaluator | None" = None,
        endgame_min_tile: int | None = None,
        stage_evaluators: Sequence[tuple[int, "NTupleTDEvaluator"]] | None = None,
    ) -> None:
        if tuples is not None:
            raw_tuples = tuples
        elif layout is not None:
            if layout not in NTUPLE_LAYOUTS:
                raise ValueError(
                    f"Unknown N-tuple layout '{layout}'. Expected one of: {sorted(NTUPLE_LAYOUTS)}."
                )
            raw_tuples = NTUPLE_LAYOUTS[layout]
        else:
            raw_tuples = DEFAULT_NTUPLE_TEMPLATES

        self.tuples: tuple[tuple[tuple[int, int], ...], ...] = tuple(
            tuple((int(r), int(c)) for r, c in coords) for coords in raw_tuples
        )
        if not self.tuples:
            raise ValueError("NTupleTDEvaluator requires at least one coordinate tuple.")
        for coords in self.tuples:
            if not (1 <= len(coords) <= 6):
                raise ValueError(
                    f"Each tuple must contain 1..6 cells; got {len(coords)}."
                )
            for r, c in coords:
                if not (0 <= r < 4 and 0 <= c < 4):
                    raise ValueError(f"Tuple coordinate out of bounds: {(r, c)}")

        self.max_exp = int(max_exp)
        if not (1 <= self.max_exp <= 15):
            raise ValueError(f"max_exp must be in 1..15; got {self.max_exp}.")
        self.base = self.max_exp + 1
        self.layout_name = _infer_layout_name(self.tuples)
        if backoff_split is not None:
            resolved_split = int(backoff_split)
        else:
            resolved_split = BACKOFF_LAYOUT_SPLITS.get(self.layout_name, 0)
        if not (0 <= resolved_split < len(self.tuples)):
            raise ValueError(
                f"backoff_split must be in 0..{len(self.tuples) - 1}; got {resolved_split}."
            )
        self.backoff_split = resolved_split
        self._sym_shifts = _build_symmetry_shifts(self.tuples)
        self._num_features = len(self.tuples) * 8
        self._use_c = bool(use_c)

        if weights is not None:
            if len(weights) != len(self.tuples):
                raise ValueError(
                    f"Expected {len(self.tuples)} weight tables for layout '{self.layout_name}', "
                    f"got {len(weights)}."
                )
            tables: list[np.ndarray] = []
            for idx, (coords, tbl) in enumerate(zip(self.tuples, weights)):
                expected_size = self.base ** len(coords)
                arr = np.ascontiguousarray(tbl, dtype=np.float32)
                if arr.ndim != 1 or arr.shape[0] != expected_size:
                    raise ValueError(
                        f"Weight table {idx} shape mismatch for layout '{self.layout_name}' "
                        f"(tuple_len={len(coords)}, max_exp={self.max_exp}): "
                        f"expected ({expected_size},), got {arr.shape}."
                    )
                tables.append(arr.copy())
            self.tables = tables
        else:
            self.tables = [
                np.zeros(self.base ** len(coords), dtype=np.float32)
                for coords in self.tuples
            ]

        self._init_c_views()

        self.metadata: dict[str, Any] = dict(metadata or {})
        self.metadata.setdefault("episodes_trained", 0)
        self.metadata.setdefault("total_steps", 0)
        self.metadata.setdefault("best_score", 0)
        self.metadata.setdefault("max_tile", 0)

        self._stages: list[tuple[int, NTupleTDEvaluator]] = []
        if stage_evaluators is not None:
            self.attach_stages(stage_evaluators)
        elif endgame_evaluator is not None:
            eff_endgame_tile = endgame_min_tile
            if eff_endgame_tile is None and self.metadata.get("endgame_min_tile") is not None:
                eff_endgame_tile = int(self.metadata["endgame_min_tile"])
            min_exp = (
                min(15, int(eff_endgame_tile).bit_length() - 1)
                if eff_endgame_tile is not None and int(eff_endgame_tile) > 0
                else 13
            )
            self.attach_stages([(1 << min_exp, endgame_evaluator)])
        else:
            self._endgame_evaluator = None
            self._endgame_min_exp = 0
            self._init_c_stages()

    def attach_stages(
        self, stage_evaluators: Sequence[tuple[int, "NTupleTDEvaluator"]]
    ) -> None:
        """Configure descending tile-threshold stage evaluators and refresh C stage structs."""
        stages: list[tuple[int, NTupleTDEvaluator]] = []
        for min_tile, stage_ev in stage_evaluators:
            tile_val = int(min_tile)
            if tile_val > 0:
                stages.append((min(15, tile_val.bit_length() - 1), stage_ev))
        stages.sort(key=lambda item: item[0], reverse=True)
        self._stages = stages
        self._endgame_evaluator = stages[0][1] if stages else None
        self._endgame_min_exp = stages[0][0] if stages else 0
        self._init_c_stages()

    @property
    def memory_bytes(self) -> int:
        """Total RAM in bytes occupied by all N-tuple weight tables."""
        return sum(int(tbl.nbytes) for tbl in self.tables)

    def _init_c_views(self) -> None:
        num_t = len(self.tuples)
        self._c_table_ptrs = (_C_FLOAT_P * num_t)(
            *(tbl.ctypes.data_as(_C_FLOAT_P) for tbl in self.tables)
        )
        self._c_tuple_lens = (ctypes.c_int * num_t)(*(len(c) for c in self.tuples))
        shifts_arr = np.zeros((num_t, 8, 6), dtype=np.uint8)
        for t_idx, sym_groups in enumerate(self._sym_shifts):
            for s_idx, shifts in enumerate(sym_groups):
                for k_idx, sh in enumerate(shifts):
                    shifts_arr[t_idx, s_idx, k_idx] = int(sh)
        self._c_sym_shifts_arr = np.ascontiguousarray(shifts_arr, dtype=np.uint8)
        self._c_sym_shifts_ptr = self._c_sym_shifts_arr.ctypes.data_as(_C_UINT8_P)

    def _build_c_stage_struct(self, min_exp: int) -> NTupleStageC:
        return NTupleStageC(
            min_exp=int(min_exp),
            num_tuples=len(self.tuples),
            backoff_split=self.backoff_split,
            max_exp=self.max_exp,
            tables=self._c_table_ptrs,
            tuple_lens=self._c_tuple_lens,
            sym_shifts=self._c_sym_shifts_ptr,
        )

    def _init_c_stages(self) -> None:
        self._c_stages_arr: Any = None
        self._c_stage_count: int = 0
        self._c_single_stage_arr: Any = None
        self.last_depth_reached: int = 0
        if not self.using_c_backend:
            return
        self._c_single_stage_arr = (NTupleStageC * 1)(self._build_c_stage_struct(0))
        if not self._stages:
            return
        for _, stage_ev in self._stages:
            if not stage_ev.using_c_backend:
                return
        stage_structs = [
            stage_ev._build_c_stage_struct(min_exp) for min_exp, stage_ev in self._stages
        ]
        if all(min_exp > 0 for min_exp, _ in self._stages):
            stage_structs.append(self._build_c_stage_struct(0))
        if len(stage_structs) > 4:
            return
        arr_type = NTupleStageC * len(stage_structs)
        self._c_stages_arr = arr_type(*stage_structs)
        self._c_stage_count = len(stage_structs)

    @property
    def using_c_backend(self) -> bool:
        return bool(self._use_c and _C_LIB is not None and len(self.tuples) <= 16)

    def _encode_index(self, bb: int, shifts: tuple[int, ...]) -> int:
        idx = 0
        base = self.base
        max_exp = self.max_exp
        for shift in shifts:
            exp = (bb >> shift) & 0xF
            if exp > max_exp:
                exp = max_exp
            idx = idx * base + exp
        return idx

    def _eval_range_py(self, bb: int, start_t: int, end_t: int) -> float:
        count = end_t - start_t
        if count <= 0:
            return 0.0
        total = 0.0
        for t_idx in range(start_t, end_t):
            table = self.tables[t_idx]
            for shifts in self._sym_shifts[t_idx]:
                total += float(table[self._encode_index(bb, shifts)])
        return total / float(count * 8)

    def _evaluate_afterstate_bitboard_py(self, bb: int) -> float:
        if 0 < self.backoff_split < len(self.tuples):
            coarse = self._eval_range_py(bb, 0, self.backoff_split)
            fine = self._eval_range_py(bb, self.backoff_split, len(self.tuples))
            return coarse + fine
        return self._eval_range_py(bb, 0, len(self.tuples))

    @property
    def has_endgame_stage(self) -> bool:
        """Return True when one or more linked stage evaluators are attached."""
        return bool(self._stages)

    @property
    def endgame_evaluator(self) -> "NTupleTDEvaluator | None":
        """Highest-threshold linked evaluator (or None for single-stage checkpoints)."""
        return self._stages[0][1] if self._stages else None

    @property
    def stage_evaluators(self) -> tuple[tuple[int, "NTupleTDEvaluator"], ...]:
        """Tuple of (min_tile, evaluator) sorted from highest tile threshold to lowest."""
        return tuple((1 << min_exp, ev) for min_exp, ev in self._stages)

    def _resolve_active_evaluator(self, bb: int) -> "NTupleTDEvaluator":
        if not self._stages:
            return self
        max_exp = _max_exp_from_bitboard(bb)
        for min_exp, stage_ev in self._stages:
            if max_exp >= min_exp:
                return stage_ev
        return self

    def evaluate_afterstate_bitboard(self, bb: int) -> float:
        """Evaluate an afterstate bitboard using exact 8-fold dihedral symmetry averaging."""
        target_ev = self._resolve_active_evaluator(bb)
        if target_ev is not self:
            return target_ev.evaluate_afterstate_bitboard(bb)
        if self.using_c_backend and _C_LIB is not None:
            return float(
                _C_LIB.eval_afterstate_c(
                    ctypes.c_uint64(bb),
                    len(self.tuples),
                    self.backoff_split,
                    self.max_exp,
                    self._c_table_ptrs,
                    self._c_tuple_lens,
                    self._c_sym_shifts_ptr,
                )
            )
        return self._evaluate_afterstate_bitboard_py(bb)

    def evaluate_afterstate(self, board: np.ndarray) -> float:
        """Evaluate a 4x4 tile-value afterstate board with 8-fold symmetry averaging."""
        return self.evaluate_afterstate_bitboard(board_to_exponents_bitboard(board))

    @property
    def default_deshape_weight(self) -> float:
        """Corner-shaping potential weight to add back at inference (+phi) to undo training bias."""
        if "corner_shaping" in self.metadata:
            return float(self.metadata["corner_shaping"])
        if int(self.metadata.get("episodes_trained", 0)) > 0:
            return 25.0
        return 0.0

    def select_best_move_bitboard(
        self,
        bb: int,
        *,
        depth: int = 3,
        discount: float | None = None,
        excluded_actions: set[int] | None = None,
        deshape: bool = True,
        corner_shaping: float | None = None,
        endgame_depth5: bool = True,
        endgame_16384: bool = False,
        time_budget_ms: float = 0.0,
        node_budget: int = 0,
        prob_cutoff: float = 0.0,
    ) -> tuple[int, float]:
        """Select best valid move via C afterstate Expectimax (depth 1..8) with optional budget/prob_cutoff & Python fallback."""
        eff_prob_cutoff = float(prob_cutoff)
        if eff_prob_cutoff < 0.0:
            raise ValueError(f"prob_cutoff must be >= 0.0; got {prob_cutoff}")
        use_staged_c = bool(
            self._stages
            and self._c_stages_arr is not None
            and self._c_stage_count > 0
            and self.using_c_backend
            and _C_LIB is not None
            and hasattr(_C_LIB, "expectimax_best_move_staged_c")
        )
        eff_time_budget = float(time_budget_ms)
        eff_node_budget = int(node_budget)
        has_budget = eff_time_budget > 0.0 or eff_node_budget > 0
        use_budget_c = bool(
            has_budget
            and self.using_c_backend
            and _C_LIB is not None
            and hasattr(_C_LIB, "expectimax_best_move_staged_budget_c")
            and (
                (self._stages and self._c_stages_arr is not None and self._c_stage_count > 0)
                or (not self._stages and self._c_single_stage_arr is not None)
            )
        )
        use_prob_c = bool(
            not has_budget
            and (eff_prob_cutoff > 0.0 or int(depth) > 6)
            and self.using_c_backend
            and _C_LIB is not None
            and hasattr(_C_LIB, "expectimax_best_move_staged_prob_c")
            and (
                (self._stages and self._c_stages_arr is not None and self._c_stage_count > 0)
                or (not self._stages and self._c_single_stage_arr is not None)
            )
        )
        root_ev = self._resolve_active_evaluator(bb)
        if not use_staged_c and not use_budget_c and not use_prob_c and root_ev is not self:
            return root_ev.select_best_move_bitboard(
                bb,
                depth=depth,
                discount=discount,
                excluded_actions=excluded_actions,
                deshape=deshape,
                corner_shaping=corner_shaping,
                endgame_depth5=endgame_depth5,
                endgame_16384=endgame_16384,
                time_budget_ms=time_budget_ms,
                node_budget=node_budget,
                prob_cutoff=prob_cutoff,
            )
        excluded_mask = 0
        if excluded_actions:
            for act in excluded_actions:
                if 0 <= int(act) < 4:
                    excluded_mask |= 1 << int(act)

        param_ev = root_ev if (use_staged_c or use_budget_c or use_prob_c) else self
        eff_discount = (
            float(discount)
            if discount is not None
            else float(param_ev.metadata.get("gamma", 0.99))
        )
        eff_corner_shaping = (
            0.0
            if not deshape
            else (
                float(corner_shaping)
                if corner_shaping is not None
                else param_ev.default_deshape_weight
            )
        )

        if use_budget_c and _C_LIB is not None:
            best_score = ctypes.c_double(0.0)
            depth_reached = ctypes.c_int(0)
            c_stages = self._c_stages_arr if self._stages else self._c_single_stage_arr
            c_count = self._c_stage_count if self._stages else 1
            action = int(
                _C_LIB.expectimax_best_move_staged_budget_c(
                    ctypes.c_uint64(bb),
                    int(depth),
                    eff_discount,
                    ctypes.c_uint32(excluded_mask),
                    float(eff_corner_shaping),
                    1 if endgame_depth5 else 0,
                    1 if endgame_16384 else 0,
                    c_count,
                    c_stages,
                    eff_time_budget,
                    eff_node_budget,
                    ctypes.byref(best_score),
                    ctypes.byref(depth_reached),
                )
            )
            self.last_depth_reached = int(depth_reached.value)
            return action, float(best_score.value)

        if use_prob_c and _C_LIB is not None:
            best_score = ctypes.c_double(0.0)
            c_stages = self._c_stages_arr if self._stages else self._c_single_stage_arr
            c_count = self._c_stage_count if self._stages else 1
            action = int(
                _C_LIB.expectimax_best_move_staged_prob_c(
                    ctypes.c_uint64(bb),
                    int(depth),
                    eff_discount,
                    ctypes.c_uint32(excluded_mask),
                    float(eff_corner_shaping),
                    1 if endgame_depth5 else 0,
                    1 if endgame_16384 else 0,
                    c_count,
                    c_stages,
                    eff_prob_cutoff,
                    ctypes.byref(best_score),
                )
            )
            return action, float(best_score.value)

        if use_staged_c and _C_LIB is not None:
            best_score = ctypes.c_double(0.0)
            action = int(
                _C_LIB.expectimax_best_move_staged_c(
                    ctypes.c_uint64(bb),
                    int(depth),
                    eff_discount,
                    ctypes.c_uint32(excluded_mask),
                    float(eff_corner_shaping),
                    1 if endgame_depth5 else 0,
                    1 if endgame_16384 else 0,
                    self._c_stage_count,
                    self._c_stages_arr,
                    ctypes.byref(best_score),
                )
            )
            return action, float(best_score.value)

        if self.using_c_backend and _C_LIB is not None:
            best_score = ctypes.c_double(0.0)
            action = int(
                _C_LIB.expectimax_best_move_c(
                    ctypes.c_uint64(bb),
                    int(depth),
                    eff_discount,
                    ctypes.c_uint32(excluded_mask),
                    float(eff_corner_shaping),
                    1 if endgame_depth5 else 0,
                    1 if endgame_16384 else 0,
                    len(self.tuples),
                    self.backoff_split,
                    self.max_exp,
                    self._c_table_ptrs,
                    self._c_tuple_lens,
                    self._c_sym_shifts_ptr,
                    ctypes.byref(best_score),
                )
            )
            return action, float(best_score.value)

        best_action = -1
        best_val = -float("inf")
        for action in valid_moves_bitboard(bb):
            if (excluded_mask & (1 << action)) != 0:
                continue
            cand_bb, cand_rew = step_bitboard(bb, action)
            leaf_val = self.evaluate_afterstate_bitboard(cand_bb)
            if eff_corner_shaping > 0.0:
                _, _, phi = _bitboard_any_corner_potential(cand_bb, eff_corner_shaping)
                leaf_val += phi
            val = float(cand_rew) + eff_discount * leaf_val
            if val > best_val:
                best_val = val
                best_action = action
        return best_action, (best_val if best_action >= 0 else 0.0)

    def _apply_bitboard_delta_range(
        self,
        bb: int,
        td_error: float,
        lr: float,
        start_t: int,
        end_t: int,
    ) -> None:
        """Apply exact feature-norm-normalized TD update over a range of tables."""
        count = end_t - start_t
        if count <= 0:
            return
        counts: dict[tuple[int, int], int] = {}
        for t_idx in range(start_t, end_t):
            for shifts in self._sym_shifts[t_idx]:
                key = (t_idx, self._encode_index(bb, shifts))
                counts[key] = counts.get(key, 0) + 1

        sum_sq = sum(c * c for c in counts.values())
        num_features = float(count * 8)
        step = (float(lr) * num_features / float(max(1, sum_sq))) * td_error
        for (t_idx, idx), freq in counts.items():
            table = self.tables[t_idx]
            table[idx] = float(table[idx]) + step * float(freq)

    def update_afterstate_bitboard(
        self,
        bb: int,
        target: float | None = None,
        *,
        reward: float = 0.0,
        next_afterstate_bb: int | None = None,
        done: bool = False,
        lr: float = 0.1,
        gamma: float = 0.99,
    ) -> float:
        """Perform one TD(0) update on an afterstate bitboard and return TD error."""
        if target is None:
            next_val = (
                0.0
                if (done or next_afterstate_bb is None)
                else self.evaluate_afterstate_bitboard(next_afterstate_bb)
            )
            effective_target = float(reward) + float(gamma) * next_val
        else:
            effective_target = float(target)

        if self.using_c_backend and _C_LIB is not None:
            return float(
                _C_LIB.update_afterstate_c(
                    ctypes.c_uint64(bb),
                    float(effective_target),
                    float(lr),
                    len(self.tuples),
                    self.backoff_split,
                    self.max_exp,
                    self._c_table_ptrs,
                    self._c_tuple_lens,
                    self._c_sym_shifts_ptr,
                )
            )

        if 0 < self.backoff_split < len(self.tuples):
            v_coarse = self._eval_range_py(bb, 0, self.backoff_split)
            v_fine = self._eval_range_py(bb, self.backoff_split, len(self.tuples))
            td_total = effective_target - (v_coarse + v_fine)
            self._apply_bitboard_delta_range(
                bb, effective_target - v_coarse, lr, 0, self.backoff_split
            )
            v_coarse_after = self._eval_range_py(bb, 0, self.backoff_split)
            self._apply_bitboard_delta_range(
                bb,
                effective_target - (v_coarse_after + v_fine),
                lr,
                self.backoff_split,
                len(self.tuples),
            )
            return td_total

        pred = self._eval_range_py(bb, 0, len(self.tuples))
        td_error = effective_target - pred
        self._apply_bitboard_delta_range(bb, td_error, lr, 0, len(self.tuples))
        return td_error

    def update_afterstate(
        self,
        board: np.ndarray,
        target: float | None = None,
        *,
        reward: float = 0.0,
        next_afterstate: np.ndarray | None = None,
        done: bool = False,
        lr: float = 0.1,
        gamma: float = 0.99,
    ) -> float:
        """Perform one TD(0) update on a 4x4 tile-value afterstate board."""
        bb = board_to_exponents_bitboard(board)
        next_bb = (
            None
            if next_afterstate is None
            else board_to_exponents_bitboard(next_afterstate)
        )
        return self.update_afterstate_bitboard(
            bb,
            target=target,
            reward=reward,
            next_afterstate_bb=next_bb,
            done=done,
            lr=lr,
            gamma=gamma,
        )

    def update_trajectory_td_lambda(
        self,
        afterstate_bbs: Sequence[int],
        rewards_after: Sequence[float],
        *,
        lr: float = 0.1,
        gamma: float = 0.99,
        lam: float = 0.0,
    ) -> float:
        """Update all afterstates along a completed episode trajectory via backward TD(lambda)."""
        if len(afterstate_bbs) != len(rewards_after):
            raise ValueError("afterstate_bbs and rewards_after must have the same length.")
        if not afterstate_bbs:
            return 0.0

        lam_val = min(1.0, max(0.0, float(lam)))
        gamma_val = float(gamma)
        next_return = 0.0
        next_value = 0.0
        total_abs_td = 0.0

        for idx in range(len(afterstate_bbs) - 1, -1, -1):
            bb = int(afterstate_bbs[idx])
            rew = float(rewards_after[idx])
            target = rew + gamma_val * (
                (1.0 - lam_val) * next_value + lam_val * next_return
            )
            td_err = self.update_afterstate_bitboard(bb, target=target, lr=lr)
            total_abs_td += abs(td_err)
            next_return = target
            next_value = self.evaluate_afterstate_bitboard(bb)

        return total_abs_td / float(len(afterstate_bbs))

    def save(self, path: str | Path = DEFAULT_NTUPLE_WEIGHTS_PATH) -> Path:
        """Save tuple weight tables (.npz) and companion metadata (.json)."""
        out_path = Path(path)
        if out_path.suffix != ".npz":
            out_path = out_path.with_suffix(".npz")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        arrays = {f"table_{i}": tbl for i, tbl in enumerate(self.tables)}
        np.savez_compressed(out_path, **arrays)

        meta_path = out_path.with_suffix(".json")
        payload = {
            "version": 2,
            "layout": self.layout_name,
            "backoff_split": self.backoff_split,
            "max_exp": self.max_exp,
            "tuples": [[list(cell) for cell in coords] for coords in self.tuples],
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            **self.metadata,
        }
        meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path = DEFAULT_NTUPLE_WEIGHTS_PATH,
        *,
        use_c: bool = True,
        expected_layout: str | None = None,
        _load_endgame: bool = True,
    ) -> "NTupleTDEvaluator":
        """Load N-tuple weight tables (.npz) and companion metadata (.json)."""
        npz_path = Path(path)
        if npz_path.suffix != ".npz":
            npz_path = npz_path.with_suffix(".npz")
        if not npz_path.exists():
            raise FileNotFoundError(f"N-tuple weights file not found: {npz_path}")

        meta_path = npz_path.with_suffix(".json")
        metadata: dict[str, Any] = {}
        tuples_spec: Any = None
        layout_meta: str | None = None
        backoff_split_meta: int | None = None
        max_exp = 15
        if meta_path.exists():
            raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(raw_meta, dict):
                tuples_spec = raw_meta.get("tuples")
                layout_meta = raw_meta.get("layout")
                if "backoff_split" in raw_meta:
                    backoff_split_meta = int(raw_meta["backoff_split"])
                max_exp = int(raw_meta.get("max_exp", 15))
                metadata = {
                    k: v
                    for k, v in raw_meta.items()
                    if k not in ("version", "layout", "backoff_split", "max_exp", "tuples", "updated_at")
                }

        if tuples_spec is not None:
            resolved_tuples = tuples_spec
        elif layout_meta is not None and layout_meta in NTUPLE_LAYOUTS:
            resolved_tuples = NTUPLE_LAYOUTS[layout_meta]
        else:
            resolved_tuples = DEFAULT_NTUPLE_TEMPLATES

        with np.load(npz_path, allow_pickle=False) as archive:
            expected_keys = [f"table_{i}" for i in range(len(resolved_tuples))]
            missing = [k for k in expected_keys if k not in archive.files]
            if missing:
                raise ValueError(
                    f"Checkpoint {npz_path} is missing expected weight tables {missing} "
                    f"(found keys: {archive.files})."
                )
            weights = [archive[k] for k in expected_keys]

        loaded_stages: list[tuple[int, NTupleTDEvaluator]] = []
        if _load_endgame:
            raw_stages = metadata.get("stages")
            if isinstance(raw_stages, list):
                for entry in raw_stages:
                    if not isinstance(entry, dict) or not entry.get("weights"):
                        continue
                    min_tile_val = int(entry.get("min_tile", 8192))
                    resolved_stage = _resolve_linked_checkpoint_path(
                        npz_path, str(entry["weights"])
                    )
                    stage_ev = cls.load(
                        resolved_stage,
                        use_c=use_c,
                        _load_endgame=False,
                    )
                    loaded_stages.append((min_tile_val, stage_ev))
            elif metadata.get("endgame_weights"):
                resolved_ew = _resolve_linked_checkpoint_path(
                    npz_path, str(metadata["endgame_weights"])
                )
                min_tile_val = (
                    int(metadata["endgame_min_tile"])
                    if metadata.get("endgame_min_tile") is not None
                    else 8192
                )
                endgame_eval = cls.load(
                    resolved_ew,
                    use_c=use_c,
                    _load_endgame=False,
                )
                loaded_stages.append((min_tile_val, endgame_eval))

        loaded = cls(
            tuples=resolved_tuples,
            max_exp=max_exp,
            backoff_split=backoff_split_meta,
            weights=weights,
            metadata=metadata,
            use_c=use_c,
            stage_evaluators=loaded_stages or None,
        )
        if expected_layout is not None and loaded.layout_name != expected_layout:
            raise ValueError(
                f"Checkpoint {npz_path} has layout '{loaded.layout_name}', "
                f"which does not match expected layout '{expected_layout}'."
            )
        return loaded


def _bitboard_any_corner_potential(bb: int, corner_shaping: float) -> tuple[int, bool, float]:
    """Return (max_exp, max_tile_in_any_corner, symmetric_corner_potential)."""
    max_exp = 0
    tmp = bb
    for _ in range(16):
        exp = tmp & 0xF
        if exp > max_exp:
            max_exp = exp
        tmp >>= 4
    corner_exps = (
        (bb >> 60) & 0xF,
        (bb >> 48) & 0xF,
        (bb >> 12) & 0xF,
        bb & 0xF,
    )
    in_corner = max_exp > 0 and max_exp in corner_exps
    if corner_shaping <= 0.0 or max_exp < 4:
        return max_exp, in_corner, 0.0
    phi = float(corner_shaping) * float(max_exp) * (1.0 if in_corner else -1.0)
    return max_exp, in_corner, phi


def _resolve_linked_checkpoint_path(base_npz: Path, raw_path: str | Path) -> Path:
    """Resolve a linked stage checkpoint relative to base checkpoint or project root."""
    cand = Path(raw_path)
    if cand.is_absolute():
        return cand
    if (base_npz.parent / cand).exists():
        return base_npz.parent / cand
    if (PROJECT_ROOT / cand).exists():
        return PROJECT_ROOT / cand
    return base_npz.parent / cand


def _max_exp_from_bitboard(bb: int) -> int:
    max_exp = 0
    tmp = bb
    for _ in range(16):
        exp = tmp & 0xF
        if exp > max_exp:
            max_exp = exp
        tmp >>= 4
    return max_exp


def _max_tile_from_bitboard(bb: int) -> int:
    max_exp = _max_exp_from_bitboard(bb)
    return (1 << max_exp) if max_exp > 0 else 0


def _interpolated_lr(lr_start: float, lr_end: float, progress: float) -> float:
    """Exponentially decay lr from lr_start to lr_end (falling back to linear if <= 0)."""
    p = min(1.0, max(0.0, float(progress)))
    if lr_start == lr_end:
        return float(lr_start)
    if lr_start > 0.0 and lr_end > 0.0:
        return float(lr_start) * ((float(lr_end) / float(lr_start)) ** p)
    return float(lr_start) + p * (float(lr_end) - float(lr_start))


def train_ntuple_td(
    *,
    episodes: int = 100,
    max_steps: int | None = None,
    lr: float = 0.1,
    lr_end: float | None = None,
    gamma: float = 0.99,
    lam: float = 0.2,
    epsilon_start: float = 0.02,
    epsilon_end: float = 0.002,
    corner_shaping: float = 25.0,
    seed: int = 42,
    save_path: Path | None = None,
    resume_from: Path | None = None,
    resume_path: Path | None = None,
    fresh: bool = False,
    layout: str | None = None,
    evaluator: NTupleTDEvaluator | None = None,
    verbose: bool = True,
    use_c: bool = True,
    chunk_size: int | None = None,
    initial_states: Path | Sequence[int] | np.ndarray | None = None,
    replay_ratio: float = 1.0,
    target_depth: int = 1,
) -> dict[str, Any]:
    """Train an NTupleTDEvaluator via fast C DLL (or pure-Python fallback) self-play."""
    effective_resume = resume_path if resume_path is not None else resume_from
    if evaluator is None:
        load_candidate = effective_resume if effective_resume is not None else save_path
        if not fresh and load_candidate is not None and load_candidate.exists():
            active = NTupleTDEvaluator.load(
                load_candidate,
                use_c=use_c,
                expected_layout=layout,
            )
            if verbose:
                print(
                    f"Resuming N-tuple TD training from {load_candidate} (layout={active.layout_name})"
                )
        else:
            active = NTupleTDEvaluator(layout=layout, use_c=use_c)
            if verbose:
                print(
                    f"Initialized fresh N-tuple TD evaluator "
                    f"(layout={active.layout_name}, tables={len(active.tuples)}, "
                    f"RAM={active.memory_bytes / (1024 * 1024):.1f} MB)"
                )
    else:
        active = evaluator

    total_eps = max(1, episodes)
    eff_target_depth = int(target_depth)
    if eff_target_depth < 1:
        raise ValueError(f"target_depth must be >= 1; got {eff_target_depth}.")
    eff_replay_ratio = min(1.0, max(0.0, float(replay_ratio)))
    lr_start = float(lr)
    lr_final = lr_start if lr_end is None else float(lr_end)
    scores: list[int] = []
    max_tiles: list[int] = []
    step_counts: list[int] = []
    lr_schedule: list[float] = []
    corner_hits = 0

    initial_pool: np.ndarray | None = None
    initial_states_label: str | None = None
    if initial_states is not None:
        if isinstance(initial_states, (str, Path)):
            init_path = Path(initial_states)
            initial_states_label = str(init_path)
            loaded_states = np.load(init_path, allow_pickle=False)
        else:
            loaded_states = np.asarray(initial_states, dtype=np.uint64)
        initial_pool = np.asarray(loaded_states, dtype=np.uint64).ravel()
        if initial_pool.size == 0:
            raise ValueError("initial_states must contain at least one bitboard.")

    use_c_batch = bool(
        eff_target_depth == 1
        and use_c
        and active.using_c_backend
        and _C_LIB is not None
        and (initial_pool is None or hasattr(_C_LIB, "train_ntuple_batch_replay_c"))
    )
    if use_c_batch:
        c_init_pool = (
            np.ascontiguousarray(initial_pool, dtype=np.uint64)
            if initial_pool is not None
            else None
        )
        c_init_ptr = (
            c_init_pool.ctypes.data_as(_C_UINT64_P)
            if c_init_pool is not None
            else ctypes.cast(None, _C_UINT64_P)
        )
        c_init_cnt = int(c_init_pool.size) if c_init_pool is not None else 0
        if chunk_size is not None:
            eff_chunk_size = max(1, min(total_eps, int(chunk_size)))
        elif total_eps >= 10_000:
            eff_chunk_size = 5000
        elif total_eps >= 1000:
            eff_chunk_size = 1000
        elif lr_final != lr_start and total_eps >= 4:
            eff_chunk_size = max(1, total_eps // 4)
        else:
            eff_chunk_size = total_eps

        num_chunks = (total_eps + eff_chunk_size - 1) // eff_chunk_size
        done_eps = 0
        chunk_idx = 0
        while done_eps < total_eps:
            n_chunk = min(eff_chunk_size, total_eps - done_eps)
            prog_start = float(done_eps) / float(max(1, total_eps - 1))
            prog_end = float(done_eps + n_chunk - 1) / float(max(1, total_eps - 1))
            eps_s = float(epsilon_start) + prog_start * (float(epsilon_end) - float(epsilon_start))
            eps_e = float(epsilon_start) + prog_end * (float(epsilon_end) - float(epsilon_start))
            lr_prog = (
                float(chunk_idx) / float(max(1, num_chunks - 1))
                if num_chunks > 1
                else 0.0
            )
            chunk_lr = _interpolated_lr(lr_start, lr_final, lr_prog)
            lr_schedule.append(chunk_lr)

            c_scores = np.zeros(n_chunk, dtype=np.int32)
            c_max_tiles = np.zeros(n_chunk, dtype=np.int32)
            c_steps = np.zeros(n_chunk, dtype=np.int32)
            c_in_corner = np.zeros(n_chunk, dtype=np.int32)

            chunk_seed = ((int(seed) + 1) * 0x9E3779B97F4A7C15 + done_eps * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            if chunk_seed == 0:
                chunk_seed = 1

            if c_init_pool is not None:
                rc = int(
                    _C_LIB.train_ntuple_batch_replay_c(
                        int(n_chunk),
                        int(max_steps) if max_steps is not None else 0,
                        float(chunk_lr),
                        float(gamma),
                        float(lam),
                        max(0.0, eps_s),
                        max(0.0, eps_e),
                        float(corner_shaping),
                        ctypes.c_uint64(chunk_seed),
                        len(active.tuples),
                        active.backoff_split,
                        active.max_exp,
                        active._c_table_ptrs,
                        active._c_tuple_lens,
                        active._c_sym_shifts_ptr,
                        c_init_ptr,
                        c_init_cnt,
                        float(eff_replay_ratio),
                        c_scores.ctypes.data_as(_C_INT32_P),
                        c_max_tiles.ctypes.data_as(_C_INT32_P),
                        c_steps.ctypes.data_as(_C_INT32_P),
                        c_in_corner.ctypes.data_as(_C_INT32_P),
                    )
                )
            else:
                rc = int(
                    _C_LIB.train_ntuple_batch_c(
                        int(n_chunk),
                        int(max_steps) if max_steps is not None else 0,
                        float(chunk_lr),
                        float(gamma),
                        float(lam),
                        max(0.0, eps_s),
                        max(0.0, eps_e),
                        float(corner_shaping),
                        ctypes.c_uint64(chunk_seed),
                        len(active.tuples),
                        active.backoff_split,
                        active.max_exp,
                        active._c_table_ptrs,
                        active._c_tuple_lens,
                        active._c_sym_shifts_ptr,
                        c_scores.ctypes.data_as(_C_INT32_P),
                        c_max_tiles.ctypes.data_as(_C_INT32_P),
                        c_steps.ctypes.data_as(_C_INT32_P),
                        c_in_corner.ctypes.data_as(_C_INT32_P),
                    )
                )
            if rc < 0:
                raise RuntimeError("Native C train_ntuple_batch_c failed (memory allocation error).")

            scores.extend(int(x) for x in c_scores)
            max_tiles.extend(int(x) for x in c_max_tiles)
            step_counts.extend(int(x) for x in c_steps)
            corner_hits += int(np.sum(c_in_corner))
            done_eps += n_chunk
            chunk_idx += 1

            active.metadata["episodes_trained"] = (
                int(active.metadata.get("episodes_trained", 0)) + n_chunk
            )
            active.metadata["total_steps"] = (
                int(active.metadata.get("total_steps", 0)) + int(np.sum(c_steps))
            )
            chunk_best_score = int(np.max(c_scores))
            chunk_best_tile = int(np.max(c_max_tiles))
            if chunk_best_score > int(active.metadata.get("best_score", 0)):
                active.metadata["best_score"] = chunk_best_score
            if chunk_best_tile > int(active.metadata.get("max_tile", 0)):
                active.metadata["max_tile"] = chunk_best_tile

            if verbose:
                print(
                    f"N-Tuple TD [C] episode {done_eps}/{total_eps} -> "
                    f"Chunk Avg: {float(np.mean(c_scores)):.1f} | "
                    f"Max Tile: {chunk_best_tile} | "
                    f"lr={chunk_lr:.4f} | "
                    f"Corner: {100.0 * float(np.mean(c_in_corner)):.1f}%"
                )
    else:
        rng = np.random.default_rng(seed)
        log_interval = (
            max(1000, total_eps // 20)
            if total_eps >= 1000
            else max(1, min(25, total_eps // 4 or 1))
        )
        for ep in range(total_eps):
            if initial_pool is not None and (
                eff_replay_ratio >= 1.0 or float(rng.random()) < eff_replay_ratio
            ):
                bb = int(initial_pool[int(rng.integers(0, int(initial_pool.size)))])
            else:
                bb = _random_initial_bitboard(rng)
            ep_score = 0
            ep_steps = 0
            afterstate_bbs: list[int] = []
            rewards_after: list[float] = []
            target_values: list[float] = []
            progress = float(ep) / float(max(1, total_eps - 1))
            epsilon = max(0.0, float(epsilon_start) + progress * (float(epsilon_end) - float(epsilon_start)))
            ep_lr = _interpolated_lr(lr_start, lr_final, progress)
            lr_schedule.append(ep_lr)
            _, _, prev_phi = _bitboard_any_corner_potential(bb, corner_shaping)

            while True:
                if max_steps is not None and ep_steps >= max_steps:
                    break
                valid_actions = valid_moves_bitboard(bb)
                if not valid_actions:
                    break

                candidates: list[tuple[int, int, float]] = []
                best_after_bb = bb
                best_rew = 0
                best_phi = prev_phi
                best_val = -float("inf")
                if eff_target_depth >= 2:
                    best_action, best_val = active.select_best_move_bitboard(
                        bb,
                        depth=eff_target_depth,
                        discount=gamma,
                        deshape=(corner_shaping > 0.0),
                        corner_shaping=corner_shaping,
                        endgame_depth5=False,
                        endgame_16384=False,
                    )
                    for action in valid_actions:
                        cand_bb, cand_rew = step_bitboard(bb, action)
                        _, _, cand_phi = _bitboard_any_corner_potential(cand_bb, corner_shaping)
                        candidates.append((cand_bb, cand_rew, cand_phi))
                        if action == best_action:
                            best_after_bb = cand_bb
                            best_rew = cand_rew
                            best_phi = cand_phi
                else:
                    for action in valid_actions:
                        cand_bb, cand_rew = step_bitboard(bb, action)
                        _, _, cand_phi = _bitboard_any_corner_potential(cand_bb, corner_shaping)
                        # Potential-based any-corner shaping (phi' - phi) preserves D4 symmetry and return optimality.
                        delta_phi = cand_phi - prev_phi
                        candidates.append((cand_bb, cand_rew, cand_phi))
                        val = float(cand_rew) + delta_phi + active.evaluate_afterstate_bitboard(cand_bb)
                        if val > best_val:
                            best_val = val
                            best_after_bb = cand_bb
                            best_rew = cand_rew
                            best_phi = cand_phi

                if rewards_after:
                    # Bootstrap previous afterstate off greedy/Expectimax best continuation.
                    rewards_after[-1] = float(best_rew) + (best_phi - prev_phi)
                    if eff_target_depth >= 2:
                        target_values[-1] = float(best_val) - (prev_phi if corner_shaping > 0.0 else 0.0)

                if epsilon > 0.0 and len(candidates) > 1 and float(rng.random()) < epsilon:
                    chosen_bb, chosen_rew, prev_phi = candidates[int(rng.integers(0, len(candidates)))]
                else:
                    chosen_bb, chosen_rew, prev_phi = best_after_bb, best_rew, best_phi

                afterstate_bbs.append(chosen_bb)
                rewards_after.append(0.0)
                target_values.append(0.0)

                ep_score += int(chosen_rew)
                ep_steps += 1
                bb = spawn_random_bitboard(chosen_bb, rng)

            if eff_target_depth >= 2:
                lam_val = min(1.0, max(0.0, float(lam)))
                next_return = 0.0
                for idx in range(len(afterstate_bbs) - 1, -1, -1):
                    if idx == len(afterstate_bbs) - 1:
                        t_val = 0.0
                    elif lam_val > 0.0:
                        t_val = (1.0 - lam_val) * target_values[idx] + lam_val * (
                            rewards_after[idx] + float(gamma) * next_return
                        )
                    else:
                        t_val = target_values[idx]
                    active.update_afterstate_bitboard(afterstate_bbs[idx], target=t_val, lr=ep_lr)
                    next_return = t_val
            else:
                active.update_trajectory_td_lambda(
                    afterstate_bbs,
                    rewards_after,
                    lr=ep_lr,
                    gamma=gamma,
                    lam=lam,
                )

            ep_max_exp, ep_in_corner, _ = _bitboard_any_corner_potential(bb, corner_shaping)
            ep_max_tile = (1 << ep_max_exp) if ep_max_exp > 0 else 0
            scores.append(ep_score)
            max_tiles.append(ep_max_tile)
            step_counts.append(ep_steps)
            corner_hits += int(ep_in_corner)

            active.metadata["episodes_trained"] = (
                int(active.metadata.get("episodes_trained", 0)) + 1
            )
            active.metadata["total_steps"] = (
                int(active.metadata.get("total_steps", 0)) + ep_steps
            )
            if ep_score > int(active.metadata.get("best_score", 0)):
                active.metadata["best_score"] = ep_score
            if ep_max_tile > int(active.metadata.get("max_tile", 0)):
                active.metadata["max_tile"] = ep_max_tile

            if verbose and ((ep + 1) % log_interval == 0 or ep + 1 == total_eps):
                print(
                    f"N-Tuple TD episode {ep + 1}/{total_eps} -> "
                    f"Score: {ep_score} | Max Tile: {ep_max_tile} | "
                    f"lr={ep_lr:.4f} | "
                    f"Avg Score: {float(np.mean(scores)):.1f}"
                )

    active.metadata["gamma"] = float(gamma)
    active.metadata["corner_shaping"] = float(corner_shaping)
    active.metadata["lr"] = float(lr_start)
    active.metadata["lr_end"] = float(lr_final)
    active.metadata["lam"] = float(lam)
    active.metadata["epsilon_start"] = float(epsilon_start)
    active.metadata["epsilon_end"] = float(epsilon_end)
    active.metadata["seed"] = int(seed)
    active.metadata["target_depth"] = eff_target_depth
    raw_history = active.metadata.get("training_history")
    history: list[dict[str, Any]] = (
        list(raw_history) if isinstance(raw_history, list) else []
    )
    if initial_states_label is not None:
        active.metadata["initial_states"] = initial_states_label
    if initial_pool is not None:
        active.metadata["initial_states_count"] = int(initial_pool.size)
        active.metadata["replay_ratio"] = eff_replay_ratio
    history.append(
        {
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "episodes_added": len(scores),
            "episodes_total": int(active.metadata.get("episodes_trained", 0)),
            "total_steps": int(active.metadata.get("total_steps", 0)),
            "lr": float(lr_start),
            "lr_end": float(lr_final),
            "lam": float(lam),
            "epsilon_start": float(epsilon_start),
            "epsilon_end": float(epsilon_end),
            "gamma": float(gamma),
            "corner_shaping": float(corner_shaping),
            "seed": int(seed),
            "target_depth": eff_target_depth,
            "mean_score": float(np.mean(scores)),
            "max_score": int(np.max(scores)),
            "best_max_tile": int(np.max(max_tiles)),
            "mean_steps": float(np.mean(step_counts)),
        }
    )
    active.metadata["training_history"] = history
    if save_path is not None:
        saved = active.save(save_path)
        if verbose:
            print(f"Saved N-tuple TD weights to {saved}")

    return {
        "evaluator": active,
        "episodes": len(scores),
        "scores": scores,
        "max_tiles": max_tiles,
        "mean_score": float(np.mean(scores)),
        "max_score": int(np.max(scores)),
        "best_max_tile": int(np.max(max_tiles)),
        "corner_rate": 100.0 * float(corner_hits) / float(len(scores)),
        "mean_steps": float(np.mean(step_counts)),
        "lr_schedule": lr_schedule,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an 8-fold symmetric N-tuple TD evaluator for 2048."
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument(
        "--lr-end",
        type=float,
        default=None,
        help="Optional final learning rate for exponential per-chunk decay (defaults to --lr).",
    )
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.2)
    parser.add_argument("--epsilon-start", type=float, default=0.02)
    parser.add_argument("--epsilon-end", type=float, default=0.002)
    parser.add_argument(
        "--corner-shaping",
        type=float,
        default=25.0,
        help="Potential-based any-corner shaping weight during self-play (0 disables).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save-path",
        type=Path,
        default=DEFAULT_NTUPLE_WEIGHTS_PATH,
    )
    parser.add_argument(
        "--resume-path",
        "--resume-from",
        dest="resume_from",
        type=Path,
        default=None,
        help="Optional weights path to resume training from (defaults to --save-path if it exists).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start from zeroed weights instead of resuming from an existing file.",
    )
    parser.add_argument(
        "--layout",
        choices=tuple(NTUPLE_LAYOUTS.keys()),
        default=None,
        help="N-tuple layout: '6tuple_v2_backoff' (6x4 + 6x6, ~385.5 MB RAM), '6tuple_backoff' (~257 MB), '6tuple' (~256 MB), or 'compact'.",
    )
    parser.add_argument(
        "--no-c",
        action="store_true",
        help="Disable native C DLL backend and force pure-Python fallback.",
    )
    parser.add_argument(
        "--initial-states",
        type=Path,
        default=None,
        help="Optional .npy file of uint64 bitboards to sample episode starting states from.",
    )
    parser.add_argument(
        "--replay-ratio",
        type=float,
        default=1.0,
        help="Fraction (0..1) of episodes initialized from --initial-states (remainder start from fresh boards).",
    )
    parser.add_argument(
        "--target-depth",
        type=int,
        default=1,
        help="Expectimax depth (>= 1) used for TD targets and move selection during training.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    resume_candidate = args.resume_from if args.resume_from is not None else args.save_path
    is_resuming = (
        not args.fresh and resume_candidate is not None and resume_candidate.exists()
    )
    resolved_layout = args.layout if args.layout is not None else (None if is_resuming else "6tuple")
    train_ntuple_td(
        episodes=args.episodes,
        max_steps=args.max_steps,
        lr=args.lr,
        lr_end=args.lr_end,
        gamma=args.gamma,
        lam=args.lam,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        corner_shaping=args.corner_shaping,
        seed=args.seed,
        save_path=args.save_path,
        resume_from=args.resume_from,
        fresh=args.fresh,
        layout=resolved_layout,
        use_c=not args.no_c,
        initial_states=args.initial_states,
        replay_ratio=args.replay_ratio,
        target_depth=args.target_depth,
    )
