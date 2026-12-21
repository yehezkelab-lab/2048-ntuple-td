"""High-speed 64-bit bitboard lookup tables and 2048 heuristic evaluation."""

from __future__ import annotations

import numpy as np

from src.env_2048 import ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT, ACTION_UP

# Maximum tile exponent representable in 4-bit nibbles (2^15 = 32768).
MAX_BITBOARD_EXP = 15

# Snake weight matrices anchored at each of the 4 corners.
_BASE_ROW_SNAKE = np.array(
    [
        [16.0, 8.0, 4.0, 2.0],
        [0.25, 0.5, 1.0, 1.5],
        [0.18, 0.12, 0.08, 0.04],
        [0.005, 0.01, 0.02, 0.03],
    ],
    dtype=np.float64,
)


def _orient_matrix(mat: np.ndarray, corner: tuple[int, int]) -> np.ndarray:
    """Orient a top-left (0, 0) weight matrix toward any target corner."""
    out = mat
    if corner[0] == 3:
        out = out[::-1, :]
    if corner[1] == 3:
        out = out[:, ::-1]
    return out.copy()


SNAKE_WEIGHTS_BY_CORNER: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
for _c in ((0, 0), (0, 3), (3, 0), (3, 3)):
    _row_snake = _orient_matrix(_BASE_ROW_SNAKE, _c)
    _col_snake = _orient_matrix(_BASE_ROW_SNAKE.T, _c)
    SNAKE_WEIGHTS_BY_CORNER[_c] = (_row_snake, _col_snake)


def _build_row_tables() -> tuple[
    list[int],
    list[int],
    list[int],
    list[int],
    list[int],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]:
    """Precompute 65,536-entry 16-bit row lookup tables for moves and heuristics."""
    size = 1 << 16
    row_left = [0] * size
    row_right = [0] * size
    row_reward = [0] * size
    row_empty = [0] * size
    row_merges = [0] * size
    row_smooth = [0.0] * size
    row_mono_desc = [0.0] * size
    row_mono_asc = [0.0] * size
    row_chain_desc = [0.0] * size
    row_chain_asc = [0.0] * size
    row_trapped = [0.0] * size

    for row_code in range(size):
        cells = [
            (row_code >> 12) & 0xF,
            (row_code >> 8) & 0xF,
            (row_code >> 4) & 0xF,
            row_code & 0xF,
        ]
        rev_cells = cells[::-1]
        rev_code = (
            (rev_cells[0] << 12)
            | (rev_cells[1] << 8)
            | (rev_cells[2] << 4)
            | rev_cells[3]
        )

        # Compute structure metrics over non-zero tiles (nz) so empty gaps do not cause cliffs.
        nz = [c for c in cells if c != 0]
        empty_cnt = 4 - len(nz)
        row_empty[row_code] = empty_cnt

        merge_cnt = 0
        # Reward immediately adjacent equal tiles and slide-ready equal pairs separated by zeros.
        i_adj = 0
        while i_adj < 3:
            a, b = cells[i_adj], cells[i_adj + 1]
            if a > 0 and a == b:
                merge_cnt += a
                i_adj += 2
            else:
                i_adj += 1

        i_nz = 0
        while i_nz + 1 < len(nz):
            if nz[i_nz] == nz[i_nz + 1]:
                # Credit gapped merge-ready pairs (counted once via integer floor; adjacent already counted).
                merge_cnt += max(1, nz[i_nz] // 2)
                i_nz += 2
            else:
                i_nz += 1

        smooth_val = 0.0
        mono_desc = 0.0
        mono_asc = 0.0
        for idx in range(len(nz) - 1):
            a, b = nz[idx], nz[idx + 1]
            smooth_val -= abs(a - b)
            if b > a:
                mono_desc -= (b - a)
            elif a > b:
                mono_asc -= (a - b)

        row_merges[row_code] = merge_cnt
        row_smooth[row_code] = smooth_val
        row_mono_desc[row_code] = mono_desc
        row_mono_asc[row_code] = mono_asc

        # Reward descending merge chains (x -> x-1) and penalize small tiles trapped between >= 1024 tiles.
        chain_desc = 0.0
        chain_asc = 0.0
        desc_streak = 0
        asc_streak = 0
        for idx in range(len(nz) - 1):
            a, b = nz[idx], nz[idx + 1]
            if a == b + 1:
                desc_streak += 1
                anchor_bonus = 1.25 if idx == 0 else 1.0
                chain_desc += float(b) * anchor_bonus + (1.5 if desc_streak >= 2 else 0.0)
            else:
                desc_streak = 0
            if b == a + 1:
                asc_streak += 1
                anchor_bonus = 1.25 if idx == len(nz) - 2 else 1.0
                chain_asc += float(a) * anchor_bonus + (1.5 if asc_streak >= 2 else 0.0)
            else:
                asc_streak = 0

        # Small extra tie-break credit for already-packed adjacent chains without empty gaps.
        for idx in range(3):
            a, b = cells[idx], cells[idx + 1]
            if a > 0 and b > 0:
                if a == b + 1:
                    chain_desc += 0.15 * float(b)
                elif b == a + 1:
                    chain_asc += 0.15 * float(a)

        trap_pen = 0.0
        for left_i in range(max(0, len(nz) - 2)):
            left_v = nz[left_i]
            if left_v < 9:
                continue
            for right_i in range(left_i + 2, len(nz)):
                right_v = nz[right_i]
                if right_v < 9 or max(left_v, right_v) < 10:
                    continue
                wall = min(left_v, right_v)
                for mid_i in range(left_i + 1, right_i):
                    mid_v = nz[mid_i]
                    if mid_v < wall:
                        trap_pen -= min(8.0, float(wall - mid_v))

        row_chain_desc[row_code] = chain_desc
        row_chain_asc[row_code] = chain_asc
        row_trapped[row_code] = trap_pen

        # Slide & merge left.
        non_zero = [c for c in cells if c != 0]
        merged: list[int] = []
        rew = 0
        i = 0
        while i < len(non_zero):
            if i + 1 < len(non_zero) and non_zero[i] == non_zero[i + 1]:
                new_exp = min(MAX_BITBOARD_EXP, non_zero[i] + 1)
                merged.append(new_exp)
                rew += 1 << (non_zero[i] + 1)
                i += 2
            else:
                merged.append(non_zero[i])
                i += 1
        while len(merged) < 4:
            merged.append(0)

        left_code = (
            (merged[0] << 12)
            | (merged[1] << 8)
            | (merged[2] << 4)
            | merged[3]
        )
        row_left[row_code] = left_code
        row_reward[row_code] = rew

        # Mirror result into row_right for the reversed input row.
        right_result = merged[::-1]
        right_code = (
            (right_result[0] << 12)
            | (right_result[1] << 8)
            | (right_result[2] << 4)
            | right_result[3]
        )
        row_right[rev_code] = right_code

    return (
        row_left,
        row_right,
        row_reward,
        row_empty,
        row_merges,
        row_smooth,
        row_mono_desc,
        row_mono_asc,
        row_chain_desc,
        row_chain_asc,
        row_trapped,
    )


(
    ROW_LEFT,
    ROW_RIGHT,
    ROW_REWARD,
    ROW_EMPTY,
    ROW_MERGES,
    ROW_SMOOTH,
    ROW_MONO_DESC,
    ROW_MONO_ASC,
    ROW_CHAIN_DESC,
    ROW_CHAIN_ASC,
    ROW_TRAPPED,
) = _build_row_tables()


def board_to_bitboard(board: np.ndarray) -> int | None:
    """Pack a 4x4 tile-value board into a 64-bit exponent bitboard (None if tile > 32768)."""
    bb = 0
    for r in range(4):
        for c in range(4):
            val = int(board[r, c])
            if val == 0:
                exp = 0
            else:
                exp = val.bit_length() - 1
                if exp > MAX_BITBOARD_EXP:
                    return None
            bb = (bb << 4) | exp
    return bb


def bitboard_to_board(bb: int) -> np.ndarray:
    """Unpack a 64-bit exponent bitboard back into a 4x4 int64 tile-value ndarray."""
    board = np.zeros((4, 4), dtype=np.int64)
    for idx in range(15, -1, -1):
        exp = bb & 0xF
        if exp:
            board[idx >> 2, idx & 3] = 1 << exp
        bb >>= 4
    return board


def transpose_bitboard(bb: int) -> int:
    """Transpose a 4x4 64-bit nibble bitboard."""
    a1 = bb & 0xF0F00F0FF0F00F0F
    a2 = bb & 0x0000F0F00000F0F0
    a3 = bb & 0x0F0F00000F0F0000
    a = a1 | (a2 << 12) | (a3 >> 12)
    b1 = a & 0xFF00FF0000FF00FF
    b2 = a & 0x00FF00FF00000000
    b3 = a & 0x00000000FF00FF00
    return b1 | (b2 >> 24) | (b3 << 24)


def step_bitboard(bb: int, action: int) -> tuple[int, int]:
    """Simulate slide+merge on a 64-bit bitboard, returning (next_bb, reward)."""
    if action == ACTION_LEFT:
        r0 = (bb >> 48) & 0xFFFF
        r1 = (bb >> 32) & 0xFFFF
        r2 = (bb >> 16) & 0xFFFF
        r3 = bb & 0xFFFF
        next_bb = (
            (ROW_LEFT[r0] << 48)
            | (ROW_LEFT[r1] << 32)
            | (ROW_LEFT[r2] << 16)
            | ROW_LEFT[r3]
        )
        rew = ROW_REWARD[r0] + ROW_REWARD[r1] + ROW_REWARD[r2] + ROW_REWARD[r3]
        return next_bb, rew

    if action == ACTION_RIGHT:
        r0 = (bb >> 48) & 0xFFFF
        r1 = (bb >> 32) & 0xFFFF
        r2 = (bb >> 16) & 0xFFFF
        r3 = bb & 0xFFFF
        next_bb = (
            (ROW_RIGHT[r0] << 48)
            | (ROW_RIGHT[r1] << 32)
            | (ROW_RIGHT[r2] << 16)
            | ROW_RIGHT[r3]
        )
        rew = ROW_REWARD[r0] + ROW_REWARD[r1] + ROW_REWARD[r2] + ROW_REWARD[r3]
        return next_bb, rew

    tb = transpose_bitboard(bb)
    c0 = (tb >> 48) & 0xFFFF
    c1 = (tb >> 32) & 0xFFFF
    c2 = (tb >> 16) & 0xFFFF
    c3 = tb & 0xFFFF
    table = ROW_LEFT if action == ACTION_UP else ROW_RIGHT
    next_tb = (
        (table[c0] << 48)
        | (table[c1] << 32)
        | (table[c2] << 16)
        | table[c3]
    )
    rew = ROW_REWARD[c0] + ROW_REWARD[c1] + ROW_REWARD[c2] + ROW_REWARD[c3]
    return transpose_bitboard(next_tb), rew


def count_empty_bitboard(bb: int) -> int:
    """Count empty nibbles on a 64-bit bitboard via row LUTs."""
    return (
        ROW_EMPTY[(bb >> 48) & 0xFFFF]
        + ROW_EMPTY[(bb >> 32) & 0xFFFF]
        + ROW_EMPTY[(bb >> 16) & 0xFFFF]
        + ROW_EMPTY[bb & 0xFFFF]
    )


def empty_shifts_bitboard(bb: int) -> list[int]:
    """Return bit-shift offsets for all empty nibbles in a 64-bit bitboard."""
    shifts: list[int] = []
    for pos in range(16):
        shift = (15 - pos) << 2
        if ((bb >> shift) & 0xF) == 0:
            shifts.append(shift)
    return shifts


def valid_moves_bitboard(bb: int) -> list[int]:
    """Return valid actions (0..3) for a 64-bit bitboard."""
    valid: list[int] = []
    for action in (ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT):
        next_bb, _ = step_bitboard(bb, action)
        if next_bb != bb:
            valid.append(action)
    return valid


def spawn_random_bitboard(bb: int, rng: np.random.Generator) -> int:
    """Spawn a 2 (exp=1, 90%) or 4 (exp=2, 10%) into a random empty nibble."""
    empty_shifts: list[int] = []
    for pos in range(16):
        shift = (15 - pos) << 2
        if ((bb >> shift) & 0xF) == 0:
            empty_shifts.append(shift)
    if not empty_shifts:
        return bb
    shift = empty_shifts[int(rng.integers(0, len(empty_shifts)))]
    exp = 1 if float(rng.random()) < 0.9 else 2
    return bb | (exp << shift)


def bitboard_corner_and_chain_stats(
    bb: int,
    target_corner: tuple[int, int] = (0, 0),
) -> tuple[int, int, float, float]:
    """Return (max_exp, corner_exp, anchor_chain, trapped_score) for a 64-bit bitboard."""
    tr, tc = target_corner
    tb = transpose_bitboard(bb)

    rows = (
        (bb >> 48) & 0xFFFF,
        (bb >> 32) & 0xFFFF,
        (bb >> 16) & 0xFFFF,
        bb & 0xFFFF,
    )
    cols = (
        (tb >> 48) & 0xFFFF,
        (tb >> 32) & 0xFFFF,
        (tb >> 16) & 0xFFFF,
        tb & 0xFFFF,
    )

    row_chain_table = ROW_CHAIN_DESC if tc == 0 else ROW_CHAIN_ASC
    col_chain_table = ROW_CHAIN_DESC if tr == 0 else ROW_CHAIN_ASC
    anchor_chain = float(row_chain_table[rows[tr]]) + float(col_chain_table[cols[tc]])
    trapped_score = sum(ROW_TRAPPED[rows[i]] + ROW_TRAPPED[cols[i]] for i in range(4))

    max_exp = 0
    tmp = bb
    for _ in range(16):
        exp = tmp & 0xF
        if exp > max_exp:
            max_exp = exp
        tmp >>= 4

    corner_shift = (15 - ((tr << 2) | tc)) << 2
    corner_exp = (bb >> corner_shift) & 0xF
    return max_exp, corner_exp, anchor_chain, trapped_score


def evaluate_bitboard_heuristic(
    bb: int,
    target_corner: tuple[int, int] = (0, 0),
) -> float:
    """Fast LUT-based heuristic evaluating empty cells, corner anchor, monotonicity, smoothness, and snake."""
    tr, tc = target_corner
    tb = transpose_bitboard(bb)

    rows = (
        (bb >> 48) & 0xFFFF,
        (bb >> 32) & 0xFFFF,
        (bb >> 16) & 0xFFFF,
        bb & 0xFFFF,
    )
    cols = (
        (tb >> 48) & 0xFFFF,
        (tb >> 32) & 0xFFFF,
        (tb >> 16) & 0xFFFF,
        tb & 0xFFFF,
    )

    row_mono_table = ROW_MONO_DESC if tc == 0 else ROW_MONO_ASC
    col_mono_table = ROW_MONO_DESC if tr == 0 else ROW_MONO_ASC
    row_chain_table = ROW_CHAIN_DESC if tc == 0 else ROW_CHAIN_ASC
    col_chain_table = ROW_CHAIN_DESC if tr == 0 else ROW_CHAIN_ASC

    empty_cells = 0
    merge_pairs = 0
    smooth = 0.0
    mono = 0.0
    chain = 0.0
    trapped = 0.0

    for idx in range(4):
        rc = rows[idx]
        cc = cols[idx]
        empty_cells += ROW_EMPTY[rc]
        merge_pairs += ROW_MERGES[rc] + ROW_MERGES[cc]
        smooth += ROW_SMOOTH[rc] + ROW_SMOOTH[cc]
        mono += (1.8 if idx == tr else 1.0) * row_mono_table[rc]
        mono += (1.8 if idx == tc else 1.0) * col_mono_table[cc]
        chain += (1.8 if idx == tr else 0.8) * row_chain_table[rc]
        chain += (1.8 if idx == tc else 0.8) * col_chain_table[cc]
        trapped += ROW_TRAPPED[rc] + ROW_TRAPPED[cc]

    # Snake gradient & max-tile corner check.
    row_snake_w, col_snake_w = SNAKE_WEIGHTS_BY_CORNER[target_corner]
    row_snake = 0.0
    col_snake = 0.0
    max_exp = 0
    tmp = bb
    for idx in range(15, -1, -1):
        exp = tmp & 0xF
        if exp:
            if exp > max_exp:
                max_exp = exp
            r, c = idx >> 2, idx & 3
            row_snake += exp * float(row_snake_w[r, c])
            col_snake += exp * float(col_snake_w[r, c])
        tmp >>= 4

    corner_shift = (15 - ((tr << 2) | tc)) << 2
    corner_exp = (bb >> corner_shift) & 0xF
    high_scale = max(0, max_exp - 9) * 2.5
    if max_exp > 0:
        if corner_exp == max_exp:
            corner_score = (10.0 + high_scale) * max_exp
            if max_exp >= 10:
                adj_c = 1 if tc == 0 else 2
                adj_r = 1 if tr == 0 else 2
                h_adj = (bb >> ((15 - ((tr << 2) | adj_c)) << 2)) & 0xF
                v_adj = (bb >> ((15 - ((adj_r << 2) | tc)) << 2)) & 0xF
                adj_max = h_adj if h_adj >= v_adj else v_adj
                if adj_max >= max_exp - 2:
                    corner_score += 2.5 * adj_max
        else:
            corner_score = -(12.0 + high_scale) * max_exp
    else:
        corner_score = 0.0

    # Keep empty-cell reward smooth so lookahead does not panic and break the snake at 2 empties.
    tight_penalty = -10.0 if empty_cells == 0 else (-2.5 if empty_cells == 1 else 0.0)

    return (
        6.0 * empty_cells
        + tight_penalty
        + corner_score
        + 4.0 * mono
        + 1.2 * smooth
        + 1.5 * merge_pairs
        + 0.7 * chain
        + 3.0 * trapped
        + 0.5 * max(row_snake, col_snake)
    )
