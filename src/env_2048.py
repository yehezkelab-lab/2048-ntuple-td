"""Core 4x4 2048 game engine."""

from __future__ import annotations

from typing import Any

import numpy as np

ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3
VALID_ACTIONS = (ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT)


class Env2048:
    """Clean 4x4 2048 environment with deterministic step mechanics and seeded RNG."""

    SIZE = 4

    def __init__(self, seed: int | None = None) -> None:
        """Initialize a 4x4 2048 game engine."""
        self.rng = np.random.default_rng(seed)
        self.board = np.zeros((self.SIZE, self.SIZE), dtype=np.int64)
        self.score = 0
        self.reset()

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Clear the board, reset score, spawn two initial tiles, and return the board."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.board.fill(0)
        self.score = 0
        self._spawn_tile()
        self._spawn_tile()
        return self.board.copy()

    def get_valid_moves(self) -> list[int]:
        """Return the list of actions (0..3) that change the board state."""
        return self.valid_moves_for_board(self.board)

    @classmethod
    def valid_moves_for_board(cls, board: np.ndarray) -> list[int]:
        """Return the list of actions (0..3) that change the given 4x4 board."""
        valid: list[int] = []
        for action in VALID_ACTIONS:
            next_board, _ = cls._simulate_move(board, action)
            if not np.array_equal(next_board, board):
                valid.append(action)
        return valid

    def is_game_over(self) -> bool:
        """Return True when no empty cells remain and no adjacent tiles can merge."""
        if np.any(self.board == 0):
            return False
        if np.any(self.board[:, :-1] == self.board[:, 1:]):
            return False
        if np.any(self.board[:-1, :] == self.board[1:, :]):
            return False
        return True

    def step(self, action: int) -> tuple[np.ndarray, int, bool, dict[str, Any]]:
        """Apply an action (0=up, 1=down, 2=left, 3=right) and return (board, reward, done, info)."""
        if action not in VALID_ACTIONS:
            raise ValueError(
                f"Invalid action {action!r}; expected one of {VALID_ACTIONS}."
            )

        prev_board = self.board.copy()
        next_board, reward, merged_positions = self._simulate_move_with_merges(
            self.board, action
        )
        moved = not np.array_equal(next_board, self.board)

        spawned_position: tuple[int, int] | None = None
        spawned_value: int | None = None
        if moved:
            self.board = next_board
            self.score += reward
            spawned_position, spawned_value = self._spawn_tile()
        else:
            merged_positions = []

        done = self.is_game_over()
        info: dict[str, Any] = {
            "moved": moved,
            "score": self.score,
            "max_tile": int(self.board.max()),
            "valid_moves": self.get_valid_moves(),
            "prev_board": prev_board,
            "merged_positions": merged_positions,
            "spawned_position": spawned_position,
            "spawned_value": spawned_value,
        }
        return self.board.copy(), reward, done, info

    def _spawn_tile(self) -> tuple[tuple[int, int] | None, int | None]:
        """Spawn a 2 (90%) or 4 (10%) on an empty cell, returning ((row, col), value)."""
        empty_cells = np.argwhere(self.board == 0)
        if len(empty_cells) == 0:
            return None, None
        idx = int(self.rng.integers(0, len(empty_cells)))
        row, col = int(empty_cells[idx][0]), int(empty_cells[idx][1])
        value = 2 if float(self.rng.random()) < 0.9 else 4
        self.board[row, col] = value
        return (row, col), value

    @classmethod
    def _simulate_move(cls, board: np.ndarray, action: int) -> tuple[np.ndarray, int]:
        """Return (new_board, reward) for sliding and merging in the given direction."""
        new_board, total_reward, _ = cls._simulate_move_with_merges(board, action)
        return new_board, total_reward

    @classmethod
    def _simulate_move_with_merges(
        cls, board: np.ndarray, action: int
    ) -> tuple[np.ndarray, int, list[tuple[int, int]]]:
        """Return (new_board, reward, merged_positions) in original board coordinates."""
        # Orient the board so the chosen direction maps to sliding left along axis 1.
        if action == ACTION_LEFT:
            oriented = board.copy()
        elif action == ACTION_RIGHT:
            oriented = board[:, ::-1].copy()
        elif action == ACTION_UP:
            oriented = board.T.copy()
        elif action == ACTION_DOWN:
            oriented = board.T[:, ::-1].copy()
        else:
            raise ValueError(f"Invalid action {action!r}.")

        merged_rows = np.zeros_like(oriented)
        total_reward = 0
        oriented_merges: list[tuple[int, int]] = []
        for r in range(cls.SIZE):
            merged_row, row_reward, merged_cols = cls._slide_and_merge_row_with_cols(
                oriented[r]
            )
            merged_rows[r] = merged_row
            total_reward += row_reward
            for c in merged_cols:
                oriented_merges.append((r, c))

        if action == ACTION_LEFT:
            result = merged_rows
            merged_positions = oriented_merges
        elif action == ACTION_RIGHT:
            result = merged_rows[:, ::-1]
            merged_positions = [(r, cls.SIZE - 1 - c) for r, c in oriented_merges]
        elif action == ACTION_UP:
            result = merged_rows.T
            merged_positions = [(c, r) for r, c in oriented_merges]
        else:  # ACTION_DOWN
            result = merged_rows[:, ::-1].T
            merged_positions = [(cls.SIZE - 1 - c, r) for r, c in oriented_merges]

        return result.copy(), total_reward, merged_positions

    @classmethod
    def _slide_and_merge_row(cls, row: np.ndarray) -> tuple[np.ndarray, int]:
        """Slide non-zero tiles left and merge adjacent equal pairs at most once."""
        out, reward, _ = cls._slide_and_merge_row_with_cols(row)
        return out, reward

    @classmethod
    def _slide_and_merge_row_with_cols(
        cls, row: np.ndarray
    ) -> tuple[np.ndarray, int, list[int]]:
        """Slide non-zero tiles left, returning (new_row, reward, merged_col_indices)."""
        non_zero = [int(v) for v in row if v != 0]
        merged: list[int] = []
        merged_cols: list[int] = []
        reward = 0
        i = 0
        while i < len(non_zero):
            if i + 1 < len(non_zero) and non_zero[i] == non_zero[i + 1]:
                val = non_zero[i] * 2
                merged.append(val)
                merged_cols.append(len(merged) - 1)
                reward += val
                i += 2
            else:
                merged.append(non_zero[i])
                i += 1

        out = np.zeros(cls.SIZE, dtype=row.dtype)
        out[: len(merged)] = merged
        return out, reward, merged_cols
