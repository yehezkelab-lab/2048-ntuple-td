"""Gymnasium wrapper around the core 4x4 2048 game engine."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.env_2048 import Env2048
from src.fast_2048 import (
    SNAKE_WEIGHTS_BY_CORNER,
    board_to_bitboard,
    evaluate_bitboard_heuristic,
)


class Gym2048Env(gym.Env):
    """Gymnasium environment for 2048 with multi-channel log2 observations and strategy reward shaping.

    Observation shape: (5, 4, 4) float32
      - Channel 0: log2(tile) for non-zero cells, 0 for empty cells.
      - Channel 1: horizontal mergeable tile pairs (1.0 where horizontally adjacent equal tiles exist).
      - Channel 2: vertical mergeable tile pairs (1.0 where vertically adjacent equal tiles exist).
      - Channel 3: max-tile position mask (1.0 at cells holding the highest tile).
      - Channel 4: valid-action mask rows (row a is 1.0 if action a is valid, else 0.0).
    """

    metadata = {"render_modes": ["ansi"]}
    CORNERS = ((0, 0), (0, 3), (3, 0), (3, 3))

    def __init__(
        self,
        invalid_move_penalty: float = -3.0,
        empty_cell_bonus: float = 0.2,
        max_tile_bonus: float = 0.1,
        corner_bonus: float = 0.5,
        corner_leave_penalty: float = 1.0,
        monotonicity_weight: float = 0.8,
        smoothness_weight: float = 0.2,
        snake_weight: float = 0.25,
        target_corner: tuple[int, int] = (0, 0),
        max_invalid_moves: int = 10,
        seed: int | None = None,
        render_mode: str | None = None,
    ) -> None:
        """Initialize the Gymnasium 2048 wrapper."""
        super().__init__()
        corner = (int(target_corner[0]), int(target_corner[1]))
        if corner not in self.CORNERS:
            raise ValueError(
                f"target_corner must be one of {self.CORNERS}, got {target_corner!r}."
            )

        self.invalid_move_penalty = float(invalid_move_penalty)
        self.empty_cell_bonus = float(empty_cell_bonus)
        self.max_tile_bonus = float(max_tile_bonus)
        self.corner_bonus = float(corner_bonus)
        self.corner_leave_penalty = float(corner_leave_penalty)
        self.monotonicity_weight = float(monotonicity_weight)
        self.smoothness_weight = float(smoothness_weight)
        self.snake_weight = float(snake_weight)
        self.target_corner = corner
        self.max_invalid_moves = int(max_invalid_moves)
        self.render_mode = render_mode

        self.env = Env2048(seed=seed)
        self.observation_space = spaces.Box(
            low=0.0,
            high=20.0,
            shape=(5, Env2048.SIZE, Env2048.SIZE),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(4)
        self._consecutive_invalid_moves = 0
        self._best_max_tile = int(self.env.board.max())

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment and return (multi_channel_obs, info)."""
        super().reset(seed=seed)
        board = self.env.reset(seed=seed)
        self._consecutive_invalid_moves = 0
        self._best_max_tile = int(board.max())
        valid_moves = self.env.get_valid_moves()
        info = self._build_info(
            moved=True,
            raw_reward=0,
            score=self.env.score,
            max_tile=int(board.max()),
            valid_moves=valid_moves,
            prev_board=board.copy(),
            merged_positions=[],
            spawned_position=None,
            spawned_value=None,
        )
        return self._encode_observation(board, valid_moves), info

    def step(
        self, action: int | np.integer
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one move, apply strategy reward shaping, and handle invalid actions cleanly."""
        action_int = int(action)
        board, raw_reward, done, base_info = self.env.step(action_int)
        moved = bool(base_info["moved"])
        max_tile = int(base_info["max_tile"])
        valid_moves = list(base_info["valid_moves"])

        if not moved:
            self._consecutive_invalid_moves += 1
            shaped_reward = self.invalid_move_penalty
            terminated = bool(done)
            truncated = not terminated and (
                self._consecutive_invalid_moves >= self.max_invalid_moves
            )
        else:
            self._consecutive_invalid_moves = 0
            prev_board = base_info["prev_board"]
            log_before = self._encode_board(prev_board)
            log_after = self._encode_board(board)

            empty_cells = int(np.sum(board == 0))
            tile_bonus = 0.0
            if max_tile > self._best_max_tile:
                self._best_max_tile = max_tile
                tile_bonus = self.max_tile_bonus * float(np.log2(max_tile))

            prev_max = int(prev_board.max())
            was_in_corner = (
                prev_max > 0 and int(prev_board[self.target_corner]) == prev_max
            )
            in_corner = (
                max_tile > 0 and int(board[self.target_corner]) == max_tile
            )
            if in_corner:
                corner_reward = self.corner_bonus * float(np.log2(max_tile))
            elif was_in_corner:
                corner_reward = -self.corner_leave_penalty * float(np.log2(max_tile))
            elif max_tile > 0:
                corner_reward = -0.25 * self.corner_leave_penalty * float(
                    np.log2(max_tile)
                )
            else:
                corner_reward = 0.0

            mono_delta = self._directional_monotonicity(
                log_after, self.target_corner
            ) - self._directional_monotonicity(log_before, self.target_corner)
            smooth_delta = self._smoothness(board, log_after) - self._smoothness(
                prev_board, log_before
            )
            snake_delta = self._snake_potential(
                log_after, self.target_corner
            ) - self._snake_potential(log_before, self.target_corner)
            tight_penalty = -1.5 * (3 - empty_cells) if empty_cells < 3 else 0.0

            shaped_reward = (
                float(raw_reward)
                + self.empty_cell_bonus * empty_cells
                + tight_penalty
                + tile_bonus
                + corner_reward
                + self.monotonicity_weight * mono_delta
                + self.smoothness_weight * smooth_delta
                + self.snake_weight * snake_delta
            )
            terminated = bool(done)
            truncated = False

        info = self._build_info(
            moved=moved,
            raw_reward=raw_reward,
            score=int(base_info["score"]),
            max_tile=max_tile,
            valid_moves=valid_moves,
            prev_board=base_info["prev_board"],
            merged_positions=list(base_info["merged_positions"]),
            spawned_position=base_info["spawned_position"],
            spawned_value=base_info["spawned_value"],
        )
        return (
            self._encode_observation(board, valid_moves),
            float(shaped_reward),
            terminated,
            truncated,
            info,
        )

    def action_masks(self) -> np.ndarray:
        """Return boolean mask of valid actions (0..3) for the current board."""
        valid = self.env.get_valid_moves()
        mask = np.zeros(4, dtype=bool)
        for action in valid:
            mask[action] = True
        return mask

    def render(self) -> str | None:
        """Return an ASCII representation of the current board."""
        if self.render_mode == "ansi" or self.render_mode is None:
            lines = ["+" + "------+" * Env2048.SIZE]
            for row in self.env.board:
                cells = [f"{val:5d} " if val > 0 else "    . " for val in row]
                lines.append("|" + "|".join(cells) + "|")
                lines.append("+" + "------+" * Env2048.SIZE)
            return "\n".join(lines)
        return None

    @staticmethod
    def _encode_board(board: np.ndarray) -> np.ndarray:
        """Convert tile values into log2 float32 representation (0 for empty cells)."""
        encoded = np.zeros(board.shape, dtype=np.float32)
        non_zero = board > 0
        encoded[non_zero] = np.log2(board[non_zero]).astype(np.float32)
        return encoded

    @classmethod
    def _encode_observation(
        cls, board: np.ndarray, valid_moves: list[int]
    ) -> np.ndarray:
        """Build the (5, 4, 4) float32 observation tensor."""
        obs = np.zeros((5, Env2048.SIZE, Env2048.SIZE), dtype=np.float32)
        obs[0] = cls._encode_board(board)

        h_equal = (board[:, :-1] > 0) & (board[:, :-1] == board[:, 1:])
        obs[1, :, :-1][h_equal] = 1.0
        obs[1, :, 1:][h_equal] = 1.0

        v_equal = (board[:-1, :] > 0) & (board[:-1, :] == board[1:, :])
        obs[2, :-1, :][v_equal] = 1.0
        obs[2, 1:, :][v_equal] = 1.0

        max_tile = int(board.max())
        if max_tile > 0:
            obs[3][board == max_tile] = 1.0

        for action in valid_moves:
            obs[4, action, :] = 1.0

        return obs

    @staticmethod
    def _directional_monotonicity(
        log_board: np.ndarray,
        target_corner: tuple[int, int] = (0, 0),
    ) -> float:
        """Return non-positive monotonicity anchored descending from target_corner."""
        tr, tc = target_corner
        rows = log_board if tc == 0 else log_board[:, ::-1]
        cols = log_board.T if tr == 0 else log_board[::-1, :].T

        score = 0.0
        for r, line in enumerate(rows):
            weight = 1.5 if r == tr else 1.0
            violation = float(np.sum(np.maximum(0.0, line[1:] - line[:-1])))
            score -= weight * violation
        for c, line in enumerate(cols):
            weight = 1.5 if c == tc else 1.0
            violation = float(np.sum(np.maximum(0.0, line[1:] - line[:-1])))
            score -= weight * violation
        return score

    @classmethod
    def _monotonicity(cls, log_board: np.ndarray) -> float:
        """Backward-compatible alias for top-left descending monotonicity."""
        return cls._directional_monotonicity(log_board, (0, 0))

    @staticmethod
    def _smoothness(board: np.ndarray, log_board: np.ndarray) -> float:
        """Return non-positive smoothness score over adjacent non-zero tile pairs."""
        h_mask = (board[:, :-1] > 0) & (board[:, 1:] > 0)
        v_mask = (board[:-1, :] > 0) & (board[1:, :] > 0)
        h_diff = float(np.sum(np.abs(log_board[:, :-1] - log_board[:, 1:]) * h_mask))
        v_diff = float(np.sum(np.abs(log_board[:-1, :] - log_board[1:, :]) * v_mask))
        return -(h_diff + v_diff)

    @staticmethod
    def _snake_potential(
        log_board: np.ndarray,
        target_corner: tuple[int, int] = (0, 0),
    ) -> float:
        """Return corner-anchored snake gradient alignment score."""
        row_w, col_w = SNAKE_WEIGHTS_BY_CORNER[target_corner]
        return float(
            max(np.sum(log_board * row_w), np.sum(log_board * col_w))
        )

    @classmethod
    def evaluate_board_heuristic(
        cls,
        board: np.ndarray,
        *,
        target_corner: tuple[int, int] = (0, 0),
    ) -> float:
        """Score a 4x4 board using corner anchor, descending order, smoothness, snake, and empties."""
        bb = board_to_bitboard(board)
        if bb is not None:
            return evaluate_bitboard_heuristic(bb, target_corner=target_corner)

        log_board = cls._encode_board(board)
        empty_cells = int(np.sum(board == 0))
        max_tile = int(board.max())
        if max_tile > 0:
            max_log = float(np.log2(max_tile))
            corner_score = (
                10.0 * max_log
                if int(board[target_corner]) == max_tile
                else -12.0 * max_log
            )
        else:
            corner_score = 0.0

        mono_score = 3.5 * cls._directional_monotonicity(log_board, target_corner)
        smooth_score = 1.2 * cls._smoothness(board, log_board)
        merge_pairs = int(
            np.sum((board[:, :-1] > 0) & (board[:, :-1] == board[:, 1:]))
        ) + int(np.sum((board[:-1, :] > 0) & (board[:-1, :] == board[1:, :])))
        tight_penalty = -12.0 * (3 - empty_cells) if empty_cells < 3 else 0.0

        return (
            5.0 * empty_cells
            + tight_penalty
            + corner_score
            + mono_score
            + smooth_score
            + 3.0 * merge_pairs
            + 0.75 * cls._snake_potential(log_board, target_corner)
        )

    def _build_info(
        self,
        *,
        moved: bool,
        raw_reward: int,
        score: int,
        max_tile: int,
        valid_moves: list[int],
        prev_board: np.ndarray,
        merged_positions: list[tuple[int, int]],
        spawned_position: tuple[int, int] | None,
        spawned_value: int | None,
    ) -> dict[str, Any]:
        """Build step/reset info dict with game metrics, transitions, and valid-action mask."""
        mask = np.zeros(4, dtype=np.int8)
        for m in valid_moves:
            mask[m] = 1
        return {
            "moved": moved,
            "raw_reward": int(raw_reward),
            "score": score,
            "max_tile": max_tile,
            "valid_moves": valid_moves,
            "valid_action_mask": mask,
            "consecutive_invalid_moves": self._consecutive_invalid_moves,
            "prev_board": prev_board,
            "merged_positions": merged_positions,
            "spawned_position": spawned_position,
            "spawned_value": spawned_value,
        }
