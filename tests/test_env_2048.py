"""Tests for the core 4x4 2048 game engine."""

import numpy as np
import pytest

from src import ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT, ACTION_UP, Env2048


def _set_board(env: Env2048, rows: list[list[int]], score: int = 0) -> None:
    """Helper to load a deterministic board state into the environment."""
    env.board = np.array(rows, dtype=np.int64)
    env.score = score


def test_reset_spawns_two_tiles_and_resets_score() -> None:
    env = Env2048(seed=42)
    env.score = 128
    board = env.reset(seed=42)

    assert board.shape == (4, 4)
    assert env.score == 0
    non_zero = board[board != 0]
    assert len(non_zero) == 2
    assert all(val in (2, 4) for val in non_zero)


def test_slide_and_merge_all_directions() -> None:
    # Left (2): two pairs merge in row 0, tile slides in row 1
    env = Env2048(seed=1)
    _set_board(
        env,
        [
            [2, 2, 4, 4],
            [0, 0, 8, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
    )
    next_board, reward = env._simulate_move(env.board, ACTION_LEFT)
    assert reward == 12
    assert np.array_equal(
        next_board,
        np.array(
            [
                [4, 8, 0, 0],
                [8, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ]
        ),
    )

    # Right (3)
    next_board, reward = env._simulate_move(env.board, ACTION_RIGHT)
    assert reward == 12
    assert np.array_equal(
        next_board,
        np.array(
            [
                [0, 0, 4, 8],
                [0, 0, 0, 8],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ]
        ),
    )

    # Up (0) and Down (1)
    _set_board(
        env,
        [
            [2, 0, 0, 4],
            [2, 0, 0, 0],
            [4, 0, 0, 4],
            [4, 0, 0, 0],
        ],
    )
    up_board, up_reward = env._simulate_move(env.board, ACTION_UP)
    assert up_reward == 20
    assert np.array_equal(
        up_board,
        np.array(
            [
                [4, 0, 0, 8],
                [8, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ]
        ),
    )

    down_board, down_reward = env._simulate_move(env.board, ACTION_DOWN)
    assert down_reward == 20
    assert np.array_equal(
        down_board,
        np.array(
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [4, 0, 0, 0],
                [8, 0, 0, 8],
            ]
        ),
    )


def test_single_merge_per_move() -> None:
    env = Env2048(seed=7)
    # [2, 2, 2, 2] -> [4, 4, 0, 0], NOT [8, 0, 0, 0]
    # [4, 2, 2, 0] -> [4, 4, 0, 0], NOT [8, 0, 0, 0]
    # [2, 2, 4, 0] -> [4, 4, 0, 0], NOT [8, 0, 0, 0]
    # [0, 2, 2, 2] -> [4, 2, 0, 0]
    _set_board(
        env,
        [
            [2, 2, 2, 2],
            [4, 2, 2, 0],
            [2, 2, 4, 0],
            [0, 2, 2, 2],
        ],
    )
    simulated, reward = env._simulate_move(env.board, ACTION_LEFT)
    assert reward == 20
    assert np.array_equal(
        simulated,
        np.array(
            [
                [4, 4, 0, 0],
                [4, 4, 0, 0],
                [4, 4, 0, 0],
                [4, 2, 0, 0],
            ]
        ),
    )


def test_step_updates_score_and_spawns_one_tile_on_valid_move() -> None:
    env = Env2048(seed=123)
    _set_board(
        env,
        [
            [2, 2, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        score=10,
    )
    board, reward, done, info = env.step(ACTION_LEFT)

    assert reward == 4
    assert env.score == 14
    assert info["score"] == 14
    assert info["moved"] is True
    assert done is False
    assert board[0, 0] == 4
    # Exactly 2 non-zero tiles: the merged 4 and 1 newly spawned tile (2 or 4).
    non_zero = board[board != 0]
    assert len(non_zero) == 2
    # Check the newly spawned tile outside (0, 0) is 2 or 4.
    spawned = np.delete(board.flatten(), 0)
    spawned_non_zero = spawned[spawned != 0]
    assert len(spawned_non_zero) == 1
    assert spawned_non_zero[0] in (2, 4)


def test_invalid_move_does_not_spawn_or_change_board() -> None:
    env = Env2048(seed=99)
    initial = [
        [2, 4, 8, 16],
        [32, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]
    _set_board(env, initial, score=50)

    valid_moves = env.get_valid_moves()
    assert ACTION_UP not in valid_moves
    assert ACTION_LEFT not in valid_moves
    assert set(valid_moves) == {ACTION_DOWN, ACTION_RIGHT}

    before = env.board.copy()
    board, reward, done, info = env.step(ACTION_LEFT)

    assert reward == 0
    assert env.score == 50
    assert done is False
    assert info["moved"] is False
    assert np.array_equal(board, before)
    assert np.array_equal(env.board, before)


def test_invalid_action_value_raises() -> None:
    env = Env2048(seed=0)
    with pytest.raises(ValueError):
        env.step(4)


def test_game_over_detection() -> None:
    env = Env2048(seed=5)

    # Full board with no equal adjacent tiles -> game over.
    _set_board(
        env,
        [
            [2, 4, 8, 16],
            [16, 8, 4, 2],
            [2, 4, 8, 16],
            [16, 8, 4, 2],
        ],
    )
    assert env.is_game_over() is True
    assert env.get_valid_moves() == []

    # Full board with one vertical merge available -> not game over.
    _set_board(
        env,
        [
            [2, 4, 8, 16],
            [16, 8, 4, 2],
            [2, 4, 8, 16],
            [16, 8, 4, 16],
        ],
    )
    assert env.is_game_over() is False
    assert set(env.get_valid_moves()) == {ACTION_UP, ACTION_DOWN}


def test_step_detects_game_over_after_spawn() -> None:
    # Only one empty cell at (3, 3) after sliding left; every neighbor differs from 2 and 4.
    env = Env2048(seed=0)
    _set_board(
        env,
        [
            [8, 16, 32, 64],
            [16, 32, 64, 128],
            [32, 64, 128, 256],
            [64, 128, 0, 256],
        ],
    )
    board, reward, done, info = env.step(ACTION_LEFT)

    assert reward == 0
    assert info["moved"] is True
    assert board[3, 2] == 256
    assert board[3, 3] in (2, 4)
    assert done is True
    assert env.is_game_over() is True
    assert info["valid_moves"] == []
