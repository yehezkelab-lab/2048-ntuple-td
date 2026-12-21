"""Tests for Gym2048Env reward shaping and valid-action prediction helper."""

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("gymnasium")
pytest.importorskip("stable_baselines3")

from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO

from src.env_2048 import ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT, ACTION_UP, Env2048
from src.env_gym_2048 import Gym2048Env
from src.predict import select_valid_action
from src.watch_agent import BoardRenderer, ReplayFrame, render_step_transition


def test_gym_env_passes_check_env() -> None:
    check_env(Gym2048Env(seed=0), skip_render_check=True)


def test_max_tile_improvement_bonus_and_valid_mask() -> None:
    env = Gym2048Env(
        invalid_move_penalty=-2.0,
        empty_cell_bonus=0.15,
        max_tile_bonus=0.1,
        corner_bonus=0.25,
        monotonicity_weight=0.0,
        smoothness_weight=0.0,
        seed=42,
    )
    obs, info = env.reset(seed=42)
    assert obs.dtype == np.float32
    assert obs.shape == (5, 4, 4)
    assert info["valid_action_mask"].shape == (4,)

    # Force a deterministic board with max_tile=2 and a guaranteed merge to 4 at corner (0, 0).
    env.env.board = np.array(
        [
            [2, 2, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    env.env.score = 0
    env._best_max_tile = 2

    obs, reward, terminated, truncated, info = env.step(ACTION_LEFT)
    assert terminated is False
    assert truncated is False
    assert info["moved"] is True
    assert info["raw_reward"] == 4
    assert np.isclose(obs[0, 0, 0], 2.0)  # Channel 0 has log2(4) == 2.0
    assert obs[3, 0, 0] == 1.0  # Channel 3 highlights max tile at (0, 0)
    # Channel 4 encodes valid actions on rows 0..3.
    for a in range(4):
        expected_row = 1.0 if a in info["valid_moves"] else 0.0
        assert np.all(obs[4, a, :] == expected_row)

    # Merged 4 + 14 empty cells * 0.15 + max_tile bonus 0.1*2 + corner bonus 0.25*2
    # exceeds raw merge points + empty cell bonus alone.
    assert reward > 4.0 + 14 * 0.15

    # Verify invalid move receives penalty.
    env.env.board = np.array(
        [
            [2, 4, 8, 16],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    _, bad_reward, _, _, bad_info = env.step(ACTION_LEFT)
    assert bad_info["moved"] is False
    assert bad_reward == -2.0


def test_corner_bonus_prefers_max_tile_in_corner() -> None:
    env_corner = Gym2048Env(
        empty_cell_bonus=0.0,
        max_tile_bonus=0.0,
        corner_bonus=0.5,
        monotonicity_weight=0.0,
        smoothness_weight=0.0,
        snake_weight=0.0,
        seed=0,
    )
    env_center = Gym2048Env(
        empty_cell_bonus=0.0,
        max_tile_bonus=0.0,
        corner_bonus=0.5,
        monotonicity_weight=0.0,
        smoothness_weight=0.0,
        snake_weight=0.0,
        seed=0,
    )
    # Corner merge puts 32 at (0, 0); non-corner merge puts 32 at (0, 1).
    env_corner.env.board = np.array(
        [
            [16, 16, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    env_center.env.board = np.array(
        [
            [64, 16, 16, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    _, r_corner, _, _, _ = env_corner.step(ACTION_LEFT)
    # Make another env where max tile 64 sits away from corner at (1, 1).
    env_off_corner = Gym2048Env(
        empty_cell_bonus=0.0,
        max_tile_bonus=0.0,
        corner_bonus=0.5,
        monotonicity_weight=0.0,
        smoothness_weight=0.0,
        snake_weight=0.0,
        seed=0,
    )
    env_off_corner.env.board = np.array(
        [
            [2, 2, 0, 0],
            [0, 64, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    env_off_corner._best_max_tile = 64
    _, r_off, _, _, _ = env_off_corner.step(ACTION_LEFT)
    # Corner case gets 32 + 0.5*log2(32) = 34.5, off-corner only gets raw 4.
    assert r_corner > 32.0
    assert r_off < 4.0  # off-corner receives leaving/off-corner penalty


def test_corner_leaving_penalty_and_directional_monotonicity() -> None:
    env = Gym2048Env(
        empty_cell_bonus=0.0,
        max_tile_bonus=0.0,
        corner_bonus=0.5,
        corner_leave_penalty=1.0,
        monotonicity_weight=0.8,
        smoothness_weight=0.0,
        target_corner=(0, 0),
        seed=0,
    )
    # Moving RIGHT pulls 64 out of (0, 0); moving LEFT keeps 64 in (0, 0).
    env.env.board = np.array(
        [
            [64, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [2, 4, 8, 16],
        ],
        dtype=np.int64,
    )
    env._best_max_tile = 64
    _, reward_leave, _, _, _ = env.step(ACTION_RIGHT)
    assert reward_leave < 0.0  # Penalized for leaving (0, 0)

    # Descending from (0, 0) scores better than ascending away from (0, 0).
    desc_board = Gym2048Env._encode_board(
        np.array(
            [
                [64, 32, 16, 8],
                [16, 8, 4, 2],
                [4, 2, 0, 0],
                [0, 0, 0, 0],
            ],
            dtype=np.int64,
        )
    )
    asc_board = Gym2048Env._encode_board(
        np.array(
            [
                [8, 16, 32, 64],
                [2, 4, 8, 16],
                [0, 0, 2, 4],
                [0, 0, 0, 0],
            ],
            dtype=np.int64,
        )
    )
    assert Gym2048Env._directional_monotonicity(desc_board, (0, 0)) == 0.0
    assert (
        Gym2048Env._directional_monotonicity(desc_board, (0, 0))
        > Gym2048Env._directional_monotonicity(asc_board, (0, 0))
    )


def test_lookahead_prefers_setup_move_over_myopic_policy_bias(monkeypatch) -> None:
    from src.predict import select_lookahead_action

    env = Gym2048Env(target_corner=(0, 0), seed=0)
    model = PPO("MlpPolicy", env, verbose=0)
    env.env.board = np.array(
        [
            [64, 0, 0, 0],
            [0, 16, 0, 0],
            [16, 0, 0, 0],
            [2, 2, 4, 8],
        ],
        dtype=np.int64,
    )
    valid_moves = env.env.get_valid_moves()
    obs = Gym2048Env._encode_observation(env.env.board, valid_moves)
    valid_mask = np.array([1 if a in valid_moves else 0 for a in range(4)], dtype=np.int8)

    # Force PPO policy probabilities to heavily favor ACTION_RIGHT (which pulls 64 out of (0, 0)).
    monkeypatch.setattr(
        "src.predict.get_action_probabilities",
        lambda _m, _o: np.array([0.05, 0.05, 0.10, 0.80], dtype=np.float32),
    )
    monkeypatch.setattr("src.predict.get_state_value", lambda _m, _o: 0.0)

    # Depth 0 follows raw policy bias (ACTION_RIGHT); depth 3 chooses ACTION_LEFT setup.
    assert select_valid_action(model, obs, valid_mask) == ACTION_RIGHT
    chosen = select_lookahead_action(
        model,
        env,
        obs,
        valid_mask,
        depth=3,
        rollouts_per_branch=4,
    )
    assert chosen == ACTION_LEFT


def test_select_valid_action_picks_highest_probability_valid_move(monkeypatch) -> None:
    env = Gym2048Env(seed=0)
    model = PPO("MlpPolicy", env, verbose=0)
    obs, _ = env.reset(seed=0)

    # Mock policy probabilities so action 0 has highest prob, but action 0 is masked out.
    # Valid actions are [1, 3]; action 3 (0.35) > action 1 (0.15).
    monkeypatch.setattr(
        "src.predict.get_action_probabilities",
        lambda _model, _obs: np.array([0.45, 0.15, 0.05, 0.35], dtype=np.float32),
    )
    chosen = select_valid_action(model, obs, valid_action_mask=[0, 1, 0, 1])
    assert chosen == ACTION_RIGHT


def test_step_transition_metadata_across_directions() -> None:
    # Verify merged_positions coordinates in original board frame for all 4 directions.
    cases = [
        (
            ACTION_LEFT,
            [
                [0, 2, 2, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            [(0, 0)],
        ),
        (
            ACTION_RIGHT,
            [
                [0, 2, 2, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            [(0, 3)],
        ),
        (
            ACTION_UP,
            [
                [0, 0, 0, 0],
                [2, 0, 0, 0],
                [2, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            [(0, 0)],
        ),
        (
            ACTION_DOWN,
            [
                [0, 0, 0, 0],
                [0, 2, 0, 0],
                [0, 2, 0, 0],
                [0, 0, 0, 0],
            ],
            [(3, 1)],
        ),
    ]

    for action, rows, expected_merges in cases:
        env = Env2048(seed=1)
        env.board = np.array(rows, dtype=np.int64)
        before = env.board.copy()
        board, reward, _, info = env.step(action)

        assert reward == 4
        assert np.array_equal(info["prev_board"], before)
        assert info["merged_positions"] == expected_merges
        pos = info["spawned_position"]
        val = info["spawned_value"]
        assert pos is not None
        assert val in (2, 4)
        assert board[pos] == val

    # Invalid move has empty merged_positions and None spawn info.
    env = Env2048(seed=1)
    env.board = np.array(
        [
            [2, 4, 8, 16],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    _, reward, _, info = env.step(ACTION_LEFT)
    assert reward == 0
    assert info["moved"] is False
    assert info["merged_positions"] == []
    assert info["spawned_position"] is None
    assert info["spawned_value"] is None


def test_board_renderer_two_phase_transition(monkeypatch) -> None:
    import matplotlib.pyplot as plt

    env = Gym2048Env(seed=7)
    _, info = env.reset(seed=7)
    env.env.board = np.array(
        [
            [2, 2, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    _, _, _, _, step_info = env.step(ACTION_LEFT)
    frame = ReplayFrame.from_step(
        step=1,
        board=env.env.board,
        info=step_info,
        chosen_action=ACTION_LEFT,
        probs=np.array([0.1, 0.1, 0.7, 0.1], dtype=np.float32),
        valid_mask=info["valid_action_mask"],
        game_over=False,
    )

    phases_called: list[float] = []
    monkeypatch.setattr(
        "src.watch_agent.pause_step",
        lambda d, _interactive: phases_called.append(d),
    )

    renderer = BoardRenderer(window_title="Test")
    try:
        render_step_transition(
            renderer,
            frame,
            delay=0.4,
            interactive=False,
            header_label="Live Game 1/1",
        )
        assert len(phases_called) == 2
        assert np.isclose(sum(phases_called), 0.4)
    finally:
        plt.close(renderer.fig)


def test_action_masks_and_noop_penalty_without_spawn() -> None:
    env = Gym2048Env(seed=11)
    env.env.board = np.array(
        [
            [2, 4, 8, 16],
            [32, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    masks = env.action_masks()
    assert masks.dtype == bool
    assert masks.tolist() == [False, True, False, True]

    before = env.env.board.copy()
    _, reward, terminated, truncated, info = env.step(ACTION_LEFT)
    assert info["moved"] is False
    assert info["spawned_position"] is None
    assert reward < 0.0
    assert terminated is False
    assert truncated is False
    assert np.array_equal(env.env.board, before)


def test_fast_bitboard_lut_matches_env2048_and_live_ui_retry(monkeypatch) -> None:
    from src.fast_2048 import (
        bitboard_to_board,
        board_to_bitboard,
        step_bitboard,
        valid_moves_bitboard,
    )
    from src.live_ui_agent import choose_best_valid_action

    board = np.array(
        [
            [64, 32, 0, 0],
            [16, 16, 8, 0],
            [4, 2, 2, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    bb = board_to_bitboard(board)
    assert bb is not None
    assert set(valid_moves_bitboard(bb)) == set(Env2048.valid_moves_for_board(board))

    for action in (ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT):
        expected_board, expected_rew = Env2048._simulate_move(board, action)
        next_bb, fast_rew = step_bitboard(bb, action)
        assert fast_rew == expected_rew
        assert np.array_equal(bitboard_to_board(next_bb), expected_board)

    env = Gym2048Env(seed=0)
    model = PPO("MlpPolicy", env, verbose=0)
    monkeypatch.setattr(
        "src.predict.get_action_probabilities",
        lambda _m, _o: np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32),
    )
    monkeypatch.setattr("src.predict.get_state_value", lambda _m, _o: 0.0)

    first_choice = choose_best_valid_action(model, board, lookahead_depth=3)
    assert first_choice in Env2048.valid_moves_for_board(board)
    retry_choice = choose_best_valid_action(
        model,
        board,
        lookahead_depth=3,
        excluded_actions={first_choice},
    )
    assert retry_choice is not None
    assert retry_choice != first_choice
    assert retry_choice in Env2048.valid_moves_for_board(board)


def test_20_step_hybrid_planner_adaptive_depth_and_tt_caching(monkeypatch) -> None:
    import time
    from src.predict import evaluate_lookahead_branches

    env = Gym2048Env(target_corner=(0, 0), seed=0)
    model = PPO("MlpPolicy", env, verbose=0)
    monkeypatch.setattr(
        "src.predict.get_action_probabilities",
        lambda _m, _o: np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32),
    )
    monkeypatch.setattr("src.predict._get_batch_state_values", lambda _m, obs_l: [0.0] * len(obs_l))

    # Sparse board (> 6 empties): effective_depth stays 4.
    sparse_board = np.array(
        [
            [64, 32, 0, 0],
            [16, 0, 0, 0],
            [4, 2, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    env.env.board = sparse_board.copy()
    valid = env.env.get_valid_moves()
    obs_sparse = Gym2048Env._encode_observation(sparse_board, valid)
    mask_sparse = np.array([1 if a in valid else 0 for a in range(4)], dtype=np.int8)
    action_sparse, diag_sparse = evaluate_lookahead_branches(
        model, env, obs_sparse, mask_sparse, depth=4, rollouts_per_branch=4, horizon=20
    )
    assert action_sparse in valid
    assert diag_sparse["effective_depth"] == 4
    assert diag_sparse["tt_size"] > 0

    # Tight board (<= 6 empties): adaptive depth bumps to 5 and stays fast.
    tight_board = np.array(
        [
            [1024, 512, 256, 128],
            [16, 32, 64, 64],
            [8, 4, 2, 0],
            [2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    env.env.board = tight_board.copy()
    valid_t = env.env.get_valid_moves()
    obs_tight = Gym2048Env._encode_observation(tight_board, valid_t)
    mask_tight = np.array([1 if a in valid_t else 0 for a in range(4)], dtype=np.int8)
    t0 = time.perf_counter()
    action_tight, diag_tight = evaluate_lookahead_branches(
        model, env, obs_tight, mask_tight, depth=4, rollouts_per_branch=4, horizon=20
    )
    elapsed = time.perf_counter() - t0
    assert action_tight in valid_t
    assert diag_tight["effective_depth"] == 5
    assert diag_tight["tt_size"] > 0
    assert elapsed < 1.0


def test_fast_bitboard_merge_chain_and_trapped_tile_heuristic() -> None:
    from src.fast_2048 import (
        ROW_CHAIN_DESC,
        ROW_TRAPPED,
        board_to_bitboard,
        evaluate_bitboard_heuristic,
    )

    def pack_row(exps: tuple[int, int, int, int]) -> int:
        return (exps[0] << 12) | (exps[1] << 8) | (exps[2] << 4) | exps[3]

    clean_code = pack_row((12, 11, 10, 9))  # 4096, 2048, 1024, 512
    trapped_code = pack_row((12, 2, 10, 0))  # 4096, 4, 1024, 0
    assert ROW_CHAIN_DESC[clean_code] > 0.0
    assert ROW_TRAPPED[clean_code] == 0.0
    assert ROW_TRAPPED[trapped_code] < 0.0

    clean_board = np.array(
        [
            [4096, 2048, 1024, 512],
            [64, 128, 256, 256],
            [16, 8, 4, 2],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    trapped_board = np.array(
        [
            [4096, 4, 2048, 1024],
            [64, 128, 256, 256],
            [16, 8, 512, 2],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    clean_bb = board_to_bitboard(clean_board)
    trapped_bb = board_to_bitboard(trapped_board)
    assert clean_bb is not None and trapped_bb is not None
    assert evaluate_bitboard_heuristic(clean_bb) > evaluate_bitboard_heuristic(trapped_bb)


def test_endgame_adaptive_deepening_at_2048_and_4096(monkeypatch) -> None:
    import time
    from src.predict import evaluate_lookahead_branches

    env = Gym2048Env(target_corner=(0, 0), seed=0)
    model = PPO("MlpPolicy", env, verbose=0)
    monkeypatch.setattr(
        "src.predict.get_action_probabilities",
        lambda _m, _o: np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32),
    )
    monkeypatch.setattr(
        "src.predict._get_batch_state_values", lambda _m, obs_l: [0.0] * len(obs_l)
    )

    # 2048 board with 7 empties triggers depth=5 endgame deepening.
    board_2048 = np.array(
        [
            [2048, 1024, 512, 256],
            [128, 64, 32, 0],
            [16, 8, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    env.env.board = board_2048.copy()
    valid_2048 = env.env.get_valid_moves()
    obs_2048 = Gym2048Env._encode_observation(board_2048, valid_2048)
    mask_2048 = np.array([1 if a in valid_2048 else 0 for a in range(4)], dtype=np.int8)
    action_2048, diag_2048 = evaluate_lookahead_branches(
        model, env, obs_2048, mask_2048, depth=4, rollouts_per_branch=6, horizon=20
    )
    assert action_2048 in valid_2048
    assert diag_2048["effective_depth"] == 5

    # 4096 tight board (<= 3 empties) triggers depth=6, beam_width=2, and scaled rollouts/horizon.
    board_4096 = np.array(
        [
            [4096, 2048, 1024, 512],
            [64, 128, 256, 256],
            [32, 16, 8, 4],
            [2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    env.env.board = board_4096.copy()
    valid_4096 = env.env.get_valid_moves()
    obs_4096 = Gym2048Env._encode_observation(board_4096, valid_4096)
    mask_4096 = np.array([1 if a in valid_4096 else 0 for a in range(4)], dtype=np.int8)
    t0 = time.perf_counter()
    action_4096, diag_4096 = evaluate_lookahead_branches(
        model, env, obs_4096, mask_4096, depth=4, rollouts_per_branch=6, horizon=20
    )
    elapsed = time.perf_counter() - t0
    assert action_4096 in valid_4096
    assert diag_4096["effective_depth"] == 6
    assert diag_4096["beam_width"] == 4
    assert diag_4096["effective_rollouts"] > 6
    assert diag_4096["effective_horizon"] >= 24
    assert diag_4096["tt_size"] > 0
    assert elapsed < 1.5


def test_consistency_gap_variance_corner_stability_and_danger_zones(monkeypatch) -> None:
    import time
    from src.fast_2048 import (
        ROW_MONO_DESC,
        ROW_TRAPPED,
        board_to_bitboard,
        evaluate_bitboard_heuristic,
    )
    from src.predict import evaluate_lookahead_branches, select_lookahead_action

    # 1. Gap-tolerant LUT metrics eliminate empty-cell cliff variance across similar alignments.
    def pack_row(exps: tuple[int, int, int, int]) -> int:
        return (exps[0] << 12) | (exps[1] << 8) | (exps[2] << 4) | exps[3]

    row_packed = pack_row((12, 11, 10, 0))
    row_gapped = pack_row((12, 0, 11, 10))
    row_broken = pack_row((12, 1, 11, 10))
    assert ROW_MONO_DESC[row_packed] == 0.0
    assert ROW_MONO_DESC[row_gapped] == 0.0
    assert ROW_MONO_DESC[row_broken] < 0.0
    assert ROW_TRAPPED[row_broken] < 0.0

    # Corner-anchored aligned board shows low variance across an empty gap vs packed row,
    # while breaking the chain with a trapped 2 scores significantly worse.
    aligned_4096 = np.array(
        [
            [4096, 2048, 1024, 0],
            [64, 128, 256, 256],
            [16, 8, 4, 2],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    gapped_4096 = np.array(
        [
            [4096, 0, 2048, 1024],
            [64, 128, 256, 256],
            [16, 8, 4, 2],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    broken_4096 = np.array(
        [
            [4096, 2, 2048, 1024],
            [64, 128, 256, 256],
            [16, 8, 4, 2],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    aligned_bb = board_to_bitboard(aligned_4096)
    gapped_bb = board_to_bitboard(gapped_4096)
    broken_bb = board_to_bitboard(broken_4096)
    assert aligned_bb is not None and gapped_bb is not None and broken_bb is not None
    score_aligned = evaluate_bitboard_heuristic(aligned_bb)
    score_gapped = evaluate_bitboard_heuristic(gapped_bb)
    score_broken = evaluate_bitboard_heuristic(broken_bb)
    assert score_aligned > score_gapped > score_broken
    assert abs(score_aligned - score_gapped) < 85.0

    env = Gym2048Env(target_corner=(0, 0), seed=0)
    model = PPO("MlpPolicy", env, verbose=0)
    monkeypatch.setattr(
        "src.predict._get_batch_state_values", lambda _m, obs_l: [0.0] * len(obs_l)
    )

    # 2. Danger-zone thresholds: 2048 with 8 empties -> depth=5; 4096 with 5 empties -> depth=6.
    monkeypatch.setattr(
        "src.predict.get_action_probabilities",
        lambda _m, _o: np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32),
    )
    board_2048_8_empty = np.array(
        [
            [2048, 1024, 512, 256],
            [128, 64, 32, 0],
            [16, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    env.env.board = board_2048_8_empty.copy()
    v8 = env.env.get_valid_moves()
    _, d8 = evaluate_lookahead_branches(
        model,
        env,
        Gym2048Env._encode_observation(board_2048_8_empty, v8),
        np.array([1 if a in v8 else 0 for a in range(4)], dtype=np.int8),
        depth=4,
        rollouts_per_branch=6,
        horizon=20,
    )
    assert d8["effective_depth"] == 5

    board_4096_5_empty = np.array(
        [
            [4096, 2048, 1024, 512],
            [128, 256, 256, 64],
            [32, 16, 8, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    env.env.board = board_4096_5_empty.copy()
    v5 = env.env.get_valid_moves()
    t0 = time.perf_counter()
    act5, d5 = evaluate_lookahead_branches(
        model,
        env,
        Gym2048Env._encode_observation(board_4096_5_empty, v5),
        np.array([1 if a in v5 else 0 for a in range(4)], dtype=np.int8),
        depth=4,
        rollouts_per_branch=6,
        horizon=20,
    )
    elapsed_4096_5 = time.perf_counter() - t0
    assert act5 in v5
    assert d5["effective_depth"] == 6
    assert d5["beam_width"] == 3
    assert d5["effective_rollouts"] == 12
    assert d5["effective_horizon"] >= 24
    assert elapsed_4096_5 < 1.0

    # 3. Consistency beats greedy short-term merge that un-anchors corner max tile.
    tricky_board = np.array(
        [
            [2048, 1024, 512, 256],
            [0, 64, 32, 256],
            [64, 32, 16, 8],
            [0, 16, 8, 4],
        ],
        dtype=np.int64,
    )
    env.env.board = tricky_board.copy()
    vt = env.env.get_valid_moves()
    obs_t = Gym2048Env._encode_observation(tricky_board, vt)
    mask_t = np.array([1 if a in vt else 0 for a in range(4)], dtype=np.int8)
    # Strongly bias policy toward ACTION_DOWN (which un-anchors 2048 for a 256+256 merge).
    monkeypatch.setattr(
        "src.predict.get_action_probabilities",
        lambda _m, _o: np.array([0.05, 0.85, 0.05, 0.05], dtype=np.float32),
    )
    chosen = select_lookahead_action(
        model, env, obs_t, mask_t, depth=4, rollouts_per_branch=6, horizon=20
    )
    assert chosen in (ACTION_UP, ACTION_LEFT)
    assert chosen != ACTION_DOWN


def test_ppo_endgame_scale_applies_only_at_4096_and_above(monkeypatch) -> None:
    import pytest
    from src.predict import evaluate_lookahead_branches

    env = Gym2048Env(target_corner=(0, 0), seed=0)
    model = PPO("MlpPolicy", env, verbose=0)

    monkeypatch.setattr(
        "src.predict.get_action_probabilities",
        lambda _m, _o: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    monkeypatch.setattr(
        "src.predict._get_batch_state_values",
        lambda _m, obs_l: [100.0 for _ in obs_l],
    )

    # Below 4096 (max_tile = 2048): ppo_scale stays 1.0 even when ppo_endgame_scale != 1.0.
    board_2048 = np.array(
        [
            [2048, 1024, 512, 256],
            [128, 64, 32, 0],
            [16, 8, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    env.env.board = board_2048.copy()
    v_2048 = env.env.get_valid_moves()
    obs_2048 = Gym2048Env._encode_observation(board_2048, v_2048)
    mask_2048 = np.array([1 if a in v_2048 else 0 for a in range(4)], dtype=np.int8)

    _, diag_base_2048 = evaluate_lookahead_branches(
        model, env, obs_2048, mask_2048, depth=3, rollouts_per_branch=2, horizon=10,
        ppo_endgame_scale=1.0,
    )
    _, diag_scaled_2048 = evaluate_lookahead_branches(
        model, env, obs_2048, mask_2048, depth=3, rollouts_per_branch=2, horizon=10,
        ppo_endgame_scale=0.0,
    )
    assert diag_base_2048["ppo_scale"] == 1.0
    assert diag_scaled_2048["ppo_scale"] == 1.0
    first_valid_2048 = v_2048[0]
    assert diag_base_2048["branch_scores"][first_valid_2048] == pytest.approx(
        diag_scaled_2048["branch_scores"][first_valid_2048]
    )

    # At >= 4096: ppo_endgame_scale scales PPO policy + critic contribution accurately.
    board_4096 = board_2048.copy()
    board_4096[0, 0] = 4096
    env.env.board = board_4096.copy()
    v_4096 = env.env.get_valid_moves()
    obs_4096 = Gym2048Env._encode_observation(board_4096, v_4096)
    mask_4096 = np.array([1 if a in v_4096 else 0 for a in range(4)], dtype=np.int8)

    _, diag_zero_4096 = evaluate_lookahead_branches(
        model, env, obs_4096, mask_4096, depth=3, rollouts_per_branch=2, horizon=10,
        ppo_endgame_scale=0.0,
    )
    _, diag_two_4096 = evaluate_lookahead_branches(
        model, env, obs_4096, mask_4096, depth=3, rollouts_per_branch=2, horizon=10,
        ppo_endgame_scale=2.0,
    )
    assert diag_zero_4096["ppo_scale"] == 0.0
    assert diag_two_4096["ppo_scale"] == 2.0
    # ACTION_UP (0) has prob=1.0 and critic=100.0 -> ppo_bonus = 2.0*1.0 + 0.02*100.0 = 4.0 per scale unit.
    if ACTION_UP in diag_zero_4096["branch_scores"]:
        delta = (
            diag_two_4096["branch_scores"][ACTION_UP]
            - diag_zero_4096["branch_scores"][ACTION_UP]
        )
        assert delta == pytest.approx(8.0)


def test_search_profile_preserves_secondary_anchor_beam_at_4096() -> None:
    from src.predict import _resolve_search_profile

    # Early/mid-game remains fast at depth=4, beam_width=3.
    early = _resolve_search_profile(
        4, 6, 20, max_exp=8, empty_count=10, has_bitboard=True, second_max_exp=7
    )
    assert early == (4, 3, 6, 20)

    # At >= 4096 with secondary 2048/1024 anchor alive, beam_width is never squeezed to 2.
    # Tight 3-empty crunch keeps full 4-way branching (beam_width=4).
    tight_8192_push = _resolve_search_profile(
        4, 6, 20, max_exp=12, empty_count=3, has_bitboard=True, second_max_exp=11
    )
    assert tight_8192_push[0] == 6
    assert tight_8192_push[1] == 4

    # 5-empty 4096 without strong secondary anchor still keeps beam_width=3 (not 2).
    mid_4096 = _resolve_search_profile(
        4, 6, 20, max_exp=12, empty_count=5, has_bitboard=True, second_max_exp=9
    )
    assert mid_4096[0] == 6
    assert mid_4096[1] == 3

    # 7-empty 4096 with secondary 2048 anchor opens beam_width=4 at depth=5.
    open_8192_setup = _resolve_search_profile(
        4, 6, 20, max_exp=12, empty_count=7, has_bitboard=True, second_max_exp=11
    )
    assert open_8192_setup[0] == 5
    assert open_8192_setup[1] == 4


def test_late_game_8192_search_boost_preserves_below_8192(monkeypatch) -> None:
    import time
    from src.predict import _resolve_search_profile, evaluate_lookahead_branches

    # Below 8192 stays completely unchanged.
    assert _resolve_search_profile(
        4, 6, 20, max_exp=12, empty_count=3, has_bitboard=True, second_max_exp=11
    ) == (6, 4, 12, 24)

    # At >= 8192 + 4096 (second_max_exp >= 12) with empty_count <= 4:
    tight_8192_4096 = _resolve_search_profile(
        4, 6, 20, max_exp=13, empty_count=3, has_bitboard=True, second_max_exp=12
    )
    assert tight_8192_4096 == (8, 4, 28, 36)

    ultra_tight_8192_4096 = _resolve_search_profile(
        4, 6, 20, max_exp=13, empty_count=2, has_bitboard=True, second_max_exp=12
    )
    assert ultra_tight_8192_4096 == (9, 4, 28, 36)

    capped_8192_4096 = _resolve_search_profile(
        4, 12, 20, max_exp=13, empty_count=4, has_bitboard=True, second_max_exp=12
    )
    assert capped_8192_4096 == (8, 4, 32, 36)

    # At >= 8192 + 2048 (second_max_exp == 11) with empty_count <= 4, retains (8, 4, 20..24, 32):
    tight_8192_2048 = _resolve_search_profile(
        4, 6, 20, max_exp=13, empty_count=3, has_bitboard=True, second_max_exp=11
    )
    assert tight_8192_2048 == (8, 4, 20, 32)

    tight_4_empty_8192 = _resolve_search_profile(
        4, 8, 20, max_exp=13, empty_count=4, has_bitboard=True, second_max_exp=11
    )
    assert tight_4_empty_8192 == (8, 4, 22, 32)

    # Without >= 2048 secondary anchor at empty_count=4, stays in the lighter depth=6 tier.
    no_sec_8192 = _resolve_search_profile(
        4, 6, 20, max_exp=13, empty_count=4, has_bitboard=True, second_max_exp=10
    )
    assert no_sec_8192 == (6, 4, 14, 28)

    mid_8192 = _resolve_search_profile(
        4, 6, 20, max_exp=13, empty_count=7, has_bitboard=True, second_max_exp=11
    )
    assert mid_8192 == (6, 4, 12, 26)

    open_8192 = _resolve_search_profile(
        4, 6, 20, max_exp=13, empty_count=10, has_bitboard=True, second_max_exp=12
    )
    assert open_8192 == (5, 4, 10, 24)

    # End-to-end 8192+4096 tight board stays fast in evaluate_lookahead_branches.
    env = Gym2048Env(target_corner=(0, 0), seed=0)
    model = PPO("MlpPolicy", env, verbose=0)
    monkeypatch.setattr(
        "src.predict.get_action_probabilities",
        lambda _m, _o: np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32),
    )
    monkeypatch.setattr(
        "src.predict._get_batch_state_values",
        lambda _m, obs_l: [0.0] * len(obs_l),
    )

    board_8192 = np.array(
        [
            [8192, 4096, 1024, 512],
            [128, 256, 256, 64],
            [32, 16, 8, 4],
            [2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    env.env.board = board_8192.copy()
    valid = env.env.get_valid_moves()
    obs = Gym2048Env._encode_observation(board_8192, valid)
    mask = np.array([1 if a in valid else 0 for a in range(4)], dtype=np.int8)

    t0 = time.perf_counter()
    action, diag = evaluate_lookahead_branches(
        model, env, obs, mask, depth=4, rollouts_per_branch=6, horizon=20
    )
    elapsed = time.perf_counter() - t0
    assert action in valid
    assert diag["effective_depth"] == 8
    assert diag["beam_width"] == 4
    assert diag["effective_rollouts"] == 28
    assert diag["effective_horizon"] == 36
    assert diag["search_boost_8192"] is True
    assert diag["deep_boost_8192"] is True
    assert diag["ppo_scale"] == 1.0
    assert elapsed < 1.5

    # Ultra-tight 8192+4096 board (empty_count <= 2) deepens to 9 and stays sub-1.5s.
    board_8192_2_empty = board_8192.copy()
    board_8192_2_empty[3, 1] = 4
    env.env.board = board_8192_2_empty.copy()
    v2 = env.env.get_valid_moves()
    t2 = time.perf_counter()
    action_2, diag_2 = evaluate_lookahead_branches(
        model,
        env,
        Gym2048Env._encode_observation(board_8192_2_empty, v2),
        np.array([1 if a in v2 else 0 for a in range(4)], dtype=np.int8),
        depth=4,
        rollouts_per_branch=6,
        horizon=20,
    )
    elapsed_2 = time.perf_counter() - t2
    assert action_2 in v2
    assert diag_2["effective_depth"] == 9
    assert diag_2["beam_width"] == 4
    assert diag_2["effective_rollouts"] == 28
    assert diag_2["effective_horizon"] == 36
    assert elapsed_2 < 1.5

    # Verify search_boost_8192 is False below 8192 and emits debug log only when >= 8192.
    board_4096 = board_8192.copy()
    board_4096[0, 0] = 4096
    env.env.board = board_4096.copy()
    v_4096 = env.env.get_valid_moves()
    _, diag_4096 = evaluate_lookahead_branches(
        model,
        env,
        Gym2048Env._encode_observation(board_4096, v_4096),
        np.array([1 if a in v_4096 else 0 for a in range(4)], dtype=np.int8),
        depth=4,
        rollouts_per_branch=6,
        horizon=20,
    )
    assert diag_4096["search_boost_8192"] is False


def test_8192_search_boost_debug_log_indicator(monkeypatch, caplog) -> None:
    import logging
    from src.predict import evaluate_lookahead_branches

    env = Gym2048Env(target_corner=(0, 0), seed=0)
    model = PPO("MlpPolicy", env, verbose=0)
    monkeypatch.setattr(
        "src.predict.get_action_probabilities",
        lambda _m, _o: np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32),
    )
    monkeypatch.setattr(
        "src.predict._get_batch_state_values",
        lambda _m, obs_l: [0.0] * len(obs_l),
    )

    board_8192 = np.array(
        [
            [8192, 4096, 1024, 512],
            [128, 256, 256, 64],
            [32, 16, 8, 4],
            [2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    env.env.board = board_8192.copy()
    valid = env.env.get_valid_moves()
    with caplog.at_level(logging.DEBUG, logger="src.predict"):
        evaluate_lookahead_branches(
            model,
            env,
            Gym2048Env._encode_observation(board_8192, valid),
            np.array([1 if a in valid else 0 for a in range(4)], dtype=np.int8),
            depth=3,
            rollouts_per_branch=2,
            horizon=5,
        )
    assert "[8192+ Deep Boost]" in caplog.text
    assert "depth=8 beam=4 rollouts=28 horizon=36" in caplog.text

    # Open/mid 8192 board without tight deep-tier trigger logs [8192+ Search Boost].
    caplog.clear()
    board_8192_open = np.array(
        [
            [8192, 1024, 512, 256],
            [128, 64, 32, 0],
            [16, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    env.env.board = board_8192_open.copy()
    valid_open = env.env.get_valid_moves()
    with caplog.at_level(logging.DEBUG, logger="src.predict"):
        evaluate_lookahead_branches(
            model,
            env,
            Gym2048Env._encode_observation(board_8192_open, valid_open),
            np.array([1 if a in valid_open else 0 for a in range(4)], dtype=np.int8),
            depth=3,
            rollouts_per_branch=2,
            horizon=5,
        )
    assert "[8192+ Search Boost]" in caplog.text


def test_per_move_transposition_table_equivalence_and_isolation(monkeypatch) -> None:
    import pytest
    from src.fast_2048 import board_to_bitboard, step_bitboard
    from src.ntuple_td import NTupleTDEvaluator
    from src.predict import (
        _evaluate_bitboard_branch,
        _expectimax_bitboard,
        evaluate_lookahead_branches,
    )

    board = np.array(
        [
            [2048, 1024, 512, 256],
            [64, 128, 256, 32],
            [16, 8, 4, 0],
            [2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    bb = board_to_bitboard(board)
    assert bb is not None

    # 1. Cached TT produces exact same score as an uncached search.
    class _NoCacheDict(dict):
        def __setitem__(self, _k, _v) -> None:
            return None

    uncached_val = _expectimax_bitboard(
        bb,
        4,
        True,
        target_corner=(0, 0),
        tt=_NoCacheDict(),
        beam_width=4,
    )
    cached_tt: dict = {}
    cached_val = _expectimax_bitboard(
        bb,
        4,
        True,
        target_corner=(0, 0),
        tt=cached_tt,
        beam_width=4,
    )
    assert cached_val == pytest.approx(uncached_val)
    assert len(cached_tt) > 0

    # Key safety: distinct evaluator modes & depths never collide even in the same dict.
    ev = NTupleTDEvaluator()
    after_bb, _ = step_bitboard(bb, ACTION_LEFT)
    ev.update_afterstate(board, target=1234.0, lr=1.0)
    ntuple_val_shared = _expectimax_bitboard(
        after_bb, 2, False, target_corner=(0, 0), tt=cached_tt, ntuple_evaluator=ev
    )
    ntuple_val_fresh = _expectimax_bitboard(
        after_bb, 2, False, target_corner=(0, 0), tt={}, ntuple_evaluator=ev
    )
    assert ntuple_val_shared == pytest.approx(ntuple_val_fresh)

    # 2. Fresh TT per _evaluate_bitboard_branch() prevents stale cache leakage across updates/moves.
    branch_v1 = _evaluate_bitboard_branch(
        after_bb,
        0,
        effective_depth=2,
        horizon=1,
        rollouts_per_branch=1,
        target_corner=(0, 0),
        ntuple_evaluator=ev,
    )
    ev.update_afterstate(board, target=9999.0, lr=1.0)
    branch_v2 = _evaluate_bitboard_branch(
        after_bb,
        0,
        effective_depth=2,
        horizon=1,
        rollouts_per_branch=1,
        target_corner=(0, 0),
        ntuple_evaluator=ev,
    )
    assert branch_v2 != pytest.approx(branch_v1)

    # 3. evaluate_lookahead_branches uses fresh per-branch TT without leaking across moves.
    env = Gym2048Env(target_corner=(0, 0), seed=0)
    model = PPO("MlpPolicy", env, verbose=0)
    monkeypatch.setattr(
        "src.predict.get_action_probabilities",
        lambda _m, _o: np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32),
    )
    monkeypatch.setattr(
        "src.predict._get_batch_state_values",
        lambda _m, obs_l: [0.0] * len(obs_l),
    )
    env.env.board = board.copy()
    valid = env.env.get_valid_moves()
    obs = Gym2048Env._encode_observation(board, valid)
    mask = np.array([1 if a in valid else 0 for a in range(4)], dtype=np.int8)
    _, d_hybrid = evaluate_lookahead_branches(
        model, env, obs, mask, depth=3, rollouts_per_branch=2, horizon=5, evaluator="hybrid"
    )
    _, d_ntuple = evaluate_lookahead_branches(
        model,
        env,
        obs,
        mask,
        depth=3,
        rollouts_per_branch=2,
        horizon=5,
        evaluator="ntuple",
        ntuple_evaluator=ev,
    )
    assert d_hybrid["tt_size"] > 0
    assert d_ntuple["tt_size"] > 0
    assert d_hybrid["evaluator"] == "hybrid"
    assert d_ntuple["evaluator"] == "ntuple"
