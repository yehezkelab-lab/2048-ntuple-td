"""Prediction helpers: valid-action masking and 20-step hybrid bitboard lookahead."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from stable_baselines3 import PPO

logger = logging.getLogger(__name__)

from src.env_2048 import Env2048
from src.env_gym_2048 import Gym2048Env
from src.fast_2048 import (
    bitboard_corner_and_chain_stats,
    bitboard_to_board,
    board_to_bitboard,
    count_empty_bitboard,
    empty_shifts_bitboard,
    evaluate_bitboard_heuristic,
    spawn_random_bitboard,
    step_bitboard,
    valid_moves_bitboard,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "ppo_2048.zip"
TranspositionTable = dict[tuple[int, int, float, int], float]
MERGE_REWARD_WEIGHT = 0.25


def _tt_eval_mode(
    target_corner: tuple[int, int],
    ntuple_evaluator: Any | None,
) -> int:
    """Return a canonical non-colliding evaluator tag for transposition-table keys."""
    if ntuple_evaluator is not None:
        return -int(id(ntuple_evaluator))
    return (int(target_corner[0]) << 2) | int(target_corner[1])


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> PPO:
    """Load a trained SB3 PPO model from disk."""
    return PPO.load(str(model_path))


def get_action_probabilities(model: PPO, obs: np.ndarray) -> np.ndarray:
    """Return the policy's action probability vector (shape: (4,)) for a single observation."""
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        distribution = model.policy.get_distribution(obs_tensor)
        probs = distribution.distribution.probs.squeeze(0).detach().cpu().numpy()
    return probs.astype(np.float32)


def get_state_value(model: PPO, obs: np.ndarray) -> float:
    """Return the PPO critic scalar value estimate for a single observation."""
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        value = model.policy.predict_values(obs_tensor).squeeze().detach().cpu().item()
    return float(value)


def _get_batch_state_values(model: PPO, obs_list: list[np.ndarray]) -> list[float]:
    """Evaluate PPO critic values for a batch of observations in a single forward pass."""
    if not obs_list:
        return []
    obs_batch = np.stack(obs_list, axis=0)
    obs_tensor = torch.as_tensor(obs_batch, device=model.device)
    with torch.no_grad():
        values = model.policy.predict_values(obs_tensor).squeeze(-1).detach().cpu().numpy()
    return [float(v) for v in values]


def select_valid_action(
    model: PPO,
    obs: np.ndarray,
    valid_action_mask: Sequence[int] | np.ndarray,
) -> int:
    """Pick the highest-probability valid action according to valid_action_mask."""
    probs = get_action_probabilities(model, obs)
    mask = np.asarray(valid_action_mask, dtype=bool)
    valid_indices = np.flatnonzero(mask)
    if len(valid_indices) == 0:
        return int(np.argmax(probs))
    best_valid = valid_indices[int(np.argmax(probs[valid_indices]))]
    return int(best_valid)


def _extract_board_and_corner(env: Any) -> tuple[np.ndarray, tuple[int, int]]:
    """Extract a 4x4 int64 board copy and target corner from an env or ndarray."""
    if isinstance(env, np.ndarray):
        return env.astype(np.int64, copy=True), (0, 0)
    if hasattr(env, "env") and hasattr(env.env, "board"):
        corner = getattr(env, "target_corner", (0, 0))
        return env.env.board.copy(), corner
    if hasattr(env, "board"):
        corner = getattr(env, "target_corner", (0, 0))
        return env.board.copy(), corner
    raise TypeError(
        f"Expected Gym2048Env, Env2048, or 4x4 ndarray; got {type(env)!r}."
    )


def _resolve_search_profile(
    depth: int,
    rollouts_per_branch: int,
    horizon: int,
    *,
    max_exp: int,
    empty_count: int,
    has_bitboard: bool,
    second_max_exp: int = 0,
) -> tuple[int, int, int, int]:
    """Choose adaptive (effective_depth, beam_width, effective_rollouts, effective_horizon)."""
    if depth < 3 or not has_bitboard:
        return depth, 3, rollouts_per_branch, horizon

    effective_depth = depth
    beam_width = 3
    effective_rollouts = rollouts_per_branch
    effective_horizon = horizon
    has_secondary_anchor = second_max_exp >= max(10, max_exp - 2)

    if max_exp >= 13:
        # Targeted >= 8192 search boost for building a second 4096 toward 16384.
        has_high_secondary = second_max_exp >= 11
        if empty_count <= 4 and second_max_exp >= 12:
            # Extra endgame push when 8192 + 4096+ are both on a tight board (<= 4 empties).
            effective_depth = max(depth, 9 if empty_count <= 2 else 8)
            beam_width = 4
            if rollouts_per_branch > 0:
                effective_rollouts = max(
                    rollouts_per_branch, min(32, max(28, rollouts_per_branch + 20))
                )
            if horizon > 1:
                effective_horizon = max(horizon, 36)
        elif empty_count <= 4 and has_high_secondary:
            effective_depth = max(depth, 8)
            beam_width = 4
            if rollouts_per_branch > 0:
                effective_rollouts = max(
                    rollouts_per_branch, min(24, max(20, rollouts_per_branch + 14))
                )
            if horizon > 1:
                effective_horizon = max(horizon, 32)
        elif empty_count <= 5:
            effective_depth = max(depth, 6)
            beam_width = 4
            if rollouts_per_branch > 0:
                effective_rollouts = max(
                    rollouts_per_branch, min(16, rollouts_per_branch + 8)
                )
            if horizon > 1:
                effective_horizon = max(horizon, 28)
        elif empty_count <= 9:
            effective_depth = max(depth, 6 if has_high_secondary else 5)
            beam_width = 4
            if rollouts_per_branch > 0:
                effective_rollouts = max(
                    rollouts_per_branch, min(14, rollouts_per_branch + 6)
                )
            if horizon > 1:
                effective_horizon = max(horizon, 26)
        else:
            if has_high_secondary:
                effective_depth = max(depth, 5)
                beam_width = 4
            else:
                beam_width = 3
            if rollouts_per_branch > 0:
                effective_rollouts = max(
                    rollouts_per_branch, min(12, rollouts_per_branch + 4)
                )
            if horizon > 1:
                effective_horizon = max(horizon, 24)
    elif max_exp >= 12:
        if empty_count <= 5:
            effective_depth = max(depth, 6)
            # Avoid pruning branches that keep a secondary high-tile anchor alive for an 8192+ merge.
            beam_width = 4 if (empty_count <= 3 and has_secondary_anchor) else 3
            if rollouts_per_branch > 0:
                effective_rollouts = max(rollouts_per_branch, min(12, rollouts_per_branch + 6))
            if horizon > 1:
                effective_horizon = max(horizon, 24)
        elif empty_count <= 9:
            effective_depth = max(depth, 5)
            beam_width = 4 if has_secondary_anchor else 3
            if rollouts_per_branch > 0:
                effective_rollouts = max(rollouts_per_branch, min(10, rollouts_per_branch + 4))
            if horizon > 1:
                effective_horizon = max(horizon, 24)
        else:
            beam_width = 3
            if rollouts_per_branch > 0:
                effective_rollouts = max(rollouts_per_branch, min(10, rollouts_per_branch + 2))
            if horizon > 1:
                effective_horizon = max(horizon, 24)
    elif max_exp == 11:
        if empty_count <= 2:
            effective_depth = max(depth, 6)
            beam_width = 3 if second_max_exp >= 10 else 2
            if rollouts_per_branch > 0:
                effective_rollouts = max(rollouts_per_branch, min(10, rollouts_per_branch + 4))
            if horizon > 1:
                effective_horizon = max(horizon, 24)
        elif empty_count <= 8:
            effective_depth = max(depth, 5)
            beam_width = 3
            if empty_count <= 5:
                if rollouts_per_branch > 0:
                    effective_rollouts = max(rollouts_per_branch, min(10, rollouts_per_branch + 2))
                if horizon > 1:
                    effective_horizon = max(horizon, 22)
    elif empty_count <= 6:
        effective_depth = max(depth, 5)
        beam_width = 3

    return effective_depth, beam_width, effective_rollouts, effective_horizon


def _rollout_bitboard_continuation(
    sim_bb: int,
    *,
    remaining_steps: int,
    target_corner: tuple[int, int],
    rng: np.random.Generator,
    discount: float,
    discount_factor: float = 0.96,
    dead_penalty: float = 300.0,
    ntuple_evaluator: Any | None = None,
) -> float:
    """Simulate up to remaining_steps greedy-LUT (or N-tuple TD) moves from a post-spawn bitboard."""
    rew_weight = 1.0 if ntuple_evaluator is not None else MERGE_REWARD_WEIGHT
    total_return = 0.0
    dead = False
    for _ in range(max(0, remaining_steps)):
        next_valid = valid_moves_bitboard(sim_bb)
        if not next_valid:
            total_return -= discount * dead_penalty
            dead = True
            break

        best_next_bb = sim_bb
        best_next_rew = 0
        best_eval = -float("inf")
        for cand_action in next_valid:
            cand_bb, cand_rew = step_bitboard(sim_bb, cand_action)
            state_val = (
                ntuple_evaluator.evaluate_afterstate_bitboard(cand_bb)
                if ntuple_evaluator is not None
                else evaluate_bitboard_heuristic(cand_bb, target_corner=target_corner)
            )
            cand_eval = rew_weight * float(cand_rew) + state_val
            if cand_eval > best_eval:
                best_eval = cand_eval
                best_next_bb = cand_bb
                best_next_rew = cand_rew

        total_return += discount * (rew_weight * float(best_next_rew))
        sim_bb = spawn_random_bitboard(best_next_bb, rng)
        discount *= discount_factor

    if not dead:
        if not valid_moves_bitboard(sim_bb):
            total_return -= discount * dead_penalty
        else:
            leaf_val = (
                ntuple_evaluator.evaluate_afterstate_bitboard(sim_bb)
                if ntuple_evaluator is not None
                else evaluate_bitboard_heuristic(sim_bb, target_corner=target_corner)
            )
            total_return += discount * leaf_val
    return total_return


def _expectimax_bitboard(
    bb: int,
    rem_depth: int,
    is_max_node: bool,
    *,
    target_corner: tuple[int, int],
    tt: TranspositionTable | None = None,
    discount_factor: float = 0.96,
    dead_penalty: float = 250.0,
    beam_width: int = 3,
    ntuple_evaluator: Any | None = None,
) -> float:
    """Bounded Expectimax search with per-call transposition-table caching and pruning."""
    active_tt: TranspositionTable = {} if tt is None else tt
    eval_mode = _tt_eval_mode(target_corner, ntuple_evaluator)
    key = (bb, rem_depth, 0.0 if is_max_node else 1.0, eval_mode)
    cached = active_tt.get(key)
    if cached is not None:
        return cached

    rew_weight = 1.0 if ntuple_evaluator is not None else MERGE_REWARD_WEIGHT

    if rem_depth <= 0:
        if not valid_moves_bitboard(bb):
            val = -dead_penalty
        elif ntuple_evaluator is not None:
            val = ntuple_evaluator.evaluate_afterstate_bitboard(bb)
        else:
            val = evaluate_bitboard_heuristic(bb, target_corner=target_corner)
        if len(active_tt) < 65536:
            active_tt[key] = val
        return val

    if is_max_node:
        scored_moves: list[tuple[float, int, int]] = []
        for action in (0, 1, 2, 3):
            cand_bb, cand_rew = step_bitboard(bb, action)
            if cand_bb != bb:
                leaf_val = (
                    ntuple_evaluator.evaluate_afterstate_bitboard(cand_bb)
                    if ntuple_evaluator is not None
                    else evaluate_bitboard_heuristic(cand_bb, target_corner=target_corner)
                )
                quick = rew_weight * float(cand_rew) + leaf_val
                scored_moves.append((quick, cand_bb, cand_rew))

        if not scored_moves:
            val = -dead_penalty
            if len(active_tt) < 65536:
                active_tt[key] = val
            return val

        prune_limit = (
            beam_width
            if rem_depth >= 3
            else (min(3, beam_width + 1) if (rem_depth == 2 and beam_width <= 2) else 4)
        )
        if len(scored_moves) > prune_limit:
            scored_moves.sort(key=lambda item: item[0], reverse=True)
            scored_moves = scored_moves[:prune_limit]

        best_val = -float("inf")
        for _, cand_bb, cand_rew in scored_moves:
            child_val = _expectimax_bitboard(
                cand_bb,
                rem_depth - 1,
                False,
                target_corner=target_corner,
                tt=active_tt,
                discount_factor=discount_factor,
                dead_penalty=dead_penalty,
                beam_width=beam_width,
                ntuple_evaluator=ntuple_evaluator,
            )
            total = rew_weight * float(cand_rew) + discount_factor * child_val
            if total > best_val:
                best_val = total

        if len(active_tt) < 65536:
            active_tt[key] = best_val
        return best_val

    empty_shifts = empty_shifts_bitboard(bb)
    if not empty_shifts:
        if not valid_moves_bitboard(bb):
            val = -dead_penalty
        elif ntuple_evaluator is not None:
            val = ntuple_evaluator.evaluate_afterstate_bitboard(bb)
        else:
            val = evaluate_bitboard_heuristic(bb, target_corner=target_corner)
        if len(active_tt) < 65536:
            active_tt[key] = val
        return val

    if len(empty_shifts) > 4:
        stride = len(empty_shifts) / 4.0
        sampled_shifts = [empty_shifts[int(i * stride)] for i in range(4)]
    else:
        sampled_shifts = empty_shifts

    spawn_outcomes = (
        ((1, 1.0),)
        if (rem_depth >= 4 or (rem_depth >= 3 and len(empty_shifts) > 4))
        else ((1, 0.9), (2, 0.1))
    )

    total_expected = 0.0
    for shift in sampled_shifts:
        for exp, prob in spawn_outcomes:
            spawned_bb = bb | (exp << shift)
            total_expected += prob * _expectimax_bitboard(
                spawned_bb,
                rem_depth - 1,
                True,
                target_corner=target_corner,
                tt=active_tt,
                discount_factor=discount_factor,
                dead_penalty=dead_penalty,
                beam_width=beam_width,
                ntuple_evaluator=ntuple_evaluator,
            )

    val = total_expected / len(sampled_shifts)
    if len(active_tt) < 65536:
        active_tt[key] = val
    return val


def _evaluate_bitboard_branch(
    post_slide_bb: int,
    reward_0: int,
    *,
    effective_depth: int,
    horizon: int,
    rollouts_per_branch: int,
    target_corner: tuple[int, int],
    tt: TranspositionTable | None = None,
    beam_width: int = 3,
    dead_penalty: float | None = None,
    ntuple_evaluator: Any | None = None,
) -> float:
    """Combine deep adaptive Expectimax (with a fresh per-branch TT) and horizon rollouts."""
    branch_tt: TranspositionTable = {} if tt is None else tt
    discount_factor = 0.96
    if dead_penalty is None:
        max_exp, _, _, _ = bitboard_corner_and_chain_stats(post_slide_bb, target_corner)
        dead_penalty = 300.0 + 35.0 * float(max_exp)

    rew_weight = 1.0 if ntuple_evaluator is not None else MERGE_REWARD_WEIGHT
    scaled_r0 = rew_weight * float(reward_0)
    expectimax_val = scaled_r0 + discount_factor * _expectimax_bitboard(
        post_slide_bb,
        max(0, effective_depth - 1),
        False,
        target_corner=target_corner,
        tt=branch_tt,
        discount_factor=discount_factor,
        dead_penalty=dead_penalty,
        beam_width=beam_width,
        ntuple_evaluator=ntuple_evaluator,
    )

    if horizon <= 1:
        return expectimax_val

    rng = np.random.default_rng(42)
    rollout_returns: list[float] = []
    remaining_horizon = max(0, horizon - 1)
    for _ in range(max(1, rollouts_per_branch)):
        spawned_bb = spawn_random_bitboard(post_slide_bb, rng)
        future = _rollout_bitboard_continuation(
            spawned_bb,
            remaining_steps=remaining_horizon,
            target_corner=target_corner,
            rng=rng,
            discount=discount_factor,
            discount_factor=discount_factor,
            dead_penalty=dead_penalty,
            ntuple_evaluator=ntuple_evaluator,
        )
        rollout_returns.append(scaled_r0 + future)

    mean_horizon_return = float(np.mean(rollout_returns))
    sorted_returns = sorted(rollout_returns)
    tail_count = max(1, len(sorted_returns) // 4)
    worst_tail_mean = float(np.mean(sorted_returns[:tail_count]))
    consistent_horizon_return = 0.75 * mean_horizon_return + 0.25 * worst_tail_mean
    return expectimax_val + 0.35 * consistent_horizon_return


def _spawn_random_tile_ndarray(board: np.ndarray, rng: np.random.Generator) -> bool:
    """Fallback tile spawner for boards containing tiles > 32768."""
    empty_cells = np.argwhere(board == 0)
    if len(empty_cells) == 0:
        return False
    idx = int(rng.integers(0, len(empty_cells)))
    row, col = int(empty_cells[idx][0]), int(empty_cells[idx][1])
    board[row, col] = 2 if float(rng.random()) < 0.9 else 4
    return True


def _evaluate_ndarray_branch(
    post_slide_0: np.ndarray,
    reward_0: int,
    *,
    depth: int,
    horizon: int,
    rollouts_per_branch: int,
    target_corner: tuple[int, int],
) -> float:
    """Fallback lookahead evaluator when board contains tiles > 32768."""
    if depth == 1 and horizon <= 1:
        return float(reward_0) + Gym2048Env.evaluate_board_heuristic(
            post_slide_0, target_corner=target_corner
        )

    steps_ahead = max(depth, horizon)
    rng = np.random.default_rng(42)
    discount_factor = 0.96
    dead_penalty = 250.0
    rollout_returns: list[float] = []

    for _ in range(max(1, rollouts_per_branch)):
        sim_board = post_slide_0.copy()
        _spawn_random_tile_ndarray(sim_board, rng)
        total_return = float(reward_0)
        discount = discount_factor
        dead = False

        for _step in range(1, steps_ahead):
            next_valid = Env2048.valid_moves_for_board(sim_board)
            if not next_valid:
                total_return -= discount * dead_penalty
                dead = True
                break

            best_next_board = sim_board
            best_next_rew = 0
            best_eval = -float("inf")
            for cand_action in next_valid:
                cand_board, cand_rew = Env2048._simulate_move(sim_board, cand_action)
                cand_eval = float(cand_rew) + Gym2048Env.evaluate_board_heuristic(
                    cand_board, target_corner=target_corner
                )
                if cand_eval > best_eval:
                    best_eval = cand_eval
                    best_next_board = cand_board
                    best_next_rew = cand_rew

            total_return += discount * float(best_next_rew)
            sim_board = best_next_board
            _spawn_random_tile_ndarray(sim_board, rng)
            discount *= discount_factor

        if not dead:
            if not Env2048.valid_moves_for_board(sim_board):
                total_return -= discount * dead_penalty
            else:
                total_return += discount * Gym2048Env.evaluate_board_heuristic(
                    sim_board, target_corner=target_corner
                )
        rollout_returns.append(total_return)

    return float(np.mean(rollout_returns))


def evaluate_lookahead_branches(
    model: PPO,
    env: Any,
    obs: np.ndarray,
    valid_action_mask: Sequence[int] | np.ndarray,
    *,
    depth: int = 4,
    rollouts_per_branch: int = 6,
    horizon: int = 20,
    ppo_endgame_scale: float = 1.0,
    evaluator: str = "hybrid",
    ntuple_evaluator: Any | None = None,
) -> tuple[int, dict[str, Any]]:
    """Evaluate valid branches and return (best_action, search_diagnostics)."""
    active_ntuple = (
        ntuple_evaluator if (evaluator == "ntuple" and ntuple_evaluator is not None) else None
    )
    active_eval_name = "ntuple" if active_ntuple is not None else "hybrid"
    mask = np.asarray(valid_action_mask, dtype=bool)
    valid_indices = np.flatnonzero(mask)
    if len(valid_indices) == 0:
        fallback = select_valid_action(model, obs, valid_action_mask)
        return fallback, {
            "effective_depth": 0,
            "evaluator": active_eval_name,
            "tt_size": 0,
            "branch_scores": {},
        }

    board, target_corner = _extract_board_and_corner(env)
    probs = get_action_probabilities(model, obs)
    root_bb = board_to_bitboard(board)

    if root_bb is not None:
        empty_count = count_empty_bitboard(root_bb)
        root_max_exp, root_corner_exp, root_anchor_chain, _ = (
            bitboard_corner_and_chain_stats(root_bb, target_corner)
        )
        max_exp = root_max_exp
        first_exp = 0
        second_max_exp = 0
        tmp_bb = root_bb
        for _ in range(16):
            exp = tmp_bb & 0xF
            if exp >= first_exp:
                second_max_exp = first_exp
                first_exp = exp
            elif exp > second_max_exp:
                second_max_exp = exp
            tmp_bb >>= 4
    else:
        empty_count = int(np.sum(board == 0))
        flat_sorted = np.sort(board.ravel())
        max_val = int(flat_sorted[-1])
        second_val = int(flat_sorted[-2])
        max_exp = max_val.bit_length() - 1 if max_val > 0 else 0
        second_max_exp = second_val.bit_length() - 1 if second_val > 0 else 0
        root_max_exp = max_exp
        root_corner_exp = 0
        root_anchor_chain = 0.0

    effective_depth, beam_width, effective_rollouts, effective_horizon = (
        _resolve_search_profile(
            depth,
            rollouts_per_branch,
            horizon,
            max_exp=max_exp,
            empty_count=empty_count,
            has_bitboard=root_bb is not None,
            second_max_exp=second_max_exp,
        )
    )
    dead_penalty = 300.0 + 35.0 * float(max_exp)
    effective_ppo_scale = float(ppo_endgame_scale) if max_exp >= 12 else 1.0
    boost_8192_active = depth >= 3 and root_bb is not None and max_exp >= 13
    deep_boost_8192_active = (
        boost_8192_active and effective_depth >= 7 and effective_rollouts >= 20
    )
    if boost_8192_active:
        logger.debug(
            "%s max_tile=%d empty=%d depth=%d beam=%d rollouts=%d horizon=%d",
            "[8192+ Deep Boost]" if deep_boost_8192_active else "[8192+ Search Boost]",
            1 << max_exp,
            empty_count,
            effective_depth,
            beam_width,
            effective_rollouts,
            effective_horizon,
        )

    if len(valid_indices) == 1:
        only_action = int(valid_indices[0])
        return only_action, {
            "effective_depth": effective_depth,
            "effective_rollouts": effective_rollouts,
            "effective_horizon": effective_horizon,
            "beam_width": beam_width,
            "ppo_scale": effective_ppo_scale,
            "search_boost_8192": boost_8192_active,
            "deep_boost_8192": deep_boost_8192_active,
            "evaluator": active_eval_name,
            "tt_size": 0,
            "branch_scores": {only_action: 0.0},
        }

    candidates: list[tuple[int, int | None, np.ndarray, int]] = []
    branch_obs_list: list[np.ndarray] = []

    for action_np in valid_indices:
        action = int(action_np)
        if root_bb is not None:
            post_bb, reward_0 = step_bitboard(root_bb, action)
            if post_bb == root_bb:
                continue
            post_board = bitboard_to_board(post_bb)
            next_valid = valid_moves_bitboard(post_bb)
        else:
            post_board, reward_0 = Env2048._simulate_move(board, action)
            if np.array_equal(post_board, board):
                continue
            post_bb = None
            next_valid = Env2048.valid_moves_for_board(post_board)

        candidates.append((action, post_bb, post_board, reward_0))
        branch_obs_list.append(
            Gym2048Env._encode_observation(post_board, next_valid)
        )

    if not candidates:
        fallback = select_valid_action(model, obs, valid_action_mask)
        return fallback, {"effective_depth": effective_depth, "tt_size": 0, "branch_scores": {}}

    try:
        branch_values = _get_batch_state_values(model, branch_obs_list)
    except Exception:
        branch_values = [get_state_value(model, b_obs) for b_obs in branch_obs_list]

    total_tt_size = 0
    branch_scores: dict[int, float] = {}
    best_action = candidates[0][0]
    best_score = -float("inf")

    for (action, post_bb, post_board, reward_0), critic_val in zip(
        candidates, branch_values
    ):
        ppo_bonus = effective_ppo_scale * (2.0 * float(probs[action]) + 0.02 * critic_val)
        if post_bb is not None:
            branch_tt: TranspositionTable = {}
            lookahead_eval = _evaluate_bitboard_branch(
                post_bb,
                reward_0,
                effective_depth=effective_depth,
                horizon=effective_horizon,
                rollouts_per_branch=effective_rollouts,
                target_corner=target_corner,
                tt=branch_tt,
                beam_width=beam_width,
                dead_penalty=dead_penalty,
                ntuple_evaluator=active_ntuple,
            )
            total_tt_size += len(branch_tt)
            if active_ntuple is not None:
                # Preserve 4-corner symmetry anchoring in N-tuple mode so max_tile stays anchored in a corner.
                consistency_bonus = 0.0
                post_max_exp, _, _, _ = bitboard_corner_and_chain_stats(post_bb, target_corner)
                post_empty = count_empty_bitboard(post_bb)
                consistency_bonus += 3.5 * float(post_empty)
                if post_empty == 1:
                    consistency_bonus -= 15.0
                elif post_empty == 0:
                    consistency_bonus -= 45.0

                root_corners = (
                    (root_bb >> 60) & 0xF,
                    (root_bb >> 48) & 0xF,
                    (root_bb >> 12) & 0xF,
                    root_bb & 0xF,
                )
                post_corners = (
                    (post_bb >> 60) & 0xF,
                    (post_bb >> 48) & 0xF,
                    (post_bb >> 12) & 0xF,
                    post_bb & 0xF,
                )
                root_in_any_corner = root_max_exp >= 6 and root_max_exp in root_corners
                post_in_any_corner = post_max_exp >= 6 and post_max_exp in post_corners
                if root_in_any_corner:
                    if post_in_any_corner:
                        consistency_bonus += 25.0 + 3.0 * float(post_max_exp)
                    else:
                        consistency_bonus -= 60.0 + 20.0 * float(root_max_exp)
                elif post_in_any_corner:
                    consistency_bonus += 20.0 + 2.0 * float(post_max_exp)
            else:
                post_max_exp, post_corner_exp, post_anchor_chain, post_trapped = (
                    bitboard_corner_and_chain_stats(post_bb, target_corner)
                )
                post_empty = count_empty_bitboard(post_bb)
                consistency_bonus = 3.5 * float(post_empty)
                if post_empty == 1:
                    consistency_bonus -= 15.0
                elif post_empty == 0:
                    consistency_bonus -= 45.0

                if root_max_exp >= 6 and root_corner_exp == root_max_exp:
                    if post_corner_exp == post_max_exp:
                        consistency_bonus += 25.0 + 2.5 * float(post_max_exp)
                    else:
                        consistency_bonus -= 60.0 + 18.0 * float(root_max_exp)

                if root_max_exp >= 9:
                    consistency_bonus += (
                        2.5 * (post_anchor_chain - root_anchor_chain)
                        + 3.0 * post_trapped
                    )
        else:
            lookahead_eval = _evaluate_ndarray_branch(
                post_board,
                reward_0,
                depth=effective_depth,
                horizon=effective_horizon,
                rollouts_per_branch=effective_rollouts,
                target_corner=target_corner,
            )
            consistency_bonus = 0.0

        branch_score = (
            (lookahead_eval + consistency_bonus)
            if active_ntuple is not None
            else (lookahead_eval + consistency_bonus + ppo_bonus)
        )
        branch_scores[action] = branch_score
        if branch_score > best_score:
            best_score = branch_score
            best_action = action

    return best_action, {
        "effective_depth": effective_depth,
        "effective_rollouts": effective_rollouts,
        "effective_horizon": effective_horizon,
        "beam_width": beam_width,
        "ppo_scale": effective_ppo_scale,
        "search_boost_8192": boost_8192_active,
        "deep_boost_8192": deep_boost_8192_active,
        "evaluator": active_eval_name,
        "tt_size": total_tt_size,
        "branch_scores": branch_scores,
    }


def select_lookahead_action(
    model: PPO,
    env: Any,
    obs: np.ndarray,
    valid_action_mask: Sequence[int] | np.ndarray,
    depth: int = 4,
    rollouts_per_branch: int = 6,
    horizon: int = 20,
    ppo_endgame_scale: float = 1.0,
    evaluator: str = "hybrid",
    ntuple_evaluator: Any | None = None,
    diagnostics_out: dict[str, Any] | None = None,
) -> int:
    """Evaluate valid actions via hybrid Expectimax + rollouts (or optional N-tuple TD)."""
    if depth <= 0:
        if diagnostics_out is not None:
            diagnostics_out["search_boost_8192"] = False
            diagnostics_out["deep_boost_8192"] = False
        if evaluator == "ntuple" and ntuple_evaluator is not None:
            board, _ = _extract_board_and_corner(env)
            mask = np.asarray(valid_action_mask, dtype=bool)
            root_max = int(board.max())
            root_in_any_corner = root_max >= 64 and root_max in (
                int(board[0, 0]),
                int(board[0, 3]),
                int(board[3, 0]),
                int(board[3, 3]),
            )
            best_act = None
            best_val = -float("inf")
            for a in np.flatnonzero(mask):
                after_b, rew = Env2048._simulate_move(board, int(a))
                if not np.array_equal(after_b, board):
                    after_max = int(after_b.max())
                    after_in_corner = after_max >= 64 and after_max in (
                        int(after_b[0, 0]),
                        int(after_b[0, 3]),
                        int(after_b[3, 0]),
                        int(after_b[3, 3]),
                    )
                    corner_adj = 0.0
                    if root_in_any_corner:
                        max_exp = after_max.bit_length() - 1
                        corner_adj = (
                            (25.0 + 3.0 * max_exp)
                            if after_in_corner
                            else -(60.0 + 20.0 * max_exp)
                        )
                    val = (
                        float(rew)
                        + corner_adj
                        + ntuple_evaluator.evaluate_afterstate(after_b)
                    )
                    if val > best_val:
                        best_val = val
                        best_act = int(a)
            if best_act is not None:
                return best_act
        return select_valid_action(model, obs, valid_action_mask)

    best_action, diag = evaluate_lookahead_branches(
        model,
        env,
        obs,
        valid_action_mask,
        depth=depth,
        rollouts_per_branch=rollouts_per_branch,
        horizon=horizon,
        ppo_endgame_scale=ppo_endgame_scale,
        evaluator=evaluator,
        ntuple_evaluator=ntuple_evaluator,
    )
    if diagnostics_out is not None:
        diagnostics_out.update(diag)
    return best_action
