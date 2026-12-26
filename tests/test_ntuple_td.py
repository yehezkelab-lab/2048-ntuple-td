"""Tests for the Afterstate N-tuple TD evaluator, persistence, and CLI/predict wiring."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from src.env_2048 import ACTION_LEFT, ACTION_RIGHT, ACTION_UP, Env2048
from src.live_ui_agent import (
    choose_best_valid_action,
    parse_args,
    resolve_ntuple_evaluator,
    run_fast_local_games,
)
from src.ntuple_td import NTupleTDEvaluator, board_to_exponents_bitboard, train_ntuple_td


def _require_ppo_and_predict():
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    sb3 = pytest.importorskip("stable_baselines3")
    from src.env_gym_2048 import Gym2048Env
    from src.predict import evaluate_lookahead_branches, select_lookahead_action

    return Gym2048Env, sb3.PPO, evaluate_lookahead_branches, select_lookahead_action


def _all_8_symmetries(board: np.ndarray) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for k in range(4):
        rot = np.rot90(board, k=k)
        out.append(rot)
        out.append(np.fliplr(rot))
    return out


def test_ntuple_8_symmetry_invariance_and_td_updates() -> None:
    evaluator = NTupleTDEvaluator()
    board = np.array(
        [
            [1024, 512, 128, 16],
            [256, 64, 32, 4],
            [8, 2, 0, 2],
            [4, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    assert evaluator.evaluate_afterstate(board) == 0.0

    # TD(0) update moves value toward target and leaves all 8 symmetries identical.
    td_err = evaluator.update_afterstate(board, target=120.0, lr=0.25)
    assert td_err == pytest.approx(120.0)
    base_val = evaluator.evaluate_afterstate(board)
    assert 0.0 < base_val < 120.0
    for sym_board in _all_8_symmetries(board):
        assert evaluator.evaluate_afterstate(sym_board) == pytest.approx(base_val, abs=1e-4)

    # TD(lambda) backward trajectory update updates each visited afterstate.
    b1 = np.array([[4, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64)
    b2 = np.array([[8, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64)
    bb1 = board_to_exponents_bitboard(b1)
    bb2 = board_to_exponents_bitboard(b2)
    mean_td = evaluator.update_trajectory_td_lambda([bb1, bb2], [16.0, 32.0], lr=0.2, gamma=1.0, lam=0.5)
    assert mean_td > 0.0
    assert evaluator.evaluate_afterstate(b1) > 0.0
    assert evaluator.evaluate_afterstate(b2) > 0.0


def test_ntuple_save_load_roundtrip_and_self_play_trainer(tmp_path: Path) -> None:
    weights_path = tmp_path / "ntuple_weights.npz"
    summary = train_ntuple_td(
        episodes=3,
        max_steps=15,
        lr=0.05,
        lam=0.5,
        seed=7,
        save_path=weights_path,
        verbose=False,
    )
    assert summary["episodes"] == 3
    assert weights_path.exists()
    meta_path = weights_path.with_suffix(".json")
    assert meta_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["episodes_trained"] == 3
    assert meta["total_steps"] > 0

    trained_eval: NTupleTDEvaluator = summary["evaluator"]
    reloaded = NTupleTDEvaluator.load(weights_path)
    probe_board = np.array(
        [
            [64, 32, 16, 4],
            [8, 4, 2, 0],
            [2, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    assert reloaded.evaluate_afterstate(probe_board) == pytest.approx(
        trained_eval.evaluate_afterstate(probe_board)
    )
    assert reloaded.metadata["episodes_trained"] == 3


def test_ntuple_predict_and_live_ui_cli_wiring_with_fallback(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    # 1. CLI defaults stay hybrid; --evaluator ntuple and --ntuple-weights parse cleanly.
    monkeypatch.setattr(sys, "argv", ["src.live_ui_agent", "--mode", "fast"])
    default_args = parse_args()
    assert default_args.evaluator == "hybrid"
    assert default_args.ntuple_weights is None

    weights_path = tmp_path / "custom_ntuple.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.live_ui_agent",
            "--mode",
            "fast",
            "--evaluator",
            "ntuple",
            "--ntuple-weights",
            str(weights_path),
        ],
    )
    ntuple_args = parse_args()
    assert ntuple_args.evaluator == "ntuple"
    assert ntuple_args.ntuple_weights == weights_path

    # 2. Missing weights file logs clear fallback and degrades gracefully to hybrid.
    missing_eval_name, missing_ntuple = resolve_ntuple_evaluator(
        "ntuple", tmp_path / "does_not_exist.npz"
    )
    fallback_out = capsys.readouterr().out
    assert missing_eval_name == "hybrid"
    assert missing_ntuple is None
    assert "falling back to hybrid evaluator" in fallback_out

    # 3. With weights trained on a clear target preference, ntuple lookahead follows TD value.
    ev = NTupleTDEvaluator()
    board = np.array(
        [
            [64, 0, 0, 0],
            [32, 0, 0, 0],
            [16, 4, 2, 0],
            [8, 2, 0, 0],
        ],
        dtype=np.int64,
    )
    after_right, _ = Env2048._simulate_move(board, ACTION_RIGHT)
    ev.update_afterstate(after_right, target=5000.0, lr=1.0)
    ev.save(weights_path)

    Gym2048Env, PPO, evaluate_lookahead_branches, select_lookahead_action = _require_ppo_and_predict()
    env = Gym2048Env(seed=0)
    model = PPO("MlpPolicy", env, verbose=0)
    env.env.board = board.copy()
    valid = env.env.get_valid_moves()
    obs = Gym2048Env._encode_observation(board, valid)
    mask = np.array([1 if a in valid else 0 for a in range(4)], dtype=np.int8)

    monkeypatch.setattr(
        "src.predict.get_action_probabilities",
        lambda _m, _o: np.array([0.85, 0.05, 0.05, 0.05], dtype=np.float32),
    )
    monkeypatch.setattr(
        "src.predict._get_batch_state_values",
        lambda _m, obs_l: [0.0] * len(obs_l),
    )

    chosen, diag = evaluate_lookahead_branches(
        model,
        env,
        obs,
        mask,
        depth=2,
        rollouts_per_branch=2,
        horizon=5,
        evaluator="ntuple",
        ntuple_evaluator=ev,
    )
    assert diag["evaluator"] == "ntuple"
    assert chosen == ACTION_RIGHT

    # Depth=0 fast N-tuple selection also honors afterstate evaluation directly.
    assert (
        select_lookahead_action(
            model, env, obs, mask, depth=0, evaluator="ntuple", ntuple_evaluator=ev
        )
        == ACTION_RIGHT
    )
    assert (
        choose_best_valid_action(
            model,
            board,
            lookahead_depth=2,
            rollouts_per_branch=2,
            horizon=5,
            evaluator="ntuple",
            ntuple_evaluator=ev,
        )
        == ACTION_RIGHT
    )

    # 4. run_fast_local_games loads N-tuple weights when present and logs it.
    fast_results = run_fast_local_games(
        model=model,
        games=1,
        lookahead_depth=1,
        rollouts_per_branch=1,
        horizon=1,
        evaluator="ntuple",
        ntuple_weights_path=weights_path,
        seed=4,
        max_steps=4,
        bests_dir=tmp_path / "bests_ntuple",
    )
    run_out = capsys.readouterr().out
    assert f"Loaded N-tuple TD weights: {weights_path}" in run_out
    assert fast_results[0]["steps"] == 4


def test_ntuple_normalized_step_and_self_play_progress_with_resume(
    monkeypatch, tmp_path: Path
) -> None:
    from src.ntuple_td import parse_args as parse_ntuple_args

    # Normalized update shifts V(board) by exact lr * td_error even on sparse symmetric boards.
    ev = NTupleTDEvaluator()
    sparse = np.array(
        [[4, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        dtype=np.int64,
    )
    ev.update_afterstate(sparse, target=100.0, lr=0.25)
    assert ev.evaluate_afterstate(sparse) == pytest.approx(25.0, abs=1e-4)

    # Short self-play learns cleanly beyond the ~2,954 greedy plateau & resumes from checkpoint.
    ckpt = tmp_path / "ntuple_resume.npz"
    res1 = train_ntuple_td(
        episodes=100,
        lr=0.1,
        gamma=0.99,
        lam=0.0,
        seed=11,
        save_path=ckpt,
        verbose=False,
    )
    res2 = train_ntuple_td(
        episodes=100,
        lr=0.1,
        gamma=0.99,
        lam=0.0,
        seed=12,
        save_path=ckpt,
        resume_from=ckpt,
        verbose=False,
    )
    assert res2["evaluator"].metadata["episodes_trained"] == 200
    first_20_avg = sum(res1["scores"][:20]) / 20.0
    assert res2["mean_score"] > first_20_avg
    assert res2["mean_score"] > 3500.0
    assert max(res1["max_score"], res2["max_score"]) > 3500

    # CLI flags --resume-from and --fresh parse cleanly.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.ntuple_td",
            "--episodes",
            "100",
            "--resume-from",
            str(ckpt),
            "--fresh",
        ],
    )
    nt_args = parse_ntuple_args()
    assert nt_args.resume_from == ckpt
    assert nt_args.fresh is True


def test_ntuple_corner_shaping_and_lookahead_corner_stability(monkeypatch) -> None:
    # 1. Potential-based any-corner shaping lifts self-play corner rate cleanly.
    res = train_ntuple_td(
        episodes=60,
        lr=0.1,
        gamma=0.99,
        lam=0.2,
        corner_shaping=25.0,
        seed=9,
        verbose=False,
    )
    assert res["corner_rate"] >= 45.0

    # 2. Lookahead in ntuple mode protects 4-corner anchoring even if inner-cell weights are noisy.
    Gym2048Env, PPO, evaluate_lookahead_branches, _ = _require_ppo_and_predict()
    from src.env_2048 import ACTION_DOWN

    ev = NTupleTDEvaluator()
    board = np.array(
        [
            [1024, 512, 256, 128],
            [0, 64, 32, 16],
            [64, 32, 16, 8],
            [0, 16, 8, 4],
        ],
        dtype=np.int64,
    )
    # Give ACTION_DOWN (which pulls 1024 out of (0,0) into (2,0)/non-corner) slightly higher noisy TD value.
    after_down, _ = Env2048._simulate_move(board, ACTION_DOWN)
    after_left, _ = Env2048._simulate_move(board, ACTION_LEFT)
    ev.update_afterstate(after_down, target=820.0, lr=1.0)
    ev.update_afterstate(after_left, target=800.0, lr=1.0)

    Gym2048Env, PPO, evaluate_lookahead_branches, select_lookahead_action = _require_ppo_and_predict()
    env = Gym2048Env(seed=0)
    model = PPO("MlpPolicy", env, verbose=0)
    env.env.board = board.copy()
    valid = env.env.get_valid_moves()
    obs = Gym2048Env._encode_observation(board, valid)
    mask = np.array([1 if a in valid else 0 for a in range(4)], dtype=np.int8)

    monkeypatch.setattr(
        "src.predict.get_action_probabilities",
        lambda _m, _o: np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32),
    )
    monkeypatch.setattr(
        "src.predict._get_batch_state_values",
        lambda _m, obs_l: [0.0] * len(obs_l),
    )

    chosen, _ = evaluate_lookahead_branches(
        model,
        env,
        obs,
        mask,
        depth=1,
        rollouts_per_branch=1,
        horizon=1,
        evaluator="ntuple",
        ntuple_evaluator=ev,
    )
    assert chosen in (ACTION_UP, ACTION_LEFT)
    assert chosen != ACTION_DOWN


def _require_c_backend() -> None:
    from src.ntuple_td import has_c_backend

    if not has_c_backend():
        pytest.skip(
            "Native C DLL backend (src/c_ntuple_td.dll) not built; "
            "run .\\scripts\\build_c_ntuple.ps1 to enable C-backend tests."
        )


def test_c_dll_parity_training_expectimax_and_python_fallback(
    monkeypatch, tmp_path: Path
) -> None:
    from src.fast_2048 import board_to_bitboard, step_bitboard, valid_moves_bitboard
    from src.ntuple_td import has_c_backend, step_bitboard_c_wrapper

    _require_c_backend()
    assert has_c_backend() is True

    # 1. Exact bitboard step & reward parity across 100 random boards and all 4 directions.
    rng = np.random.default_rng(123)
    for _ in range(100):
        exps = rng.integers(0, 12, size=(4, 4))
        board = np.where(exps > 0, np.left_shift(1, exps), 0).astype(np.int64)
        bb = board_to_bitboard(board)
        assert bb is not None
        for action in range(4):
            py_bb, py_rew = step_bitboard(bb, action)
            c_bb, c_rew = step_bitboard_c_wrapper(bb, action)
            assert c_bb == py_bb
            assert c_rew == py_rew

    # 2. Exact eval & normalized TD update parity between C DLL and pure Python.
    ev_c = NTupleTDEvaluator(use_c=True)
    ev_py = NTupleTDEvaluator(use_c=False)
    assert ev_c.using_c_backend is True
    assert ev_py.using_c_backend is False

    sparse = np.array(
        [[4, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        dtype=np.int64,
    )
    dense = np.array(
        [
            [2048, 1024, 512, 128],
            [64, 32, 16, 8],
            [4, 2, 2, 0],
            [2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    for b, tgt in ((sparse, 100.0), (dense, 4500.0)):
        td_c = ev_c.update_afterstate(b, target=tgt, lr=0.25)
        td_py = ev_py.update_afterstate(b, target=tgt, lr=0.25)
        assert td_c == pytest.approx(td_py, abs=1e-4)
        assert ev_c.evaluate_afterstate(b) == pytest.approx(
            ev_py.evaluate_afterstate(b), abs=1e-4
        )
        assert ev_c.evaluate_afterstate_bitboard(
            board_to_exponents_bitboard(b)
        ) == pytest.approx(
            ev_c._evaluate_afterstate_bitboard_py(board_to_exponents_bitboard(b)),
            abs=1e-4,
        )

    # 3. C batch trainer updates weights in-place, persists cleanly, and C Expectimax picks valid move.
    ckpt = tmp_path / "c_ntuple_test.npz"
    res = train_ntuple_td(
        episodes=120,
        lr=0.1,
        gamma=0.99,
        lam=0.2,
        seed=7,
        save_path=ckpt,
        verbose=False,
        use_c=True,
    )
    trained: NTupleTDEvaluator = res["evaluator"]
    assert res["episodes"] == 120
    assert trained.metadata["episodes_trained"] == 120
    assert trained.metadata["total_steps"] > 0
    assert any(np.count_nonzero(tbl) > 0 for tbl in trained.tables)
    assert ckpt.exists()

    reloaded = NTupleTDEvaluator.load(ckpt)
    dense_bb = board_to_exponents_bitboard(dense)
    assert reloaded.evaluate_afterstate_bitboard(dense_bb) == pytest.approx(
        trained.evaluate_afterstate_bitboard(dense_bb), abs=1e-5
    )

    best_act, best_val = reloaded.select_best_move_bitboard(dense_bb, depth=2, discount=0.99)
    assert best_act in valid_moves_bitboard(dense_bb)
    assert np.isfinite(best_val)

    # 4. Graceful fallback when C DLL is unavailable.
    monkeypatch.setattr("src.ntuple_td._C_LIB", None)
    assert has_c_backend() is False
    ev_fallback = NTupleTDEvaluator(use_c=True)
    assert ev_fallback.using_c_backend is False
    fb_res = train_ntuple_td(
        episodes=2, max_steps=10, evaluator=ev_fallback, verbose=False, use_c=True
    )
    assert fb_res["episodes"] == 2


def test_ntuple_resume_path_and_lr_decay_schedule(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    from src.ntuple_td import parse_args as parse_ntuple_args

    base_ckpt = tmp_path / "ntuple_base.npz"
    out_ckpt = tmp_path / "ntuple_resumed.npz"

    # 1. CLI parses --resume-path and --lr-end cleanly.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.ntuple_td",
            "--episodes",
            "800000",
            "--resume-path",
            str(base_ckpt),
            "--save-path",
            str(out_ckpt),
            "--lr",
            "0.05",
            "--lr-end",
            "0.005",
        ],
    )
    parsed = parse_ntuple_args()
    assert parsed.episodes == 800000
    assert parsed.resume_from == base_ckpt
    assert parsed.save_path == out_ckpt
    assert parsed.lr == pytest.approx(0.05)
    assert parsed.lr_end == pytest.approx(0.005)

    # 2. Train initial checkpoint, then resume into a new file with LR decay across chunks/episodes.
    from src.ntuple_td import has_c_backend

    first = train_ntuple_td(
        episodes=40,
        lr=0.1,
        seed=1,
        save_path=base_ckpt,
        verbose=False,
    )
    assert first["evaluator"].metadata["episodes_trained"] == 40
    if has_c_backend():
        assert first["lr_schedule"] == [pytest.approx(0.1)]
    else:
        assert len(first["lr_schedule"]) == 40
        assert all(val == pytest.approx(0.1) for val in first["lr_schedule"])

    # Probe weight snapshot before resume to verify weights are preserved & updated.
    before_eval = NTupleTDEvaluator.load(base_ckpt)
    before_nonzeros = sum(int(np.count_nonzero(t)) for t in before_eval.tables)
    assert before_nonzeros > 0

    resumed = train_ntuple_td(
        episodes=80,
        lr=0.05,
        lr_end=0.005,
        seed=2,
        resume_path=base_ckpt,
        save_path=out_ckpt,
        chunk_size=20,
        verbose=True,
    )
    out_text = capsys.readouterr().out
    assert f"Resuming N-tuple TD training from {base_ckpt}" in out_text
    if has_c_backend():
        assert "lr=0.0500" in out_text
    assert "lr=0.0050" in out_text

    sched = resumed["lr_schedule"]
    expected_sched_len = 4 if has_c_backend() else 80
    assert len(sched) == expected_sched_len
    assert sched[0] == pytest.approx(0.05)
    assert sched[-1] == pytest.approx(0.005)
    assert all(sched[i] > sched[i + 1] for i in range(len(sched) - 1))

    reloaded = NTupleTDEvaluator.load(out_ckpt)
    assert reloaded.metadata["episodes_trained"] == 120
    after_nonzeros = sum(int(np.count_nonzero(t)) for t in reloaded.tables)
    assert after_nonzeros >= before_nonzeros


def test_ntuple_c_expectimax_depth3_depth4_excluded_and_direct_routing() -> None:
    import time

    from src.fast_2048 import valid_moves_bitboard

    _require_c_backend()
    ev = NTupleTDEvaluator(use_c=True)
    assert ev.using_c_backend is True

    # Tight endgame board with 4 empty cells.
    tight = np.array(
        [
            [4096, 2048, 1024, 512],
            [256, 128, 64, 32],
            [16, 8, 4, 0],
            [2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    bb = board_to_exponents_bitboard(tight)
    valid = valid_moves_bitboard(bb)
    assert len(valid) >= 2

    # Train weights slightly on one afterstate so values are non-trivial.
    after_right, _ = Env2048._simulate_move(tight, ACTION_RIGHT)
    ev.update_afterstate(after_right, target=2000.0, lr=1.0)

    # Both depth=3 and depth=4 return valid moves quickly without needing PPO model.
    for depth in (3, 4):
        t0 = time.perf_counter()
        act, score = ev.select_best_move_bitboard(bb, depth=depth, discount=0.99)
        elapsed = time.perf_counter() - t0
        assert act in valid
        assert np.isfinite(score)
        assert elapsed < 1.0

        # Direct routing via choose_best_valid_action works with model=None and respects excluded_actions.
        diag: dict[str, object] = {}
        routed = choose_best_valid_action(
            None,
            tight,
            lookahead_depth=depth,
            evaluator="ntuple",
            ntuple_evaluator=ev,
            diagnostics_out=diag,
        )
        assert routed == act
        assert diag["evaluator"] == "ntuple"
        assert diag["effective_depth"] == depth

        alt = choose_best_valid_action(
            None,
            tight,
            lookahead_depth=depth,
            evaluator="ntuple",
            ntuple_evaluator=ev,
            excluded_actions={act},
        )
        assert alt in valid
        assert alt != act


def test_ntuple_deshape_inference_and_adaptive_depth5() -> None:
    import time

    from src.env_2048 import ACTION_DOWN
    from src.fast_2048 import valid_moves_bitboard

    _require_c_backend()
    # 1. De-shaping (+phi) recovers corner preference when V_shaped = V_true - phi.
    ev = NTupleTDEvaluator(use_c=True)
    board = np.array(
        [
            [2048, 1024, 512, 256],
            [0, 128, 64, 32],
            [64, 32, 16, 8],
            [0, 16, 8, 4],
        ],
        dtype=np.int64,
    )
    after_down, _ = Env2048._simulate_move(board, ACTION_DOWN)  # pulls 2048 out of (0,0)
    after_left, _ = Env2048._simulate_move(board, ACTION_LEFT)  # keeps 2048 in (0,0)
    # Give non-corner after_down higher raw V_shaped by +200 (as produced by V_true - phi).
    ev.update_afterstate(after_down, target=1200.0, lr=1.0)
    ev.update_afterstate(after_left, target=1000.0, lr=1.0)

    bb = board_to_exponents_bitboard(board)
    act_raw, _ = ev.select_best_move_bitboard(
        bb, depth=1, discount=0.99, deshape=False, endgame_depth5=False
    )
    act_deshaped, _ = ev.select_best_move_bitboard(
        bb, depth=1, discount=0.99, deshape=True, corner_shaping=25.0, endgame_depth5=False
    )
    assert act_raw == ACTION_DOWN
    assert act_deshaped != ACTION_DOWN

    # 2. Crowded 2048+ board with adaptive depth=5 runs fast and returns a valid move.
    crowded = np.array(
        [
            [4096, 2048, 1024, 512],
            [256, 128, 64, 32],
            [16, 8, 4, 2],
            [2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    crowded_bb = board_to_exponents_bitboard(crowded)
    valid = valid_moves_bitboard(crowded_bb)
    t0 = time.perf_counter()
    act_d5, score_d5 = ev.select_best_move_bitboard(
        crowded_bb,
        depth=4,
        discount=0.99,
        deshape=True,
        corner_shaping=25.0,
        endgame_depth5=True,
    )
    elapsed = time.perf_counter() - t0
    assert act_d5 in valid
    assert np.isfinite(score_d5)
    assert elapsed < 1.0


def test_6tuple_layout_symmetry_c_parity_save_load_and_mismatch_errors(
    tmp_path: Path,
) -> None:
    from src.fast_2048 import valid_moves_bitboard
    from src.ntuple_td import SIX_TUPLE_TEMPLATES

    _require_c_backend()
    # 1. Exact 4x6-tuple geometry & 256 MB RAM sizing.
    ev6 = NTupleTDEvaluator(layout="6tuple", use_c=True)
    assert ev6.layout_name == "6tuple"
    assert ev6.tuples == SIX_TUPLE_TEMPLATES
    assert all(len(t) == 6 for t in ev6.tuples)
    assert ev6.memory_bytes == 4 * (16**6) * 4  # 256 MB exact
    assert ev6.using_c_backend is True

    # 2. Exact C vs Python parity and 8-fold D4 dihedral invariance on 6-tuples.
    board = np.array(
        [
            [8192, 4096, 2048, 512],
            [256, 128, 64, 32],
            [16, 8, 4, 2],
            [2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    bb = board_to_exponents_bitboard(board)
    td = ev6.update_afterstate(board, target=2400.0, lr=0.25)
    assert td == pytest.approx(2400.0, abs=1e-3)
    c_val = ev6.evaluate_afterstate_bitboard(bb)
    py_val = ev6._evaluate_afterstate_bitboard_py(bb)
    assert c_val == pytest.approx(600.0, abs=1e-2)
    assert c_val == pytest.approx(py_val, abs=1e-4)
    for sym in _all_8_symmetries(board):
        assert ev6.evaluate_afterstate(sym) == pytest.approx(c_val, abs=1e-4)

    # 3. C batch trainer + de-shaped depth=4/5 Expectimax work cleanly on 6-tuples.
    ckpt6 = tmp_path / "ntuple_6tuple_test.npz"
    res = train_ntuple_td(
        episodes=10,
        max_steps=40,
        lr=0.1,
        corner_shaping=25.0,
        seed=5,
        layout="6tuple",
        save_path=ckpt6,
        verbose=False,
        use_c=True,
    )
    assert res["evaluator"].layout_name == "6tuple"
    assert ckpt6.exists()
    meta = json.loads(ckpt6.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["version"] == 2
    assert meta["layout"] == "6tuple"
    assert meta["corner_shaping"] == pytest.approx(25.0)

    reloaded = NTupleTDEvaluator.load(ckpt6, expected_layout="6tuple")
    assert reloaded.layout_name == "6tuple"
    assert reloaded.evaluate_afterstate_bitboard(bb) == pytest.approx(
        res["evaluator"].evaluate_afterstate_bitboard(bb), abs=1e-5
    )

    act, score = reloaded.select_best_move_bitboard(
        bb, depth=4, discount=0.99, deshape=True, endgame_depth5=True
    )
    assert act in valid_moves_bitboard(bb)
    assert np.isfinite(score)

    # 4. Layout mismatch raises a clean ValueError instead of silent corruption.
    with pytest.raises(ValueError, match="does not match expected layout"):
        NTupleTDEvaluator.load(ckpt6, expected_layout="compact")

    # 5. Legacy v1 compact checkpoint (models/ntuple_td_c1m.npz if present) still loads cleanly.
    legacy = Path("models/ntuple_td_c1m.npz")
    if legacy.exists():
        legacy_ev = NTupleTDEvaluator.load(legacy)
        assert legacy_ev.layout_name == "compact"
        assert legacy_ev.default_deshape_weight == pytest.approx(25.0)


def test_6tuple_backoff_residual_fallback_c_parity_and_undiscounted_td(
    tmp_path: Path,
) -> None:
    from src.fast_2048 import valid_moves_bitboard

    _require_c_backend()
    ev_c = NTupleTDEvaluator(layout="6tuple_backoff", use_c=True)
    ev_py = NTupleTDEvaluator(layout="6tuple_backoff", use_c=False)
    assert ev_c.layout_name == "6tuple_backoff"
    assert ev_c.backoff_split == 4
    assert len(ev_c.tables) == 8
    assert ev_c.memory_bytes == (4 * (16**4) + 4 * (16**6)) * 4

    seen_board = np.array(
        [
            [8192, 4096, 2048, 512],
            [256, 128, 64, 32],
            [16, 8, 4, 2],
            [2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    # Flip (1,2) / (2,2) so 6-tuple cells see novel combinations while dense row-0/2x2/L 4-tuples match.
    unseen_6tuple_board = np.array(
        [
            [8192, 4096, 2048, 512],
            [256, 128, 16, 8],
            [4, 2, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )

    td_c = ev_c.update_afterstate(seen_board, target=2000.0, lr=1.0)
    td_py = ev_py.update_afterstate(seen_board, target=2000.0, lr=1.0)
    assert td_c == pytest.approx(2000.0, abs=1e-3)
    assert td_py == pytest.approx(2000.0, abs=1e-3)
    assert ev_c.evaluate_afterstate(seen_board) == pytest.approx(2000.0, abs=1e-2)
    assert ev_c.evaluate_afterstate(seen_board) == pytest.approx(
        ev_py.evaluate_afterstate(seen_board), abs=1e-3
    )

    # Unseen 6-tuple board retains substantial coarse 4-tuple backoff estimate (far above 0).
    unseen_val_c = ev_c.evaluate_afterstate(unseen_6tuple_board)
    unseen_val_py = ev_py.evaluate_afterstate(unseen_6tuple_board)
    assert unseen_val_c > 100.0
    assert unseen_val_c == pytest.approx(unseen_val_py, abs=1e-3)
    for sym in _all_8_symmetries(unseen_6tuple_board):
        assert ev_c.evaluate_afterstate(sym) == pytest.approx(unseen_val_c, abs=1e-4)

    # Undiscounted TD(0) with corner_shaping=0.0 trains, saves metadata, reloads, and selects valid move.
    ckpt_b = tmp_path / "ntuple_6t_backoff_g1.npz"
    res = train_ntuple_td(
        episodes=15,
        max_steps=40,
        lr=0.1,
        gamma=1.0,
        lam=0.0,
        corner_shaping=0.0,
        seed=9,
        layout="6tuple_backoff",
        save_path=ckpt_b,
        verbose=False,
        use_c=True,
    )
    meta = json.loads(ckpt_b.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["layout"] == "6tuple_backoff"
    assert meta["backoff_split"] == 4
    assert meta["gamma"] == pytest.approx(1.0)
    assert meta["corner_shaping"] == pytest.approx(0.0)

    reloaded = NTupleTDEvaluator.load(ckpt_b, expected_layout="6tuple_backoff")
    assert reloaded.backoff_split == 4
    assert reloaded.default_deshape_weight == pytest.approx(0.0)

    bb = board_to_exponents_bitboard(seen_board)
    act, score = reloaded.select_best_move_bitboard(
        bb, depth=4, endgame_depth5=True
    )
    assert act in valid_moves_bitboard(bb)
    assert np.isfinite(score)


def test_ntuple_endgame_16384_cli_and_latency_on_8192_4096(monkeypatch) -> None:
    import time

    from src.fast_2048 import valid_moves_bitboard

    monkeypatch.setattr(sys, "argv", ["src.live_ui_agent", "--mode", "fast"])
    assert parse_args().ntuple_endgame_16384 is False

    monkeypatch.setattr(
        sys, "argv", ["src.live_ui_agent", "--mode", "fast", "--ntuple-endgame-16384"]
    )
    assert parse_args().ntuple_endgame_16384 is True

    _require_c_backend()
    ev = NTupleTDEvaluator(layout="6tuple_backoff", use_c=True)
    # Tight 8192 + 4096 board with 3 empty cells -> triggers depth=6 when endgame_16384=True.
    board_8192_4096 = np.array(
        [
            [8192, 4096, 2048, 1024],
            [512, 256, 128, 64],
            [32, 16, 8, 4],
            [2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    ev.update_afterstate(board_8192_4096, target=160000.0, lr=0.5)
    bb = board_to_exponents_bitboard(board_8192_4096)
    valid = valid_moves_bitboard(bb)

    t0 = time.perf_counter()
    act, score = ev.select_best_move_bitboard(
        bb,
        depth=4,
        discount=1.0,
        endgame_depth5=True,
        endgame_16384=True,
    )
    elapsed = time.perf_counter() - t0
    assert act in valid
    assert np.isfinite(score)
    assert elapsed < 1.0

    routed = choose_best_valid_action(
        None,
        board_8192_4096,
        lookahead_depth=4,
        evaluator="ntuple",
        ntuple_evaluator=ev,
        ntuple_endgame_16384=True,
    )
    assert routed == act


def test_benchmark_ntuple_summarize_and_run_smoke(tmp_path: Path) -> None:
    from scripts.benchmark_ntuple import run_benchmark, summarize_benchmark_results

    weights_path = tmp_path / "bench_ntuple.npz"
    NTupleTDEvaluator().save(weights_path)
    out_json = tmp_path / "benchmark_summary.json"

    # 1. Exact reach-rate calculation across 2048..32768.
    sample_summary = summarize_benchmark_results(
        [
            {"score": 10000, "max_tile": 2048, "steps": 500},
            {"score": 30000, "max_tile": 4096, "steps": 1500},
            {"score": 170000, "max_tile": 8192, "steps": 7000},
            {"score": 360000, "max_tile": 16384, "steps": 13000},
        ],
        wall_elapsed_s=20.0,
        weights_path=weights_path,
        lookahead_depth=4,
        ntuple_endgame_16384=True,
        adaptive_depth=True,
        seed=100,
    )
    assert sample_summary["games"] == 4
    assert sample_summary["avg_score"] == 142500.0
    assert sample_summary["median_score"] == 100000.0
    assert sample_summary["max_score"] == 360000
    assert sample_summary["moves_per_sec"] == 1100.0
    assert sample_summary["reach_rates"]["2048"] == {"count": 4, "pct": 100.0}
    assert sample_summary["reach_rates"]["4096"] == {"count": 3, "pct": 75.0}
    assert sample_summary["reach_rates"]["8192"] == {"count": 2, "pct": 50.0}
    assert sample_summary["reach_rates"]["16384"] == {"count": 1, "pct": 25.0}
    assert sample_summary["reach_rates"]["32768"] == {"count": 0, "pct": 0.0}

    # 2. Smoke run writes benchmark_summary.json end-to-end without touching bests/.
    smoke = run_benchmark(
        games=2,
        seed=7,
        ntuple_weights=weights_path,
        lookahead_depth=1,
        ntuple_endgame_16384=True,
        adaptive_depth=True,
        output_path=out_json,
        max_steps=3,
    )
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["games"] == 2
    assert loaded["total_steps"] == smoke["total_steps"]
    assert loaded["conv_8k_to_16k"] == 0.0
    assert set(loaded["reach_rates"]) == {"2048", "4096", "8192", "16384", "32768"}


def test_benchmark_conv_8k_to_16k_and_save_8k_4k_states(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    from scripts.benchmark_ntuple import (
        parse_args as bench_parse_args,
        print_benchmark_summary,
        run_benchmark,
        summarize_benchmark_results,
    )

    weights_path = tmp_path / "bench_ntuple.npz"
    NTupleTDEvaluator().save(weights_path)
    out_json = tmp_path / "bench_conv.json"
    out_npy = tmp_path / "captured_8k_4k.npy"

    # 1. Zero-denominator and non-zero conditional conversion reporting.
    zero_summary = summarize_benchmark_results(
        [{"score": 5000, "max_tile": 4096, "steps": 250}],
        wall_elapsed_s=1.0,
        weights_path=weights_path,
        lookahead_depth=4,
        ntuple_endgame_16384=True,
        adaptive_depth=True,
        seed=100,
    )
    assert zero_summary["conv_8k_to_16k"] == 0.0

    nonzero_summary = summarize_benchmark_results(
        [
            {"score": 170000, "max_tile": 8192, "steps": 7000},
            {"score": 280000, "max_tile": 16384, "steps": 10000},
        ],
        wall_elapsed_s=10.0,
        weights_path=weights_path,
        lookahead_depth=4,
        ntuple_endgame_16384=True,
        adaptive_depth=True,
        seed=100,
    )
    assert nonzero_summary["conv_8k_to_16k"] == pytest.approx(0.5)
    print_benchmark_summary(nonzero_summary)
    console_out = capsys.readouterr().out
    assert "Conv 8k->16k  : 1/2 (50.00% | conv_8k_to_16k=0.5000)" in console_out

    # 2. CLI parsing for --save-8k-4k-states.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts/benchmark_ntuple.py",
            "--save-8k-4k-states",
            str(out_npy),
            "--max-saved-states",
            "2",
        ],
    )
    parsed = bench_parse_args()
    assert parsed.save_8k_4k_states == out_npy
    assert parsed.max_saved_states == 2

    # 3. Capture deduplicates 8192+4096 uint64 states, ignores <4096 2nd-max, and respects cap.
    b_8k_2k = np.array(
        [[8192, 2048, 64, 0], [16, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64
    )
    b_8k_4k_a = np.array(
        [[8192, 4096, 64, 0], [16, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64
    )
    b_8k_4k_b = np.array(
        [[8192, 4096, 128, 0], [16, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64
    )
    b_8k_4k_c = np.array(
        [[8192, 4096, 256, 0], [16, 4, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64
    )
    seq = [b_8k_2k, b_8k_4k_a, b_8k_4k_a, b_8k_4k_b, b_8k_4k_c]
    step_idx = {"i": 0}

    def fake_reset(self, seed=None):
        step_idx["i"] = 0
        self.board = b_8k_2k.copy()
        self.score = 0
        return self.board.copy()

    def fake_step(self, action):
        pos = min(step_idx["i"], len(seq) - 1)
        step_idx["i"] += 1
        self.board = seq[pos].copy()
        self.score += 100
        return self.board.copy(), 100, False, {"moved": True}

    monkeypatch.setattr(Env2048, "reset", fake_reset)
    monkeypatch.setattr(Env2048, "step", fake_step)
    monkeypatch.setattr(Env2048, "is_game_over", lambda self: False)
    monkeypatch.setattr("scripts.benchmark_ntuple.choose_best_valid_action", lambda *a, **kw: 0)

    res = run_benchmark(
        games=1,
        seed=1,
        ntuple_weights=weights_path,
        lookahead_depth=1,
        output_path=out_json,
        max_steps=len(seq),
        save_8k_4k_states=out_npy,
        max_saved_states=2,
    )
    assert out_npy.exists()
    arr = np.load(out_npy, allow_pickle=False)
    assert arr.dtype == np.uint64
    assert list(arr) == [
        board_to_exponents_bitboard(b_8k_4k_a),
        board_to_exponents_bitboard(b_8k_4k_b),
    ]
    assert res["saved_8k_4k_states"] == {"path": str(out_npy), "count": 2, "cap": 2}


def test_linked_endgame_metadata_routing_and_roundtrip(tmp_path: Path) -> None:
    base_path = tmp_path / "base.npz"
    endgame_path = tmp_path / "endgame_8k.npz"

    # Single-stage checkpoint remains backward compatible with no linked endgame stage.
    base = NTupleTDEvaluator(layout="compact", use_c=True)
    assert base.has_endgame_stage is False
    base.save(base_path)
    single_loaded = NTupleTDEvaluator.load(base_path)
    assert single_loaded.has_endgame_stage is False
    assert single_loaded.endgame_evaluator is None

    # Prepare distinct values on <8192 vs >=8192 boards between base and endgame stages.
    board_4096 = np.array(
        [[4096, 512, 128, 32], [256, 64, 16, 8], [4, 2, 0, 0], [0, 0, 0, 0]],
        dtype=np.int64,
    )
    board_8192 = np.array(
        [[8192, 4096, 512, 128], [256, 64, 16, 8], [4, 2, 0, 0], [0, 0, 0, 0]],
        dtype=np.int64,
    )
    bb_4096 = board_to_exponents_bitboard(board_4096)
    bb_8192 = board_to_exponents_bitboard(board_8192)

    base.update_afterstate_bitboard(bb_4096, target=12000.0, lr=1.0)
    base.update_afterstate_bitboard(bb_8192, target=5000.0, lr=1.0)

    endgame = NTupleTDEvaluator(layout="compact", use_c=True)
    endgame.update_afterstate_bitboard(bb_8192, target=90000.0, lr=1.0)
    endgame.save(endgame_path)

    base.metadata["endgame_weights"] = endgame_path.name
    base.metadata["endgame_min_tile"] = 8192
    base.save(base_path)

    linked = NTupleTDEvaluator.load(base_path)
    assert linked.has_endgame_stage is True
    assert linked.endgame_evaluator is not None
    assert linked.metadata["endgame_weights"] == endgame_path.name
    assert linked.metadata["endgame_min_tile"] == 8192

    # <8192 routes to base; >=8192 routes to linked endgame evaluator.
    assert linked.evaluate_afterstate_bitboard(bb_4096) == pytest.approx(
        base.evaluate_afterstate_bitboard(bb_4096)
    )
    assert linked.evaluate_afterstate_bitboard(bb_8192) == pytest.approx(
        endgame.evaluate_afterstate_bitboard(bb_8192)
    )

    # Routing also applies to Expectimax move selection at >= 8192.
    act_linked, val_linked = linked.select_best_move_bitboard(bb_8192, depth=2, deshape=False)
    act_end, val_end = endgame.select_best_move_bitboard(bb_8192, depth=2, deshape=False)
    assert act_linked == act_end
    assert val_linked == pytest.approx(val_end)


def test_train_ntuple_td_with_initial_states_npy(tmp_path: Path) -> None:
    board_8k4k = np.array(
        [[8192, 4096, 512, 128], [256, 64, 16, 8], [4, 2, 0, 0], [0, 0, 0, 0]],
        dtype=np.int64,
    )
    init_path = tmp_path / "endgame_states.npy"
    np.save(init_path, np.array([board_to_exponents_bitboard(board_8k4k)], dtype=np.uint64))

    ckpt = tmp_path / "ft_ckpt.npz"
    summary = train_ntuple_td(
        episodes=5,
        max_steps=10,
        lr=0.001,
        lr_end=0.0005,
        gamma=1.0,
        lam=0.0,
        epsilon_start=0.001,
        epsilon_end=0.0,
        corner_shaping=0.0,
        seed=11,
        layout="compact",
        save_path=ckpt,
        initial_states=init_path,
        verbose=False,
    )
    assert summary["episodes"] == 5
    assert summary["best_max_tile"] >= 8192
    meta = json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["initial_states"] == str(init_path)
    assert meta["initial_states_count"] == 1
    assert meta["training_history"][-1]["episodes_added"] == 5


def test_train_ntuple_td_with_target_depth_2(tmp_path: Path) -> None:
    ckpt = tmp_path / "td_d2.npz"
    summary = train_ntuple_td(
        episodes=4,
        max_steps=15,
        lr=0.01,
        lr_end=0.005,
        gamma=1.0,
        lam=0.0,
        epsilon_start=0.0,
        epsilon_end=0.0,
        corner_shaping=0.0,
        seed=13,
        layout="compact",
        save_path=ckpt,
        target_depth=2,
        verbose=False,
    )
    assert summary["episodes"] == 4
    meta = json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["target_depth"] == 2
    assert meta["training_history"][-1]["target_depth"] == 2


def test_multistage_three_stage_routing_and_roundtrip(tmp_path: Path) -> None:
    base_path = tmp_path / "base_lt4k.npz"
    mid_path = tmp_path / "stage_4k.npz"
    high_path = tmp_path / "stage_8k.npz"

    board_2k = np.array(
        [[2048, 512, 128, 32], [256, 64, 16, 8], [4, 2, 0, 0], [0, 0, 0, 0]],
        dtype=np.int64,
    )
    board_4k = np.array(
        [[4096, 512, 128, 32], [256, 64, 16, 8], [4, 2, 0, 0], [0, 0, 0, 0]],
        dtype=np.int64,
    )
    board_8k = np.array(
        [[8192, 4096, 512, 128], [256, 64, 16, 8], [4, 2, 0, 0], [0, 0, 0, 0]],
        dtype=np.int64,
    )
    bb_2k = board_to_exponents_bitboard(board_2k)
    bb_4k = board_to_exponents_bitboard(board_4k)
    bb_8k = board_to_exponents_bitboard(board_8k)

    base = NTupleTDEvaluator(layout="compact", use_c=True)
    stage_4k = NTupleTDEvaluator(layout="compact", use_c=True)
    stage_8k = NTupleTDEvaluator(layout="compact", use_c=True)

    base.update_afterstate_bitboard(bb_2k, target=11111.0, lr=1.0)
    base.update_afterstate_bitboard(bb_4k, target=1000.0, lr=1.0)
    base.update_afterstate_bitboard(bb_8k, target=1000.0, lr=1.0)

    stage_4k.update_afterstate_bitboard(bb_4k, target=44444.0, lr=1.0)
    stage_8k.update_afterstate_bitboard(bb_8k, target=88888.0, lr=1.0)

    stage_4k.save(mid_path)
    stage_8k.save(high_path)

    # Deliberately supply stages unsorted to verify descending min_tile sorting.
    base.metadata["stages"] = [
        {"min_tile": 4096, "weights": mid_path.name},
        {"min_tile": 8192, "weights": high_path.name},
    ]
    base.save(base_path)

    loaded = NTupleTDEvaluator.load(base_path)
    assert loaded.has_endgame_stage is True
    assert [t for t, _ in loaded.stage_evaluators] == [8192, 4096]

    assert loaded.evaluate_afterstate_bitboard(bb_2k) == pytest.approx(
        base.evaluate_afterstate_bitboard(bb_2k)
    )
    assert loaded.evaluate_afterstate_bitboard(bb_4k) == pytest.approx(
        stage_4k.evaluate_afterstate_bitboard(bb_4k)
    )
    assert loaded.evaluate_afterstate_bitboard(bb_8k) == pytest.approx(
        stage_8k.evaluate_afterstate_bitboard(bb_8k)
    )

    act_4k, val_4k = loaded.select_best_move_bitboard(bb_4k, depth=2, deshape=False)
    exp_act_4k, exp_val_4k = stage_4k.select_best_move_bitboard(bb_4k, depth=2, deshape=False)
    assert (act_4k, val_4k) == (exp_act_4k, pytest.approx(exp_val_4k))

    act_8k, val_8k = loaded.select_best_move_bitboard(bb_8k, depth=2, deshape=False)
    exp_act_8k, exp_val_8k = stage_8k.select_best_move_bitboard(bb_8k, depth=2, deshape=False)
    assert (act_8k, val_8k) == (exp_act_8k, pytest.approx(exp_val_8k))


def test_c_multistage_leaf_boundary_routing_and_tt_invalidation() -> None:
    """Expectimax in C routes child leaves across <4096 / 4096 / 8192 boundaries and invalidates TT."""
    # Action 1 (DOWN) slides cols 1..3 keeping max=2048 with room for ply 2/3 without merging max;
    # Actions 2/3 (LEFT/RIGHT) merge 2048+2048 -> 4096 on ply 1.
    boundary_2k = np.array(
        [
            [2048, 2048, 1024, 512],
            [256, 128, 64, 32],
            [16, 8, 4, 0],
            [2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    bb_2k = board_to_exponents_bitboard(boundary_2k)

    # Action 1 (DOWN) keeps max=4096; Actions 2/3 (LEFT/RIGHT) merge 4096+4096 -> 8192 on ply 1.
    boundary_4k = np.array(
        [
            [4096, 4096, 1024, 512],
            [256, 128, 64, 32],
            [16, 8, 4, 0],
            [2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    bb_4k = board_to_exponents_bitboard(boundary_4k)

    base = NTupleTDEvaluator(layout="compact", use_c=True)
    stage_4k = NTupleTDEvaluator(layout="compact", use_c=True)
    stage_8k = NTupleTDEvaluator(layout="compact", use_c=True)

    for tbl in base.tables:
        tbl.fill(1000.0)
    for tbl in stage_4k.tables:
        tbl.fill(-100000.0)
    for tbl in stage_8k.tables:
        tbl.fill(-200000.0)

    staged = NTupleTDEvaluator(
        layout="compact",
        weights=base.tables,
        use_c=True,
        stage_evaluators=[(4096, stage_4k), (8192, stage_8k)],
    )
    assert staged._c_stages_arr is not None
    assert staged._c_stage_count == 3

    # Root is 2048 (<4096): merging to 4096 enters stage_4k (-100k), so C avoids merge and picks DOWN (1).
    act_c, val_c = staged.select_best_move_bitboard(bb_2k, depth=3, discount=1.0, deshape=False)
    assert act_c == 1
    assert val_c >= 1000.0

    # Root is 4096: merging to 8192 enters stage_8k (-200k), so C keeps max=4096 via DOWN (1).
    act_4k, val_4k = staged.select_best_move_bitboard(bb_4k, depth=3, discount=1.0, deshape=False)
    assert act_4k == 1
    assert -100000.0 <= val_4k < -90000.0

    # Changing stage_8k weights between consecutive C calls must not serve stale TT entries.
    for tbl in stage_8k.tables:
        tbl.fill(250000.0)
    act_4k_after, val_4k_after = staged.select_best_move_bitboard(
        bb_4k, depth=3, discount=1.0, deshape=False
    )
    assert act_4k_after in (2, 3)
    assert val_4k_after > 200000.0

    # Omitting staged C descriptors preserves legacy root-level Python routing (picks merge on base).
    staged._c_stages_arr = None
    act_fallback, val_fallback = staged.select_best_move_bitboard(
        bb_2k, depth=2, discount=1.0, deshape=False
    )
    assert act_fallback in (2, 3)
    assert val_fallback >= 5096.0


def test_c_multistage_exact_equivalence_when_all_stages_share_tables() -> None:
    """When all stages point to identical tables, staged C matches single-stage C exactly."""
    boards = [
        np.array([[2048, 2048, 512, 128], [256, 64, 32, 16], [8, 4, 2, 0], [0, 0, 0, 0]], dtype=np.int64),
        np.array([[4096, 4096, 512, 128], [256, 64, 32, 16], [8, 4, 2, 0], [0, 0, 0, 0]], dtype=np.int64),
        np.array([[8192, 4096, 512, 128], [256, 64, 32, 16], [8, 4, 2, 0], [0, 0, 0, 0]], dtype=np.int64),
    ]
    bbs = [board_to_exponents_bitboard(b) for b in boards]

    # Always verify on a non-zero 6tuple_backoff evaluator.
    synth = NTupleTDEvaluator(layout="6tuple_backoff", use_c=True)
    rng = np.random.default_rng(7)
    for tbl in synth.tables[: synth.backoff_split]:
        tbl[:] = rng.normal(loc=5000.0, scale=250.0, size=tbl.shape).astype(np.float32)
    for tbl in synth.tables[synth.backoff_split :]:
        tbl[:] = rng.normal(loc=0.0, scale=50.0, size=tbl.shape).astype(np.float32)

    synth_staged = NTupleTDEvaluator(
        layout="6tuple_backoff",
        weights=synth.tables,
        metadata={"gamma": 1.0, "corner_shaping": 0.0},
        use_c=True,
        stage_evaluators=[(4096, synth), (8192, synth)],
    )
    for bb in bbs:
        a1, v1 = synth.select_best_move_bitboard(
            bb, depth=4, discount=1.0, deshape=False, endgame_depth5=True, endgame_16384=True
        )
        a2, v2 = synth_staged.select_best_move_bitboard(
            bb, depth=4, discount=1.0, deshape=False, endgame_depth5=True, endgame_16384=True
        )
        assert a2 == a1
        assert v2 == pytest.approx(v1, rel=0.0, abs=1e-9)

    # Also verify exact equivalence with the real 2m5 checkpoint when present locally.
    m25_path = Path(__file__).resolve().parent.parent / "models" / "ntuple_td_6t_backoff_g1_2m5.npz"
    if m25_path.exists():
        m25 = NTupleTDEvaluator.load(m25_path, use_c=True)
        m25_staged = NTupleTDEvaluator(
            tuples=m25.tuples,
            max_exp=m25.max_exp,
            backoff_split=m25.backoff_split,
            weights=m25.tables,
            metadata=dict(m25.metadata),
            use_c=True,
            stage_evaluators=[(4096, m25), (8192, m25)],
        )
        for bb in bbs:
            a1, v1 = m25.select_best_move_bitboard(
                bb, depth=4, discount=1.0, deshape=False, endgame_depth5=True, endgame_16384=True
            )
            a2, v2 = m25_staged.select_best_move_bitboard(
                bb, depth=4, discount=1.0, deshape=False, endgame_depth5=True, endgame_16384=True
            )
            assert a2 == a1
            assert v2 == pytest.approx(v1, rel=0.0, abs=1e-9)


def test_mixed_replay_ratio_training(tmp_path: Path) -> None:
    board_8k4k = np.array(
        [[8192, 4096, 512, 128], [256, 64, 16, 8], [4, 2, 0, 0], [0, 0, 0, 0]],
        dtype=np.int64,
    )
    init_path = tmp_path / "replay_states.npy"
    np.save(init_path, np.array([board_to_exponents_bitboard(board_8k4k)], dtype=np.uint64))

    ckpt = tmp_path / "mixed_replay.npz"
    summary = train_ntuple_td(
        episodes=10,
        max_steps=8,
        lr=0.005,
        lr_end=0.002,
        gamma=1.0,
        lam=0.0,
        epsilon_start=0.001,
        epsilon_end=0.0,
        corner_shaping=0.0,
        seed=5,
        layout="compact",
        save_path=ckpt,
        initial_states=init_path,
        replay_ratio=0.2,
        verbose=False,
    )
    assert summary["episodes"] == 10
    meta = json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["replay_ratio"] == pytest.approx(0.2)
    assert meta["initial_states_count"] == 1


def test_c_budgeted_id_fallback_when_no_budget() -> None:
    """When time_budget_ms<=0 and node_budget<=0, budgeted C entry matches fixed-depth exactly."""
    import ctypes
    from src.ntuple_td import _C_LIB

    assert _C_LIB is not None and hasattr(_C_LIB, "expectimax_best_move_staged_budget_c")

    base = NTupleTDEvaluator(layout="6tuple_backoff", use_c=True)
    stage_4k = NTupleTDEvaluator(layout="6tuple_backoff", use_c=True)
    stage_8k = NTupleTDEvaluator(layout="6tuple_backoff", use_c=True)
    rng = np.random.default_rng(19)
    for ev_s, base_val in ((base, 4000.0), (stage_4k, 6000.0), (stage_8k, 8000.0)):
        for tbl in ev_s.tables[: ev_s.backoff_split]:
            tbl[:] = rng.normal(loc=base_val, scale=150.0, size=tbl.shape).astype(np.float32)
        for tbl in ev_s.tables[ev_s.backoff_split :]:
            tbl[:] = rng.normal(loc=0.0, scale=25.0, size=tbl.shape).astype(np.float32)

    staged = NTupleTDEvaluator(
        layout="6tuple_backoff",
        weights=base.tables,
        metadata={"gamma": 1.0, "corner_shaping": 0.0},
        use_c=True,
        stage_evaluators=[(4096, stage_4k), (8192, stage_8k)],
    )
    boards = [
        np.array([[2048, 2048, 512, 128], [256, 64, 32, 16], [8, 4, 0, 0], [0, 0, 0, 0]], dtype=np.int64),
        np.array([[8192, 4096, 512, 128], [256, 64, 32, 16], [8, 4, 2, 0], [0, 0, 0, 0]], dtype=np.int64),
    ]
    for b in boards:
        bb = board_to_exponents_bitboard(b)
        act_fixed, val_fixed = staged.select_best_move_bitboard(
            bb, depth=4, discount=1.0, deshape=False, endgame_depth5=True, endgame_16384=True
        )
        act_zero_b, val_zero_b = staged.select_best_move_bitboard(
            bb,
            depth=4,
            discount=1.0,
            deshape=False,
            endgame_depth5=True,
            endgame_16384=True,
            time_budget_ms=0.0,
            node_budget=0,
        )
        assert (act_zero_b, val_zero_b) == (act_fixed, pytest.approx(val_fixed, rel=0.0, abs=1e-12))

        c_score = ctypes.c_double(0.0)
        c_depth = ctypes.c_int(0)
        c_act = int(
            _C_LIB.expectimax_best_move_staged_budget_c(
                ctypes.c_uint64(bb),
                4,
                1.0,
                0,
                0.0,
                1,
                1,
                staged._c_stage_count,
                staged._c_stages_arr,
                0.0,
                0,
                ctypes.byref(c_score),
                ctypes.byref(c_depth),
            )
        )
        assert c_act == act_fixed
        assert float(c_score.value) == pytest.approx(val_fixed, rel=0.0, abs=1e-12)
        assert int(c_depth.value) in (4, 5, 6)


def test_c_budgeted_id_expiry_aborts_cleanly_and_returns_completed_depth() -> None:
    """Budgeted ID cleanly returns last fully completed depth when time or node budget expires."""
    board_open = np.array(
        [[4096, 2048, 512, 128], [256, 64, 32, 16], [8, 4, 0, 0], [0, 0, 0, 0]],
        dtype=np.int64,
    )
    bb = board_to_exponents_bitboard(board_open)

    base = NTupleTDEvaluator(layout="compact", use_c=True)
    stage_4k = NTupleTDEvaluator(layout="compact", use_c=True)
    rng = np.random.default_rng(31)
    for tbl in base.tables:
        tbl[:] = rng.normal(loc=5000.0, scale=200.0, size=tbl.shape).astype(np.float32)
    for tbl in stage_4k.tables:
        tbl[:] = rng.normal(loc=9000.0, scale=200.0, size=tbl.shape).astype(np.float32)

    staged = NTupleTDEvaluator(
        layout="compact",
        weights=base.tables,
        metadata={"gamma": 1.0, "corner_shaping": 0.0},
        use_c=True,
        stage_evaluators=[(4096, stage_4k)],
    )

    # Tight node_budget=1 aborts d=2 and falls back to completed 1-ply seed (d=1).
    act_n1, val_n1 = staged.select_best_move_bitboard(
        bb, depth=5, discount=1.0, deshape=False, node_budget=1
    )
    assert staged.last_depth_reached == 1
    exp_act_d1, exp_val_d1 = staged.select_best_move_bitboard(
        bb, depth=1, discount=1.0, deshape=False
    )
    assert (act_n1, val_n1) == (exp_act_d1, pytest.approx(exp_val_d1, rel=0.0, abs=1e-9))

    # Mid node_budget=300 completes d=2 and aborts partway through d=3/d=4 without corrupting d=2 result.
    act_mid, val_mid = staged.select_best_move_bitboard(
        bb, depth=5, discount=1.0, deshape=False, endgame_depth5=False, node_budget=300
    )
    reached_mid = staged.last_depth_reached
    assert 2 <= reached_mid < 5
    exp_act_mid, exp_val_mid = staged.select_best_move_bitboard(
        bb, depth=reached_mid, discount=1.0, deshape=False, endgame_depth5=False
    )
    assert (act_mid, val_mid) == (exp_act_mid, pytest.approx(exp_val_mid, rel=1e-6, abs=1e-4))

    # Tiny time_budget_ms aborts cleanly and still returns a valid move (>=1 ply).
    act_t0, val_t0 = staged.select_best_move_bitboard(
        bb, depth=5, discount=1.0, deshape=False, time_budget_ms=0.001
    )
    assert act_t0 in (0, 1, 2, 3)
    assert staged.last_depth_reached >= 1
    assert np.isfinite(val_t0)

    # Generous budget reaches max depth and agrees with fixed depth=4.
    act_full, val_full = staged.select_best_move_bitboard(
        bb,
        depth=4,
        discount=1.0,
        deshape=False,
        endgame_depth5=False,
        node_budget=5_000_000,
    )
    assert staged.last_depth_reached == 4
    exp_act_d4, exp_val_d4 = staged.select_best_move_bitboard(
        bb, depth=4, discount=1.0, deshape=False, endgame_depth5=False
    )
    assert (act_full, val_full) == (exp_act_d4, pytest.approx(exp_val_d4, rel=1e-6, abs=1e-4))


def test_c_budgeted_id_tt_guard_across_depths_and_stage_boundaries() -> None:
    """TT generation resets per ID depth and aborts do not leak across depths or table updates."""
    boundary_2k = np.array(
        [
            [2048, 2048, 1024, 512],
            [256, 128, 64, 32],
            [16, 8, 4, 0],
            [2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    bb_2k = board_to_exponents_bitboard(boundary_2k)

    base = NTupleTDEvaluator(layout="compact", use_c=True)
    stage_4k = NTupleTDEvaluator(layout="compact", use_c=True)
    for tbl in base.tables:
        tbl.fill(1000.0)
    for tbl in stage_4k.tables:
        tbl.fill(-100000.0)

    staged = NTupleTDEvaluator(
        layout="compact",
        weights=base.tables,
        metadata={"gamma": 1.0, "corner_shaping": 0.0},
        use_c=True,
        stage_evaluators=[(4096, stage_4k)],
    )

    # Run budgeted ID that completes d=2 and aborts mid-d=3 on stage boundary.
    act_abort, val_abort = staged.select_best_move_bitboard(
        bb_2k, depth=3, discount=1.0, deshape=False, node_budget=60
    )
    assert staged.last_depth_reached in (1, 2, 3)
    assert act_abort == 1
    assert val_abort >= 1000.0

    # Generous ID reaching depth=3 matches fixed depth=3 cleanly across stage boundaries.
    act_d3, val_d3 = staged.select_best_move_bitboard(
        bb_2k, depth=3, discount=1.0, deshape=False, node_budget=1_000_000
    )
    assert staged.last_depth_reached == 3
    fixed_act_d3, fixed_val_d3 = staged.select_best_move_bitboard(
        bb_2k, depth=3, discount=1.0, deshape=False
    )
    assert (act_d3, val_d3) == (fixed_act_d3, pytest.approx(fixed_val_d3, rel=0.0, abs=1e-9))

    # Mutate stage_4k weights and re-run: neither cross-call TT nor previous abort may leak.
    for tbl in stage_4k.tables:
        tbl.fill(250000.0)
    act_new, val_new = staged.select_best_move_bitboard(
        bb_2k, depth=3, discount=1.0, deshape=False, time_budget_ms=500.0
    )
    assert act_new in (2, 3)
    assert staged.last_depth_reached == 3
    assert val_new > 200000.0


def test_c_prob_cutoff_pruning_and_depth7_8_cap() -> None:
    """prob_cutoff prunes low-probability chance subtrees and unlocks depth 7/8 on 16384+ endgames."""
    tight_16k = np.array(
        [
            [16384, 8192, 4096, 2048],
            [1024, 512, 256, 128],
            [64, 32, 16, 0],
            [4, 2, 0, 0],
        ],
        dtype=np.int64,
    )
    bb_16k = board_to_exponents_bitboard(tight_16k)

    ev = NTupleTDEvaluator(layout="compact", metadata={"gamma": 1.0, "corner_shaping": 0.0}, use_c=True)
    rng = np.random.default_rng(77)
    for tbl in ev.tables:
        tbl[:] = rng.normal(loc=4000.0, scale=150.0, size=tbl.shape).astype(np.float32)

    with pytest.raises(ValueError, match="prob_cutoff"):
        ev.select_best_move_bitboard(bb_16k, depth=4, prob_cutoff=-0.01)

    # prob_cutoff=0.0 matches legacy depth<=6 C call identically.
    act_base, val_base = ev.select_best_move_bitboard(
        bb_16k, depth=4, discount=1.0, deshape=False, endgame_16384=True, prob_cutoff=0.0
    )
    assert act_base in (0, 1, 2, 3)
    assert np.isfinite(val_base)

    # Extreme prob_cutoff=0.5 prunes depth=3 chance nodes down to 1-ply depth=2 leaf evals.
    act_d2, val_d2 = ev.select_best_move_bitboard(
        bb_16k, depth=2, discount=1.0, deshape=False, endgame_depth5=False, endgame_16384=False
    )
    act_p05, val_p05 = ev.select_best_move_bitboard(
        bb_16k,
        depth=3,
        discount=1.0,
        deshape=False,
        endgame_depth5=False,
        endgame_16384=False,
        prob_cutoff=0.5,
    )
    assert (act_p05, val_p05) == (act_d2, pytest.approx(val_d2, rel=1e-6, abs=1e-4))

    # Depth 7 & 8 execute cleanly on tight 16384+ boards when prob_cutoff > 0.0.
    act_d7, val_d7 = ev.select_best_move_bitboard(
        bb_16k, depth=7, discount=1.0, deshape=False, endgame_16384=True, prob_cutoff=0.002
    )
    act_d8, val_d8 = ev.select_best_move_bitboard(
        bb_16k, depth=8, discount=1.0, deshape=False, endgame_16384=True, prob_cutoff=0.005
    )
    assert act_d7 in (0, 1, 2, 3) and np.isfinite(val_d7)
    assert act_d8 in (0, 1, 2, 3) and np.isfinite(val_d8)


def test_prob_cutoff_cli_and_adaptive_depth_cap(monkeypatch) -> None:
    """--prob-cutoff defaults to 0.0 and unlocks adaptive depth 7/8 only for tight 16384+ boards."""
    import scripts.benchmark_ntuple as bench_mod
    import src.live_ui_agent as ui_mod

    monkeypatch.setattr(sys, "argv", ["benchmark_ntuple.py"])
    assert bench_mod.parse_args().prob_cutoff == 0.0
    monkeypatch.setattr(sys, "argv", ["benchmark_ntuple.py", "--prob-cutoff", "0.001"])
    assert bench_mod.parse_args().prob_cutoff == pytest.approx(0.001)

    monkeypatch.setattr(sys, "argv", ["src.live_ui_agent", "--mode", "fast"])
    assert ui_mod.parse_args().prob_cutoff == 0.0
    monkeypatch.setattr(
        sys, "argv", ["src.live_ui_agent", "--mode", "fast", "--prob-cutoff", "0.001"]
    )
    assert ui_mod.parse_args().prob_cutoff == pytest.approx(0.001)

    sparse_16k = np.array(
        [[16384, 8192, 4096, 2048], [1024, 512, 0, 0], [128, 0, 0, 0], [0, 0, 0, 0]],
        dtype=np.int64,
    )
    empty4_16k = np.array(
        [[16384, 8192, 4096, 2048], [1024, 512, 256, 128], [64, 32, 16, 8], [0, 0, 0, 0]],
        dtype=np.int64,
    )
    empty2_16k = np.array(
        [[16384, 8192, 4096, 2048], [1024, 512, 256, 128], [64, 32, 16, 8], [4, 2, 0, 0]],
        dtype=np.int64,
    )
    # Empty > 5 keeps base depth fast even with higher cap.
    assert ui_mod.choose_adaptive_depth(sparse_16k, base_depth=5, max_depth=8) == 5
    # Tight 16384+ reaches 7/8 when cap is lifted.
    assert ui_mod.choose_adaptive_depth(empty4_16k, base_depth=5, max_depth=8) == 7
    assert ui_mod.choose_adaptive_depth(empty2_16k, base_depth=6, max_depth=8) == 8

    seen: list[tuple[int, float]] = []

    class _DummyProb:
        def select_best_move_bitboard(self, _bb, *, depth: int = 3, prob_cutoff: float = 0.0, **_kw):
            seen.append((depth, prob_cutoff))
            return 0, 1.0

    dummy = _DummyProb()
    ui_mod.choose_best_valid_action(
        None, empty4_16k, lookahead_depth=5, evaluator="ntuple", ntuple_evaluator=dummy, adaptive_depth=True
    )
    ui_mod.choose_best_valid_action(
        None,
        empty4_16k,
        lookahead_depth=5,
        evaluator="ntuple",
        ntuple_evaluator=dummy,
        adaptive_depth=True,
        prob_cutoff=0.001,
    )
    assert seen == [(6, 0.0), (7, 0.001)]


def test_6tuple_v2_backoff_layout_c_parity_and_replay_c(tmp_path: Path) -> None:
    """Verify 6tuple_v2_backoff (6x4 + 6x6) C parity, RAM footprint, save/load, and C replay batch."""
    ev_c = NTupleTDEvaluator(layout="6tuple_v2_backoff", use_c=True)
    ev_py = NTupleTDEvaluator(layout="6tuple_v2_backoff", use_c=False)
    assert ev_c.backoff_split == 6
    assert len(ev_c.tuples) == 12
    assert ev_c.memory_bytes == (6 * (16**4) + 6 * (16**6)) * 4

    board = np.array(
        [[8192, 4096, 1024, 512], [256, 128, 64, 32], [16, 8, 4, 2], [2, 0, 0, 0]],
        dtype=np.int64,
    )
    bb = board_to_exponents_bitboard(board)
    err_c = ev_c.update_afterstate_bitboard(bb, target=50000.0, lr=0.1)
    err_py = ev_py.update_afterstate_bitboard(bb, target=50000.0, lr=0.1)
    assert err_c == pytest.approx(err_py, rel=1e-5, abs=1e-3)
    assert ev_c.evaluate_afterstate_bitboard(bb) == pytest.approx(
        ev_py.evaluate_afterstate_bitboard(bb), rel=1e-5, abs=1e-3
    )

    ckpt = tmp_path / "v2_roundtrip.npz"
    ev_c.save(ckpt)
    reloaded = NTupleTDEvaluator.load(ckpt)
    assert reloaded.layout_name == "6tuple_v2_backoff"
    assert reloaded.backoff_split == 6
    assert reloaded.evaluate_afterstate_bitboard(bb) == pytest.approx(
        ev_c.evaluate_afterstate_bitboard(bb), rel=1e-6, abs=1e-4
    )

    init_path = tmp_path / "init_8k4k.npy"
    np.save(init_path, np.array([bb], dtype=np.uint64))
    summary = train_ntuple_td(
        episodes=20,
        max_steps=8,
        lr=0.005,
        lr_end=0.002,
        gamma=1.0,
        lam=0.0,
        epsilon_start=0.001,
        epsilon_end=0.0,
        corner_shaping=0.0,
        seed=9,
        layout="compact",
        save_path=tmp_path / "c_replay_compact.npz",
        initial_states=init_path,
        replay_ratio=0.5,
        verbose=False,
    )
    assert summary["episodes"] == 20
    assert summary["best_max_tile"] >= 8192


def test_cli_staged_routing_and_missing_stage_fallback(monkeypatch, tmp_path: Path) -> None:
    """CLI --ntuple-stage-8k / --ntuple-stage-16k attach stages cleanly and fall back when absent."""
    import scripts.benchmark_ntuple as bench_mod
    import src.live_ui_agent as ui_mod

    base = NTupleTDEvaluator(layout="compact", metadata={"gamma": 1.0, "corner_shaping": 0.0}, use_c=True)
    stage8 = NTupleTDEvaluator(layout="compact", metadata={"gamma": 1.0, "corner_shaping": 0.0}, use_c=True)
    stage16 = NTupleTDEvaluator(layout="compact", metadata={"gamma": 1.0, "corner_shaping": 0.0}, use_c=True)
    for t in base.tables:
        t.fill(100.0)
    for t in stage8.tables:
        t.fill(800.0)
    for t in stage16.tables:
        t.fill(1600.0)

    p_base = base.save(tmp_path / "base.npz")
    p_s8 = stage8.save(tmp_path / "stage8.npz")
    p_s16 = stage16.save(tmp_path / "stage16.npz")

    mode, ev = ui_mod.resolve_ntuple_evaluator(
        "ntuple",
        p_base,
        ntuple_stage_16k_path=p_s16,
    )
    assert mode == "ntuple" and ev is not None
    b_4k = board_to_exponents_bitboard(np.array([[4096, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64))
    b_8k = board_to_exponents_bitboard(np.array([[8192, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64))
    b_16k = board_to_exponents_bitboard(np.array([[16384, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64))
    assert ev._resolve_active_evaluator(b_4k).tables[0][0] == pytest.approx(100.0)
    assert ev._resolve_active_evaluator(b_8k).tables[0][0] == pytest.approx(100.0)
    assert ev._resolve_active_evaluator(b_16k).tables[0][0] == pytest.approx(1600.0)

    # Enabling >= 8192 stage routes >= 8192 to stage8 while keeping >= 16384 at stage16.
    _, ev_both = ui_mod.resolve_ntuple_evaluator(
        "ntuple",
        p_base,
        ntuple_stage_8k_path=p_s8,
        ntuple_stage_16k_path=p_s16,
    )
    assert ev_both is not None
    assert ev_both._resolve_active_evaluator(b_4k).tables[0][0] == pytest.approx(100.0)
    assert ev_both._resolve_active_evaluator(b_8k).tables[0][0] == pytest.approx(800.0)
    assert ev_both._resolve_active_evaluator(b_16k).tables[0][0] == pytest.approx(1600.0)

    # Missing optional stage falls back gracefully to base evaluator.
    _, ev_fb = ui_mod.resolve_ntuple_evaluator(
        "ntuple",
        p_base,
        ntuple_stage_16k_path=tmp_path / "missing_stage.npz",
    )
    assert ev_fb is not None
    assert ev_fb._resolve_active_evaluator(b_16k).tables[0][0] == pytest.approx(100.0)

    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark_ntuple.py", "--ntuple-stage-8k", str(p_s8), "--ntuple-stage-16k", str(p_s16)],
    )
    b_args = bench_mod.parse_args()
    assert b_args.ntuple_stage_8k == p_s8
    assert b_args.ntuple_stage_16k == p_s16

    monkeypatch.setattr(
        sys,
        "argv",
        ["src.live_ui_agent", "--mode", "fast", "--ntuple-stage-8k", str(p_s8), "--ntuple-stage-16k", str(p_s16)],
    )
    u_args = ui_mod.parse_args()
    assert u_args.ntuple_stage_8k == p_s8
    assert u_args.ntuple_stage_16k == p_s16


def test_benchmark_incremental_jsonl_and_resume(tmp_path: Path) -> None:
    """benchmark_ntuple flushes per-game .games.jsonl rows and supports --resume."""
    from scripts.benchmark_ntuple import run_benchmark

    weights_path = tmp_path / "inc_ntuple.npz"
    NTupleTDEvaluator().save(weights_path)
    out_json = tmp_path / "inc_bench.json"

    first = run_benchmark(
        games=2,
        seed=15,
        ntuple_weights=weights_path,
        lookahead_depth=1,
        output_path=out_json,
        max_steps=3,
    )
    jsonl_path = out_json.with_suffix(".games.jsonl")
    assert jsonl_path.exists()
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["game"] for r in rows] == [1, 2]
    assert first["games"] == 2

    resumed = run_benchmark(
        games=3,
        seed=15,
        ntuple_weights=weights_path,
        lookahead_depth=1,
        output_path=out_json,
        max_steps=3,
        resume=True,
    )
    assert resumed["games"] == 3
    rows2 = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["game"] for r in rows2] == [1, 2, 3]
    assert rows2[:2] == rows
