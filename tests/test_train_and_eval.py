"""Tests for multi-cycle training, best-checkpoint selection, and evaluation reach rates."""

import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("gymnasium")
pytest.importorskip("stable_baselines3")

from src import evaluate, run_training_and_browser, train as train_mod


def test_evaluate_reports_high_tile_reach_rates(monkeypatch) -> None:
    from src.env_gym_2048 import Gym2048Env
    from stable_baselines3 import PPO

    env = Gym2048Env(seed=0)
    model = PPO("MlpPolicy", env, verbose=0)

    metrics = evaluate.evaluate_model(model, n_episodes=2, seed=100, lookahead_depth=0)
    reach = metrics["reach_rates"]
    for threshold in (256, 512, 1024, 2048, 4096, 8192):
        assert threshold in reach
        assert 0.0 <= reach[threshold] <= 100.0


def test_train_cli_flags_and_shaping_extraction(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.train",
            "--timesteps",
            "50000",
            "--cycles",
            "3",
            "--eval-episodes",
            "10",
            "--eval-lookahead-depth",
            "3",
            "--eval-rollouts-per-branch",
            "8",
            "--learning-rate",
            "1e-4",
            "--ent-coef",
            "0.005",
            "--corner-bonus",
            "0.8",
            "--snake-weight",
            "0.4",
            "--empty-cell-bonus",
            "0.3",
            "--invalid-move-penalty",
            "-4.0",
        ],
    )
    args = train_mod.parse_args()
    assert args.timesteps == 50000
    assert args.cycles == 3
    assert args.eval_lookahead_depth == 3
    assert args.eval_rollouts_per_branch == 8
    assert args.learning_rate == 1e-4
    assert args.ent_coef == 0.005

    env_kwargs = train_mod._extract_env_kwargs(args)
    assert env_kwargs == {
        "corner_bonus": 0.8,
        "snake_weight": 0.4,
        "empty_cell_bonus": 0.3,
        "invalid_move_penalty": -4.0,
    }


def test_multi_cycle_best_checkpoint_selection_and_logging(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    save_path = tmp_path / "ppo_2048.zip"
    best_path = tmp_path / "ppo_2048_best.zip"
    best_meta_path = tmp_path / "ppo_2048_best_meta.json"

    class _FakePPO:
        def __init__(self, *args, **kwargs) -> None:
            self.cycle_tag = 0
            self.ent_coef = kwargs.get("ent_coef", 0.01)
            self.learning_rate = kwargs.get("learning_rate", 3e-4)
            self.lr_schedule = None

        def learn(self, total_timesteps: int, reset_num_timesteps: bool = True) -> None:
            self.cycle_tag += 1

        def save(self, path: str) -> None:
            Path(path).write_text(f"ckpt_cycle_{self.cycle_tag}", encoding="utf-8")

    fake_eval_results = iter(
        [
            {
                "episodes": 5,
                "lookahead_depth": 3,
                "scores": [1500, 1500],
                "max_tiles": [256, 512],
                "lengths": [150, 160],
                "invalid_moves": [0, 0],
                "masked_interventions": [0, 0],
                "mean_score": 1500.0,
                "max_score": 1500,
                "mean_max_tile": 384.0,
                "best_max_tile": 512,
                "tile_counts": {256: 1, 512: 1},
                "reach_rates": {
                    256: 100.0,
                    512: 50.0,
                    1024: 0.0,
                    2048: 0.0,
                    4096: 0.0,
                    8192: 0.0,
                },
                "mean_length": 155.0,
                "mean_invalid_moves": 0.0,
                "mean_masked_interventions": 0.0,
                "move_distribution": {"UP": 35.0, "DOWN": 15.0, "LEFT": 40.0, "RIGHT": 10.0},
                "elapsed_seconds": 0.1,
            },
            {
                "episodes": 5,
                "lookahead_depth": 3,
                "scores": [1200, 1200],
                "max_tiles": [128, 256],
                "lengths": [120, 130],
                "invalid_moves": [0, 0],
                "masked_interventions": [0, 0],
                "mean_score": 1200.0,
                "max_score": 1200,
                "mean_max_tile": 192.0,
                "best_max_tile": 256,
                "tile_counts": {128: 1, 256: 1},
                "reach_rates": {
                    256: 50.0,
                    512: 0.0,
                    1024: 0.0,
                    2048: 0.0,
                    4096: 0.0,
                    8192: 0.0,
                },
                "mean_length": 125.0,
                "mean_invalid_moves": 0.0,
                "mean_masked_interventions": 0.0,
                "move_distribution": {"UP": 35.0, "DOWN": 15.0, "LEFT": 40.0, "RIGHT": 10.0},
                "elapsed_seconds": 0.1,
            },
            {
                "episodes": 5,
                "lookahead_depth": 3,
                "scores": [2100, 4200],
                "max_tiles": [1024, 2048],
                "lengths": [300, 500],
                "invalid_moves": [0, 0],
                "masked_interventions": [0, 0],
                "mean_score": 3150.0,
                "max_score": 4200,
                "mean_max_tile": 1536.0,
                "best_max_tile": 2048,
                "tile_counts": {1024: 1, 2048: 1},
                "reach_rates": {
                    256: 100.0,
                    512: 100.0,
                    1024: 100.0,
                    2048: 50.0,
                    4096: 0.0,
                    8192: 0.0,
                },
                "mean_length": 400.0,
                "mean_invalid_moves": 0.0,
                "mean_masked_interventions": 0.0,
                "move_distribution": {"UP": 35.0, "DOWN": 15.0, "LEFT": 40.0, "RIGHT": 10.0},
                "elapsed_seconds": 0.1,
            },
        ]
    )

    monkeypatch.setattr(train_mod, "PPO", _FakePPO)
    monkeypatch.setattr(train_mod, "DummyVecEnv", lambda fns: object())
    monkeypatch.setattr(train_mod, "load_model", lambda p: object())
    monkeypatch.setattr(train_mod, "evaluate_model", lambda *a, **kw: next(fake_eval_results))

    history = train_mod.train(
        total_timesteps=1000,
        cycles=3,
        eval_episodes=2,
        eval_lookahead_depth=3,
        n_envs=1,
        save_path=save_path,
        resume_from=None,
        fresh=True,
    )

    assert [h["improved_best"] for h in history] == [True, False, True]
    assert best_path.read_text(encoding="utf-8") == "ckpt_cycle_3"
    meta = json.loads(best_meta_path.read_text(encoding="utf-8"))
    assert meta["depth_3"]["mean_score"] == 3150.0
    assert meta["depth_3"]["best_max_tile"] == 2048

    captured = capsys.readouterr().out
    assert ">=1024: 100% | >=2048: 50% | >=4096: 0% | >=8192: 0%" in captured


def test_run_training_and_browser_forwards_eval_and_rollout_flags(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.run_training_and_browser",
            "--timesteps",
            "10000",
            "--cycles",
            "2",
            "--eval-lookahead-depth",
            "3",
            "--eval-rollouts-per-branch",
            "4",
            "--learning-rate",
            "1e-4",
            "--ent-coef",
            "0.005",
            "--rollouts-per-branch",
            "8",
            "--mode",
            "fast",
            "--games",
            "1",
        ],
    )
    args = run_training_and_browser.parse_args()
    assert args.eval_lookahead_depth == 3
    assert args.eval_rollouts_per_branch == 4
    assert args.rollouts_per_branch == 8
    assert args.learning_rate == 1e-4
    assert args.ent_coef == 0.005

    train_calls: list[dict] = []
    fast_calls: list[dict] = []
    monkeypatch.setattr(
        run_training_and_browser,
        "train",
        lambda **kw: train_calls.append(kw) or [],
    )
    monkeypatch.setattr(
        run_training_and_browser,
        "run_fast_local_games",
        lambda **kw: fast_calls.append(kw) or [],
    )

    run_training_and_browser.main(args)
    assert len(train_calls) == 1
    assert train_calls[0]["eval_lookahead_depth"] == 3
    assert train_calls[0]["eval_rollouts_per_branch"] == 4
    assert fast_calls[0]["rollouts_per_branch"] == 8


def test_eval_and_train_save_best_screenshots_to_bests_and_meta(
    monkeypatch, tmp_path: Path
) -> None:
    import numpy as np
    from stable_baselines3 import PPO
    from src.env_gym_2048 import Gym2048Env
    from src.live_ui_agent import BEST_RECORD_FILENAME, load_best_record

    env = Gym2048Env(seed=0)
    model = PPO("MlpPolicy", env, verbose=0)
    ckpt_path = tmp_path / "ppo_eval.zip"
    model.save(str(ckpt_path))

    # 1. evaluate.run_evaluation saves best-eval screenshot into bests_dir.
    eval_bests = tmp_path / "eval_bests"
    all_metrics = evaluate.run_evaluation(
        episodes=2,
        lookahead_depth=0,
        seed=10,
        model_path=ckpt_path,
        bests_dir=eval_bests,
    )
    assert len(all_metrics) == 1
    metrics = all_metrics[0]
    assert isinstance(metrics["best_episode_board"], np.ndarray)
    saved_eval_shot = Path(metrics["best_screenshot"])
    assert saved_eval_shot.exists()
    assert saved_eval_shot.parent == eval_bests
    assert saved_eval_shot.name.startswith(
        f"best_score_{metrics['best_episode_score']}_max_{metrics['best_episode_max_tile']}_"
    )
    assert (eval_bests / BEST_RECORD_FILENAME).exists()

    # 2. train() saves cycle best-eval PNG to bests/ & records best_screenshot in ppo_2048_best_meta.json,
    # even when global best_score.json already has a higher live-play score.
    train_bests = tmp_path / "train_bests"
    train_bests.mkdir(parents=True, exist_ok=True)
    (train_bests / BEST_RECORD_FILENAME).write_text(
        json.dumps({"best_score": 50000, "max_tile": 4096, "steps": 2500}),
        encoding="utf-8",
    )

    save_path = tmp_path / "models" / "ppo_2048.zip"
    best_meta_path = save_path.with_name("ppo_2048_best_meta.json")
    sample_board = np.array(
        [
            [2048, 1024, 512, 256],
            [64, 32, 16, 8],
            [4, 2, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )

    class _FakePPO:
        def __init__(self, *args, **kwargs) -> None:
            self.ent_coef = kwargs.get("ent_coef", 0.01)
            self.learning_rate = kwargs.get("learning_rate", 3e-4)
            self.lr_schedule = None

        def learn(self, total_timesteps: int, reset_num_timesteps: bool = True) -> None:
            return None

        def save(self, path: str) -> None:
            Path(path).write_text("ckpt", encoding="utf-8")

    monkeypatch.setattr(train_mod, "PPO", _FakePPO)
    monkeypatch.setattr(train_mod, "DummyVecEnv", lambda fns: object())
    monkeypatch.setattr(train_mod, "load_model", lambda p: object())
    monkeypatch.setattr(
        train_mod,
        "evaluate_model",
        lambda *a, **kw: {
            "episodes": 2,
            "lookahead_depth": 0,
            "scores": [1200, 18500],
            "max_tiles": [256, 2048],
            "lengths": [100, 1200],
            "invalid_moves": [0, 0],
            "masked_interventions": [0, 0],
            "mean_score": 9850.0,
            "max_score": 18500,
            "mean_max_tile": 1152.0,
            "best_max_tile": 2048,
            "tile_counts": {256: 1, 2048: 1},
            "reach_rates": {
                256: 100.0,
                512: 50.0,
                1024: 50.0,
                2048: 50.0,
                4096: 0.0,
                8192: 0.0,
            },
            "mean_length": 650.0,
            "mean_invalid_moves": 0.0,
            "mean_masked_interventions": 0.0,
            "move_distribution": {"UP": 30.0, "DOWN": 10.0, "LEFT": 45.0, "RIGHT": 15.0},
            "elapsed_seconds": 0.1,
            "best_episode_score": 18500,
            "best_episode_max_tile": 2048,
            "best_episode_steps": 1200,
            "best_episode_board": sample_board,
        },
    )

    history = train_mod.train(
        total_timesteps=500,
        cycles=1,
        eval_episodes=2,
        eval_lookahead_depth=0,
        n_envs=1,
        save_path=save_path,
        resume_from=None,
        fresh=True,
        bests_dir=train_bests,
    )
    meta = json.loads(best_meta_path.read_text(encoding="utf-8"))
    shot_path = Path(meta["depth_0"]["best_screenshot"])
    assert shot_path.exists()
    assert shot_path.parent == train_bests
    assert shot_path.name.startswith("best_score_18500_max_2048_")
    assert history[0]["best_screenshot"] == str(shot_path)
    # Global best_score.json must not regress below the 50,000 record.
    assert load_best_record(train_bests)["best_score"] == 50000
