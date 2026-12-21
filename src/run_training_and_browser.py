"""PowerShell-friendly CLI to run PPO training cycles followed by live UI games."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure project root is importable when invoked as `python src/run_training_and_browser.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.live_ui_agent import (
    DEFAULT_BESTS_DIR,
    LiveTk2048App,
    ModelReloader,
    run_browser_ui_agent,
    run_fast_local_games,
)
from src.train import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PPO fine-tuning cycles and then play live 2048 games."
    )
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-lookahead-depth", type=int, default=0)
    parser.add_argument(
        "--eval-rollouts-per-branch",
        "--eval-rollouts",
        dest="eval_rollouts_per_branch",
        type=int,
        default=6,
    )
    parser.add_argument("--eval-horizon", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training and immediately play using the latest checkpoint.",
    )
    parser.add_argument(
        "--mode",
        choices=("browser", "fast", "tk"),
        default="browser",
        help="Post-training play mode.",
    )
    parser.add_argument("--games", type=int, default=3)
    parser.add_argument("--delay", type=float, default=0.10)
    parser.add_argument("--lookahead-depth", type=int, default=4)
    parser.add_argument(
        "--rollouts-per-branch",
        "--rollouts",
        dest="rollouts_per_branch",
        type=int,
        default=6,
    )
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--url", type=str, default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bests-dir", type=Path, default=DEFAULT_BESTS_DIR)
    parser.add_argument(
        "--save-path",
        type=Path,
        default=PROJECT_ROOT / "models" / "ppo_2048.zip",
    )
    parser.add_argument(
        "--model",
        "--model-path",
        dest="model_path",
        type=Path,
        default=None,
        help="Optional explicit checkpoint path for playback (defaults to ppo_2048_best.zip if present).",
    )
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> None:
    cfg = args or parse_args()
    if not cfg.skip_train:
        train(
            total_timesteps=cfg.timesteps,
            cycles=cfg.cycles,
            eval_episodes=cfg.eval_episodes,
            eval_lookahead_depth=cfg.eval_lookahead_depth,
            eval_rollouts_per_branch=cfg.eval_rollouts_per_branch,
            eval_horizon=cfg.eval_horizon,
            learning_rate=cfg.learning_rate,
            ent_coef=cfg.ent_coef,
            seed=cfg.seed,
            save_path=cfg.save_path,
            resume_from=cfg.save_path,
            fresh=cfg.fresh,
        )

    reloader = ModelReloader(explicit_path=cfg.model_path)
    if cfg.mode == "fast":
        run_fast_local_games(
            reloader=reloader,
            games=cfg.games,
            lookahead_depth=cfg.lookahead_depth,
            rollouts_per_branch=cfg.rollouts_per_branch,
            horizon=cfg.horizon,
            seed=cfg.seed,
            bests_dir=cfg.bests_dir,
        )
    elif cfg.mode == "tk":
        LiveTk2048App(
            reloader=reloader,
            delay=cfg.delay,
            lookahead_depth=cfg.lookahead_depth,
            rollouts_per_branch=cfg.rollouts_per_branch,
            horizon=cfg.horizon,
            seed=cfg.seed,
            bests_dir=cfg.bests_dir,
        ).run()
    else:
        run_browser_ui_agent(
            reloader=reloader,
            url=cfg.url,
            delay=cfg.delay,
            lookahead_depth=cfg.lookahead_depth,
            rollouts_per_branch=cfg.rollouts_per_branch,
            horizon=cfg.horizon,
            headless=cfg.headless,
            games=cfg.games,
            bests_dir=cfg.bests_dir,
        )


if __name__ == "__main__":
    main()
