"""PPO training, multi-cycle fine-tuning, and best-checkpoint selection for 2048."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import DummyVecEnv

# Ensure project root is importable when invoked as `python src/train.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env_gym_2048 import Gym2048Env
from src.evaluate import evaluate_model, print_evaluation_report
from src.live_ui_agent import save_eval_board_screenshot
from src.predict import load_model


def _make_monitored_env(seed: int, env_kwargs: dict[str, Any] | None = None):
    kwargs = dict(env_kwargs or {})

    def _init() -> Monitor:
        return Monitor(Gym2048Env(seed=seed, **kwargs))

    return _init


def _load_best_meta(meta_path: Path) -> dict[str, Any]:
    if not meta_path.exists():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _cycle_score_key(metrics: dict[str, Any]) -> tuple[float, int, float]:
    """Rank checkpoints by mean_score, then highest tile, then average max tile."""
    return (
        float(metrics["mean_score"]),
        int(metrics["best_max_tile"]),
        float(metrics["mean_max_tile"]),
    )


def _resolve_bests_dir(save_path: Path, bests_dir: Path | None) -> Path:
    if bests_dir is not None:
        return bests_dir
    if save_path.parent.name == "models":
        return save_path.parent.parent / "bests"
    return save_path.parent / "bests"


def train(
    total_timesteps: int = 250_000,
    cycles: int = 1,
    eval_episodes: int = 20,
    eval_lookahead_depth: int = 0,
    eval_rollouts_per_branch: int = 6,
    eval_horizon: int = 20,
    n_envs: int = 8,
    learning_rate: float = 3e-4,
    ent_coef: float = 0.01,
    seed: int = 42,
    save_path: Path = PROJECT_ROOT / "models" / "ppo_2048.zip",
    resume_from: Path | None = PROJECT_ROOT / "models" / "ppo_2048.zip",
    fresh: bool = False,
    env_kwargs: dict[str, Any] | None = None,
    bests_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Train or continuously fine-tune a PPO policy across one or more eval cycles."""
    vec_env = DummyVecEnv(
        [_make_monitored_env(seed + idx, env_kwargs) for idx in range(n_envs)]
    )

    if not fresh and resume_from is not None and resume_from.exists():
        print(
            f"Resuming PPO fine-tuning from {resume_from} ({cycles} cycle(s) x "
            f"{total_timesteps} steps, lr={learning_rate}, ent_coef={ent_coef})..."
        )
        model = PPO.load(str(resume_from), env=vec_env)
        model.ent_coef = float(ent_coef)
        model.learning_rate = float(learning_rate)
        model.lr_schedule = get_schedule_fn(float(learning_rate))
        reset_steps = False
    else:
        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=float(learning_rate),
            n_steps=512,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=float(ent_coef),
            policy_kwargs={"net_arch": [256, 256]},
            seed=seed,
            verbose=1,
        )
        print(
            f"Training fresh PPO ({cycles} cycle(s) x {total_timesteps} steps across {n_envs} envs)..."
        )
        reset_steps = True

    save_path.parent.mkdir(parents=True, exist_ok=True)
    effective_bests_dir = _resolve_bests_dir(save_path, bests_dir)
    best_path = save_path.with_name(f"{save_path.stem}_best{save_path.suffix}")
    best_meta_path = save_path.with_name(f"{save_path.stem}_best_meta.json")
    depth_key = f"depth_{eval_lookahead_depth}"
    best_meta = {} if fresh else _load_best_meta(best_meta_path)
    best_entry = best_meta.get(depth_key)
    best_key: tuple[float, int, float] = (
        (
            float(best_entry["mean_score"]),
            int(best_entry["best_max_tile"]),
            float(best_entry["mean_max_tile"]),
        )
        if isinstance(best_entry, dict)
        else (-float("inf"), 0, 0.0)
    )

    history: list[dict[str, Any]] = []
    total_cycles = max(1, cycles)

    for cycle in range(1, total_cycles + 1):
        print(f"\n--- Training Cycle {cycle}/{total_cycles} ---")
        model.learn(
            total_timesteps=total_timesteps,
            reset_num_timesteps=(reset_steps and cycle == 1),
        )
        model.save(str(save_path))
        print(f"Saved model to {save_path}")

        loaded_model = load_model(save_path)
        metrics = evaluate_model(
            loaded_model,
            n_episodes=eval_episodes,
            seed=seed + 1000,
            lookahead_depth=eval_lookahead_depth,
            rollouts_per_branch=eval_rollouts_per_branch,
            horizon=eval_horizon,
            env_kwargs=env_kwargs,
        )
        print_evaluation_report(
            metrics,
            title=(
                f"Cycle {cycle}/{total_cycles} Evaluation over {eval_episodes} episodes "
                f"(lookahead_depth={eval_lookahead_depth})"
            ),
        )

        reach: dict[int, float] = metrics["reach_rates"]  # type: ignore[assignment]
        print(
            f"Cycle {cycle}/{total_cycles} Summary -> "
            f"Avg Score: {metrics['mean_score']:.2f} | "
            f"Max Tile: {metrics['best_max_tile']} | "
            f">=1024: {reach[1024]:.0f}% | >=2048: {reach[2048]:.0f}% | "
            f">=4096: {reach[4096]:.0f}% | >=8192: {reach[8192]:.0f}%"
        )

        current_key = _cycle_score_key(metrics)
        improved = current_key > best_key
        saved_shot: Path | None = None
        if improved or not best_path.exists():
            best_key = current_key
            model.save(str(best_path))
            best_board = metrics.get("best_episode_board")
            if best_board is not None:
                ep_score = int(metrics.get("best_episode_score", metrics["max_score"]))
                ep_max_tile = int(
                    metrics.get("best_episode_max_tile", metrics["best_max_tile"])
                )
                ep_steps = int(metrics.get("best_episode_steps", 0))
                saved_shot = save_eval_board_screenshot(
                    best_board,
                    score=ep_score,
                    max_tile=ep_max_tile,
                    steps=ep_steps,
                    mode=f"train_eval_d{eval_lookahead_depth}",
                    bests_dir=effective_bests_dir,
                    update_best_record=True,
                    allow_tile_record=True,
                )
            entry_meta: dict[str, Any] = {
                "mean_score": float(metrics["mean_score"]),
                "max_score": int(metrics["max_score"]),
                "best_max_tile": int(metrics["best_max_tile"]),
                "mean_max_tile": float(metrics["mean_max_tile"]),
                "reach_rates": {str(k): v for k, v in reach.items()},
                "cycle": cycle,
            }
            if saved_shot is not None:
                entry_meta["best_screenshot"] = str(saved_shot)
            best_meta[depth_key] = entry_meta
            best_meta_path.write_text(
                json.dumps(best_meta, indent=2),
                encoding="utf-8",
            )
            print(
                f"New best checkpoint ({metrics['mean_score']:.2f}, "
                f"max_tile={metrics['best_max_tile']}) -> saved {best_path}"
            )

        history.append(
            {
                "cycle": cycle,
                "improved_best": improved,
                "best_screenshot": str(saved_shot) if saved_shot is not None else None,
                **metrics,
            }
        )

    return history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or continuously fine-tune a PPO agent on 2048."
    )
    parser.add_argument("--timesteps", type=int, default=250_000)
    parser.add_argument(
        "--cycles",
        type=int,
        default=1,
        help="Number of train+evaluate improvement cycles to run.",
    )
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument(
        "--eval-lookahead-depth",
        type=int,
        default=0,
        help="Lookahead depth used during per-cycle evaluation.",
    )
    parser.add_argument(
        "--eval-rollouts-per-branch",
        type=int,
        default=6,
        help="Rollouts sampled per valid branch when --eval-lookahead-depth > 0.",
    )
    parser.add_argument(
        "--eval-horizon",
        type=int,
        default=20,
        help="Forward rollout horizon used during evaluation when --eval-lookahead-depth > 0.",
    )
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--corner-bonus", type=float, default=None)
    parser.add_argument("--monotonicity-weight", type=float, default=None)
    parser.add_argument("--snake-weight", type=float, default=None)
    parser.add_argument("--empty-cell-bonus", type=float, default=None)
    parser.add_argument("--invalid-move-penalty", type=float, default=None)
    parser.add_argument(
        "--save-path",
        type=Path,
        default=PROJECT_ROOT / "models" / "ppo_2048.zip",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=PROJECT_ROOT / "models" / "ppo_2048.zip",
        help="Existing PPO model checkpoint to resume from if it exists.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Train from scratch instead of resuming from --resume-from.",
    )
    parser.add_argument(
        "--bests-dir",
        type=Path,
        default=None,
        help="Directory to store best-eval board screenshots and best_score.json (defaults to <project>/bests).",
    )
    return parser.parse_args()


def _extract_env_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    mapping = {
        "corner_bonus": args.corner_bonus,
        "monotonicity_weight": args.monotonicity_weight,
        "snake_weight": args.snake_weight,
        "empty_cell_bonus": args.empty_cell_bonus,
        "invalid_move_penalty": args.invalid_move_penalty,
    }
    return {k: v for k, v in mapping.items() if v is not None}


if __name__ == "__main__":
    args = parse_args()
    train(
        total_timesteps=args.timesteps,
        cycles=args.cycles,
        eval_episodes=args.eval_episodes,
        eval_lookahead_depth=args.eval_lookahead_depth,
        eval_rollouts_per_branch=args.eval_rollouts_per_branch,
        eval_horizon=args.eval_horizon,
        n_envs=args.n_envs,
        learning_rate=args.learning_rate,
        ent_coef=args.ent_coef,
        seed=args.seed,
        save_path=args.save_path,
        resume_from=args.resume_from,
        fresh=args.fresh,
        env_kwargs=_extract_env_kwargs(args) or None,
        bests_dir=args.bests_dir,
    )
