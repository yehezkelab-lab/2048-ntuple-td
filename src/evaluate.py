"""Evaluation and lookahead benchmark script for the trained 2048 PPO agent."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
from stable_baselines3 import PPO

# Ensure project root is importable when invoked as `python src/evaluate.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env_2048 import ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT, ACTION_UP
from src.env_gym_2048 import Gym2048Env
from src.live_ui_agent import DEFAULT_BESTS_DIR, render_board_png, save_best_if_record
from src.predict import (
    DEFAULT_MODEL_PATH,
    get_action_probabilities,
    load_model,
    select_lookahead_action,
    select_valid_action,
)

ACTION_NAMES = {
    ACTION_UP: "UP",
    ACTION_DOWN: "DOWN",
    ACTION_LEFT: "LEFT",
    ACTION_RIGHT: "RIGHT",
}

REACH_THRESHOLDS = (256, 512, 1024, 2048, 4096, 8192)


def evaluate_model(
    model: PPO,
    n_episodes: int = 20,
    seed: int = 1000,
    lookahead_depth: int = 0,
    rollouts_per_branch: int = 6,
    horizon: int = 20,
    env_kwargs: dict[str, object] | None = None,
) -> dict[str, object]:
    """Evaluate a trained PPO model over n_episodes at the requested lookahead depth."""
    eval_env = Gym2048Env(seed=seed, **(env_kwargs or {}))
    scores: list[int] = []
    max_tiles: list[int] = []
    lengths: list[int] = []
    invalid_moves_list: list[int] = []
    masked_interventions_list: list[int] = []
    action_counts = np.zeros(4, dtype=np.int64)
    best_ep_score = -1
    best_ep_max_tile = 0
    best_ep_steps = 0
    best_ep_board: np.ndarray | None = None

    start = time.perf_counter()
    for ep in range(n_episodes):
        obs, info = eval_env.reset(seed=seed + ep)
        done = False
        steps = 0
        invalid_moves = 0
        masked_interventions = 0

        while not done:
            valid_mask = info["valid_action_mask"]
            raw_probs = get_action_probabilities(model, obs)
            if not valid_mask[int(np.argmax(raw_probs))]:
                masked_interventions += 1

            if lookahead_depth > 0:
                action = select_lookahead_action(
                    model,
                    eval_env,
                    obs,
                    valid_mask,
                    depth=lookahead_depth,
                    rollouts_per_branch=rollouts_per_branch,
                    horizon=horizon,
                )
            else:
                action = select_valid_action(model, obs, valid_mask)

            action_counts[action] += 1
            obs, _, terminated, truncated, info = eval_env.step(action)
            if not info["moved"]:
                invalid_moves += 1
            steps += 1
            done = terminated or truncated

        ep_score = int(info["score"])
        ep_max_tile = int(info["max_tile"])
        scores.append(ep_score)
        max_tiles.append(ep_max_tile)
        lengths.append(steps)
        invalid_moves_list.append(invalid_moves)
        masked_interventions_list.append(masked_interventions)
        if (ep_score, ep_max_tile, steps) > (best_ep_score, best_ep_max_tile, best_ep_steps):
            best_ep_score = ep_score
            best_ep_max_tile = ep_max_tile
            best_ep_steps = steps
            best_ep_board = eval_env.env.board.copy()

    elapsed = time.perf_counter() - start
    total_moves = int(np.sum(action_counts))
    move_distribution = {
        ACTION_NAMES[a]: (
            100.0 * float(action_counts[a]) / total_moves if total_moves > 0 else 0.0
        )
        for a in range(4)
    }
    tile_counts = dict(sorted(Counter(max_tiles).items()))
    reach_rates = {
        threshold: 100.0 * sum(1 for t in max_tiles if t >= threshold) / len(max_tiles)
        for threshold in REACH_THRESHOLDS
    }

    return {
        "episodes": n_episodes,
        "lookahead_depth": lookahead_depth,
        "scores": scores,
        "max_tiles": max_tiles,
        "lengths": lengths,
        "invalid_moves": invalid_moves_list,
        "masked_interventions": masked_interventions_list,
        "mean_score": float(np.mean(scores)),
        "max_score": int(np.max(scores)),
        "mean_max_tile": float(np.mean(max_tiles)),
        "best_max_tile": int(np.max(max_tiles)),
        "tile_counts": tile_counts,
        "reach_rates": reach_rates,
        "mean_length": float(np.mean(lengths)),
        "mean_invalid_moves": float(np.mean(invalid_moves_list)),
        "mean_masked_interventions": float(np.mean(masked_interventions_list)),
        "move_distribution": move_distribution,
        "elapsed_seconds": elapsed,
        "best_episode_score": best_ep_score,
        "best_episode_max_tile": best_ep_max_tile,
        "best_episode_steps": best_ep_steps,
        "best_episode_board": best_ep_board,
    }


def print_evaluation_report(metrics: dict[str, object], title: str | None = None) -> None:
    """Print formatted evaluation statistics for a benchmark run."""
    depth = metrics["lookahead_depth"]
    episodes = metrics["episodes"]
    elapsed = metrics["elapsed_seconds"]
    header = title or f"Evaluation over {episodes} episodes (lookahead_depth={depth}, {elapsed:.2f}s)"

    tile_counts: dict[int, int] = metrics["tile_counts"]  # type: ignore[assignment]
    tile_dist = ", ".join(f"{tile}:{count}" for tile, count in tile_counts.items())
    reach_rates: dict[int, float] = metrics["reach_rates"]  # type: ignore[assignment]
    reach_str = ", ".join(
        f">={t}: {reach_rates[t]:.0f}%" for t in REACH_THRESHOLDS
    )
    move_dist: dict[str, float] = metrics["move_distribution"]  # type: ignore[assignment]
    move_dist_str = ", ".join(
        f"{name}: {move_dist[name]:.1f}%" for name in ("UP", "DOWN", "LEFT", "RIGHT")
    )

    print(f"\n{header}:")
    print(f"  Episode scores              : {metrics['scores']}")
    print(f"  Episode max tiles           : {metrics['max_tiles']}")
    print(f"  Average score               : {metrics['mean_score']:.2f}")
    print(f"  Max score                   : {metrics['max_score']}")
    print(f"  Average max tile            : {metrics['mean_max_tile']:.2f}")
    print(f"  Highest tile reached        : {metrics['best_max_tile']}")
    print(f"  Max-tile distribution       : {tile_dist}")
    print(f"  Tile reach rates            : {reach_str}")
    print(f"  Average steps               : {metrics['mean_length']:.1f}")
    print(f"  Executed invalid moves/ep   : {metrics['mean_invalid_moves']:.2f}")
    print(
        "  Masked invalid argmax/ep    : "
        f"{metrics['mean_masked_interventions']:.2f}"
    )
    print(f"  Move distribution           : {move_dist_str}")


def run_evaluation(
    *,
    episodes: int = 20,
    lookahead_depth: int = 0,
    rollouts_per_branch: int = 6,
    horizon: int = 20,
    compare: bool = False,
    compare_depth: int = 4,
    seed: int = 1000,
    model_path: Path = DEFAULT_MODEL_PATH,
    bests_dir: Path = DEFAULT_BESTS_DIR,
    save_best_screenshot: bool = True,
) -> list[dict[str, object]]:
    """Run single-setting evaluation or compare depth=0 against lookahead."""
    model = load_model(model_path)
    depths = [0, compare_depth] if compare else [lookahead_depth]
    all_metrics: list[dict[str, object]] = []

    for depth in depths:
        metrics = evaluate_model(
            model,
            n_episodes=episodes,
            seed=seed,
            lookahead_depth=depth,
            rollouts_per_branch=rollouts_per_branch,
            horizon=horizon,
        )
        print_evaluation_report(metrics)
        best_board = metrics.get("best_episode_board")
        if save_best_screenshot and isinstance(best_board, np.ndarray):
            saved_shot = save_best_if_record(
                score=int(metrics["best_episode_score"]),
                max_tile=int(metrics["best_episode_max_tile"]),
                steps=int(metrics["best_episode_steps"]),
                mode=f"eval_d{depth}",
                capture_fn=lambda path, b=best_board.copy(), sc=int(
                    metrics["best_episode_score"]
                ), mt=int(metrics["best_episode_max_tile"]), st=int(
                    metrics["best_episode_steps"]
                ): render_board_png(
                    b, score=sc, max_tile=mt, steps=st, output_path=path
                ),
                bests_dir=bests_dir,
                allow_tile_record=True,
                board=best_board,
            )
            if saved_shot is not None:
                metrics["best_screenshot"] = str(saved_shot)
        all_metrics.append(metrics)

    if compare and len(all_metrics) == 2:
        base, la = all_metrics
        score_delta = float(la["mean_score"]) - float(base["mean_score"])
        tile_delta = float(la["mean_max_tile"]) - float(base["mean_max_tile"])
        print("\nComparison Summary:")
        print(
            f"  depth=0 avg score {base['mean_score']:.2f} (best tile {base['best_max_tile']}) "
            f"vs depth={compare_depth} avg score {la['mean_score']:.2f} (best tile {la['best_max_tile']})"
        )
        print(
            f"  Delta -> Avg Score: {score_delta:+.2f} | Avg Max Tile: {tile_delta:+.2f}"
        )

    return all_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained PPO 2048 model with optional lookahead comparison."
    )
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes.")
    parser.add_argument(
        "--lookahead-depth",
        type=int,
        default=0,
        help="Lookahead depth (0 uses policy + valid mask only).",
    )
    parser.add_argument(
        "--rollouts-per-branch",
        "--rollouts",
        dest="rollouts_per_branch",
        type=int,
        default=6,
        help="Rollouts sampled per valid branch when lookahead_depth > 0.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=20,
        help="Forward rollout horizon steps evaluated per branch.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare lookahead_depth=0 vs --compare-depth on the same seeds.",
    )
    parser.add_argument(
        "--compare-depth",
        type=int,
        default=4,
        help="Lookahead depth used in --compare mode.",
    )
    parser.add_argument("--seed", type=int, default=1000, help="Base evaluation seed.")
    parser.add_argument(
        "--model",
        "--model-path",
        dest="model_path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to saved PPO model zip.",
    )
    parser.add_argument(
        "--bests-dir",
        type=Path,
        default=DEFAULT_BESTS_DIR,
        help="Directory to save best-eval screenshots and best_score.json.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(
        episodes=args.episodes,
        lookahead_depth=args.lookahead_depth,
        rollouts_per_branch=args.rollouts_per_branch,
        horizon=args.horizon,
        compare=args.compare,
        compare_depth=args.compare_depth,
        seed=args.seed,
        model_path=args.model_path,
        bests_dir=args.bests_dir,
    )
