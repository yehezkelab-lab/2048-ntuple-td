"""Live step-by-step 2048 game runner powered by a trained PPO model."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt

# Ensure project root is importable when invoked as `python src/live_game.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env_gym_2048 import Gym2048Env
from src.predict import (
    DEFAULT_MODEL_PATH,
    get_action_probabilities,
    load_model,
    select_lookahead_action,
    select_valid_action,
)
from src.watch_agent import (
    BoardRenderer,
    ReplayFrame,
    is_interactive_backend,
    pause_step,
    render_step_transition,
)


def run_live_games(
    *,
    games: int = 1,
    delay: float = 0.35,
    lookahead_depth: int = 3,
    seed: int | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> list[dict[str, int]]:
    """Play live 2048 games step by step, updating the visual board after each move."""
    if games < 1:
        raise ValueError(f"games must be >= 1, got {games}.")

    model = load_model(model_path)
    env = Gym2048Env(seed=seed)
    print(
        f"Starting live 2048 (games={games}, delay={delay}s, "
        f"lookahead_depth={lookahead_depth})..."
    )

    interactive = is_interactive_backend()
    if interactive:
        plt.ion()

    renderer = BoardRenderer(window_title="2048 PPO Live Game")
    if interactive:
        plt.show(block=False)

    results: list[dict[str, int]] = []

    try:
        for game_idx in range(1, games + 1):
            if not renderer.is_open():
                break

            game_seed = None if seed is None else seed + game_idx - 1
            obs, info = env.reset(seed=game_seed)
            steps = 0
            done = False
            header = f"Live Game {game_idx}/{games}"

            renderer.update(
                frame=ReplayFrame.from_step(
                    step=0,
                    board=env.env.board,
                    info=info,
                    chosen_action=None,
                    probs=None,
                    valid_mask=info["valid_action_mask"],
                    game_over=False,
                ),
                header_label=header,
            )
            pause_step(delay, interactive)

            while not done and renderer.is_open():
                valid_mask = info["valid_action_mask"]
                probs = get_action_probabilities(model, obs)
                if lookahead_depth > 0:
                    action = select_lookahead_action(
                        model,
                        env,
                        obs,
                        valid_mask,
                        depth=lookahead_depth,
                    )
                else:
                    action = select_valid_action(model, obs, valid_mask)
                obs, _, terminated, truncated, info = env.step(action)
                steps += 1
                done = terminated or truncated

                frame = ReplayFrame.from_step(
                    step=steps,
                    board=env.env.board,
                    info=info,
                    chosen_action=action,
                    probs=probs,
                    valid_mask=valid_mask,
                    game_over=done,
                )
                render_step_transition(
                    renderer,
                    frame,
                    delay=delay,
                    interactive=interactive,
                    header_label=header,
                )

            result = {
                "game": game_idx,
                "score": int(info["score"]),
                "max_tile": int(info["max_tile"]),
                "steps": steps,
            }
            results.append(result)
            print(
                f"Game {game_idx}/{games} finished -> "
                f"Score: {result['score']} | "
                f"Max Tile: {result['max_tile']} | "
                f"Total Steps: {result['steps']}"
            )

            if interactive and delay > 0 and renderer.is_open() and game_idx < games:
                plt.pause(min(1.5, max(0.5, delay * 4)))

        if interactive and delay > 0 and renderer.is_open():
            plt.ioff()
            plt.show()
    finally:
        if renderer.is_open():
            plt.close(renderer.fig)

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Watch the trained PPO agent play live 2048 games step by step."
    )
    parser.add_argument(
        "--games",
        type=int,
        default=1,
        help="Number of live games to play.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.35,
        help="Delay in seconds between live moves (split across slide/merge and spawn phases).",
    )
    parser.add_argument(
        "--lookahead-depth",
        type=int,
        default=3,
        help="Multi-step lookahead depth (0 disables lookahead and uses raw policy).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional base RNG seed for reproducible games.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to saved PPO model zip.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_live_games(
        games=args.games,
        delay=args.delay,
        lookahead_depth=args.lookahead_depth,
        seed=args.seed,
        model_path=args.model_path,
    )
