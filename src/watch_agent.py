"""Fast background rollouts with selective matplotlib replay for a trained PPO 2048 agent."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import sys
import time

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.artist import Artist
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

# Ensure project root is importable when invoked as `python src/watch_agent.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env_2048 import ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT, ACTION_UP
from src.env_gym_2048 import Gym2048Env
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

DEFAULT_WATCH_COUNTS = {
    "best": 1,
    "top-k": 3,
    "sample": 2,
}

TILE_COLORS: dict[int, tuple[str, str]] = {
    0: ("#cdc1b4", "#776e65"),
    2: ("#eee4da", "#776e65"),
    4: ("#ede0c8", "#776e65"),
    8: ("#f2b179", "#f9f6f2"),
    16: ("#f59563", "#f9f6f2"),
    32: ("#f67c5f", "#f9f6f2"),
    64: ("#f65e3b", "#f9f6f2"),
    128: ("#edcf72", "#f9f6f2"),
    256: ("#edcc61", "#f9f6f2"),
    512: ("#edc850", "#f9f6f2"),
    1024: ("#edc53f", "#f9f6f2"),
    2048: ("#edc22e", "#f9f6f2"),
}


@dataclass
class ReplayFrame:
    """Single board state and policy decision recorded during a rollout."""

    step: int
    board: np.ndarray
    score: int
    max_tile: int
    chosen_action: int | None
    probs: np.ndarray | None
    valid_mask: np.ndarray
    game_over: bool
    prev_board: np.ndarray | None = None
    merged_positions: list[tuple[int, int]] = field(default_factory=list)
    spawned_position: tuple[int, int] | None = None
    spawned_value: int | None = None

    @classmethod
    def from_step(
        cls,
        *,
        step: int,
        board: np.ndarray,
        info: dict,
        chosen_action: int | None,
        probs: np.ndarray | None,
        valid_mask: np.ndarray,
        game_over: bool,
    ) -> ReplayFrame:
        """Build a ReplayFrame from an environment step or reset info dict."""
        prev_raw = info.get("prev_board")
        return cls(
            step=step,
            board=board.copy(),
            score=int(info["score"]),
            max_tile=int(info["max_tile"]),
            chosen_action=chosen_action,
            probs=None if probs is None else probs.copy(),
            valid_mask=valid_mask.copy(),
            game_over=game_over,
            prev_board=None if prev_raw is None else prev_raw.copy(),
            merged_positions=list(info.get("merged_positions", ())),
            spawned_position=info.get("spawned_position"),
            spawned_value=info.get("spawned_value"),
        )


@dataclass
class EpisodeRecord:
    """Complete metrics and frame history for one background rollout episode."""

    episode_id: int
    score: int
    max_tile: int
    steps: int
    frames: list[ReplayFrame]


def _tile_style(value: int) -> tuple[str, str]:
    """Return (background_hex, text_hex) for a 2048 tile value."""
    return TILE_COLORS.get(value, ("#3c3a32", "#f9f6f2"))


def _font_size_for_tile(value: int) -> int:
    """Scale tile font size to fit 1-5 digit numbers comfortably."""
    digits = len(str(value))
    if digits <= 2:
        return 24
    if digits == 3:
        return 20
    if digits == 4:
        return 16
    return 13


class BoardRenderer:
    """Reusable matplotlib figure displaying the 4x4 board, metrics, and action probs."""

    def __init__(self, window_title: str = "2048 PPO Replay") -> None:
        self.fig, (self.ax_board, self.ax_probs) = plt.subplots(
            1,
            2,
            figsize=(9.4, 5.2),
            gridspec_kw={"width_ratios": [1.35, 1.0]},
        )
        self.fig.patch.set_facecolor("#faf8ef")
        try:
            self.fig.canvas.manager.set_window_title(window_title)
        except Exception:
            pass

        # Board panel setup.
        self.ax_board.set_facecolor("#bbada0")
        self.ax_board.set_xlim(0, 4)
        self.ax_board.set_ylim(0, 4)
        self.ax_board.set_aspect("equal")
        self.ax_board.set_xticks([])
        self.ax_board.set_yticks([])
        for spine in self.ax_board.spines.values():
            spine.set_visible(False)

        self.tile_patches: list[list[FancyBboxPatch]] = []
        self.tile_texts: list[list[plt.Text]] = []
        self._overlay_artists: list[Artist] = []
        pad = 0.07
        for r in range(4):
            patch_row: list[FancyBboxPatch] = []
            text_row: list[plt.Text] = []
            y = 3 - r
            for c in range(4):
                patch = FancyBboxPatch(
                    (c + pad, y + pad),
                    1.0 - 2 * pad,
                    1.0 - 2 * pad,
                    boxstyle="round,pad=0.02,rounding_size=0.08",
                    linewidth=0,
                    facecolor="#cdc1b4",
                )
                self.ax_board.add_patch(patch)
                txt = self.ax_board.text(
                    c + 0.5,
                    y + 0.5,
                    "",
                    ha="center",
                    va="center",
                    fontweight="bold",
                    fontsize=24,
                    color="#776e65",
                )
                patch_row.append(patch)
                text_row.append(txt)
            self.tile_patches.append(patch_row)
            self.tile_texts.append(text_row)

        self.status_text = self.fig.suptitle(
            "",
            fontsize=11.5,
            fontweight="bold",
            color="#3c3a32",
            y=0.97,
        )

        # Action probability panel setup.
        self.ax_probs.set_facecolor("#faf8ef")
        actions = [ACTION_NAMES[i] for i in range(4)]
        y_pos = np.arange(4)
        self.prob_bars = self.ax_probs.barh(
            y_pos,
            [0.0, 0.0, 0.0, 0.0],
            height=0.55,
            color="#8f7a66",
            edgecolor="#776e65",
        )
        self.ax_probs.set_yticks(y_pos)
        self.ax_probs.set_yticklabels(actions, fontweight="bold", color="#3c3a32")
        self.ax_probs.invert_yaxis()
        self.ax_probs.set_xlim(0.0, 1.18)
        self.ax_probs.set_xlabel("Policy Probability", color="#3c3a32")
        self.ax_probs.set_title("Action Probabilities", fontweight="bold", color="#3c3a32")
        self.ax_probs.spines["top"].set_visible(False)
        self.ax_probs.spines["right"].set_visible(False)

        self.prob_texts = [
            self.ax_probs.text(
                0.02,
                y,
                "0.0%",
                va="center",
                ha="left",
                fontsize=9.5,
                fontweight="bold",
                color="#3c3a32",
            )
            for y in y_pos
        ]
        self.fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))

    def is_open(self) -> bool:
        """Return True if the figure window is still open."""
        return plt.fignum_exists(self.fig.number)

    def _clear_overlays(self) -> None:
        """Remove transient Phase A directional arrows and Phase B spawn badges."""
        for artist in self._overlay_artists:
            try:
                artist.remove()
            except ValueError:
                pass
        self._overlay_artists.clear()

    def _draw_slide_arrows(
        self,
        prev_board: np.ndarray,
        post_slide_board: np.ndarray,
        action: int,
    ) -> None:
        """Draw subtle directional trail arrows on rows/columns that moved."""
        if action in (ACTION_LEFT, ACTION_RIGHT):
            x0, x1 = (3.45, 0.55) if action == ACTION_LEFT else (0.55, 3.45)
            for r in range(4):
                if not np.array_equal(prev_board[r], post_slide_board[r]):
                    y = 3 - r + 0.5
                    arrow = FancyArrowPatch(
                        (x0, y),
                        (x1, y),
                        arrowstyle="-|>,head_length=7,head_width=4.5",
                        linewidth=2.2,
                        color="#3c3a32",
                        alpha=0.35,
                        zorder=4,
                    )
                    self.ax_board.add_patch(arrow)
                    self._overlay_artists.append(arrow)
        elif action in (ACTION_UP, ACTION_DOWN):
            y0, y1 = (0.55, 3.45) if action == ACTION_UP else (3.45, 0.55)
            for c in range(4):
                if not np.array_equal(prev_board[:, c], post_slide_board[:, c]):
                    x = c + 0.5
                    arrow = FancyArrowPatch(
                        (x, y0),
                        (x, y1),
                        arrowstyle="-|>,head_length=7,head_width=4.5",
                        linewidth=2.2,
                        color="#3c3a32",
                        alpha=0.35,
                        zorder=4,
                    )
                    self.ax_board.add_patch(arrow)
                    self._overlay_artists.append(arrow)

    def _draw_spawn_badge(self, pos: tuple[int, int], value: int) -> None:
        """Highlight newly spawned cell with a +2/+4 badge."""
        sr, sc = pos
        badge = self.ax_board.text(
            sc + 0.80,
            3 - sr + 0.80,
            f"+{value}",
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#ffffff",
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "#2ec4b6",
                "edgecolor": "none",
            },
            zorder=5,
        )
        self._overlay_artists.append(badge)

    def update(
        self,
        *,
        frame: ReplayFrame,
        header_label: str | None = None,
        replay_idx: int | None = None,
        total_replays: int | None = None,
        rollout_id: int | None = None,
        phase: str = "final",
    ) -> None:
        """Update board tiles, transition highlights, status header, and action probs."""
        self._clear_overlays()

        board_to_draw = frame.board
        if phase == "slide" and frame.spawned_position is not None:
            board_to_draw = frame.board.copy()
            board_to_draw[frame.spawned_position] = 0

        merged_set = set(frame.merged_positions) if phase == "slide" else set()
        spawn_pos = frame.spawned_position if phase == "spawn" else None

        for r in range(4):
            for c in range(4):
                val = int(board_to_draw[r, c])
                bg, fg = _tile_style(val)
                patch = self.tile_patches[r][c]
                patch.set_facecolor(bg)
                if (r, c) in merged_set:
                    patch.set_edgecolor("#ff9f1c")
                    patch.set_linewidth(3.2)
                elif spawn_pos == (r, c):
                    patch.set_edgecolor("#2ec4b6")
                    patch.set_linewidth(3.4)
                else:
                    patch.set_edgecolor("none")
                    patch.set_linewidth(0.0)

                txt = self.tile_texts[r][c]
                if val == 0:
                    txt.set_text("")
                else:
                    txt.set_text(str(val))
                    txt.set_color(fg)
                    txt.set_fontsize(_font_size_for_tile(val))

        if (
            phase == "slide"
            and frame.prev_board is not None
            and frame.chosen_action is not None
        ):
            self._draw_slide_arrows(frame.prev_board, board_to_draw, frame.chosen_action)
        elif phase == "spawn" and frame.spawned_position is not None and frame.spawned_value is not None:
            self._draw_spawn_badge(frame.spawned_position, frame.spawned_value)

        action_label = (
            ACTION_NAMES[frame.chosen_action]
            if frame.chosen_action is not None
            else "START"
        )
        if phase == "slide":
            phase_suffix = "  [Slide & Merge]"
        elif phase == "spawn" and frame.spawned_value is not None:
            phase_suffix = f"  (+{frame.spawned_value})"
        else:
            phase_suffix = ""
        state_suffix = "  [GAME OVER]" if (frame.game_over and phase != "slide") else ""

        if header_label is None:
            header_label = f"Replay {replay_idx}/{total_replays} (Rollout #{rollout_id})"
        self.status_text.set_text(
            f"{header_label}  |  Step {frame.step}  |  Score: {frame.score}  |  "
            f"Max Tile: {frame.max_tile}  |  Move: {action_label}{phase_suffix}{state_suffix}"
        )

        probs_arr = (
            np.zeros(4, dtype=np.float32) if frame.probs is None else frame.probs
        )
        mask_arr = np.asarray(frame.valid_mask, dtype=bool)

        for idx, bar in enumerate(self.prob_bars):
            p = float(probs_arr[idx])
            bar.set_width(p)
            if frame.chosen_action == idx:
                bar.set_facecolor("#f67c5f")
            elif mask_arr[idx]:
                bar.set_facecolor("#8f7a66")
            else:
                bar.set_facecolor("#d6cdc4")

            valid_tag = "" if mask_arr[idx] else " (invalid)"
            self.prob_texts[idx].set_x(min(p + 0.02, 0.92))
            self.prob_texts[idx].set_text(f"{p * 100:5.1f}%{valid_tag}")

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


def is_interactive_backend() -> bool:
    """Return True when matplotlib uses an interactive GUI backend."""
    backend = matplotlib.get_backend().lower()
    return backend not in {"agg", "pdf", "ps", "svg", "cairo", "template"}


def pause_step(delay: float, interactive: bool) -> None:
    """Pause between rendered frames using GUI event loop when interactive."""
    if delay <= 0:
        return
    if interactive:
        plt.pause(delay)
    else:
        time.sleep(delay)


def render_step_transition(
    renderer: BoardRenderer,
    frame: ReplayFrame,
    *,
    delay: float,
    interactive: bool,
    header_label: str | None = None,
    replay_idx: int | None = None,
    total_replays: int | None = None,
    rollout_id: int | None = None,
) -> None:
    """Render a step in 2 phases (Slide & Merge -> Spawn) when delay > 0."""
    if delay <= 0 or frame.chosen_action is None or frame.prev_board is None:
        renderer.update(
            frame=frame,
            header_label=header_label,
            replay_idx=replay_idx,
            total_replays=total_replays,
            rollout_id=rollout_id,
            phase="final",
        )
        pause_step(delay, interactive)
        return

    phase_a_delay = delay * 0.45
    phase_b_delay = delay * 0.55

    renderer.update(
        frame=frame,
        header_label=header_label,
        replay_idx=replay_idx,
        total_replays=total_replays,
        rollout_id=rollout_id,
        phase="slide",
    )
    pause_step(phase_a_delay, interactive)
    if not renderer.is_open():
        return

    renderer.update(
        frame=frame,
        header_label=header_label,
        replay_idx=replay_idx,
        total_replays=total_replays,
        rollout_id=rollout_id,
        phase="spawn",
    )
    pause_step(phase_b_delay, interactive)


def run_rollout_batch(
    model,
    *,
    rollouts: int = 50,
    lookahead_depth: int = 0,
    seed: int = 1000,
) -> list[EpisodeRecord]:
    """Run rollouts at full speed without rendering and record full move history."""
    if rollouts < 1:
        raise ValueError(f"rollouts must be >= 1, got {rollouts}.")

    env = Gym2048Env(seed=seed)
    records: list[EpisodeRecord] = []

    for ep_idx in range(1, rollouts + 1):
        obs, info = env.reset(seed=seed + ep_idx - 1)
        steps = 0
        done = False
        frames: list[ReplayFrame] = [
            ReplayFrame.from_step(
                step=0,
                board=env.env.board,
                info=info,
                chosen_action=None,
                probs=None,
                valid_mask=info["valid_action_mask"],
                game_over=False,
            )
        ]

        while not done:
            valid_mask = info["valid_action_mask"].copy()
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

            frames.append(
                ReplayFrame.from_step(
                    step=steps,
                    board=env.env.board,
                    info=info,
                    chosen_action=action,
                    probs=probs,
                    valid_mask=valid_mask,
                    game_over=done,
                )
            )

        records.append(
            EpisodeRecord(
                episode_id=ep_idx,
                score=int(info["score"]),
                max_tile=int(info["max_tile"]),
                steps=steps,
                frames=frames,
            )
        )

    return records


def select_episodes(
    records: list[EpisodeRecord],
    *,
    watch_mode: str = "best",
    watch_count: int | None = None,
    no_watch: bool = False,
    seed: int = 1000,
) -> list[EpisodeRecord]:
    """Select which recorded rollout episodes to play back visually."""
    if watch_mode not in DEFAULT_WATCH_COUNTS:
        raise ValueError(
            f"Invalid watch_mode {watch_mode!r}; expected one of {tuple(DEFAULT_WATCH_COUNTS)}."
        )
    if no_watch or watch_count == 0:
        return []

    target_count = (
        DEFAULT_WATCH_COUNTS[watch_mode]
        if watch_count is None
        else max(0, watch_count)
    )
    count = min(target_count, len(records))
    if count == 0:
        return []

    if watch_mode in ("best", "top-k"):
        ranked = sorted(
            records,
            key=lambda r: (r.score, r.max_tile, r.steps),
            reverse=True,
        )
        return ranked[:count]

    # watch_mode == "sample"
    rng = np.random.default_rng(seed)
    chosen_indices = sorted(rng.choice(len(records), size=count, replace=False).tolist())
    return [records[i] for i in chosen_indices]


def print_batch_summary(
    records: list[EpisodeRecord],
    selected: list[EpisodeRecord],
    elapsed_seconds: float,
) -> None:
    """Print concise aggregate statistics across the rollout batch."""
    scores = [r.score for r in records]
    max_tiles = [r.max_tile for r in records]
    steps = [r.steps for r in records]
    tile_counts = Counter(max_tiles)
    tile_dist = ", ".join(
        f"{tile}:{tile_counts[tile]}" for tile in sorted(tile_counts)
    )

    print(
        f"\nBatch Rollout Summary ({len(records)} episodes in {elapsed_seconds:.2f}s):"
    )
    print(f"  Average score       : {np.mean(scores):.2f}")
    print(f"  Best score          : {max(scores)}")
    print(f"  Average max tile    : {np.mean(max_tiles):.2f}")
    print(f"  Highest tile        : {max(max_tiles)}")
    print(f"  Max tile counts     : {tile_dist}")
    print(f"  Average steps       : {np.mean(steps):.1f}")
    if selected:
        selected_desc = ", ".join(
            f"#{r.episode_id} (score={r.score}, max={r.max_tile}, steps={r.steps})"
            for r in selected
        )
        print(f"  Selected for replay : {selected_desc}")
    else:
        print("  Selected for replay : none (background batch only)")


def replay_selected_episodes(
    selected: list[EpisodeRecord],
    *,
    delay: float = 0.35,
) -> None:
    """Visually play back pre-recorded episodes at human-readable speed."""
    if not selected:
        return

    interactive = is_interactive_backend()
    if interactive:
        plt.ion()

    renderer = BoardRenderer()
    if interactive:
        plt.show(block=False)

    total = len(selected)
    try:
        for replay_idx, record in enumerate(selected, start=1):
            if not renderer.is_open():
                break

            for frame in record.frames:
                if not renderer.is_open():
                    break
                render_step_transition(
                    renderer,
                    frame,
                    delay=delay,
                    interactive=interactive,
                    replay_idx=replay_idx,
                    total_replays=total,
                    rollout_id=record.episode_id,
                )

            print(
                f"Replay {replay_idx}/{total} (Rollout #{record.episode_id}) -> "
                f"Score: {record.score} | Max Tile: {record.max_tile} | "
                f"Total Steps: {record.steps}"
            )

            if interactive and delay > 0 and renderer.is_open() and replay_idx < total:
                plt.pause(min(1.5, max(0.5, delay * 4)))

        if interactive and delay > 0 and renderer.is_open():
            plt.ioff()
            plt.show()
    finally:
        if renderer.is_open():
            plt.close(renderer.fig)


def watch_agent(
    *,
    rollouts: int = 50,
    watch_mode: str = "best",
    watch_count: int | None = None,
    no_watch: bool = False,
    delay: float = 0.35,
    lookahead_depth: int = 0,
    seed: int = 1000,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> tuple[list[EpisodeRecord], list[EpisodeRecord]]:
    """Run background rollouts, print batch stats, and replay selected episodes."""
    model = load_model(model_path)
    start = time.perf_counter()
    records = run_rollout_batch(
        model, rollouts=rollouts, lookahead_depth=lookahead_depth, seed=seed
    )
    elapsed = time.perf_counter() - start

    selected = select_episodes(
        records,
        watch_mode=watch_mode,
        watch_count=watch_count,
        no_watch=no_watch,
        seed=seed,
    )
    print_batch_summary(records, selected, elapsed)
    replay_selected_episodes(selected, delay=delay)
    return records, selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fast background 2048 rollouts and replay selected episodes."
    )
    parser.add_argument(
        "--rollouts",
        type=int,
        default=50,
        help="Number of fast background episodes to run.",
    )
    parser.add_argument(
        "--watch-mode",
        choices=("best", "top-k", "sample"),
        default="best",
        help="Episode selection strategy for visual playback.",
    )
    parser.add_argument(
        "--watch-count",
        type=int,
        default=None,
        help="Number of episodes to replay (defaults: best=1, top-k=3, sample=2; 0 skips playback).",
    )
    parser.add_argument(
        "--no-watch",
        action="store_true",
        help="Run only background rollouts and print summary stats without visual playback.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.35,
        help="Delay in seconds between moves during visual playback.",
    )
    parser.add_argument(
        "--lookahead-depth",
        type=int,
        default=0,
        help="Multi-step lookahead depth during rollouts (default 0 for fast batch mode).",
    )
    parser.add_argument("--seed", type=int, default=1000, help="Base RNG seed.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to saved PPO model zip.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    watch_agent(
        rollouts=args.rollouts,
        watch_mode=args.watch_mode,
        watch_count=args.watch_count,
        no_watch=args.no_watch,
        delay=args.delay,
        lookahead_depth=args.lookahead_depth,
        seed=args.seed,
        model_path=args.model_path,
    )
