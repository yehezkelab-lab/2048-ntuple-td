"""Interactive Gradio web UI for testing 2048 PPO move predictions."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import sys
from typing import Any

import gradio as gr
import httpx
import numpy as np

# Ensure project root is importable when invoked as `python app/ui.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api import ACTION_NAMES, PredictRequest
from src.env_2048 import Env2048
from src.env_gym_2048 import Gym2048Env
from src.predict import (
    DEFAULT_MODEL_PATH,
    get_action_probabilities,
    load_model,
    select_lookahead_action,
)

PRESET_BOARDS: dict[str, list[list[int]]] = {
    "early": [
        [2, 0, 0, 0],
        [0, 4, 2, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ],
    "mid": [
        [128, 64, 32, 16],
        [16, 16, 8, 4],
        [2, 4, 4, 0],
        [0, 0, 2, 0],
    ],
    "clear": [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ],
}

_TILE_STYLES: dict[int, tuple[str, str]] = {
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


def get_api_url() -> str:
    """Return configured FastAPI base URL."""
    return os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")


@lru_cache(maxsize=1)
def _get_local_model():
    """Cache the local PPO model for fallback inference when API is offline."""
    model_path = os.getenv("MODEL_PATH")
    return load_model(Path(model_path) if model_path else DEFAULT_MODEL_PATH)


def normalize_board(board: Any) -> list[list[int]]:
    """Coerce Gradio grid input into a validated 4x4 integer board."""
    if hasattr(board, "values"):
        raw_rows = board.values.tolist()
    elif isinstance(board, np.ndarray):
        raw_rows = board.tolist()
    else:
        raw_rows = list(board)

    cleaned: list[list[int]] = []
    for row in raw_rows:
        cleaned_row: list[int] = []
        for val in row:
            if val is None or val == "":
                cleaned_row.append(0)
            elif isinstance(val, bool):
                raise ValueError("Board cells must be integers, not booleans.")
            elif isinstance(val, (int, np.integer)):
                cleaned_row.append(int(val))
            elif isinstance(val, (float, np.floating)):
                if np.isnan(val) or not float(val).is_integer():
                    raise ValueError(f"Board cells must be integers, got {val!r}.")
                cleaned_row.append(int(val))
            else:
                try:
                    cleaned_row.append(int(str(val).strip()))
                except ValueError as exc:
                    raise ValueError(f"Invalid tile value: {val!r}.") from exc
        cleaned.append(cleaned_row)

    validated = PredictRequest(board=cleaned, use_valid_mask=True)
    return validated.board


def render_board_html(board: list[list[int]], score: int = 0) -> str:
    """Render a styled 4x4 2048 HTML board."""
    max_tile = max(max(row) for row in board)
    cells_html: list[str] = []
    for row in board:
        for val in row:
            bg, fg = _TILE_STYLES.get(val, ("#3c3a32", "#f9f6f2"))
            font_size = "22px" if val < 1000 else "17px"
            label = "" if val == 0 else str(val)
            cells_html.append(
                f'<div style="background:{bg};color:{fg};height:68px;'
                f"display:flex;align-items:center;justify-content:center;"
                f"border-radius:8px;font-weight:700;font-size:{font_size};"
                f'font-family:system-ui,sans-serif;">{label}</div>'
            )

    grid_html = "".join(cells_html)
    return (
        '<div style="max-width:340px;margin:0 auto;">'
        f'<div style="display:flex;justify-content:space-between;margin-bottom:8px;'
        f'font-family:system-ui,sans-serif;font-weight:700;color:#3c3a32;">'
        f"<span>Score: {score}</span><span>Max Tile: {max_tile}</span></div>"
        f'<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px;'
        f'background:#bbada0;padding:10px;border-radius:10px;">{grid_html}</div>'
        "</div>"
    )


def predict_from_board(
    board: Any,
    use_valid_mask: bool = True,
    api_url: str | None = None,
    lookahead_depth: int = 3,
) -> dict[str, Any]:
    """Query FastAPI /predict if reachable, otherwise run local PPO/lookahead inference."""
    clean_board = normalize_board(board)
    target_url = (api_url or get_api_url()).rstrip("/")

    try:
        response = httpx.post(
            f"{target_url}/predict",
            json={
                "board": clean_board,
                "use_valid_mask": bool(use_valid_mask),
                "lookahead_depth": int(lookahead_depth),
            },
            timeout=1.5,
        )
        if response.status_code == 200:
            data = response.json()
            data["source"] = f"FastAPI ({target_url}/predict)"
            return data
    except httpx.RequestError:
        pass

    board_arr = np.array(clean_board, dtype=np.int64)
    valid_actions = Env2048.valid_moves_for_board(board_arr)
    obs = Gym2048Env._encode_observation(board_arr, valid_actions)
    model = _get_local_model()
    probs = get_action_probabilities(model, obs)

    if use_valid_mask:
        valid_mask = np.zeros(4, dtype=bool)
        for a in valid_actions:
            valid_mask[a] = True
        action = select_lookahead_action(
            model,
            board_arr,
            obs,
            valid_mask,
            depth=int(lookahead_depth),
        )
    else:
        action = int(np.argmax(probs))

    return {
        "action": action,
        "action_name": ACTION_NAMES[action],
        "valid_actions": valid_actions,
        "probabilities": {ACTION_NAMES[i]: float(probs[i]) for i in range(4)},
        "source": "Local PPO (fallback)",
    }


def handle_predict(
    board: Any,
    use_valid_mask: bool,
    score: int,
    lookahead_depth: int = 3,
) -> tuple[str, str, str, dict[str, float], str]:
    """Gradio callback to predict a move on the current board without mutating it."""
    try:
        clean_board = normalize_board(board)
        pred = predict_from_board(
            clean_board,
            use_valid_mask=use_valid_mask,
            lookahead_depth=lookahead_depth,
        )
    except ValueError as exc:
        return (
            render_board_html(PRESET_BOARDS["clear"], score=score),
            "Invalid Board",
            f"Validation error: {exc}",
            {},
            "Error",
        )

    valid_names = [ACTION_NAMES[a] for a in pred["valid_actions"]]
    valid_text = ", ".join(valid_names) if valid_names else "None (Game Over)"
    return (
        render_board_html(clean_board, score=score),
        pred["action_name"],
        f"Valid moves: {valid_text}",
        pred["probabilities"],
        f"Inference source: {pred['source']}",
    )


def handle_apply_move(
    board: Any,
    use_valid_mask: bool,
    score: int,
    lookahead_depth: int = 3,
) -> tuple[list[list[int]], str, int, str, str, dict[str, float], str]:
    """Predict a move, execute it in Env2048 (spawning a 2/4), and update UI."""
    try:
        clean_board = normalize_board(board)
    except ValueError as exc:
        return (
            board,
            render_board_html(PRESET_BOARDS["clear"], score=score),
            score,
            "Invalid Board",
            f"Validation error: {exc}",
            {},
            "Error",
        )

    pred = predict_from_board(
        clean_board,
        use_valid_mask=use_valid_mask,
        lookahead_depth=lookahead_depth,
    )
    engine = Env2048()
    engine.board = np.array(clean_board, dtype=np.int64)
    engine.score = int(score)

    if not pred["valid_actions"]:
        return (
            clean_board,
            render_board_html(clean_board, score=score),
            score,
            "GAME OVER",
            "Valid moves: None (Game Over)",
            pred["probabilities"],
            f"No valid moves remaining ({pred['source']}).",
        )

    next_board, reward, done, step_info = engine.step(int(pred["action"]))
    new_board = next_board.tolist()
    new_score = int(step_info["score"])
    next_valid_names = [ACTION_NAMES[a] for a in step_info["valid_moves"]]
    valid_text = ", ".join(next_valid_names) if next_valid_names else "None (Game Over)"
    spawned = step_info.get("spawned_value")
    spawn_note = f", spawned +{spawned}" if spawned is not None else ""
    game_note = " | GAME OVER!" if done else ""

    return (
        new_board,
        render_board_html(new_board, score=new_score),
        new_score,
        pred["action_name"],
        f"Valid moves: {valid_text}",
        pred["probabilities"],
        (
            f"Applied {pred['action_name']} (+{reward} pts{spawn_note}){game_note} "
            f"[{pred['source']}]"
        ),
    )


def load_preset(preset_key: str) -> tuple[list[list[int]], str, int, str, str, dict[str, float], str]:
    """Load a preset or freshly reset 2048 board."""
    if preset_key == "random":
        board = Env2048().reset().tolist()
        label = "Loaded new random game (2 spawned tiles)."
    else:
        board = [row[:] for row in PRESET_BOARDS[preset_key]]
        label = f"Loaded '{preset_key}' preset board."
    return (
        board,
        render_board_html(board, score=0),
        0,
        "-",
        "Click 'Predict Move' or 'Apply Predicted Move'",
        {},
        label,
    )


def build_demo() -> gr.Blocks:
    """Build and return the interactive Gradio Blocks app without launching."""
    initial_board = [row[:] for row in PRESET_BOARDS["mid"]]

    with gr.Blocks(title="2048 PPO Agent Demo") as demo:
        score_state = gr.State(0)

        gr.Markdown(
            "# 2048 Reinforcement Learning Agent (PPO)\n"
            "Edit any cell in the 4x4 grid or load a preset board, then predict or step through moves live."
        )

        with gr.Row():
            with gr.Column(scale=1):
                board_grid = gr.Dataframe(
                    value=initial_board,
                    headers=["C1", "C2", "C3", "C4"],
                    row_count=4,
                    column_count=4,
                    datatype="number",
                    type="array",
                    interactive=True,
                    label="4x4 Board Input (0 = empty)",
                )
                with gr.Row():
                    btn_early = gr.Button("Early Game")
                    btn_mid = gr.Button("Mid-Game (Merges)")
                    btn_random = gr.Button("New Random Game")
                    btn_clear = gr.Button("Clear Board")

                use_mask_cb = gr.Checkbox(
                    value=True,
                    label="Mask invalid moves (pick best valid action)",
                )
                lookahead_slider = gr.Slider(
                    minimum=0,
                    maximum=5,
                    step=1,
                    value=3,
                    label="Lookahead Depth (0 = policy only)",
                )
                with gr.Row():
                    btn_predict = gr.Button("Predict Move", variant="secondary")
                    btn_apply = gr.Button("Apply Predicted Move", variant="primary")

            with gr.Column(scale=1):
                board_html = gr.HTML(
                    value=render_board_html(initial_board, score=0),
                    label="Board Preview",
                )
                recommended_out = gr.Textbox(
                    value="-",
                    label="Recommended Action",
                    interactive=False,
                )
                valid_moves_out = gr.Textbox(
                    value="Click 'Predict Move' or 'Apply Predicted Move'",
                    label="Valid Moves",
                    interactive=False,
                )
                probs_out = gr.Label(
                    num_top_classes=4,
                    label="Action Probabilities",
                )
                status_out = gr.Textbox(
                    value=f"Ready (API URL: {get_api_url()}, falls back to local PPO if offline)",
                    label="Status",
                    interactive=False,
                )

        btn_predict.click(
            fn=handle_predict,
            inputs=[board_grid, use_mask_cb, score_state, lookahead_slider],
            outputs=[board_html, recommended_out, valid_moves_out, probs_out, status_out],
        )
        btn_apply.click(
            fn=handle_apply_move,
            inputs=[board_grid, use_mask_cb, score_state, lookahead_slider],
            outputs=[
                board_grid,
                board_html,
                score_state,
                recommended_out,
                valid_moves_out,
                probs_out,
                status_out,
            ],
        )

        preset_outputs = [
            board_grid,
            board_html,
            score_state,
            recommended_out,
            valid_moves_out,
            probs_out,
            status_out,
        ]
        btn_early.click(fn=lambda: load_preset("early"), outputs=preset_outputs)
        btn_mid.click(fn=lambda: load_preset("mid"), outputs=preset_outputs)
        btn_random.click(fn=lambda: load_preset("random"), outputs=preset_outputs)
        btn_clear.click(fn=lambda: load_preset("clear"), outputs=preset_outputs)

    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="127.0.0.1", server_port=7860)
