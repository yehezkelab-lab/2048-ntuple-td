"""FastAPI inference service for the trained 2048 PPO agent."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
import numpy as np
from pydantic import BaseModel, Field, field_validator

from src.env_2048 import (
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_UP,
    Env2048,
)
from src.env_gym_2048 import Gym2048Env
from src.predict import (
    DEFAULT_MODEL_PATH,
    get_action_probabilities,
    load_model,
    select_lookahead_action,
)

ACTION_NAMES = {
    ACTION_UP: "UP",
    ACTION_DOWN: "DOWN",
    ACTION_LEFT: "LEFT",
    ACTION_RIGHT: "RIGHT",
}


class PredictRequest(BaseModel):
    """Request payload containing a 4x4 2048 board and masking preference."""

    board: list[list[int]] = Field(
        ...,
        description="4x4 grid with 0 for empty cells or power-of-two tiles (>= 2).",
    )
    use_valid_mask: bool = Field(
        default=True,
        description="Whether to restrict action selection to valid moves.",
    )
    lookahead_depth: int = Field(
        default=3,
        ge=0,
        le=5,
        description="Multi-step lookahead depth (0 uses policy argmax only).",
    )

    @field_validator("board")
    @classmethod
    def validate_board(cls, board: list[list[int]]) -> list[list[int]]:
        """Validate 4x4 dimensions and ensure every cell is 0 or a power of two >= 2."""
        if len(board) != Env2048.SIZE:
            raise ValueError(f"Board must have {Env2048.SIZE} rows.")
        for row_idx, row in enumerate(board):
            if len(row) != Env2048.SIZE:
                raise ValueError(
                    f"Row {row_idx} must have {Env2048.SIZE} columns, got {len(row)}."
                )
            for col_idx, val in enumerate(row):
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ValueError(
                        f"Cell ({row_idx}, {col_idx}) must be an integer."
                    )
                if val < 0:
                    raise ValueError(
                        f"Cell ({row_idx}, {col_idx}) must be non-negative, got {val}."
                    )
                if val != 0 and (val < 2 or (val & (val - 1)) != 0):
                    raise ValueError(
                        f"Cell ({row_idx}, {col_idx}) must be 0 or a power of two >= 2, got {val}."
                    )
        return board


class PredictResponse(BaseModel):
    """Inference response with recommended action and policy probabilities."""

    action: int
    action_name: str
    valid_actions: list[int]
    probabilities: dict[str, float]


def _resolve_model_path() -> Path:
    env_path = os.getenv("MODEL_PATH")
    return Path(env_path) if env_path else DEFAULT_MODEL_PATH


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the PPO model once on startup and release on shutdown."""
    app.state.model = load_model(_resolve_model_path())
    try:
        yield
    finally:
        app.state.model = None


app = FastAPI(
    title="2048 PPO Inference API",
    version="0.1.0",
    lifespan=lifespan,
)


GAME_HTML_PATH = Path(__file__).resolve().parent / "static" / "game.html"


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok"}


@app.get("/game")
def game_page() -> FileResponse:
    """Serve the playable authentic 2048 browser game."""
    return FileResponse(GAME_HTML_PATH)


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    """Predict the next 2048 move and return action probabilities."""
    model = getattr(request.app.state, "model", None)
    if model is None:
        model = load_model(_resolve_model_path())
        request.app.state.model = model

    board_arr = np.array(payload.board, dtype=np.int64)
    valid_actions = Env2048.valid_moves_for_board(board_arr)
    obs = Gym2048Env._encode_observation(board_arr, valid_actions)

    probs = get_action_probabilities(model, obs)
    if payload.use_valid_mask:
        valid_mask = np.zeros(4, dtype=bool)
        for a in valid_actions:
            valid_mask[a] = True
        action = select_lookahead_action(
            model,
            board_arr,
            obs,
            valid_mask,
            depth=payload.lookahead_depth,
        )
    else:
        action = int(np.argmax(probs))

    prob_dict = {ACTION_NAMES[i]: float(probs[i]) for i in range(4)}
    return PredictResponse(
        action=action,
        action_name=ACTION_NAMES[action],
        valid_actions=valid_actions,
        probabilities=prob_dict,
    )
