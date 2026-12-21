"""Tests for the FastAPI 2048 PPO inference service."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("torch")
pytest.importorskip("gymnasium")
pytest.importorskip("stable_baselines3")

from fastapi.testclient import TestClient

from app.api import ACTION_NAMES, app


def test_health_and_game_endpoints() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
        game_resp = client.get("/game")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert game_resp.status_code == 200
    assert "2048" in game_resp.text


def test_predict_valid_board_with_and_without_mask() -> None:
    board = [
        [2, 4, 8, 16],
        [32, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]
    with TestClient(app) as client:
        assert app.state.model is not None

        resp_masked = client.post(
            "/predict",
            json={"board": board, "use_valid_mask": True},
        )
        assert resp_masked.status_code == 200
        data = resp_masked.json()
        assert data["action"] in (0, 1, 2, 3)
        assert data["action_name"] == ACTION_NAMES[data["action"]]
        assert set(data["valid_actions"]) == {1, 3}  # DOWN and RIGHT only
        assert data["action"] in data["valid_actions"]
        probs = data["probabilities"]
        assert set(probs.keys()) == {"UP", "DOWN", "LEFT", "RIGHT"}
        assert pytest.approx(sum(probs.values()), rel=1e-4) == 1.0

        resp_unmasked = client.post(
            "/predict",
            json={"board": board, "use_valid_mask": False},
        )
        assert resp_unmasked.status_code == 200
        data_unmasked = resp_unmasked.json()
        assert data_unmasked["action"] in (0, 1, 2, 3)
        assert data_unmasked["action_name"] == ACTION_NAMES[data_unmasked["action"]]


@pytest.mark.parametrize(
    "invalid_board",
    [
        # Wrong row count (3x4)
        [
            [0, 2, 0, 0],
            [0, 0, 4, 0],
            [0, 0, 0, 0],
        ],
        # Wrong column count (row 1 has 3 items)
        [
            [0, 2, 0, 0],
            [0, 0, 4],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        # Non-power-of-two (3)
        [
            [3, 2, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        # Invalid tile value (1)
        [
            [1, 2, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        # Negative value (-2)
        [
            [-2, 2, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        # Non-integer value
        [
            ["two", 2, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
    ],
)
def test_predict_rejects_invalid_boards_with_422(invalid_board: list) -> None:
    with TestClient(app) as client:
        response = client.post("/predict", json={"board": invalid_board})
    assert response.status_code == 422
