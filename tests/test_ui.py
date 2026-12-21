"""Tests for the Gradio 2048 UI helpers and app assembly."""

import pytest

gr = pytest.importorskip("gradio")
httpx = pytest.importorskip("httpx")
pytest.importorskip("fastapi")
pytest.importorskip("torch")
pytest.importorskip("gymnasium")
pytest.importorskip("stable_baselines3")

from app.ui import (
    PRESET_BOARDS,
    build_demo,
    handle_apply_move,
    handle_predict,
    load_preset,
    predict_from_board,
)


def test_build_demo_returns_blocks_without_launching() -> None:
    demo = build_demo()
    assert isinstance(demo, gr.Blocks)


def test_predict_from_board_local_fallback_when_api_unreachable(monkeypatch) -> None:
    def _raise_connect_error(*_args, **_kwargs):
        raise httpx.ConnectError("API offline")

    monkeypatch.setattr("app.ui.httpx.post", _raise_connect_error)

    result = predict_from_board(
        PRESET_BOARDS["mid"],
        use_valid_mask=True,
        api_url="http://127.0.0.1:59999",
    )
    assert result["action"] in result["valid_actions"]
    assert result["action_name"] in ("UP", "DOWN", "LEFT", "RIGHT")
    assert set(result["probabilities"].keys()) == {"UP", "DOWN", "LEFT", "RIGHT"}
    assert pytest.approx(sum(result["probabilities"].values()), rel=1e-4) == 1.0
    assert result["source"] == "Local PPO (fallback)"


def test_predict_from_board_uses_api_when_reachable(monkeypatch) -> None:
    class _FakeResponse:
        status_code = 200

        def json(self):
            return {
                "action": 2,
                "action_name": "LEFT",
                "valid_actions": [0, 2],
                "probabilities": {"UP": 0.2, "DOWN": 0.1, "LEFT": 0.6, "RIGHT": 0.1},
            }

    monkeypatch.setattr("app.ui.httpx.post", lambda *_a, **_kw: _FakeResponse())

    result = predict_from_board(
        PRESET_BOARDS["early"],
        use_valid_mask=True,
        api_url="http://127.0.0.1:8000",
    )
    assert result["action"] == 2
    assert result["action_name"] == "LEFT"
    assert "FastAPI" in result["source"]


def test_handle_predict_and_apply_move_and_presets(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.ui.httpx.post",
        lambda *_a, **_kw: (_ for _ in ()).throw(httpx.ConnectError("offline")),
    )

    board, html, score, rec, valid_txt, probs, status = load_preset("early")
    assert board == PRESET_BOARDS["early"]
    assert score == 0
    assert rec == "-"
    assert "Max Tile: 4" in html

    html_p, rec_p, valid_p, probs_p, status_p = handle_predict(board, True, score)
    assert rec_p in ("UP", "DOWN", "LEFT", "RIGHT")
    assert "Valid moves:" in valid_p
    assert set(probs_p.keys()) == {"UP", "DOWN", "LEFT", "RIGHT"}
    assert "Local PPO" in status_p
    assert "Max Tile: 4" in html_p

    new_board, new_html, new_score, applied_move, _, _, apply_status = handle_apply_move(
        PRESET_BOARDS["mid"], True, 0
    )
    assert applied_move in ("UP", "DOWN", "LEFT", "RIGHT")
    assert new_score >= 0
    assert new_board != PRESET_BOARDS["mid"]
    assert "Applied" in apply_status
    assert "Score:" in new_html
