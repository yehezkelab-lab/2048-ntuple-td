"""Tests for live UI score parsing, bests/ screenshots, fast local mode, and CLI options."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

from src.env_2048 import ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT, ACTION_UP, Env2048
from src.live_ui_agent import (
    BEST_RECORD_FILENAME,
    LiveTk2048App,
    ModelReloader,
    format_duration,
    hold_browser_on_game_over,
    load_best_record,
    parse_args,
    parse_score_text,
    render_board_png,
    resolve_latest_model_path,
    resolve_live_score,
    restart_browser_game,
    run_browser_ui_agent,
    run_fast_local_games,
    save_best_if_record,
)


def _require_playwright():
    return pytest.importorskip(
        "playwright.sync_api",
        reason="Optional 'playwright' package is not installed.",
    )


def _launch_headless_browser_or_skip(pw):
    for channel in ("chrome", "msedge", None):
        try:
            kwargs = {"headless": True}
            if channel is not None:
                kwargs["channel"] = channel
            return pw.chromium.launch(**kwargs)
        except Exception:
            continue
    pytest.skip("Playwright browser binary (Chrome/Edge/Chromium) is not installed.")


def _require_ppo_deps():
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    sb3 = pytest.importorskip("stable_baselines3")
    from src.env_gym_2048 import Gym2048Env

    return Gym2048Env, sb3.PPO


def test_parse_score_text_and_fallback() -> None:
    assert parse_score_text("420") == 420
    assert parse_score_text("SCORE\n1,420") == 1420
    assert parse_score_text("256 +16") == 256
    assert parse_score_text("+8") is None
    assert parse_score_text("") is None
    assert parse_score_text(None) is None

    assert resolve_live_score(dom_score=420, inferred_score=380) == 420
    assert resolve_live_score(dom_score=None, inferred_score=380) == 380
    assert resolve_live_score(dom_score=0, inferred_score=380) == 380
    assert resolve_live_score(dom_score=0, inferred_score=0) == 0


def test_save_best_if_record_saves_only_on_strict_new_high(tmp_path: Path) -> None:
    bests_dir = tmp_path / "bests"
    board = np.array(
        [
            [64, 32, 16, 8],
            [4, 2, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )

    capture_calls = 0

    def _capture(path: Path) -> None:
        nonlocal capture_calls
        capture_calls += 1
        render_board_png(board, score=500, max_tile=64, steps=40, output_path=path)

    # First positive score creates record + PNG.
    shot1 = save_best_if_record(
        score=500,
        max_tile=64,
        steps=40,
        mode="browser",
        capture_fn=_capture,
        bests_dir=bests_dir,
    )
    assert shot1 is not None and shot1.exists()
    assert capture_calls == 1
    assert load_best_record(bests_dir)["best_score"] == 500

    # Equal or lower scores must NOT trigger a screenshot or overwrite the record.
    assert (
        save_best_if_record(
            score=500,
            max_tile=64,
            steps=42,
            mode="browser",
            capture_fn=_capture,
            bests_dir=bests_dir,
        )
        is None
    )
    assert (
        save_best_if_record(
            score=350,
            max_tile=32,
            steps=30,
            mode="browser",
            capture_fn=_capture,
            bests_dir=bests_dir,
        )
        is None
    )
    assert capture_calls == 1

    # Strictly higher score updates best_score.json and writes a new PNG.
    shot2 = save_best_if_record(
        score=1200,
        max_tile=128,
        steps=95,
        mode="tk",
        capture_fn=lambda p: render_board_png(
            board, score=1200, max_tile=128, steps=95, output_path=p
        ),
        bests_dir=bests_dir,
    )
    assert shot2 is not None and shot2.exists()
    assert shot2 != shot1
    record = load_best_record(bests_dir)
    assert record["best_score"] == 1200
    assert record["max_tile"] == 128
    assert (bests_dir / BEST_RECORD_FILENAME).exists()


def test_cli_parse_args_and_fast_local_mode(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.live_ui_agent",
            "--mode",
            "fast",
            "--games",
            "3",
            "--delay",
            "0.0",
            "--lookahead-depth",
            "2",
            "--bests-dir",
            str(tmp_path),
        ],
    )
    args = parse_args()
    assert args.mode == "fast"
    assert args.games == 3
    assert args.delay == 0.0
    assert args.lookahead_depth == 2
    assert args.bests_dir == tmp_path

    Gym2048Env, PPO = _require_ppo_deps()
    env = Gym2048Env(seed=0)
    model = PPO("MlpPolicy", env, verbose=0)
    bests_dir = tmp_path / "bests_fast"
    results = run_fast_local_games(
        model=model,
        games=1,
        lookahead_depth=1,
        seed=7,
        max_steps=12,
        bests_dir=bests_dir,
    )
    assert len(results) == 1
    assert results[0]["steps"] == 12
    assert results[0]["max_tile"] >= 4


def test_model_reloader_hot_reloads_on_newer_checkpoint(monkeypatch, tmp_path: Path) -> None:
    default_ckpt = tmp_path / "ppo_2048.zip"
    best_ckpt = tmp_path / "ppo_2048_best.zip"
    default_ckpt.write_bytes(b"v1")
    os.utime(default_ckpt, (1000.0, 1000.0))

    loaded_calls: list[Path] = []
    monkeypatch.setattr(
        "src.live_ui_agent.load_model",
        lambda path: loaded_calls.append(Path(path)) or f"model:{Path(path).name}:{len(loaded_calls)}",
    )

    reloader = ModelReloader(
        best_model_path=best_ckpt,
        default_model_path=default_ckpt,
    )
    m1, reloaded1 = reloader.get_model()
    assert reloaded1 is True
    assert loaded_calls == [default_ckpt]

    # Same file & mtime -> no reload.
    m2, reloaded2 = reloader.get_model()
    assert reloaded2 is False
    assert m2 == m1

    # Newer best checkpoint appears -> switches and reloads.
    best_ckpt.write_bytes(b"best_v1")
    os.utime(best_ckpt, (2000.0, 2000.0))
    m3, reloaded3 = reloader.get_model()
    assert reloaded3 is True
    assert m3 != m1
    assert loaded_calls[-1] == best_ckpt

    # Modifying best checkpoint mtime -> hot-reloads again.
    os.utime(best_ckpt, (3000.0, 3000.0))
    m4, reloaded4 = reloader.get_model()
    assert reloaded4 is True
    assert m4 != m3


def test_browser_multi_game_restart_and_best_records(monkeypatch, tmp_path: Path) -> None:
    _require_playwright()
    # Simulate a multi-game Playwright browser session without launching Chrome.
    default_ckpt = tmp_path / "ppo_2048.zip"
    best_ckpt = tmp_path / "ppo_2048_best.zip"
    default_ckpt.write_bytes(b"base")
    os.utime(default_ckpt, (1000.0, 1000.0))

    reloaded_paths: list[str] = []
    monkeypatch.setattr(
        "src.live_ui_agent.load_model",
        lambda path: reloaded_paths.append(Path(path).name) or object(),
    )

    class _FakeLocator:
        def __init__(self, page: "_FakePage") -> None:
            self._page = page

        @property
        def first(self) -> "_FakeLocator":
            return self

        def count(self) -> int:
            return 1

        def is_visible(self) -> bool:
            return True

        def click(self) -> None:
            self._page.restart_clicks += 1
            self._page.start_next_game()

    class _FakeKeyboard:
        def __init__(self, page: "_FakePage") -> None:
            self._page = page

        def press(self, key: str) -> None:
            self._page.apply_key(key)

    class _FakePage:
        def __init__(self) -> None:
            self.restart_clicks = 0
            self.screenshots: list[Path] = []
            self.keyboard = _FakeKeyboard(self)
            self._game_idx = -1
            self._step = 0
            # Three short predetermined games: scores 32, 16 (not record), 64 (new record).
            self._plans = [
                (
                    np.array([[2, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64),
                    32,
                ),
                (
                    np.array([[2, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64),
                    16,
                ),
                (
                    np.array([[2, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64),
                    64,
                ),
            ]
            self.board = self._plans[0][0].copy()
            self.score = 0
            self.game_over = False

        def start_next_game(self) -> None:
            self._game_idx += 1
            self._step = 0
            self.board = self._plans[self._game_idx][0].copy()
            self.score = 0
            self.game_over = False
            if self._game_idx == 1:
                # Introduce a newer best checkpoint before game 2 to verify hot-reload.
                best_ckpt.write_bytes(b"newer")
                os.utime(best_ckpt, (2000.0, 2000.0))

        def apply_key(self, key: str) -> None:
            key_to_action = {
                "ArrowUp": ACTION_UP,
                "ArrowDown": ACTION_DOWN,
                "ArrowLeft": ACTION_LEFT,
                "ArrowRight": ACTION_RIGHT,
            }
            action = key_to_action[key]
            next_b, _ = Env2048._simulate_move(self.board, action)
            if not np.array_equal(next_b, self.board):
                self._step += 1
                self.board = next_b
                self.score = self._plans[self._game_idx][1]
                self.game_over = True

        def goto(self, _url: str, **_kw) -> None:
            if self._game_idx == -1:
                self.start_next_game()

        def wait_for_timeout(self, _ms: int) -> None:
            return None

        def is_closed(self) -> bool:
            return False

        def locator(self, _sel: str) -> _FakeLocator:
            return _FakeLocator(self)

        def evaluate(self, script: str, *_args):
            if "querySelector('#game-board" in script:
                return True
            if "window.__agentControl ||" in script:
                return {"paused": False, "delayMs": 0}
            if "const board = [[0,0,0,0]" in script:
                return {
                    "board": self.board.tolist(),
                    "score": self.score,
                    "gameOver": self.game_over,
                    "isLocalGame": True,
                }
            return None

        def screenshot(self, path: str, **_kw) -> None:
            p = Path(path)
            render_board_png(
                self.board,
                score=self.score,
                max_tile=int(self.board.max()),
                steps=self._step,
                output_path=p,
            )
            self.screenshots.append(p)

    fake_page = _FakePage()

    class _FakeBrowser:
        def new_page(self, **_kw) -> _FakePage:
            return fake_page

        def close(self) -> None:
            return None

    class _FakeChromium:
        def launch(self, **_kw) -> _FakeBrowser:
            return _FakeBrowser()

    class _FakePW:
        chromium = _FakeChromium()

        def __enter__(self) -> "_FakePW":
            return self

        def __exit__(self, *_args) -> None:
            return None

    monkeypatch.setattr("playwright.sync_api.sync_playwright", lambda: _FakePW())
    monkeypatch.setattr(
        "src.live_ui_agent.choose_best_valid_action",
        lambda _m, board, **_kw: Env2048.valid_moves_for_board(board)[0],
    )

    bests_dir = tmp_path / "bests"
    reloader = ModelReloader(best_model_path=best_ckpt, default_model_path=default_ckpt)
    results = run_browser_ui_agent(
        reloader=reloader,
        url="http://127.0.0.1:8000/game",
        delay=0.0,
        headless=True,
        games=3,
        bests_dir=bests_dir,
    )

    assert len(results) == 3
    assert [r["score"] for r in results] == [32, 16, 64]
    assert fake_page.restart_clicks == 2
    assert reloaded_paths == ["ppo_2048.zip", "ppo_2048_best.zip"]
    # Screenshots saved for game 1 (32 > 0) and game 3 (64 > 32), NOT game 2 (16 <= 32).
    assert len(fake_page.screenshots) == 2
    assert load_best_record(bests_dir)["best_score"] == 64


def test_run_training_and_browser_cli_and_orchestration(monkeypatch, tmp_path: Path) -> None:
    _require_ppo_deps()
    from src import run_training_and_browser

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.run_training_and_browser",
            "--skip-train",
            "--mode",
            "fast",
            "--games",
            "2",
            "--timesteps",
            "10000",
            "--cycles",
            "2",
            "--bests-dir",
            str(tmp_path),
        ],
    )
    args = run_training_and_browser.parse_args()
    assert args.skip_train is True
    assert args.mode == "fast"
    assert args.games == 2
    assert args.cycles == 2

    called: dict[str, object] = {}
    monkeypatch.setattr(
        run_training_and_browser,
        "run_fast_local_games",
        lambda **kw: called.update(kw) or [],
    )
    run_training_and_browser.main(args)
    assert called["games"] == 2
    assert called["bests_dir"] == tmp_path


def test_browser_auto_dismisses_keep_going_past_2048(monkeypatch, tmp_path: Path) -> None:
    from src.live_ui_agent import dismiss_keep_going_overlay

    _require_playwright()

    class _FakeKeepGoingLocator:
        def __init__(self, page: "_Fake2048Page", selector: str) -> None:
            self._page = page
            self._selector = selector

        @property
        def first(self) -> "_FakeKeepGoingLocator":
            return self

        def count(self) -> int:
            return 1 if (self._page.game_won and "keep-playing" in self._selector) else 0

        def is_visible(self) -> bool:
            return self.count() > 0

        def click(self) -> None:
            self._page.keep_going_clicks += 1
            self._page.game_won = False

    class _FakeKeyboard:
        def __init__(self, page: "_Fake2048Page") -> None:
            self._page = page

        def press(self, _key: str) -> None:
            if self._page.game_won:
                return
            self._page.step += 1
            if self._page.step == 1:
                # Reaching 2048 triggers the 'Keep going' milestone overlay.
                self._page.board[0, 0] = 2048
                self._page.score = 20000
                self._page.game_won = True
            elif self._page.step == 2:
                # Continuing past 2048 merges to 4096 before genuine game over.
                self._page.board[0, 0] = 4096
                self._page.score = 24096
                self._page.game_over = True

    class _Fake2048Page:
        def __init__(self) -> None:
            self.step = 0
            self.score = 0
            self.game_won = False
            self.game_over = False
            self.keep_going_clicks = 0
            self.keyboard = _FakeKeyboard(self)
            self.board = np.array(
                [
                    [1024, 1024, 0, 0],
                    [2, 4, 0, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                ],
                dtype=np.int64,
            )

        def goto(self, _url: str, **_kw) -> None:
            return None

        def wait_for_timeout(self, _ms: int) -> None:
            return None

        def is_closed(self) -> bool:
            return False

        def locator(self, selector: str) -> _FakeKeepGoingLocator:
            return _FakeKeepGoingLocator(self, selector)

        def evaluate(self, script: str, *_args):
            if "querySelector('#game-board" in script:
                return True
            if "window.__agentControl ||" in script:
                return {"paused": False, "delayMs": 0}
            if "const board = [[0,0,0,0]" in script:
                return {
                    "board": self.board.tolist(),
                    "score": self.score,
                    "gameOver": self.game_over,
                    "gameWon": self.game_won,
                    "isLocalGame": False,
                }
            return None

        def screenshot(self, path: str, **_kw) -> None:
            render_board_png(
                self.board,
                score=self.score,
                max_tile=int(self.board.max()),
                steps=self.step,
                output_path=Path(path),
            )

    fake_page = _Fake2048Page()

    class _FakeBrowser:
        def new_page(self, **_kw) -> _Fake2048Page:
            return fake_page

        def close(self) -> None:
            return None

    class _FakeChromium:
        def launch(self, **_kw) -> _FakeBrowser:
            return _FakeBrowser()

    class _FakePW:
        chromium = _FakeChromium()

        def __enter__(self) -> "_FakePW":
            return self

        def __exit__(self, *_args) -> None:
            return None

    monkeypatch.setattr("playwright.sync_api.sync_playwright", lambda: _FakePW())
    monkeypatch.setattr(
        "src.live_ui_agent.choose_best_valid_action",
        lambda _m, _b, **_kw: ACTION_LEFT,
    )

    results = run_browser_ui_agent(
        model=object(),
        url="https://classic.play2048.co/",
        delay=0.0,
        headless=True,
        games=1,
        bests_dir=tmp_path / "bests_2048",
    )
    assert len(results) == 1
    assert fake_page.keep_going_clicks == 1
    assert results[0]["max_tile"] == 4096
    assert results[0]["score"] == 24096
    assert results[0]["noop_attempts"] == 0
    assert dismiss_keep_going_overlay(fake_page) is False


def test_cli_horizon_and_rollouts_aliases(monkeypatch) -> None:
    _require_ppo_deps()
    from src import evaluate

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.live_ui_agent",
            "--mode",
            "fast",
            "--lookahead-depth",
            "4",
            "--horizon",
            "20",
            "--rollouts",
            "8",
        ],
    )
    ui_args = parse_args()
    assert ui_args.lookahead_depth == 4
    assert ui_args.horizon == 20
    assert ui_args.rollouts_per_branch == 8

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.evaluate",
            "--episodes",
            "5",
            "--lookahead-depth",
            "4",
            "--horizon",
            "20",
            "--rollouts",
            "8",
        ],
    )
    eval_args = evaluate.parse_args()
    assert eval_args.lookahead_depth == 4
    assert eval_args.horizon == 20
    assert eval_args.rollouts_per_branch == 8


def test_format_duration_formatting() -> None:
    assert format_duration(0.0) == "0.0s"
    assert format_duration(42.34) == "42.3s"
    assert format_duration(59.96) == "1m 00.0s"
    assert format_duration(66.8) == "1m 06.8s"
    assert format_duration(3661.2) == "1h 01m 01.2s"


def test_per_round_elapsed_time_logging_fast_tk_and_browser(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    Gym2048Env, PPO = _require_ppo_deps()
    env = Gym2048Env(seed=0)
    model = PPO("MlpPolicy", env, verbose=0)

    # Fast local mode logs Time and moves/s and populates elapsed/speed.
    fast_results = run_fast_local_games(
        model=model,
        games=1,
        lookahead_depth=0,
        seed=5,
        max_steps=4,
        bests_dir=tmp_path / "bests_fast",
    )
    fast_out = capsys.readouterr().out
    assert "Time:" in fast_out
    assert "moves/s)" in fast_out
    assert fast_results[0]["elapsed"] > 0.0
    assert "speed" in fast_results[0]

    # Browser mode logs Time and moves/s and populates elapsed/speed.
    _require_playwright()
    monkeypatch.setattr(
        "src.live_ui_agent.choose_best_valid_action",
        lambda _m, _b, **_kw: ACTION_LEFT,
    )

    class _MinPage:
        def goto(self, _u: str, **_kw) -> None:
            return None

        def wait_for_timeout(self, _ms: int) -> None:
            return None

        def is_closed(self) -> bool:
            return False

        def evaluate(self, script: str, *_args):
            if "window.__agentControl ||" in script:
                return {"paused": False, "delayMs": 0}
            if "const board = [[0,0,0,0]" in script:
                return {
                    "board": [
                        [16, 8, 4, 2],
                        [8, 4, 2, 16],
                        [4, 2, 16, 8],
                        [2, 16, 8, 4],
                    ],
                    "score": 120,
                    "gameOver": True,
                    "gameWon": False,
                    "isLocalGame": False,
                }
            return None

        def screenshot(self, path: str, **_kw) -> None:
            render_board_png(
                np.zeros((4, 4), dtype=np.int64),
                score=120,
                max_tile=16,
                steps=0,
                output_path=Path(path),
            )

    class _MinBrowser:
        def new_page(self, **_kw):
            return _MinPage()

        def close(self) -> None:
            return None

    class _MinChromium:
        def launch(self, **_kw):
            return _MinBrowser()

    class _MinPW:
        chromium = _MinChromium()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    monkeypatch.setattr("playwright.sync_api.sync_playwright", lambda: _MinPW())
    browser_results = run_browser_ui_agent(
        model=model,
        url="https://classic.play2048.co/",
        delay=0.0,
        headless=True,
        games=1,
        bests_dir=tmp_path / "bests_browser",
    )
    browser_out = capsys.readouterr().out
    assert "Time:" in browser_out
    assert "moves/s)" in browser_out
    assert browser_results[0]["elapsed"] > 0.0

    # Tk mode logs Time and moves/s on finish.
    app = LiveTk2048App(
        model=model,
        delay=0.0,
        lookahead_depth=0,
        seed=0,
        max_steps=0,
        auto_close=True,
        bests_dir=tmp_path / "bests_tk",
    )
    app.run()
    tk_out = capsys.readouterr().out
    assert "Tk Live UI finished ->" in tk_out
    assert "Time:" in tk_out
    assert "moves/s)" in tk_out
    assert app.last_elapsed > 0.0


def test_live_ui_defaults_to_best_checkpoint_respects_model_flag_and_logs(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    Gym2048Env, PPO = _require_ppo_deps()
    env = Gym2048Env(seed=0)
    real_model = PPO("MlpPolicy", env, verbose=0)

    default_ckpt = tmp_path / "ppo_2048.zip"
    best_ckpt = tmp_path / "ppo_2048_best.zip"
    default_ckpt.write_bytes(b"default")

    # 1. Resolution prefers best when available, honors explicit path (even default_ckpt!).
    assert (
        resolve_latest_model_path(
            None, best_model_path=best_ckpt, default_model_path=default_ckpt
        )
        == default_ckpt
    )
    best_ckpt.write_bytes(b"best")
    assert (
        resolve_latest_model_path(
            None, best_model_path=best_ckpt, default_model_path=default_ckpt
        )
        == best_ckpt
    )
    assert (
        resolve_latest_model_path(
            default_ckpt, best_model_path=best_ckpt, default_model_path=default_ckpt
        )
        == default_ckpt
    )

    # 2. CLI --model alias parses into model_path.
    monkeypatch.setattr(
        sys,
        "argv",
        ["src.live_ui_agent", "--mode", "fast", "--model", str(default_ckpt)],
    )
    parsed = parse_args()
    assert parsed.model_path == default_ckpt

    # 3. Fast, Browser, and Tk modes load best_ckpt via ModelReloader and log exact path.
    loaded_paths: list[Path] = []
    monkeypatch.setattr(
        "src.live_ui_agent.load_model",
        lambda path: loaded_paths.append(Path(path)) or real_model,
    )

    fast_reloader = ModelReloader(best_model_path=best_ckpt, default_model_path=default_ckpt)
    run_fast_local_games(
        reloader=fast_reloader,
        games=1,
        lookahead_depth=0,
        seed=1,
        max_steps=3,
        bests_dir=tmp_path / "bests_f",
    )
    fast_out = capsys.readouterr().out
    assert f"Loaded checkpoint for game 1: {best_ckpt}" in fast_out

    tk_reloader = ModelReloader(best_model_path=best_ckpt, default_model_path=default_ckpt)
    app = LiveTk2048App(
        reloader=tk_reloader,
        delay=0.0,
        lookahead_depth=0,
        seed=1,
        max_steps=0,
        auto_close=True,
        bests_dir=tmp_path / "bests_t",
    )
    app.run()
    tk_out = capsys.readouterr().out
    assert f"Loaded checkpoint for tk UI: {best_ckpt}" in tk_out

    _require_playwright()
    monkeypatch.setattr(
        "src.live_ui_agent.choose_best_valid_action",
        lambda _m, _b, **_kw: ACTION_LEFT,
    )

    class _MinPage:
        def goto(self, _u: str, **_kw) -> None:
            return None

        def wait_for_timeout(self, _ms: int) -> None:
            return None

        def is_closed(self) -> bool:
            return False

        def evaluate(self, script: str, *_args):
            if "window.__agentControl ||" in script:
                return {"paused": False, "delayMs": 0}
            if "const board = [[0,0,0,0]" in script:
                return {
                    "board": [
                        [16, 8, 4, 2],
                        [8, 4, 2, 16],
                        [4, 2, 16, 8],
                        [2, 16, 8, 4],
                    ],
                    "score": 120,
                    "gameOver": True,
                    "gameWon": False,
                    "isLocalGame": False,
                }
            return None

        def screenshot(self, path: str, **_kw) -> None:
            render_board_png(
                np.zeros((4, 4), dtype=np.int64),
                score=120,
                max_tile=16,
                steps=0,
                output_path=Path(path),
            )

    class _MinBrowser:
        def new_page(self, **_kw):
            return _MinPage()

        def close(self) -> None:
            return None

    class _MinChromium:
        def launch(self, **_kw):
            return _MinBrowser()

    class _MinPW:
        chromium = _MinChromium()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    monkeypatch.setattr("playwright.sync_api.sync_playwright", lambda: _MinPW())
    browser_reloader = ModelReloader(best_model_path=best_ckpt, default_model_path=default_ckpt)
    run_browser_ui_agent(
        reloader=browser_reloader,
        url="https://classic.play2048.co/",
        delay=0.0,
        headless=True,
        games=1,
        bests_dir=tmp_path / "bests_b",
    )
    browser_out = capsys.readouterr().out
    assert f"Loaded checkpoint for game 1: {best_ckpt}" in browser_out
    assert loaded_paths == [best_ckpt, best_ckpt, best_ckpt]


def test_fast_mode_end_of_game_diagnostics_and_ppo_endgame_scale_cli(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    Gym2048Env, PPO = _require_ppo_deps()
    env = Gym2048Env(seed=0)
    model = PPO("MlpPolicy", env, verbose=0)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.live_ui_agent",
            "--mode",
            "fast",
            "--games",
            "2",
            "--ppo-endgame-scale",
            "0.25",
        ],
    )
    args = parse_args()
    assert args.ppo_endgame_scale == 0.25

    captured_scales: list[float] = []
    monkeypatch.setattr(
        "src.live_ui_agent.choose_best_valid_action",
        lambda _m, b, **kw: (
            captured_scales.append(float(kw.get("ppo_endgame_scale", 1.0)))
            or Env2048.valid_moves_for_board(b)[0]
        ),
    )

    fast_results = run_fast_local_games(
        model=model,
        games=1,
        lookahead_depth=0,
        ppo_endgame_scale=0.25,
        seed=3,
        max_steps=5,
        bests_dir=tmp_path / "bests_diag",
    )
    fast_out = capsys.readouterr().out
    assert "Max Tile:" in fast_out
    assert "2nd Max:" in fast_out
    assert "Empty:" in fast_out
    assert "Corner:" in fast_out
    assert "Moves:" in fast_out
    assert fast_results[0]["steps"] == 5
    assert fast_results[0]["second_max_tile"] >= 0
    assert 0 <= fast_results[0]["empty_cells"] <= 16
    assert "in_corner" in fast_results[0]
    assert "top_left_corner" in fast_results[0]
    assert "corner_position" in fast_results[0]
    assert "boost_8192_steps" in fast_results[0]
    assert captured_scales and all(s == 0.25 for s in captured_scales)

    # When diagnostics report search_boost_8192, fast mode prints indicator & records boost steps.
    def _fake_choose_boost(_m, b, **kw):
        diag_out = kw.get("diagnostics_out")
        if diag_out is not None:
            diag_out.update(
                {
                    "search_boost_8192": True,
                    "effective_depth": 7,
                    "beam_width": 4,
                    "effective_rollouts": 14,
                    "effective_horizon": 28,
                }
            )
        return Env2048.valid_moves_for_board(b)[0]

    monkeypatch.setattr("src.live_ui_agent.choose_best_valid_action", _fake_choose_boost)
    boosted_res = run_fast_local_games(
        model=model,
        games=1,
        lookahead_depth=4,
        seed=3,
        max_steps=3,
        bests_dir=tmp_path / "bests_boost",
    )
    boost_out = capsys.readouterr().out
    assert "[8192+ Search Boost] Game 1 active" in boost_out
    assert "[8192+ Deep Boost]" not in boost_out
    assert "8192+ Boost: 3 moves" in boost_out
    assert "Deep Boost:" not in boost_out
    assert boosted_res[0]["boost_8192_steps"] == 3
    assert boosted_res[0]["deep_boost_8192_steps"] == 0

    # Tight >= 8192 deep boost (depth >= 7, rollouts >= 20) logs once and tracks deep_boost_8192_steps separately.
    step_calls = 0

    def _fake_choose_deep_boost(_m, b, **kw):
        nonlocal step_calls
        step_calls += 1
        diag_out = kw.get("diagnostics_out")
        if diag_out is not None:
            if step_calls == 1:
                # First move: standard 8192+ boost only.
                diag_out.update(
                    {
                        "search_boost_8192": True,
                        "deep_boost_8192": False,
                        "effective_depth": 6,
                        "beam_width": 4,
                        "effective_rollouts": 14,
                        "effective_horizon": 28,
                    }
                )
            else:
                # Remaining moves: tight 8192+ deep boost (depth=7, rollouts=20, horizon=32).
                diag_out.update(
                    {
                        "search_boost_8192": True,
                        "deep_boost_8192": True,
                        "effective_depth": 7,
                        "beam_width": 4,
                        "effective_rollouts": 20,
                        "effective_horizon": 32,
                    }
                )
        return Env2048.valid_moves_for_board(b)[0]

    monkeypatch.setattr("src.live_ui_agent.choose_best_valid_action", _fake_choose_deep_boost)
    deep_res = run_fast_local_games(
        model=model,
        games=1,
        lookahead_depth=4,
        seed=3,
        max_steps=3,
        bests_dir=tmp_path / "bests_deep_boost",
    )
    deep_out = capsys.readouterr().out
    assert deep_out.count("[8192+ Search Boost] Game 1 active") == 1
    assert (
        deep_out.count(
            "[8192+ Deep Boost] Game 1 active (depth=7, beam=4, rollouts=20, horizon=32)"
        )
        == 1
    )
    assert "8192+ Boost: 3 moves" in deep_out
    assert "Deep Boost: 2 moves" in deep_out
    assert deep_res[0]["boost_8192_steps"] == 3
    assert deep_res[0]["deep_boost_8192_steps"] == 2


def test_browser_board_only_screenshot_on_8192_hides_overlay_and_stops(
    monkeypatch, tmp_path: Path
) -> None:
    _require_playwright()
    # 1. CLI flags parse cleanly with expected defaults and overrides.
    monkeypatch.setattr(sys, "argv", ["src.live_ui_agent", "--mode", "browser"])
    default_args = parse_args()
    assert default_args.screenshot_tile == 8192
    assert default_args.stop_on_screenshot is False

    shots_dir = tmp_path / "screenshots"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.live_ui_agent",
            "--mode",
            "browser",
            "--screenshot-tile",
            "8192",
            "--screenshots-dir",
            str(shots_dir),
            "--stop-on-screenshot",
        ],
    )
    custom_args = parse_args()
    assert custom_args.screenshot_tile == 8192
    assert custom_args.screenshots_dir == shots_dir
    assert custom_args.stop_on_screenshot is True

    # 2. Browser mode hides overlays, screenshots ONLY the board container locator,
    # saves screenshots/board_8192_<timestamp>.png, and stops immediately when requested.
    events: list[str] = []

    class _FakeBoardLocator:
        def __init__(self, selector: str, page: "_Fake8192Page") -> None:
            self._selector = selector
            self._page = page

        @property
        def first(self) -> "_FakeBoardLocator":
            return self

        def count(self) -> int:
            return 1 if self._selector in ("#game-board", ".game-container") else 0

        def is_visible(self) -> bool:
            return self.count() > 0

        def screenshot(self, path: str) -> None:
            assert self._page.overlay_hidden is True
            p = Path(path)
            p.write_bytes(b"FAKE_PNG_BOARD_ONLY")
            events.append(f"locator.screenshot:{self._selector}:{p.name}")
            self._page.board_shots.append(p)

    class _FakeKeyboard:
        def __init__(self, page: "_Fake8192Page") -> None:
            self._page = page

        def press(self, _key: str) -> None:
            # Merging 4096 + 4096 -> 8192 on first move, with a Try Again overlay also active.
            self._page.board = np.array(
                [
                    [8192, 1024, 512, 256],
                    [128, 64, 32, 16],
                    [8, 4, 2, 4],
                    [2, 8, 4, 2],
                ],
                dtype=np.int64,
            )
            self._page.score = 132000
            self._page.game_over = True

    class _Fake8192Page:
        def __init__(self) -> None:
            self.keyboard = _FakeKeyboard(self)
            self.overlay_hidden = False
            self.board_shots: list[Path] = []
            self.full_page_shots: list[Path] = []
            self.board = np.array(
                [
                    [4096, 4096, 512, 256],
                    [128, 64, 32, 16],
                    [8, 4, 2, 0],
                    [2, 0, 0, 0],
                ],
                dtype=np.int64,
            )
            self.score = 123808
            self.game_over = False

        def goto(self, _url: str, **_kw) -> None:
            return None

        def wait_for_timeout(self, _ms: int) -> None:
            return None

        def is_closed(self) -> bool:
            return False

        def locator(self, selector: str) -> _FakeBoardLocator:
            return _FakeBoardLocator(selector, self)

        def evaluate(self, script: str, *_args):
            if "window.__hiddenOverlaysBackup = hidden" in script:
                self.overlay_hidden = True
                events.append("hide_overlays")
                return 1
            if "window.__hiddenOverlaysBackup = []" in script:
                self.overlay_hidden = False
                events.append("restore_overlays")
                return 1
            if "querySelector('#game-board" in script:
                return True
            if "window.__agentControl ||" in script:
                return {"paused": False, "delayMs": 0}
            if "const board = [[0,0,0,0]" in script:
                return {
                    "board": self.board.tolist(),
                    "score": self.score,
                    "gameOver": self.game_over,
                    "isLocalGame": True,
                }
            return None

        def screenshot(self, path: str, **_kw) -> None:
            p = Path(path)
            p.write_bytes(b"FAKE_PNG_BEST")
            self.full_page_shots.append(p)

    fake_page = _Fake8192Page()

    class _FakeBrowser:
        def new_page(self, **_kw) -> _Fake8192Page:
            return fake_page

        def close(self) -> None:
            return None

    class _FakeChromium:
        def launch(self, **_kw) -> _FakeBrowser:
            return _FakeBrowser()

    class _FakePW:
        chromium = _FakeChromium()

        def __enter__(self) -> "_FakePW":
            return self

        def __exit__(self, *_args) -> None:
            return None

    monkeypatch.setattr("playwright.sync_api.sync_playwright", lambda: _FakePW())
    monkeypatch.setattr(
        "src.live_ui_agent.choose_best_valid_action",
        lambda _m, _b, **_kw: ACTION_LEFT,
    )

    results = run_browser_ui_agent(
        model=object(),
        url="http://127.0.0.1:8000/game",
        delay=0.0,
        headless=True,
        games=5,  # Must stop after game 1 due to stop_on_screenshot=True.
        bests_dir=tmp_path / "bests_8192",
        screenshot_tile=8192,
        screenshots_dir=shots_dir,
        stop_on_screenshot=True,
    )

    assert len(results) == 1
    assert len(fake_page.board_shots) == 1
    captured = fake_page.board_shots[0]
    assert captured.exists()
    assert captured.parent == shots_dir
    assert captured.name.startswith("board_8192_")
    assert captured.suffix == ".png"
    assert results[0]["board_screenshot"] == str(captured)
    assert events == [
        "hide_overlays",
        f"locator.screenshot:#game-board:{captured.name}",
        "restore_overlays",
    ]
    assert fake_page.overlay_hidden is False


def test_render_board_png_2x_showcase_and_best_record_rerender(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    from PIL import Image

    from src.live_ui_agent import render_best_showcase

    board_32k = np.array(
        [
            [32768, 16384, 8192, 4096],
            [2048, 1024, 512, 256],
            [128, 64, 32, 16],
            [8, 4, 2, 0],
        ],
        dtype=np.int64,
    )
    direct_out = tmp_path / "direct_showcase.png"
    render_board_png(
        board_32k,
        score=543210,
        max_tile=32768,
        steps=18420,
        output_path=direct_out,
    )
    assert direct_out.exists()
    with Image.open(direct_out) as im:
        assert im.size == (1080, 1320)
        # Top-left background pixel uses classic #faf8ef warm cream.
        assert im.getpixel((10, 10)) == (250, 248, 239)
        # Bottom-right board cell (val=0) uses classic #cdc1b4 empty tile fill.
        assert im.getpixel((900, 1130)) == (205, 193, 180)
        # Top-left tile cell (val=32768) uses dark super-tile background near edge.
        assert im.getpixel((105, 330))[0] < 40

    # When best_score.json has no saved 'board', render_best_showcase degrades cleanly.
    bests_dir = tmp_path / "bests"
    bests_dir.mkdir(parents=True, exist_ok=True)
    (bests_dir / BEST_RECORD_FILENAME).write_text(
        '{"best_score": 1000, "max_tile": 128, "steps": 50}',
        encoding="utf-8",
    )
    missing_res = render_best_showcase(
        bests_dir=bests_dir, output_path=tmp_path / "should_not_exist.png"
    )
    assert missing_res is None
    assert "No saved 'board' matrix" in capsys.readouterr().out

    # Saving with board= persists 'board' into best_score.json and enables showcase re-rendering.
    saved = save_best_if_record(
        score=543210,
        max_tile=32768,
        steps=18420,
        mode="fast",
        capture_fn=lambda p: render_board_png(
            board_32k, score=543210, max_tile=32768, steps=18420, output_path=p
        ),
        bests_dir=bests_dir,
        board=board_32k,
    )
    assert saved is not None and saved.exists()
    record = load_best_record(bests_dir)
    assert record["board"] == board_32k.tolist()

    # CLI flags --render-showcase and --showcase-path parse cleanly.
    showcase_out = tmp_path / "screenshots" / "github_best_showcase.png"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.live_ui_agent",
            "--render-showcase",
            "--showcase-path",
            str(showcase_out),
        ],
    )
    parsed = parse_args()
    assert parsed.render_showcase is True
    assert parsed.showcase_path == showcase_out

    # Original 2048 template keeps authentic heading/intro/button and shows score/best only (no max_tile/steps).
    from src.live_ui_agent import DEFAULT_ORIGINAL_2048_TEMPLATE

    html_src = DEFAULT_ORIGINAL_2048_TEMPLATE.read_text(encoding="utf-8")
    assert '<h1 class="title">2048</h1>' in html_src
    assert '<p class="game-intro">Join the numbers and get to the <strong>2048 tile!</strong></p>' in html_src
    assert '<a class="restart-button">New Game</a>' in html_src
    assert "max_tile" not in html_src and "steps" not in html_src

    _require_playwright()
    try:
        rendered = render_best_showcase(bests_dir=bests_dir, output_path=showcase_out)
    except RuntimeError as exc:
        pytest.skip(f"Playwright browser unavailable: {exc}")
    showcase_cli_out = capsys.readouterr().out
    assert rendered == showcase_out
    assert showcase_out.exists()
    assert "Score: 543,210 | Max Tile: 32768 | Steps: 18,420" in showcase_cli_out
    with Image.open(showcase_out) as im2:
        # Headless Playwright renders 580x740 at device_scale_factor=2 -> 1160x1480 with #faf8ef background.
        assert im2.width == 1160 and im2.height >= 1400
        assert im2.getpixel((10, 10))[:3] == (250, 248, 239)


def test_tile_131072_css_and_milestone_snapshots_preserve_best_record(
    monkeypatch, tmp_path: Path
) -> None:
    import json

    from src.live_ui_agent import (
        DEFAULT_ORIGINAL_2048_TEMPLATE,
        MILESTONE_TILES,
        save_milestone_if_new,
    )

    assert MILESTONE_TILES == (32768, 65536, 131072)

    # 1. Verify .tile.tile-131072 .tile-inner CSS rule and non-overflowing computed style in Chromium when available.
    css_path = DEFAULT_ORIGINAL_2048_TEMPLATE.parent / "style" / "main.css"
    css_text = css_path.read_text(encoding="utf-8")
    assert ".tile.tile-131072 .tile-inner" in css_text
    assert "font-size: 22px;" in css_text

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        sync_playwright = None  # type: ignore[assignment]

    if sync_playwright is not None:
        with sync_playwright() as pw:
            browser = None
            for channel in ("chrome", "msedge", None):
                try:
                    kwargs = {"headless": True}
                    if channel is not None:
                        kwargs["channel"] = channel
                    browser = pw.chromium.launch(**kwargs)
                    break
                except Exception:
                    continue
            if browser is not None:
                try:
                    page = browser.new_page(viewport={"width": 580, "height": 740})
                    page.goto(DEFAULT_ORIGINAL_2048_TEMPLATE.resolve().as_uri(), wait_until="load")
                    page.evaluate(
                        "(payload) => window.renderState(payload)",
                        {
                            "board": [
                                [131072, 65536, 32768, 16384],
                                [8192, 4096, 2048, 1024],
                                [512, 256, 128, 64],
                                [32, 16, 8, 4],
                            ],
                            "score": 1950000,
                            "best": 1950000,
                        },
                    )
                    metrics = page.evaluate(
                        """() => {
                          const el = document.querySelector(".tile.tile-131072 .tile-inner");
                          const cs = getComputedStyle(el);
                          return {
                            fontSize: cs.fontSize,
                            scrollWidth: el.scrollWidth,
                            clientWidth: el.clientWidth,
                            scoreText: document.getElementById("score-value").textContent,
                            bestText: document.getElementById("best-value").textContent,
                          };
                        }"""
                    )
                    assert metrics["fontSize"] == "22px"
                    assert metrics["scrollWidth"] <= metrics["clientWidth"]
                    assert metrics["scoreText"] == "1950000"
                    assert metrics["bestText"] == "1950000"
                finally:
                    browser.close()

    # 2. Milestone snapshots save JSON/PNG under bests/milestones/ without overwriting best_score.json.
    bests_dir = tmp_path / "bests"
    bests_dir.mkdir(parents=True, exist_ok=True)
    best_record_path = bests_dir / BEST_RECORD_FILENAME
    original_best = {
        "best_score": 999999,
        "max_tile": 16384,
        "steps": 40000,
        "mode": "fast",
    }
    best_record_path.write_text(json.dumps(original_best, indent=2), encoding="utf-8")

    b32 = np.array(
        [
            [32768, 8192, 2048, 512],
            [256, 128, 64, 32],
            [16, 8, 4, 2],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    saved_32 = save_milestone_if_new(
        b32, score=410000, max_tile=32768, steps=17100, mode="fast", bests_dir=bests_dir
    )
    assert len(saved_32) == 1
    m32_json = bests_dir / "milestones" / "milestone_32768.json"
    m32_png = bests_dir / "milestones" / "milestone_32768.png"
    assert m32_json.exists() and m32_png.exists()
    m32_data = json.loads(m32_json.read_text(encoding="utf-8"))
    assert m32_data["max_tile"] == 32768
    assert m32_data["score"] == 410000
    assert m32_data["steps"] == 17100
    assert m32_data["board"] == b32.tolist()
    # best_score.json must NOT be overwritten when 410000 <= 999999.
    assert json.loads(best_record_path.read_text(encoding="utf-8")) == original_best

    # Second reach of 32768 does not overwrite first milestone snapshot.
    saved_32_again = save_milestone_if_new(
        b32, score=420000, max_tile=32768, steps=17500, mode="fast", bests_dir=bests_dir
    )
    assert saved_32_again == []
    assert json.loads(m32_json.read_text(encoding="utf-8"))["score"] == 410000

    # Reaching 65536 and 131072 creates their respective milestone files cleanly.
    b65 = b32.copy()
    b65[0, 0] = 65536
    assert len(
        save_milestone_if_new(
            b65, score=850000, max_tile=65536, steps=31000, mode="browser", bests_dir=bests_dir
        )
    ) == 1
    assert (bests_dir / "milestones" / "milestone_65536.json").exists()
    assert (bests_dir / "milestones" / "milestone_65536.png").exists()

    b131 = b32.copy()
    b131[0, 0] = 131072
    assert len(
        save_milestone_if_new(
            b131, score=1900000, max_tile=131072, steps=62000, mode="fast", bests_dir=bests_dir
        )
    ) == 1
    assert (bests_dir / "milestones" / "milestone_131072.json").exists()
    assert (bests_dir / "milestones" / "milestone_131072.png").exists()
    # best_score.json still only updates on strict new score records.
    assert json.loads(best_record_path.read_text(encoding="utf-8")) == original_best

    # 3. Verify run_fast_local_games triggers milestone snapshot mid-game without overwriting best_score.json.
    fast_bests = tmp_path / "fast_bests"
    fast_bests.mkdir(parents=True, exist_ok=True)
    (fast_bests / BEST_RECORD_FILENAME).write_text(
        json.dumps({"best_score": 500000, "max_tile": 16384, "steps": 20000}),
        encoding="utf-8",
    )

    def _reset_to_mergeable_32k(self, seed=None):  # noqa: ARG001
        self.score = 300000
        self.board = np.array(
            [
                [16384, 16384, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            dtype=np.int64,
        )
        return self.board.copy()

    monkeypatch.setattr(Env2048, "reset", _reset_to_mergeable_32k)
    monkeypatch.setattr(
        "src.live_ui_agent.choose_best_valid_action",
        lambda _m, _b, **_kw: ACTION_LEFT,
    )
    run_fast_local_games(
        model=object(),
        games=1,
        lookahead_depth=0,
        max_steps=1,
        bests_dir=fast_bests,
    )
    fast_m32 = fast_bests / "milestones" / "milestone_32768.json"
    assert fast_m32.exists()
    assert (fast_bests / "milestones" / "milestone_32768.png").exists()
    assert json.loads(fast_m32.read_text(encoding="utf-8"))["score"] == 332768
    assert load_best_record(fast_bests)["best_score"] == 500000


def test_clean_board_only_screenshot_renders_without_overlays(tmp_path: Path) -> None:
    from PIL import Image
    from src.live_ui_agent import render_original_board_only_png

    board = np.array(
        [
            [16384, 8192, 4096, 2048],
            [1024, 512, 256, 128],
            [64, 32, 16, 8],
            [4, 2, 0, 0],
        ],
        dtype=np.int64,
    )
    out = render_original_board_only_png(
        board,
        score=366280,
        best_score=366280,
        output_path=tmp_path / "board_16384_clean.png",
    )
    assert out.exists() and out.stat().st_size > 1000
    with Image.open(out) as im:
        # Clean square 4x4 board container (no extra tall header or browser chrome).
        assert im.width == im.height >= 400

    from src.live_ui_agent import _save_board_png_to_dirs

    bests_dir = tmp_path / "bests_hi"
    shots_dir = tmp_path / "shots_hi"
    saved_primary = _save_board_png_to_dirs(
        board,
        prefix="board_record_366280_max_16384",
        score=366280,
        best_score=366280,
        bests_dir=bests_dir,
        screenshots_dir=shots_dir,
    )
    assert saved_primary.exists() and saved_primary.parent == shots_dir
    mirrored = list((bests_dir / "screenshots").glob("board_record_366280_max_16384_*.png"))
    assert len(mirrored) == 1 and mirrored[0].stat().st_size == saved_primary.stat().st_size

    # Sub-32768 milestones do not mirror into <bests-dir>/screenshots/.
    _save_board_png_to_dirs(
        board,
        prefix="board_16384",
        score=290000,
        best_score=366280,
        bests_dir=bests_dir,
        screenshots_dir=shots_dir,
        mirror_to_bests=False,
    )
    assert list((bests_dir / "screenshots").glob("board_16384_*.png")) == []


def test_live_browser_game_html_matches_original_score_best_and_intro() -> None:
    game_html = Path(__file__).resolve().parent.parent / "app" / "static" / "game.html"
    html_text = game_html.read_text(encoding="utf-8")

    assert "Use Arrow Keys or launch the Live UI Agent" not in html_text
    assert "Max Tile" not in html_text
    assert "max-tile-value" not in html_text
    assert "Join the numbers and get to the <strong>2048 tile!</strong>" in html_text
    assert '<div class="score-label">Score</div>' in html_text
    assert '<div class="score-label">Best</div>' in html_text

    pw_api = _require_playwright()
    with pw_api.sync_playwright() as pw:
        browser = _launch_headless_browser_or_skip(pw)
        try:
            page = browser.new_page(viewport={"width": 640, "height": 760})
            page.goto(game_html.resolve().as_uri(), wait_until="load")
            labels = page.evaluate(
                "() => Array.from(document.querySelectorAll('.score-label')).map((e) => e.textContent.trim())"
            )
            assert labels == ["Score", "Best"]
            intro = page.locator(".toolbar span").inner_text().strip()
            assert intro == "Join the numbers and get to the 2048 tile!"
        finally:
            browser.close()


def test_choose_adaptive_depth_and_cli_flag(monkeypatch) -> None:
    from src.live_ui_agent import choose_adaptive_depth, choose_best_valid_action

    # 1. Sparse board (> 5 empty cells): stays at base_depth even with 16384.
    sparse_board = np.array(
        [
            [16384, 8192, 4096, 2048],
            [1024, 512, 256, 0],
            [128, 64, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    assert int(np.sum(sparse_board == 0)) == 7
    assert choose_adaptive_depth(sparse_board, base_depth=4, max_depth=6) == 4

    # 2. Medium tight board (4..5 empty cells, or <=3 empty below 16384): base_depth + 1.
    medium_5_empty = np.array(
        [
            [4096, 2048, 1024, 512],
            [256, 128, 64, 32],
            [16, 8, 4, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    assert int(np.sum(medium_5_empty == 0)) == 5
    assert choose_adaptive_depth(medium_5_empty, base_depth=4, max_depth=6) == 5

    tight_below_16k = np.array(
        [
            [8192, 4096, 2048, 1024],
            [512, 256, 128, 64],
            [32, 16, 8, 4],
            [2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    assert int(np.sum(tight_below_16k == 0)) == 3
    assert choose_adaptive_depth(tight_below_16k, base_depth=4, max_depth=6) == 5

    # 3. Very tight 16384+ board (<= 3 empty cells and max_tile >= 16384): min(base_depth + 2, max_depth).
    tight_16k = np.array(
        [
            [16384, 8192, 4096, 2048],
            [1024, 512, 256, 128],
            [64, 32, 16, 8],
            [4, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    assert int(np.sum(tight_16k == 0)) == 3
    assert choose_adaptive_depth(tight_16k, base_depth=4, max_depth=6) == 6
    assert choose_adaptive_depth(tight_16k, base_depth=3, max_depth=6) == 5
    assert choose_adaptive_depth(tight_16k, base_depth=5, max_depth=6) == 6
    assert choose_adaptive_depth(tight_16k, base_depth=0, max_depth=6) == 0

    # Explicit 4-argument form choose_adaptive_depth(board, base_depth, empty_cells, max_tile).
    assert choose_adaptive_depth(sparse_board, 4, 8, 2048) == 4
    assert choose_adaptive_depth(sparse_board, 4, 5, 4096) == 5
    assert choose_adaptive_depth(sparse_board, 4, 2, 16384) == 6

    # 4. CLI flag defaults to False and parses --adaptive-depth as True.
    monkeypatch.setattr(sys, "argv", ["src.live_ui_agent", "--mode", "fast"])
    assert parse_args().adaptive_depth is False
    monkeypatch.setattr(
        sys, "argv", ["src.live_ui_agent", "--mode", "fast", "--adaptive-depth"]
    )
    assert parse_args().adaptive_depth is True

    # 5. Routing honors adaptive_depth=False (unchanged) vs True (uses choose_adaptive_depth).
    seen_depths: list[int] = []

    class _DummyNtuple:
        def select_best_move_bitboard(self, _bb, *, depth: int = 3, **_kw):
            seen_depths.append(depth)
            return ACTION_LEFT, 1.0

    dummy = _DummyNtuple()
    choose_best_valid_action(
        None,
        tight_16k,
        lookahead_depth=4,
        evaluator="ntuple",
        ntuple_evaluator=dummy,
        adaptive_depth=False,
    )
    choose_best_valid_action(
        None,
        tight_16k,
        lookahead_depth=4,
        evaluator="ntuple",
        ntuple_evaluator=dummy,
        adaptive_depth=True,
    )
    assert seen_depths == [4, 6]


def test_tk_ui_runs_with_ntuple_without_ppo_model(tmp_path: Path) -> None:
    from src.ntuple_td import NTupleTDEvaluator

    weights_path = tmp_path / "dummy_ntuple.npz"
    NTupleTDEvaluator().save(weights_path)
    missing_ppo_reloader = ModelReloader(
        best_model_path=tmp_path / "missing_best.zip",
        default_model_path=tmp_path / "missing_default.zip",
    )
    app = LiveTk2048App(
        reloader=missing_ppo_reloader,
        delay=0.0,
        lookahead_depth=2,
        evaluator="ntuple",
        ntuple_weights_path=weights_path,
        ntuple_endgame_16384=True,
        adaptive_depth=True,
        seed=0,
        max_steps=0,
        auto_close=True,
        bests_dir=tmp_path / "bests_tk_ntuple",
    )
    result = app.run()
    assert result["steps"] == 0
    assert app.model is None
    assert app.evaluator == "ntuple"


def test_browser_mode_missing_playwright_gives_clear_message(
    monkeypatch, tmp_path: Path
) -> None:
    from src.ntuple_td import NTupleTDEvaluator

    weights_path = tmp_path / "dummy_ntuple.npz"
    NTupleTDEvaluator().save(weights_path)
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)

    with pytest.raises(RuntimeError) as exc_info:
        run_browser_ui_agent(
            evaluator="ntuple",
            ntuple_weights_path=weights_path,
            games=1,
            bests_dir=tmp_path / "bests_missing_pw",
        )
    msg = str(exc_info.value)
    assert "pip install playwright" in msg
    assert "python -m playwright install chromium" in msg
    assert "--mode tk" in msg


def test_hold_on_game_over_cli_and_helper(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["src.live_ui_agent", "--mode", "browser"])
    default_args = parse_args()
    assert default_args.hold_on_game_over is True
    assert default_args.auto_close is False

    monkeypatch.setattr(
        sys, "argv", ["src.live_ui_agent", "--mode", "browser", "--no-hold-on-game-over"]
    )
    assert parse_args().hold_on_game_over is False

    monkeypatch.setattr(
        sys, "argv", ["src.live_ui_agent", "--mode", "browser", "--hold-on-game-over"]
    )
    assert parse_args().hold_on_game_over is True

    # Helper polls wait_for_timeout until page.is_closed() becomes True.
    class _PollPage:
        def __init__(self) -> None:
            self.waits = 0

        def is_closed(self) -> bool:
            return self.waits >= 3

        def wait_for_timeout(self, ms: int) -> None:
            assert ms == 50
            self.waits += 1

    poll_page = _PollPage()
    hold_browser_on_game_over(poll_page, poll_ms=50)
    assert poll_page.waits == 3
    assert "Game Over screen held open" in capsys.readouterr().out

    # Helper exits gracefully if Playwright raises TargetClosed-like error on close.
    class _ClosingErrorPage:
        def is_closed(self) -> bool:
            return False

        def wait_for_timeout(self, _ms: int) -> None:
            raise RuntimeError("Target page, context or browser has been closed")

    hold_browser_on_game_over(_ClosingErrorPage(), poll_ms=10)


def test_run_browser_ui_agent_hold_on_game_over_modes(monkeypatch, tmp_path: Path) -> None:
    _require_playwright()
    from src.ntuple_td import NTupleTDEvaluator

    weights_path = tmp_path / "dummy_ntuple.npz"
    NTupleTDEvaluator().save(weights_path)

    board_state = [
        [2, 4, 8, 16],
        [32, 64, 128, 256],
        [512, 1024, 2, 4],
        [8, 16, 32, 64],
    ]

    class _FakePage:
        def is_closed(self) -> bool:
            return False

        def goto(self, *_a, **_kw) -> None:
            pass

        def wait_for_timeout(self, *_a, **_kw) -> None:
            pass

        def evaluate(self, script: str, *_args):
            if "document.querySelector('#game-board" in script:
                return True
            if "window.__agentControl" in script:
                return {"delayMs": 0, "paused": False}
            if "board" in script and "gameOver" in script:
                return {
                    "board": board_state,
                    "score": 1234,
                    "gameOver": True,
                    "gameWon": False,
                    "isLocalGame": True,
                }
            return None

        def screenshot(self, path: str, **_kw) -> None:
            from PIL import Image

            Image.new("RGB", (16, 16), color=(250, 248, 239)).save(path)

    class _FakeBrowser:
        def __init__(self) -> None:
            self.closed = False
            self.page = _FakePage()

        def new_page(self, **_kw):
            return self.page

        def close(self) -> None:
            self.closed = True

    class _FakePW:
        def __init__(self) -> None:
            self.browser = _FakeBrowser()
            self.chromium = type(
                "_Chromium", (), {"launch": lambda _s, **_kw: self.browser}
            )()

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    hold_calls: list[object] = []
    monkeypatch.setattr("playwright.sync_api.sync_playwright", lambda: _FakePW())
    monkeypatch.setattr(
        "src.live_ui_agent.hold_browser_on_game_over",
        lambda page, poll_ms=250: hold_calls.append(page),
    )

    # 1. Interactive run holds on Game Over by default.
    run_browser_ui_agent(
        url="https://classic.play2048.co/",
        delay=0.0,
        headless=False,
        auto_close=False,
        hold_on_game_over=True,
        games=1,
        evaluator="ntuple",
        ntuple_weights_path=weights_path,
        bests_dir=tmp_path / "bests_1",
    )
    assert len(hold_calls) == 1

    # 2. --no-hold-on-game-over, --auto-close, and --headless skip holding.
    for kw in (
        {"headless": False, "auto_close": False, "hold_on_game_over": False},
        {"headless": False, "auto_close": True, "hold_on_game_over": True},
        {"headless": True, "auto_close": False, "hold_on_game_over": True},
    ):
        hold_calls.clear()
        run_browser_ui_agent(
            url="https://classic.play2048.co/",
            delay=0.0,
            games=1,
            evaluator="ntuple",
            ntuple_weights_path=weights_path,
            bests_dir=tmp_path / f"bests_{len(kw)}_{kw['headless']}_{kw['auto_close']}",
            **kw,
        )
        assert hold_calls == []
