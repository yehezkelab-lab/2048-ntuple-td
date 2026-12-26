"""Live UI watcher, arrow-key agent, fast local runner, and top-score screenshot recorder."""

from __future__ import annotations

import argparse
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
import sys
import threading
import time
import tkinter as tk
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageGrab

# Ensure project root is importable when invoked as `python src/live_ui_agent.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env_2048 import (
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_UP,
    Env2048,
)
try:
    from src.env_gym_2048 import Gym2048Env
except ImportError as exc:
    Gym2048Env = None  # type: ignore[assignment]
    _GYM_IMPORT_ERROR: ImportError | None = exc
else:
    _GYM_IMPORT_ERROR = None

from src.ntuple_td import DEFAULT_NTUPLE_WEIGHTS_PATH, NTupleTDEvaluator

try:
    from src.predict import (
        DEFAULT_MODEL_PATH,
        load_model,
        select_lookahead_action,
        select_valid_action,
    )
except ImportError as exc:
    DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "ppo_2048.zip"
    _PREDICT_IMPORT_ERROR: ImportError | None = exc

    def _missing_ppo_deps(*_args: Any, **_kwargs: Any) -> Any:
        raise ImportError(
            "PPO/hybrid evaluator requires optional dependencies (gymnasium, torch, stable-baselines3). "
            "Install them or run with --evaluator ntuple."
        ) from _PREDICT_IMPORT_ERROR

    load_model = _missing_ppo_deps  # type: ignore[assignment]
    select_lookahead_action = _missing_ppo_deps  # type: ignore[assignment]
    select_valid_action = _missing_ppo_deps  # type: ignore[assignment]
else:
    _PREDICT_IMPORT_ERROR = None

ACTION_NAMES = {
    ACTION_UP: "UP",
    ACTION_DOWN: "DOWN",
    ACTION_LEFT: "LEFT",
    ACTION_RIGHT: "RIGHT",
}

BROWSER_ARROW_KEYS = {
    ACTION_UP: "ArrowUp",
    ACTION_DOWN: "ArrowDown",
    ACTION_LEFT: "ArrowLeft",
    ACTION_RIGHT: "ArrowRight",
}

TK_ARROW_KEYS = {
    ACTION_UP: "<Up>",
    ACTION_DOWN: "<Down>",
    ACTION_LEFT: "<Left>",
    ACTION_RIGHT: "<Right>",
}

_TK_TILE_COLORS: dict[int, tuple[str, str]] = {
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
    4096: ("#3c3a32", "#f9f6f2"),
    8192: ("#2b2923", "#f9f6f2"),
    16384: ("#1c1a16", "#f9f6f2"),
    32768: ("#12100d", "#f9f6f2"),
}

DEFAULT_BESTS_DIR = PROJECT_ROOT / "bests"
DEFAULT_SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"
DEFAULT_ORIGINAL_2048_TEMPLATE = (
    PROJECT_ROOT / "vendor" / "2048_original" / "index.html"
)
BEST_RECORD_FILENAME = "best_score.json"
MILESTONE_TILES: tuple[int, ...] = (32768, 65536, 131072)
BEST_MODEL_PATH = PROJECT_ROOT / "models" / "ppo_2048_best.zip"


def resolve_latest_model_path(
    explicit_path: Path | None = None,
    *,
    best_model_path: Path = BEST_MODEL_PATH,
    default_model_path: Path = DEFAULT_MODEL_PATH,
) -> Path:
    """Resolve explicit model path or prefer ppo_2048_best.zip over ppo_2048.zip."""
    if explicit_path is not None:
        return explicit_path
    if best_model_path.exists():
        return best_model_path
    return default_model_path


class ModelReloader:
    """Reload PPO checkpoint before a new game whenever its file or mtime changes."""

    def __init__(
        self,
        *,
        explicit_path: Path | None = None,
        best_model_path: Path = BEST_MODEL_PATH,
        default_model_path: Path = DEFAULT_MODEL_PATH,
        initial_model: Any | None = None,
    ) -> None:
        self.explicit_path = explicit_path
        self.best_model_path = best_model_path
        self.default_model_path = default_model_path
        self.model = initial_model
        self.loaded_path: Path | None = None
        self.loaded_mtime: float | None = None
        if initial_model is not None:
            candidate = resolve_latest_model_path(
                explicit_path,
                best_model_path=best_model_path,
                default_model_path=default_model_path,
            )
            if candidate.exists():
                self.loaded_path = candidate
                self.loaded_mtime = candidate.stat().st_mtime

    def get_model(self) -> tuple[Any, bool]:
        """Return (model, reloaded) reloading from disk if target path or mtime changed."""
        target = resolve_latest_model_path(
            self.explicit_path,
            best_model_path=self.best_model_path,
            default_model_path=self.default_model_path,
        )
        if not target.exists():
            if self.model is not None:
                return self.model, False
            raise FileNotFoundError(f"Model checkpoint not found: {target}")

        mtime = target.stat().st_mtime
        if (
            self.model is None
            or target != self.loaded_path
            or mtime != self.loaded_mtime
        ):
            self.model = load_model(target)
            self.loaded_path = target
            self.loaded_mtime = mtime
            return self.model, True
        return self.model, False


def parse_score_text(text: str | None) -> int | None:
    """Extract an integer score from UI text while ignoring '+N' addition popups."""
    if not text:
        return None
    cleaned = text.replace(",", "").strip()
    match = re.search(r"(?<!\+)\b(\d+)\b", cleaned)
    return int(match.group(1)) if match else None


def resolve_live_score(dom_score: int | None, inferred_score: int) -> int:
    """Prefer parsed DOM score when valid, falling back to accumulated merge points."""
    if dom_score is not None and (dom_score > 0 or inferred_score == 0):
        return int(dom_score)
    return int(inferred_score)


def format_duration(seconds: float) -> str:
    """Format elapsed wall-clock seconds concisely (e.g. '42.3s' or '1m 06.8s')."""
    secs = max(0.0, float(seconds))
    tenths = round(secs * 10.0)
    total_secs, tenth = divmod(tenths, 10)
    mins, rem_secs = divmod(total_secs, 60)
    if mins == 0:
        return f"{rem_secs}.{tenth}s"
    hours, rem_mins = divmod(mins, 60)
    if hours == 0:
        return f"{rem_mins}m {rem_secs:02d}.{tenth}s"
    return f"{hours}h {rem_mins:02d}m {rem_secs:02d}.{tenth}s"


def load_best_record(bests_dir: Path = DEFAULT_BESTS_DIR) -> dict[str, Any]:
    """Load persistent best-score metadata from bests/best_score.json."""
    record_path = bests_dir / BEST_RECORD_FILENAME
    if not record_path.exists():
        return {"best_score": 0, "max_tile": 0, "steps": 0}
    try:
        data = json.loads(record_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"best_score": 0, "max_tile": 0, "steps": 0}


_FONT_CANDIDATES_BOLD = (
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    "segoeuib.ttf",
    "arialbd.ttf",
    "DejaVuSans-Bold.ttf",
    "LiberationSans-Bold.ttf",
)

_FONT_CANDIDATES_REGULAR = (
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    "segoeui.ttf",
    "arial.ttf",
    "DejaVuSans.ttf",
    "LiberationSans-Regular.ttf",
)


def _load_truetype_font(size: int, *, bold: bool = True) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _fit_text_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    max_width: float,
    max_height: float,
    start_size: int,
    min_size: int = 16,
    bold: bool = True,
) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    size = max(min_size, int(start_size))
    while size >= min_size:
        font = _load_truetype_font(size, bold=bold)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        if tw <= max_width and th <= max_height:
            return font
        size -= 2
    return _load_truetype_font(min_size, bold=bold)


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    text: str,
    *,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    fill: str,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = box[0] + (box[2] - box[0] - tw) / 2.0 - bbox[0]
    ty = box[1] + (box[3] - box[1] - th) / 2.0 - bbox[1]
    draw.text((tx, ty), text, font=font, fill=fill)


def _tile_font_size_base(label: str) -> int:
    n = len(label)
    if n <= 2:
        return 104
    if n == 3:
        return 84
    if n == 4:
        return 66
    if n == 5:
        return 54
    return 44


def render_board_png(
    board: np.ndarray,
    *,
    score: int,
    max_tile: int,
    steps: int,
    output_path: Path,
) -> Path:
    """Render a crisp 2x (1080x1320) authentic 2048 showcase card directly to PNG."""
    width, height = 1080, 1320
    ss = 2  # Supersample 2x (2160x2640) then Lanczos-downsample for crisp anti-aliased edges & text.
    sw, sh = width * ss, height * ss

    canvas = Image.new("RGB", (sw, sh), "#faf8ef")
    draw = ImageDraw.Draw(canvas)

    pad_x = 64 * ss
    content_w = sw - 2 * pad_x  # 952 * ss
    header_top = 60 * ss
    box_h = 122 * ss

    # Bold 2048 title on top-left.
    title_font = _load_truetype_font(118 * ss, bold=True)
    title_bbox = draw.textbbox((0, 0), "2048", font=title_font)
    draw.text(
        (pad_x - title_bbox[0], header_top + (box_h - (title_bbox[3] - title_bbox[1])) / 2.0 - title_bbox[1]),
        "2048",
        font=title_font,
        fill="#776e65",
    )

    # Styled SCORE and BEST boxes on top-right.
    best_box_w = 236 * ss
    score_box_w = 264 * ss
    box_gap = 18 * ss
    best_x0 = pad_x + content_w - best_box_w
    score_x0 = best_x0 - box_gap - score_box_w
    box_y0 = header_top
    box_y1 = box_y0 + box_h

    header_boxes = (
        ("SCORE", f"{int(score):,}", score_x0, score_x0 + score_box_w),
        ("BEST", f"{int(max_tile)}", best_x0, best_x0 + best_box_w),
    )
    label_font = _load_truetype_font(22 * ss, bold=True)
    for label_txt, val_txt, bx0, bx1 in header_boxes:
        draw.rounded_rectangle(
            [bx0, box_y0, bx1, box_y1],
            radius=12 * ss,
            fill="#bbada0",
        )
        _draw_centered_text(
            draw,
            (bx0, box_y0 + 12 * ss, bx1, box_y0 + 46 * ss),
            label_txt,
            font=label_font,
            fill="#eee4da",
        )
        val_font = _fit_text_font(
            draw,
            val_txt,
            max_width=(bx1 - bx0) - 28 * ss,
            max_height=56 * ss,
            start_size=48 * ss,
            min_size=22 * ss,
            bold=True,
        )
        _draw_centered_text(
            draw,
            (bx0 + 10 * ss, box_y0 + 46 * ss, bx1 - 10 * ss, box_y1 - 10 * ss),
            val_txt,
            font=val_font,
            fill="#ffffff",
        )

    # Clean subtitle strip under the header.
    sub_font = _load_truetype_font(26 * ss, bold=True)
    sub_y = box_y1 + 26 * ss
    draw.text(
        (pad_x, sub_y),
        f"Moves: {int(steps):,}",
        font=sub_font,
        fill="#8f7a66",
    )
    sub_right = f"Max Tile: {int(max_tile)}"
    sr_bbox = draw.textbbox((0, 0), sub_right, font=sub_font)
    draw.text(
        (pad_x + content_w - (sr_bbox[2] - sr_bbox[0]) - sr_bbox[0], sub_y),
        sub_right,
        font=sub_font,
        fill="#8f7a66",
    )

    # 4x4 board container (#bbada0).
    board_top = 284 * ss
    board_size = content_w  # 952 * ss -> 1080 - 2*64 = 952
    draw.rounded_rectangle(
        [pad_x, board_top, pad_x + board_size, board_top + board_size],
        radius=20 * ss,
        fill="#bbada0",
    )

    gap = 24 * ss
    cell_size = (board_size - gap * 5) // 4  # 208 * ss exact
    for r in range(4):
        for c in range(4):
            val = int(board[r, c])
            bg, fg = _TK_TILE_COLORS.get(val, ("#12100d", "#f9f6f2"))
            x0 = pad_x + gap + c * (cell_size + gap)
            y0 = board_top + gap + r * (cell_size + gap)
            draw.rounded_rectangle(
                [x0, y0, x0 + cell_size, y0 + cell_size],
                radius=12 * ss,
                fill=bg,
            )
            if val > 0:
                label = str(val)
                tile_font = _fit_text_font(
                    draw,
                    label,
                    max_width=cell_size * 0.84,
                    max_height=cell_size * 0.72,
                    start_size=_tile_font_size_base(label) * ss,
                    min_size=24 * ss,
                    bold=True,
                )
                _draw_centered_text(
                    draw,
                    (x0, y0, x0 + cell_size, y0 + cell_size),
                    label,
                    font=tile_font,
                    fill=fg,
                )

    img = canvas.resize((width, height), resample=Image.Resampling.LANCZOS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)
    return output_path


def format_best_screenshot_path(
    score: int,
    max_tile: int,
    bests_dir: Path = DEFAULT_BESTS_DIR,
) -> Path:
    """Build a collision-safe PNG path using bests/ naming: best_score_<score>_max_<tile>_<ts>.png."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"best_score_{int(score)}_max_{int(max_tile)}_{ts}"
    candidate = bests_dir / f"{base_name}.png"
    suffix = 1
    while candidate.exists():
        candidate = bests_dir / f"{base_name}_{suffix}.png"
        suffix += 1
    return candidate


def save_best_if_record(
    *,
    score: int,
    max_tile: int,
    steps: int,
    mode: str,
    capture_fn: Callable[[Path], None],
    bests_dir: Path = DEFAULT_BESTS_DIR,
    allow_tile_record: bool = False,
    board: np.ndarray | list[list[int]] | None = None,
) -> Path | None:
    """Save a screenshot and update best_score.json when score (or tile if enabled) beats the record."""
    prev_record = load_best_record(bests_dir)
    prev_best = int(prev_record.get("best_score", 0))
    prev_tile = int(prev_record.get("max_tile", 0))
    is_new_score = score > prev_best
    is_new_tile = allow_tile_record and max_tile > prev_tile
    if score <= 0 or not (is_new_score or is_new_tile):
        return None

    bests_dir.mkdir(parents=True, exist_ok=True)
    screenshot_path = format_best_screenshot_path(score, max_tile, bests_dir)
    capture_fn(screenshot_path)

    payload: dict[str, Any] = {
        "best_score": max(prev_best, int(score)),
        "max_tile": max(prev_tile, int(max_tile)),
        "steps": int(steps),
        "mode": mode,
        "screenshot": screenshot_path.name,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    if board is not None:
        payload["board"] = np.asarray(board, dtype=np.int64).tolist()
    (bests_dir / BEST_RECORD_FILENAME).write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    print(
        f"New all-time best ({score} / max_tile={max_tile} vs prev {prev_best} / {prev_tile})! "
        f"Saved screenshot: {screenshot_path}"
    )
    return screenshot_path


def save_milestone_if_new(
    board: np.ndarray | list[list[int]],
    *,
    score: int,
    max_tile: int,
    steps: int,
    mode: str,
    bests_dir: Path = DEFAULT_BESTS_DIR,
    milestones: tuple[int, ...] = MILESTONE_TILES,
    capture_fn: Callable[[Path], None] | None = None,
) -> list[Path]:
    """Save JSON/PNG snapshots under bests/milestones/ on the first reach of 32768/65536/131072."""
    if int(max_tile) < min(milestones):
        return []

    arr = np.asarray(board, dtype=np.int64)
    if arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 board for milestone snapshot, got {arr.shape}.")

    milestones_dir = bests_dir / "milestones"
    saved_paths: list[Path] = []
    for tile in milestones:
        if int(max_tile) < int(tile):
            continue
        meta_path = milestones_dir / f"milestone_{int(tile)}.json"
        png_path = milestones_dir / f"milestone_{int(tile)}.png"
        if meta_path.exists():
            continue

        milestones_dir.mkdir(parents=True, exist_ok=True)
        if capture_fn is not None:
            capture_fn(png_path)
        else:
            render_board_png(
                arr,
                score=int(score),
                max_tile=int(max_tile),
                steps=int(steps),
                output_path=png_path,
            )

        payload = {
            "milestone_tile": int(tile),
            "max_tile": int(max_tile),
            "score": int(score),
            "steps": int(steps),
            "mode": mode,
            "board": arr.tolist(),
            "screenshot": png_path.name,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"Reached milestone tile {int(tile)}! "
            f"Saved snapshot: {meta_path} & {png_path}"
        )
        saved_paths.append(meta_path)
    return saved_paths


def render_best_showcase(
    *,
    bests_dir: Path = DEFAULT_BESTS_DIR,
    output_path: Path = DEFAULT_SCREENSHOTS_DIR / "github_best_showcase.png",
    board: np.ndarray | list[list[int]] | None = None,
    template_path: Path = DEFAULT_ORIGINAL_2048_TEMPLATE,
) -> Path | None:
    """Render bests/best_score.json using the original 2048 HTML/CSS layout via headless Playwright."""
    record = load_best_record(bests_dir)
    board_data = board if board is not None else record.get("board")
    if board_data is None:
        print(
            f"No saved 'board' matrix found in {bests_dir / BEST_RECORD_FILENAME}; "
            "exiting cleanly without fabricating a board."
        )
        return None

    arr = np.asarray(board_data, dtype=np.int64)
    if arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 board in best record, got shape {arr.shape}.")

    resolved_template = Path(template_path).resolve()
    if not resolved_template.exists():
        raise FileNotFoundError(f"Original 2048 template not found: {resolved_template}")

    score = int(record.get("best_score", 0))
    best_score = max(score, int(record.get("best_score", score)))
    max_tile = int(record.get("max_tile", int(arr.max())))
    steps = int(record.get("steps", 0))

    from playwright.sync_api import sync_playwright

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = None
        for channel in ("chrome", "msedge", None):
            try:
                kwargs: dict[str, Any] = {"headless": True}
                if channel is not None:
                    kwargs["channel"] = channel
                browser = pw.chromium.launch(**kwargs)
                break
            except Exception:
                continue
        if browser is None:
            raise RuntimeError(
                "Could not launch Chrome, Edge, or Chromium via Playwright."
            )

        try:
            page = browser.new_page(
                viewport={"width": 580, "height": 740},
                device_scale_factor=2,
            )
            page.goto(resolved_template.as_uri(), wait_until="load")
            page.evaluate(
                "(payload) => window.renderState(payload)",
                {
                    "board": arr.tolist(),
                    "score": score,
                    "best": best_score,
                },
            )
            page.screenshot(path=str(output_path), full_page=True)
        finally:
            browser.close()

    print(
        f"Rendered GitHub best showcase PNG: {output_path} | "
        f"Score: {score:,} | Max Tile: {max_tile} | Steps: {steps:,}"
    )
    return output_path


def _format_board_screenshot_path(
    *,
    prefix: str,
    screenshots_dir: Path = DEFAULT_SCREENSHOTS_DIR,
) -> Path:
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = screenshots_dir / f"{prefix}_{stamp}.png"
    suffix = 1
    while out_path.exists():
        out_path = screenshots_dir / f"{prefix}_{stamp}_{suffix}.png"
        suffix += 1
    return out_path


def render_original_board_only_png(
    board: np.ndarray | list[list[int]],
    *,
    output_path: Path,
    score: int = 0,
    best_score: int = 0,
    template_path: Path = DEFAULT_ORIGINAL_2048_TEMPLATE,
) -> Path:
    """Render ONLY the 4x4 2048 board container using original HTML/CSS (with clean Pillow fallback)."""
    arr = np.asarray(board, dtype=np.int64)
    if arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 board, got shape {arr.shape}.")

    resolved_template = Path(template_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if resolved_template.exists():
        try:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as pw:
                browser = None
                for channel in ("chrome", "msedge", None):
                    try:
                        kwargs: dict[str, Any] = {"headless": True}
                        if channel is not None:
                            kwargs["channel"] = channel
                        browser = pw.chromium.launch(**kwargs)
                        break
                    except Exception:
                        continue
                if browser is not None:
                    try:
                        page = browser.new_page(
                            viewport={"width": 580, "height": 740},
                            device_scale_factor=2,
                        )
                        page.goto(resolved_template.as_uri(), wait_until="load")
                        page.evaluate(
                            "(payload) => window.renderState(payload)",
                            {
                                "board": arr.tolist(),
                                "score": int(score),
                                "best": max(int(score), int(best_score)),
                            },
                        )
                        locator = page.locator(".game-container").first
                        if locator.count() > 0 and locator.is_visible():
                            locator.screenshot(path=str(output_path))
                            return output_path
                    finally:
                        browser.close()
        except Exception:
            pass

    # Pure-Pillow board-only fallback (#bbada0 container + 4x4 tiles, zero headers/watermarks).
    board_px = 500
    gap = 15
    cell = (board_px - gap * 5) // 4
    img = Image.new("RGB", (board_px, board_px), "#bbada0")
    draw = ImageDraw.Draw(img)
    for r in range(4):
        for c in range(4):
            val = int(arr[r, c])
            bg, fg = _TK_TILE_COLORS.get(val, ("#12100d", "#f9f6f2"))
            x0 = gap + c * (cell + gap)
            y0 = gap + r * (cell + gap)
            draw.rounded_rectangle([x0, y0, x0 + cell, y0 + cell], radius=6, fill=bg)
            if val > 0:
                label = str(val)
                font = _fit_text_font(
                    draw,
                    label,
                    max_width=cell * 0.84,
                    max_height=cell * 0.72,
                    start_size=_tile_font_size_base(label),
                    min_size=18,
                    bold=True,
                )
                _draw_centered_text(draw, (x0, y0, x0 + cell, y0 + cell), label, font=font, fill=fg)
    img.save(output_path)
    return output_path


def save_eval_board_screenshot(
    board: np.ndarray,
    *,
    score: int,
    max_tile: int,
    steps: int,
    mode: str,
    bests_dir: Path = DEFAULT_BESTS_DIR,
    update_best_record: bool = True,
    allow_tile_record: bool = True,
) -> Path:
    """Render and save a best-eval board PNG to bests/ using live_ui_agent naming."""
    capture = lambda path: render_board_png(
        board,
        score=int(score),
        max_tile=int(max_tile),
        steps=int(steps),
        output_path=path,
    )
    if update_best_record:
        recorded_path = save_best_if_record(
            score=int(score),
            max_tile=int(max_tile),
            steps=int(steps),
            mode=mode,
            capture_fn=capture,
            bests_dir=bests_dir,
            allow_tile_record=allow_tile_record,
            board=board,
        )
        if recorded_path is not None:
            return recorded_path

    bests_dir.mkdir(parents=True, exist_ok=True)
    screenshot_path = format_best_screenshot_path(score, max_tile, bests_dir)
    capture(screenshot_path)
    print(f"Saved best-eval board screenshot: {screenshot_path}")
    return screenshot_path


def _resolve_screenshots_dir(
    bests_dir: Path,
    screenshots_dir: Path | None,
) -> Path:
    if screenshots_dir is not None:
        return Path(screenshots_dir)
    if Path(bests_dir) == DEFAULT_BESTS_DIR:
        return DEFAULT_SCREENSHOTS_DIR
    return Path(bests_dir) / "screenshots"


def _mirror_png_to_bests_screenshots(
    src_path: Path,
    *,
    bests_dir: Path,
    filename: str | None = None,
) -> Path | None:
    src = Path(src_path)
    if not src.exists():
        return None
    bests_shots_dir = Path(bests_dir) / "screenshots"
    if src.parent.resolve() == bests_shots_dir.resolve():
        return src
    bests_shots_dir.mkdir(parents=True, exist_ok=True)
    dst = bests_shots_dir / (filename if filename is not None else src.name)
    if dst.exists():
        dst = _format_board_screenshot_path(prefix=dst.stem, screenshots_dir=bests_shots_dir)
    shutil.copy2(src, dst)
    return dst


def _save_board_png_to_dirs(
    board: np.ndarray | list[list[int]],
    *,
    prefix: str,
    score: int,
    best_score: int,
    bests_dir: Path,
    screenshots_dir: Path,
    mirror_to_bests: bool = True,
) -> Path:
    """Save a lossless 2x original-CSS board-only PNG to screenshots_dir (and <bests-dir>/screenshots/ when enabled)."""
    primary = _format_board_screenshot_path(prefix=prefix, screenshots_dir=screenshots_dir)
    render_original_board_only_png(
        board,
        score=int(score),
        best_score=max(int(score), int(best_score)),
        output_path=primary,
    )
    if mirror_to_bests:
        _mirror_png_to_bests_screenshots(primary, bests_dir=bests_dir)
    return primary


def resolve_ntuple_evaluator(
    evaluator: str = "hybrid",
    ntuple_weights_path: Path | None = None,
    ntuple_evaluator: NTupleTDEvaluator | None = None,
    *,
    ntuple_stage_8k_path: Path | None = None,
    ntuple_stage_16k_path: Path | None = None,
) -> tuple[str, NTupleTDEvaluator | None]:
    """Resolve optional N-tuple TD evaluator (+ optional staged checkpoints) with graceful fallback."""
    if evaluator != "ntuple":
        return "hybrid", None

    def _attach_cli_stages(base_ev: NTupleTDEvaluator) -> NTupleTDEvaluator:
        requested: list[tuple[int, Path]] = []
        if ntuple_stage_8k_path is not None:
            requested.append((8192, Path(ntuple_stage_8k_path)))
        if ntuple_stage_16k_path is not None:
            requested.append((16384, Path(ntuple_stage_16k_path)))
        if not requested:
            return base_ev

        merged: dict[int, NTupleTDEvaluator] = {
            (1 << min_exp): stage_ev for min_exp, stage_ev in getattr(base_ev, "_stages", [])
        }
        for min_tile, raw_path in requested:
            p = Path(raw_path)
            if p.suffix != ".npz":
                p = p.with_suffix(".npz")
            if p.exists():
                stage_ev = NTupleTDEvaluator.load(p, _load_endgame=False)
                merged[int(min_tile)] = stage_ev
                print(f"Loaded N-tuple stage >= {min_tile}: {p}")
            else:
                print(
                    f"N-tuple stage >= {min_tile} not found at {p}; falling back gracefully."
                )
        if merged:
            base_ev.attach_stages(list(merged.items()))
        return base_ev

    if ntuple_evaluator is not None:
        return "ntuple", _attach_cli_stages(ntuple_evaluator)
    weights_path = ntuple_weights_path or DEFAULT_NTUPLE_WEIGHTS_PATH
    if weights_path.suffix != ".npz":
        weights_path = weights_path.with_suffix(".npz")
    if weights_path.exists():
        loaded = NTupleTDEvaluator.load(weights_path)
        print(f"Loaded N-tuple TD weights: {weights_path}")
        return "ntuple", _attach_cli_stages(loaded)
    print(
        f"N-tuple weights not found at {weights_path}; falling back to hybrid evaluator."
    )
    return "hybrid", None


class _Boost8192Tracker:
    """Track standard and tight deep >= 8192 search boost activations per game."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.boost_steps = 0
        self.deep_steps = 0
        self._boost_logged = False
        self._deep_logged = False

    def record(self, step_diag: dict[str, Any]) -> None:
        if not step_diag.get("search_boost_8192"):
            return
        self.boost_steps += 1
        params = (
            f"(depth={step_diag.get('effective_depth')}, "
            f"beam={step_diag.get('beam_width')}, "
            f"rollouts={step_diag.get('effective_rollouts')}, "
            f"horizon={step_diag.get('effective_horizon')})"
        )
        if not self._boost_logged:
            self._boost_logged = True
            print(f"[8192+ Search Boost] {self.label} active {params}")

        is_deep = bool(
            step_diag.get("deep_boost_8192")
            or (
                int(step_diag.get("effective_depth", 0) or 0) >= 7
                and int(step_diag.get("effective_rollouts", 0) or 0) >= 20
            )
        )
        if is_deep:
            self.deep_steps += 1
            if not self._deep_logged:
                self._deep_logged = True
                print(f"[8192+ Deep Boost] {self.label} active {params}")

    def summary_suffix(self) -> str:
        parts: list[str] = []
        if self.boost_steps > 0:
            parts.append(f" | 8192+ Boost: {self.boost_steps} moves")
        if self.deep_steps > 0:
            parts.append(f" | Deep Boost: {self.deep_steps} moves")
        return "".join(parts)


def choose_adaptive_depth(
    board: np.ndarray,
    base_depth: int = 4,
    empty_cells: int | None = None,
    max_tile: int | None = None,
    *,
    max_depth: int = 6,
) -> int:
    """Increase lookahead_depth when empty cells drop (tighter on 16384+ boards)."""
    base = int(base_depth)
    if base <= 0:
        return base
    cap = max(base, int(max_depth))
    arr = np.asarray(board)
    eff_empty = int(np.sum(arr == 0)) if empty_cells is None else int(empty_cells)
    eff_max_tile = (
        (int(arr.max()) if arr.size > 0 else 0) if max_tile is None else int(max_tile)
    )
    if eff_empty <= 3 and eff_max_tile >= 16384:
        if cap >= 8 and eff_empty <= 2 and base >= 5:
            return min(max(base + 2, 8), cap)
        return min(base + 2, cap)
    if eff_empty <= 4 and eff_max_tile >= 16384 and cap > 6:
        return min(max(base + 2, 7), cap)
    if eff_empty <= 5:
        return min(base + 1, cap)
    return min(base, cap)


def choose_best_valid_action(
    model: Any,
    board: np.ndarray,
    *,
    lookahead_depth: int = 4,
    rollouts_per_branch: int = 6,
    horizon: int = 20,
    ppo_endgame_scale: float = 1.0,
    evaluator: str = "hybrid",
    ntuple_evaluator: Any | None = None,
    ntuple_deshape: bool = True,
    ntuple_endgame_depth5: bool = True,
    ntuple_endgame_16384: bool = False,
    adaptive_depth: bool = False,
    prob_cutoff: float = 0.0,
    excluded_actions: set[int] | None = None,
    diagnostics_out: dict[str, Any] | None = None,
) -> int | None:
    """Compute the best valid action for a live observed 4x4 board."""
    excluded = excluded_actions or set()
    valid_actions = [
        a for a in Env2048.valid_moves_for_board(board) if a not in excluded
    ]
    if not valid_actions:
        return None

    eff_prob_cutoff = float(prob_cutoff)
    if eff_prob_cutoff < 0.0:
        raise ValueError(f"prob_cutoff must be >= 0.0; got {prob_cutoff}")
    adaptive_cap = 8 if (eff_prob_cutoff > 0.0 or int(lookahead_depth) > 6) else 6
    active_depth = (
        choose_adaptive_depth(board, base_depth=lookahead_depth, max_depth=adaptive_cap)
        if adaptive_depth
        else int(lookahead_depth)
    )

    if evaluator == "ntuple" and ntuple_evaluator is not None:
        from src.ntuple_td import board_to_exponents_bitboard

        eff_depth = max(1, min(adaptive_cap, active_depth)) if active_depth > 0 else 1
        bb = board_to_exponents_bitboard(board)
        extra_kw = {"prob_cutoff": eff_prob_cutoff} if eff_prob_cutoff > 0.0 else {}
        action, _ = ntuple_evaluator.select_best_move_bitboard(
            bb,
            depth=eff_depth,
            discount=None,
            excluded_actions=excluded,
            deshape=ntuple_deshape,
            endgame_depth5=ntuple_endgame_depth5,
            endgame_16384=ntuple_endgame_16384,
            **extra_kw,
        )
        if diagnostics_out is not None:
            diagnostics_out["evaluator"] = "ntuple"
            diagnostics_out["effective_depth"] = eff_depth
            diagnostics_out["search_boost_8192"] = False
        return action if action >= 0 else None

    if Gym2048Env is None:
        raise ImportError(
            "PPO/hybrid evaluator requires optional dependencies (gymnasium, torch, stable-baselines3). "
            "Install them or run with --evaluator ntuple."
        ) from _GYM_IMPORT_ERROR

    obs = Gym2048Env._encode_observation(board, valid_actions)
    valid_mask = np.zeros(4, dtype=bool)
    for a in valid_actions:
        valid_mask[a] = True

    if active_depth > 0:
        return select_lookahead_action(
            model,
            board,
            obs,
            valid_mask,
            depth=active_depth,
            rollouts_per_branch=rollouts_per_branch,
            horizon=horizon,
            ppo_endgame_scale=ppo_endgame_scale,
            evaluator=evaluator,
            ntuple_evaluator=ntuple_evaluator,
            diagnostics_out=diagnostics_out,
        )
    if diagnostics_out is not None:
        diagnostics_out["search_boost_8192"] = False
    return select_valid_action(model, obs, valid_mask)


class LiveTk2048App:
    """Playable Tkinter 2048 UI controlled by keyboard arrow keys with live agent HUD."""

    def __init__(
        self,
        *,
        model: Any | None = None,
        model_path: Path | None = None,
        reloader: ModelReloader | None = None,
        delay: float = 0.12,
        lookahead_depth: int = 4,
        rollouts_per_branch: int = 6,
        horizon: int = 20,
        ppo_endgame_scale: float = 1.0,
        evaluator: str = "hybrid",
        ntuple_weights_path: Path | None = None,
        ntuple_stage_8k_path: Path | None = None,
        ntuple_stage_16k_path: Path | None = None,
        ntuple_evaluator: NTupleTDEvaluator | None = None,
        ntuple_deshape: bool = True,
        ntuple_endgame_depth5: bool = True,
        ntuple_endgame_16384: bool = False,
        adaptive_depth: bool = False,
        prob_cutoff: float = 0.0,
        seed: int | None = None,
        max_steps: int | None = None,
        auto_close: bool = False,
        bests_dir: Path = DEFAULT_BESTS_DIR,
        screenshot_tile: int = 8192,
        screenshots_dir: Path | None = None,
    ) -> None:
        self.evaluator, self.ntuple_evaluator = resolve_ntuple_evaluator(
            evaluator,
            ntuple_weights_path,
            ntuple_evaluator,
            ntuple_stage_8k_path=ntuple_stage_8k_path,
            ntuple_stage_16k_path=ntuple_stage_16k_path,
        )
        if model is None:
            active_reloader = reloader or ModelReloader(explicit_path=model_path)
            if self.evaluator == "ntuple" and self.ntuple_evaluator is not None:
                try:
                    model, reloaded = active_reloader.get_model()
                    self.loaded_model_path = active_reloader.loaded_path
                except (FileNotFoundError, ImportError):
                    model, reloaded = None, False
                    self.loaded_model_path = None
            else:
                model, reloaded = active_reloader.get_model()
                self.loaded_model_path = active_reloader.loaded_path
            if reloaded and self.loaded_model_path is not None:
                print(f"Loaded checkpoint for tk UI: {self.loaded_model_path}")
        else:
            self.loaded_model_path = model_path
        self.model = model
        self.delay = float(delay)
        self.lookahead_depth = int(lookahead_depth)
        self.rollouts_per_branch = int(rollouts_per_branch)
        self.horizon = int(horizon)
        self.ppo_endgame_scale = float(ppo_endgame_scale)
        self.ntuple_deshape = bool(ntuple_deshape)
        self.ntuple_endgame_depth5 = bool(ntuple_endgame_depth5)
        self.ntuple_endgame_16384 = bool(ntuple_endgame_16384)
        self.adaptive_depth = bool(adaptive_depth)
        self.prob_cutoff = float(prob_cutoff)
        self.max_steps = max_steps
        self.auto_close = auto_close
        self.bests_dir = bests_dir
        self.screenshot_tile = int(screenshot_tile)
        self.screenshots_dir = _resolve_screenshots_dir(bests_dir, screenshots_dir)
        self._seen_board_shots: set[int] = set()

        self.engine = Env2048(seed=seed)
        self.steps = 0
        self.noop_attempts = 0
        self.paused = False
        self.last_action_name = "-"
        self.start_time = time.perf_counter()
        self.excluded_actions: set[int] = set()
        self.saved_screenshot: Path | None = None
        self._seen_milestones: set[int] = set()
        self._boost_tracker = _Boost8192Tracker("Tk UI")

        self.root = tk.Tk()
        self.root.title("2048 Live UI Agent (Tkinter)")
        self.root.configure(bg="#faf8ef")
        self.root.resizable(False, False)

        header = tk.Frame(self.root, bg="#faf8ef", padx=14, pady=10)
        header.pack(fill="x")

        self.status_var = tk.StringVar(value="WATCHING")
        self.metrics_var = tk.StringVar()

        tk.Label(
            header,
            text="2048 Live UI",
            font=("Arial", 22, "bold"),
            bg="#faf8ef",
            fg="#776e65",
        ).pack(side="left")

        tk.Label(
            header,
            textvariable=self.status_var,
            font=("Arial", 10, "bold"),
            bg="#8f7a66",
            fg="#f9f6f2",
            padx=8,
            pady=4,
        ).pack(side="right")

        info_bar = tk.Label(
            self.root,
            textvariable=self.metrics_var,
            font=("Consolas", 10, "bold"),
            bg="#eee4da",
            fg="#3c3a32",
            padx=10,
            pady=6,
        )
        info_bar.pack(fill="x", padx=14, pady=(0, 8))

        board_frame = tk.Frame(self.root, bg="#bbada0", padx=8, pady=8)
        board_frame.pack(padx=14, pady=4)
        self.cells: list[list[tk.Label]] = []
        for r in range(4):
            row_widgets: list[tk.Label] = []
            for c in range(4):
                lbl = tk.Label(
                    board_frame,
                    text="",
                    width=5,
                    height=2,
                    font=("Arial", 22, "bold"),
                    bg="#cdc1b4",
                    fg="#776e65",
                    relief="flat",
                )
                lbl.grid(row=r, column=c, padx=5, pady=5)
                row_widgets.append(lbl)
            self.cells.append(row_widgets)

        controls = tk.Frame(self.root, bg="#faf8ef", padx=14, pady=10)
        controls.pack(fill="x")

        self.pause_btn = tk.Button(
            controls,
            text="Pause",
            command=self.toggle_pause,
            bg="#8f7a66",
            fg="#f9f6f2",
            font=("Arial", 10, "bold"),
            padx=10,
        )
        self.pause_btn.pack(side="left", padx=(0, 6))

        for label, d_val in (
            ("Normal (0.15s)", 0.15),
            ("Fast (0.04s)", 0.04),
            ("Fast-Fwd (0s)", 0.0),
        ):
            tk.Button(
                controls,
                text=label,
                command=lambda v=d_val: self.set_delay(v),
                bg="#bbada0",
                fg="#ffffff",
                font=("Arial", 9, "bold"),
                padx=8,
            ).pack(side="left", padx=3)

        tk.Button(
            controls,
            text="New Game",
            command=self.reset_game,
            bg="#f67c5f",
            fg="#ffffff",
            font=("Arial", 10, "bold"),
            padx=10,
        ).pack(side="right")

        self.root.bind("<Up>", lambda _e: self._on_arrow_key(ACTION_UP))
        self.root.bind("<Down>", lambda _e: self._on_arrow_key(ACTION_DOWN))
        self.root.bind("<Left>", lambda _e: self._on_arrow_key(ACTION_LEFT))
        self.root.bind("<Right>", lambda _e: self._on_arrow_key(ACTION_RIGHT))
        self.root.bind("<space>", lambda _e: self.toggle_pause())

        self._render_board()
        self.root.focus_force()

    def read_board_from_widgets(self) -> np.ndarray:
        """Observe the live 4x4 board directly from the rendered UI labels."""
        board = np.zeros((4, 4), dtype=np.int64)
        for r in range(4):
            for c in range(4):
                txt = self.cells[r][c].cget("text").strip()
                board[r, c] = int(txt) if txt else 0
        return board

    def _on_arrow_key(self, action: int) -> None:
        """Handle an incoming arrow key event using authentic 2048 rules."""
        if self.engine.is_game_over():
            return
        _, _, _, info = self.engine.step(action)
        if info["moved"]:
            self.steps += 1
            self.last_action_name = ACTION_NAMES[action]
            self.excluded_actions.clear()
            cur_max = int(self.engine.board.max())
            if cur_max >= MILESTONE_TILES[0] and any(
                cur_max >= m and m not in self._seen_milestones for m in MILESTONE_TILES
            ):
                save_milestone_if_new(
                    self.engine.board,
                    score=int(self.engine.score),
                    max_tile=cur_max,
                    steps=self.steps,
                    mode="tk",
                    bests_dir=self.bests_dir,
                )
                for m in MILESTONE_TILES:
                    if cur_max >= m:
                        self._seen_milestones.add(m)
            shot_targets = [16384, *MILESTONE_TILES]
            if self.screenshot_tile > 0:
                shot_targets.insert(0, self.screenshot_tile)
            for target_t in shot_targets:
                if cur_max >= target_t and target_t not in self._seen_board_shots:
                    self._seen_board_shots.add(target_t)
                    _save_board_png_to_dirs(
                        self.engine.board,
                        prefix=f"board_{cur_max}",
                        score=int(self.engine.score),
                        best_score=int(self.engine.score),
                        bests_dir=self.bests_dir,
                        screenshots_dir=self.screenshots_dir,
                        mirror_to_bests=int(target_t) >= MILESTONE_TILES[0],
                    )
        else:
            self.noop_attempts += 1
            self.excluded_actions.add(action)
        self._render_board()

    def _render_board(self) -> None:
        board = self.engine.board
        for r in range(4):
            for c in range(4):
                val = int(board[r, c])
                bg, fg = _TK_TILE_COLORS.get(val, ("#3c3a32", "#f9f6f2"))
                self.cells[r][c].configure(
                    text=str(val) if val > 0 else "",
                    bg=bg,
                    fg=fg,
                )

        elapsed = max(1e-6, time.perf_counter() - self.start_time)
        speed = self.steps / elapsed
        max_tile = int(board.max())
        self.metrics_var.set(
            f"Step: {self.steps} | Score: {self.engine.score} | "
            f"Max Tile: {max_tile} | Move: {self.last_action_name} | "
            f"Speed: {speed:.1f}/s"
        )
        if self.engine.is_game_over():
            self.status_var.set("GAME OVER")
        elif self.paused:
            self.status_var.set("PAUSED")
        else:
            self.status_var.set("WATCHING")

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self.pause_btn.configure(text="Resume" if self.paused else "Pause")
        self._render_board()

    def set_delay(self, new_delay: float) -> None:
        self.delay = max(0.0, float(new_delay))

    def reset_game(self) -> None:
        self.engine.reset()
        self.steps = 0
        self.noop_attempts = 0
        self.last_action_name = "-"
        self.excluded_actions.clear()
        self.start_time = time.perf_counter()
        self._render_board()

    def _capture_tk_window(self, output_path: Path) -> None:
        """Capture the live Tkinter window, falling back to Pillow board render."""
        try:
            self.root.update()
            x = self.root.winfo_rootx()
            y = self.root.winfo_rooty()
            w = self.root.winfo_width()
            h = self.root.winfo_height()
            if w > 10 and h > 10:
                shot = ImageGrab.grab(bbox=(x, y, x + w, y + h))
                output_path.parent.mkdir(parents=True, exist_ok=True)
                shot.save(output_path)
                return
        except Exception:
            pass
        render_board_png(
            self.engine.board,
            score=self.engine.score,
            max_tile=int(self.engine.board.max()),
            steps=self.steps,
            output_path=output_path,
        )

    def _agent_tick(self) -> None:
        if self.engine.is_game_over() or (
            self.max_steps is not None and self.steps >= self.max_steps
        ):
            self._render_board()
            elapsed = max(1e-6, time.perf_counter() - self.start_time)
            speed = self.steps / elapsed
            self.last_elapsed = elapsed
            max_tile = int(self.engine.board.max())
            self.saved_screenshot = save_best_if_record(
                score=int(self.engine.score),
                max_tile=max_tile,
                steps=self.steps,
                mode="tk",
                capture_fn=self._capture_tk_window,
                bests_dir=self.bests_dir,
                board=self.engine.board,
            )
            if self.saved_screenshot is not None:
                _save_board_png_to_dirs(
                    self.engine.board,
                    prefix=f"board_record_{int(self.engine.score)}_max_{max_tile}",
                    score=int(self.engine.score),
                    best_score=int(self.engine.score),
                    bests_dir=self.bests_dir,
                    screenshots_dir=self.screenshots_dir,
                )
            print(
                f"Tk Live UI finished -> Score: {self.engine.score} | "
                f"Max Tile: {max_tile} | Steps: {self.steps} | "
                f"Time: {format_duration(elapsed)} ({speed:.1f} moves/s) | "
                f"No-op retries: {self.noop_attempts}{self._boost_tracker.summary_suffix()}"
            )
            if self.auto_close:
                self.root.destroy()
            return

        if not self.paused:
            observed_board = self.read_board_from_widgets()
            step_diag: dict[str, Any] = {}
            action = choose_best_valid_action(
                self.model,
                observed_board,
                lookahead_depth=self.lookahead_depth,
                rollouts_per_branch=self.rollouts_per_branch,
                horizon=self.horizon,
                ppo_endgame_scale=self.ppo_endgame_scale,
                evaluator=self.evaluator,
                ntuple_evaluator=self.ntuple_evaluator,
                ntuple_deshape=self.ntuple_deshape,
                ntuple_endgame_depth5=self.ntuple_endgame_depth5,
                ntuple_endgame_16384=self.ntuple_endgame_16384,
                adaptive_depth=self.adaptive_depth,
                prob_cutoff=self.prob_cutoff,
                excluded_actions=self.excluded_actions,
                diagnostics_out=step_diag,
            )
            self._boost_tracker.record(step_diag)
            if action is not None:
                self.root.event_generate(TK_ARROW_KEYS[action])

        delay_ms = max(1, int(self.delay * 1000))
        self.root.after(delay_ms, self._agent_tick)

    def run(self) -> dict[str, Any]:
        self.root.after(50, self._agent_tick)
        self.root.mainloop()
        return {
            "score": int(self.engine.score),
            "max_tile": int(self.engine.board.max()),
            "steps": int(self.steps),
            "noop_attempts": int(self.noop_attempts),
            "boost_8192_steps": self._boost_tracker.boost_steps,
            "deep_boost_8192_steps": self._boost_tracker.deep_steps,
            "screenshot": str(self.saved_screenshot) if self.saved_screenshot else None,
        }


_DOM_READ_JS = """
() => {
  const board = [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]];
  const container = document.getElementById("game-board");
  if (container && container.dataset && container.dataset.board) {
    try {
      const parsed = JSON.parse(container.dataset.board);
      const score = Number(container.dataset.score || "0");
      const gameOver = container.dataset.gameOver === "true";
      return { board: parsed, score, gameOver, isLocalGame: true };
    } catch (e) {}
  }

  // Fallback parser compatible with classic play2048.co & 2048game.com DOM classes.
  document.querySelectorAll(".tile-container .tile").forEach((el) => {
    let val = 0;
    let col = -1;
    let row = -1;
    el.classList.forEach((cls) => {
      const valMatch = cls.match(/^tile-(\\d+)$/);
      if (valMatch) val = Math.max(val, Number(valMatch[1]));
      const posMatch = cls.match(/^tile-position-(\\d+)-(\\d+)$/);
      if (posMatch) {
        col = Number(posMatch[1]) - 1;
        row = Number(posMatch[2]) - 1;
      }
    });
    if (row >= 0 && row < 4 && col >= 0 && col < 4 && val > 0) {
      board[row][col] = Math.max(board[row][col], val);
    }
  });

  const extractInt = (raw) => {
    if (!raw) return null;
    const cleaned = String(raw).replace(/,/g, "").trim();
    const match = cleaned.match(/(?<!\\+)\\b(\\d+)\\b/);
    return match ? Number(match[1]) : null;
  };

  let parsedScore = null;
  const directSelectors = [
    ".score-container .value",
    "#score-value",
    "[data-testid='score']",
    "#score",
    "[class*='score-value']",
  ];
  for (const sel of directSelectors) {
    const el = document.querySelector(sel);
    const val = extractInt(el ? el.textContent : null);
    if (val !== null) {
      parsedScore = val;
      break;
    }
  }

  if (parsedScore === null) {
    const scoreContainer = document.querySelector(".score-container");
    if (scoreContainer) {
      const clone = scoreContainer.cloneNode(true);
      clone.querySelectorAll(".score-addition, .score-label, label").forEach((n) => n.remove());
      parsedScore = extractInt(clone.textContent);
    }
  }

  if (parsedScore === null) {
    const candidates = document.querySelectorAll(
      "[class*='score']:not([class*='best']):not([class*='high']):not([class*='sharing']), [id*='score']:not([id*='best'])"
    );
    for (const el of candidates) {
      const val = extractInt(el.textContent);
      if (val !== null) {
        parsedScore = val;
        break;
      }
    }
  }

  const overEl = document.querySelector(".game-message.game-over");
  const wonEl = document.querySelector(".game-message.game-won, .keep-playing-button");
  return {
    board,
    score: parsedScore,
    gameOver: Boolean(overEl),
    gameWon: Boolean(wonEl),
    isLocalGame: false,
  };
}
"""

_HUD_UPDATE_JS = """
({ status, step, actionName, speed }) => {
  const statusEl = document.getElementById("hud-status");
  const stepEl = document.getElementById("hud-step");
  const actionEl = document.getElementById("hud-action");
  const speedEl = document.getElementById("hud-speed");
  if (statusEl) statusEl.textContent = status;
  if (stepEl) stepEl.textContent = String(step);
  if (actionEl) actionEl.textContent = actionName;
  if (speedEl) speedEl.textContent = `${speed.toFixed(1)}/s`;
}
"""

_HUD_INJECT_JS = """
() => {
  if (document.getElementById("agent-hud")) return;
  window.__agentControl = window.__agentControl || { paused: false, delayMs: 120 };
  const hud = document.createElement("div");
  hud.id = "agent-hud";
  hud.style.cssText = "position:fixed;bottom:16px;right:16px;z-index:99999;background:#faf8ef;border:2px solid #bbada0;border-radius:8px;padding:10px 12px;font-family:sans-serif;font-size:12px;color:#3c3a32;box-shadow:0 4px 12px rgba(0,0,0,0.18);";
  hud.innerHTML = `
    <div style="margin-bottom:6px;font-weight:bold;">
      PPO Agent: <span id="hud-status">WATCHING</span> |
      Step: <span id="hud-step">0</span> |
      Move: <span id="hud-action">-</span> |
      Speed: <span id="hud-speed">0.0/s</span>
    </div>
    <button id="agent-pause-btn" type="button">Pause</button>
    <button class="ext-spd" data-delay="300" type="button">0.3s</button>
    <button class="ext-spd" data-delay="120" type="button">0.12s</button>
    <button class="ext-spd" data-delay="0" type="button">MAX</button>
  `;
  document.body.appendChild(hud);
  const pauseBtn = document.getElementById("agent-pause-btn");
  pauseBtn.onclick = () => {
    window.__agentControl.paused = !window.__agentControl.paused;
    pauseBtn.textContent = window.__agentControl.paused ? "Resume" : "Pause";
  };
  hud.querySelectorAll(".ext-spd").forEach((btn) => {
    btn.onclick = () => { window.__agentControl.delayMs = Number(btn.dataset.delay); };
  });
}
"""


class _QuietHandler(SimpleHTTPRequestHandler):
    """Serve static game assets without printing per-request HTTP logs."""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def _start_static_game_server() -> tuple[ThreadingHTTPServer, str]:
    """Serve app/static/game.html over an ephemeral localhost port."""
    static_dir = PROJECT_ROOT / "app" / "static"
    handler = partial(_QuietHandler, directory=str(static_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/game.html"


_RESTART_SELECTORS = (
    "#retry-btn",
    ".retry-button",
    "#new-game-btn",
    ".restart-button",
    "button:has-text('New Game')",
    "button:has-text('Try Again')",
    "a:has-text('New Game')",
    "a:has-text('Try again')",
)


_KEEP_GOING_SELECTORS = (
    ".keep-playing-button",
    "a.keep-playing-button",
    "button.keep-playing-button",
    "button:has-text('Keep going')",
    "a:has-text('Keep going')",
    "button:has-text('Keep Going')",
    "button:has-text('Continue')",
    "a:has-text('Continue')",
)


_BOARD_CONTAINER_SELECTORS = (
    "#game-board",
    ".game-container",
    ".board-container",
    ".grid-container",
)

_HIDE_OVERLAYS_JS = """
() => {
  const selectors = [
    ".game-message",
    "#game-message",
    ".game-over",
    ".game-won",
    ".retry-button",
    "#retry-btn",
    "[class*='game-over']",
    "[class*='overlay']",
  ];
  const hidden = [];
  const seen = new Set();
  for (const sel of selectors) {
    document.querySelectorAll(sel).forEach((el) => {
      if (seen.has(el)) return;
      seen.add(el);
      if (
        el.id === "game-board" ||
        el.classList.contains("game-container") ||
        el.querySelector("#game-board, .game-container")
      ) {
        return;
      }
      hidden.push({
        el,
        display: el.style.display,
        visibility: el.style.visibility,
      });
      el.style.setProperty("display", "none", "important");
      el.style.setProperty("visibility", "hidden", "important");
    });
  }
  window.__hiddenOverlaysBackup = hidden;
  return hidden.length;
}
"""

_RESTORE_OVERLAYS_JS = """
() => {
  const hidden = window.__hiddenOverlaysBackup || [];
  for (const item of hidden) {
    if (!item || !item.el) continue;
    item.el.style.display = item.display || "";
    item.el.style.visibility = item.visibility || "";
  }
  window.__hiddenOverlaysBackup = [];
  return hidden.length;
}
"""


def capture_browser_board_screenshot(
    page: Any,
    *,
    tile_value: int,
    screenshots_dir: Path = DEFAULT_SCREENSHOTS_DIR,
) -> Path | None:
    """Hide overlays and capture ONLY the game board container element as a PNG."""
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = screenshots_dir / f"board_{int(tile_value)}_{stamp}.png"
    suffix = 1
    while out_path.exists():
        out_path = screenshots_dir / f"board_{int(tile_value)}_{stamp}_{suffix}.png"
        suffix += 1

    try:
        page.evaluate(_HIDE_OVERLAYS_JS)
        for selector in _BOARD_CONTAINER_SELECTORS:
            try:
                locator = page.locator(selector).first
                if locator.count() > 0 and locator.is_visible():
                    locator.screenshot(path=str(out_path))
                    print(
                        f"Saved board-only screenshot for tile {int(tile_value)}: {out_path}"
                    )
                    return out_path
            except Exception:
                continue
        return None
    finally:
        try:
            page.evaluate(_RESTORE_OVERLAYS_JS)
        except Exception:
            pass


def dismiss_keep_going_overlay(page: Any) -> bool:
    """Click any 'Keep going' / 'Continue' overlay button so play continues past 2048."""
    for selector in _KEEP_GOING_SELECTORS:
        try:
            locator = page.locator(selector).first
            if locator.count() > 0 and locator.is_visible():
                locator.click()
                page.wait_for_timeout(150)
                page.evaluate("() => document.body.focus()")
                print("Dismissed 2048 milestone overlay ('Keep going'); continuing endless play.")
                return True
        except Exception:
            continue
    return False


def _open_or_redirect_game_page(page: Any, target_url: str) -> None:
    """Navigate to target_url and switch from play2048.co canvas to classic DOM if needed."""
    page.goto(target_url, wait_until="domcontentloaded")
    page.wait_for_timeout(600)

    has_dom_tiles = page.evaluate(
        "() => Boolean(document.querySelector('#game-board, .tile-container .tile'))"
    )
    if not has_dom_tiles:
        classic_href = page.evaluate(
            "() => document.querySelector('a[href*=\"classic.play2048.co\"]')?.href || null"
        )
        if classic_href:
            print(
                f"Detected canvas-based page at {target_url}; switching to DOM-readable classic 2048 at {classic_href}"
            )
            page.goto(classic_href, wait_until="domcontentloaded")
            page.wait_for_timeout(600)


def restart_browser_game(page: Any, target_url: str, delay_ms: int) -> None:
    """Start a fresh 2048 game in the browser by clicking restart or reloading."""
    restarted = False
    for selector in _RESTART_SELECTORS:
        try:
            locator = page.locator(selector).first
            if locator.count() > 0 and locator.is_visible():
                locator.click()
                page.wait_for_timeout(300)
                state = page.evaluate(_DOM_READ_JS)
                board = np.array(state["board"], dtype=np.int64)
                if not state.get("gameOver") and int(board.max()) <= 4:
                    restarted = True
                    break
        except Exception:
            continue

    if not restarted:
        _open_or_redirect_game_page(page, target_url)

    page.evaluate(_HUD_INJECT_JS)
    page.evaluate(f"window.__agentControl.delayMs = {int(delay_ms)};")
    page.evaluate("() => document.body.focus()")


def hold_browser_on_game_over(page: Any, poll_ms: int = 250) -> None:
    """Keep an interactive browser window open after Game Over until closed."""
    if page.is_closed():
        return
    print(
        "Game Over screen held open. Close the browser window (or press Ctrl+C) to exit."
    )
    try:
        while not page.is_closed():
            page.wait_for_timeout(poll_ms)
    except KeyboardInterrupt:
        pass
    except Exception:
        # Playwright raises TargetClosedError when the user closes the window.
        pass


def run_browser_ui_agent(
    *,
    model: Any | None = None,
    model_path: Path | None = None,
    url: str | None = None,
    delay: float = 0.12,
    lookahead_depth: int = 4,
    rollouts_per_branch: int = 6,
    horizon: int = 20,
    ppo_endgame_scale: float = 1.0,
    evaluator: str = "hybrid",
    ntuple_weights_path: Path | None = None,
    ntuple_stage_8k_path: Path | None = None,
    ntuple_stage_16k_path: Path | None = None,
    ntuple_evaluator: NTupleTDEvaluator | None = None,
    ntuple_deshape: bool = True,
    ntuple_endgame_depth5: bool = True,
    ntuple_endgame_16384: bool = False,
    adaptive_depth: bool = False,
    prob_cutoff: float = 0.0,
    headless: bool = False,
    auto_close: bool = False,
    hold_on_game_over: bool = True,
    max_steps: int | None = None,
    games: int = 1,
    bests_dir: Path = DEFAULT_BESTS_DIR,
    screenshot_tile: int = 8192,
    screenshots_dir: Path | None = None,
    stop_on_screenshot: bool = False,
    reloader: ModelReloader | None = None,
) -> list[dict[str, Any]]:
    """Connect Playwright to a live browser 2048 UI, playing consecutive games."""
    eff_screenshots_dir = _resolve_screenshots_dir(bests_dir, screenshots_dir)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Browser mode requires Playwright and Chromium.\n"
            "Install them with:\n"
            "  pip install playwright\n"
            "  python -m playwright install chromium\n"
            "Or run the zero-extra-deps Tkinter GUI instead (--mode tk)."
        ) from exc

    active_eval, active_ntuple = resolve_ntuple_evaluator(
        evaluator,
        ntuple_weights_path,
        ntuple_evaluator,
        ntuple_stage_8k_path=ntuple_stage_8k_path,
        ntuple_stage_16k_path=ntuple_stage_16k_path,
    )
    active_reloader = reloader or ModelReloader(
        explicit_path=model_path,
        initial_model=model,
    )

    server: ThreadingHTTPServer | None = None
    target_url = url
    if target_url is None:
        server, target_url = _start_static_game_server()

    results: list[dict[str, Any]] = []
    try:
        with sync_playwright() as pw:
            browser = None
            for channel in ("chrome", "msedge", None):
                try:
                    kwargs: dict[str, Any] = {"headless": headless}
                    if channel is not None:
                        kwargs["channel"] = channel
                    browser = pw.chromium.launch(**kwargs)
                    break
                except Exception:
                    continue
            if browser is None:
                raise RuntimeError(
                    "Could not launch Chrome, Edge, or Chromium via Playwright. "
                    "Install Chromium with: python -m playwright install chromium "
                    "(or run instant local GUI with --mode tk)."
                )

            page = browser.new_page(viewport={"width": 640, "height": 760}, device_scale_factor=2)
            _open_or_redirect_game_page(page, target_url)
            page.evaluate(_HUD_INJECT_JS)
            page.evaluate(f"window.__agentControl.delayMs = {int(delay * 1000)};")
            page.evaluate("() => document.body.focus()")

            total_label = "inf" if games <= 0 else str(games)
            game_idx = 0
            stop_requested = False
            while (games <= 0 or game_idx < games) and not stop_requested:
                game_idx += 1
                if page.is_closed():
                    break

                if active_eval == "ntuple" and active_ntuple is not None and model is None:
                    try:
                        active_model, reloaded = active_reloader.get_model()
                    except (FileNotFoundError, ImportError):
                        active_model, reloaded = None, False
                else:
                    active_model, reloaded = active_reloader.get_model()
                if reloaded and active_reloader.loaded_path is not None:
                    print(
                        f"Loaded checkpoint for game {game_idx}: {active_reloader.loaded_path}"
                    )

                if game_idx > 1:
                    ctrl_before = page.evaluate(
                        "() => window.__agentControl || {delayMs: 120}"
                    )
                    restart_browser_game(
                        page,
                        target_url,
                        int(ctrl_before.get("delayMs", int(delay * 1000))),
                    )

                steps = 0
                noop_attempts = 0
                inferred_score = 0
                score = 0
                max_tile = 0
                last_action_name = "-"
                start_time = time.perf_counter()
                excluded: set[int] = set()
                boost_tracker = _Boost8192Tracker(f"Game {game_idx}")
                board_screenshot_path: Path | None = None
                seen_milestones: set[int] = set()

                while not page.is_closed():
                    ctrl = page.evaluate(
                        "() => window.__agentControl || {paused:false, delayMs:120}"
                    )
                    state = page.evaluate(_DOM_READ_JS)
                    if state.get("gameWon"):
                        if dismiss_keep_going_overlay(page):
                            excluded.clear()
                            state = page.evaluate(_DOM_READ_JS)

                    board = np.array(state["board"], dtype=np.int64)
                    score = resolve_live_score(state["score"], inferred_score)
                    max_tile = int(board.max())
                    game_over = bool(state["gameOver"]) or (
                        len(Env2048.valid_moves_for_board(board)) == 0
                    )

                    if (
                        screenshot_tile > 0
                        and board_screenshot_path is None
                        and max_tile >= screenshot_tile
                    ):
                        board_screenshot_path = capture_browser_board_screenshot(
                            page,
                            tile_value=max_tile,
                            screenshots_dir=screenshots_dir,
                        )
                        if board_screenshot_path is not None and stop_on_screenshot:
                            stop_requested = True
                            break

                    elapsed = max(1e-6, time.perf_counter() - start_time)
                    speed = steps / elapsed
                    status = (
                        "GAME OVER"
                        if game_over
                        else ("PAUSED" if ctrl["paused"] else "WATCHING")
                    )
                    page.evaluate(
                        _HUD_UPDATE_JS,
                        {
                            "status": status,
                            "step": steps,
                            "actionName": last_action_name,
                            "speed": speed,
                        },
                    )

                    if game_over or (max_steps is not None and steps >= max_steps):
                        break

                    if ctrl["paused"]:
                        page.wait_for_timeout(100)
                        continue

                    step_diag: dict[str, Any] = {}
                    action = choose_best_valid_action(
                        active_model,
                        board,
                        lookahead_depth=lookahead_depth,
                        rollouts_per_branch=rollouts_per_branch,
                        horizon=horizon,
                        ppo_endgame_scale=ppo_endgame_scale,
                        evaluator=active_eval,
                        ntuple_evaluator=active_ntuple,
                        ntuple_deshape=ntuple_deshape,
                        ntuple_endgame_depth5=ntuple_endgame_depth5,
                        ntuple_endgame_16384=ntuple_endgame_16384,
                        adaptive_depth=adaptive_depth,
                        prob_cutoff=prob_cutoff,
                        excluded_actions=excluded,
                        diagnostics_out=step_diag,
                    )
                    boost_tracker.record(step_diag)
                    if action is None:
                        break

                    page.keyboard.press(BROWSER_ARROW_KEYS[action])
                    delay_ms = int(ctrl["delayMs"])
                    if state.get("isLocalGame"):
                        if delay_ms > 0:
                            page.wait_for_timeout(delay_ms)
                    else:
                        page.wait_for_timeout(max(50, delay_ms))
                        page.evaluate(
                            "() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))"
                        )

                    after_state = page.evaluate(_DOM_READ_JS)
                    after_board = np.array(after_state["board"], dtype=np.int64)
                    if np.array_equal(after_board, board):
                        if after_state.get("gameWon") and dismiss_keep_going_overlay(page):
                            excluded.clear()
                            continue
                        noop_attempts += 1
                        excluded.add(action)
                    else:
                        _, merge_gain = Env2048._simulate_move(board, action)
                        inferred_score += int(merge_gain)
                        steps += 1
                        score = resolve_live_score(after_state["score"], inferred_score)
                        max_tile = int(after_board.max())
                        last_action_name = ACTION_NAMES[action]
                        excluded.clear()
                        if max_tile >= MILESTONE_TILES[0] and any(
                            max_tile >= m and m not in seen_milestones for m in MILESTONE_TILES
                        ):
                            save_milestone_if_new(
                                after_board,
                                score=score,
                                max_tile=max_tile,
                                steps=steps,
                                mode="browser",
                                bests_dir=bests_dir,
                            )
                            for m in MILESTONE_TILES:
                                if max_tile >= m:
                                    seen_milestones.add(m)
                        if (
                            screenshot_tile > 0
                            and board_screenshot_path is None
                            and max_tile >= screenshot_tile
                        ):
                            board_screenshot_path = capture_browser_board_screenshot(
                                page,
                                tile_value=max_tile,
                                screenshots_dir=eff_screenshots_dir,
                            )
                            if board_screenshot_path is not None and max_tile >= MILESTONE_TILES[0]:
                                _mirror_png_to_bests_screenshots(
                                    board_screenshot_path, bests_dir=bests_dir
                                )
                            if board_screenshot_path is not None and stop_on_screenshot:
                                stop_requested = True
                                break
                        for hi_tile in (16384, *MILESTONE_TILES):
                            if (
                                not stop_requested
                                and max_tile >= hi_tile
                                and hi_tile not in seen_milestones
                                and (
                                    screenshot_tile <= 0
                                    or hi_tile > screenshot_tile
                                    or board_screenshot_path is not None
                                )
                            ):
                                hi_shot = capture_browser_board_screenshot(
                                    page,
                                    tile_value=max_tile,
                                    screenshots_dir=eff_screenshots_dir,
                                )
                                if hi_shot is not None and hi_tile >= MILESTONE_TILES[0]:
                                    _mirror_png_to_bests_screenshots(hi_shot, bests_dir=bests_dir)
                                seen_milestones.add(hi_tile)

                elapsed = max(1e-6, time.perf_counter() - start_time)
                speed = steps / elapsed
                saved_shot = save_best_if_record(
                    score=score,
                    max_tile=max_tile,
                    steps=steps,
                    mode="browser",
                    capture_fn=lambda path: page.screenshot(
                        path=str(path), full_page=False
                    ),
                    bests_dir=bests_dir,
                    board=board,
                )
                if saved_shot is not None and not stop_requested:
                    _save_board_png_to_dirs(
                        board,
                        prefix=f"board_record_{score}_max_{max_tile}",
                        score=score,
                        best_score=score,
                        bests_dir=bests_dir,
                        screenshots_dir=eff_screenshots_dir,
                    )
                print(
                    f"Browser Live UI (game {game_idx}/{total_label}) finished -> "
                    f"Score: {score} | Max Tile: {max_tile} | "
                    f"Steps: {steps} | Time: {format_duration(elapsed)} ({speed:.1f} moves/s) | "
                    f"No-op retries: {noop_attempts}{boost_tracker.summary_suffix()}"
                )
                results.append(
                    {
                        "game": game_idx,
                        "score": score,
                        "max_tile": max_tile,
                        "steps": steps,
                        "elapsed": elapsed,
                        "speed": speed,
                        "noop_attempts": noop_attempts,
                        "boost_8192_steps": boost_tracker.boost_steps,
                        "deep_boost_8192_steps": boost_tracker.deep_steps,
                        "screenshot": str(saved_shot) if saved_shot else None,
                        "board_screenshot": (
                            str(board_screenshot_path)
                            if board_screenshot_path
                            else None
                        ),
                    }
                )
                if not headless and not page.is_closed() and not stop_requested:
                    page.wait_for_timeout(800 if (games <= 0 or game_idx < games) else 1200)

            if hold_on_game_over and not headless and not auto_close:
                hold_browser_on_game_over(page)

            try:
                browser.close()
            except Exception:
                pass
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()

    return results


def run_fast_local_games(
    *,
    model: Any | None = None,
    model_path: Path | None = None,
    games: int = 1,
    lookahead_depth: int = 4,
    rollouts_per_branch: int = 6,
    horizon: int = 20,
    ppo_endgame_scale: float = 1.0,
    evaluator: str = "hybrid",
    ntuple_weights_path: Path | None = None,
    ntuple_stage_8k_path: Path | None = None,
    ntuple_stage_16k_path: Path | None = None,
    ntuple_evaluator: NTupleTDEvaluator | None = None,
    ntuple_deshape: bool = True,
    ntuple_endgame_depth5: bool = True,
    ntuple_endgame_16384: bool = False,
    adaptive_depth: bool = False,
    prob_cutoff: float = 0.0,
    seed: int | None = None,
    max_steps: int | None = None,
    bests_dir: Path = DEFAULT_BESTS_DIR,
    screenshot_tile: int = 8192,
    screenshots_dir: Path | None = None,
    reloader: ModelReloader | None = None,
) -> list[dict[str, Any]]:
    """Run fast local 2048 games with checkpoint hot-reload and save bests/."""
    eff_screenshots_dir = _resolve_screenshots_dir(bests_dir, screenshots_dir)
    active_eval, active_ntuple = resolve_ntuple_evaluator(
        evaluator,
        ntuple_weights_path,
        ntuple_evaluator,
        ntuple_stage_8k_path=ntuple_stage_8k_path,
        ntuple_stage_16k_path=ntuple_stage_16k_path,
    )
    active_reloader = reloader or ModelReloader(
        explicit_path=model_path,
        initial_model=model,
    )
    env = Env2048(seed=seed)
    results: list[dict[str, Any]] = []
    total_label = "inf" if games <= 0 else str(games)
    game_idx = 0

    while games <= 0 or game_idx < games:
        game_idx += 1
        if active_eval == "ntuple" and active_ntuple is not None and model is None:
            try:
                active_model, reloaded = active_reloader.get_model()
            except (FileNotFoundError, ImportError):
                active_model, reloaded = None, False
        else:
            active_model, reloaded = active_reloader.get_model()
        if reloaded and active_reloader.loaded_path is not None:
            print(
                f"Loaded checkpoint for game {game_idx}: {active_reloader.loaded_path}"
            )

        game_seed = None if seed is None else seed + game_idx - 1
        board = env.reset(seed=game_seed)
        steps = 0
        boost_tracker = _Boost8192Tracker(f"Game {game_idx}")
        seen_milestones: set[int] = set()
        seen_board_shots: set[int] = set()
        start_time = time.perf_counter()

        while not env.is_game_over():
            if max_steps is not None and steps >= max_steps:
                break
            step_diag: dict[str, Any] = {}
            action = choose_best_valid_action(
                active_model,
                board,
                lookahead_depth=lookahead_depth,
                rollouts_per_branch=rollouts_per_branch,
                horizon=horizon,
                ppo_endgame_scale=ppo_endgame_scale,
                evaluator=active_eval,
                ntuple_evaluator=active_ntuple,
                ntuple_deshape=ntuple_deshape,
                ntuple_endgame_depth5=ntuple_endgame_depth5,
                ntuple_endgame_16384=ntuple_endgame_16384,
                adaptive_depth=adaptive_depth,
                prob_cutoff=prob_cutoff,
                diagnostics_out=step_diag,
            )
            boost_tracker.record(step_diag)
            if action is None:
                break
            board, _, _, info = env.step(action)
            if info["moved"]:
                steps += 1
                cur_max = int(board.max())
                if cur_max >= MILESTONE_TILES[0] and any(
                    cur_max >= m and m not in seen_milestones for m in MILESTONE_TILES
                ):
                    save_milestone_if_new(
                        board,
                        score=int(env.score),
                        max_tile=cur_max,
                        steps=steps,
                        mode="fast",
                        bests_dir=bests_dir,
                    )
                    for m in MILESTONE_TILES:
                        if cur_max >= m:
                            seen_milestones.add(m)
                shot_targets = [16384, *MILESTONE_TILES]
                if screenshot_tile >= 16384:
                    shot_targets.insert(0, int(screenshot_tile))
                for target_t in shot_targets:
                    if cur_max >= target_t and target_t not in seen_board_shots:
                        seen_board_shots.add(target_t)
                        _save_board_png_to_dirs(
                            board,
                            prefix=f"board_{cur_max}",
                            score=int(env.score),
                            best_score=int(env.score),
                            bests_dir=bests_dir,
                            screenshots_dir=eff_screenshots_dir,
                            mirror_to_bests=int(target_t) >= MILESTONE_TILES[0],
                        )

        elapsed = max(1e-6, time.perf_counter() - start_time)
        speed = steps / elapsed
        score = int(env.score)
        flat_sorted = np.sort(board.ravel())
        max_tile = int(flat_sorted[-1])
        second_max_tile = int(flat_sorted[-2])
        empty_cells = int(np.sum(board == 0))
        top_left_corner = max_tile > 0 and int(board[0, 0]) == max_tile
        corner_pos: str | None = None
        for r, c in ((0, 0), (0, 3), (3, 0), (3, 3)):
            if max_tile > 0 and int(board[r, c]) == max_tile:
                corner_pos = f"({r},{c})"
                break
        in_corner = corner_pos is not None
        corner_label = f"yes@{corner_pos}" if in_corner else "no"
        saved_shot = save_best_if_record(
            score=score,
            max_tile=max_tile,
            steps=steps,
            mode="fast",
            capture_fn=lambda path, b=board.copy(), sc=score, mt=max_tile, st=steps: render_board_png(
                b,
                score=sc,
                max_tile=mt,
                steps=st,
                output_path=path,
            ),
            bests_dir=bests_dir,
            board=board,
        )
        if saved_shot is not None:
            _save_board_png_to_dirs(
                board,
                prefix=f"board_record_{score}_max_{max_tile}",
                score=score,
                best_score=score,
                bests_dir=bests_dir,
                screenshots_dir=eff_screenshots_dir,
            )
        print(
            f"Fast Local (game {game_idx}/{total_label}) -> "
            f"Score: {score} | Max Tile: {max_tile} | "
            f"2nd Max: {second_max_tile} | Empty: {empty_cells} | "
            f"Corner: {corner_label} | Moves: {steps} | "
            f"Time: {format_duration(elapsed)} ({speed:.1f} moves/s){boost_tracker.summary_suffix()}"
        )
        results.append(
            {
                "game": game_idx,
                "score": score,
                "max_tile": max_tile,
                "second_max_tile": second_max_tile,
                "empty_cells": empty_cells,
                "in_corner": in_corner,
                "top_left_corner": top_left_corner,
                "corner_position": corner_pos,
                "steps": steps,
                "elapsed": elapsed,
                "speed": speed,
                "boost_8192_steps": boost_tracker.boost_steps,
                "deep_boost_8192_steps": boost_tracker.deep_steps,
                "screenshot": str(saved_shot) if saved_shot else None,
            }
        )

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Connect the PPO + lookahead agent to a browser, Tkinter, or fast local runner."
    )
    parser.add_argument(
        "--mode",
        choices=("browser", "tk", "fast"),
        default="browser",
        help="Execution mode: 'browser' (Playwright), 'tk' (Tkinter desktop), or 'fast' (local headless).",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Optional live 2048 browser URL (default serves local app/static/game.html).",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=1,
        help="Number of games to run in browser or fast mode (0 runs continuously).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.12,
        help="Initial delay in seconds between arrow-key moves.",
    )
    parser.add_argument(
        "--lookahead-depth",
        type=int,
        default=4,
        help="Expectimax lookahead depth (adaptive up to 5/6 in tight endgames; 0 = policy only).",
    )
    parser.add_argument(
        "--rollouts-per-branch",
        "--rollouts",
        dest="rollouts_per_branch",
        type=int,
        default=6,
        help="Rollouts sampled per valid branch when --lookahead-depth > 0.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=20,
        help="Forward rollout horizon steps evaluated per branch.",
    )
    parser.add_argument(
        "--ppo-endgame-scale",
        type=float,
        default=1.0,
        help="Scale factor applied to PPO policy/critic bonus when max_tile >= 4096 (default: 1.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for Tkinter or fast mode.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional maximum steps before stopping.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run browser mode headlessly (for automated checks).",
    )
    parser.add_argument(
        "--auto-close",
        action="store_true",
        help="Close Tkinter or interactive browser window automatically when the game ends or --max-steps is reached.",
    )
    parser.add_argument(
        "--hold-on-game-over",
        dest="hold_on_game_over",
        action="store_true",
        default=True,
        help="Keep interactive browser window open on the Game Over overlay until closed (default: enabled unless --headless or --auto-close).",
    )
    parser.add_argument(
        "--no-hold-on-game-over",
        dest="hold_on_game_over",
        action="store_false",
        help="Exit browser mode immediately after the final game instead of holding on the Game Over screen.",
    )
    parser.add_argument(
        "--bests-dir",
        type=Path,
        default=DEFAULT_BESTS_DIR,
        help="Directory to store best_score.json and record-breaking screenshots.",
    )
    parser.add_argument(
        "--screenshot-tile",
        type=int,
        default=8192,
        help="Capture a board-only browser screenshot once max_tile reaches this value (0 disables; default: 8192).",
    )
    parser.add_argument(
        "--screenshots-dir",
        type=Path,
        default=DEFAULT_SCREENSHOTS_DIR,
        help="Directory for board-only milestone screenshots in browser mode (default: screenshots/).",
    )
    parser.add_argument(
        "--stop-on-screenshot",
        action="store_true",
        help="Stop live browser mode immediately after capturing the --screenshot-tile board screenshot.",
    )
    parser.add_argument(
        "--model",
        "--model-path",
        dest="model_path",
        type=Path,
        default=None,
        help="Optional explicit PPO checkpoint path (defaults to ppo_2048_best.zip if present, else ppo_2048.zip).",
    )
    parser.add_argument(
        "--evaluator",
        choices=("hybrid", "ntuple"),
        default="hybrid",
        help="Branch/leaf evaluator: 'hybrid' (default bitboard + PPO) or 'ntuple' (afterstate N-tuple TD).",
    )
    parser.add_argument(
        "--ntuple-weights",
        type=Path,
        default=None,
        help="Optional path to saved N-tuple TD weights (.npz) used with --evaluator ntuple.",
    )
    parser.add_argument(
        "--ntuple-stage-8k",
        type=Path,
        default=None,
        help="Optional N-tuple checkpoint (.npz) used for boards with max_tile >= 8192.",
    )
    parser.add_argument(
        "--ntuple-stage-16k",
        type=Path,
        default=None,
        help="Optional N-tuple checkpoint (.npz) used for boards with max_tile >= 16384.",
    )
    parser.add_argument(
        "--no-ntuple-deshape",
        action="store_true",
        help="Disable +phi corner de-shaping at inference when using --evaluator ntuple.",
    )
    parser.add_argument(
        "--no-ntuple-endgame-depth5",
        action="store_true",
        help="Disable adaptive depth=5 endgame deepening when using --evaluator ntuple at depth=4.",
    )
    parser.add_argument(
        "--ntuple-endgame-16384",
        action="store_true",
        help="Enable deeper endgame search (depth=5 for empty<=6, depth=6 for empty<=3) when 8192+4096 are on the board.",
    )
    parser.add_argument(
        "--adaptive-depth",
        action="store_true",
        help="Dynamically bump lookahead_depth when empty cells drop (<=5 -> base+1; <=3 with max_tile>=16384 -> min(base+2, 6 or 8 with --prob-cutoff)).",
    )
    parser.add_argument(
        "--prob-cutoff",
        type=float,
        default=0.0,
        help="Cumulative branch spawn probability cutoff in Expectimax chance nodes (0.0 disables override).",
    )
    parser.add_argument(
        "--render-showcase",
        action="store_true",
        help="Re-render bests/best_score.json into a GitHub-ready showcase PNG and exit.",
    )
    parser.add_argument(
        "--showcase-path",
        type=Path,
        default=DEFAULT_SCREENSHOTS_DIR / "github_best_showcase.png",
        help="Output PNG path when using --render-showcase (default: screenshots/github_best_showcase.png).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.render_showcase:
        render_best_showcase(
            bests_dir=args.bests_dir,
            output_path=args.showcase_path,
        )
        raise SystemExit(0)
    reloader = ModelReloader(explicit_path=args.model_path)
    ntuple_deshape = not args.no_ntuple_deshape
    ntuple_endgame_depth5 = not args.no_ntuple_endgame_depth5
    ntuple_endgame_16384 = bool(args.ntuple_endgame_16384)
    adaptive_depth = bool(args.adaptive_depth)
    if args.mode == "tk":
        app = LiveTk2048App(
            reloader=reloader,
            delay=args.delay,
            lookahead_depth=args.lookahead_depth,
            rollouts_per_branch=args.rollouts_per_branch,
            horizon=args.horizon,
            ppo_endgame_scale=args.ppo_endgame_scale,
            evaluator=args.evaluator,
            ntuple_weights_path=args.ntuple_weights,
            ntuple_stage_8k_path=args.ntuple_stage_8k,
            ntuple_stage_16k_path=args.ntuple_stage_16k,
            ntuple_deshape=ntuple_deshape,
            ntuple_endgame_depth5=ntuple_endgame_depth5,
            ntuple_endgame_16384=ntuple_endgame_16384,
            adaptive_depth=adaptive_depth,
            prob_cutoff=args.prob_cutoff,
            seed=args.seed,
            max_steps=args.max_steps,
            auto_close=args.auto_close,
            bests_dir=args.bests_dir,
            screenshot_tile=args.screenshot_tile,
            screenshots_dir=args.screenshots_dir,
        )
        app.run()
    elif args.mode == "fast":
        run_fast_local_games(
            reloader=reloader,
            games=args.games,
            lookahead_depth=args.lookahead_depth,
            rollouts_per_branch=args.rollouts_per_branch,
            horizon=args.horizon,
            ppo_endgame_scale=args.ppo_endgame_scale,
            evaluator=args.evaluator,
            ntuple_weights_path=args.ntuple_weights,
            ntuple_stage_8k_path=args.ntuple_stage_8k,
            ntuple_stage_16k_path=args.ntuple_stage_16k,
            ntuple_deshape=ntuple_deshape,
            ntuple_endgame_depth5=ntuple_endgame_depth5,
            ntuple_endgame_16384=ntuple_endgame_16384,
            adaptive_depth=adaptive_depth,
            prob_cutoff=args.prob_cutoff,
            seed=args.seed,
            max_steps=args.max_steps,
            bests_dir=args.bests_dir,
            screenshot_tile=args.screenshot_tile,
            screenshots_dir=args.screenshots_dir,
        )
    else:
        try:
            run_browser_ui_agent(
                reloader=reloader,
                url=args.url,
                delay=args.delay,
                lookahead_depth=args.lookahead_depth,
                rollouts_per_branch=args.rollouts_per_branch,
                horizon=args.horizon,
                ppo_endgame_scale=args.ppo_endgame_scale,
                evaluator=args.evaluator,
                ntuple_weights_path=args.ntuple_weights,
                ntuple_stage_8k_path=args.ntuple_stage_8k,
                ntuple_stage_16k_path=args.ntuple_stage_16k,
                ntuple_deshape=ntuple_deshape,
                ntuple_endgame_depth5=ntuple_endgame_depth5,
                ntuple_endgame_16384=ntuple_endgame_16384,
                adaptive_depth=adaptive_depth,
                prob_cutoff=args.prob_cutoff,
                headless=args.headless,
                auto_close=args.auto_close,
                hold_on_game_over=args.hold_on_game_over,
                max_steps=args.max_steps,
                games=args.games,
                bests_dir=args.bests_dir,
                screenshot_tile=args.screenshot_tile,
                screenshots_dir=args.screenshots_dir,
                stop_on_screenshot=args.stop_on_screenshot,
            )
        except RuntimeError as exc:
            print(f"[browser mode] {exc}", file=sys.stderr)
            raise SystemExit(1)
