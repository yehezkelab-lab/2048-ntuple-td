# 2048 Reinforcement Learning & N-Tuple TD Agent

A complete 4×4 **2048** engine, 64-bit bitboard simulator, **C-accelerated 6-tuple backoff TD(0) evaluator** (`src/c_ntuple_td.c` + `src/ntuple_td.py`), Stable-Baselines3 **PPO** + Expectimax hybrid planner, live Playwright/Tkinter/headless runner, FastAPI inference service, and Gradio web UI.

## Verified Best Run

- **Best Score:** **366,280**
- **Max Tiles Reached:** `16384 + 8192 + 4096` (`13,881` steps)
- **Engine:** Undiscounted 6-tuple backoff N-Tuple TD (`6tuple_backoff`, `gamma=1.0`, `corner_shaping=0.0`) + C Expectimax (`depth=4` / endgame deepening)

![2048 Best Run Showcase — Score 366,280 (16384 + 8192 + 4096)](screenshots/github_best_showcase.png)

## Benchmarks

Measured via [scripts/benchmark_ntuple.py](scripts/benchmark_ntuple.py) (`20` local headless games, `seed=100`, C backend enabled, runtime `30m 51.1s`) using `models\ntuple_td_6t_backoff_g1_2m5.npz` with `--evaluator ntuple --lookahead-depth 4 --ntuple-endgame-16384 --adaptive-depth` (saved to [bests/benchmark_summary.json](bests/benchmark_summary.json)):

| Metric | Result (`N = 20`) |
| --- | --- |
| Average Score | **143,491.8** |
| Median Score | **167,330.0** |
| Max Score | **177,324** (min: `71,076`) |
| Throughput | **65.36 moves/s** (`120,984` moves) |
| Reach Rate `>= 2048` | **100.0%** (`20/20`) |
| Reach Rate `>= 4096` | **100.0%** (`20/20`) |
| Reach Rate `>= 8192` | **75.0%** (`15/20`) |
| Reach Rate `>= 16384` | **0.0%** (`0/20` in `seed=100`, `depth=4`; see seed/regime breakdown below; `16384+8192+4096` peak observed in longer `--mode fast` runs) |
| Reach Rate `>= 32768` | **0.0%** (`0/20`) |

### Multi-Stage & Seed/Depth Regimes (`16384` Reach & `conv_8k_to_16k`)

Conditional `16384` conversion (`conv_8k_to_16k = count_16384 / count_8192`) separated by evaluation seed and lookahead regime:

| Checkpoint / Candidate | Regime (`seed`, `games`, `depth`) | Avg Score | Median Score | `>= 8192` | `>= 16384` | `conv_8k_to_16k` | Throughput |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2m5` Baseline | `seed=100`, `20g`, `d=4` | `143,491.8` | `167,330.0` | `15/20` (`75.0%`) | `0/20` (`0.0%`) | `0/15` (`0.00%`) | `65.36 moves/s` |
| `staged_replay` (experimental, 29k buffer, Py root) | `seed=100`, `20g`, `d=4` | `131,974.0` | `131,746.0` | `15/20` (`75.0%`) | `1/20` (`5.0%`) | `1/15` (`6.67%`) | `77.52 moves/s` |
| `staged_r48k` (experimental, 48k buffer, C leaf) | `seed=100`, `20g`, `d=4` | `146,834.4` | `147,090.0` | `15/20` (`75.0%`) | `2/20` (`10.0%`) | `2/15` (`13.33%`) | `77.31 moves/s` |
| `ntuple_v2_ckpt_3m_2m_staged` (`6tuple_v2_backoff`, `seed=100`-only experiment) | `seed=100`, `20g`, `d=4` | `182,957.6` | `168,528.0` | **`19/20`** (`95.0%`) | `5/20` (`25.0%`) | `5/19` (`26.32%`) | `50.89 moves/s` |
| **`ntuple_v2_ckpt_2m`** (**top candidate**, `6tuple_v2_backoff`) | `seed=100`, `20g`, `d=4` | **`189,234.0`** | **`175,284.0`** | `16/20` (`80.0%`) | **`7/20`** (`35.0%`) | **`7/16` (`43.75%`)** | `48.40 moves/s` |
| `2m5` Baseline | `seed=200`, `50g`, `d=4` | `142,230.3` | `157,052.0` | `38/50` (`76.0%`) | `2/50` (`4.0%`) | `2/38` (`5.26%`) | `62.68 moves/s` |
| `2m5` Baseline (pre-PR1 C) | `seed=200`, `50g`, `d=5` | `144,801.7` | `166,230.0` | `38/50` (`76.0%`) | `2/50` (`4.0%`) | `2/38` (`5.26%`) | `31.82 moves/s` |
| `staged_r48k` (experimental, 48k buffer, C leaf) | `seed=200`, `50g`, `d=5` | `141,545.4` | `153,554.0` | `38/50` (`76.0%`) | `3/50` (`6.0%`) | `3/38` (`7.89%`) | **`40.12 moves/s`** |
| **`ntuple_v2_ckpt_2m`** (**top candidate**, `6tuple_v2_backoff`) | `seed=200`, `50g`, `d=5` | **`178,514.0`** | **`173,232.0`** | **`46/50` (`92.0%`)** | **`10/50` (`20.0%`)** | **`10/46` (`21.74%`)** | `28.48 moves/s` |

> **Notes:** All runs use `--ntuple-endgame-16384 --adaptive-depth`. `ntuple_v2_ckpt_2m` (`6tuple_v2_backoff`: 6×4-tuple + 6×6-tuple, `385.5 MB` RAM) is the top experimental candidate, reaching `178,514.0` avg (`50/50 >= 4096`, `36/46 = 78.3%` `8192+4096`, `10/50 >= 16384`, `max: 336,860`) out-of-sample on `seed=200` (`depth=5`), while `ntuple_v2_ckpt_3m_2m_staged` was evaluated on `seed=100` only (`max: 337,064`). The `31.82 -> 40.12 moves/s` gain on `6tuple_backoff` (`staged_r48k`) largely reflects inheriting `perf/c-expectimax-tt-ordering` (`2708056`), while `f3778bc` staged C routing adds `<1%` overhead (`+0.54%` at `empty=2`, `+0.92%` at `empty=3`). `2m5` remains the protected `v1.0.0` default baseline.

Reproduce cleanly anytime:
```powershell
python scripts\benchmark_ntuple.py --games 20 --seed 100
```

> **Local Benchmark vs. Live Browser UI:** The table above measures pure engine + C Expectimax search throughput locally (`--mode fast`, zero UI rendering delay). Live browser mode (`--mode browser --url https://classic.play2048.co/`) plays the exact same algorithm over real keyboard events in Chromium with additional DOM polling, animation frame synchronization, and `--delay` pacing.

## Weights & Quickstart

Go from zero to watching the AI play live in 3 steps:

### Step 1: Clone, Install & Build C Engine
```powershell
git clone https://github.com/yehezkelab-lab/2048-ntuple-td.git
cd 2048-ntuple-td
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\scripts\build_c_ntuple.ps1
pip install playwright
python -m playwright install chromium
```
> Note: `.\scripts\build_c_ntuple.ps1` compiles `src/c_ntuple_td.dll` via MSVC Build Tools for high-speed C Expectimax search (optional—pure-Python fallback also runs automatically). `playwright` + Chromium power the live browser UI below.

### Step 2: Fetch Pre-Trained `v1.0.0` Weights
```powershell
.\scripts\setup_weights.ps1
```
> Or download both `ntuple_td_6t_backoff_g1_2m5.npz` and `ntuple_td_6t_backoff_g1_2m5.json` manually from the **`v1.0.0`** [GitHub Releases](https://github.com/yehezkelab-lab/2048-ntuple-td/releases) page and place them inside `models/`.

### Step 3: Watch the AI Play Live (`--mode browser` Primary)
- **Primary — Live Browser UI (`https://classic.play2048.co/`):**
```powershell
python -m src.live_ui_agent --mode browser --url https://classic.play2048.co/ --evaluator ntuple --ntuple-weights models\ntuple_td_6t_backoff_g1_2m5.npz --lookahead-depth 4 --ntuple-endgame-16384 --adaptive-depth --delay 0.05
```
> Note: Passing `--url https://play2048.co/` also works—the agent detects the newer canvas layout automatically and redirects to the DOM-readable `https://classic.play2048.co/` board. Interactive browser runs keep the Game Over overlay open until you close the window (`--hold-on-game-over` is on by default; pass `--no-hold-on-game-over` or `--auto-close` to exit immediately).

- **Alternative — Instant Local GUI (`--mode tk`, zero Playwright dependency):**
```powershell
python -m src.live_ui_agent --mode tk --evaluator ntuple --ntuple-weights models\ntuple_td_6t_backoff_g1_2m5.npz --lookahead-depth 4 --ntuple-endgame-16384 --adaptive-depth
```

- **Tests & Fast Headless Benchmark (`--mode fast`):**
```powershell
python -m pytest -q
python -m src.live_ui_agent --mode fast --games 50 --seed 450 --evaluator ntuple --ntuple-weights models\ntuple_td_6t_backoff_g1_2m5.npz --lookahead-depth 4 --ntuple-endgame-16384 --adaptive-depth
```

## Architecture

```text
2048/
├── app/
│   ├── api.py                        # FastAPI service (/health, /predict, /game)
│   ├── ui.py                         # Gradio interactive UI
│   └── static/game.html              # Authentic playable HTML5 2048 page
├── bests/
│   ├── best_score.json               # Persistent best-run metadata (+ board state)
│   └── benchmark_summary.json        # Saved reach-rate benchmark JSON summary
├── screenshots/
│   └── github_best_showcase.png      # 2x Retina showcase rendered via original 2048 CSS
├── scripts/
│   ├── build_c_ntuple.ps1            # Builds src/c_ntuple_td.dll using MSVC x64
│   ├── setup_weights.ps1             # Downloads v1.0.0 weights into models/
│   └── benchmark_ntuple.py           # Measures 2048..32768 reach rates & throughput
├── src/
│   ├── env_2048.py                   # Authentic 4x4 2048 rules (single-merge, spawn only on change)
│   ├── fast_2048.py                  # 64-bit bitboard + LUT moves & heuristics
│   ├── c_ntuple_td.c                 # Native C bitboard trainer & TT-cached afterstate Expectimax
│   ├── ntuple_td.py                  # 8-fold symmetric N-tuple TD evaluator & ctypes wrapper
│   ├── env_gym_2048.py               # Gymnasium wrapper ((5, 4, 4) obs, action masking, shaping)
│   ├── predict.py                    # PPO + bitboard lookahead & endgame search
│   ├── live_ui_agent.py              # Browser / Tk / Fast runner, milestone snapshots, & showcase CLI
│   ├── train.py / evaluate.py        # PPO training & benchmark evaluation
│   └── live_game.py / watch_agent.py # Step-by-step Matplotlib visualizer & batch replay
├── vendor/2048_original/             # Local 1:1 original 2048 HTML/CSS template for showcases
└── tests/                            # Pytest suite
```

## Key Features

- **Authentic 2048 Engine & Masking**: Single-merge-per-move semantics, `2` (90%) / `4` (10%) spawning only when the board changes, and valid-action masking across training and live play.
- **6-Tuple Backoff N-Tuple TD (`src/c_ntuple_td.c`, `src/ntuple_td.py`)**: Combines coarse 4-tuple and fine 6-tuple residual tables (`6tuple_backoff`: 4×4 + 4×6, `257 MB`; `6tuple_v2_backoff`: 6×4 + 6×6, `385.5 MB`) under exact 8-fold dihedral symmetry, plus optional C multi-stage leaf routing (`NTupleStageC`) and C mixed-replay training (`train_ntuple_batch_replay_c`).
- **Native C Expectimax + Adaptive Endgame**: Transposition-table cached afterstate Expectimax (`depth=4`, adaptive `depth=5`/`6` on tight boards via `--adaptive-depth` / `--ntuple-endgame-16384`, with optional `empty<=2` budgeted iterative deepening).
- **1:1 Showcase & Milestone Snapshots (`src/live_ui_agent.py`)**: Persists `board` inside `bests/best_score.json` on new records, captures first-time `32768`/`65536`/`131072` milestones under `bests/milestones/`, and re-renders `screenshots/github_best_showcase.png` via headless Playwright on `vendor/2048_original/`.

## Exact PowerShell Commands

### 1. Build Native C Backend & Run Tests
```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_c_ntuple.ps1
python -m pytest -q
```

### 2. N-Tuple TD Training & Fast Evaluation
```powershell
python -m src.ntuple_td --episodes 500000 --layout 6tuple_backoff --fresh --gamma 1.0 --corner-shaping 0.0 --lr 0.1 --lr-end 0.005 --lam 0.0 --save-path models\ntuple_td_6t_backoff_g1_500k.npz
python -m src.live_ui_agent --mode fast --games 15 --evaluator ntuple --ntuple-weights models\ntuple_td_6t_backoff_g1_500k.npz --lookahead-depth 4 --adaptive-depth
```

### 3. Live Browser Agent & Showcase Re-Render
```powershell
python -m src.live_ui_agent --mode browser --games 0 --delay 0.02 --evaluator ntuple --ntuple-weights models\ntuple_td_6t_backoff_g1_500k.npz --lookahead-depth 4 --screenshot-tile 8192
python -m src.live_ui_agent --render-showcase --showcase-path screenshots\github_best_showcase.png
```

### 4. PPO Hybrid Evaluation, FastAPI & Gradio UI
```powershell
python -m src.evaluate --episodes 20 --compare
python -m uvicorn app.api:app --reload
python app/ui.py
```
