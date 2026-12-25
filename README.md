# 2048 AI — N-Tuple TD (`6tuple_v2_backoff`) + C Expectimax (`20.0% >= 16384`)

> **Out-of-Sample Highlight (`ntuple_v2_ckpt_2m`):** **20.0% (`10/50`) `>= 16384` reach rate**, **21.74% (`10/46`) `8192 -> 16384` conversion**, and **178,514.0 average score** on `seed=200`, `depth=5` (**5×** the `4.0%` `2m5` baseline).

A 64-bit bitboard 2048 engine paired with **C-accelerated N-Tuple TD(0) evaluation**, Expectimax search (`src/c_ntuple_td.c` + `src/ntuple_td.py`), Playwright live-browser / Tkinter / headless runners (`src/live_ui_agent.py`), FastAPI inference (`app/api.py`), and Gradio UI (`app/ui.py`).

![2048 Best Run Showcase — Score 366,280 (16384 + 8192 + 4096)](screenshots/github_best_showcase.png)

*Recorded peak run: **366,280** (`16384 + 8192 + 4096` in `13,881` moves, 1:1 original CSS showcase via `--render-showcase`).*

## Quick Start (No Training Required)

### 1. Clone, Install & Build C Engine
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
> Note: `.\scripts\build_c_ntuple.ps1` compiles `src/c_ntuple_td.dll` via MSVC Build Tools for fast C Expectimax search (optional—pure-Python fallback runs automatically). `playwright` + Chromium are only needed for `--mode browser`.

### 2. Download `v2.0-ntuple-2m` Weights
Download **`ntuple_v2_ckpt_2m.npz`** and **`ntuple_v2_ckpt_2m.json`** from the [`v2.0-ntuple-2m` GitHub Release](https://github.com/yehezkelab-lab/2048-ntuple-td/releases/tag/v2.0-ntuple-2m) and place both files in `models/`.

### 3. Watch Live or Run 1 Benchmark Game
- **(a) Live Browser Game (`--mode browser`):**
  ```powershell
  python -m src.live_ui_agent --mode browser --url https://classic.play2048.co/ --evaluator ntuple --ntuple-weights models\ntuple_v2_ckpt_2m.npz --lookahead-depth 4 --ntuple-endgame-16384 --adaptive-depth --delay 0.05
  ```
  *(Pass `--headless --auto-close` for automated browser checks, or `--mode tk` for a zero-Playwright desktop GUI.)*
- **(b) 1-Game Headless Benchmark ([scripts/benchmark_ntuple.py](scripts/benchmark_ntuple.py)):**
  ```powershell
  python scripts\benchmark_ntuple.py --games 1 --seed 100 --ntuple-weights models\ntuple_v2_ckpt_2m.npz --lookahead-depth 4 --ntuple-endgame-16384 --adaptive-depth --output models\bench_v2_2m_1g.json
  ```
  *(Uses `--output` so tracked [bests/benchmark_summary.json](bests/benchmark_summary.json) stays untouched.)*

## Out-of-Sample Benchmark (`seed=200`, 50 Games, `depth=5`)

All runs below use `--evaluator ntuple --lookahead-depth 5 --ntuple-endgame-16384 --adaptive-depth`:

| Checkpoint | Avg Score | Median Score | `>= 8192` | `>= 16384` | `conv_8k_to_16k` | Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2m5` Baseline (`v1.0.0`, pre-PR1 C) | `144,801.7` | `166,230.0` | `38/50` (`76.0%`) | `2/50` (`4.0%`) | `2/38` (`5.26%`) | `31.82 moves/s` |
| `staged_r48k` (experimental C leaf) | `141,545.4` | `153,554.0` | `38/50` (`76.0%`) | `3/50` (`6.0%`) | `3/38` (`7.89%`) | **`40.12 moves/s`** |
| **`ntuple_v2_ckpt_2m` (`v2.0-ntuple-2m`)** | **`178,514.0`** | **`173,232.0`** | **`46/50` (`92.0%`)** | **`10/50` (`20.0%`)** | **`10/46` (`21.74%`)** | `28.48 moves/s` |

- `ntuple_v2_ckpt_2m` reaches up to **`336,860`** on `seed=200` (`depth=5`) and **`189,234.0` avg / `35.0%` (`7/20`) `>= 16384` / `43.75%` conversion** on `seed=100` (`20g`, `depth=4`).
- Full `seed=100` / `seed=200` experiment tables, commit attributions, and `v1.0.0` `2m5` baseline notes live in [artifacts/multi_stage_architecture.md](artifacts/multi_stage_architecture.md).

## Architecture

- **`6tuple_v2_backoff` Representation:** 6×4-tuple coarse tables + 6×6-tuple fine residual tables (`385.5 MB`, exact 8-fold dihedral symmetry) evaluated directly via `.json` metadata in [src/ntuple_td.py](src/ntuple_td.py) (alongside `6tuple_backoff` `4×4 + 4×6`, `257 MB`).
- **Native C Expectimax (`src/c_ntuple_td.c`):** 64-bit bitboard afterstate search with quantized-`cprob` transposition table (TT) caching, 1-ply move ordering, `NTupleStageC` leaf routing across tile thresholds (`<4096`, `4096`, `8192+`), adaptive endgame deepening (`--ntuple-endgame-16384 --adaptive-depth`), and budgeted iterative deepening (`empty <= 2` ID latency cap on `perf/c-id-empty2-cap`).
- **Design & Profiling Docs:**
  - [artifacts/multi_stage_architecture.md](artifacts/multi_stage_architecture.md) — Multi-stage routing, `seed=100`/`200` tables, and `v1.0.0`/`v2.0` candidate comparisons.
  - [artifacts/multistage_c_integration.md](artifacts/multistage_c_integration.md) — `NTupleStageC` ABI, memory budget, and TT invalidation rules.
  - [artifacts/expectimax_c_plan.md](artifacts/expectimax_c_plan.md) — Expectimax latency profiling and C optimization notes.

<details>
<summary>Repository Layout & Training / UI Commands</summary>

```text
2048/
├── app/                 # FastAPI service (api.py), Gradio UI (ui.py), static HTML5 game
├── artifacts/           # Benchmark experiment notes, C ABI design, & Expectimax profiling
├── bests/               # Persistent best_score.json & v1.0.0 benchmark_summary.json
├── screenshots/         # Showcase PNG (rendered via vendor/2048_original/)
├── scripts/             # build_c_ntuple.ps1, setup_weights.ps1, benchmark_ntuple.py
├── src/                 # env_2048.py, fast_2048.py, c_ntuple_td.c, ntuple_td.py, live_ui_agent.py
└── tests/               # Pytest suite
```

```powershell
# Run tests
python -m pytest -q

# Legacy v1.0.0 baseline fetch & reproduction
.\scripts\setup_weights.ps1
python scripts\benchmark_ntuple.py --games 20 --seed 100

# Train N-Tuple TD (6tuple_backoff) or serve FastAPI / Gradio UI
python -m src.ntuple_td --episodes 500000 --layout 6tuple_backoff --fresh --gamma 1.0 --corner-shaping 0.0 --lr 0.1 --lr-end 0.005 --lam 0.0 --save-path models\ntuple_td_6t_backoff_g1_500k.npz
python -m uvicorn app.api:app --reload
python app/ui.py
```

</details>
