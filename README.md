# 2048 AI — N-Tuple TD (`6tuple_v2_backoff`) + Staged C Expectimax (`35%–50% >= 16384`)

> **Out-of-Sample Highlights (`seed=200`, `depth=5`):**
> - **Single-Stage (`ntuple_v2_ckpt_2m`, `50g`):** **20.0% (`10/50`) `>= 16384`**, **21.74% (`10/46`) `8192 -> 16384` conversion**, and **178,514.0 average score** (**5×** the `4.0%` `2m5` baseline).
> - **3-Stage Pipeline (`2m -> 16k_ft -> 32k_stage4`, `--prob-cutoff 0.0005`, `20g`):** **35.0% (`7/20`) `>= 16384`** (`5/10 = 50.0%` on `seed=200..209`), **90.0% (`18/20`) `>= 8192`**, **206,635.2 average score**, and a new **376,484** all-time high score (`16384 + 8192 + 4096 + 2048` in `14,307` moves).

A 64-bit bitboard 2048 engine paired with **C-accelerated multi-stage N-Tuple TD(0) evaluation**, probability-pruned Expectimax search (`src/c_ntuple_td.c` + `src/ntuple_td.py`), Playwright live-browser / Tkinter / headless runners (`src/live_ui_agent.py`), FastAPI inference (`app/api.py`), and Gradio UI (`app/ui.py`).

![2048 Best Run Showcase — Score 366,280 (16384 + 8192 + 4096)](screenshots/github_best_showcase.png)

*Latest all-time record in [bests/best_score.json](bests/best_score.json): **376,484** (`16384 + 8192 + 4096 + 2048`, `14,307` moves, lossless `2x` board-only PNG mirrored to `bests/screenshots/`). Legacy showcase above renders the previous `366,280` record via `--render-showcase`.*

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
> Note: `.\scripts\build_c_ntuple.ps1` compiles `src/c_ntuple_td.dll` via MSVC Build Tools for fast C Expectimax search (optional—pure-Python fallback runs automatically). `playwright` + Chromium are only needed for `--mode browser` and `deviceScaleFactor=2` `.game-container` PNG captures.

### 2. Download `v2.0-ntuple-2m` Weights
Download **`ntuple_v2_ckpt_2m.npz`** and **`ntuple_v2_ckpt_2m.json`** from the [`v2.0-ntuple-2m` GitHub Release](https://github.com/yehezkelab-lab/2048-ntuple-td/releases/tag/v2.0-ntuple-2m) and place both files in `models/`.

### 3. Watch Live or Run Benchmark Games
- **(a) Single-Stage Live Browser (`--mode browser`):**
  ```powershell
  python -m src.live_ui_agent --mode browser --url https://classic.play2048.co/ --evaluator ntuple --ntuple-weights models\ntuple_v2_ckpt_2m.npz --lookahead-depth 5 --ntuple-endgame-16384 --adaptive-depth --delay 0.05
  ```
  *(Pass `--headless --auto-close` for automated browser checks, or `--mode tk` for a zero-Playwright desktop GUI.)*
- **(b) Single-Stage 1-Game Headless Benchmark ([scripts/benchmark_ntuple.py](scripts/benchmark_ntuple.py)):**
  ```powershell
  python scripts\benchmark_ntuple.py --games 1 --seed 100 --ntuple-weights models\ntuple_v2_ckpt_2m.npz --lookahead-depth 4 --ntuple-endgame-16384 --adaptive-depth --output models\bench_v2_2m_1g.json
  ```
  *(Uses `--output` so tracked [bests/benchmark_summary.json](bests/benchmark_summary.json) stays untouched.)*
- **(c) 3-Stage Pipeline (`2m -> 16k_ft -> 32k_stage4` with `--prob-cutoff 0.0005`):**
  When `models\ntuple_v2_16k_ft.npz` (`>= 8192` stage) and `models\ntuple_v2_32k_stage4.npz` (`>= 16384` stage) are present locally alongside `ntuple_v2_ckpt_2m.npz`:
  ```powershell
  # 20-game staged benchmark (flushes per-game .games.jsonl + running JSON; supports --resume & --max-minutes)
  python -u scripts\benchmark_ntuple.py --games 20 --seed 200 --ntuple-weights models\ntuple_v2_ckpt_2m.npz --ntuple-stage-8k models\ntuple_v2_16k_ft.npz --ntuple-stage-16k models\ntuple_v2_32k_stage4.npz --lookahead-depth 5 --adaptive-depth --ntuple-endgame-16384 --prob-cutoff 0.0005 --output models\bench_staged_stage4_d5_p0005_20g_s200.json

  # Or watch the 3-stage pipeline live in Chromium
  python -m src.live_ui_agent --mode browser --url https://classic.play2048.co/ --evaluator ntuple --ntuple-weights models\ntuple_v2_ckpt_2m.npz --ntuple-stage-8k models\ntuple_v2_16k_ft.npz --ntuple-stage-16k models\ntuple_v2_32k_stage4.npz --lookahead-depth 5 --adaptive-depth --ntuple-endgame-16384 --prob-cutoff 0.0005 --delay 0.05
  ```
  - **Lossless `2x` Screenshots:** Live runs (`browser`, `fast`, `tk`) capture clean `.game-container` `deviceScaleFactor=2` PNGs (original 2048 styling, zero overlays/modals/watermarks) into `--screenshots-dir`, and strictly mirror new `best_score.json` records (above `376,484`) and `>= 32768` milestones (`32768`, `65536`, `131072`) into `<bests-dir>/screenshots/`.

## Out-of-Sample Benchmarks (`seed=200`, `--ntuple-endgame-16384 --adaptive-depth`, `depth=5`)

| Pipeline / Checkpoint | Regime (`games`, `prob_cutoff`) | Avg Score | Median | Max | `>= 8192` | `>= 16384` | `conv_8k_to_16k` | Throughput |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2m5` Baseline (`v1.0.0`, pre-PR1 C) | `50g`, `p=0.0` | `144,801.7` | `166,230.0` | `290,480` | `38/50` (`76.0%`) | `2/50` (`4.0%`) | `2/38` (`5.26%`) | `31.82 moves/s` |
| `staged_r48k` (experimental C leaf) | `50g`, `p=0.0` | `141,545.4` | `153,554.0` | `288,500` | `38/50` (`76.0%`) | `3/50` (`6.0%`) | `3/38` (`7.89%`) | **`40.12 moves/s`** |
| `ntuple_v2_ckpt_2m` (`v2.0-ntuple-2m`) | `50g`, `p=0.0` | `178,514.0` | `173,232.0` | `336,860` | `46/50` (`92.0%`) | `10/50` (`20.0%`) | `10/46` (`21.74%`) | `28.48 moves/s` |
| `2m -> 16k_ft -> 32k_stage4` (3-stage) | `10g`, `p=0.001` | `208,478.4` | `177,168.0` | `323,120` | **`10/10` (`100.0%`)** | `3/10` (`30.0%`) | `3/10` (`30.00%`) | `11.24 moves/s` |
| `2m -> 16k_ft -> 32k_stage4` (3-stage) | `10g`, `p=0.0005` | **`226,076.4`** | **`222,984.0`** | `341,464` | `9/10` (`90.0%`) | **`5/10` (`50.0%`)** | **`5/9` (`55.56%`)** | `5.35 moves/s` |
| **`2m -> 16k_ft -> 32k_stage4` (3-stage)** | **`20g`, `p=0.0005`** | `206,635.2` | `176,810.0` | **`376,484`** | `18/20` (`90.0%`) | **`7/20` (`35.0%`)** | **`7/18` (`38.89%`)** | `5.99 moves/s` |

- `ntuple_v2_ckpt_2m` reaches **`189,234.0` avg / `35.0%` (`7/20`) `>= 16384` / `43.75%` conversion** on `seed=100` (`20g`, `depth=4`).
- Full `seed=100` / `seed=200` experiment tables, commit attributions, and `v1.0.0` `2m5` notes live in [artifacts/multi_stage_architecture.md](artifacts/multi_stage_architecture.md).

## Architecture

- **`6tuple_v2_backoff` Representation & Mixed-Replay C Trainer (`src/ntuple_td.py`, `src/c_ntuple_td.c`):** Combines 6×4-tuple coarse tables with 6×6-tuple fine residual tables (`385.5 MB` per stage, exact 8-fold dihedral symmetry) trained via `train_ntuple_batch_replay_c` (alongside `6tuple_backoff` `4×4 + 4×6`, `257 MB`).
- **Staged C Expectimax + Probability Pruning (`src/c_ntuple_td.c`):** `expectimax_best_move_staged_prob_c` combines `NTupleStageC` leaf routing across tile thresholds (`<8192`, `>=8192`, `>=16384`) with quantized-`cprob` TT caching, 1-ply move ordering, `empty > 5` early/mid-game fast pruning, and `--prob-cutoff`-unlocked `depth=7`/`8` search when `max_tile >= 16384` and `empty <= 4`.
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
├── bests/               # Persistent best_score.json, lossless screenshots/, & v1.0.0 benchmark_summary.json
├── screenshots/         # Board-only milestone/record PNGs & showcase PNG (vendor/2048_original/)
├── scripts/             # build_c_ntuple.ps1, setup_weights.ps1, benchmark_ntuple.py, collect_endgame_states.py
├── src/                 # env_2048.py, fast_2048.py, c_ntuple_td.c, ntuple_td.py, live_ui_agent.py
└── tests/               # Pytest suite
```

```powershell
# Run tests
python -m pytest -q

# Legacy v1.0.0 baseline fetch & reproduction
.\scripts\setup_weights.ps1
python scripts\benchmark_ntuple.py --games 20 --seed 100

# Train N-Tuple TD (6tuple_v2_backoff) or serve FastAPI / Gradio UI
python -m src.ntuple_td --episodes 500000 --layout 6tuple_v2_backoff --fresh --gamma 1.0 --corner-shaping 0.0 --lr 0.1 --lr-end 0.005 --lam 0.0 --save-path models\ntuple_v2_ckpt_500k.npz
python -m uvicorn app.api:app --reload
python app/ui.py
```

</details>
