# Multi-Stage N-Tuple Architecture Plan (`<4096` / `4096` / `8192+`)

## 1. Motivation & Empirical Evidence

Across our controlled experiments on `6tuple_backoff` (`4x4-tuple coarse` + `4x6-tuple fine`, 257 MB per stage):
- **Shared-table collapse (`endgame_ft`, `22m5`):** Fine-tuning `2m5` directly on late-game `8192+4096` trajectories updates the shared coarse 4-tuples (`table_0..3`), pulling `4096` and midgame weights down toward late-game remaining returns (`2.5k–5.4k`) and dropping `>= 8192` reach rate from `75%` (`15/20`) to `10%` (`2/20`).
- **2-stage isolation (`2m5_linked8k`, `2m5_linked8k_d2`):** Keeping `2m5` frozen below `8192` and routing `>= 8192` to a separate fine-tuned stage completely restored `100% >= 4096` and `75% >= 8192` while allowing post-`8192` policies to be tuned independently (`linked8k_d2` improved over `linked8k` by `+3,875` avg and `+7,332` max).
- **Why 3 stages (`<4096`, `4096`, `8192+`):** In `2m5`, `4096 -> 8192` conversion succeeds ~`75%` of the time (`25%` stall at `4096`), while `8192 -> 16384` succeeds ~`4%` of the time (`2/50` on `seed=200`). Separating the `4096` stage from `<4096` prevents `4096` survival fine-tuning from corrupting opening/2048 play, and prevents `8192+` tuning from corrupting `4096 -> 8192` merging.

## 2. Backward-Compatible `.json` / `.npz` Checkpoint Schema

Each stage remains a standard `NTupleTDEvaluator` `.npz` + `.json` file (`table_0..7` + metadata), keeping single-stage loaders and `scripts/benchmark_ntuple.py` compatible without changing binary formats:

```json
{
  "version": 2,
  "layout": "6tuple_backoff",
  "stages": [
    {
      "min_tile": 4096,
      "weights": "models/ntuple_td_6t_backoff_g1_stage_4k.npz"
    },
    {
      "min_tile": 8192,
      "weights": "models/ntuple_td_6t_backoff_g1_endgame_d3.npz"
    }
  ]
}
```

### Routing & Precedence Rules
1. Stages are sorted by `min_exp` descending (`13` for `8192`, `12` for `4096`).
2. Given board bitboard `bb` with `max_exp = _max_exp_from_bitboard(bb)`:
   - `max_exp >= 13` (`>= 8192`) -> `8192+` stage evaluator
   - `max_exp == 12` (`4096`) -> `4096` stage evaluator
   - `max_exp < 12` (`< 4096`) -> base checkpoint (`self`, e.g. frozen `2m5`)
3. **Legacy fallback:** If `"stages"` is absent and `"endgame_weights"` is present, treat it as a single stage entry `[{"min_tile": metadata.get("endgame_min_tile", 8192), "weights": endgame_weights}]`. If neither is present, single-stage `self` is used with zero overhead.

## 3. Independent Stage Fine-Tuning Protocol

1. **Base `<4096` stage:** Keep `2m5` frozen (already achieves `100% >= 4096` across 20-game and 50-game benchmarks).
2. **`4096` stage (`4096 <= max_tile < 8192`):** Collect `4096+2048` starting bitboards (analogous to `scripts/collect_endgame_states.py`), fine-tune a copy of `2m5` with `--target-depth 2` or `3` and low LR (`0.0005 -> 0.0002`), terminating or locking updates once `8192` is reached (or via `4096`-stage linked routing).
3. **`8192+` stage (`max_tile >= 8192`):** Fine-tune a copy of `2m5` on `models/endgame_8k_states.npy` (and `>=16384` states) with `--target-depth 2/3`.
4. **C-level enhancement (`f3778bc` landed):** `expectimax_best_move_staged_c` routes base + stage table pointers directly inside Expectimax leaf evaluation with `<1%` overhead (`+0.54%` at `e=2`, `+0.92%` at `e=3`).
5. **Empirical `>= 8192` & `v2` candidates (by seed & regime):**
   All runs below use `--ntuple-endgame-16384 --adaptive-depth`.

   | Checkpoint / Candidate | Regime (`seed`, `games`, `depth`) | Avg Score | Median Score | `>= 8192` | `>= 16384` | `conv_8k_to_16k` | Throughput | Notes |
   | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
   | `2m5` Baseline (`v1.0.0`, [bests/benchmark_summary.json](../bests/benchmark_summary.json)) | `seed=100`, `20g`, `d=4` | `143,491.8` | `167,330.0` | `15/20` (`75.0%`) | `0/20` (`0.0%`) | `0/15` (`0.00%`) | `65.36 moves/s` | Protected `6tuple_backoff` baseline (`min: 71,076`, `max: 177,324`) |
   | `staged_replay` (experimental, 29k buffer, Py root) | `seed=100`, `20g`, `d=4` | `131,974.0` | `131,746.0` | `15/20` (`75.0%`) | `1/20` (`5.0%`) | `1/15` (`6.67%`) | `77.52 moves/s` | Python-root stage routing |
   | `staged_r48k` (experimental, 48k buffer, C leaf) | `seed=100`, `20g`, `d=4` | `146,834.4` | `147,090.0` | `15/20` (`75.0%`) | `2/20` (`10.0%`) | `2/15` (`13.33%`) | `77.31 moves/s` | `2m5` `<8192`, replay-tuned `>=8192` |
   | `ntuple_v2_ckpt_2m` (`6tuple_v2_backoff`, `v2.0-ntuple-2m`) | `seed=100`, `20g`, `d=4` | **`189,234.0`** | **`175,284.0`** | `16/20` (`80.0%`) | **`7/20` (`35.0%`)** | **`7/16` (`43.75%`)** | `48.40 moves/s` | `max: 333,868`, `6×4 + 6×6` (`385.5 MB`) |
   | `ntuple_v2_ckpt_3m_2m_staged` (`seed=100`-only experiment) | `seed=100`, `20g`, `d=4` | `182,957.6` | `168,528.0` | **`19/20` (`95.0%`)** | `5/20` (`25.0%`) | `5/19` (`26.32%`) | `50.89 moves/s` | `<8192`: `3m_stable`, `>=8192`: `2m`, `max: 337,064` |
   | `2m5` Baseline | `seed=200`, `50g`, `d=4` | `142,230.3` | `157,052.0` | `38/50` (`76.0%`) | `2/50` (`4.0%`) | `2/38` (`5.26%`) | `62.68 moves/s` | Out-of-sample `d=4` reference |
   | `2m5` Baseline (pre-PR1 C) | `seed=200`, `50g`, `d=5` | `144,801.7` | `166,230.0` | `38/50` (`76.0%`) | `2/50` (`4.0%`) | `2/38` (`5.26%`) | `31.82 moves/s` | Pre-PR1 C throughput reference |
   | `staged_r48k` (experimental, 48k buffer, C leaf) | `seed=200`, `50g`, `d=5` | `141,545.4` | `153,554.0` | `38/50` (`76.0%`) | `3/50` (`6.0%`) | `3/38` (`7.89%`) | **`40.12 moves/s`** | Speedup primarily from `perf/c-expectimax-tt-ordering` (`2708056`); `<1%` from `f3778bc` |
   | `ntuple_v2_ckpt_2m` (`6tuple_v2_backoff`, `v2.0-ntuple-2m`) | `seed=200`, `50g`, `d=5` | **`178,514.0`** | **`173,232.0`** | **`46/50` (`92.0%`)** | **`10/50` (`20.0%`)** | **`10/46` (`21.74%`)** | `28.48 moves/s` | **`max: 336,860`**, `min: 76,484` |

   - **C Expectimax & Release Notes:** The jump from `31.82` to `40.12 moves/s` (`+26.1%`) on `6tuple_backoff` reflects `perf/c-expectimax-tt-ordering` (`2708056`: quantized-`cprob` TT caching, inline `p4` pruning skip, and 1-ply move ordering), whereas the multi-stage C leaf router (`f3778bc`) itself adds `<1%` overhead (`+0.54%` at `empty=2`, `+0.92%` at `empty=3`). Follow-up `empty <= 2` budgeted iterative deepening cap lives on `perf/c-id-empty2-cap`, and `6tuple_v2_backoff` training layout support lives on `feat/ntuple-v2-multistage` (while `main` loads exported `ntuple_v2_ckpt_2m` checkpoints directly via `.json` metadata).
   - **Legacy `v1.0.0` `2m5` Baseline Fetch:** `.\scripts\setup_weights.ps1` fetches `v1.0.0` (`ntuple_td_6t_backoff_g1_2m5.*`), and `python scripts\benchmark_ntuple.py --games 20 --seed 100` reproduces [bests/benchmark_summary.json](../bests/benchmark_summary.json). `2m5` remains the protected legacy baseline while `ntuple_v2_ckpt_2m` (`v2.0-ntuple-2m`) is the recommended release model.
