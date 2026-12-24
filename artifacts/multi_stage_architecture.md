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
4. **C-level enhancement (future PR):** Pass base + stage table pointers into `expectimax_best_move_c` so Expectimax leaf nodes that cross a tile threshold (`2048+2048 -> 4096` or `4096+4096 -> 8192`) evaluate the child leaf using the destination stage's tables instead of the root stage's tables.
