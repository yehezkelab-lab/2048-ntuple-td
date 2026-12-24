# Expectimax Profiling & C Acceleration Plan (Track C)

## 1. Empirical Move-Time Profile (`models/ntuple_td_6t_backoff_g1_2m5.npz`)

Measured with `scripts/profile_expectimax.py` (`artifacts/expectimax_profile.json`, C backend enabled, `--adaptive-depth --ntuple-endgame-16384`, `base_depth=4`) plus real `8192+4096` states from `models/endgame_8k_states.npy`:

### Synthetic Stage Boards (`artifacts/expectimax_profile.json`)
| Stage Board | Max / 2nd Tile | Empty | `adaptive_depth` | Mean Latency | Throughput |
| --- | --- | --- | --- | --- | --- |
| `lt4096_mid_e6` | `2048 / 512` | `6` | `4` | `2.01 ms` | `496.7 moves/s` |
| `4096_open_e6` | `4096 / 1024` | `6` | `4` | `3.37 ms` | `296.5 moves/s` |
| `4096_tight_e3` | `4096 / 2048` | `3` | `5` | `3.38 ms` | `295.6 moves/s` |
| `8192_open_e6` | `8192 / 1024` | `6` | `4` | `2.23 ms` | `448.1 moves/s` |
| `8192_4096_e6` | `8192 / 4096` | `6` | `4` (C boosts to `5`) | `2.23 ms` | `448.4 moves/s` |
| `8192_4096_e3` | `8192 / 4096` | `3` | `5` (C boosts to `6`) | `6.56 ms` | `152.4 moves/s` |
| `8192_4096_e2` | `8192 / 4096` | `2` | `5` (C boosts to `6`) | `6.58 ms` | `152.1 moves/s` |
| `16384_4096_e5` | `16384 / 4096` | `5` | `5` | `4.72 ms` | `211.9 moves/s` |
| `16384_8192_e3` | `16384 / 8192` | `3` | `6` | `6.59 ms` | `151.8 moves/s` |
| `16384_8192_e2` | `16384 / 8192` | `2` | `6` | `7.57 ms` | `132.2 moves/s` |

### End-to-End Game Throughput Observation
- On games stalling at `4096`, `2m5` runs at `~85–102 moves/s`.
- On `8192+4096` games (`~7,000` moves), `boost_16384_active` keeps `clamped_depth=5..6` with tight `cprob_thresh` (`0.0012–0.0070`) across thousands of endgame moves, dropping game-average throughput to `~55–65 moves/s`, and on `16384` runs (`~10,500` moves in `bench_2m5_50g_s200.json`) down to `~39–42 moves/s`.

### Real `8192+4096` State Sample (`n = 200` from `models/endgame_8k_states.npy`)
| Empty Cells | C Effective Depth | Samples (`n`) | Mean Latency | `p95` Latency | Max Latency | Throughput |
| --- | --- | --- | --- | --- | --- | --- |
| `1` | `6` | `79` | `30.27 ms` | `73.54 ms` | `122.60 ms` | `33.0 moves/s` |
| `2` | `6` | `51` | `45.51 ms` | `105.51 ms` | `152.26 ms` | `22.0 moves/s` |
| `3` | `6` | `39` | `47.06 ms` | `86.54 ms` | `123.94 ms` | `21.2 moves/s` |
| `4` | `5` | `23` | `19.68 ms` | `29.34 ms` | `34.83 ms` | `50.8 moves/s` |
| `5` | `5` | `7` | `11.34 ms` | `16.66 ms` | `18.67 ms` | `88.2 moves/s` |
| `6` | `5` | `1` | `12.20 ms` | `12.20 ms` | `12.20 ms` | `82.0 moves/s` |

---

## 2. Bottlenecks Identified in `src/c_ntuple_td.c` (Read-Only Analysis)

1. **Non-exact subtrees skip the Transposition Table (`exact = 0` at `src/c_ntuple_td.c:746-795`):**
   When a chance node terminates early (`cprob < cprob_thresh`), it returns `*out_exact = 0`, which propagates up (`all_exact &= child_exact`) and prevents caching **any** ancestor MAX or CHANCE node in `g_emax_tt`! As a result, at `depth=5/6`, nearly the entire upper tree misses TT reuse.
2. **No D4 symmetry canonicalization in `g_emax_tt` (`src/c_ntuple_td.c:659-667`):**
   Because the N-tuple evaluator is 8-fold D4 symmetric, rotated/reflected transpositions have identical Expectimax values, yet `emax_tt_index` hashes raw `bb`. Canonicalizing or keeping `g_emax_tt` across moves/symmetries misses up to ~8x cache hits.
3. **Per-move TT generation invalidation (`g_emax_tt_gen += 1` at `src/c_ntuple_td.c:895`):**
   Clearing the TT on every move prevents reusing subtrees explored on the previous turn (when the spawned tile actually matches a high-probability branch already searched at `rem_depth - 2`).
4. **No move ordering or 2-vs-4 spawn pruning/weighting:**
   `expectimax_rec` evaluates actions `0..3` in fixed order and checks both `2` (`0.9`) and `4` (`0.1`) at every empty cell before checking whether `0.1 / n_empty` falls below `cprob_thresh` (the check happens after recursion entry at line `746`, paying function call + TT miss overhead).
5. **Single-stage table pointers inside C (`src/c_ntuple_td.c:860`):**
   Linked multi-stage checkpoints (`<4096` / `4096` / `8192+`) switch at the root in Python, so C Expectimax leaves crossing `4096 -> 8192` still evaluate with the root stage's tables.

---

## 3. Concrete C Acceleration Plan (Warrants a Dedicated PR)

1. **Key `g_emax_tt` by `(bb, rem_depth, is_max, cprob_bucket)` or cache pruned chance nodes at fixed `cprob_thresh`:**
   For a fixed `cprob_thresh`, caching pruned nodes keyed by quantized `cprob` (or only clearing TT on `endgame` mode transitions instead of every root move, keeping `bb + rem_depth + is_max` when `cprob_thresh` is identical or keying on `cprob_thresh_id`) preserves exactness while cutting `depth=5/6` node expansions substantially.
2. **Pre-check `p4 < cprob_thresh` inside the chance loop (`src/c_ntuple_td.c:820-835`):**
   Skip recursive call overhead for `0.1` (`4`-tile) spawns when `p4 < cprob_thresh` by calling `eval_leaf_internal(bb4)` inline instead of recursing + checking `cprob < cprob_thresh`.
3. **Lightweight 1-ply move ordering at MAX nodes (`rem_depth >= 3`):**
   Sort the `<= 4` legal moves by `rew + eval_afterstate_internal(cand_bb)` before recursing so TT-populating branches run cleanly and future pruning/time-budget cutoffs always inspect the best moves first.
4. **Multi-stage table pointer array in `expectimax_best_move_c`:**
   Accept an optional stage array `(min_exp, tables_ptr)` so `eval_leaf_internal` selects the matching stage table directly at C leaf speed (~30 lines in C, zero Python overhead).

**Recommendation:** Yes—keep `src/c_ntuple_td.c` untouched on this experiment branch (`feat/endgame-16k-experiments`) and land these C optimizations in a dedicated follow-up PR gated by:
1. Exact parity assertions against `expectimax_best_move_c` on `depth=4` when `cprob_thresh` caching is disabled, and
2. A 20-game `seed=100` benchmark confirming `>= 2x` throughput speedup at `depth=5/6` with zero score/reach-rate regression vs. `2m5` (`143,491.8` avg, `75% >= 8192`).
