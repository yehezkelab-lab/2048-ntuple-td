# Post-PR Multi-Stage -> C Integration Design

## 1. Problem Statement

Currently, `NTupleTDEvaluator` ([src/ntuple_td.py](file:///C:/Users/1chiz/OneDrive/Desktop/my_project/2048/src/ntuple_td.py)) resolves linked stage checkpoints (`<4096`, `4096`, `8192+`) at the **root** board in Python and passes a single `float *const *tables` pointer array into `expectimax_best_move_c()` ([src/c_ntuple_td.c](file:///C:/Users/1chiz/OneDrive/Desktop/my_project/2048/src/c_ntuple_td.c)).

Because `expectimax_rec()` only sees one stage's tables, lookahead trees whose root is near a stage boundary (e.g., `2048+2048 -> 4096`, `4096+4096 -> 8192`, or `8192+8192 -> 16384`) evaluate cross-threshold child leaves using the **ancestor root stage's tables** rather than the destination stage's specialized weights.

---

## 2. Exact C ABI & Struct Layout

Keep the existing exported functions (`eval_afterstate_c`, `expectimax_best_move_c`, etc.) unchanged for 100% ABI backward compatibility, and add a staged variant `expectimax_best_move_staged_c` plus a flat C descriptor struct:

```c
#define MAX_EVAL_STAGES 4

typedef struct {
    int min_exp;                 /* Inclusive max-tile exponent threshold (0, 12=4096, 13=8192, 14=16384) */
    int num_tuples;
    int backoff_split;
    int max_exp;
    float *const *tables;        /* Pointer array of length num_tuples */
    const int *tuple_lens;       /* Length num_tuples */
    const uint8_t *sym_shifts;   /* Flattened [num_tuples][8][6] */
} NTupleStageC;

EXPORT int expectimax_best_move_staged_c(
    uint64_t bb,
    int depth,
    double discount,
    uint32_t excluded_mask,
    double corner_shaping,
    int endgame_depth5,
    int endgame_16384,
    int num_stages,              /* Sorted descending by min_exp; stage[num_stages-1] is base min_exp=0 */
    const NTupleStageC *stages,
    double *out_best_score
);
```

### Leaf Stage Resolution in C
Inside `eval_leaf_staged(uint64_t bb, ...)`:
```c
static inline int max_exp_bb_fast(uint64_t bb) {
    int mx = 0;
    for (int i = 0; i < 16; ++i) {
        int e = (int)(bb & 0xFULL);
        if (e > mx) mx = e;
        bb >>= 4;
    }
    return mx;
}

static inline const NTupleStageC *select_stage_c(uint64_t bb, int num_stages, const NTupleStageC *stages) {
    const int mx = max_exp_bb_fast(bb);
    for (int s = 0; s < num_stages; ++s) {
        if (mx >= stages[s].min_exp) {
            return &stages[s];
        }
    }
    return &stages[num_stages - 1];
}
```
Each `NTupleStageC` descriptor allows independent `num_tuples`, `backoff_split`, and `tables` (or shared `tuple_lens` / `sym_shifts` when stages share `6tuple_backoff`).

---

## 3. Memory Budget & TT Key / Invalidation Rules

### Memory Budget (`6tuple_backoff`, `max_exp=15`)
- **Single stage:** `4 × 65,536 × 4 B` (`1.0 MB` coarse) + `4 × 16,777,216 × 4 B` (`256.0 MB` fine) = **`257.0 MB`**.
- **3-stage (`<4096`, `4096`, `8192+`):** `3 × 257.0 MB` = **`771.0 MB`** host RAM (plus `12 MB` `g_emax_tt` = **`~783 MB`** total).
- **4-stage (`<4096`, `4096`, `8192`, `16384+`):** `4 × 257.0 MB` + `12 MB` TT = **`~1.04 GB`** total (easily fits on standard 16–32 GB desktops).
- **Optimization note:** If stage `4096` or `8192+` only fine-tunes residual 6-tuples or keeps `compact` coarse tables, a stage sharing read-only `table_0..3` from base uses zero extra coarse RAM.

### TT Key & Invalidation Rules
1. **Per-move generation counter (`g_emax_tt_gen += 1`):** All stages inside a single `expectimax_best_move_staged_c` call are fixed for that search, so `bb` uniquely determines which stage `select_stage_c(bb)` picks at any leaf—**no extra `stage_id` bits are required in `EmaxTTEntry` for leaf determinism within one search**!
2. **Cross-call / stage-change safety:** Because `g_emax_tt_gen` increments on every `expectimax_best_move_c` / `expectimax_best_move_staged_c` invocation (and `memset` resets on wraparound), stale entries from a previous stage configuration or previous `cprob_thresh` can never match.
3. **Quantized `cprob` key (`cprob_q`):** Keep `emax_tt_index(bb, rem_depth, is_max, cprob_q)` and `entry->cprob_q == cprob_q` so pruned subtrees remain safe across different `cprob_thresh` regimes (`d=4/5/6`).
4. **Value-scale consistency requirement:** All linked stages MUST share the same return convention (`gamma = 1.0`, `corner_shaping = 0.0`, undiscounted remaining score) so a `4096` root comparing `2048+2048` vs `4096 -> 8192` sees consistent Bellman magnitudes across stage boundaries.

---

## 4. Backward Compatibility with `src/ntuple_td.py` 3-Stage Routing

1. **Single-stage checkpoints (`not self._stages`):** Continue calling `expectimax_best_move_c` directly with zero marshaling overhead.
2. **Multi-stage checkpoints (`"stages"` or legacy `"endgame_weights"` + `"endgame_min_tile"`):**
   - `NTupleTDEvaluator.__init__` pre-builds a contiguous `(NTupleStageC * (len(self._stages) + 1))` ctypes array (`self._c_stages_arr`, ordered highest `min_exp` down to base `0`) once at load time (zero per-move Python allocations).
   - `select_best_move_bitboard()` calls `_C_LIB.expectimax_best_move_staged_c(...)` when `hasattr(_C_LIB, "expectimax_best_move_staged_c")`, automatically falling back to root-level Python stage routing (`self._resolve_active_evaluator(bb)`) if running against an older DLL.
   - Pure-Python `use_c=False` path continues using `_resolve_active_evaluator(bb)`.

---

## 5. Phased PR Checklist Toward 50% `16384` Reach

- [x] **PR 1 (`perf/c-expectimax-tt-ordering`, `2708056`):** Quantized-`cprob` TT caching, `p4 < cprob_thresh` inline 1-ply leaf pruning, and 1-ply move ordering in `src/c_ntuple_td.c`; drives the speedup from `31.82` to `40.12 moves/s` on `50g depth=5`.
- [x] **PR 2 (`feat/c-multistage-abi`, `f3778bc` + `e57e8fb`):** Implemented `NTupleStageC` + `expectimax_best_move_staged_c` in `src/c_ntuple_td.c` and backward-compatible `ctypes` bindings + `--replay-ratio` + `conv_8k_to_16k` reporting; verified `0` mismatches vs. single-stage `2m5`, `<1%` routing overhead on `empty=2..5` (`+0.54%` at `e=2`, `+0.92%` at `e=3`), and `86 passed` tests on `e57e8fb` (`84 passed` on `f3778bc`).
- [x] **PR 3 (`feat/ntuple-v2-multistage`, `3977377` + `train_ntuple_batch_replay_c`):** Added `6tuple_v2_backoff` (`6x4 + 6x6`, `385.5 MB`) and native C mixed replay; `ntuple_v2_ckpt_2m` is the top candidate (`seed=100` 20g `d=4`: `189,234.0` avg / `175,284.0` median / `43.75% conv_8k_to_16k`; `seed=200` 50g `d=5`: `178,514.0` avg / `173,232.0` median / `46/50 >=8192` / `10/50 >=16384` / `21.74% conv_8k_to_16k` / `28.48 moves/s`), alongside `seed=100`-only `ntuple_v2_ckpt_3m_2m_staged` (`182,957.6` avg / `19/20 >=8192` / `26.32% conv`). `2m5` remains the protected baseline.
- [ ] **PR 4 (`perf/c-id-empty2-cap`, `23940d5`):** Optional `empty<=2` budgeted iterative deepening (`expectimax_best_move_staged_budget_c`) paired with dedicated `8192+` / `16384+` v2 stage specialization toward `50% >= 16384`.
