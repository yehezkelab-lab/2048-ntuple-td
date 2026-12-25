/*
 * Native C core for 64-bit bitboard 2048 mechanics, 8-fold symmetric N-tuple TD
 * evaluation/training, and shallow Expectimax inference.
 *
 * Build on Windows with MSVC:
 *   scripts/build_c_ntuple.ps1
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define EXPORT __declspec(dllexport)
#else
#include <time.h>
#define EXPORT
#endif

#define MAX_BITBOARD_EXP 15
#define MAX_TUPLES 16
#define MAX_TUPLE_LEN 6
#define MAX_EVAL_STAGES 4
#define TRAJ_CAPACITY 32768

typedef struct {
    int min_exp;                 /* Inclusive max-tile exponent threshold (0, 12=4096, 13=8192, 14=16384) */
    int num_tuples;
    int backoff_split;
    int max_exp;
    float *const *tables;        /* Pointer array of length num_tuples */
    const int *tuple_lens;       /* Length num_tuples */
    const uint8_t *sym_shifts;   /* Flattened [num_tuples][8][6] */
} NTupleStageC;

static uint16_t g_row_left[65536];
static uint16_t g_row_right[65536];
static uint32_t g_row_reward[65536];
static int g_tables_ready = 0;

static void ensure_tables_init(void) {
    if (g_tables_ready) {
        return;
    }
    for (uint32_t code = 0; code < 65536u; ++code) {
        int cells[4];
        cells[0] = (int)((code >> 12) & 0xFu);
        cells[1] = (int)((code >> 8) & 0xFu);
        cells[2] = (int)((code >> 4) & 0xFu);
        cells[3] = (int)(code & 0xFu);

        uint32_t rev_code = ((uint32_t)cells[3] << 12)
                          | ((uint32_t)cells[2] << 8)
                          | ((uint32_t)cells[1] << 4)
                          | (uint32_t)cells[0];

        int nz[4];
        int nz_len = 0;
        for (int i = 0; i < 4; ++i) {
            if (cells[i] != 0) {
                nz[nz_len++] = cells[i];
            }
        }

        int merged[4] = {0, 0, 0, 0};
        int out_len = 0;
        uint32_t rew = 0u;
        int i = 0;
        while (i < nz_len) {
            if (i + 1 < nz_len && nz[i] == nz[i + 1]) {
                int new_exp = nz[i] + 1;
                if (new_exp > MAX_BITBOARD_EXP) {
                    new_exp = MAX_BITBOARD_EXP;
                }
                merged[out_len++] = new_exp;
                rew += (1u << (nz[i] + 1));
                i += 2;
            } else {
                merged[out_len++] = nz[i];
                i += 1;
            }
        }

        uint16_t left_code = (uint16_t)((merged[0] << 12)
                                      | (merged[1] << 8)
                                      | (merged[2] << 4)
                                      | merged[3]);
        uint16_t right_code = (uint16_t)((merged[3] << 12)
                                       | (merged[2] << 8)
                                       | (merged[1] << 4)
                                       | merged[0]);

        g_row_left[code] = left_code;
        g_row_reward[code] = rew;
        g_row_right[rev_code] = right_code;
    }
    g_tables_ready = 1;
}

static inline uint64_t transpose_bb(uint64_t x) {
    uint64_t a1 = x & 0xF0F00F0FF0F00F0FULL;
    uint64_t a2 = x & 0x0000F0F00000F0F0ULL;
    uint64_t a3 = x & 0x0F0F00000F0F0000ULL;
    uint64_t a = a1 | (a2 << 12) | (a3 >> 12);
    uint64_t b1 = a & 0xFF00FF0000FF00FFULL;
    uint64_t b2 = a & 0x00FF00FF00000000ULL;
    uint64_t b3 = a & 0x00000000FF00FF00ULL;
    return b1 | (b2 >> 24) | (b3 << 24);
}

static inline uint64_t step_bb_internal(uint64_t bb, int action, uint32_t *out_reward) {
    /* Actions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT */
    if (action == 2) {
        uint16_t r0 = (uint16_t)((bb >> 48) & 0xFFFFu);
        uint16_t r1 = (uint16_t)((bb >> 32) & 0xFFFFu);
        uint16_t r2 = (uint16_t)((bb >> 16) & 0xFFFFu);
        uint16_t r3 = (uint16_t)(bb & 0xFFFFu);
        *out_reward = g_row_reward[r0] + g_row_reward[r1] + g_row_reward[r2] + g_row_reward[r3];
        return ((uint64_t)g_row_left[r0] << 48)
             | ((uint64_t)g_row_left[r1] << 32)
             | ((uint64_t)g_row_left[r2] << 16)
             | (uint64_t)g_row_left[r3];
    }
    if (action == 3) {
        uint16_t r0 = (uint16_t)((bb >> 48) & 0xFFFFu);
        uint16_t r1 = (uint16_t)((bb >> 32) & 0xFFFFu);
        uint16_t r2 = (uint16_t)((bb >> 16) & 0xFFFFu);
        uint16_t r3 = (uint16_t)(bb & 0xFFFFu);
        *out_reward = g_row_reward[r0] + g_row_reward[r1] + g_row_reward[r2] + g_row_reward[r3];
        return ((uint64_t)g_row_right[r0] << 48)
             | ((uint64_t)g_row_right[r1] << 32)
             | ((uint64_t)g_row_right[r2] << 16)
             | (uint64_t)g_row_right[r3];
    }
    if (action == 0) {
        uint64_t tb = transpose_bb(bb);
        uint16_t c0 = (uint16_t)((tb >> 48) & 0xFFFFu);
        uint16_t c1 = (uint16_t)((tb >> 32) & 0xFFFFu);
        uint16_t c2 = (uint16_t)((tb >> 16) & 0xFFFFu);
        uint16_t c3 = (uint16_t)(tb & 0xFFFFu);
        *out_reward = g_row_reward[c0] + g_row_reward[c1] + g_row_reward[c2] + g_row_reward[c3];
        uint64_t moved = ((uint64_t)g_row_left[c0] << 48)
                       | ((uint64_t)g_row_left[c1] << 32)
                       | ((uint64_t)g_row_left[c2] << 16)
                       | (uint64_t)g_row_left[c3];
        return transpose_bb(moved);
    }
    if (action == 1) {
        uint64_t tb = transpose_bb(bb);
        uint16_t c0 = (uint16_t)((tb >> 48) & 0xFFFFu);
        uint16_t c1 = (uint16_t)((tb >> 32) & 0xFFFFu);
        uint16_t c2 = (uint16_t)((tb >> 16) & 0xFFFFu);
        uint16_t c3 = (uint16_t)(tb & 0xFFFFu);
        *out_reward = g_row_reward[c0] + g_row_reward[c1] + g_row_reward[c2] + g_row_reward[c3];
        uint64_t moved = ((uint64_t)g_row_right[c0] << 48)
                       | ((uint64_t)g_row_right[c1] << 32)
                       | ((uint64_t)g_row_right[c2] << 16)
                       | (uint64_t)g_row_right[c3];
        return transpose_bb(moved);
    }
    *out_reward = 0u;
    return bb;
}

static inline uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static inline double rand_unit(uint64_t *rng) {
    return (double)(xorshift64(rng) >> 11) * (1.0 / 9007199254740992.0);
}

static inline uint64_t spawn_random_bb(uint64_t bb, uint64_t *rng) {
    int shifts[16];
    int n = 0;
    for (int pos = 0; pos < 16; ++pos) {
        int shift = (15 - pos) << 2;
        if (((bb >> shift) & 0xFULL) == 0ULL) {
            shifts[n++] = shift;
        }
    }
    if (n == 0) {
        return bb;
    }
    int shift = shifts[(int)(xorshift64(rng) % (uint64_t)n)];
    uint64_t exp = ((xorshift64(rng) % 10ULL) == 0ULL) ? 2ULL : 1ULL;
    return bb | (exp << shift);
}

static inline int bitboard_any_corner_potential(
    uint64_t bb,
    double corner_shaping,
    int *out_in_corner,
    double *out_phi
) {
    int max_exp = 0;
    uint64_t tmp = bb;
    for (int i = 0; i < 16; ++i) {
        int exp = (int)(tmp & 0xFULL);
        if (exp > max_exp) {
            max_exp = exp;
        }
        tmp >>= 4;
    }
    int c0 = (int)((bb >> 60) & 0xFULL);
    int c1 = (int)((bb >> 48) & 0xFULL);
    int c2 = (int)((bb >> 12) & 0xFULL);
    int c3 = (int)(bb & 0xFULL);
    int in_corner = (max_exp > 0) && (max_exp == c0 || max_exp == c1 || max_exp == c2 || max_exp == c3);
    *out_in_corner = in_corner;
    if (corner_shaping <= 0.0 || max_exp < 4) {
        *out_phi = 0.0;
    } else {
        *out_phi = corner_shaping * (double)max_exp * (in_corner ? 1.0 : -1.0);
    }
    return max_exp;
}

static inline uint32_t encode_tuple_index(
    uint64_t bb,
    const uint8_t *shifts,
    int tlen,
    int max_exp
) {
    if (max_exp == 15) {
        if (tlen == 6) {
            return (((uint32_t)((bb >> shifts[0]) & 0xFULL)) << 20)
                 | (((uint32_t)((bb >> shifts[1]) & 0xFULL)) << 16)
                 | (((uint32_t)((bb >> shifts[2]) & 0xFULL)) << 12)
                 | (((uint32_t)((bb >> shifts[3]) & 0xFULL)) << 8)
                 | (((uint32_t)((bb >> shifts[4]) & 0xFULL)) << 4)
                 |  ((uint32_t)((bb >> shifts[5]) & 0xFULL));
        }
        if (tlen == 5) {
            return (((uint32_t)((bb >> shifts[0]) & 0xFULL)) << 16)
                 | (((uint32_t)((bb >> shifts[1]) & 0xFULL)) << 12)
                 | (((uint32_t)((bb >> shifts[2]) & 0xFULL)) << 8)
                 | (((uint32_t)((bb >> shifts[3]) & 0xFULL)) << 4)
                 |  ((uint32_t)((bb >> shifts[4]) & 0xFULL));
        }
        if (tlen == 4) {
            return (((uint32_t)((bb >> shifts[0]) & 0xFULL)) << 12)
                 | (((uint32_t)((bb >> shifts[1]) & 0xFULL)) << 8)
                 | (((uint32_t)((bb >> shifts[2]) & 0xFULL)) << 4)
                 |  ((uint32_t)((bb >> shifts[3]) & 0xFULL));
        }
        uint32_t idx = 0u;
        for (int k = 0; k < tlen; ++k) {
            idx = (idx << 4) | (uint32_t)((bb >> shifts[k]) & 0xFULL);
        }
        return idx;
    }

    const uint32_t base = (uint32_t)(max_exp + 1);
    uint32_t idx = 0u;
    for (int k = 0; k < tlen; ++k) {
        uint32_t exp = (uint32_t)((bb >> shifts[k]) & 0xFULL);
        if (exp > (uint32_t)max_exp) {
            exp = (uint32_t)max_exp;
        }
        idx = idx * base + exp;
    }
    return idx;
}

static inline int validate_tuple_config(int num_tuples, int max_exp, const int *tuple_lens) {
    if (num_tuples <= 0 || num_tuples > MAX_TUPLES) {
        return 0;
    }
    if (max_exp < 1 || max_exp > MAX_BITBOARD_EXP || tuple_lens == NULL) {
        return 0;
    }
    for (int t = 0; t < num_tuples; ++t) {
        if (tuple_lens[t] < 1 || tuple_lens[t] > MAX_TUPLE_LEN) {
            return 0;
        }
    }
    return 1;
}

static inline double eval_range_internal(
    uint64_t bb,
    int start_t,
    int end_t,
    int max_exp,
    float *const *tables,
    const int *tuple_lens,
    const uint8_t *sym_shifts
) {
    const int count = end_t - start_t;
    if (count <= 0) {
        return 0.0;
    }
    double total = 0.0;
    for (int t = start_t; t < end_t; ++t) {
        const float *tbl = tables[t];
        const int tlen = tuple_lens[t];
        const uint8_t *t_shifts = sym_shifts + (t * 48);
        for (int s = 0; s < 8; ++s) {
            uint32_t idx = encode_tuple_index(bb, t_shifts + (s * 6), tlen, max_exp);
            total += (double)tbl[(size_t)idx];
        }
    }
    return total / (double)(count * 8);
}

static inline double eval_afterstate_internal(
    uint64_t bb,
    int num_tuples,
    int backoff_split,
    int max_exp,
    float *const *tables,
    const int *tuple_lens,
    const uint8_t *sym_shifts
) {
    if (backoff_split > 0 && backoff_split < num_tuples) {
        double coarse = eval_range_internal(
            bb, 0, backoff_split, max_exp, tables, tuple_lens, sym_shifts
        );
        double fine = eval_range_internal(
            bb, backoff_split, num_tuples, max_exp, tables, tuple_lens, sym_shifts
        );
        return coarse + fine;
    }
    return eval_range_internal(
        bb, 0, num_tuples, max_exp, tables, tuple_lens, sym_shifts
    );
}

static inline void apply_delta_range(
    uint64_t bb,
    double td_error,
    double lr,
    int start_t,
    int end_t,
    int max_exp,
    float *const *tables,
    const int *tuple_lens,
    const uint8_t *sym_shifts
) {
    const int count = end_t - start_t;
    if (count <= 0) {
        return;
    }
    uint32_t uniq_idx[MAX_TUPLES][8];
    int uniq_cnt[MAX_TUPLES][8];
    int uniq_len[MAX_TUPLES];
    int sum_sq = 0;

    for (int t = start_t; t < end_t; ++t) {
        const int tlen = tuple_lens[t];
        const uint8_t *t_shifts = sym_shifts + (t * 48);
        int ulen = 0;
        for (int s = 0; s < 8; ++s) {
            uint32_t idx = encode_tuple_index(bb, t_shifts + (s * 6), tlen, max_exp);
            int found = -1;
            for (int u = 0; u < ulen; ++u) {
                if (uniq_idx[t][u] == idx) {
                    found = u;
                    break;
                }
            }
            if (found >= 0) {
                uniq_cnt[t][found] += 1;
            } else {
                uniq_idx[t][ulen] = idx;
                uniq_cnt[t][ulen] = 1;
                ulen += 1;
            }
        }
        uniq_len[t] = ulen;
        for (int u = 0; u < ulen; ++u) {
            int c = uniq_cnt[t][u];
            sum_sq += c * c;
        }
    }

    const double num_features = (double)(count * 8);
    const double step = (lr * num_features / (double)(sum_sq > 0 ? sum_sq : 1)) * td_error;
    for (int t = start_t; t < end_t; ++t) {
        float *tbl = tables[t];
        const int ulen = uniq_len[t];
        for (int u = 0; u < ulen; ++u) {
            size_t idx = (size_t)uniq_idx[t][u];
            tbl[idx] = (float)((double)tbl[idx] + step * (double)uniq_cnt[t][u]);
        }
    }
}

static inline double update_afterstate_internal(
    uint64_t bb,
    double target,
    double lr,
    int num_tuples,
    int backoff_split,
    int max_exp,
    float *const *tables,
    const int *tuple_lens,
    const uint8_t *sym_shifts
) {
    if (backoff_split > 0 && backoff_split < num_tuples) {
        double v_coarse = eval_range_internal(
            bb, 0, backoff_split, max_exp, tables, tuple_lens, sym_shifts
        );
        double v_fine = eval_range_internal(
            bb, backoff_split, num_tuples, max_exp, tables, tuple_lens, sym_shifts
        );
        double td_total = target - (v_coarse + v_fine);

        /* Stage 1: train dense coarse (4-tuple) tables directly toward full target. */
        double td_coarse = target - v_coarse;
        apply_delta_range(
            bb, td_coarse, lr, 0, backoff_split, max_exp, tables, tuple_lens, sym_shifts
        );

        /* Stage 2: train fine (6-tuple) residual tables toward (target - updated_coarse). */
        double v_coarse_after = eval_range_internal(
            bb, 0, backoff_split, max_exp, tables, tuple_lens, sym_shifts
        );
        double td_fine = target - (v_coarse_after + v_fine);
        apply_delta_range(
            bb, td_fine, lr, backoff_split, num_tuples, max_exp, tables, tuple_lens, sym_shifts
        );
        return td_total;
    }

    double pred = eval_range_internal(
        bb, 0, num_tuples, max_exp, tables, tuple_lens, sym_shifts
    );
    double td_err = target - pred;
    apply_delta_range(
        bb, td_err, lr, 0, num_tuples, max_exp, tables, tuple_lens, sym_shifts
    );
    return td_err;
}

EXPORT void init_tables_c(void) {
    ensure_tables_init();
}

EXPORT uint64_t step_bitboard_c(uint64_t bb, int action, uint32_t *out_reward) {
    ensure_tables_init();
    uint32_t rew = 0u;
    uint64_t next_bb = step_bb_internal(bb, action, &rew);
    if (out_reward != NULL) {
        *out_reward = rew;
    }
    return next_bb;
}

EXPORT double eval_afterstate_c(
    uint64_t bb,
    int num_tuples,
    int backoff_split,
    int max_exp,
    float *const *tables,
    const int *tuple_lens,
    const uint8_t *sym_shifts
) {
    if (!validate_tuple_config(num_tuples, max_exp, tuple_lens)) {
        return 0.0;
    }
    return eval_afterstate_internal(
        bb, num_tuples, backoff_split, max_exp, tables, tuple_lens, sym_shifts
    );
}

EXPORT double update_afterstate_c(
    uint64_t bb,
    double target,
    double lr,
    int num_tuples,
    int backoff_split,
    int max_exp,
    float *const *tables,
    const int *tuple_lens,
    const uint8_t *sym_shifts
) {
    if (!validate_tuple_config(num_tuples, max_exp, tuple_lens)) {
        return 0.0;
    }
    return update_afterstate_internal(
        bb, target, lr, num_tuples, backoff_split, max_exp, tables, tuple_lens, sym_shifts
    );
}

static int train_ntuple_batch_internal(
    int num_episodes,
    int max_steps,
    double lr,
    double gamma,
    double lam,
    double epsilon_start,
    double epsilon_end,
    double corner_shaping,
    uint64_t seed,
    int num_tuples,
    int backoff_split,
    int max_exp,
    float *const *tables,
    const int *tuple_lens,
    const uint8_t *sym_shifts,
    const uint64_t *initial_states,
    int initial_states_count,
    double replay_ratio,
    int32_t *out_scores,
    int32_t *out_max_tiles,
    int32_t *out_steps,
    int32_t *out_in_corner
) {
    ensure_tables_init();
    if (num_episodes <= 0 || !validate_tuple_config(num_tuples, max_exp, tuple_lens)) {
        return 0;
    }

    int traj_cap = TRAJ_CAPACITY;
    if (max_steps > 0 && max_steps < traj_cap) {
        traj_cap = max_steps;
    }
    /* Single allocation outside the episode/step loops: zero heap allocations inside training loops. */
    uint64_t *afterstate_bbs = (uint64_t *)malloc((size_t)traj_cap * sizeof(uint64_t));
    double *rewards_after = (double *)malloc((size_t)traj_cap * sizeof(double));
    if (afterstate_bbs == NULL || rewards_after == NULL) {
        free(afterstate_bbs);
        free(rewards_after);
        return -1;
    }

    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    const double lam_clamped = lam < 0.0 ? 0.0 : (lam > 1.0 ? 1.0 : lam);
    const int denom_eps = num_episodes > 1 ? (num_episodes - 1) : 1;
    const int use_replay = (initial_states != NULL && initial_states_count > 0 && replay_ratio > 0.0);

    for (int ep = 0; ep < num_episodes; ++ep) {
        uint64_t bb;
        if (use_replay && (replay_ratio >= 1.0 || rand_unit(&rng) < replay_ratio)) {
            uint64_t ridx = xorshift64(&rng) % (uint64_t)initial_states_count;
            bb = initial_states[ridx];
        } else {
            bb = spawn_random_bb(spawn_random_bb(0ULL, &rng), &rng);
        }
        int32_t ep_score = 0;
        int32_t ep_steps = 0;
        int traj_len = 0;

        double progress = (double)ep / (double)denom_eps;
        double epsilon = epsilon_start + progress * (epsilon_end - epsilon_start);
        if (epsilon < 0.0) {
            epsilon = 0.0;
        }

        int tmp_ic = 0;
        double prev_phi = 0.0;
        bitboard_any_corner_potential(bb, corner_shaping, &tmp_ic, &prev_phi);

        while (1) {
            if (max_steps > 0 && ep_steps >= max_steps) {
                break;
            }
            if (traj_len >= traj_cap) {
                break;
            }

            uint64_t cand_bbs[4];
            uint32_t cand_rews[4];
            double cand_phis[4];
            int n_valid = 0;

            uint64_t best_after_bb = bb;
            uint32_t best_rew = 0u;
            double best_phi = prev_phi;
            double best_val = -1e300;

            for (int action = 0; action < 4; ++action) {
                uint32_t rew = 0u;
                uint64_t next_bb = step_bb_internal(bb, action, &rew);
                if (next_bb != bb) {
                    int ic = 0;
                    double cand_phi = 0.0;
                    bitboard_any_corner_potential(next_bb, corner_shaping, &ic, &cand_phi);
                    double delta_phi = cand_phi - prev_phi;
                    double val = (double)rew + delta_phi + eval_afterstate_internal(
                        next_bb, num_tuples, backoff_split, max_exp, tables, tuple_lens, sym_shifts
                    );
                    cand_bbs[n_valid] = next_bb;
                    cand_rews[n_valid] = rew;
                    cand_phis[n_valid] = cand_phi;
                    n_valid += 1;

                    if (val > best_val) {
                        best_val = val;
                        best_after_bb = next_bb;
                        best_rew = rew;
                        best_phi = cand_phi;
                    }
                }
            }

            if (n_valid == 0) {
                break;
            }

            if (traj_len > 0) {
                rewards_after[traj_len - 1] = (double)best_rew + (best_phi - prev_phi);
            }

            uint64_t chosen_bb = best_after_bb;
            uint32_t chosen_rew = best_rew;
            double chosen_phi = best_phi;
            if (epsilon > 0.0 && n_valid > 1 && rand_unit(&rng) < epsilon) {
                int r_idx = (int)(xorshift64(&rng) % (uint64_t)n_valid);
                chosen_bb = cand_bbs[r_idx];
                chosen_rew = cand_rews[r_idx];
                chosen_phi = cand_phis[r_idx];
            }

            prev_phi = chosen_phi;
            afterstate_bbs[traj_len] = chosen_bb;
            rewards_after[traj_len] = 0.0;
            traj_len += 1;

            ep_score += (int32_t)chosen_rew;
            ep_steps += 1;
            bb = spawn_random_bb(chosen_bb, &rng);
        }

        /* Backward TD(lambda) update (exact TD(0) when lam == 0.0). */
        double next_return = 0.0;
        double next_value = 0.0;
        for (int idx = traj_len - 1; idx >= 0; --idx) {
            uint64_t s_bb = afterstate_bbs[idx];
            double target = rewards_after[idx] + gamma * (
                (1.0 - lam_clamped) * next_value + lam_clamped * next_return
            );
            update_afterstate_internal(
                s_bb, target, lr, num_tuples, backoff_split, max_exp, tables, tuple_lens, sym_shifts
            );
            next_return = target;
            next_value = eval_afterstate_internal(
                s_bb, num_tuples, backoff_split, max_exp, tables, tuple_lens, sym_shifts
            );
        }

        int final_in_corner = 0;
        double unused_phi = 0.0;
        int final_max_exp = bitboard_any_corner_potential(bb, 0.0, &final_in_corner, &unused_phi);
        int32_t final_max_tile = final_max_exp > 0 ? (1 << final_max_exp) : 0;

        if (out_scores != NULL) out_scores[ep] = ep_score;
        if (out_max_tiles != NULL) out_max_tiles[ep] = final_max_tile;
        if (out_steps != NULL) out_steps[ep] = ep_steps;
        if (out_in_corner != NULL) out_in_corner[ep] = final_in_corner;
    }

    free(afterstate_bbs);
    free(rewards_after);
    return num_episodes;
}

EXPORT int train_ntuple_batch_c(
    int num_episodes,
    int max_steps,
    double lr,
    double gamma,
    double lam,
    double epsilon_start,
    double epsilon_end,
    double corner_shaping,
    uint64_t seed,
    int num_tuples,
    int backoff_split,
    int max_exp,
    float *const *tables,
    const int *tuple_lens,
    const uint8_t *sym_shifts,
    int32_t *out_scores,
    int32_t *out_max_tiles,
    int32_t *out_steps,
    int32_t *out_in_corner
) {
    return train_ntuple_batch_internal(
        num_episodes, max_steps, lr, gamma, lam, epsilon_start, epsilon_end, corner_shaping,
        seed, num_tuples, backoff_split, max_exp, tables, tuple_lens, sym_shifts,
        NULL, 0, 0.0, out_scores, out_max_tiles, out_steps, out_in_corner
    );
}

EXPORT int train_ntuple_batch_replay_c(
    int num_episodes,
    int max_steps,
    double lr,
    double gamma,
    double lam,
    double epsilon_start,
    double epsilon_end,
    double corner_shaping,
    uint64_t seed,
    int num_tuples,
    int backoff_split,
    int max_exp,
    float *const *tables,
    const int *tuple_lens,
    const uint8_t *sym_shifts,
    const uint64_t *initial_states,
    int initial_states_count,
    double replay_ratio,
    int32_t *out_scores,
    int32_t *out_max_tiles,
    int32_t *out_steps,
    int32_t *out_in_corner
) {
    return train_ntuple_batch_internal(
        num_episodes, max_steps, lr, gamma, lam, epsilon_start, epsilon_end, corner_shaping,
        seed, num_tuples, backoff_split, max_exp, tables, tuple_lens, sym_shifts,
        initial_states, initial_states_count, replay_ratio,
        out_scores, out_max_tiles, out_steps, out_in_corner
    );
}

#define EMAX_TT_BITS 19
#define EMAX_TT_SIZE (1u << EMAX_TT_BITS)
#define EMAX_TT_MASK (EMAX_TT_SIZE - 1u)

typedef struct {
    uint64_t bb;
    double val;
    uint32_t gen;
    uint8_t rem_depth;
    uint8_t is_max;
    uint8_t cprob_q;
    uint8_t is_exact;
} EmaxTTEntry;

static EmaxTTEntry g_emax_tt[EMAX_TT_SIZE];
static uint32_t g_emax_tt_gen = 1u;

static inline uint8_t quantize_cprob(double cprob, double cprob_thresh) {
    if (cprob_thresh <= 0.0) {
        return 0u;
    }
    if (cprob < cprob_thresh) {
        return 1u;
    }
    double ratio = cprob / cprob_thresh;
    int q = 2 + (int)(log2(ratio) * 8.0);
    if (q < 2) {
        q = 2;
    } else if (q > 255) {
        q = 255;
    }
    return (uint8_t)q;
}

static inline uint32_t emax_tt_index(uint64_t bb, int rem_depth, int is_max, uint8_t cprob_q) {
    uint64_t tag = ((uint64_t)cprob_q << 8) | (uint64_t)((rem_depth << 1) | (is_max & 1));
    uint64_t h = bb ^ (tag * 0x9E3779B97F4A7C15ULL);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return (uint32_t)(h & EMAX_TT_MASK);
}

static inline int count_empty_bb(uint64_t bb) {
    int n = 0;
    uint64_t tmp = bb;
    for (int i = 0; i < 16; ++i) {
        if ((tmp & 0xFULL) == 0ULL) {
            n += 1;
        }
        tmp >>= 4;
    }
    return n;
}

static inline int top_two_exp_bb(uint64_t bb, int *out_second_exp) {
    int max1 = 0;
    int max2 = 0;
    uint64_t tmp = bb;
    for (int i = 0; i < 16; ++i) {
        int e = (int)(tmp & 0xFULL);
        if (e >= max1) {
            max2 = max1;
            max1 = e;
        } else if (e > max2) {
            max2 = e;
        }
        tmp >>= 4;
    }
    if (out_second_exp != NULL) {
        *out_second_exp = max2;
    }
    return max1;
}

static inline int validate_stage_array(int num_stages, const NTupleStageC *stages) {
    if (num_stages <= 0 || num_stages > MAX_EVAL_STAGES || stages == NULL) {
        return 0;
    }
    for (int s = 0; s < num_stages; ++s) {
        if (!validate_tuple_config(stages[s].num_tuples, stages[s].max_exp, stages[s].tuple_lens)) {
            return 0;
        }
        if (stages[s].tables == NULL || stages[s].sym_shifts == NULL) {
            return 0;
        }
    }
    return 1;
}

static inline int max_exp_bb_fast(uint64_t bb) {
    int mx = 0;
    for (int i = 0; i < 16; ++i) {
        int e = (int)(bb & 0xFULL);
        if (e > mx) {
            mx = e;
        }
        bb >>= 4;
    }
    return mx;
}

static inline const NTupleStageC *select_stage_c(
    uint64_t bb,
    int num_stages,
    const NTupleStageC *stages
) {
    if (num_stages <= 1) {
        return &stages[0];
    }
    const int mx = max_exp_bb_fast(bb);
    for (int s = 0; s < num_stages; ++s) {
        if (mx >= stages[s].min_exp) {
            return &stages[s];
        }
    }
    return &stages[num_stages - 1];
}

static inline double eval_leaf_internal(
    uint64_t bb,
    double corner_shaping,
    int num_tuples,
    int backoff_split,
    int max_exp,
    float *const *tables,
    const int *tuple_lens,
    const uint8_t *sym_shifts
) {
    double val = eval_afterstate_internal(
        bb, num_tuples, backoff_split, max_exp, tables, tuple_lens, sym_shifts
    );
    if (corner_shaping > 0.0) {
        int unused_ic = 0;
        double phi = 0.0;
        bitboard_any_corner_potential(bb, corner_shaping, &unused_ic, &phi);
        val += phi;
    }
    return val;
}

static inline double eval_leaf_staged(
    uint64_t bb,
    double corner_shaping,
    int num_stages,
    const NTupleStageC *stages
) {
    const NTupleStageC *st = select_stage_c(bb, num_stages, stages);
    return eval_leaf_internal(
        bb,
        corner_shaping,
        st->num_tuples,
        st->backoff_split,
        st->max_exp,
        st->tables,
        st->tuple_lens,
        st->sym_shifts
    );
}

static inline double eval_max_1ply_leaf(
    uint64_t bb,
    double discount,
    double corner_shaping,
    int num_stages,
    const NTupleStageC *stages
) {
    double best_val = -1e300;
    int any_valid = 0;
    for (int action = 0; action < 4; ++action) {
        uint32_t rew = 0u;
        uint64_t cand_bb = step_bb_internal(bb, action, &rew);
        if (cand_bb != bb) {
            any_valid = 1;
            double leaf = eval_leaf_staged(cand_bb, corner_shaping, num_stages, stages);
            double total = (double)rew + discount * leaf;
            if (total > best_val) {
                best_val = total;
            }
        }
    }
    return any_valid ? best_val : 0.0;
}

typedef struct {
    uint64_t deadline_ticks;
    int64_t node_budget;
    int64_t nodes_visited;
    int has_time_budget;
    int aborted;
} EmaxBudgetCtx;

static inline uint64_t now_ticks_c(void) {
#ifdef _WIN32
    LARGE_INTEGER li;
    QueryPerformanceCounter(&li);
    return (uint64_t)li.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t ticks_per_sec_c(void) {
#ifdef _WIN32
    LARGE_INTEGER freq;
    QueryPerformanceFrequency(&freq);
    return freq.QuadPart > 0 ? (uint64_t)freq.QuadPart : 1ULL;
#else
    return 1000000000ULL;
#endif
}

static inline int emax_budget_expired(EmaxBudgetCtx *ctx) {
    if (ctx == NULL) {
        return 0;
    }
    if (ctx->aborted) {
        return 1;
    }
    ctx->nodes_visited += 1;
    if (ctx->node_budget > 0 && ctx->nodes_visited > ctx->node_budget) {
        ctx->aborted = 1;
        return 1;
    }
    if (ctx->has_time_budget && (((ctx->nodes_visited - 1) & 63LL) == 0LL)) {
        if (now_ticks_c() >= ctx->deadline_ticks) {
            ctx->aborted = 1;
            return 1;
        }
    }
    return 0;
}

static inline void next_emax_tt_gen(void) {
    g_emax_tt_gen += 1u;
    if (g_emax_tt_gen == 0u) {
        memset(g_emax_tt, 0, sizeof(g_emax_tt));
        g_emax_tt_gen = 1u;
    }
}

static double expectimax_rec(
    uint64_t bb,
    int rem_depth,
    int is_max_node,
    double cprob,
    double cprob_thresh,
    double discount,
    double corner_shaping,
    int num_stages,
    const NTupleStageC *stages,
    int *out_exact,
    EmaxBudgetCtx *budget
) {
    if (emax_budget_expired(budget)) {
        *out_exact = 0;
        return 0.0;
    }

    if (rem_depth <= 0) {
        *out_exact = 1;
        return eval_leaf_staged(bb, corner_shaping, num_stages, stages);
    }

    if (!is_max_node && cprob < cprob_thresh) {
        /* Chance node always receives a true afterstate; terminate rare subtrees cleanly. */
        *out_exact = 0;
        return eval_leaf_staged(bb, corner_shaping, num_stages, stages);
    }

    const uint8_t cprob_q = quantize_cprob(cprob, cprob_thresh);
    uint32_t slot = emax_tt_index(bb, rem_depth, is_max_node, cprob_q);
    EmaxTTEntry *entry = &g_emax_tt[slot];
    if (entry->gen == g_emax_tt_gen
        && entry->bb == bb
        && entry->rem_depth == (uint8_t)rem_depth
        && entry->is_max == (uint8_t)is_max_node
        && entry->cprob_q == cprob_q) {
        *out_exact = (int)entry->is_exact;
        return entry->val;
    }

    if (is_max_node) {
        uint64_t cand_bbs[4];
        uint32_t cand_rews[4];
        double cand_scores[4];
        int n_valid = 0;

        for (int action = 0; action < 4; ++action) {
            uint32_t rew = 0u;
            uint64_t cand_bb = step_bb_internal(bb, action, &rew);
            if (cand_bb != bb) {
                cand_bbs[n_valid] = cand_bb;
                cand_rews[n_valid] = rew;
                if (rem_depth >= 3) {
                    cand_scores[n_valid] = (double)rew + discount * eval_leaf_staged(
                        cand_bb, corner_shaping, num_stages, stages
                    );
                } else {
                    cand_scores[n_valid] = (double)rew;
                }
                n_valid += 1;
            }
        }

        if (n_valid == 0) {
            *out_exact = 1;
            return 0.0;
        }

        /* 1-ply move ordering at rem_depth >= 3 so strongest branches populate TT first. */
        if (rem_depth >= 3 && n_valid > 1) {
            for (int i = 1; i < n_valid; ++i) {
                uint64_t kb = cand_bbs[i];
                uint32_t kr = cand_rews[i];
                double ks = cand_scores[i];
                int j = i - 1;
                while (j >= 0 && cand_scores[j] < ks) {
                    cand_bbs[j + 1] = cand_bbs[j];
                    cand_rews[j + 1] = cand_rews[j];
                    cand_scores[j + 1] = cand_scores[j];
                    j -= 1;
                }
                cand_bbs[j + 1] = kb;
                cand_rews[j + 1] = kr;
                cand_scores[j + 1] = ks;
            }
        }

        double best_val = -1e300;
        int all_exact = 1;
        for (int i = 0; i < n_valid; ++i) {
            int child_exact = 1;
            double child = expectimax_rec(
                cand_bbs[i], rem_depth - 1, 0, cprob, cprob_thresh, discount, corner_shaping,
                num_stages, stages, &child_exact, budget
            );
            if (budget != NULL && budget->aborted) {
                *out_exact = 0;
                return 0.0;
            }
            all_exact &= child_exact;
            double total = (double)cand_rews[i] + discount * child;
            if (total > best_val) {
                best_val = total;
            }
        }
        entry->bb = bb;
        entry->val = best_val;
        entry->gen = g_emax_tt_gen;
        entry->rem_depth = (uint8_t)rem_depth;
        entry->is_max = 1u;
        entry->cprob_q = cprob_q;
        entry->is_exact = (uint8_t)all_exact;
        *out_exact = all_exact;
        return best_val;
    }

    /* Chance node on afterstate: exact expectation over all empty cells (2 @ 0.9, 4 @ 0.1). */
    int shifts[16];
    int n_empty = 0;
    for (int pos = 0; pos < 16; ++pos) {
        int sh = (15 - pos) << 2;
        if (((bb >> sh) & 0xFULL) == 0ULL) {
            shifts[n_empty++] = sh;
        }
    }
    if (n_empty == 0) {
        *out_exact = 1;
        return eval_leaf_staged(bb, corner_shaping, num_stages, stages);
    }

    const double inv_n = 1.0 / (double)n_empty;
    const double p2 = cprob * (0.9 * inv_n);
    const double p4 = cprob * (0.1 * inv_n);
    const int skip_rec_2 = (cprob_thresh > 0.0 && rem_depth >= 2 && p2 < cprob_thresh);
    const int skip_rec_4 = (cprob_thresh > 0.0 && rem_depth >= 2 && p4 < cprob_thresh);
    double sum_expected = 0.0;
    int all_exact = 1;

    for (int i = 0; i < n_empty; ++i) {
        int ex2 = 1;
        int ex4 = 1;
        uint64_t bb2 = bb | (1ULL << shifts[i]);
        double v2;
        if (skip_rec_2) {
            v2 = eval_max_1ply_leaf(bb2, discount, corner_shaping, num_stages, stages);
            ex2 = 0;
        } else {
            v2 = expectimax_rec(
                bb2, rem_depth - 1, 1, p2, cprob_thresh, discount, corner_shaping,
                num_stages, stages, &ex2, budget
            );
            if (budget != NULL && budget->aborted) {
                *out_exact = 0;
                return 0.0;
            }
        }

        uint64_t bb4 = bb | (2ULL << shifts[i]);
        double v4;
        if (skip_rec_4) {
            v4 = eval_max_1ply_leaf(bb4, discount, corner_shaping, num_stages, stages);
            ex4 = 0;
        } else {
            v4 = expectimax_rec(
                bb4, rem_depth - 1, 1, p4, cprob_thresh, discount, corner_shaping,
                num_stages, stages, &ex4, budget
            );
            if (budget != NULL && budget->aborted) {
                *out_exact = 0;
                return 0.0;
            }
        }
        all_exact &= (ex2 & ex4);
        sum_expected += 0.9 * v2 + 0.1 * v4;
    }

    double res = sum_expected * inv_n;
    entry->bb = bb;
    entry->val = res;
    entry->gen = g_emax_tt_gen;
    entry->rem_depth = (uint8_t)rem_depth;
    entry->is_max = 0u;
    entry->cprob_q = cprob_q;
    entry->is_exact = (uint8_t)all_exact;
    *out_exact = all_exact;
    return res;
}

static inline void normalize_sorted_stages(
    int num_stages,
    const NTupleStageC *stages,
    NTupleStageC *out_sorted
) {
    for (int s = 0; s < num_stages; ++s) {
        out_sorted[s] = stages[s];
    }
    for (int i = 1; i < num_stages; ++i) {
        NTupleStageC key = out_sorted[i];
        int j = i - 1;
        while (j >= 0 && out_sorted[j].min_exp < key.min_exp) {
            out_sorted[j + 1] = out_sorted[j];
            j -= 1;
        }
        out_sorted[j + 1] = key;
    }
}

static inline int resolve_effective_depth_and_boost(
    uint64_t bb,
    int depth,
    int max_cap,
    int endgame_depth5,
    int endgame_16384,
    double prob_cutoff,
    int *out_root_empty,
    int *out_boost_16384
) {
    int clamped_depth = depth < 1 ? 1 : (depth > max_cap ? max_cap : depth);
    int root_empty = count_empty_bb(bb);
    int root_second_exp = 0;
    int root_max_exp = top_two_exp_bb(bb, &root_second_exp);
    int boost_16384_active = 0;

    if (endgame_depth5 != 0 && clamped_depth == 4) {
        if (root_empty <= 3 || (root_max_exp >= 11 && root_empty <= 4)) {
            clamped_depth = 5;
        }
    }
    if (endgame_16384 != 0 && depth >= 4 && root_max_exp >= 13 && root_second_exp >= 12) {
        boost_16384_active = 1;
        if (root_empty <= 3) {
            if (clamped_depth < 6) {
                clamped_depth = 6;
            }
        } else if (root_empty <= 6) {
            if (clamped_depth < 5) {
                clamped_depth = 5;
            }
        }
    }
    /* When prob_cutoff pruning is enabled, allow deeper 16384+ endgame search without midgame slowdown. */
    if (prob_cutoff > 0.0 && endgame_16384 != 0 && depth >= 4 && root_max_exp >= 14 && root_empty <= 4) {
        boost_16384_active = 1;
        if (root_empty <= 2 && depth >= 6 && max_cap >= 8) {
            if (clamped_depth < 8) {
                clamped_depth = 8;
            }
        } else if (max_cap >= 7) {
            if (clamped_depth < 7) {
                clamped_depth = 7;
            }
        }
    }
    *out_root_empty = root_empty;
    *out_boost_16384 = boost_16384_active;
    return clamped_depth;
}

static inline double resolve_cprob_thresh(int clamped_depth, int root_empty, int boost_16384_active) {
    if (clamped_depth == 3) {
        return (root_empty <= 8) ? 0.0001 : 0.010;
    }
    if (clamped_depth == 4) {
        if (root_empty <= 4) {
            return 0.0010;
        }
        if (root_empty <= 6) {
            return 0.0025;
        }
        if (root_empty <= 8) {
            return 0.0060;
        }
        return 0.0150;
    }
    if (clamped_depth == 5) {
        if (boost_16384_active) {
            if (root_empty <= 4) {
                return 0.0012;
            }
            if (root_empty == 5) {
                return 0.0035;
            }
            return 0.0070;
        }
        if (root_empty <= 3) {
            return 0.0020;
        }
        if (root_empty == 4) {
            return 0.0040;
        }
        if (root_empty == 5) {
            return 0.0080;
        }
        return 0.0150;
    }
    if (clamped_depth >= 6) {
        if (root_empty <= 2) {
            return 0.0012;
        }
        if (root_empty == 3) {
            return 0.0025;
        }
        if (root_empty <= 5) {
            return 0.0060;
        }
        return 0.0150;
    }
    return 0.0;
}

static int expectimax_best_move_staged_impl(
    uint64_t bb,
    int depth,
    int max_cap,
    double discount,
    uint32_t excluded_mask,
    double corner_shaping,
    int endgame_depth5,
    int endgame_16384,
    int num_stages,
    const NTupleStageC *stages,
    double prob_cutoff,
    double *out_best_score
) {
    ensure_tables_init();
    if (!validate_stage_array(num_stages, stages)) {
        return -1;
    }

    NTupleStageC sorted_stages[MAX_EVAL_STAGES];
    normalize_sorted_stages(num_stages, stages, sorted_stages);

    int root_empty = 0;
    int boost_16384_active = 0;
    int clamped_depth = resolve_effective_depth_and_boost(
        bb, depth, max_cap, endgame_depth5, endgame_16384, prob_cutoff, &root_empty, &boost_16384_active
    );
    /* Every depth always terminates on a true afterstate (extra_plies is even: 0, 2, ..., 14). */
    int extra_plies = (clamped_depth - 1) * 2;

    next_emax_tt_gen();

    double base_thresh = resolve_cprob_thresh(clamped_depth, root_empty, boost_16384_active);
    double cprob_thresh = base_thresh;
    if (prob_cutoff > 0.0) {
        /* Keep early/mid-game (empty > 5) snappy by never loosening below baseline cutoff. */
        cprob_thresh = (root_empty > 5 && base_thresh > prob_cutoff) ? base_thresh : prob_cutoff;
    }

    int best_action = -1;
    double best_val = -1e300;
    for (int action = 0; action < 4; ++action) {
        if ((excluded_mask & (1u << action)) != 0u) {
            continue;
        }
        uint32_t rew = 0u;
        uint64_t after_bb = step_bb_internal(bb, action, &rew);
        if (after_bb != bb) {
            int unused_exact = 1;
            double future = expectimax_rec(
                after_bb, extra_plies, 0, 1.0, cprob_thresh, discount, corner_shaping,
                num_stages, sorted_stages, &unused_exact, NULL
            );
            double total = (double)rew + discount * future;
            if (total > best_val) {
                best_val = total;
                best_action = action;
            }
        }
    }
    if (out_best_score != NULL) {
        *out_best_score = best_action >= 0 ? best_val : 0.0;
    }
    return best_action;
}

EXPORT int expectimax_best_move_staged_c(
    uint64_t bb,
    int depth,
    double discount,
    uint32_t excluded_mask,
    double corner_shaping,
    int endgame_depth5,
    int endgame_16384,
    int num_stages,
    const NTupleStageC *stages,
    double *out_best_score
) {
    return expectimax_best_move_staged_impl(
        bb,
        depth,
        6,
        discount,
        excluded_mask,
        corner_shaping,
        endgame_depth5,
        endgame_16384,
        num_stages,
        stages,
        0.0,
        out_best_score
    );
}

EXPORT int expectimax_best_move_staged_prob_c(
    uint64_t bb,
    int depth,
    double discount,
    uint32_t excluded_mask,
    double corner_shaping,
    int endgame_depth5,
    int endgame_16384,
    int num_stages,
    const NTupleStageC *stages,
    double prob_cutoff,
    double *out_best_score
) {
    return expectimax_best_move_staged_impl(
        bb,
        depth,
        8,
        discount,
        excluded_mask,
        corner_shaping,
        endgame_depth5,
        endgame_16384,
        num_stages,
        stages,
        prob_cutoff,
        out_best_score
    );
}

EXPORT int expectimax_best_move_staged_budget_c(
    uint64_t bb,
    int depth,
    double discount,
    uint32_t excluded_mask,
    double corner_shaping,
    int endgame_depth5,
    int endgame_16384,
    int num_stages,
    const NTupleStageC *stages,
    double time_budget_ms,
    int64_t node_budget,
    double *out_best_score,
    int *out_depth_reached
) {
    ensure_tables_init();
    if (!validate_stage_array(num_stages, stages)) {
        if (out_depth_reached != NULL) {
            *out_depth_reached = 0;
        }
        return -1;
    }

    /* Fall back cleanly to fixed-depth staged Expectimax when no budget is set. */
    if (time_budget_ms <= 0.0 && node_budget <= 0LL) {
        int unused_empty = 0;
        int unused_boost = 0;
        int eff_depth = resolve_effective_depth_and_boost(
            bb, depth, 6, endgame_depth5, endgame_16384, 0.0, &unused_empty, &unused_boost
        );
        int action = expectimax_best_move_staged_c(
            bb, depth, discount, excluded_mask, corner_shaping,
            endgame_depth5, endgame_16384, num_stages, stages, out_best_score
        );
        if (out_depth_reached != NULL) {
            *out_depth_reached = action >= 0 ? eff_depth : 0;
        }
        return action;
    }

    const uint64_t start_ticks = now_ticks_c();

    NTupleStageC sorted_stages[MAX_EVAL_STAGES];
    normalize_sorted_stages(num_stages, stages, sorted_stages);

    int root_empty = 0;
    int boost_16384_active = 0;
    int max_depth = resolve_effective_depth_and_boost(
        bb, depth, 8, endgame_depth5, endgame_16384, 0.0, &root_empty, &boost_16384_active
    );

    int root_actions[4];
    uint64_t root_after[4];
    uint32_t root_rews[4];
    double root_scores[4];
    int n_root = 0;

    for (int action = 0; action < 4; ++action) {
        if ((excluded_mask & (1u << action)) != 0u) {
            continue;
        }
        uint32_t rew = 0u;
        uint64_t after_bb = step_bb_internal(bb, action, &rew);
        if (after_bb != bb) {
            double leaf = eval_leaf_staged(after_bb, corner_shaping, num_stages, sorted_stages);
            root_actions[n_root] = action;
            root_after[n_root] = after_bb;
            root_rews[n_root] = rew;
            root_scores[n_root] = (double)rew + discount * leaf;
            n_root += 1;
        }
    }

    if (n_root == 0) {
        if (out_best_score != NULL) {
            *out_best_score = 0.0;
        }
        if (out_depth_reached != NULL) {
            *out_depth_reached = 0;
        }
        return -1;
    }

    /* Sort root candidates descending by 1-ply score for d=1 seed and d=2 ordering. */
    for (int i = 1; i < n_root; ++i) {
        int ka = root_actions[i];
        uint64_t kb = root_after[i];
        uint32_t kr = root_rews[i];
        double ks = root_scores[i];
        int j = i - 1;
        while (j >= 0 && root_scores[j] < ks) {
            root_actions[j + 1] = root_actions[j];
            root_after[j + 1] = root_after[j];
            root_rews[j + 1] = root_rews[j];
            root_scores[j + 1] = root_scores[j];
            j -= 1;
        }
        root_actions[j + 1] = ka;
        root_after[j + 1] = kb;
        root_rews[j + 1] = kr;
        root_scores[j + 1] = ks;
    }

    int best_action = root_actions[0];
    double best_val = root_scores[0];
    int best_depth = 1;

    if (max_depth > 1 && n_root >= 1) {
        EmaxBudgetCtx ctx;
        ctx.node_budget = node_budget > 0LL ? node_budget : 0LL;
        ctx.nodes_visited = 0LL;
        ctx.has_time_budget = time_budget_ms > 0.0 ? 1 : 0;
        ctx.aborted = 0;
        if (ctx.has_time_budget) {
            double delta_d = (time_budget_ms / 1000.0) * (double)ticks_per_sec_c();
            uint64_t delta_ticks = delta_d >= 1.0 ? (uint64_t)delta_d : 1ULL;
            ctx.deadline_ticks = start_ticks + delta_ticks;
        } else {
            ctx.deadline_ticks = 0ULL;
        }

        for (int d = 2; d <= max_depth; ++d) {
            if (ctx.has_time_budget && now_ticks_c() >= ctx.deadline_ticks) {
                break;
            }
            if (ctx.node_budget > 0LL && ctx.nodes_visited >= ctx.node_budget) {
                break;
            }

            /* Isolate TT across depths since cprob_thresh and subtree exactness vary by depth. */
            next_emax_tt_gen();

            const int extra_plies = (d - 1) * 2;
            const double cprob_thresh = resolve_cprob_thresh(d, root_empty, boost_16384_active);
            int d_best_action = -1;
            double d_best_val = -1e300;
            double d_scores[4];
            int d_complete = 1;

            for (int i = 0; i < n_root; ++i) {
                if (ctx.has_time_budget && now_ticks_c() >= ctx.deadline_ticks) {
                    ctx.aborted = 1;
                    d_complete = 0;
                    break;
                }
                if (ctx.node_budget > 0LL && ctx.nodes_visited >= ctx.node_budget) {
                    ctx.aborted = 1;
                    d_complete = 0;
                    break;
                }
                int unused_exact = 1;
                double future = expectimax_rec(
                    root_after[i], extra_plies, 0, 1.0, cprob_thresh,
                    discount, corner_shaping, num_stages, sorted_stages,
                    &unused_exact, &ctx
                );
                if (ctx.aborted) {
                    d_complete = 0;
                    break;
                }
                double total = (double)root_rews[i] + discount * future;
                d_scores[i] = total;
                if (total > d_best_val) {
                    d_best_val = total;
                    d_best_action = root_actions[i];
                }
            }

            if (!d_complete) {
                break;
            }

            best_action = d_best_action;
            best_val = d_best_val;
            best_depth = d;
            for (int i = 0; i < n_root; ++i) {
                root_scores[i] = d_scores[i];
            }
            /* Reuse completed depth's scores so next depth explores best root moves first. */
            for (int i = 1; i < n_root; ++i) {
                int ka = root_actions[i];
                uint64_t kb = root_after[i];
                uint32_t kr = root_rews[i];
                double ks = root_scores[i];
                int j = i - 1;
                while (j >= 0 && root_scores[j] < ks) {
                    root_actions[j + 1] = root_actions[j];
                    root_after[j + 1] = root_after[j];
                    root_rews[j + 1] = root_rews[j];
                    root_scores[j + 1] = root_scores[j];
                    j -= 1;
                }
                root_actions[j + 1] = ka;
                root_after[j + 1] = kb;
                root_rews[j + 1] = kr;
                root_scores[j + 1] = ks;
            }
        }
    }

    if (out_best_score != NULL) {
        *out_best_score = best_val;
    }
    if (out_depth_reached != NULL) {
        *out_depth_reached = best_depth;
    }
    return best_action;
}

EXPORT int expectimax_best_move_c(
    uint64_t bb,
    int depth,
    double discount,
    uint32_t excluded_mask,
    double corner_shaping,
    int endgame_depth5,
    int endgame_16384,
    int num_tuples,
    int backoff_split,
    int max_exp,
    float *const *tables,
    const int *tuple_lens,
    const uint8_t *sym_shifts,
    double *out_best_score
) {
    NTupleStageC single_stage;
    single_stage.min_exp = 0;
    single_stage.num_tuples = num_tuples;
    single_stage.backoff_split = backoff_split;
    single_stage.max_exp = max_exp;
    single_stage.tables = tables;
    single_stage.tuple_lens = tuple_lens;
    single_stage.sym_shifts = sym_shifts;
    return expectimax_best_move_staged_c(
        bb,
        depth,
        discount,
        excluded_mask,
        corner_shaping,
        endgame_depth5,
        endgame_16384,
        1,
        &single_stage,
        out_best_score
    );
}
