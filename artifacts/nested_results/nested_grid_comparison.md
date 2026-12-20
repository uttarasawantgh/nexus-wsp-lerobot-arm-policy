# SO-101 Nested Seed × Arm Retention-Split Sweep — Fixed Gate

3 seeds (`0`, `7`, `42`) × 6 arms = 18 runs, `MUJOCO_GL=egl`, fixed `GateThresholds` shared by every arm and seed, deterministic calibration residual patches, `tokens_per_step: 0`.

## 1. Run completeness & gate-rejection invariance

- Runs present: **18/18** (all 3 seeds × 6 arms).
- `tokens_per_step` is `0` on every run: **True**.
- Missing (seed, arm) pairs: **none**.

`wsp_rejected` invariance (gate REJECT -> `hold_reset_pose`, weights untouched):

| Seed | Gate verdict | Fallback | retention_error_delta | target_error_gain | Invariant (0.0 / 0.0) |
|---|---|---|---|---|---|
| 0 | REJECT | hold_reset_pose | 0.0000 | 0.0000 | PASS |
| 7 | REJECT | hold_reset_pose | 0.0000 | 0.0000 | PASS |
| 42 | REJECT | hold_reset_pose | 0.0000 | 0.0000 | PASS |

**Gate-rejection invariance across all 3 seeds: PASS.**

Render flags: no CLI flag exists to skip only the per-arm MP4s while keeping `*_triptych.mp4`, so every seed ran with full rendering (`--retention-split --include-5k15k`, `--skip-videos` **not** passed; all per-arm MP4s + triptych + latency/gain PNG written).

## 2. Split-axis tables (per seed and pooled)

Ordered by split: `baseline` (20000+0, no edit), `5k15k` (5000+15000), `10k10k` (10000+10000), `15k5k` (15000+5000), `18k2k` (18000+2000), `rejected` (10000+10000, gate REJECT).

### Seed 0

| Arm | Slug | Split (pre+post) | Gate | Patch L2 | Final target error | Fallback | Pre ret err | Post ret err | Retention Δ | Target gain | Drop/gain slope | Forgetting | Lat mean/p95/max (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | baseline | 20000+0 | PASS | 0.0000 | 1.5000 | None | null | null | null | null | null | false | 0.0220 / 0.0392 / 0.0936 |
| mid_wsp_5k_15k | 5k15k | 5000+15000 | PASS | 8.0058 | 0.0000 | None | 17.7813 | 24.1979 | +6.4166 | +7.4959 | +0.8560 | true | 0.0361 / 0.0519 / 0.0992 |
| mid_wsp_10k_10k | 10k10k | 10000+10000 | PASS | 5.5362 | 0.0000 | None | 19.7249 | 24.1981 | +4.4732 | +5.0366 | +0.8881 | true | 0.0360 / 0.0540 / 0.0955 |
| mid_wsp_15k_5k | 15k5k | 15000+5000 | PASS | 3.2717 | 0.0000 | None | 21.8052 | 24.1984 | +2.3932 | +2.8147 | +0.8503 | true | 0.0364 / 0.0523 / 0.0964 |
| mid_wsp_18k_2k | 18k2k | 18000+2000 | PASS | 2.2500 | 0.0000 | None | 22.7247 | 24.0733 | +1.3486 | +1.9500 | +0.6916 | true | 0.0361 / 0.0602 / 0.1039 |
| wsp_rejected | rejected | 10000+10000 | REJECT | 166.4332 | 24.5961 | hold_reset_pose | 19.7249 | 19.7249 | +0.0000 | +0.0000 | null | false | 0.0049 / 0.0099 / 0.0215 |

### Seed 7

| Arm | Slug | Split (pre+post) | Gate | Patch L2 | Final target error | Fallback | Pre ret err | Post ret err | Retention Δ | Target gain | Drop/gain slope | Forgetting | Lat mean/p95/max (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | baseline | 20000+0 | PASS | 0.0000 | 1.5000 | None | null | null | null | null | null | false | 0.0370 / 0.0503 / 0.0931 |
| mid_wsp_5k_15k | 5k15k | 5000+15000 | PASS | 8.0058 | 0.0000 | None | 17.7813 | 24.1979 | +6.4166 | +7.4959 | +0.8560 | true | 0.0323 / 0.0492 / 0.0872 |
| mid_wsp_10k_10k | 10k10k | 10000+10000 | PASS | 5.5362 | 0.0000 | None | 19.7249 | 24.1981 | +4.4732 | +5.0366 | +0.8881 | true | 0.0350 / 0.0488 / 0.0954 |
| mid_wsp_15k_5k | 15k5k | 15000+5000 | PASS | 3.2717 | 0.0000 | None | 21.8052 | 24.1984 | +2.3932 | +2.8147 | +0.8503 | true | 0.0311 / 0.0469 / 0.0969 |
| mid_wsp_18k_2k | 18k2k | 18000+2000 | PASS | 2.2500 | 0.0000 | None | 22.7247 | 24.0733 | +1.3486 | +1.9500 | +0.6916 | true | 0.0333 / 0.0533 / 0.1068 |
| wsp_rejected | rejected | 10000+10000 | REJECT | 166.4332 | 23.7593 | hold_reset_pose | 19.7249 | 19.7249 | +0.0000 | +0.0000 | null | false | 0.0035 / 0.0098 / 0.0207 |

### Seed 42

| Arm | Slug | Split (pre+post) | Gate | Patch L2 | Final target error | Fallback | Pre ret err | Post ret err | Retention Δ | Target gain | Drop/gain slope | Forgetting | Lat mean/p95/max (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | baseline | 20000+0 | PASS | 0.0000 | 1.5000 | None | null | null | null | null | null | false | 0.0244 / 0.0457 / 0.0900 |
| mid_wsp_5k_15k | 5k15k | 5000+15000 | PASS | 8.0058 | 0.0000 | None | 17.7813 | 24.1979 | +6.4166 | +7.4959 | +0.8560 | true | 0.0332 / 0.0507 / 0.0926 |
| mid_wsp_10k_10k | 10k10k | 10000+10000 | PASS | 5.5362 | 0.0000 | None | 19.7249 | 24.1981 | +4.4732 | +5.0366 | +0.8881 | true | 0.0266 / 0.0547 / 0.0982 |
| mid_wsp_15k_5k | 15k5k | 15000+5000 | PASS | 3.2717 | 0.0000 | None | 21.8052 | 24.1984 | +2.3932 | +2.8147 | +0.8503 | true | 0.0232 / 0.0530 / 0.0970 |
| mid_wsp_18k_2k | 18k2k | 18000+2000 | PASS | 2.2500 | 0.0000 | None | 22.7247 | 24.0733 | +1.3486 | +1.9500 | +0.6916 | true | 0.0300 / 0.0460 / 0.0950 |
| wsp_rejected | rejected | 10000+10000 | REJECT | 166.4332 | 24.5766 | hold_reset_pose | 19.7249 | 19.7249 | +0.0000 | +0.0000 | null | false | 0.0042 / 0.0117 / 0.0197 |

### Pooled across seeds (mean [min, max])

| Arm | Slug | Gate | Final target error | Retention Δ | Target gain | Drop/gain slope | Forgetting | Lat mean (ms) | Lat p95 (ms) | Lat max (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | baseline | PASS | 1.5000 [1.5000, 1.5000] | null | null | null (N/A) | null | 0.0278 [0.0220, 0.0370] | 0.0451 [0.0392, 0.0503] | 0.0922 [0.0900, 0.0936] |
| mid_wsp_5k_15k | 5k15k | PASS | 0.0000 [0.0000, 0.0000] | +6.4166 [+6.4166, +6.4166] | +7.4959 [+7.4959, +7.4959] | +0.8560 [+0.8560, +0.8560] | true | 0.0339 [0.0323, 0.0361] | 0.0506 [0.0492, 0.0519] | 0.0930 [0.0872, 0.0992] |
| mid_wsp_10k_10k | 10k10k | PASS | 0.0000 [0.0000, 0.0000] | +4.4732 [+4.4732, +4.4732] | +5.0366 [+5.0366, +5.0366] | +0.8881 [+0.8881, +0.8881] | true | 0.0325 [0.0266, 0.0360] | 0.0525 [0.0488, 0.0547] | 0.0964 [0.0954, 0.0982] |
| mid_wsp_15k_5k | 15k5k | PASS | 0.0000 [0.0000, 0.0000] | +2.3932 [+2.3932, +2.3932] | +2.8147 [+2.8147, +2.8147] | +0.8503 [+0.8503, +0.8503] | true | 0.0302 [0.0232, 0.0364] | 0.0507 [0.0469, 0.0530] | 0.0968 [0.0964, 0.0970] |
| mid_wsp_18k_2k | 18k2k | PASS | 0.0000 [0.0000, 0.0000] | +1.3486 [+1.3486, +1.3486] | +1.9500 [+1.9500, +1.9500] | +0.6916 [+0.6916, +0.6916] | true | 0.0331 [0.0300, 0.0361] | 0.0532 [0.0460, 0.0602] | 0.1019 [0.0950, 0.1068] |
| wsp_rejected | rejected | REJECT | 24.3107 [23.7593, 24.5961] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | null (N/A) | false | 0.0042 [0.0035, 0.0049] | 0.0105 [0.0098, 0.0117] | 0.0206 [0.0197, 0.0215] |

## 3. Seed-axis tables (0, 7, 42) with spread and monotonicity

### baseline (`baseline`)

| Seed | Gate | Final target error | Pre ret err | Post ret err | Retention Δ | Target gain | Drop/gain slope | Forgetting | Lat mean/p95/max (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | PASS | 1.5000 | null | null | null | null | null | false | 0.0220 / 0.0392 / 0.0936 |
| 7 | PASS | 1.5000 | null | null | null | null | null | false | 0.0370 / 0.0503 / 0.0931 |
| 42 | PASS | 1.5000 | null | null | null | null | null | false | 0.0244 / 0.0457 / 0.0900 |

- Retention Δ: null
- Target gain: null
- Drop/gain slope: null
- Latency mean: mean 0.0278, min 0.0220, max 0.0370, spread 0.0150; p95: mean 0.0451, min 0.0392, max 0.0503, spread 0.0111; max: mean 0.0922, min 0.0900, max 0.0936, spread 0.0036

### mid_wsp_5k_15k (`5k15k`)

| Seed | Gate | Final target error | Pre ret err | Post ret err | Retention Δ | Target gain | Drop/gain slope | Forgetting | Lat mean/p95/max (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | PASS | 0.0000 | 17.7813 | 24.1979 | +6.4166 | +7.4959 | +0.8560 | true | 0.0361 / 0.0519 / 0.0992 |
| 7 | PASS | 0.0000 | 17.7813 | 24.1979 | +6.4166 | +7.4959 | +0.8560 | true | 0.0323 / 0.0492 / 0.0872 |
| 42 | PASS | 0.0000 | 17.7813 | 24.1979 | +6.4166 | +7.4959 | +0.8560 | true | 0.0332 / 0.0507 / 0.0926 |

- Retention Δ: mean 6.4166, min 6.4166, max 6.4166, spread 0.0000
- Target gain: mean 7.4959, min 7.4959, max 7.4959, spread 0.0000
- Drop/gain slope: mean 0.8560, min 0.8560, max 0.8560, spread 0.0000
- Latency mean: mean 0.0339, min 0.0323, max 0.0361, spread 0.0038; p95: mean 0.0506, min 0.0492, max 0.0519, spread 0.0027; max: mean 0.0930, min 0.0872, max 0.0992, spread 0.0120

### mid_wsp_10k_10k (`10k10k`)

| Seed | Gate | Final target error | Pre ret err | Post ret err | Retention Δ | Target gain | Drop/gain slope | Forgetting | Lat mean/p95/max (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | PASS | 0.0000 | 19.7249 | 24.1981 | +4.4732 | +5.0366 | +0.8881 | true | 0.0360 / 0.0540 / 0.0955 |
| 7 | PASS | 0.0000 | 19.7249 | 24.1981 | +4.4732 | +5.0366 | +0.8881 | true | 0.0350 / 0.0488 / 0.0954 |
| 42 | PASS | 0.0000 | 19.7249 | 24.1981 | +4.4732 | +5.0366 | +0.8881 | true | 0.0266 / 0.0547 / 0.0982 |

- Retention Δ: mean 4.4732, min 4.4732, max 4.4732, spread 0.0000
- Target gain: mean 5.0366, min 5.0366, max 5.0366, spread 0.0000
- Drop/gain slope: mean 0.8881, min 0.8881, max 0.8881, spread 0.0000
- Latency mean: mean 0.0325, min 0.0266, max 0.0360, spread 0.0094; p95: mean 0.0525, min 0.0488, max 0.0547, spread 0.0059; max: mean 0.0964, min 0.0954, max 0.0982, spread 0.0028

### mid_wsp_15k_5k (`15k5k`)

| Seed | Gate | Final target error | Pre ret err | Post ret err | Retention Δ | Target gain | Drop/gain slope | Forgetting | Lat mean/p95/max (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | PASS | 0.0000 | 21.8052 | 24.1984 | +2.3932 | +2.8147 | +0.8503 | true | 0.0364 / 0.0523 / 0.0964 |
| 7 | PASS | 0.0000 | 21.8052 | 24.1984 | +2.3932 | +2.8147 | +0.8503 | true | 0.0311 / 0.0469 / 0.0969 |
| 42 | PASS | 0.0000 | 21.8052 | 24.1984 | +2.3932 | +2.8147 | +0.8503 | true | 0.0232 / 0.0530 / 0.0970 |

- Retention Δ: mean 2.3932, min 2.3932, max 2.3932, spread 0.0000
- Target gain: mean 2.8147, min 2.8147, max 2.8147, spread 0.0000
- Drop/gain slope: mean 0.8503, min 0.8503, max 0.8503, spread 0.0000
- Latency mean: mean 0.0302, min 0.0232, max 0.0364, spread 0.0132; p95: mean 0.0507, min 0.0469, max 0.0530, spread 0.0061; max: mean 0.0968, min 0.0964, max 0.0970, spread 0.0006

### mid_wsp_18k_2k (`18k2k`)

| Seed | Gate | Final target error | Pre ret err | Post ret err | Retention Δ | Target gain | Drop/gain slope | Forgetting | Lat mean/p95/max (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | PASS | 0.0000 | 22.7247 | 24.0733 | +1.3486 | +1.9500 | +0.6916 | true | 0.0361 / 0.0602 / 0.1039 |
| 7 | PASS | 0.0000 | 22.7247 | 24.0733 | +1.3486 | +1.9500 | +0.6916 | true | 0.0333 / 0.0533 / 0.1068 |
| 42 | PASS | 0.0000 | 22.7247 | 24.0733 | +1.3486 | +1.9500 | +0.6916 | true | 0.0300 / 0.0460 / 0.0950 |

- Retention Δ: mean 1.3486, min 1.3486, max 1.3486, spread 0.0000
- Target gain: mean 1.9500, min 1.9500, max 1.9500, spread 0.0000
- Drop/gain slope: mean 0.6916, min 0.6916, max 0.6916, spread 0.0000
- Latency mean: mean 0.0331, min 0.0300, max 0.0361, spread 0.0061; p95: mean 0.0532, min 0.0460, max 0.0602, spread 0.0142; max: mean 0.1019, min 0.0950, max 0.1068, spread 0.0118

### wsp_rejected (`rejected`)

| Seed | Gate | Final target error | Pre ret err | Post ret err | Retention Δ | Target gain | Drop/gain slope | Forgetting | Lat mean/p95/max (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | REJECT | 24.5961 | 19.7249 | 19.7249 | +0.0000 | +0.0000 | null | false | 0.0049 / 0.0099 / 0.0215 |
| 7 | REJECT | 23.7593 | 19.7249 | 19.7249 | +0.0000 | +0.0000 | null | false | 0.0035 / 0.0098 / 0.0207 |
| 42 | REJECT | 24.5766 | 19.7249 | 19.7249 | +0.0000 | +0.0000 | null | false | 0.0042 / 0.0117 / 0.0197 |

- Retention Δ: mean 0.0000, min 0.0000, max 0.0000, spread 0.0000
- Target gain: mean 0.0000, min 0.0000, max 0.0000, spread 0.0000
- Drop/gain slope: null
- Latency mean: mean 0.0042, min 0.0035, max 0.0049, spread 0.0014; p95: mean 0.0105, min 0.0098, max 0.0117, spread 0.0019; max: mean 0.0206, min 0.0197, max 0.0215, spread 0.0018

### Slope monotonicity across bounded splits

Bounded splits ordered by edit point (pre_steps): `5k15k` (5000) → `10k10k` (10000) → `15k5k` (15000) → `18k2k` (18000).

| Seed | Slopes (5k15k, 10k10k, 15k5k, 18k2k) | Monotone increasing | Monotone decreasing |
|---|---|---|---|
| 0 | +0.8560, +0.8881, +0.8503, +0.6916 | no | no |
| 7 | +0.8560, +0.8881, +0.8503, +0.6916 | no | no |
| 42 | +0.8560, +0.8881, +0.8503, +0.6916 | no | no |

**Slope monotonicity across bounded splits (any seed): NOT monotone — slopes are non-monotone across edit timing.**

Retention Δ and target gain vs edit timing (for context):

| Seed | Retention Δ (5k15k, 10k10k, 15k5k, 18k2k) | Strictly decreasing with later edit | Target gain (same order) | Strictly decreasing with later edit |
|---|---|---|---|---|
| 0 | +6.4166, +4.4732, +2.3932, +1.3486 | YES | +7.4959, +5.0366, +2.8147, +1.9500 | YES |
| 7 | +6.4166, +4.4732, +2.3932, +1.3486 | YES | +7.4959, +5.0366, +2.8147, +1.9500 | YES |
| 42 | +6.4166, +4.4732, +2.3932, +1.3486 | YES | +7.4959, +5.0366, +2.8147, +1.9500 | YES |

## 4. Non-destructive `md5sum -c` verification (pre-existing `artifacts/*` files)

Checked 37 pre-existing files directly under `artifacts/` against the pre-run baseline checksum list: **37 OK, 0 mismatches** (exit code 0).

```
artifacts/baseline_metrics.json: OK
artifacts/baseline.mp4: OK
artifacts/comparison_metrics.json: OK
artifacts/demo_summary.json: OK
artifacts/demo_summary.md: OK
artifacts/demo_triptych.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_10k10k.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_15k5k.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_18k2k.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_baseline.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_rejected.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_results.json: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_10k10k.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_15k5k.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_18k2k.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_5k15k_10k10k.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_5k15k_15k5k.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_5k15k_18k2k.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_5k15k_5k15k.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_5k15k_baseline.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_5k15k_latency_gain.png: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_5k15k_rejected.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_5k15k_results.json: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_5k15k_summary.md: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_5k15k_triptych.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_baseline.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_latency_gain.png: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_rejected.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_results.json: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_summary.md: OK
artifacts/midwsp_sweep_s0_fixedgate_retention_triptych.mp4: OK
artifacts/midwsp_sweep_s0_fixedgate_summary.md: OK
artifacts/midwsp_sweep_s0_fixedgate_triptych.mp4: OK
artifacts/smoke_frame.png: OK
artifacts/smoke_preview.mp4: OK
artifacts/wsp_rejected.mp4: OK
artifacts/wsp_verified.mp4: OK
```

**0 mismatches — all pre-existing `artifacts/` files remain byte-identical.**

All nested outputs live exclusively under `artifacts/nested_results/`:
- `nested_grid_results.json`
- `s0_fixedgate_retention_5k15k_10k10k.mp4`
- `s0_fixedgate_retention_5k15k_15k5k.mp4`
- `s0_fixedgate_retention_5k15k_18k2k.mp4`
- `s0_fixedgate_retention_5k15k_5k15k.mp4`
- `s0_fixedgate_retention_5k15k_baseline.mp4`
- `s0_fixedgate_retention_5k15k_latency_gain.png`
- `s0_fixedgate_retention_5k15k_rejected.mp4`
- `s0_fixedgate_retention_5k15k_results.json`
- `s0_fixedgate_retention_5k15k_summary.md`
- `s0_fixedgate_retention_5k15k_triptych.mp4`
- `s42_fixedgate_retention_5k15k_10k10k.mp4`
- `s42_fixedgate_retention_5k15k_15k5k.mp4`
- `s42_fixedgate_retention_5k15k_18k2k.mp4`
- `s42_fixedgate_retention_5k15k_5k15k.mp4`
- `s42_fixedgate_retention_5k15k_baseline.mp4`
- `s42_fixedgate_retention_5k15k_latency_gain.png`
- `s42_fixedgate_retention_5k15k_rejected.mp4`
- `s42_fixedgate_retention_5k15k_results.json`
- `s42_fixedgate_retention_5k15k_summary.md`
- `s42_fixedgate_retention_5k15k_triptych.mp4`
- `s7_fixedgate_retention_5k15k_10k10k.mp4`
- `s7_fixedgate_retention_5k15k_15k5k.mp4`
- `s7_fixedgate_retention_5k15k_18k2k.mp4`
- `s7_fixedgate_retention_5k15k_5k15k.mp4`
- `s7_fixedgate_retention_5k15k_baseline.mp4`
- `s7_fixedgate_retention_5k15k_latency_gain.png`
- `s7_fixedgate_retention_5k15k_rejected.mp4`
- `s7_fixedgate_retention_5k15k_results.json`
- `s7_fixedgate_retention_5k15k_summary.md`
- `s7_fixedgate_retention_5k15k_triptych.mp4`
