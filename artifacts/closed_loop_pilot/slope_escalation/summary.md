# Closed-loop split-escalation pilot — non-monotone slope

MUJOCO_GL=egl · fixed GateThresholds · deterministic calibration residual · `tokens_per_step: 0` · seeds 0, 7, 42.

## Policy configuration

- Ladder: `5k15k → 10k10k → 15k5k → 18k2k` (start at `5k15k`).
- `max_retention_delta = 3.0` (cap on `home_pose` forgetting).
- `min_target_gain = 2.0` (floor on `shifted_target_pose` adaptation).
- `abort_fallback = 'hold_reset_pose'`.
- Guards: `retention_error_delta` null → retention fail / unprobed; `|target_error_gain| <= 1e-12` → slope `null` / N/A.

## Pooled ladder metrics (mean across seeds 0/7/42)

| Split | Retention Δ | Target gain | Drop/gain slope | Final target error | Latency mean (ms) | Retention ≤ 3.0 | Gain ≥ 2.0 |
|---|---|---|---|---|---|---|---|
| 5k15k | +6.4166 | +7.4959 | +0.8560 | 0.0000 | 0.0049 | FAIL | PASS |
| 10k10k | +4.4732 | +5.0366 | +0.8881 | 0.0000 | 0.0051 | FAIL | PASS |
| 15k5k | +2.3932 | +2.8147 | +0.8503 | 0.0000 | 0.0050 | PASS | PASS |
| 18k2k | +1.3486 | +1.9500 | +0.6916 | 0.0000 | 0.0050 | PASS | FAIL |

Slope is non-monotone: `0.8560 → 0.8881 → 0.8503 → 0.6916`; the peak sits at `10k10k` (0.8881), which still violates the retention cap (4.4732 > 3.0).

## Per-seed escalation traces

### Seed 0

**Multi-metric SLA trace**

| Step | Split | Retention Δ | Target gain | Slope | Retention pass | Gain pass | Action |
|---|---|---|---|---|---|---|---|
| 1 | 5k15k | +6.4166 | +7.4959 | +0.8560 | no | yes | ESCALATE -> 10k10k |
| 2 | 10k10k | +4.4732 | +5.0366 | +0.8881 | no | yes | ESCALATE -> 15k5k |
| 3 | 15k5k | +2.3932 | +2.8147 | +0.8503 | yes | yes | SELECT (both SLAs pass) |

- SLA events: `none (no conflict on SLA path)`
- **Final selected arm: `15k5k`** (gain +2.8147, retention Δ +2.3932, slope +0.8503, final target error 0.0000).
- Forced-escalation probe to `18k2k`: `SLA_CONFLICT_GAIN_FLOOR` (gain +1.9500 < 2.0, retention Δ +1.3486 ≤ 3.0, slope +0.6916); compares last passing split `15k5k` vs `hold_reset_pose`: gain +2.8147 vs +0.0000, final error 0.0000 vs 24.5961 → prefer `15k5k`, keep `hold_reset_pose` as abort fallback.

**Naive single-threshold (step-later, no gain floor) trace**

| Step | Split | Retention Δ | Target gain | Slope | Retention pass | Action |
|---|---|---|---|---|---|---|
| 1 | 5k15k | +6.4166 | +7.4959 | +0.8560 | no | RETENTION_FAIL -> step later |
| 2 | 10k10k | +4.4732 | +5.0366 | +0.8881 | no | RETENTION_FAIL -> step later |
| 3 | 15k5k | +2.3932 | +2.8147 | +0.8503 | yes | RETENTION_PASS (step-later keeps escalating; no gain floor) |
| 4 | 18k2k | +1.3486 | +1.9500 | +0.6916 | yes | RETENTION_PASS (step-later keeps escalating; no gain floor) |

- **Naive selected arm: `18k2k`** (gain +1.9500, retention Δ +1.3486, slope +0.6916).
- Under-delivers gain floor: +1.9500 < 2.0 (shortfall 0.0500; loses 0.8647 gain vs SLA-selected `15k5k`). 10k10k slope peak 0.8881 (highest retention-to-gain efficiency) fails the retention cap (4.4732 > 3.0); naive step-later escalation keeps stepping to 18k2k, where gain 1.9500 falls below the 2.0 floor.
- Early-stop retention-only control selects `15k5k` (same as SLA here because the gain floor does not bind at 15k5k).

### Seed 7

**Multi-metric SLA trace**

| Step | Split | Retention Δ | Target gain | Slope | Retention pass | Gain pass | Action |
|---|---|---|---|---|---|---|---|
| 1 | 5k15k | +6.4166 | +7.4959 | +0.8560 | no | yes | ESCALATE -> 10k10k |
| 2 | 10k10k | +4.4732 | +5.0366 | +0.8881 | no | yes | ESCALATE -> 15k5k |
| 3 | 15k5k | +2.3932 | +2.8147 | +0.8503 | yes | yes | SELECT (both SLAs pass) |

- SLA events: `none (no conflict on SLA path)`
- **Final selected arm: `15k5k`** (gain +2.8147, retention Δ +2.3932, slope +0.8503, final target error 0.0000).
- Forced-escalation probe to `18k2k`: `SLA_CONFLICT_GAIN_FLOOR` (gain +1.9500 < 2.0, retention Δ +1.3486 ≤ 3.0, slope +0.6916); compares last passing split `15k5k` vs `hold_reset_pose`: gain +2.8147 vs +0.0000, final error 0.0000 vs 23.7593 → prefer `15k5k`, keep `hold_reset_pose` as abort fallback.

**Naive single-threshold (step-later, no gain floor) trace**

| Step | Split | Retention Δ | Target gain | Slope | Retention pass | Action |
|---|---|---|---|---|---|---|
| 1 | 5k15k | +6.4166 | +7.4959 | +0.8560 | no | RETENTION_FAIL -> step later |
| 2 | 10k10k | +4.4732 | +5.0366 | +0.8881 | no | RETENTION_FAIL -> step later |
| 3 | 15k5k | +2.3932 | +2.8147 | +0.8503 | yes | RETENTION_PASS (step-later keeps escalating; no gain floor) |
| 4 | 18k2k | +1.3486 | +1.9500 | +0.6916 | yes | RETENTION_PASS (step-later keeps escalating; no gain floor) |

- **Naive selected arm: `18k2k`** (gain +1.9500, retention Δ +1.3486, slope +0.6916).
- Under-delivers gain floor: +1.9500 < 2.0 (shortfall 0.0500; loses 0.8647 gain vs SLA-selected `15k5k`). 10k10k slope peak 0.8881 (highest retention-to-gain efficiency) fails the retention cap (4.4732 > 3.0); naive step-later escalation keeps stepping to 18k2k, where gain 1.9500 falls below the 2.0 floor.
- Early-stop retention-only control selects `15k5k` (same as SLA here because the gain floor does not bind at 15k5k).

### Seed 42

**Multi-metric SLA trace**

| Step | Split | Retention Δ | Target gain | Slope | Retention pass | Gain pass | Action |
|---|---|---|---|---|---|---|---|
| 1 | 5k15k | +6.4166 | +7.4959 | +0.8560 | no | yes | ESCALATE -> 10k10k |
| 2 | 10k10k | +4.4732 | +5.0366 | +0.8881 | no | yes | ESCALATE -> 15k5k |
| 3 | 15k5k | +2.3932 | +2.8147 | +0.8503 | yes | yes | SELECT (both SLAs pass) |

- SLA events: `none (no conflict on SLA path)`
- **Final selected arm: `15k5k`** (gain +2.8147, retention Δ +2.3932, slope +0.8503, final target error 0.0000).
- Forced-escalation probe to `18k2k`: `SLA_CONFLICT_GAIN_FLOOR` (gain +1.9500 < 2.0, retention Δ +1.3486 ≤ 3.0, slope +0.6916); compares last passing split `15k5k` vs `hold_reset_pose`: gain +2.8147 vs +0.0000, final error 0.0000 vs 24.5766 → prefer `15k5k`, keep `hold_reset_pose` as abort fallback.

**Naive single-threshold (step-later, no gain floor) trace**

| Step | Split | Retention Δ | Target gain | Slope | Retention pass | Action |
|---|---|---|---|---|---|---|
| 1 | 5k15k | +6.4166 | +7.4959 | +0.8560 | no | RETENTION_FAIL -> step later |
| 2 | 10k10k | +4.4732 | +5.0366 | +0.8881 | no | RETENTION_FAIL -> step later |
| 3 | 15k5k | +2.3932 | +2.8147 | +0.8503 | yes | RETENTION_PASS (step-later keeps escalating; no gain floor) |
| 4 | 18k2k | +1.3486 | +1.9500 | +0.6916 | yes | RETENTION_PASS (step-later keeps escalating; no gain floor) |

- **Naive selected arm: `18k2k`** (gain +1.9500, retention Δ +1.3486, slope +0.6916).
- Under-delivers gain floor: +1.9500 < 2.0 (shortfall 0.0500; loses 0.8647 gain vs SLA-selected `15k5k`). 10k10k slope peak 0.8881 (highest retention-to-gain efficiency) fails the retention cap (4.4732 > 3.0); naive step-later escalation keeps stepping to 18k2k, where gain 1.9500 falls below the 2.0 floor.
- Early-stop retention-only control selects `15k5k` (same as SLA here because the gain floor does not bind at 15k5k).

## Trade-off analysis (slope / gain / drift)

- **Drift (retention Δ)**: decreases monotonically with later edits (`+6.4166 → +4.4732 → +2.3932 → +1.3486`); `15k5k` is the first split under the 3.0 cap.
- **Gain**: also decreases with later edits (`+7.4959 → +5.0366 → +2.8147 → +1.9500`); `18k2k` drops below the 2.0 floor.
- **Slope**: non-monotone with a peak at `10k10k` (0.8881). A naive 'step later' controller without a gain floor walks to `18k2k` (lowest drift) and under-delivers gain (1.9500 < 2.0), whereas the multi-metric SLA stops at `15k5k` (gain 2.8147, drift 2.3932).
- **hold_reset_pose comparison**: fallback has zero gain and zero retention Δ but final target error 23.76–24.60 vs 0.0000 for `15k5k`, so it is strictly worse whenever a split passes both SLAs.

## md5sum -c verification (pre-existing files unchanged)

Checked **79** pre-existing files (all files directly under `artifacts/` plus all files under `artifacts/nested_results/`, snapshot in `pre_run_md5.txt`): **79 OK, 0 mismatches** (exit code 0).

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
artifacts/nested_results/nested_grid_comparison.md: OK
artifacts/nested_results/nested_grid_results.json: OK
artifacts/nested_results/plots/generate_plots.py: OK
artifacts/nested_results/plots/plots_manifest.md: OK
artifacts/nested_results/plots/retention_vs_gain_pareto.png: OK
artifacts/nested_results/plots/retention_vs_gain_pareto.svg: OK
artifacts/nested_results/plots/seed_axis_stability_and_latency.png: OK
artifacts/nested_results/plots/seed_axis_stability_and_latency.svg: OK
artifacts/nested_results/plots/split_axis_dashboard.png: OK
artifacts/nested_results/plots/split_axis_dashboard.svg: OK
artifacts/nested_results/plots/submission_hero_summary.png: OK
artifacts/nested_results/plots/submission_hero_summary.svg: OK
artifacts/nested_results/s0_fixedgate_retention_5k15k_10k10k.mp4: OK
artifacts/nested_results/s0_fixedgate_retention_5k15k_15k5k.mp4: OK
artifacts/nested_results/s0_fixedgate_retention_5k15k_18k2k.mp4: OK
artifacts/nested_results/s0_fixedgate_retention_5k15k_5k15k.mp4: OK
artifacts/nested_results/s0_fixedgate_retention_5k15k_baseline.mp4: OK
artifacts/nested_results/s0_fixedgate_retention_5k15k_latency_gain.png: OK
artifacts/nested_results/s0_fixedgate_retention_5k15k_rejected.mp4: OK
artifacts/nested_results/s0_fixedgate_retention_5k15k_results.json: OK
artifacts/nested_results/s0_fixedgate_retention_5k15k_summary.md: OK
artifacts/nested_results/s0_fixedgate_retention_5k15k_triptych.mp4: OK
artifacts/nested_results/s42_fixedgate_retention_5k15k_10k10k.mp4: OK
artifacts/nested_results/s42_fixedgate_retention_5k15k_15k5k.mp4: OK
artifacts/nested_results/s42_fixedgate_retention_5k15k_18k2k.mp4: OK
artifacts/nested_results/s42_fixedgate_retention_5k15k_5k15k.mp4: OK
artifacts/nested_results/s42_fixedgate_retention_5k15k_baseline.mp4: OK
artifacts/nested_results/s42_fixedgate_retention_5k15k_latency_gain.png: OK
artifacts/nested_results/s42_fixedgate_retention_5k15k_rejected.mp4: OK
artifacts/nested_results/s42_fixedgate_retention_5k15k_results.json: OK
artifacts/nested_results/s42_fixedgate_retention_5k15k_summary.md: OK
artifacts/nested_results/s42_fixedgate_retention_5k15k_triptych.mp4: OK
artifacts/nested_results/s7_fixedgate_retention_5k15k_10k10k.mp4: OK
artifacts/nested_results/s7_fixedgate_retention_5k15k_15k5k.mp4: OK
artifacts/nested_results/s7_fixedgate_retention_5k15k_18k2k.mp4: OK
artifacts/nested_results/s7_fixedgate_retention_5k15k_5k15k.mp4: OK
artifacts/nested_results/s7_fixedgate_retention_5k15k_baseline.mp4: OK
artifacts/nested_results/s7_fixedgate_retention_5k15k_latency_gain.png: OK
artifacts/nested_results/s7_fixedgate_retention_5k15k_rejected.mp4: OK
artifacts/nested_results/s7_fixedgate_retention_5k15k_results.json: OK
artifacts/nested_results/s7_fixedgate_retention_5k15k_summary.md: OK
artifacts/nested_results/s7_fixedgate_retention_5k15k_triptych.mp4: OK
artifacts/smoke_frame.png: OK
artifacts/smoke_preview.mp4: OK
artifacts/wsp_rejected.mp4: OK
artifacts/wsp_verified.mp4: OK
```

**0 mismatches — all pre-existing files are byte-identical.**
