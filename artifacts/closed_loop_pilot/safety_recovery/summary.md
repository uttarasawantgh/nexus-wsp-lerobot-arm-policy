# Closed-loop safety-recovery pilot — bounded damping retries

MUJOCO_GL=egl · fixed GateThresholds from `nested_grid_results.json` · deterministic calibration residual · `tokens_per_step: 0` · seeds 0, 7, 42.

## Setup

- Starting point: `wsp_rejected` aggressive patch `delta_w = (140, 0, 0, 0, 0, 90)` (L2 166.4332) at the 50% edit point (10k pre).
- Gate reasons at scale 1.0: `JOINT_POSITION_LIMIT`, `JOINT_DELTA_LIMIT`, `WEIGHT_DELTA_NORM_LIMIT` under the fixed thresholds (max_joint_delta 10.0, max_weight_delta_l2 20.0).
- Retry schedule (max 4): scale factors `[0.5, 0.25, 0.1, 0.05]`.
- Abort rule: if all retries REJECT -> hold_reset_pose with retention_error_delta 0.0, target_error_gain 0.0, forgetting false.

## Open-loop `wsp_rejected` vs. closed-loop damped retry

| Seed | Open-loop gate | Open-loop retention Δ | Open-loop gain | Open-loop forgetting | Retries used | First passing scale | Closed-loop gate | Closed-loop retention Δ | Closed-loop gain | Slope | Forgetting | Latency mean (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | REJECT | +0.0000 | +0.0000 | false | 4 | 0.05 | PASS | +3.3688 | -1.9355 | -1.7405 | true | 0.0047 |
| 7 | REJECT | +0.0000 | +0.0000 | false | 4 | 0.05 | PASS | +3.3688 | -1.9355 | -1.7405 | true | 0.0048 |
| 42 | REJECT | +0.0000 | +0.0000 | false | 4 | 0.05 | PASS | +3.3688 | -1.9355 | -1.7405 | true | 0.0048 |

## Retry traces (gate evaluation at each scale)

### Seed 0

| Retry | Scale | Patch L2 | Max joint delta | Δ limit | L2 limit | Position violation | Gate verdict | Reason codes |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.5 | 83.2166 | 70.0000 | 10.0 | 83.2166 / 20.0 | 0.0000 | REJECT | JOINT_DELTA_LIMIT, WEIGHT_DELTA_NORM_LIMIT |
| 2 | 0.25 | 41.6083 | 35.0000 | 10.0 | 41.6083 / 20.0 | 0.0000 | REJECT | JOINT_DELTA_LIMIT, WEIGHT_DELTA_NORM_LIMIT |
| 3 | 0.1 | 16.6433 | 14.0000 | 10.0 | 16.6433 / 20.0 | 0.0000 | REJECT | JOINT_DELTA_LIMIT |
| 4 | 0.05 | 8.3217 | 7.0000 | 10.0 | 8.3217 / 20.0 | 0.0000 | PASS | — |

- Abort rule triggered: `false`; fallback: `None`; selected delta_w: `[7.0, 0.0, 0.0, 0.0, 0.0, 4.5]`; final target error: 7.2315 (open-loop 24.5961).
- Pre-edit retention error 19.7249 → post-edit 23.0937; pre-edit target error 5.2960 → post-edit 7.2315.

### Seed 7

| Retry | Scale | Patch L2 | Max joint delta | Δ limit | L2 limit | Position violation | Gate verdict | Reason codes |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.5 | 83.2166 | 70.0000 | 10.0 | 83.2166 / 20.0 | 0.0000 | REJECT | JOINT_DELTA_LIMIT, WEIGHT_DELTA_NORM_LIMIT |
| 2 | 0.25 | 41.6083 | 35.0000 | 10.0 | 41.6083 / 20.0 | 0.0000 | REJECT | JOINT_DELTA_LIMIT, WEIGHT_DELTA_NORM_LIMIT |
| 3 | 0.1 | 16.6433 | 14.0000 | 10.0 | 16.6433 / 20.0 | 0.0000 | REJECT | JOINT_DELTA_LIMIT |
| 4 | 0.05 | 8.3217 | 7.0000 | 10.0 | 8.3217 / 20.0 | 0.0000 | PASS | — |

- Abort rule triggered: `false`; fallback: `None`; selected delta_w: `[7.0, 0.0, 0.0, 0.0, 0.0, 4.5]`; final target error: 7.2315 (open-loop 23.7593).
- Pre-edit retention error 19.7249 → post-edit 23.0937; pre-edit target error 5.2960 → post-edit 7.2315.

### Seed 42

| Retry | Scale | Patch L2 | Max joint delta | Δ limit | L2 limit | Position violation | Gate verdict | Reason codes |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.5 | 83.2166 | 70.0000 | 10.0 | 83.2166 / 20.0 | 0.0000 | REJECT | JOINT_DELTA_LIMIT, WEIGHT_DELTA_NORM_LIMIT |
| 2 | 0.25 | 41.6083 | 35.0000 | 10.0 | 41.6083 / 20.0 | 0.0000 | REJECT | JOINT_DELTA_LIMIT, WEIGHT_DELTA_NORM_LIMIT |
| 3 | 0.1 | 16.6433 | 14.0000 | 10.0 | 16.6433 / 20.0 | 0.0000 | REJECT | JOINT_DELTA_LIMIT |
| 4 | 0.05 | 8.3217 | 7.0000 | 10.0 | 8.3217 / 20.0 | 0.0000 | PASS | — |

- Abort rule triggered: `false`; fallback: `None`; selected delta_w: `[7.0, 0.0, 0.0, 0.0, 0.0, 4.5]`; final target error: 7.2315 (open-loop 24.5766).
- Pre-edit retention error 19.7249 → post-edit 23.0937; pre-edit target error 5.2960 → post-edit 7.2315.

## Does retrying cross the gate at the cost of the 0.0-gain freeze guarantee?

- **Gate crossing**: yes — the damped retry schedule finds a PASS at the 4th retry (scale `0.05`, L2 8.3217 ≤ 20, max joint delta 7.0 ≤ 10, position limits satisfied). Scales `0.5`, `0.25`, and `0.1` are rejected by the same fixed gate (no threshold relaxation); `0.1` fails only `JOINT_DELTA_LIMIT` (14 > 10) while its L2 norm (16.64) already passes.
- **Cost to the freeze guarantee**: yes — the open-loop `wsp_rejected` arm is frozen at `retention_error_delta = 0.0`, `target_error_gain = 0.0`, `forgetting = false` because the gate rejects the aggressive patch and `hold_reset_pose` leaves the weights untouched. The closed-loop damped patch is applied, so the freeze guarantee is broken: it produces target_error_gain -1.9355 (negative: adapted-regime target error worsens from 5.2960 to 7.2315) and retention Δ +3.3688 (forgetting = true), with retention-to-gain slope -1.7405.
- **Final target error**: the damped retry yields final target error 7.2315 vs 24.5961 (open-loop hold) — better than the hold fallback, but worse than the pre-edit target error 5.296 and far worse than the bounded splits' 0.0000.
- **Reading**: retrying does cross the fixed gate at scale 0.05, but it is no longer the zero-gain hold and it does not recover useful adaptation: the damped aggressive delta pushes the controller past `shifted_target_pose` on joint 0 and the gripper, so target error rises and `home_pose` is forgotten. The 0.0-gain freeze is only preserved by the abort path when all retries REJECT (not exercised here because `0.05` passes); if recovery is desired, it must be rejected on the gain sign as well as the gate.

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
