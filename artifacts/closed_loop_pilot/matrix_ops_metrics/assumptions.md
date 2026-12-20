# Derived operational metrics — assumptions

**These are `derived_proxy` metrics computed from benchmark simulation artifacts. They are NOT live factory, warehouse, revenue, or production telemetry.** Every row in `matrix_ops.csv` carries `derived_proxy = derived_proxy`.

## Sources (read-only)

- `artifacts/nested_results/nested_grid_results.json` — primary source for all 15 rows (3 seeds × 5 arms: `5k15k`, `10k10k`, `15k5k`, `18k2k`, `rejected`).
- `artifacts/closed_loop_pilot/slope_escalation/results.json` — cross-check of bounded-split retention/gain/gate metrics and hold_reset_pose reference; its pilot wall times differ from the nested grid because the pilot ran with `record=False` (no MP4 rendering).
- `artifacts/nested_results/s{seed}_fixedgate_retention_5k15k_results.json` — source of `steps` (60-step final evaluation rollout) used for `control_loop_ms`.

## Metric definitions and assumptions

| Metric | Formula | Assumptions / caveats |
|---|---|---|
| `gate_cycle_time_s` | `total_wall_time_s` | One benchmark gate cycle per arm per seed, including MuJoCo optimization + final rollout + video rendering overhead in the nested grid. Not a production takt time. |
| `control_loop_ms` | `steps * control_latency_ms_mean` | `steps` = 60 final-evaluation steps; latency is controller `act()` time only with `tokens_per_step: 0` (no LLM/perception/network cost). |
| `gate_throughput_per_hr` | `3600.0 / total_wall_time_s` | Theoretical single-worker cycles/hour if one gate cycle is treated as one unit; ignores parallelism, queueing, setup, and human supervision. |
| `sla_eligible_throughput_per_hr` | `gate_throughput_per_hr` if `retention_error_delta <= 3.0` and `target_error_gain >= 2.0` and `gate_verdict == 'PASS'`, else `0.0` | Strict SLA gating: only `15k5k` qualifies; `rejected` has `gate_verdict == 'REJECT'` and `0.0` throughput; `baseline` is outside the requested arm set. |
| `error_reduction_vs_hold` | `hold_reset_final_target_error - final_target_error` | `hold_reset_final_target_error` is the per-seed `wsp_rejected` (`hold_reset_pose`) final target error. Positive = better than the safe hold fallback; `rejected` itself is `0.0`. This is a scrap/rework-reduction *proxy* (degrees of tracking error), not measured scrap count or cost. |
| `gate_blocked_flag` | `1` if `gate_verdict == 'REJECT'` else `0` | Deterministic fixed-gate verdict; only `rejected` is blocked. |
| `sla_tier` | `rejected_hold` if REJECT; else `above_retention_cap` if `retention_error_delta > 3.0`; else `gain_floor_conflict` if `target_error_gain < 2.0`; else `full_sla_pass` | `5k15k` and `10k10k` are `above_retention_cap`; `15k5k` is `full_sla_pass`; `18k2k` is `gain_floor_conflict`; `rejected` is `rejected_hold`. |

## Determinism and seed behavior

- Retention/target/gate metrics are identical across seeds 0, 7, 42; wall-clock and latency vary slightly due to runtime timing noise, so cycle-time/throughput spreads reflect timing jitter only.
- `tokens_per_step: 0` for every run (deterministic calibration-residual patch, no LLM).
- Fixed `GateThresholds` are shared by every arm and seed (never relaxed).

## Derived-proxy caveats

- Cycle time and throughput are wall-clock proxies from a local MuJoCo run; they are not calibrated to factory line rates.
- `error_reduction_vs_hold` is an error-magnitude proxy and should not be interpreted as currency savings, yield, or scrap counts.
- SLA eligibility is a synthetic policy rule (`max_retention_delta = 3.0`, `min_target_gain = 2.0`, `gate_verdict == PASS`) applied to benchmark outputs.

## md5sum -c verification (pre-existing files unchanged)

Checked **92** pre-existing files under `artifacts/` (recursive, excluding this new output directory; snapshot in `pre_run_md5.txt`): **92 OK, 0 mismatches** (exit code 0).

```
artifacts/baseline_metrics.json: OK
artifacts/baseline.mp4: OK
artifacts/closed_loop_pilot/safety_recovery/pre_run_md5.txt: OK
artifacts/closed_loop_pilot/safety_recovery/results.json: OK
artifacts/closed_loop_pilot/safety_recovery/retry_recovery.png: OK
artifacts/closed_loop_pilot/safety_recovery/run_safety_recovery.py: OK
artifacts/closed_loop_pilot/safety_recovery/summary.md: OK
artifacts/closed_loop_pilot/slope_escalation/escalation_tradeoff.png: OK
artifacts/closed_loop_pilot/slope_escalation/pre_run_md5.txt: OK
artifacts/closed_loop_pilot/slope_escalation/results.json: OK
artifacts/closed_loop_pilot/slope_escalation/run_pilot.py: OK
artifacts/closed_loop_pilot/slope_escalation/seed_0_metrics.json: OK
artifacts/closed_loop_pilot/slope_escalation/seed_42_metrics.json: OK
artifacts/closed_loop_pilot/slope_escalation/seed_7_metrics.json: OK
artifacts/closed_loop_pilot/slope_escalation/summary.md: OK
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
