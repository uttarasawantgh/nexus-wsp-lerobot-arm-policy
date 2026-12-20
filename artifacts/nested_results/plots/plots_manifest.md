# Nested-grid plots manifest

Source data: `artifacts/nested_results/nested_grid_results.json`
(18 runs = seeds 0, 7, 42 × arms `baseline`, `mid_wsp_5k_15k`, `mid_wsp_10k_10k`,
`mid_wsp_15k_5k`, `mid_wsp_18k_2k`, `wsp_rejected`; fixed `GateThresholds`,
deterministic calibration residual, `tokens_per_step: 0`).

All figures are written as 300-DPI PNG + vector SVG into
`artifacts/nested_results/plots/` by `generate_plots.py` in this folder.
Palette: validated light-mode reference palette (ordinal blue ramp
`#84b9f3 → #519ced → #257de0 → #0f4a96` for bounded splits ordered by edit
point, categorical blue `#257de0` / orange `#f47230` for the two-series bars,
status critical `#dc3c3d` for `wsp_rejected`, neutral `#9c9c9c` for baseline).

## Charts and exact source fields

| File (`.png` + `.svg`) | What it shows | Source fields in `nested_grid_results.json` |
|---|---|---|
| `retention_vs_gain_pareto` | Scatter/trajectory of the 4 bounded splits, dashed slope references 0.69 / 0.85 / 0.89, `wsp_rejected` callout at origin, baseline-unprobed note | `runs[].arm`, `runs[].target_error_gain`, `runs[].retention_error_delta`, `runs[].retention_to_gain_slope` (seed 0; identical across seeds), `runs[].gate_verdict`, `runs[].fallback` |
| `split_axis_dashboard` | 2×2 panels: (a) `patch_l2` with broken/annotated axis (rejected 166.43 clipped), (b) `final_target_error` mean with min–max whisker, (c) grouped `retention_error_delta` vs `target_error_gain`, (d) `retention_to_gain_slope` with non-monotonicity callout at 10k10k and null/N/A guards | `runs[].patch_l2`, `runs[].final_target_error`, `runs[].retention_error_delta`, `runs[].target_error_gain`, `runs[].retention_to_gain_slope`, `runs[].arm` |
| `seed_axis_stability_and_latency` | (a) heatmap of `latency_mean_ms` for 6 arms × 3 seeds, sub-0.1 ms note and lower rejected hold latency; (b) zero-spread invariance callout (`retention_error_delta`, `target_error_gain`, `retention_to_gain_slope`) and `total_wall_time_s` per seed | `runs[].latency_mean_ms`, `runs[].seed`, `runs[].retention_error_delta`, `runs[].target_error_gain`, `runs[].retention_to_gain_slope`, `runs[].total_wall_time_s` |
| `submission_hero_summary` | 16:9 slide-ready hero: 5k15k → 18k2k forgetting-vs-gain curve, `wsp_rejected` invariance badge (`tokens_per_step: 0`, `retention_error_delta: 0.0`, `target_error_gain: 0.0`), grid coverage (18/18 runs) and footer provenance | `runs[].target_error_gain`, `runs[].retention_error_delta`, `runs[].retention_to_gain_slope`, `runs[].gate_verdict`, `runs[].fallback`, `runs[].tokens_per_step` |

Seed totals for the wall-clock annotation: seed 0 = 230.8 s, seed 7 = 230.2 s, seed 42 = 230.3 s.

## Zero-gain / null guards applied

- `retention_to_gain_slope` is `null` whenever `abs(target_error_gain) <= 1e-12`
  (drawn as "null / N/A" text, never as a zero-height bar or zero value):
  - `baseline`: retention block is `null` (no pre/post edit point, unprobed) →
    `retention_error_delta`, `target_error_gain`, and slope are all `null`;
    shown as "retention: null (unprobed)" / "null / N/A (retention null)".
  - `wsp_rejected`: gate REJECT → `hold_reset_pose`; weights unchanged so
    `retention_error_delta = 0.0`, `target_error_gain = 0.0`, slope `null`
    (guard triggered: `|0.0| <= 1e-12`). Shown as explicit 0.0 labels and the
    origin callout, not as bars.
- `patch_l2 = 0.0` on `baseline` is labeled `0.00` (no bar).
- `final_target_error = 0.0` on the bounded arms is labeled `0.00` (no bar);
  `wsp_rejected` shows the per-seed min–max whisker (23.76–24.60).
- Non-monotone slope sequence (0.8560 → 0.8881 → 0.8503 → 0.6916) is
  explicitly annotated rather than smoothed or implied to be monotone.

## Which figure fits the 60-second buildathon video best

**`submission_hero_summary.png`** — it is a single 16:9 slide-ready frame that
carries the whole story in one glance (forgetting–gain curve + `wsp_rejected`
invariance badge + 18/18 run provenance), so it works as the closing title card
or a 5-second hold. Pair it with `retention_vs_gain_pareto.png` if a second
beat is available to show the slope references and the unprobed-baseline note.
