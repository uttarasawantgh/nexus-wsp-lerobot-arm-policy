"""Compute derived operational proxy metrics for the SO-101 nested grid.

Reads (read-only):
  - artifacts/nested_results/nested_grid_results.json
  - artifacts/closed_loop_pilot/slope_escalation/results.json
  - artifacts/nested_results/s{seed}_fixedgate_retention_5k15k_results.json (for `steps`)

Writes exclusively into artifacts/closed_loop_pilot/matrix_ops_metrics/:
  - matrix_ops.csv
  - matrix_ops_summary.json
  - assumptions.md
"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
NESTED = ROOT / "artifacts" / "nested_results" / "nested_grid_results.json"
ESCALATION = ROOT / "artifacts" / "closed_loop_pilot" / "slope_escalation" / "results.json"
MD5_BASELINE = Path("/tmp/artifacts_before_ops.md5")

SEEDS = (0, 7, 42)
ARMS = (
    ("mid_wsp_5k_15k", "5k15k"),
    ("mid_wsp_10k_10k", "10k10k"),
    ("mid_wsp_15k_5k", "15k5k"),
    ("mid_wsp_18k_2k", "18k2k"),
    ("wsp_rejected", "rejected"),
)
MAX_RETENTION_DELTA = 3.0
MIN_TARGET_GAIN = 2.0


def classify_sla_tier(gate_verdict: str, retention_delta: float | None, gain: float | None) -> str:
    if gate_verdict == "REJECT":
        return "rejected_hold"
    if retention_delta is None or retention_delta > MAX_RETENTION_DELTA:
        return "above_retention_cap"
    if gain is None or gain < MIN_TARGET_GAIN:
        return "gain_floor_conflict"
    return "full_sla_pass"


def main() -> None:
    nested = json.loads(NESTED.read_text())
    escalation = json.loads(ESCALATION.read_text())

    # steps per final-evaluation rollout, read from the per-seed sweep results.
    steps_by_seed = {}
    for seed in SEEDS:
        ps = json.loads(
            (ROOT / "artifacts" / "nested_results" / f"s{seed}_fixedgate_retention_5k15k_results.json").read_text()
        )
        steps_by_seed[seed] = int(ps["arms"]["mid_wsp_5k_15k"]["steps"])

    # hold_reset_pose reference final target error per seed (the rejected arm).
    hold_err = {}
    for seed in SEEDS:
        r = next(x for x in nested["runs"] if x["seed"] == seed and x["arm"] == "wsp_rejected")
        hold_err[seed] = float(r["final_target_error"])
        # cross-check against slope_escalation hold reference
        ref = escalation["per_seed"][str(seed)]["hold_reset_pose_reference"]
        assert abs(float(ref["final_target_error"]) - hold_err[seed]) < 1e-9

    rows = []
    cross_check = []
    for seed in SEEDS:
        steps = steps_by_seed[seed]
        for arm_name, slug in ARMS:
            r = next(x for x in nested["runs"] if x["seed"] == seed and x["arm"] == arm_name)
            delta = r["retention_error_delta"]
            gain = r["target_error_gain"]
            verdict = r["gate_verdict"]
            wall = float(r["total_wall_time_s"])
            lat_mean = float(r["latency_mean_ms"])
            final_err = float(r["final_target_error"])
            gate_throughput = 3600.0 / wall
            eligible = (
                delta is not None
                and gain is not None
                and float(delta) <= MAX_RETENTION_DELTA
                and float(gain) >= MIN_TARGET_GAIN
                and verdict == "PASS"
            )
            sla_tier = classify_sla_tier(verdict, delta, gain)
            row = {
                "seed": seed,
                "arm": arm_name,
                "slug": slug,
                "derived_proxy": "derived_proxy",
                "tokens_per_step": int(r["tokens_per_step"]),
                "gate_verdict": verdict,
                "fallback": r["fallback"] if "fallback" in r else r["fallback"],
                "patch_l2": r["patch_l2"],
                "retention_error_delta": delta,
                "target_error_gain": gain,
                "retention_to_gain_slope": r["retention_to_gain_slope"],
                "forgetting": r["forgetting"],
                "final_target_error": final_err,
                "hold_reset_final_target_error": hold_err[seed],
                "steps": steps,
                "control_latency_ms_mean": lat_mean,
                "control_latency_ms_p95": r["latency_p95_ms"],
                "control_latency_ms_max": r["latency_max_ms"],
                "total_wall_time_s": wall,
                # 1. Cycle time
                "gate_cycle_time_s": round(wall, 4),
                "control_loop_ms": round(steps * lat_mean, 4),
                # 2. Throughput
                "gate_throughput_per_hr": round(gate_throughput, 4),
                "sla_eligible_throughput_per_hr": round(gate_throughput, 4) if eligible else 0.0,
                # 3. Scrap / rework reduction proxy
                "error_reduction_vs_hold": round(hold_err[seed] - final_err, 4),
                "gate_blocked_flag": 1 if verdict == "REJECT" else 0,
                "sla_tier": sla_tier,
                "sla_eligible": bool(eligible),
            }
            rows.append(row)

            if arm_name != "wsp_rejected":
                lm = escalation["per_seed"][str(seed)]["ladder_metrics"][slug]
                cross_check.append(
                    {
                        "seed": seed,
                        "slug": slug,
                        "gate_verdict_match": lm["gate_verdict"] == verdict,
                        "retention_delta_match": abs(float(lm["retention_error_delta"]) - float(delta)) < 1e-9,
                        "target_gain_match": abs(float(lm["target_error_gain"]) - float(gain)) < 1e-9,
                        "final_target_error_match": abs(float(lm["final_target_error"]) - final_err) < 1e-9,
                        "nested_total_wall_time_s": wall,
                        "escalation_pilot_total_wall_time_s": lm["total_wall_time_s"],
                        "wall_time_note": "slope_escalation pilot ran record=False (no MP4 render); nested grid rendered all videos",
                    }
                )

    # --- CSV ---
    fieldnames = list(rows[0].keys())
    with (HERE / "matrix_ops.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    # --- md5 verification ---
    proc = subprocess.run(
        ["md5sum", "-c", str(MD5_BASELINE)], cwd=ROOT, capture_output=True, text=True
    )
    check_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    mismatches = [ln for ln in check_lines if not ln.endswith(": OK")]
    (HERE / "pre_run_md5.txt").write_text(MD5_BASELINE.read_text())
    md5 = {
        "command": "md5sum -c pre_run_md5.txt (from repo root; all pre-existing files under artifacts/ excluding this new output directory)",
        "baseline_snapshot": str(HERE / "pre_run_md5.txt"),
        "files_checked": len(check_lines),
        "ok": len(check_lines) - len(mismatches),
        "mismatches": len(mismatches),
        "exit_code": proc.returncode,
        "mismatch_lines": mismatches,
        "check_output": check_lines,
    }

    # --- summary aggregates per arm ---
    def agg(vals):
        vals = [float(v) for v in vals]
        return {
            "mean": round(sum(vals) / len(vals), 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
            "spread": round(max(vals) - min(vals), 4),
        }

    by_arm = {}
    for arm_name, slug in ARMS:
        arm_rows = [r for r in rows if r["arm"] == arm_name]
        by_arm[arm_name] = {
            "slug": slug,
            "sla_tier": sorted({r["sla_tier"] for r in arm_rows}),
            "gate_verdict": sorted({r["gate_verdict"] for r in arm_rows}),
            "gate_blocked_flag": sorted({r["gate_blocked_flag"] for r in arm_rows}),
            "gate_cycle_time_s": agg([r["gate_cycle_time_s"] for r in arm_rows]),
            "control_loop_ms": agg([r["control_loop_ms"] for r in arm_rows]),
            "gate_throughput_per_hr": agg([r["gate_throughput_per_hr"] for r in arm_rows]),
            "sla_eligible_throughput_per_hr": agg(
                [r["sla_eligible_throughput_per_hr"] for r in arm_rows]
            ),
            "error_reduction_vs_hold": agg([r["error_reduction_vs_hold"] for r in arm_rows]),
            "final_target_error": agg([r["final_target_error"] for r in arm_rows]),
            "retention_error_delta": agg([r["retention_error_delta"] for r in arm_rows]),
            "target_error_gain": agg([r["target_error_gain"] for r in arm_rows]),
        }

    summary = {
        "status": "ok",
        "artifact": "so101_matrix_ops_derived_proxy_metrics",
        "metric_class": "derived_proxy",
        "disclaimer": (
            "All values are derived benchmark proxies computed from deterministic SO-101 MuJoCo "
            "simulation runs, not live factory, throughput, or revenue telemetry."
        ),
        "sources": {
            "nested_grid_results": str(NESTED.relative_to(ROOT)),
            "slope_escalation_results": str(ESCALATION.relative_to(ROOT)),
            "per_seed_steps": "artifacts/nested_results/s{seed}_fixedgate_retention_5k15k_results.json",
        },
        "seeds": list(SEEDS),
        "arms": [slug for _, slug in ARMS],
        "tokens_per_step": 0,
        "thresholds": nested["thresholds"],
        "sla_rules": {
            "max_retention_delta": MAX_RETENTION_DELTA,
            "min_target_gain": MIN_TARGET_GAIN,
            "gate_verdict_required": "PASS",
        },
        "definitions": {
            "gate_cycle_time_s": "total_wall_time_s (one full gate/sweep cycle per arm per seed)",
            "control_loop_ms": "steps * control_latency_ms_mean, with tokens_per_step: 0",
            "gate_throughput_per_hr": "3600.0 / total_wall_time_s",
            "sla_eligible_throughput_per_hr": "gate_throughput_per_hr if retention_error_delta <= 3.0 and target_error_gain >= 2.0 and gate_verdict == 'PASS' else 0.0",
            "error_reduction_vs_hold": "hold_reset_final_target_error - final_target_error",
            "gate_blocked_flag": "1 if gate_verdict == 'REJECT' else 0",
            "sla_tier": "{full_sla_pass, gain_floor_conflict, above_retention_cap, rejected_hold}",
        },
        "rows": rows,
        "per_arm_summary": by_arm,
        "cross_check_nested_vs_slope_escalation": cross_check,
        "md5_verification": md5,
    }
    (HERE / "matrix_ops_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # --- assumptions.md ---
    lines = [
        "# Derived operational metrics — assumptions",
        "",
        "**These are `derived_proxy` metrics computed from benchmark simulation artifacts. They are "
        "NOT live factory, warehouse, revenue, or production telemetry.** Every row in "
        "`matrix_ops.csv` carries `derived_proxy = derived_proxy`.",
        "",
        "## Sources (read-only)",
        "",
        "- `artifacts/nested_results/nested_grid_results.json` — primary source for all 15 rows "
        "(3 seeds × 5 arms: `5k15k`, `10k10k`, `15k5k`, `18k2k`, `rejected`).",
        "- `artifacts/closed_loop_pilot/slope_escalation/results.json` — cross-check of bounded-split "
        "retention/gain/gate metrics and hold_reset_pose reference; its pilot wall times differ from "
        "the nested grid because the pilot ran with `record=False` (no MP4 rendering).",
        "- `artifacts/nested_results/s{seed}_fixedgate_retention_5k15k_results.json` — source of "
        "`steps` (60-step final evaluation rollout) used for `control_loop_ms`.",
        "",
        "## Metric definitions and assumptions",
        "",
        "| Metric | Formula | Assumptions / caveats |",
        "|---|---|---|",
        "| `gate_cycle_time_s` | `total_wall_time_s` | One benchmark gate cycle per arm per seed, including MuJoCo optimization + final rollout + video rendering overhead in the nested grid. Not a production takt time. |",
        "| `control_loop_ms` | `steps * control_latency_ms_mean` | `steps` = 60 final-evaluation steps; latency is controller `act()` time only with `tokens_per_step: 0` (no LLM/perception/network cost). |",
        "| `gate_throughput_per_hr` | `3600.0 / total_wall_time_s` | Theoretical single-worker cycles/hour if one gate cycle is treated as one unit; ignores parallelism, queueing, setup, and human supervision. |",
        "| `sla_eligible_throughput_per_hr` | `gate_throughput_per_hr` if `retention_error_delta <= 3.0` and `target_error_gain >= 2.0` and `gate_verdict == 'PASS'`, else `0.0` | Strict SLA gating: only `15k5k` qualifies; `rejected` has `gate_verdict == 'REJECT'` and `0.0` throughput; `baseline` is outside the requested arm set. |",
        "| `error_reduction_vs_hold` | `hold_reset_final_target_error - final_target_error` | `hold_reset_final_target_error` is the per-seed `wsp_rejected` (`hold_reset_pose`) final target error. Positive = better than the safe hold fallback; `rejected` itself is `0.0`. This is a scrap/rework-reduction *proxy* (degrees of tracking error), not measured scrap count or cost. |",
        "| `gate_blocked_flag` | `1` if `gate_verdict == 'REJECT'` else `0` | Deterministic fixed-gate verdict; only `rejected` is blocked. |",
        "| `sla_tier` | `rejected_hold` if REJECT; else `above_retention_cap` if `retention_error_delta > 3.0`; else `gain_floor_conflict` if `target_error_gain < 2.0`; else `full_sla_pass` | `5k15k` and `10k10k` are `above_retention_cap`; `15k5k` is `full_sla_pass`; `18k2k` is `gain_floor_conflict`; `rejected` is `rejected_hold`. |",
        "",
        "## Determinism and seed behavior",
        "",
        "- Retention/target/gate metrics are identical across seeds 0, 7, 42; wall-clock and latency "
        "vary slightly due to runtime timing noise, so cycle-time/throughput spreads reflect timing "
        "jitter only.",
        "- `tokens_per_step: 0` for every run (deterministic calibration-residual patch, no LLM).",
        "- Fixed `GateThresholds` are shared by every arm and seed (never relaxed).",
        "",
        "## Derived-proxy caveats",
        "",
        "- Cycle time and throughput are wall-clock proxies from a local MuJoCo run; they are not "
        "calibrated to factory line rates.",
        "- `error_reduction_vs_hold` is an error-magnitude proxy and should not be interpreted as "
        "currency savings, yield, or scrap counts.",
        "- SLA eligibility is a synthetic policy rule (`max_retention_delta = 3.0`, "
        "`min_target_gain = 2.0`, `gate_verdict == PASS`) applied to benchmark outputs.",
        "",
        "## md5sum -c verification (pre-existing files unchanged)",
        "",
        f"Checked **{md5['files_checked']}** pre-existing files under `artifacts/` (recursive, "
        f"excluding this new output directory; snapshot in `pre_run_md5.txt`): "
        f"**{md5['ok']} OK, {md5['mismatches']} mismatches** (exit code {md5['exit_code']}).",
        "",
        "```",
        *md5["check_output"],
        "```",
        "",
    ]
    if md5["mismatches"] == 0:
        lines.append("**0 mismatches — all pre-existing files are byte-identical.**")
    else:
        lines.append("**MISMATCHES:**")
        lines.extend(md5["mismatch_lines"])
    lines.append("")
    (HERE / "assumptions.md").write_text("\n".join(lines))

    print(f"wrote {len(rows)} rows; md5 {md5['ok']}/{md5['files_checked']} OK, {md5['mismatches']} mismatches")


if __name__ == "__main__":
    main()
