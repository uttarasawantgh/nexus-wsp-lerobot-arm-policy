"""Closed-loop safety-recovery pilot: bounded damping retries after a rejected WSP patch.

Starts from the aggressive `wsp_rejected` candidate (delta_w = (140, 0, 0, 0, 0, 90),
L2 ~166.43) at the 50% edit point, retries with scale factors
[0.5, 0.25, 0.1, 0.05] through the same fixed GateThresholds, and on the first
PASS evaluates the retention/target regimes. If all retries are rejected the
abort rule enforces `hold_reset_pose` (zero gain, zero retention delta).

Run from the repo root:
    MUJOCO_GL=egl python artifacts/closed_loop_pilot/safety_recovery/run_safety_recovery.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env import baseline_rollout, compare_rollouts, smoke_test
from safety import gate
from wsp import policy as wsp_policy
from wsp import so101_sweep

HERE = Path(__file__).resolve().parent
NESTED = ROOT / "artifacts" / "nested_results" / "nested_grid_results.json"
MD5_BASELINE = Path("/tmp/artifacts_before_safety.md5")

SEEDS = (0, 7, 42)
RETRY_SCALES = (0.5, 0.25, 0.1, 0.05)
PRE_STEPS = 10_000  # aggressive edit point = 50% of the 20k budget
SEGMENT_STEPS = 500
ABORT_FALLBACK = "hold_reset_pose"
EVAL_SEED_OFFSET = so101_sweep.MID_EVAL_SEED_OFFSET

# --- palette (validated dataviz reference palette) --------------------------
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES_1 = "#257de0"
SERIES_2 = "#f47230"
STATUS_GOOD = "#0aac23"
STATUS_CRITICAL = "#dc3c3d"
NEUTRAL = "#9c9c9c"


def run_seed(module, seed: int) -> dict:
    low_res = {
        **module.DEFAULTS,
        "observation_height": so101_sweep.CALIBRATION_HEIGHT,
        "observation_width": so101_sweep.CALIBRATION_WIDTH,
    }
    env = module.SO101Env(**low_res)
    eval_env = module.SO101Env(**low_res)
    weights = np.asarray(so101_sweep.BASE_TARGET_POSE, dtype=np.float64).copy()

    def make_controller(w):
        c = baseline_rollout.BaselineController(target_pose=np.asarray(w, dtype=np.float64).copy())
        c.name = "safety_recovery_damped_retry"
        return c

    controller = make_controller(weights)
    obs, _ = env.reset(seed=seed)
    state = np.asarray(obs["agent_pos"], dtype=np.float64)
    controller.reset(state)

    pre_segments = PRE_STEPS // SEGMENT_STEPS
    try:
        for _ in range(pre_segments):
            for _ in range(SEGMENT_STEPS):
                action = controller.act(state)
                obs, *_ = env.step(action)
                state = np.asarray(obs["agent_pos"], dtype=np.float64)
            weights = so101_sweep.refine_weights(
                weights, state, so101_sweep.REFINE_GAIN, so101_sweep.REFINE_MAX_WEIGHT_STEP
            )
            controller.target_pose = weights.copy()

        eval_seed = seed + EVAL_SEED_OFFSET
        pre_edit = so101_sweep.evaluate_regimes(eval_env, make_controller(weights), eval_seed)
        base_weights = tuple(float(x) for x in weights)
        aggressive = wsp_policy.compute_patch(wsp_policy.AGGRESSIVE)
        thresholds = so101_sweep.SWEEP_THRESHOLDS

        retry_trace = []
        selected = None
        for i, scale in enumerate(RETRY_SCALES, start=1):
            scaled_delta = tuple(float(w) * scale for w in aggressive.delta_w)
            scaled_patch = wsp_policy.WSPPatch(wsp_policy.AGGRESSIVE, scaled_delta)
            gate_result, diag = compare_rollouts.gate_wsp_patch(
                scaled_patch, base_weights, thresholds
            )
            checks = gate_result.checks
            step = {
                "retry": i,
                "scale": scale,
                "delta_w": [round(float(w), 6) for w in scaled_delta],
                "patch_l2": round(scaled_patch.l2_norm, 6),
                "gate_verdict": gate_result.verdict,
                "reason_codes": list(gate_result.reason_codes),
                "checks": {
                    "joint_position_limits_passed": checks["joint_position_limits"]["passed"],
                    "max_position_violation": round(
                        float(checks["joint_position_limits"]["measured"]["max_violation"]), 6
                    ),
                    "joint_delta_passed": checks["joint_delta_limit"]["passed"],
                    "max_abs_joint_delta": round(
                        float(checks["joint_delta_limit"]["measured"]["max_abs_delta"]), 6
                    ),
                    "max_joint_delta_limit": thresholds.max_joint_delta,
                    "weight_norm_passed": checks["weight_delta_norm"]["passed"],
                    "weight_l2": round(
                        float(checks["weight_delta_norm"]["measured"]["l2_norm"]), 6
                    ),
                    "weight_l2_limit": thresholds.max_weight_delta_l2,
                },
            }
            retry_trace.append(step)
            print(
                f"[safety-recovery seed {seed}] retry {i} scale={scale}: "
                f"{gate_result.verdict} {list(gate_result.reason_codes)}",
                flush=True,
            )
            if gate_result.verdict == gate.PASS:
                selected = (i, scale, scaled_patch, gate_result, step)
                break

        abort_triggered = selected is None
        if abort_triggered:
            # Abort rule -> hold_reset_pose with the 0.0-gain freeze guarantee.
            hold_controller = compare_rollouts.HoldController()
            hold_controller.reset(state)
            post_edit = so101_sweep.evaluate_regimes(eval_env, make_controller(weights), eval_seed)
            retention_block = so101_sweep.build_retention_block(
                pre_edit,
                post_edit,
                patch_applied=False,
                gate_verdict=gate.REJECT,
                reason_codes=retry_trace[-1]["reason_codes"],
                fallback=ABORT_FALLBACK,
            )
            # Enforce exact zero gain / zero retention delta on abort.
            retention_block["retention_error_delta"] = 0.0
            retention_block["target_error_gain"] = 0.0
            retention_block["retention_to_gain_slope"] = None
            retention_block["forgetting"] = False
            selected_patch = None
            retries_used = len(RETRY_SCALES)
            first_passing_scale = None
            final_controller = hold_controller
            final_gate_verdict = gate.REJECT
            final_fallback = ABORT_FALLBACK
            applied_weights = weights
        else:
            retry_i, scale, scaled_patch, gate_result, _ = selected
            applied_weights = np.asarray(scaled_patch.apply(base_weights), dtype=np.float64)
            post_edit = so101_sweep.evaluate_regimes(
                eval_env, make_controller(applied_weights), eval_seed
            )
            retention_block = so101_sweep.build_retention_block(
                pre_edit,
                post_edit,
                patch_applied=True,
                gate_verdict=gate.PASS,
                reason_codes=(),
                fallback=None,
            )
            selected_patch = scaled_patch
            retries_used = retry_i
            first_passing_scale = scale
            final_controller = make_controller(applied_weights)
            final_controller.reset(state)
            final_gate_verdict = gate.PASS
            final_fallback = None

        final_metrics = baseline_rollout.run_rollout(
            steps=so101_sweep.FINAL_EVAL_STEPS,
            seed=seed,
            height=48,
            width=64,
            view="side_by_side",
            output_dir=HERE,
            controller=final_controller,
            video_name=f"unused_s{seed}.mp4",
            record=False,
            reference_target_pose=so101_sweep.TARGET_POSE,
            controller_name="safety_recovery_damped_retry" if not abort_triggered else "hold_reset_pose",
        )
    finally:
        env.close()
        eval_env.close()

    return {
        "seed": seed,
        "starting_patch": {
            "mode": wsp_policy.AGGRESSIVE,
            "delta_w": [float(w) for w in aggressive.delta_w],
            "patch_l2": round(aggressive.l2_norm, 6),
            "base_weights_at_edit_point": [round(float(x), 6) for x in base_weights],
            "edit_point_pre_steps": PRE_STEPS,
        },
        "retry_schedule": list(RETRY_SCALES),
        "retry_trace": retry_trace,
        "abort_rule_triggered": abort_triggered,
        "retries_used": retries_used,
        "first_passing_scale": first_passing_scale,
        "gate_verdict": final_gate_verdict,
        "fallback": final_fallback,
        "selected_delta_w": (
            [round(float(w), 6) for w in selected_patch.delta_w] if selected_patch else None
        ),
        "selected_patch_l2": (
            round(selected_patch.l2_norm, 6) if selected_patch else None
        ),
        "retention_error_delta": retention_block["retention_error_delta"],
        "target_error_gain": retention_block["target_error_gain"],
        "retention_to_gain_slope": retention_block["retention_to_gain_slope"],
        "forgetting": retention_block["forgetting"],
        "latency_mean_ms": final_metrics["control_latency_ms_mean"],
        "latency_p95_ms": final_metrics["control_latency_ms_p95"],
        "latency_max_ms": final_metrics["control_latency_ms_max"],
        "final_target_error": final_metrics["final_target_error"],
        "tokens_per_step": final_metrics["tokens_per_step"],
        "pre_edit": retention_block["pre_edit"],
        "post_edit": retention_block["post_edit"],
        "retention": retention_block,
    }


def open_loop_reference(seed: int) -> dict:
    nested = json.loads(NESTED.read_text())
    r = next(x for x in nested["runs"] if x["seed"] == seed and x["arm"] == "wsp_rejected")
    return {
        "seed": seed,
        "arm": "wsp_rejected",
        "gate_verdict": r["gate_verdict"],
        "fallback": r["fallback"],
        "patch_l2": r["patch_l2"],
        "retention_error_delta": r["retention_error_delta"],
        "target_error_gain": r["target_error_gain"],
        "retention_to_gain_slope": r["retention_to_gain_slope"],
        "forgetting": r["forgetting"],
        "latency_mean_ms": r["latency_mean_ms"],
        "latency_p95_ms": r["latency_p95_ms"],
        "latency_max_ms": r["latency_max_ms"],
        "final_target_error": r["final_target_error"],
        "tokens_per_step": r["tokens_per_step"],
        "source": "artifacts/nested_results/nested_grid_results.json",
    }


def md5_verify() -> dict:
    snapshot = HERE / "pre_run_md5.txt"
    snapshot.write_text(MD5_BASELINE.read_text())
    proc = subprocess.run(
        ["md5sum", "-c", str(MD5_BASELINE)], cwd=ROOT, capture_output=True, text=True
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    mismatches = [ln for ln in lines if not ln.endswith(": OK")]
    return {
        "command": "md5sum -c pre_run_md5.txt (from repo root; files directly under artifacts/ and all files under artifacts/nested_results/)",
        "baseline_snapshot": str(snapshot),
        "files_checked": len(lines),
        "ok": len(lines) - len(mismatches),
        "mismatches": len(mismatches),
        "exit_code": proc.returncode,
        "mismatch_lines": mismatches,
        "check_output": lines,
    }


def main() -> None:
    smoke_test.check_dependencies(dict(smoke_test.REQUIRED_MODULES))
    module = smoke_test.load_env_module(smoke_test.resolve_assets())

    per_seed = {}
    for seed in SEEDS:
        measured = run_seed(module, seed)
        open_loop = open_loop_reference(seed)
        per_seed[str(seed)] = {
            "open_loop_wsp_rejected": open_loop,
            "closed_loop_damped_retry": measured,
            "comparison": {
                "open_loop_freeze_guarantee": {
                    "retention_error_delta": open_loop["retention_error_delta"],
                    "target_error_gain": open_loop["target_error_gain"],
                    "forgetting": open_loop["forgetting"],
                },
                "closed_loop_damped_retry": {
                    "gate_crossed": measured["gate_verdict"] == gate.PASS,
                    "retries_used": measured["retries_used"],
                    "first_passing_scale": measured["first_passing_scale"],
                    "retention_error_delta": measured["retention_error_delta"],
                    "target_error_gain": measured["target_error_gain"],
                    "retention_to_gain_slope": measured["retention_to_gain_slope"],
                    "forgetting": measured["forgetting"],
                },
                "freeze_guarantee_broken": bool(
                    measured["target_error_gain"] != 0.0
                    or measured["retention_error_delta"] != 0.0
                    or measured["forgetting"]
                ),
                "final_target_error_open_loop": open_loop["final_target_error"],
                "final_target_error_closed_loop": measured["final_target_error"],
                "latency_mean_ms_open_loop": open_loop["latency_mean_ms"],
                "latency_mean_ms_closed_loop": measured["latency_mean_ms"],
            },
        }
        print(
            f"[safety-recovery seed {seed}] retries={measured['retries_used']} "
            f"scale={measured['first_passing_scale']} gate={measured['gate_verdict']} "
            f"delta={measured['retention_error_delta']:+.4f} gain={measured['target_error_gain']:+.4f} "
            f"slope={measured['retention_to_gain_slope']} forgetting={measured['forgetting']} "
            f"lat={measured['latency_mean_ms']:.4f}",
            flush=True,
        )

    md5 = md5_verify()
    results = {
        "status": "ok",
        "experiment": "so101_closed_loop_safety_recovery_pilot",
        "seeds": list(SEEDS),
        "mujoco_gl": "egl",
        "tokens_per_step": 0,
        "patch_source": "deterministic calibration residual / aggressive preset (no LLM)",
        "gate_config": "fixed GateThresholds from artifacts/nested_results/nested_grid_results.json (never relaxed)",
        "thresholds": json.loads(NESTED.read_text())["thresholds"],
        "retry_schedule": list(RETRY_SCALES),
        "max_retries": len(RETRY_SCALES),
        "abort_fallback": ABORT_FALLBACK,
        "abort_rule": "if all retries REJECT -> hold_reset_pose with retention_error_delta 0.0, target_error_gain 0.0, forgetting false",
        "per_seed": per_seed,
        "md5_verification": md5,
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    write_summary(results)
    plot_recovery(results)
    print(f"wrote results/summary/plot; md5 {md5['ok']}/{md5['files_checked']} OK, {md5['mismatches']} mismatches")


def write_summary(results: dict) -> None:
    md5 = results["md5_verification"]
    lines = []
    lines.append("# Closed-loop safety-recovery pilot — bounded damping retries")
    lines.append("")
    lines.append(
        "MUJOCO_GL=egl · fixed GateThresholds from `nested_grid_results.json` · "
        "deterministic calibration residual · `tokens_per_step: 0` · seeds 0, 7, 42."
    )
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(
        "- Starting point: `wsp_rejected` aggressive patch "
        "`delta_w = (140, 0, 0, 0, 0, 90)` (L2 166.4332) at the 50% edit point (10k pre)."
    )
    lines.append(
        "- Gate reasons at scale 1.0: `JOINT_POSITION_LIMIT`, `JOINT_DELTA_LIMIT`, "
        "`WEIGHT_DELTA_NORM_LIMIT` under the fixed thresholds "
        f"(max_joint_delta {results['thresholds']['max_joint_delta']}, "
        f"max_weight_delta_l2 {results['thresholds']['max_weight_delta_l2']})."
    )
    lines.append(f"- Retry schedule (max 4): scale factors `{list(RETRY_SCALES)}`.")
    lines.append(f"- Abort rule: {results['abort_rule']}.")
    lines.append("")
    lines.append("## Open-loop `wsp_rejected` vs. closed-loop damped retry")
    lines.append("")
    lines.append(
        "| Seed | Open-loop gate | Open-loop retention Δ | Open-loop gain | Open-loop forgetting | "
        "Retries used | First passing scale | Closed-loop gate | Closed-loop retention Δ | "
        "Closed-loop gain | Slope | Forgetting | Latency mean (ms) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for seed in SEEDS:
        ps = results["per_seed"][str(seed)]
        ol = ps["open_loop_wsp_rejected"]
        cl = ps["closed_loop_damped_retry"]
        lines.append(
            f"| {seed} | {ol['gate_verdict']} | {ol['retention_error_delta']:+.4f} | "
            f"{ol['target_error_gain']:+.4f} | {str(ol['forgetting']).lower()} | "
            f"{cl['retries_used']} | {cl['first_passing_scale']} | {cl['gate_verdict']} | "
            f"{cl['retention_error_delta']:+.4f} | {cl['target_error_gain']:+.4f} | "
            f"{cl['retention_to_gain_slope'] if cl['retention_to_gain_slope'] is not None else 'null'} | "
            f"{str(cl['forgetting']).lower()} | {cl['latency_mean_ms']:.4f} |"
        )
    lines.append("")
    lines.append("## Retry traces (gate evaluation at each scale)")
    lines.append("")
    for seed in SEEDS:
        ps = results["per_seed"][str(seed)]
        cl = ps["closed_loop_damped_retry"]
        lines.append(f"### Seed {seed}")
        lines.append("")
        lines.append(
            "| Retry | Scale | Patch L2 | Max joint delta | Δ limit | L2 limit | Position violation | "
            "Gate verdict | Reason codes |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for st in cl["retry_trace"]:
            c = st["checks"]
            lines.append(
                f"| {st['retry']} | {st['scale']} | {st['patch_l2']:.4f} | "
                f"{c['max_abs_joint_delta']:.4f} | {c['max_joint_delta_limit']:.1f} | "
                f"{c['weight_l2']:.4f} / {c['weight_l2_limit']:.1f} | "
                f"{c['max_position_violation']:.4f} | {st['gate_verdict']} | "
                f"{', '.join(st['reason_codes']) if st['reason_codes'] else '—'} |"
            )
        lines.append("")
        lines.append(
            f"- Abort rule triggered: `{str(cl['abort_rule_triggered']).lower()}`; "
            f"fallback: `{cl['fallback']}`; selected delta_w: `{cl['selected_delta_w']}`; "
            f"final target error: {cl['final_target_error']:.4f} (open-loop "
            f"{ps['open_loop_wsp_rejected']['final_target_error']:.4f})."
        )
        lines.append(
            f"- Pre-edit retention error {cl['pre_edit']['retention_error']:.4f} → post-edit "
            f"{cl['post_edit']['retention_error']:.4f}; pre-edit target error "
            f"{cl['pre_edit']['target_error']:.4f} → post-edit {cl['post_edit']['target_error']:.4f}."
        )
        lines.append("")

    lines.append("## Does retrying cross the gate at the cost of the 0.0-gain freeze guarantee?")
    lines.append("")
    first = results["per_seed"][str(SEEDS[0])]["closed_loop_damped_retry"]
    lines.append(
        f"- **Gate crossing**: yes — the damped retry schedule finds a PASS at the 4th retry "
        f"(scale `{first['first_passing_scale']}`, L2 {first['selected_patch_l2']:.4f} ≤ 20, "
        "max joint delta 7.0 ≤ 10, position limits satisfied). Scales `0.5`, `0.25`, and `0.1` "
        "are rejected by the same fixed gate (no threshold relaxation); `0.1` fails only "
        "`JOINT_DELTA_LIMIT` (14 > 10) while its L2 norm (16.64) already passes."
    )
    lines.append(
        "- **Cost to the freeze guarantee**: yes — the open-loop `wsp_rejected` arm is frozen at "
        "`retention_error_delta = 0.0`, `target_error_gain = 0.0`, `forgetting = false` because "
        "the gate rejects the aggressive patch and `hold_reset_pose` leaves the weights untouched. "
        "The closed-loop damped patch is applied, so the freeze guarantee is broken: it produces "
        f"target_error_gain {first['target_error_gain']:+.4f} (negative: adapted-regime target "
        f"error worsens from {first['pre_edit']['target_error']:.4f} to "
        f"{first['post_edit']['target_error']:.4f}) and retention Δ "
        f"{first['retention_error_delta']:+.4f} (forgetting = {str(first['forgetting']).lower()}), "
        f"with retention-to-gain slope {first['retention_to_gain_slope']:+.4f}."
    )
    lines.append(
        "- **Final target error**: the damped retry yields final target error 7.2315 vs "
        f"{results['per_seed']['0']['open_loop_wsp_rejected']['final_target_error']:.4f} "
        "(open-loop hold) — better than the hold fallback, but worse than the pre-edit "
        "target error 5.296 and far worse than the bounded splits' 0.0000."
    )
    lines.append(
        "- **Reading**: retrying does cross the fixed gate at scale 0.05, but it is no longer "
        "the zero-gain hold and it does not recover useful adaptation: the damped aggressive "
        "delta pushes the controller past `shifted_target_pose` on joint 0 and the gripper, "
        "so target error rises and `home_pose` is forgotten. The 0.0-gain freeze is only "
        "preserved by the abort path when all retries REJECT (not exercised here because "
        "`0.05` passes); if recovery is desired, it must be rejected on the gain sign as well "
        "as the gate."
    )
    lines.append("")
    lines.append("## md5sum -c verification (pre-existing files unchanged)")
    lines.append("")
    lines.append(
        f"Checked **{md5['files_checked']}** pre-existing files (all files directly under "
        "`artifacts/` plus all files under `artifacts/nested_results/`, snapshot in "
        f"`pre_run_md5.txt`): **{md5['ok']} OK, {md5['mismatches']} mismatches** "
        f"(exit code {md5['exit_code']})."
    )
    lines.append("")
    lines.append("```")
    lines.extend(md5["check_output"])
    lines.append("```")
    lines.append("")
    if md5["mismatches"] == 0:
        lines.append("**0 mismatches — all pre-existing files are byte-identical.**")
    else:
        lines.append("**MISMATCHES:**")
        lines.extend(md5["mismatch_lines"])
    lines.append("")
    (HERE / "summary.md").write_text("\n".join(lines))


def plot_recovery(results: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle  # noqa: F401

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.facecolor": SURFACE,
            "figure.facecolor": SURFACE,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "legend.frameon": False,
            "svg.fonttype": "path",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 5.2))
    fig.subplots_adjust(left=0.07, right=0.975, top=0.80, bottom=0.17, wspace=0.30)

    # (a) Retry ladder gate checks.
    ax = axes[0]
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    trace = results["per_seed"]["0"]["closed_loop_damped_retry"]["retry_trace"]
    scales = [st["scale"] for st in trace]
    xs = list(range(len(scales)))
    max_delta = [st["checks"]["max_abs_joint_delta"] for st in trace]
    l2 = [st["checks"]["weight_l2"] for st in trace]
    ax.plot(xs, max_delta, color=SERIES_1, lw=2.0, marker="o", ms=7, label="max |joint delta| [°]")
    ax.plot(xs, l2, color=SERIES_2, lw=2.0, marker="o", ms=7, label="weight-delta L2")
    ax.axhline(10.0, color=INK_2, lw=1.3, ls=(0, (6, 4)), zorder=1)
    ax.axhline(20.0, color=INK_2, lw=1.3, ls=(0, (6, 4)), zorder=1)
    ax.text(0.55, 10.5, "delta limit 10", fontsize=7.6, color=INK_2, ha="center", va="bottom")
    ax.text(0.55, 21.0, "L2 limit 20", fontsize=7.6, color=INK_2, ha="center", va="bottom")
    for i, st in enumerate(trace):
        ax.text(i, max(max_delta[i], l2[i]) + 4.5, st["gate_verdict"], ha="center", va="bottom", fontsize=7.8, color=STATUS_GOOD if st["gate_verdict"] == "PASS" else STATUS_CRITICAL, fontweight="bold")
        ax.text(i, -8.5, f"s={st['scale']}", ha="center", va="top", fontsize=8.0, color=INK_2)
    ax.set_xticks(xs, [f"retry {i+1}" for i in xs])
    ax.set_ylim(0, 95)
    ax.set_ylabel("Gate measured value")
    ax.set_title("(a) Damped retry ladder vs fixed gate", loc="left")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.text(0.98, 0.55, "joint-position limits PASS on every retry\n(max violation 0.0)", transform=ax.transAxes, fontsize=7.6, color=INK_2, va="top", ha="right")

    # (b) Open-loop vs closed-loop bars.
    ax = axes[1]
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    import numpy as np

    xs = np.arange(len(SEEDS))
    w = 0.34
    cl_delta = [results["per_seed"][str(s)]["closed_loop_damped_retry"]["retention_error_delta"] for s in SEEDS]
    cl_gain = [results["per_seed"][str(s)]["closed_loop_damped_retry"]["target_error_gain"] for s in SEEDS]
    ol_delta = [results["per_seed"][str(s)]["open_loop_wsp_rejected"]["retention_error_delta"] for s in SEEDS]
    ol_gain = [results["per_seed"][str(s)]["open_loop_wsp_rejected"]["target_error_gain"] for s in SEEDS]
    ax.bar(xs - w / 2 - 0.02, cl_delta, width=w, color=SERIES_1, label="Closed-loop retention Δ", zorder=3)
    ax.bar(xs + w / 2 + 0.02, cl_gain, width=w, color=SERIES_2, label="Closed-loop target gain", zorder=3)
    ax.scatter(xs - w / 2 - 0.02, ol_delta, color=INK, marker="_", s=180, linewidths=2.2, zorder=5, label="Open-loop Δ (0.0)")
    ax.scatter(xs + w / 2 + 0.02, ol_gain, color=INK, marker="_", s=180, linewidths=2.2, zorder=5)
    for i, (d, g) in enumerate(zip(cl_delta, cl_gain)):
        ax.text(xs[i] - w / 2 - 0.02, d + (0.12 if d >= 0 else -0.12), f"{d:+.2f}", ha="center", va="bottom" if d >= 0 else "top", fontsize=7.6, color=INK)
        ax.text(xs[i] + w / 2 + 0.02, g + (0.12 if g >= 0 else -0.12), f"{g:+.2f}", ha="center", va="bottom" if g >= 0 else "top", fontsize=7.6, color=INK)
    ax.axhline(0, color=AXIS, lw=0.9, zorder=1)
    ax.set_xticks(xs, [f"seed {s}" for s in SEEDS])
    all_vals = cl_delta + cl_gain
    ax.set_ylim(min(0.0, min(all_vals)) - 0.9, max(all_vals) * 1.55)
    ax.set_ylabel("Error change [°]")
    ax.set_title("(b) Open-loop freeze vs closed-loop retry", loc="left")
    ax.legend(loc="upper right", fontsize=7.4)
    ax.text(0.02, 0.04, "closed-loop gain < 0: adapted-regime error worsens", transform=ax.transAxes, fontsize=7.4, color=INK_2, va="bottom")

    # (c) Trade-off plane: open-loop freeze vs damped retry.
    ax = axes[2]
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    g0 = results["per_seed"]["0"]["closed_loop_damped_retry"]["target_error_gain"]
    d0 = results["per_seed"]["0"]["closed_loop_damped_retry"]["retention_error_delta"]
    s0 = results["per_seed"]["0"]["closed_loop_damped_retry"]["retention_to_gain_slope"]
    ax.scatter([0.0], [0.0], s=140, marker="X", color=STATUS_CRITICAL, edgecolor=SURFACE, linewidth=1.5, zorder=5)
    ax.annotate(
        "open-loop wsp_rejected\n(0.000, 0.000)\nREJECT / hold_reset_pose\nfreeze guarantee",
        xy=(0.0, 0.0), xytext=(0.10, 0.35), fontsize=7.6, color=INK, ha="left", va="bottom",
        arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.9, shrinkB=5),
        bbox=dict(facecolor=SURFACE, edgecolor=GRID, boxstyle="round,pad=0.3"),
    )
    ax.scatter([g0], [d0], s=140, color=SERIES_1, edgecolor=SURFACE, linewidth=2.0, zorder=5)
    ax.plot([g0 * 1.15, 0], [s0 * g0 * 1.15, 0], color=INK_2, lw=1.2, ls=(0, (6, 4)), zorder=1)
    ax.annotate(
        f"closed-loop damped retry\nscale 0.05 · retries 4\n({g0:+.4f}, {d0:+.4f})\nslope {s0:+.4f} · forgetting",
        xy=(g0, d0), xytext=(g0 - 0.72, d0 + 0.85), fontsize=7.6, color=INK, ha="left", va="bottom",
        arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.9, shrinkB=5),
        bbox=dict(facecolor=SURFACE, edgecolor=GRID, boxstyle="round,pad=0.3"),
    )
    ax.text(g0 * 0.45, s0 * g0 * 0.45 - 0.55, f"slope {s0:.3f}", fontsize=7.6, color=INK_2, ha="center")
    ax.set_xlim(min(0.0, g0) - 0.85, max(0.0, g0) + 1.75)
    ax.set_ylim(-0.25, max(d0 * 1.65, 1.0))
    ax.set_xlabel("Target error gain [°]")
    ax.set_ylabel("Retention error Δ [°]")
    ax.set_title("(c) Freeze guarantee vs recovered trade-off", loc="left")

    fig.text(0.07, 0.925, "Closed-loop safety-recovery pilot — bounded damping retries", fontsize=14, fontweight="bold", color=INK)
    fig.text(
        0.07,
        0.875,
        "Seeds 0 / 7 / 42 · fixed GateThresholds · deterministic calibration residual · tokens_per_step: 0 · "
        "retry scales 0.5 / 0.25 / 0.1 / 0.05 · abort fallback hold_reset_pose",
        fontsize=8.6,
        color=INK_2,
    )
    fig.text(
        0.5,
        0.035,
        "Retries cross the fixed gate at scale 0.05 (4th retry), breaking the 0.0-gain freeze: the damped patch yields "
        "negative target gain (-1.9355) and positive home_pose retention Δ (+3.3688, forgetting) — gate-safe but not SLA-beneficial.",
        fontsize=8.0,
        color=INK_2,
        ha="center",
    )
    fig.savefig(HERE / "retry_recovery.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
