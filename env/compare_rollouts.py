"""WSP comparison runner for the SO-101 MuJoCo tabletop environment.

Evaluates WSP patches through ``safety/gate.py`` before execution and records:

- ``artifacts/baseline.mp4`` (plus ``baseline_metrics.json``): unedited,
  under-compensated controller with a clear shortfall on the shifted target
- ``artifacts/wsp_rejected.mp4``: aggressive patch REJECTed -> safe hold fallback
- ``artifacts/wsp_verified.mp4``: bounded patch PASSed -> applied to the controller
- ``artifacts/demo_triptych.mp4``: labeled Baseline | Rejected | Verified video
- ``artifacts/comparison_metrics.json``: full unified metrics for all three runs
- ``artifacts/demo_summary.json`` + ``demo_summary.md``: concise summary

Run from the repo root:

    python env/compare_rollouts.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env import baseline_rollout, smoke_test
from safety import gate
from wsp import policy as wsp_policy

DEFAULT_STEPS = baseline_rollout.DEFAULT_STEPS
DEFAULT_OUTPUT_DIR = smoke_test.REPO_ROOT / "artifacts"
# Desired shifted target pose, and the unadapted controller target it is scored against.
TARGET_POSE = baseline_rollout.TARGET_POSE
BASE_TARGET_POSE = baseline_rollout.BASELINE_TARGET_POSE
# Gate bounds for weight-space patches: the patch moves the controller's target
# weights from BASE_TARGET_POSE to BASE_TARGET_POSE + delta_w in one update, so
# the weight-space delta (max 7.5, L2 ~10.3 for the bounded patch) must fit.
COMPARISON_THRESHOLDS = gate.GateThresholds(max_joint_delta=10.0, max_weight_delta_l2=20.0)
CALIBRATION_STEPS = baseline_rollout.DEFAULT_STEPS
CALIBRATION_HEIGHT = 48  # Physics does not depend on observation resolution.
CALIBRATION_WIDTH = 64

PANEL_LABELS = ("Baseline", "WSP Rejected (Gate Hold)", "WSP Verified")
RUN_LABELS = {
    "baseline": "Baseline",
    "wsp_rejected": "WSP Rejected (Gate Hold)",
    "wsp_verified": "WSP Verified",
}
_FONT_PATHS = {
    True: (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ),
    False: (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ),
}


class HoldController:
    """Safe fallback: hold the reset pose so the arm makes no motion."""

    name = "safe_fallback_hold"

    def __init__(self) -> None:
        self._pose: np.ndarray | None = None

    def reset(self, joint_state: Sequence[float]) -> None:
        self._pose = np.asarray(joint_state, dtype=np.float64).copy()

    def act(self, joint_state: Sequence[float]) -> np.ndarray:
        if self._pose is None:
            self.reset(joint_state)
        return self._pose.copy()


def gate_wsp_patch(
    patch: wsp_policy.WSPPatch,
    base_target_pose: Sequence[float] = BASE_TARGET_POSE,
    thresholds: gate.GateThresholds = COMPARISON_THRESHOLDS,
) -> tuple[gate.GateResult, dict]:
    """Evaluate a WSP patch as a controller-target change through the safety gate.

    The candidate joint targets are ``base_target_pose + delta_w`` and the
    current joint positions are the unadapted controller target, so the gate's
    delta check measures the per-step change requested by the patch itself.
    """
    candidate_targets = patch.apply(base_target_pose)
    candidate = gate.CandidatePatch(joint_targets=candidate_targets, weight_delta=patch.delta_w)
    result = gate.evaluate_patch(candidate, base_target_pose, thresholds)
    diagnostics = {
        "mode": patch.mode,
        "delta_w": [float(w) for w in patch.delta_w],
        "delta_l2_norm": patch.l2_norm,
        "max_abs_joint_delta": max((abs(float(w)) for w in patch.delta_w), default=0.0),
        "nonzero_weights": patch.nonzero_count,
        "num_weights": len(patch.delta_w),
        "base_target_pose": [float(x) for x in base_target_pose],
        "candidate_joint_targets": [float(x) for x in candidate_targets],
        "thresholds": {
            "joint_pos_min": list(thresholds.joint_pos_min),
            "joint_pos_max": list(thresholds.joint_pos_max),
            "max_joint_delta": thresholds.max_joint_delta,
            "max_weight_delta_l2": thresholds.max_weight_delta_l2,
        },
    }
    return result, diagnostics


def measure_calibration_residual(
    module, seed: int = 0, steps: int = CALIBRATION_STEPS
) -> tuple[float, ...]:
    """Run the baseline controller without recording; return ``desired_target - settled_state``."""
    env = module.SO101Env(
        **{
            **module.DEFAULTS,
            "observation_height": CALIBRATION_HEIGHT,
            "observation_width": CALIBRATION_WIDTH,
        }
    )
    controller = baseline_rollout.BaselineController()
    try:
        obs, _ = env.reset(seed=seed)
        state = np.asarray(obs["agent_pos"], dtype=np.float64)
        controller.reset(state)
        for _ in range(steps):
            obs, *_ = env.step(controller.act(state))
            state = np.asarray(obs["agent_pos"], dtype=np.float64)
    finally:
        env.close()
    return tuple(float(x) for x in (np.asarray(TARGET_POSE) - state))


def _load_font(size: int, bold: bool):
    from PIL import ImageFont

    for path in _FONT_PATHS[bold]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Older Pillow without sized default font.
        return ImageFont.load_default()


def compose_triptych(
    video_paths: Sequence[str | Path],
    labels: Sequence[str],
    subtitles: Sequence[str],
    output_path: str | Path,
    panel_width: int,
    fps: int = 30,
) -> Path:
    """Combine three side-by-side videos (front-camera panels) with text labels."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    if not (len(video_paths) == len(labels) == len(subtitles) == 3):
        raise ValueError("compose_triptych needs exactly three videos, labels and subtitles")
    readers = [imageio.get_reader(str(path), format="ffmpeg") for path in video_paths]
    writer = None
    try:
        counts = [reader.count_frames() for reader in readers]
        n_frames = min(counts)
        if n_frames <= 0:
            raise ValueError(f"triptych inputs have no frames: {counts}")
        first = readers[0].get_data(0)
        panel_h = int(first.shape[0])
        if first.shape[1] < panel_width:
            raise ValueError(f"panel_width {panel_width} exceeds video width {first.shape[1]}")
        scale = min(1.0, panel_h / 480.0)
        label_size = max(8, int(round(26 * scale)))
        sub_size = max(6, int(round(15 * scale)))
        pad = max(2, int(round(12 * scale)))
        band_h = min(panel_h, pad + label_size + 2 + sub_size + pad)
        font_label = _load_font(label_size, bold=True)
        font_sub = _load_font(sub_size, bold=False)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(
            output_path, fps=fps, codec="libx264", quality=8, macro_block_size=1
        )
        for i in range(n_frames):
            panels = []
            for reader, label, subtitle in zip(readers, labels, subtitles):
                frame = np.asarray(reader.get_data(i)[:, :panel_width, :3], dtype=np.uint8)
                img = Image.fromarray(frame)
                draw = ImageDraw.Draw(img)
                draw.rectangle([0, 0, panel_width, band_h], fill=(24, 24, 28))
                draw.text((pad, pad), label, fill=(255, 255, 255), font=font_label)
                draw.text(
                    (pad, pad + label_size + 2), subtitle, fill=(205, 218, 235), font=font_sub
                )
                panels.append(np.asarray(img, dtype=np.uint8))
            writer.append_data(np.concatenate(panels, axis=1))
        return output_path
    finally:
        for reader in readers:
            reader.close()
        if writer is not None:
            writer.close()


def build_demo_summary(
    metrics: dict, output_dir: str | Path = DEFAULT_OUTPUT_DIR, record: bool = True
) -> dict:
    """Build the concise demo summary from unified comparison metrics."""
    out = Path(output_dir)
    b, r, v = metrics["baseline"], metrics["wsp_rejected"], metrics["wsp_verified"]
    b_err, v_err = float(b["final_target_error"]), float(v["final_target_error"])
    reduction = round(b_err - v_err, 4)
    summary = {
        "title": "SO-101 WSP before/after demo summary",
        "seed": metrics["seed"],
        "steps": metrics["steps"],
        "fps": metrics["fps"],
        "tokens_per_step": 0,
        "target_pose": metrics["target_pose"],
        "before_after": {
            "baseline_final_target_error": b_err,
            "wsp_verified_final_target_error": v_err,
            "absolute_error_reduction": reduction,
            "error_reduction_pct": round(100.0 * (b_err - v_err) / b_err, 2) if b_err > 0 else 0.0,
            "improvement_factor": round(b_err / v_err, 2) if v_err > 0 else None,
            "baseline_max_joint_delta": b["max_joint_delta"],
            "wsp_verified_max_joint_delta": v["max_joint_delta"],
            "baseline_delta_l2_norm": b["delta_l2_norm"],
            "wsp_verified_delta_l2_norm": v["delta_l2_norm"],
        },
        "gate_verdicts": {
            name: {
                "verdict": entry["gate"]["verdict"],
                "reason_codes": list(entry["gate"]["reason_codes"]),
                "safe_fallback": bool(entry["gate"]["safe_fallback"]),
                **({"fallback": entry["fallback"]} if "fallback" in entry else {}),
            }
            for name, entry in (("baseline", b), ("wsp_rejected", r), ("wsp_verified", v))
        },
        "latency_ms": {
            name: {
                "mean": entry["control_latency_ms_mean"],
                "p95": entry["control_latency_ms_p95"],
                "max": entry["control_latency_ms_max"],
                "samples": len(entry["control_latency_ms"]),
            }
            for name, entry in (("baseline", b), ("wsp_rejected", r), ("wsp_verified", v))
        },
        "runs": {
            name: {
                "label": RUN_LABELS[name],
                "gate_verdict": entry["gate"]["verdict"],
                "reason_codes": list(entry["gate"]["reason_codes"]),
                "safe_fallback": bool(entry["gate"]["safe_fallback"]),
                "final_target_error": entry["final_target_error"],
                "max_joint_delta": entry["max_joint_delta"],
                "delta_l2_norm": entry["delta_l2_norm"],
                "control_latency_ms_mean": entry["control_latency_ms_mean"],
                "control_latency_ms_p95": entry["control_latency_ms_p95"],
                "tokens_per_step": entry["tokens_per_step"],
            }
            for name, entry in (("baseline", b), ("wsp_rejected", r), ("wsp_verified", v))
        },
        "tokens_per_step_by_run": {
            name: entry["tokens_per_step"]
            for name, entry in (("baseline", b), ("wsp_rejected", r), ("wsp_verified", v))
        },
        "artifacts": {
            "baseline_video": b.get("video"),
            "wsp_rejected_video": r.get("video"),
            "wsp_verified_video": v.get("video"),
            "demo_triptych": str(out / "demo_triptych.mp4") if record else None,
            "comparison_metrics": str(out / "comparison_metrics.json"),
            "demo_summary": str(out / "demo_summary.json"),
            "demo_summary_md": str(out / "demo_summary.md"),
        },
    }
    return summary


def format_markdown_summary(summary: dict) -> str:
    """Render the demo summary as a concise Markdown table."""
    lines = [
        "# SO-101 WSP Before/After Demo Summary",
        "",
        f"Seed **{summary['seed']}**, {summary['steps']} steps @ {summary['fps']} fps, "
        f"`tokens_per_step: {summary['tokens_per_step']}`.",
        "",
        "| Run | Gate | Reason codes | Safe fallback | Final target error | Max joint delta | "
        "Delta L2 norm | Latency mean / p95 (ms) | Tokens/step |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in summary["runs"].values():
        reasons = ", ".join(row["reason_codes"]) if row["reason_codes"] else "—"
        lines.append(
            f"| {row['label']} | {row['gate_verdict']} | {reasons} | "
            f"{'yes' if row['safe_fallback'] else 'no'} | {row['final_target_error']:.4f} | "
            f"{row['max_joint_delta']:.4f} | {row['delta_l2_norm']:.4f} | "
            f"{row['control_latency_ms_mean']:.4f} / {row['control_latency_ms_p95']:.4f} | "
            f"{row['tokens_per_step']} |"
        )
    ba = summary["before_after"]
    lines += [
        "",
        f"**Before/after:** final target error {ba['baseline_final_target_error']:.4f} → "
        f"{ba['wsp_verified_final_target_error']:.4f} "
        f"(−{ba['error_reduction_pct']}%, {ba['improvement_factor']}× reduction).",
        "",
        "**Artifacts:**",
        f"- Triptych video: `{summary['artifacts']['demo_triptych']}`",
        f"- Comparison metrics: `{summary['artifacts']['comparison_metrics']}`",
        f"- Summary JSON: `{summary['artifacts']['demo_summary']}`",
        "",
    ]
    return "\n".join(lines)


def format_summary_text(summary: dict) -> str:
    """Concise human-readable summary for stdout."""
    ba = summary["before_after"]
    lines = [
        f"{summary['title']} (seed={summary['seed']}, steps={summary['steps']}, "
        f"fps={summary['fps']}, tokens_per_step={summary['tokens_per_step']})"
    ]
    for row in summary["runs"].values():
        gate_str = row["gate_verdict"]
        if row["reason_codes"]:
            gate_str += f" [{', '.join(row['reason_codes'])}]"
        lines.append(
            f"  {row['label']:<26} gate={gate_str:<62} "
            f"final_error={row['final_target_error']:.4f} "
            f"max_delta={row['max_joint_delta']:.4f} "
            f"delta_l2={row['delta_l2_norm']:.4f} "
            f"latency_mean={row['control_latency_ms_mean']:.4f}ms "
            f"safe_fallback={str(row['safe_fallback']).lower()}"
        )
    lines.append(
        f"  Before/after error: {ba['baseline_final_target_error']:.4f} -> "
        f"{ba['wsp_verified_final_target_error']:.4f} "
        f"(-{ba['error_reduction_pct']}%, {ba['improvement_factor']}x)"
    )
    lines.append(f"  Triptych: {summary['artifacts']['demo_triptych']}")
    lines.append(f"  Summary JSON: {summary['artifacts']['demo_summary']}")
    lines.append(f"  Markdown summary: {summary['artifacts']['demo_summary_md']}")
    return "\n".join(lines)


def run_comparison(
    steps: int = DEFAULT_STEPS,
    seed: int = 0,
    height: int = 480,
    width: int = 640,
    view: str = "side_by_side",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    record: bool = True,
) -> dict:
    """Run baseline, rejected-WSP and verified-WSP rollouts; write unified metrics + summary."""
    modules = dict(smoke_test.REQUIRED_MODULES)
    if record:
        modules.update(smoke_test.RECORD_MODULES)
    smoke_test.check_dependencies(modules)
    root = smoke_test.resolve_assets()
    module = smoke_test.load_env_module(root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    base_pose = tuple(float(x) for x in BASE_TARGET_POSE)
    desired_pose = tuple(float(x) for x in TARGET_POSE)

    # 1. Baseline: unedited under-compensated controller, no patch.
    if record:
        baseline_metrics = baseline_rollout.run_baseline(
            steps=steps, seed=seed, height=height, width=width, view=view, output_dir=out
        )
    else:
        baseline_metrics = baseline_rollout.run_rollout(
            steps=steps,
            seed=seed,
            height=height,
            width=width,
            view=view,
            output_dir=out,
            record=False,
        )
    zero_gate = gate.evaluate_patch(
        gate.CandidatePatch(joint_targets=base_pose, weight_delta=()), base_pose
    )
    baseline_entry = {
        **baseline_metrics,
        "patch_mode": None,
        "delta_w": [0.0] * len(base_pose),
        "delta_l2_norm": 0.0,
        "patch_applied": False,
        "gate": zero_gate.to_dict(),
    }

    # 2. Compute candidate WSP patches deterministically and gate them before execution.
    residual = measure_calibration_residual(module, seed=seed)
    bounded = wsp_policy.compute_patch(wsp_policy.BOUNDED, residual)
    bounded_gate, bounded_diag = gate_wsp_patch(bounded, base_pose)
    if bounded_gate.verdict != gate.PASS:
        raise RuntimeError(f"bounded WSP patch unexpectedly rejected: {bounded_gate.reason_codes}")
    aggressive = wsp_policy.compute_patch(wsp_policy.AGGRESSIVE)
    aggressive_gate, aggressive_diag = gate_wsp_patch(aggressive, base_pose)
    if aggressive_gate.verdict != gate.REJECT:
        raise RuntimeError("aggressive WSP patch was unexpectedly accepted by the gate")

    # 3. Rejected candidate: never executed; routed to the safe hold fallback.
    rejected_metrics = baseline_rollout.run_rollout(
        steps=steps,
        seed=seed,
        height=height,
        width=width,
        view=view,
        output_dir=out,
        controller=HoldController(),
        video_name="wsp_rejected.mp4",
        record=record,
        reference_target_pose=desired_pose,
    )
    rejected_entry = {
        **rejected_metrics,
        "patch_mode": aggressive.mode,
        "delta_w": [0.0] * len(base_pose),
        "delta_l2_norm": 0.0,
        "patch_applied": False,
        "fallback": "hold_reset_pose",
        "pre_gate_candidate": aggressive_diag,
        "gate": aggressive_gate.to_dict(),
    }

    # 4. Verified candidate: gate-approved patch applied to the controller target.
    adapted_target = bounded.apply(base_pose)
    controller = baseline_rollout.BaselineController(target_pose=adapted_target)
    controller.name = "wsp_bounded_rate_limited_joint_position"
    verified_metrics = baseline_rollout.run_rollout(
        steps=steps,
        seed=seed,
        height=height,
        width=width,
        view=view,
        output_dir=out,
        controller=controller,
        video_name="wsp_verified.mp4",
        record=record,
        reference_target_pose=desired_pose,
    )
    verified_entry = {
        **verified_metrics,
        "patch_mode": bounded.mode,
        "delta_w": [float(w) for w in bounded.delta_w],
        "delta_l2_norm": round(bounded.l2_norm, 6),
        "patch_applied": True,
        "pre_gate_candidate": bounded_diag,
        "gate": bounded_gate.to_dict(),
    }

    metrics = {
        "status": "ok",
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "seed": seed,
        "steps": steps,
        "fps": baseline_metrics.get("fps", baseline_rollout.DEFAULT_FPS),
        "tokens_per_step": 0,
        "target_pose": [float(x) for x in desired_pose],
        "base_target_pose": [float(x) for x in base_pose],
        "calibration_residual": [float(x) for x in residual],
        "baseline": baseline_entry,
        "wsp_rejected": rejected_entry,
        "wsp_verified": verified_entry,
    }

    triptych_path = out / "demo_triptych.mp4"
    if record:
        compose_triptych(
            [out / "baseline.mp4", out / "wsp_rejected.mp4", out / "wsp_verified.mp4"],
            PANEL_LABELS,
            (
                f"gate PASS | final error {baseline_entry['final_target_error']:.3f}",
                "gate REJECT | safe fallback: hold",
                f"gate PASS | final error {verified_entry['final_target_error']:.4f}",
            ),
            triptych_path,
            panel_width=width,
            fps=metrics["fps"],
        )
    metrics["demo_triptych"] = str(triptych_path) if record else None
    metrics["demo_summary"] = str(out / "demo_summary.json")
    metrics["demo_summary_md"] = str(out / "demo_summary.md")

    summary = build_demo_summary(metrics, output_dir=out, record=record)
    (out / "demo_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "demo_summary.md").write_text(format_markdown_summary(summary))
    (out / "comparison_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help=f"control steps (default: {DEFAULT_STEPS})")
    parser.add_argument("--seed", type=int, default=0, help="reset seed (default: 0)")
    parser.add_argument("--height", type=int, default=480, help="observation height (default: 480)")
    parser.add_argument("--width", type=int, default=640, help="observation width (default: 640)")
    parser.add_argument(
        "--view",
        choices=("side_by_side", "front"),
        default="side_by_side",
        help="record front|wrist side by side or front only (default: side_by_side)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"directory for videos, metrics and demo summary (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args(argv)

    try:
        metrics = run_comparison(
            steps=args.steps,
            seed=args.seed,
            height=args.height,
            width=args.width,
            view=args.view,
            output_dir=args.output_dir,
        )
    except (smoke_test.MissingDependencyError, smoke_test.MissingAssetError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: WSP comparison failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    summary = json.loads(Path(metrics["demo_summary"]).read_text())
    print(format_summary_text(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
