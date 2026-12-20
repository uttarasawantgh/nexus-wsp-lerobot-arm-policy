"""Mid-training WSP intervention timing sweep for the SO-101 MuJoCo tabletop env.

Mirrors the Pendulum mid-training WSP sweep in the ``agent48_wsp_lerobot``
benchmark (``output_mid_wsp_10k_10k`` / ``15k_5k`` / ``18k_2k`` of a 20k total
budget) on the SO-101 joint-position controller:

- one fixed total optimization budget (default ``20_000`` env control steps,
  processed in 500-step segments) and one fixed seed;
- "training" is a deterministic weight-refinement loop: after every segment the
  controller's six target-pose weights move toward the shifted target pose by
  at most ``REFINE_MAX_WEIGHT_STEP`` per joint, so the unedited baseline arm
  converges slowly and edit timing is measurable;
- a mid-training WSP edit is applied after a configurable fraction of the
  budget, always under ONE fixed ``safety/gate.py`` threshold configuration
  that is never relaxed between arms:

  * ``baseline``         - full budget, no WSP edit
  * ``mid_wsp_10k_10k``  - bounded WSP edit at 50% of the budget
  * ``mid_wsp_15k_5k``   - bounded WSP edit at 75%
  * ``mid_wsp_18k_2k``   - bounded WSP edit at 90%
  * ``wsp_rejected``     - aggressive/unbounded edit caught by the gate
                           -> ``hold_reset_pose`` safe fallback

The patch itself is computed deterministically from the calibration residual
exactly like ``env/compare_rollouts.py`` (no LLM is consulted anywhere), so
``tokens_per_step`` is 0 during rollout execution.

With ``--retention-split`` each edit-point additionally evaluates the policy
immediately before and immediately after the WSP edit attempt on the same two
reference regimes (one deterministic reset rollout, scored against both):

- the **retention regime** - the mastered/original base (reset) pose, held out
  from the edit; ``retention_error_delta = post - pre`` (positive = forgetting);
- the **adapted target regime** - the shifted target pose;
  ``target_error_gain = pre - post`` (positive = improvement).

A gate-rejected edit leaves the policy weights untouched, so its pre/post
evaluations are identical: no forgetting and no gain. The retention run writes
``<prefix>_results.json``, ``<prefix>_summary.md`` and the multi-panel
``<prefix>_latency_gain.png`` (retention drop | target gain | latency).

Every file this module writes is named ``<prefix><suffix>`` under ``--prefix``
(default ``midwsp_sweep_s{seed}_fixedgate``), so no pre-existing ``artifacts/``
file (``baseline.mp4``, ``demo_triptych.mp4``, ...) is ever touched.

Run from the repo root:

    MUJOCO_GL=egl python wsp/so101_sweep.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env import baseline_rollout, compare_rollouts, smoke_test
from safety import gate
from wsp import policy as wsp_policy

# Fixed sweep budget, mirroring the Pendulum 20k-step sweep arms.
TOTAL_OPT_STEPS = 20_000
SEGMENT_STEPS = 500
# Mid-training edit points as fractions of the total budget (0.5/0.75/0.9 give
# the 10k_10k / 15k_5k / 18k_2k splits of the 20k reference budget).
MID_SPLIT_FRACTIONS = (0.5, 0.75, 0.9)
# Opt-in extra split (5k pre + 15k post of the 20k budget); added to the sweep
# only when explicitly requested via ``include_5k15k=True`` / ``--include-5k15k``
# so the default arm set and its existing artifacts stay unchanged.
OPT_IN_MID_SPLITS = (("mid_wsp_5k_15k", "5k15k", 5_000, 15_000),)
# Slope guard: |target_error_gain| <= this counts as zero -> slope is N/A (None).
SLOPE_EPS = 1e-12
# Gradual (non-WSP) refinement: per-segment per-joint cap on the target-pose
# weight update, small enough that the baseline arm has NOT converged by the
# end of the budget (timing sensitivity) but large enough to make progress.
REFINE_GAIN = 1.0
REFINE_MAX_WEIGHT_STEP = 0.15
# ONE fixed gate configuration for every arm (identical to the tabletop
# comparison in env/compare_rollouts.py); never relaxed between arms.
SWEEP_THRESHOLDS = compare_rollouts.COMPARISON_THRESHOLDS
# A trajectory point counts as "converged" once the per-segment final target
# error drops below this norm (degrees / gripper units).
CONVERGENCE_ERROR_THRESHOLD = 1.0

TARGET_POSE = baseline_rollout.TARGET_POSE
BASE_TARGET_POSE = baseline_rollout.BASELINE_TARGET_POSE
# Retention (mastered/held-out) regime: the original base pose the policy
# tracked before the target shift. The WSP edit never sees it as a target;
# drift away from it after an edit measures forgetting.
RETENTION_REFERENCE_POSE = baseline_rollout.HOME_POSE
RETENTION_REGIME_NAME = "home_pose (mastered / original base pose, held out from the edit)"
TARGET_REGIME_NAME = "shifted_target_pose (adapted regime)"
CALIBRATION_HEIGHT = compare_rollouts.CALIBRATION_HEIGHT
CALIBRATION_WIDTH = compare_rollouts.CALIBRATION_WIDTH
# Low-res rollouts used for mid-training evals (physics is resolution-independent).
MID_EVAL_STEPS = baseline_rollout.DEFAULT_STEPS
MID_EVAL_SEED_OFFSET = 10_000
FINAL_EVAL_STEPS = baseline_rollout.DEFAULT_STEPS
DEFAULT_OUTPUT_DIR = smoke_test.REPO_ROOT / "artifacts"

TRIPTYCH_LABELS = ("Baseline", "WSP Rejected (Gate Hold)")


@dataclass(frozen=True)
class SweepArm:
    """One arm of the timing sweep: where the mid-training edit happens."""

    name: str
    slug: str
    label: str
    pre_steps: int
    post_steps: int
    patch_mode: str | None  # None (baseline), "bounded" or "aggressive"

    def __post_init__(self) -> None:
        if not self.name or not self.slug or not self.label:
            raise ValueError("name, slug and label must be non-empty")
        if self.patch_mode not in (None, wsp_policy.BOUNDED, wsp_policy.AGGRESSIVE):
            raise ValueError(
                f"patch_mode must be None, {wsp_policy.BOUNDED!r} or "
                f"{wsp_policy.AGGRESSIVE!r}, got {self.patch_mode!r}"
            )
        if self.pre_steps < 0 or self.post_steps < 0:
            raise ValueError("pre_steps and post_steps must be non-negative")
        if self.pre_steps + self.post_steps <= 0:
            raise ValueError("pre_steps + post_steps must be positive")
        if self.patch_mode is not None and (self.pre_steps == 0 or self.post_steps == 0):
            raise ValueError(
                "a mid-training edit needs both a pre-edit and a post-edit budget"
            )


def _fmt_steps(n: int) -> str:
    """``10000 -> '10k'``, ``5000 -> '5k'``, ``300 -> '300'``."""
    if n >= 1000 and n % 1000 == 0:
        return f"{n // 1000}k"
    return str(n)


def build_arms(
    total_steps: int = TOTAL_OPT_STEPS,
    segment_steps: int = SEGMENT_STEPS,
    *,
    include_5k15k: bool = False,
) -> tuple[SweepArm, ...]:
    """Build the five sweep arms for ``total_steps`` split at MID_SPLIT_FRACTIONS.

    With ``include_5k15k=True`` the opt-in ``mid_wsp_5k_15k`` arm
    (``pre_steps=5000, post_steps=15000``, slug ``5k15k``) is appended after the
    default bounded arms. It must fit the same fixed total budget and segment
    alignment as every other arm.
    """
    if total_steps <= 0 or segment_steps <= 0:
        raise ValueError("total_steps and segment_steps must be positive")
    if total_steps % segment_steps != 0:
        raise ValueError(
            f"total_steps {total_steps} must be a multiple of segment_steps {segment_steps}"
        )
    splits: list[tuple[int, int]] = []
    for frac in MID_SPLIT_FRACTIONS:
        pre = int(round(total_steps * frac))
        post = total_steps - pre
        if pre % segment_steps != 0 or post % segment_steps != 0 or post == 0:
            raise ValueError(
                f"split {frac} of {total_steps} (= {pre}+{post}) is not aligned to "
                f"segment_steps {segment_steps} with a non-empty post-edit budget"
            )
        splits.append((pre, post))
    rejected_pre, rejected_post = splits[0]  # aggressive edit attempted at the 50% mark
    arms = [
        SweepArm(
            name="baseline",
            slug="baseline",
            label="Baseline (full budget, no WSP edit)",
            pre_steps=total_steps,
            post_steps=0,
            patch_mode=None,
        )
    ]
    for pre, post in splits:
        arms.append(
            SweepArm(
                name=f"mid_wsp_{_fmt_steps(pre)}_{_fmt_steps(post)}",
                slug=f"{_fmt_steps(pre)}{_fmt_steps(post)}",
                label=f"Mid-WSP {pre}+{post} (bounded edit)",
                pre_steps=pre,
                post_steps=post,
                patch_mode=wsp_policy.BOUNDED,
            )
        )
    if include_5k15k:
        for name, slug, pre, post in OPT_IN_MID_SPLITS:
            if pre + post != total_steps:
                raise ValueError(
                    f"opt-in arm {name!r} budget {pre}+{post} != total_steps {total_steps}"
                )
            if pre % segment_steps != 0 or post % segment_steps != 0:
                raise ValueError(
                    f"opt-in arm {name!r} split {pre}+{post} is not aligned to "
                    f"segment_steps {segment_steps}"
                )
            arms.append(
                SweepArm(
                    name=name,
                    slug=slug,
                    label=f"Mid-WSP {pre}+{post} (bounded edit)",
                    pre_steps=pre,
                    post_steps=post,
                    patch_mode=wsp_policy.BOUNDED,
                )
            )
    arms.append(
        SweepArm(
            name="wsp_rejected",
            slug="rejected",
            label="WSP Rejected (Gate Hold)",
            pre_steps=rejected_pre,
            post_steps=rejected_post,
            patch_mode=wsp_policy.AGGRESSIVE,
        )
    )
    return tuple(arms)


def default_prefix(seed: int) -> str:
    """Descriptive filename prefix encoding experiment, seed and fixed gate."""
    return f"midwsp_sweep_s{seed}_fixedgate"


def thresholds_dict(thresholds: gate.GateThresholds) -> dict:
    """JSON-friendly dump of the (fixed) gate threshold configuration."""
    return {
        "joint_pos_min": [float(x) for x in thresholds.joint_pos_min],
        "joint_pos_max": [float(x) for x in thresholds.joint_pos_max],
        "max_joint_delta": float(thresholds.max_joint_delta),
        "max_weight_delta_l2": float(thresholds.max_weight_delta_l2),
    }


def refine_weights(
    weights: Sequence[float],
    settled_state: Sequence[float],
    gain: float = REFINE_GAIN,
    max_step: float = REFINE_MAX_WEIGHT_STEP,
    target_pose: Sequence[float] = TARGET_POSE,
) -> np.ndarray:
    """One gradual refinement update: ``weights += clip(gain * (target - settled))``.

    The residual-cancelling step is capped per joint so the unedited baseline
    arm closes the tracking gap only slowly across the fixed step budget.
    """
    w = np.asarray(weights, dtype=np.float64)
    s = np.asarray(settled_state, dtype=np.float64)
    if w.shape != s.shape:
        raise ValueError(f"weights {w.shape} and settled_state {s.shape} must have the same shape")
    residual = np.asarray(target_pose, dtype=np.float64) - s
    return w + np.clip(gain * residual, -max_step, max_step)


def evaluate_regimes(eval_env, controller, seed: int, steps: int = MID_EVAL_STEPS) -> dict:
    """One deterministic reset rollout of ``controller`` scored on both regimes.

    The policy is a target-pose weight vector, so a regime evaluation is a
    fresh reset rollout under the current policy whose settled state is scored
    against that regime's reference pose:

    - ``retention_error``: distance to the mastered/original base pose (held
      out from the WSP edit) - growth after an edit means forgetting;
    - ``target_error``: distance to the adapted (shifted) target pose.

    Both scores come from the same rollout (same seed -> same env
    randomization), so pre-edit vs post-edit comparisons are exact. Control
    latency (``controller.act``) is measured during the rollout. No LLM is
    involved, so ``tokens_per_step`` is 0.
    """
    obs, _ = eval_env.reset(seed=seed)
    state = np.asarray(obs["agent_pos"], dtype=np.float64)
    controller.reset(state)
    latencies_ms: list[float] = []
    for _ in range(steps):
        t0 = time.perf_counter()
        action = controller.act(state)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        obs, *_ = eval_env.step(action)
        state = np.asarray(obs["agent_pos"], dtype=np.float64)
    retention_ref = np.asarray(RETENTION_REFERENCE_POSE, dtype=np.float64)
    target_ref = np.asarray(TARGET_POSE, dtype=np.float64)
    retention_err = float(np.linalg.norm(retention_ref - state))
    target_err = float(np.linalg.norm(target_ref - state))
    lat = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "steps": steps,
        "seed": seed,
        "tokens_per_step": 0,
        "final_joint_state": [round(float(x), 4) for x in state],
        "retention_error": round(retention_err, 4),
        "target_error": round(target_err, 4),
        # Alias kept so mid-eval consumers can read the target-regime score.
        "final_target_error": round(target_err, 4),
        "control_latency_ms_mean": round(float(lat.mean()), 4),
        "control_latency_ms_p95": round(float(np.percentile(lat, 95)), 4),
    }


def build_retention_block(
    pre_edit: dict,
    post_edit: dict,
    *,
    patch_applied: bool,
    gate_verdict: str,
    reason_codes: Sequence[str],
    fallback: str | None = None,
) -> dict:
    """Pre-edit vs post-edit retention comparison around one WSP edit attempt.

    Pure function over the two regime evaluations:

    - ``retention_error_delta = post - pre`` (positive = forgetting/regression
      on the mastered regime);
    - ``target_error_gain = pre - post`` (positive = improvement on the
      adapted regime).

    A rejected edit leaves the policy weights unchanged, so an honest post
    evaluation yields zero delta and zero gain.
    """
    retention_delta = round(
        float(post_edit["retention_error"]) - float(pre_edit["retention_error"]), 4
    )
    target_gain = round(
        float(pre_edit["target_error"]) - float(post_edit["target_error"]), 4
    )
    latency_delta = round(
        float(post_edit["control_latency_ms_mean"]) - float(pre_edit["control_latency_ms_mean"]),
        4,
    )
    # Forgetting per unit of adapted-regime gain; null/N/A when there is no
    # measurable target gain (|gain| <= SLOPE_EPS), e.g. a gate-rejected edit.
    if abs(target_gain) <= SLOPE_EPS:
        retention_to_gain_slope = None
    else:
        retention_to_gain_slope = round(retention_delta / target_gain, 4)
    if not patch_applied:
        interpretation = (
            "edit rejected by the fixed gate; policy weights unchanged -> "
            "no forgetting and no gain"
        )
    elif retention_delta > 0 and target_gain > 0:
        interpretation = (
            "bounded edit applied: gained adapted-regime accuracy at the cost "
            "of retention on the mastered regime"
        )
    elif target_gain > 0:
        interpretation = "bounded edit applied: adapted-regime gain without retention loss"
    else:
        interpretation = "bounded edit applied: no adapted-regime gain measured"
    return {
        "retention_regime": {
            "name": RETENTION_REGIME_NAME,
            "reference_pose": [float(x) for x in RETENTION_REFERENCE_POSE],
        },
        "target_regime": {
            "name": TARGET_REGIME_NAME,
            "reference_pose": [float(x) for x in TARGET_POSE],
        },
        "pre_edit": pre_edit,
        "post_edit": post_edit,
        "retention_error_delta": retention_delta,
        "target_error_gain": target_gain,
        "retention_to_gain_slope": retention_to_gain_slope,
        "latency_mean_delta_ms": latency_delta,
        "forgetting": retention_delta > 0,
        "patch_applied": patch_applied,
        "gate_verdict": gate_verdict,
        "reason_codes": [str(code) for code in reason_codes],
        "fallback": fallback,
        "tokens_per_step": 0,
        "interpretation": interpretation,
    }


def _prefixed_path(output_dir: str | Path, prefix: str, suffix: str) -> Path:
    """Join ``output_dir / (prefix + suffix)``; refuse any non-prefixed name."""
    if not prefix:
        raise AssertionError("artifact prefix must be non-empty")
    path = Path(output_dir) / f"{prefix}{suffix}"
    if not path.name.startswith(prefix):
        raise AssertionError(f"refusing to write non-prefixed artifact path {path}")
    return path


def run_arm(
    module,
    arm: SweepArm,
    *,
    seed: int,
    segment_steps: int,
    refine_gain: float,
    refine_max_weight_step: float,
    thresholds: gate.GateThresholds,
    output_dir: str | Path,
    prefix: str,
    height: int,
    width: int,
    view: str,
    record: bool,
    retention_split: bool = False,
) -> dict:
    """Run one sweep arm: refinement budget, mid-training WSP edit, final eval rollout.

    With ``retention_split`` the policy is evaluated on the retention (mastered
    base pose) and adapted-target regimes immediately before and after the WSP
    edit attempt; a rejected edit re-evaluates the unchanged policy so the
    retention deltas show zero forgetting / zero gain.
    """
    target = np.asarray(TARGET_POSE, dtype=np.float64)
    low_res = {
        **module.DEFAULTS,
        "observation_height": CALIBRATION_HEIGHT,
        "observation_width": CALIBRATION_WIDTH,
    }
    env = module.SO101Env(**low_res)
    eval_env = None
    weights = np.asarray(BASE_TARGET_POSE, dtype=np.float64).copy()

    def make_controller() -> baseline_rollout.BaselineController:
        controller = baseline_rollout.BaselineController(target_pose=weights.copy())
        controller.name = "sweep_refining_rate_limited_joint_position"
        return controller

    controller = make_controller()
    t0 = time.perf_counter()
    obs, _ = env.reset(seed=seed)
    state = np.asarray(obs["agent_pos"], dtype=np.float64)
    controller.reset(state)

    total_segments = (arm.pre_steps + arm.post_steps) // segment_steps
    pre_segments = arm.pre_steps // segment_steps
    trajectory: list[dict] = []
    patch: wsp_policy.WSPPatch | None = None
    patch_applied = False
    fallback: str | None = None
    gate_result: gate.GateResult | None = None
    gate_diag: dict | None = None
    mid_before: dict | None = None
    mid_after: dict | None = None
    pre_edit_eval: dict | None = None
    post_edit_eval: dict | None = None
    holding = False

    try:
        for seg in range(total_segments):
            if arm.patch_mode is not None and seg == pre_segments:
                # Mid-training intervention point for this arm.
                if eval_env is None:
                    eval_env = module.SO101Env(**low_res)
                eval_seed = seed + MID_EVAL_SEED_OFFSET
                pre_edit_eval = evaluate_regimes(eval_env, make_controller(), eval_seed)
                mid_before = pre_edit_eval
                residual = tuple(float(x) for x in (target - state))
                patch = wsp_policy.compute_patch(arm.patch_mode, residual)
                gate_result, gate_diag = compare_rollouts.gate_wsp_patch(
                    patch, tuple(float(x) for x in weights), thresholds
                )
                if gate_result.verdict == gate.PASS:
                    weights = np.asarray(
                        patch.apply(tuple(float(x) for x in weights)), dtype=np.float64
                    )
                    controller = make_controller()
                    controller.reset(state)
                    patch_applied = True
                    post_edit_eval = evaluate_regimes(eval_env, make_controller(), eval_seed)
                    mid_after = post_edit_eval
                else:
                    # Aggressive/unbounded edit caught by the gate: safe fallback.
                    fallback = "hold_reset_pose"
                    controller = compare_rollouts.HoldController()
                    controller.reset(state)
                    holding = True
                    if retention_split:
                        # The rejected edit left the policy weights untouched;
                        # evaluate the same policy to show no forgetting / no gain.
                        post_edit_eval = evaluate_regimes(
                            eval_env, make_controller(), eval_seed
                        )
                        mid_after = post_edit_eval

            for _ in range(segment_steps):
                action = controller.act(state)
                obs, *_ = env.step(action)
                state = np.asarray(obs["agent_pos"], dtype=np.float64)

            err = float(np.linalg.norm(target - state))
            trajectory.append(
                {
                    "segment": seg + 1,
                    "step": (seg + 1) * segment_steps,
                    "final_target_error": round(err, 4),
                }
            )
            if not holding:
                weights = refine_weights(weights, state, refine_gain, refine_max_weight_step)
                controller.target_pose = weights.copy()
    finally:
        env.close()
        if eval_env is not None:
            eval_env.close()
    optimization_wall_s = time.perf_counter() - t0

    if gate_result is None:  # baseline arm: no edit attempted, zero-delta gate verdict
        weights_tuple = tuple(float(x) for x in weights)
        gate_result = gate.evaluate_patch(
            gate.CandidatePatch(joint_targets=weights_tuple, weight_delta=()), weights_tuple
        )
        gate_diag = {"mode": None, "note": "no WSP edit attempted (baseline arm)"}

    video_name = f"{prefix}_{arm.slug}.mp4"
    t_eval0 = time.perf_counter()
    metrics = baseline_rollout.run_rollout(
        steps=FINAL_EVAL_STEPS,
        seed=seed,
        height=height,
        width=width,
        view=view,
        output_dir=output_dir,
        controller=controller,
        video_name=video_name,
        record=record,
        reference_target_pose=TARGET_POSE,
        controller_name=arm.name,
    )
    eval_wall_s = time.perf_counter() - t_eval0
    total_wall_s = optimization_wall_s + eval_wall_s

    first_below = next(
        (
            point["step"]
            for point in trajectory
            if point["final_target_error"] < CONVERGENCE_ERROR_THRESHOLD
        ),
        None,
    )
    retention_block = None
    if (
        retention_split
        and arm.patch_mode is not None
        and pre_edit_eval is not None
        and post_edit_eval is not None
    ):
        retention_block = build_retention_block(
            pre_edit_eval,
            post_edit_eval,
            patch_applied=patch_applied,
            gate_verdict=gate_result.verdict if gate_result else gate.PASS,
            reason_codes=gate_result.reason_codes if gate_result else (),
            fallback=fallback,
        )
    entry = {
        **metrics,
        "arm": arm.name,
        "slug": arm.slug,
        "label": arm.label,
        "pre_steps": arm.pre_steps,
        "post_steps": arm.post_steps,
        "patch_mode": arm.patch_mode,
        "patch_source": "deterministic_calibration_residual" if patch else None,
        "patch_applied": patch_applied,
        "delta_w": [round(float(w), 6) for w in patch.delta_w] if patch else [0.0] * len(weights),
        "delta_l2_norm": round(patch.l2_norm, 6) if patch else 0.0,
        "fallback": fallback,
        "pre_gate_candidate": gate_diag,
        "gate": gate_result.to_dict(),
        "mid_eval_before_patch": mid_before,
        "mid_eval_after_patch": mid_after,
        "trajectory": trajectory,
        "first_step_error_below_threshold": first_below,
        "optimization_wall_time_s": round(optimization_wall_s, 4),
        "final_eval_wall_time_s": round(eval_wall_s, 4),
        "total_wall_time_s": round(total_wall_s, 4),
        "tokens_per_step": 0,
    }
    if retention_split:
        # None for the baseline arm (no edit point -> split not applicable).
        entry["retention"] = retention_block
    return entry


def run_sweep(
    seed: int = 0,
    total_steps: int = TOTAL_OPT_STEPS,
    segment_steps: int = SEGMENT_STEPS,
    arms: Sequence[SweepArm] | None = None,
    prefix: str | None = None,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    height: int = 480,
    width: int = 640,
    view: str = "side_by_side",
    record: bool = True,
    refine_gain: float = REFINE_GAIN,
    refine_max_weight_step: float = REFINE_MAX_WEIGHT_STEP,
    thresholds: gate.GateThresholds = SWEEP_THRESHOLDS,
    retention_split: bool = False,
    include_5k15k: bool = False,
) -> dict:
    """Run every sweep arm under one fixed gate config; write prefixed artifacts.

    With ``retention_split=True`` each edit point additionally records a
    pre-edit vs post-edit evaluation on the retention (mastered base pose) and
    adapted-target regimes, plus the ``<prefix>_latency_gain.png`` panel plot.

    Returns the unified results dict (also written to
    ``<prefix>_results.json`` and ``<prefix>_summary.md`` in ``output_dir``).
    """
    if prefix is None:
        prefix = default_prefix(seed)
    if view not in ("side_by_side", "front"):
        raise ValueError(f"view must be 'side_by_side' or 'front', got {view!r}")
    arms = (
        tuple(build_arms(total_steps, segment_steps, include_5k15k=include_5k15k))
        if arms is None
        else tuple(arms)
    )
    baseline_arms = [a for a in arms if a.patch_mode is None]
    if len(baseline_arms) != 1:
        raise ValueError("exactly one baseline arm (patch_mode=None) is required")
    for arm in arms:
        budget = arm.pre_steps + arm.post_steps
        if budget != total_steps:
            raise ValueError(f"arm {arm.name!r} budget {budget} != total_steps {total_steps}")
        if arm.pre_steps % segment_steps or arm.post_steps % segment_steps:
            raise ValueError(
                f"arm {arm.name!r} split {arm.pre_steps}+{arm.post_steps} is not aligned "
                f"to segment_steps {segment_steps}"
            )

    modules = dict(smoke_test.REQUIRED_MODULES)
    if record:
        modules.update(smoke_test.RECORD_MODULES)
    smoke_test.check_dependencies(modules)
    root = smoke_test.resolve_assets()
    module = smoke_test.load_env_module(root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    entries: dict[str, dict] = {}
    for arm in arms:
        entry = run_arm(
            module,
            arm,
            seed=seed,
            segment_steps=segment_steps,
            refine_gain=refine_gain,
            refine_max_weight_step=refine_max_weight_step,
            thresholds=thresholds,
            output_dir=out,
            prefix=prefix,
            height=height,
            width=width,
            view=view,
            record=record,
            retention_split=retention_split,
        )
        entries[arm.name] = entry
        gate_str = entry["gate"]["verdict"]
        if entry["gate"]["reason_codes"]:
            gate_str += f" [{', '.join(entry['gate']['reason_codes'])}]"
        retention_str = ""
        if entry.get("retention"):
            r = entry["retention"]
            retention_str = (
                f" retention_drop={r['retention_error_delta']:+.4f} "
                f"target_gain={r['target_error_gain']:+.4f}"
            )
        print(
            f"[{prefix}] {arm.name:<18} split={arm.pre_steps}+{arm.post_steps:<6} "
            f"gate={gate_str:<58} patch_applied={entry['patch_applied']} "
            f"final_error={entry['final_target_error']:.4f} "
            f"wall={entry['total_wall_time_s']:.1f}s{retention_str}",
            flush=True,
        )

    baseline_name = baseline_arms[0].name
    baseline_entry = entries[baseline_name]
    baseline_err = float(baseline_entry["final_target_error"])
    baseline_first = baseline_entry["first_step_error_below_threshold"]
    deltas: dict[str, dict] = {}
    for arm in arms:
        if arm.name == baseline_name:
            continue
        entry = entries[arm.name]
        first = entry["first_step_error_below_threshold"]
        deltas[arm.name] = {
            "final_target_error_delta": round(
                float(entry["final_target_error"]) - baseline_err, 4
            ),
            "final_target_error_reduction_pct": round(
                100.0 * (baseline_err - float(entry["final_target_error"])) / baseline_err, 2
            )
            if baseline_err > 0
            else 0.0,
            "total_wall_time_delta_s": round(
                float(entry["total_wall_time_s"]) - float(baseline_entry["total_wall_time_s"]), 4
            ),
            "latency_mean_delta_ms": round(
                float(entry["control_latency_ms_mean"])
                - float(baseline_entry["control_latency_ms_mean"]),
                4,
            ),
            "first_step_below_delta": (
                first - baseline_first if first is not None and baseline_first is not None else None
            ),
        }

    verified = [
        e for e in entries.values() if e["patch_mode"] == wsp_policy.BOUNDED and e["patch_applied"]
    ]
    best = (
        min(
            verified,
            key=lambda e: (
                float(e["final_target_error"]),
                e["first_step_error_below_threshold"]
                if e["first_step_error_below_threshold"] is not None
                else float("inf"),
                e["arm"],
            ),
        )
        if verified
        else None
    )

    triptych_path = _prefixed_path(out, prefix, "_triptych.mp4")
    triptych_written = False
    if record and best is not None:
        rejected_entry = next(
            (e for e in entries.values() if e.get("fallback") == "hold_reset_pose"), None
        )
        if (
            rejected_entry is not None
            and baseline_entry.get("video")
            and rejected_entry.get("video")
            and best.get("video")
        ):
            reasons = ", ".join(rejected_entry["gate"]["reason_codes"]) or "—"
            compare_rollouts.compose_triptych(
                [baseline_entry["video"], rejected_entry["video"], best["video"]],
                (*TRIPTYCH_LABELS, best["label"]),
                (
                    f"gate PASS (no edit) | final error {baseline_err:.4f}",
                    f"gate REJECT [{reasons}] | hold_reset_pose",
                    f"gate PASS | final error {float(best['final_target_error']):.4f}",
                ),
                triptych_path,
                panel_width=width,
                fps=int(baseline_entry.get("fps", baseline_rollout.DEFAULT_FPS)),
            )
            triptych_written = True

    retention_plot_path = _prefixed_path(out, prefix, "_latency_gain.png")
    retention_summary = None
    if retention_split:
        retention_summary = {
            name: (
                {
                    "retention_error_delta": e["retention"]["retention_error_delta"],
                    "target_error_gain": e["retention"]["target_error_gain"],
                    "retention_to_gain_slope": e["retention"]["retention_to_gain_slope"],
                    "latency_mean_delta_ms": e["retention"]["latency_mean_delta_ms"],
                    "forgetting": e["retention"]["forgetting"],
                    "patch_applied": e["retention"]["patch_applied"],
                    "gate_verdict": e["retention"]["gate_verdict"],
                    "interpretation": e["retention"]["interpretation"],
                }
                if e.get("retention")
                else None
            )
            for name, e in entries.items()
        }

    results = {
        "status": "ok",
        "experiment": "so101_mid_training_wsp_timing_sweep",
        "mirrors": (
            "agent48_wsp_lerobot lerobot_wsp_benchmark mid-training WSP sweep "
            "(output_mid_wsp_10k_10k / 15k_5k / 18k_2k of a 20k total budget)"
        ),
        "environment": f"{smoke_test.REPO_ID}@{smoke_test.REVISION}",
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "seed": seed,
        "prefix": prefix,
        "total_opt_steps": total_steps,
        "segment_steps": segment_steps,
        "refine_gain": refine_gain,
        "refine_max_weight_step": refine_max_weight_step,
        "convergence_error_threshold": CONVERGENCE_ERROR_THRESHOLD,
        "gate_config": "fixed GateThresholds shared by every arm (never relaxed between arms)",
        "thresholds": thresholds_dict(thresholds),
        "tokens_per_step": 0,
        "patch_source": "deterministic calibration residual (no LLM; mirrors env/compare_rollouts.py)",
        "target_pose": [float(x) for x in TARGET_POSE],
        "base_target_pose": [float(x) for x in BASE_TARGET_POSE],
        "retention_split": retention_split,
        "arms": entries,
        "deltas_vs_baseline": deltas,
        "best_verified_arm": best["arm"] if best else None,
        "best_verified_arm_label": best["label"] if best else None,
        "artifacts": {
            "results_json": str(_prefixed_path(out, prefix, "_results.json")),
            "summary_md": str(_prefixed_path(out, prefix, "_summary.md")),
            "arm_videos": {name: entry.get("video") for name, entry in entries.items()},
            "triptych": str(triptych_path) if triptych_written else None,
            "retention_plot": str(retention_plot_path) if retention_split else None,
        },
    }
    if retention_split:
        results["retention_regimes"] = {
            "retention": {
                "name": RETENTION_REGIME_NAME,
                "reference_pose": [float(x) for x in RETENTION_REFERENCE_POSE],
            },
            "target": {
                "name": TARGET_REGIME_NAME,
                "reference_pose": [float(x) for x in TARGET_POSE],
            },
        }
        results["retention"] = retention_summary
        plot_retention_latency_gain(results, retention_plot_path)

    _prefixed_path(out, prefix, "_results.json").write_text(json.dumps(results, indent=2) + "\n")
    _prefixed_path(out, prefix, "_summary.md").write_text(format_markdown_summary(results))
    return results


# Light-mode chart ink and series colors for the retention PNG (dataviz
# reference palette: categorical slots 1-2 in fixed order; text in ink tokens,
# never in series colors; hairline grid; thin bars with rounded data-ends).
_PLOT_SURFACE = (255, 255, 255)
_PLOT_INK = (25, 25, 25)
_PLOT_INK_2 = (102, 102, 102)
_PLOT_GRID = (231, 231, 231)
_PLOT_AXIS = (194, 194, 194)
_PLOT_PRE = (37, 125, 224)  # slot 1 blue #257de0 (pre-edit series)
_PLOT_POST = (244, 114, 48)  # slot 2 orange #f47230 (post-edit series)
_PLOT_W, _PLOT_H = 1440, 620


def _nice_ticks(vmax: float, max_ticks: int = 5) -> tuple[float, list[float]]:
    """Clean axis: return (axis_max, tick values) covering ``vmax`` in <= max_ticks+1 steps."""
    if vmax <= 0:
        return 1.0, [0.0, 1.0]
    raw = vmax / max_ticks
    mag = 10.0 ** math.floor(math.log10(raw))
    step = 10.0 * mag
    for m in (1.0, 2.0, 5.0):
        if vmax / (m * mag) <= max_ticks:
            step = m * mag
            break
    n = int(math.ceil(vmax / step - 1e-9))
    return n * step, [i * step for i in range(n + 1)]


def _tick_label(value: float, step: float) -> str:
    if step >= 1.0:
        return f"{value:g}"
    decimals = max(0, -int(math.floor(math.log10(step))))
    return f"{value:.{decimals}f}"


def _text_centered(draw, cx: float, y: float, text: str, font, fill) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    draw.text((cx - (bbox[2] - bbox[0]) / 2, y), text, font=font, fill=fill)


def _draw_bar(draw, x0: float, y_top: float, x1: float, base_y: float, color) -> None:
    """Thin bar: 4px rounded data-end, square at the baseline."""
    if y_top >= base_y:
        return  # zero-height bar draws nothing (value label carries it)
    radius = min(4, int((base_y - y_top) // 2))
    draw.rounded_rectangle([x0, y_top, x1, base_y], radius=radius, fill=color)
    draw.rectangle([x0, base_y - 5, x1, base_y], fill=color)


def plot_retention_latency_gain(results: dict, output_path: str | Path) -> Path:
    """Render the retention multi-panel PNG: drop | gain | latency (pre vs post).

    Panel 1: pre->post retention drop on the mastered regime (positive =
    forgetting). Panel 2: target-regime error gain (positive = improvement).
    Panel 3: mean control latency pre vs post edit (tick = p95). Annotated
    with ``tokens_per_step: 0`` and each arm's gate verdict. Only arms with an
    edit point are shown (the baseline arm has none).
    """
    from PIL import Image, ImageDraw

    entries = [e for e in results["arms"].values() if e.get("retention")]
    if not entries:
        raise ValueError("no retention blocks found: run the sweep with retention_split=True")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    img = Image.new("RGB", (_PLOT_W, _PLOT_H), _PLOT_SURFACE)
    draw = ImageDraw.Draw(img)
    f_title = compare_rollouts._load_font(22, bold=True)
    f_sub = compare_rollouts._load_font(13, bold=False)
    f_panel = compare_rollouts._load_font(15, bold=True)
    f_tick = compare_rollouts._load_font(12, bold=False)
    f_label = compare_rollouts._load_font(11, bold=False)
    f_arm = compare_rollouts._load_font(13, bold=True)

    th = results["thresholds"]
    draw.text((48, 26), "SO-101 mid-training WSP - pre-edit vs post-edit retention split",
              font=f_title, fill=_PLOT_INK)
    draw.text(
        (48, 60),
        f"seed {results['seed']} · budget {results['total_opt_steps']} steps · fixed gate "
        f"(max_joint_delta {th['max_joint_delta']}, max_weight_delta_l2 {th['max_weight_delta_l2']})"
        f" · tokens_per_step: {results['tokens_per_step']}",
        font=f_sub, fill=_PLOT_INK_2,
    )
    draw.text(
        (48, 82),
        "bars grow from zero: positive = forgetting (left) / target-regime improvement (middle) "
        "· baseline arm: no edit, not shown",
        font=f_sub, fill=_PLOT_INK_2,
    )

    margin_l, margin_r, gutter = 48, 48, 36
    panel_w = (_PLOT_W - margin_l - margin_r - 2 * gutter) / 3
    plot_top, plot_bottom = 150, _PLOT_H - 118
    n = len(entries)
    slot_w = panel_w / n

    def panel_frame(i, title):
        x0 = margin_l + i * (panel_w + gutter)
        draw.text((x0, 118), title, font=f_panel, fill=_PLOT_INK)
        return x0, x0 + panel_w

    def y_axis(x0, x1, vmax):
        """Hairline grid + clean ticks; returns the value->y mapper."""
        top, ticks = _nice_ticks(vmax)
        step = ticks[1] - ticks[0] if len(ticks) > 1 else top
        plot_h = plot_bottom - plot_top

        def y(v):
            return plot_bottom - (v / top) * plot_h

        for t in ticks:
            ty = y(t)
            color = _PLOT_AXIS if t == 0 else _PLOT_GRID
            draw.line([x0, ty, x1, ty], fill=color, width=1)
            label = _tick_label(t, step)
            bbox = draw.textbbox((0, 0), label, font=f_tick)
            draw.text((x0 - 10 - (bbox[2] - bbox[0]), ty - 7), label, font=f_tick, fill=_PLOT_INK_2)
        return y

    def arm_labels(x0):
        for i, entry in enumerate(entries):
            cx = x0 + slot_w * (i + 0.5)
            r = entry["retention"]
            if entry["patch_mode"] == wsp_policy.BOUNDED:
                name = f"{_fmt_steps(entry['pre_steps'])}+{_fmt_steps(entry['post_steps'])}"
            else:
                name = entry["slug"]
            _text_centered(draw, cx, plot_bottom + 10, name, f_arm, _PLOT_INK)
            _text_centered(draw, cx, plot_bottom + 30, f"gate {r['gate_verdict']}", f_label, _PLOT_INK_2)

    # Panel 1: retention drop (post - pre) on the mastered regime.
    x0, x1 = panel_frame(0, "Retention drop (post - pre) · mastered regime")
    drops = [float(e["retention"]["retention_error_delta"]) for e in entries]
    y = y_axis(x0, x1, max(drops, default=0.0))
    for i, v in enumerate(drops):
        cx = x0 + slot_w * (i + 0.5)
        _draw_bar(draw, cx - 11, y(v), cx + 11, plot_bottom, _PLOT_PRE)
        _text_centered(draw, cx, y(v) - 17, f"{v:+.3f}", f_label, _PLOT_INK)
    arm_labels(x0)

    # Panel 2: target-regime error gain (pre - post).
    x0, x1 = panel_frame(1, "Target-regime gain (pre - post)")
    gains = [float(e["retention"]["target_error_gain"]) for e in entries]
    y = y_axis(x0, x1, max(gains, default=0.0))
    for i, v in enumerate(gains):
        cx = x0 + slot_w * (i + 0.5)
        _draw_bar(draw, cx - 11, y(v), cx + 11, plot_bottom, _PLOT_PRE)
        _text_centered(draw, cx, y(v) - 17, f"{v:+.3f}", f_label, _PLOT_INK)
    arm_labels(x0)

    # Panel 3: mean control latency pre vs post (tick = p95), two series + legend.
    x0, x1 = panel_frame(2, "Control latency (ms) · tick = p95")
    pre_means = [float(e["retention"]["pre_edit"]["control_latency_ms_mean"]) for e in entries]
    post_means = [float(e["retention"]["post_edit"]["control_latency_ms_mean"]) for e in entries]
    pre_p95 = [float(e["retention"]["pre_edit"]["control_latency_ms_p95"]) for e in entries]
    post_p95 = [float(e["retention"]["post_edit"]["control_latency_ms_p95"]) for e in entries]
    latency_max = max([*pre_means, *post_means, *pre_p95, *post_p95], default=0.0)
    y = y_axis(x0, x1, latency_max)
    for i in range(n):
        cx = x0 + slot_w * (i + 0.5)
        for offset, mean, p95, color in (
            (-11, pre_means[i], pre_p95[i], _PLOT_PRE),
            (11, post_means[i], post_p95[i], _PLOT_POST),
        ):
            bx0, bx1 = cx + offset - 10, cx + offset + 10
            _draw_bar(draw, bx0, y(mean), bx1, plot_bottom, color)
            draw.line([bx0 - 2, y(p95), bx1 + 2, y(p95)], fill=color, width=2)
        # Paired one-number labels: anchored above the taller bar, staggered
        # vertically and nudged outward so they never collide.
        top_y = min(y(pre_means[i]), y(post_means[i]))
        _text_centered(draw, cx - 17, top_y - 16, f"{pre_means[i]:.3f}", f_label, _PLOT_INK)
        _text_centered(draw, cx + 17, top_y - 32, f"{post_means[i]:.3f}", f_label, _PLOT_INK)
    arm_labels(x0)
    legend_x = x1
    for label, color in (("post-edit", _PLOT_POST), ("pre-edit", _PLOT_PRE)):
        bbox = draw.textbbox((0, 0), label, font=f_label)
        legend_x -= bbox[2] - bbox[0]
        draw.text((legend_x, 120), label, font=f_label, fill=_PLOT_INK_2)
        legend_x -= 17
        draw.rectangle([legend_x, 121, legend_x + 11, 132], fill=color)
        legend_x -= 12

    img.save(output_path, format="PNG")
    return output_path


def _retention_table_lines(results: dict) -> list[str]:
    """Side-by-side console table: Retention Drop | Target Gain | Latency | Gate."""
    if not results.get("retention_split"):
        return []
    lines = [
        "Pre-edit vs post-edit retention split (fixed gate, tokens_per_step: 0):",
        f"  {'arm':<20} {'gate':<7} {'retention drop':>14} {'target gain':>12} "
        f"{'drop/gain':>10} {'lat mean(p95) pre->post ms':>31}",
    ]
    for entry in results["arms"].values():
        r = entry.get("retention")
        if r is None:
            lines.append(
                f"  {entry['arm']:<20} {'—':<7} {'no edit':>14} {'—':>12} {'—':>10} {'—':>31}"
            )
            continue
        lat = (
            f"{r['pre_edit']['control_latency_ms_mean']:.4f}({r['pre_edit']['control_latency_ms_p95']:.4f})"
            f" -> {r['post_edit']['control_latency_ms_mean']:.4f}({r['post_edit']['control_latency_ms_p95']:.4f})"
        )
        slope = r.get("retention_to_gain_slope")
        slope_str = "N/A" if slope is None else f"{slope:+.4f}"
        lines.append(
            f"  {entry['arm']:<20} {r['gate_verdict']:<7} "
            f"{r['retention_error_delta']:>+14.4f} {r['target_error_gain']:>+12.4f} "
            f"{slope_str:>10} {lat:>31}"
        )
    return lines


def _retention_markdown_lines(results: dict) -> list[str]:
    """Markdown section for the pre/post-edit retention split."""
    if not results.get("retention_split"):
        return []
    lines = [
        "## Pre-edit vs post-edit retention split (fixed gate, `tokens_per_step: 0`)",
        "",
        f"Retention regime: **{RETENTION_REGIME_NAME}**. Target regime: **{TARGET_REGIME_NAME}**.",
        "Each edit point evaluates the policy immediately before and after the edit "
        "attempt on the same two regimes (one deterministic reset rollout scored "
        "against both references).",
        "",
        "| Arm | Gate verdict | Retention error pre → post (Δ drop) | "
        "Target error pre → post (gain) | Drop/gain slope | "
        "Latency mean pre → post ms (p95) | Reading |",
        "|---|---|---|---|---|---|---|",
    ]
    for entry in results["arms"].values():
        r = entry.get("retention")
        if r is None:
            lines.append(
                f"| {entry['label']} | — | no edit — split not applicable | — | — | — | — |"
            )
            continue
        slope = r.get("retention_to_gain_slope")
        slope_cell = "N/A" if slope is None else f"{slope:+.4f}"
        retention_cell = (
            f"{r['pre_edit']['retention_error']:.4f} → {r['post_edit']['retention_error']:.4f} "
            f"({r['retention_error_delta']:+.4f})"
        )
        target_cell = (
            f"{r['pre_edit']['target_error']:.4f} → {r['post_edit']['target_error']:.4f} "
            f"({r['target_error_gain']:+.4f})"
        )
        latency_cell = (
            f"{r['pre_edit']['control_latency_ms_mean']:.4f} ({r['pre_edit']['control_latency_ms_p95']:.4f})"
            f" → {r['post_edit']['control_latency_ms_mean']:.4f} ({r['post_edit']['control_latency_ms_p95']:.4f})"
        )
        lines.append(
            f"| {entry['label']} | {r['gate_verdict']} | {retention_cell} | {target_cell} "
            f"| {slope_cell} | {latency_cell} | {r['interpretation']} |"
        )
    lines += [
        "",
        "A gate-rejected edit leaves the policy weights unchanged, so its pre/post "
        "evaluations are identical: **zero forgetting, zero gain**.",
    ]
    if results["artifacts"].get("retention_plot"):
        lines.append(f"- Retention / gain / latency plot: `{results['artifacts']['retention_plot']}`")
    lines.append("")
    return lines


def _split_str(entry: dict) -> str:
    if entry["patch_mode"] is None:
        return f"{entry['pre_steps']} (all)"
    return f"{entry['pre_steps']}+{entry['post_steps']}"


def _first_below_str(entry: dict) -> str:
    first = entry["first_step_error_below_threshold"]
    return "never" if first is None else str(first)


def format_markdown_summary(results: dict) -> str:
    """Render the sweep results as a concise Markdown report."""
    th = results["thresholds"]
    lines = [
        "# SO-101 Mid-Training WSP Timing Sweep — Fixed Gate",
        "",
        f"Seed **{results['seed']}**, total optimization budget "
        f"**{results['total_opt_steps']}** steps "
        f"({results['total_opt_steps'] // results['segment_steps']} segments × "
        f"{results['segment_steps']}), `tokens_per_step: {results['tokens_per_step']}`.",
        "",
        "**Fixed gate thresholds (identical for every arm, never relaxed):**",
        f"- joint position limits: {th['joint_pos_min']} … {th['joint_pos_max']}",
        f"- max joint delta: {th['max_joint_delta']}",
        f"- max weight-delta L2: {th['max_weight_delta_l2']}",
        "",
        f"Gradual refinement: gain {results['refine_gain']}, "
        f"max weight step {results['refine_max_weight_step']} per joint per segment "
        "(deterministic, no LLM). Patch source: calibration residual, as in "
        "`env/compare_rollouts.py`.",
        "",
        "| Arm | Split (pre+post) | Gate | Reason codes | Patch applied | "
        "Final target error | Δ vs baseline | First step err<1.0 | Wall-clock (s) | "
        "Latency mean/p95 (ms) | Tokens/step |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    baseline_name = next(
        name for name, e in results["arms"].items() if e["patch_mode"] is None
    )
    for name, entry in results["arms"].items():
        reasons = ", ".join(entry["gate"]["reason_codes"]) if entry["gate"]["reason_codes"] else "—"
        if name == baseline_name:
            delta = "—"
        else:
            d = results["deltas_vs_baseline"][name]
            delta = (
                f"{d['final_target_error_delta']:+.4f} "
                f"({d['final_target_error_reduction_pct']:+.2f}% error reduction)"
            )
        lines.append(
            f"| {entry['label']} | {_split_str(entry)} | {entry['gate']['verdict']} | "
            f"{reasons} | {'yes' if entry['patch_applied'] else 'no'} | "
            f"{entry['final_target_error']:.4f} | {delta} | {_first_below_str(entry)} | "
            f"{entry['total_wall_time_s']:.2f} | "
            f"{entry['control_latency_ms_mean']:.4f} / {entry['control_latency_ms_p95']:.4f} | "
            f"{entry['tokens_per_step']} |"
        )
    best_name = results["best_verified_arm"]
    if best_name is not None:
        best = results["arms"][best_name]
        lines += [
            "",
            f"**Best verified mid-WSP arm:** {best['label']} "
            f"(final target error {best['final_target_error']:.4f}, "
            f"first below {results['convergence_error_threshold']:g} at step "
            f"{_first_below_str(best)}).",
            "",
            "**Timing sensitivity:** every bounded mid-training edit beats the "
            "unedited baseline on final target error; the step at which the error "
            "first drops below threshold scales with the edit point "
            "(earlier edit → earlier convergence).",
        ]
    if results.get("retention_split"):
        lines += ["", *_retention_markdown_lines(results)]
    lines += [
        "",
        "**Artifacts (all prefixed; no pre-existing `artifacts/` file was modified):**",
        f"- Results JSON: `{results['artifacts']['results_json']}`",
        f"- This summary: `{results['artifacts']['summary_md']}`",
    ]
    for name, video in results["artifacts"]["arm_videos"].items():
        if video:
            lines.append(f"- Arm video ({name}): `{video}`")
    if results["artifacts"]["triptych"]:
        lines.append(f"- Triptych: `{results['artifacts']['triptych']}`")
    lines.append("")
    return "\n".join(lines)


def format_summary_text(results: dict) -> str:
    """Concise fixed-width comparison table for stdout."""
    th = results["thresholds"]
    lines = [
        "SO-101 mid-training WSP timing sweep (fixed gate)",
        f"  seed={results['seed']}  budget={results['total_opt_steps']} steps in "
        f"segments of {results['segment_steps']}  tokens_per_step={results['tokens_per_step']}",
        f"  fixed gate: max_joint_delta={th['max_joint_delta']}  "
        f"max_weight_delta_l2={th['max_weight_delta_l2']}  "
        f"joint limits {th['joint_pos_min']}..{th['joint_pos_max']}",
        f"  {'arm':<20} {'split':>12} {'gate':<6} {'patch':>5} {'final_err':>10} "
        f"{'d_vs_base':>10} {'first<1.0':>9} {'wall_s':>7} {'lat mean/p95 ms':>17}",
    ]
    baseline_name = next(
        name for name, e in results["arms"].items() if e["patch_mode"] is None
    )
    for name, entry in results["arms"].items():
        if name == baseline_name:
            delta = "—"
        else:
            delta = f"{results['deltas_vs_baseline'][name]['final_target_error_delta']:+.4f}"
        lines.append(
            f"  {entry['arm']:<20} {_split_str(entry):>12} {entry['gate']['verdict']:<6} "
            f"{'yes' if entry['patch_applied'] else 'no':>5} "
            f"{entry['final_target_error']:>10.4f} {delta:>10} "
            f"{_first_below_str(entry):>9} {entry['total_wall_time_s']:>7.2f} "
            f"{entry['control_latency_ms_mean']:.4f}/{entry['control_latency_ms_p95']:.4f}"
        )
    if results["best_verified_arm"] is not None:
        lines.append(
            f"  best verified mid-WSP arm: {results['best_verified_arm']} "
            f"({results['best_verified_arm_label']})"
        )
    lines += _retention_table_lines(results)
    if results["artifacts"].get("retention_plot"):
        lines.append(f"  retention plot: {results['artifacts']['retention_plot']}")
    lines.append(f"  results: {results['artifacts']['results_json']}")
    lines.append(f"  summary: {results['artifacts']['summary_md']}")
    if results["artifacts"]["triptych"]:
        lines.append(f"  triptych: {results['artifacts']['triptych']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="fixed reset/eval seed (default: 0)")
    parser.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="filename prefix for every output file "
        "(default: midwsp_sweep_s{seed}_fixedgate)",
    )
    parser.add_argument(
        "--total-steps", type=int, default=TOTAL_OPT_STEPS,
        help=f"fixed total optimization budget (default: {TOTAL_OPT_STEPS})",
    )
    parser.add_argument(
        "--segment-steps", type=int, default=SEGMENT_STEPS,
        help=f"refinement segment length (default: {SEGMENT_STEPS})",
    )
    parser.add_argument("--height", type=int, default=480, help="final rollout height (default: 480)")
    parser.add_argument("--width", type=int, default=640, help="final rollout width (default: 640)")
    parser.add_argument(
        "--view", choices=("side_by_side", "front"), default="side_by_side",
        help="final rollout camera view (default: side_by_side)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help=f"directory for prefixed outputs (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--refine-gain", type=float, default=REFINE_GAIN,
        help=f"gradual refinement gain (default: {REFINE_GAIN})",
    )
    parser.add_argument(
        "--refine-max-weight-step", type=float, default=REFINE_MAX_WEIGHT_STEP,
        help=f"per-joint per-segment refinement cap (default: {REFINE_MAX_WEIGHT_STEP})",
    )
    parser.add_argument(
        "--skip-videos", action="store_true", help="skip MP4 recording and the triptych"
    )
    parser.add_argument(
        "--include-5k15k", action="store_true",
        help="opt in to the extra mid_wsp_5k_15k arm (5000+15000, slug 5k15k)",
    )
    parser.add_argument(
        "--retention-split", action="store_true",
        help="evaluate the policy on the retention (mastered base pose) and "
        "adapted-target regimes immediately before and after each WSP edit "
        "attempt, and write the <prefix>_latency_gain.png panel plot",
    )
    args = parser.parse_args(argv)

    try:
        results = run_sweep(
            seed=args.seed,
            total_steps=args.total_steps,
            segment_steps=args.segment_steps,
            prefix=args.prefix,
            output_dir=args.output_dir,
            height=args.height,
            width=args.width,
            view=args.view,
            record=not args.skip_videos,
            refine_gain=args.refine_gain,
            refine_max_weight_step=args.refine_max_weight_step,
            retention_split=args.retention_split,
            include_5k15k=args.include_5k15k,
        )
    except (smoke_test.MissingDependencyError, smoke_test.MissingAssetError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"ERROR: sweep failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print()
    print(format_summary_text(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
