"""Tests for the mid-training WSP timing sweep (wsp/so101_sweep.py).

The MuJoCo-dependent tests use a tiny 400-step budget (20-step segments) so
the whole five-arm sweep finishes in a few seconds; everything else is pure.
"""

import json

import numpy as np
import pytest

from env import baseline_rollout, compare_rollouts, smoke_test
from safety import gate
from wsp import policy as wsp_policy
from wsp import so101_sweep

# Tiny budget that keeps every split (50/75/90%) aligned to the segment length.
TINY_TOTAL = 400
TINY_SEGMENT = 20
TINY_ARMS = so101_sweep.build_arms(TINY_TOTAL, TINY_SEGMENT)
# Legacy artifact basenames that must never be (over)written by a sweep.
LEGACY_ARTIFACT_NAMES = {
    "baseline.mp4",
    "baseline_metrics.json",
    "wsp_rejected.mp4",
    "wsp_verified.mp4",
    "demo_triptych.mp4",
    "comparison_metrics.json",
    "demo_summary.json",
    "demo_summary.md",
    "smoke_preview.mp4",
    "smoke_frame.png",
}


@pytest.fixture(scope="module")
def env_module():
    return smoke_test.load_env_module(smoke_test.resolve_assets())


def test_default_arms_mirror_pendulum_sweep_splits():
    arms = so101_sweep.build_arms()
    by_name = {arm.name: arm for arm in arms}
    assert set(by_name) == {
        "baseline",
        "mid_wsp_10k_10k",
        "mid_wsp_15k_5k",
        "mid_wsp_18k_2k",
        "wsp_rejected",
    }
    assert [arm.patch_mode for arm in arms].count(None) == 1
    baseline = by_name["baseline"]
    assert baseline.patch_mode is None
    assert baseline.pre_steps == so101_sweep.TOTAL_OPT_STEPS
    assert baseline.post_steps == 0
    expected_splits = {
        "mid_wsp_10k_10k": (10_000, 10_000),
        "mid_wsp_15k_5k": (15_000, 5_000),
        "mid_wsp_18k_2k": (18_000, 2_000),
    }
    for name, (pre, post) in expected_splits.items():
        assert by_name[name].pre_steps == pre
        assert by_name[name].post_steps == post
        assert by_name[name].patch_mode == wsp_policy.BOUNDED
    rejected = by_name["wsp_rejected"]
    assert rejected.patch_mode == wsp_policy.AGGRESSIVE
    assert (rejected.pre_steps, rejected.post_steps) == (10_000, 10_000)
    for arm in arms:
        assert arm.pre_steps % so101_sweep.SEGMENT_STEPS == 0
        assert arm.post_steps % so101_sweep.SEGMENT_STEPS == 0
        assert arm.pre_steps + arm.post_steps == so101_sweep.TOTAL_OPT_STEPS
    assert len({arm.slug for arm in arms}) == len(arms)
    assert {arm.slug for arm in arms} == {"baseline", "10k10k", "15k5k", "18k2k", "rejected"}


def test_build_arms_and_sweep_arm_validation():
    # total budget must be a multiple of the segment length...
    with pytest.raises(ValueError):
        so101_sweep.build_arms(total_steps=1_000, segment_steps=300)
    # ...and so must every mid-split (1000 * 0.75 = 750 is not a multiple of 400).
    with pytest.raises(ValueError):
        so101_sweep.build_arms(total_steps=1_000, segment_steps=400)
    # a mid-training edit needs both a pre-edit and a post-edit budget.
    with pytest.raises(ValueError):
        so101_sweep.SweepArm(
            name="edge_pre", slug="edge_pre", label="edge", pre_steps=0, post_steps=100,
            patch_mode=wsp_policy.BOUNDED,
        )
    with pytest.raises(ValueError):
        so101_sweep.SweepArm(
            name="edge_post", slug="edge_post", label="edge", pre_steps=100, post_steps=0,
            patch_mode=wsp_policy.AGGRESSIVE,
        )
    with pytest.raises(ValueError):
        so101_sweep.SweepArm(
            name="edge_mode", slug="edge_mode", label="edge", pre_steps=50, post_steps=50,
            patch_mode="bananas",
        )
    # run_sweep requires exactly one baseline arm aligned to the budget.
    two_baselines = tuple(a for a in TINY_ARMS if a.patch_mode is None) * 2
    with pytest.raises(ValueError):
        so101_sweep.run_sweep(
            total_steps=TINY_TOTAL, segment_steps=TINY_SEGMENT, arms=two_baselines,
            output_dir="/nonexistent-skip", record=False,
        )
    with pytest.raises(ValueError):
        so101_sweep.run_sweep(
            total_steps=TINY_TOTAL, segment_steps=TINY_SEGMENT,
            arms=(TINY_ARMS[1],),  # 400-budget arm under a mismatched total
            output_dir="/nonexistent-skip", record=False,
        )


def test_refine_weights_is_capped_residual_feedback():
    weights = np.asarray(so101_sweep.BASE_TARGET_POSE, dtype=np.float64)
    target = np.asarray(so101_sweep.TARGET_POSE, dtype=np.float64)
    settled = np.asarray(baseline_rollout.HOME_POSE, dtype=np.float64)

    updated = so101_sweep.refine_weights(weights, settled)
    expected = weights + np.clip(target - settled, -0.15, 0.15)
    assert np.allclose(updated, expected)
    assert updated.shape == weights.shape

    # A small residual (below the cap) is applied exactly.
    near = target - np.full(target.shape, 0.01)
    assert np.allclose(so101_sweep.refine_weights(weights, near), weights + 0.01)

    # The custom gain / cap are honoured.
    big = so101_sweep.refine_weights(weights, settled, gain=2.0, max_step=0.5)
    assert np.allclose(big, weights + np.clip(2.0 * (target - settled), -0.5, 0.5))
    assert np.abs(big - weights).max() == pytest.approx(0.5)

    with pytest.raises(ValueError):
        so101_sweep.refine_weights(weights[:3], settled)


def test_one_fixed_gate_configuration_for_every_arm():
    # The sweep uses exactly the (fixed) tabletop-comparison gate config.
    assert so101_sweep.SWEEP_THRESHOLDS == compare_rollouts.COMPARISON_THRESHOLDS
    assert so101_sweep.SWEEP_THRESHOLDS.max_joint_delta == 10.0
    assert so101_sweep.SWEEP_THRESHOLDS.max_weight_delta_l2 == 20.0
    assert so101_sweep.SWEEP_THRESHOLDS.joint_pos_min == gate.DEFAULT_JOINT_MIN
    assert so101_sweep.SWEEP_THRESHOLDS.joint_pos_max == gate.DEFAULT_JOINT_MAX
    assert so101_sweep.thresholds_dict(so101_sweep.SWEEP_THRESHOLDS) == {
        "joint_pos_min": list(gate.DEFAULT_JOINT_MIN),
        "joint_pos_max": list(gate.DEFAULT_JOINT_MAX),
        "max_joint_delta": 10.0,
        "max_weight_delta_l2": 20.0,
    }

    # A representative mid-training residual yields a bounded patch that passes
    # the fixed gate, while the aggressive preset is rejected on all three checks.
    residual = (4.5, 0.0, 1.95, 0.0, 0.0, -2.0)
    bounded = wsp_policy.compute_patch(wsp_policy.BOUNDED, residual)
    passed, _ = compare_rollouts.gate_wsp_patch(
        bounded, so101_sweep.BASE_TARGET_POSE, so101_sweep.SWEEP_THRESHOLDS
    )
    assert passed.verdict == gate.PASS
    assert passed.reason_codes == ()
    assert passed.safe_fallback is False

    aggressive = wsp_policy.compute_patch(wsp_policy.AGGRESSIVE)
    rejected, _ = compare_rollouts.gate_wsp_patch(
        aggressive, so101_sweep.BASE_TARGET_POSE, so101_sweep.SWEEP_THRESHOLDS
    )
    assert rejected.verdict == gate.REJECT
    assert rejected.safe_fallback is True
    assert rejected.reason_codes == (
        gate.JOINT_POSITION_LIMIT,
        gate.JOINT_DELTA_LIMIT,
        gate.WEIGHT_DELTA_NORM_LIMIT,
    )


def test_default_prefix_encodes_experiment_seed_and_gate():
    assert so101_sweep.default_prefix(0) == "midwsp_sweep_s0_fixedgate"
    assert so101_sweep.default_prefix(7) == "midwsp_sweep_s7_fixedgate"


def test_prefixed_path_refuses_non_prefixed_names(tmp_path):
    path = so101_sweep._prefixed_path(tmp_path, "pfx", "_results.json")
    assert path == tmp_path / "pfx_results.json"
    assert path.name.startswith("pfx")
    # The guard fires if a suffix would ever produce a legacy (unprefixed) name.
    with pytest.raises(AssertionError):
        so101_sweep._prefixed_path(tmp_path, "", "baseline.mp4")


def _tiny_sweep(output_dir, record, arms=TINY_ARMS, prefix="unit_midwsp_s0_fixedgate"):
    return so101_sweep.run_sweep(
        seed=0,
        total_steps=TINY_TOTAL,
        segment_steps=TINY_SEGMENT,
        arms=arms,
        prefix=prefix,
        output_dir=output_dir,
        height=48,
        width=64,
        record=record,
    )


def test_tiny_sweep_end_to_end(env_module, tmp_path):
    prefix = "unit_midwsp_s0_fixedgate"
    results = _tiny_sweep(tmp_path, record=False, prefix=prefix)

    arms = results["arms"]
    assert set(arms) == {arm.name for arm in TINY_ARMS}
    assert results["tokens_per_step"] == 0
    assert results["seed"] == 0
    assert results["thresholds"] == so101_sweep.thresholds_dict(so101_sweep.SWEEP_THRESHOLDS)
    assert results["total_opt_steps"] == TINY_TOTAL
    assert results["segment_steps"] == TINY_SEGMENT

    baseline = arms["baseline"]
    assert baseline["patch_mode"] is None
    assert baseline["patch_applied"] is False
    assert baseline["gate"]["verdict"] == gate.PASS
    assert baseline["mid_eval_before_patch"] is None
    assert baseline["tokens_per_step"] == 0
    assert baseline["first_step_error_below_threshold"] is None  # never converges

    bounded = [e for e in arms.values() if e["patch_mode"] == wsp_policy.BOUNDED]
    assert len(bounded) == 3
    for entry in bounded:
        assert entry["gate"]["verdict"] == gate.PASS
        assert entry["gate"]["reason_codes"] == []
        assert entry["patch_applied"] is True
        assert entry["fallback"] is None
        assert entry["patch_source"] == "deterministic_calibration_residual"
        assert entry["tokens_per_step"] == 0
        assert entry["final_target_error"] < 1.0
        assert entry["final_target_error"] < baseline["final_target_error"]
        assert entry["mid_eval_after_patch"]["final_target_error"] < (
            entry["mid_eval_before_patch"]["final_target_error"]
        )
        assert entry["first_step_error_below_threshold"] is not None
        assert entry["total_wall_time_s"] > 0

    # Timing sensitivity: the earlier the mid-training edit, the earlier the
    # trajectory first drops below the convergence threshold.
    firsts = [e["first_step_error_below_threshold"] for e in bounded]
    by_pre = sorted(bounded, key=lambda e: e["pre_steps"])
    assert [e["first_step_error_below_threshold"] for e in by_pre] == sorted(firsts)

    rejected = arms["wsp_rejected"]
    assert rejected["gate"]["verdict"] == gate.REJECT
    assert rejected["gate"]["safe_fallback"] is True
    assert rejected["gate"]["reason_codes"] == [
        gate.JOINT_POSITION_LIMIT,
        gate.JOINT_DELTA_LIMIT,
        gate.WEIGHT_DELTA_NORM_LIMIT,
    ]
    assert rejected["patch_applied"] is False
    assert rejected["fallback"] == "hold_reset_pose"
    assert rejected["final_target_error"] > baseline["final_target_error"]

    # Deltas vs baseline and best-arm selection.
    deltas = results["deltas_vs_baseline"]
    assert set(deltas) == set(arms) - {"baseline"}
    for entry in bounded:
        assert deltas[entry["arm"]]["final_target_error_delta"] < 0
        assert deltas[entry["arm"]]["final_target_error_reduction_pct"] > 0
    assert deltas["wsp_rejected"]["final_target_error_delta"] > 0
    best_name = results["best_verified_arm"]
    assert best_name in {e["arm"] for e in bounded}
    best_error = float(arms[best_name]["final_target_error"])
    assert best_error == min(float(e["final_target_error"]) for e in bounded)

    # Prefixed outputs only; legacy artifact names are never produced.
    results_path = tmp_path / f"{prefix}_results.json"
    summary_path = tmp_path / f"{prefix}_summary.md"
    assert results_path.is_file() and summary_path.is_file()
    created = {p.name for p in tmp_path.iterdir()}
    assert LEGACY_ARTIFACT_NAMES.isdisjoint(created)
    assert all(name.startswith(prefix) for name in created)
    loaded = json.loads(results_path.read_text())
    assert loaded["arms"]["baseline"]["final_target_error"] == (
        baseline["final_target_error"]
    )

    markdown = summary_path.read_text()
    assert "tokens_per_step: 0" in markdown
    assert "max joint delta: 10.0" in markdown
    assert "max weight-delta L2: 20.0" in markdown
    for entry in arms.values():
        assert entry["label"] in markdown


def test_tiny_sweep_is_deterministic(env_module, tmp_path):
    arms = tuple(a for a in TINY_ARMS if a.name in ("baseline", "mid_wsp_200_200"))
    run_a = _tiny_sweep(tmp_path / "a", record=False, arms=arms, prefix="det_a")
    run_b = _tiny_sweep(tmp_path / "b", record=False, arms=arms, prefix="det_b")
    for name in ("baseline", "mid_wsp_200_200"):
        a, b = run_a["arms"][name], run_b["arms"][name]
        assert a["final_target_error"] == b["final_target_error"]
        assert a["final_joint_state"] == b["final_joint_state"]
        assert a["delta_w"] == b["delta_w"]
        assert a["gate"]["verdict"] == b["gate"]["verdict"]
        assert a["gate"]["reason_codes"] == b["gate"]["reason_codes"]
        assert a["first_step_error_below_threshold"] == b["first_step_error_below_threshold"]
        assert a["trajectory"] == b["trajectory"]
    assert run_a["best_verified_arm"] == run_b["best_verified_arm"]


def test_tiny_sweep_record_writes_prefixed_videos_and_triptych(env_module, tmp_path):
    prefix = "unit_midwsp_rec_s0_fixedgate"
    arms = tuple(a for a in TINY_ARMS if a.name in ("baseline", "mid_wsp_200_200", "wsp_rejected"))
    results = _tiny_sweep(tmp_path, record=True, arms=arms, prefix=prefix)

    created = {p.name for p in tmp_path.iterdir()}
    # Every file carries the prefix; no legacy artifact name is ever produced.
    assert LEGACY_ARTIFACT_NAMES.isdisjoint(created)
    assert all(name.startswith(prefix) for name in created)
    for slug in ("baseline", "200200", "rejected"):
        assert (tmp_path / f"{prefix}_{slug}.mp4").is_file()
    # Triptych compares Baseline | WSP Rejected (Gate Hold) | best verified arm.
    triptych = tmp_path / f"{prefix}_triptych.mp4"
    assert triptych.is_file()
    assert results["artifacts"]["triptych"] == str(triptych)
    assert results["best_verified_arm"] == "mid_wsp_200_200"
    assert results["artifacts"]["arm_videos"]["wsp_rejected"].endswith(
        f"{prefix}_rejected.mp4"
    )
