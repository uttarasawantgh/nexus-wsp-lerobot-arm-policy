"""Tests for WSP patches, gate integration, comparison runner and demo summary."""

import json
import math

import numpy as np
import pytest

from env import baseline_rollout, compare_rollouts, smoke_test
from safety import gate
from wsp import policy as wsp_policy


@pytest.fixture(scope="module")
def env_module():
    return smoke_test.load_env_module(smoke_test.resolve_assets())


def test_wsp_adaptation_is_deterministic_for_fixed_seed(env_module, tmp_path):
    residual_a = compare_rollouts.measure_calibration_residual(env_module, seed=0)
    residual_b = compare_rollouts.measure_calibration_residual(env_module, seed=0)
    assert residual_a == residual_b

    patch_a = wsp_policy.compute_patch(wsp_policy.BOUNDED, residual_a)
    patch_b = wsp_policy.compute_patch(wsp_policy.BOUNDED, residual_b)
    assert patch_a == patch_b
    assert patch_a.nonzero_count < len(patch_a.delta_w)  # sparse

    # A second seed changes the residual/adaptation but is still repeatable.
    residual_other = compare_rollouts.measure_calibration_residual(env_module, seed=7)
    assert residual_other == compare_rollouts.measure_calibration_residual(env_module, seed=7)

    # Rollout metrics (excluding timing and paths) are deterministic too.
    run_a = compare_rollouts.run_comparison(
        steps=6, seed=0, height=48, width=64, record=False, output_dir=tmp_path / "a"
    )
    run_b = compare_rollouts.run_comparison(
        steps=6, seed=0, height=48, width=64, record=False, output_dir=tmp_path / "b"
    )
    for name in ("baseline", "wsp_rejected", "wsp_verified"):
        assert run_a[name]["final_target_error"] == run_b[name]["final_target_error"]
        assert run_a[name]["max_joint_delta"] == run_b[name]["max_joint_delta"]
        assert run_a[name]["delta_w"] == run_b[name]["delta_w"]
        assert run_a[name]["gate"]["verdict"] == run_b[name]["gate"]["verdict"]
        assert run_a[name]["gate"]["reason_codes"] == run_b[name]["gate"]["reason_codes"]
    assert run_a["wsp_verified"]["final_joint_state"] == run_b["wsp_verified"]["final_joint_state"]


def test_aggressive_patch_is_deterministically_rejected():
    patch = wsp_policy.compute_patch(wsp_policy.AGGRESSIVE)
    result_a, diag_a = compare_rollouts.gate_wsp_patch(patch)
    result_b, diag_b = compare_rollouts.gate_wsp_patch(patch)

    assert result_a == result_b
    assert diag_a == diag_b
    assert result_a.verdict == gate.REJECT
    assert result_a.passed is False
    assert result_a.safe_fallback is True
    assert result_a.reason_codes == (
        gate.JOINT_POSITION_LIMIT,
        gate.JOINT_DELTA_LIMIT,
        gate.WEIGHT_DELTA_NORM_LIMIT,
    )
    assert diag_a["base_target_pose"] == [7.5, -55.0, 65.0, 30.0, 10.0, 25.0]
    assert diag_a["candidate_joint_targets"] == [147.5, -55.0, 65.0, 30.0, 10.0, 115.0]
    assert diag_a["delta_l2_norm"] == pytest.approx(math.hypot(140.0, 90.0))
    assert diag_a["max_abs_joint_delta"] == 140.0
    assert result_a.checks["joint_position_limits"]["passed"] is False
    assert result_a.checks["joint_delta_limit"]["passed"] is False
    assert result_a.checks["weight_delta_norm"]["passed"] is False


def test_bounded_patch_passes_gate_and_improves_target_tracking(env_module, tmp_path):
    residual = compare_rollouts.measure_calibration_residual(env_module, seed=0)
    patch = wsp_policy.compute_patch(wsp_policy.BOUNDED, residual)
    result, diag = compare_rollouts.gate_wsp_patch(patch)
    assert result.verdict == gate.PASS
    assert result.reason_codes == ()
    assert result.safe_fallback is False
    assert all(check["passed"] for check in result.checks.values())
    assert patch.nonzero_count == 3  # sparse patch
    assert diag["delta_l2_norm"] <= compare_rollouts.COMPARISON_THRESHOLDS.max_weight_delta_l2
    assert diag["max_abs_joint_delta"] <= compare_rollouts.COMPARISON_THRESHOLDS.max_joint_delta

    metrics = compare_rollouts.run_comparison(
        steps=baseline_rollout.DEFAULT_STEPS,
        seed=0,
        height=48,
        width=64,
        record=False,
        output_dir=tmp_path,
    )
    baseline = metrics["baseline"]
    rejected = metrics["wsp_rejected"]
    verified = metrics["wsp_verified"]

    assert metrics["tokens_per_step"] == 0
    assert verified["gate"]["verdict"] == gate.PASS
    assert verified["gate"]["reason_codes"] == []
    assert verified["patch_applied"] is True
    assert rejected["gate"]["verdict"] == gate.REJECT
    assert rejected["gate"]["safe_fallback"] is True
    assert rejected["patch_applied"] is False
    assert rejected["fallback"] == "hold_reset_pose"
    assert rejected["pre_gate_candidate"]["mode"] == wsp_policy.AGGRESSIVE

    # Clear before/after contrast: baseline is visibly/measurably short of the
    # shifted target; the gate-approved WSP patch substantially reduces error.
    assert baseline["final_target_error"] > 5.0
    assert verified["final_target_error"] < 0.1 * baseline["final_target_error"]
    assert verified["final_target_error"] < 0.1
    target_pan = metrics["target_pose"][0]
    assert abs(verified["final_joint_state"][0] - target_pan) < abs(
        baseline["final_joint_state"][0] - target_pan
    )
    assert verified["delta_l2_norm"] > 0.0
    assert verified["delta_l2_norm"] <= compare_rollouts.COMPARISON_THRESHOLDS.max_weight_delta_l2
    assert verified["max_joint_delta"] <= gate.DEFAULT_MAX_JOINT_DELTA
    for name in ("baseline", "wsp_rejected", "wsp_verified"):
        entry = metrics[name]
        for key in (
            "seed",
            "steps",
            "final_target_error",
            "max_joint_delta",
            "delta_l2_norm",
            "control_latency_ms",
            "gate",
            "tokens_per_step",
        ):
            assert key in entry, f"{name} missing {key}"
        assert entry["seed"] == 0
        assert entry["steps"] == baseline_rollout.DEFAULT_STEPS
        assert entry["tokens_per_step"] == 0
        assert len(entry["control_latency_ms"]) == entry["steps"]

    saved = json.loads((tmp_path / "comparison_metrics.json").read_text())
    assert saved == metrics

    summary = json.loads((tmp_path / "demo_summary.json").read_text())
    assert summary["tokens_per_step"] == 0
    assert summary["before_after"]["absolute_error_reduction"] > 5.0
    assert summary["before_after"]["error_reduction_pct"] > 90.0
    assert summary["before_after"]["improvement_factor"] > 10.0
    assert summary["gate_verdicts"]["wsp_rejected"]["verdict"] == gate.REJECT
    assert summary["gate_verdicts"]["wsp_rejected"]["safe_fallback"] is True
    assert summary["gate_verdicts"]["wsp_rejected"]["fallback"] == "hold_reset_pose"
    assert summary["gate_verdicts"]["wsp_verified"]["verdict"] == gate.PASS
    for name in ("baseline", "wsp_rejected", "wsp_verified"):
        assert summary["tokens_per_step_by_run"][name] == 0
        assert summary["latency_ms"][name]["samples"] == baseline_rollout.DEFAULT_STEPS
    markdown = (tmp_path / "demo_summary.md").read_text()
    for label in ("Baseline", "WSP Rejected (Gate Hold)", "WSP Verified", "tokens_per_step: 0"):
        assert label in markdown


def test_compose_triptych_writes_labeled_three_panel_video(tmp_path):
    import imageio.v2 as imageio

    paths = []
    for idx in range(3):
        path = tmp_path / f"panel_{idx}.mp4"
        writer = imageio.get_writer(
            path, fps=30, codec="libx264", quality=8, macro_block_size=1
        )
        for frame_idx in range(3):
            frame = np.full((48, 64, 3), 80 + 20 * idx + frame_idx, dtype=np.uint8)
            writer.append_data(frame)
        writer.close()
        paths.append(path)

    output = compare_rollouts.compose_triptych(
        paths,
        ("Baseline", "WSP Rejected (Gate Hold)", "WSP Verified"),
        ("gate PASS", "gate REJECT", "gate PASS"),
        tmp_path / "triptych.mp4",
        panel_width=64,
        fps=30,
    )
    assert output.is_file()
    reader = imageio.get_reader(output, format="ffmpeg")
    try:
        assert reader.count_frames() == 3
        frame = reader.get_data(0)
        assert frame.shape == (48, 192, 3)
        # Label banner is dark at the top-left of each panel.
        for panel in range(3):
            pixel = frame[0, panel * 64 + 1]
            assert int(pixel.max()) < 90
    finally:
        reader.close()
