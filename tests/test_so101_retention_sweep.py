"""Tests for the pre-edit vs post-edit retention split in wsp/so101_sweep.py.

MuJoCo-dependent tests use the same tiny 400-step budget (20-step segments) as
tests/test_so101_sweep.py so the five-arm sweep stays a few seconds long.
"""

import json

import pytest

from env import compare_rollouts, smoke_test
from safety import gate
from wsp import policy as wsp_policy
from wsp import so101_sweep

TINY_TOTAL = 400
TINY_SEGMENT = 20
TINY_ARMS = so101_sweep.build_arms(TINY_TOTAL, TINY_SEGMENT)
# Pre-existing artifact basenames (legacy demo + first sweep run) that a
# retention run must never produce or overwrite.
PROTECTED_ARTIFACT_NAMES = {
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
    "midwsp_sweep_s0_fixedgate_results.json",
    "midwsp_sweep_s0_fixedgate_summary.md",
    "midwsp_sweep_s0_fixedgate_baseline.mp4",
    "midwsp_sweep_s0_fixedgate_10k10k.mp4",
    "midwsp_sweep_s0_fixedgate_15k5k.mp4",
    "midwsp_sweep_s0_fixedgate_18k2k.mp4",
    "midwsp_sweep_s0_fixedgate_rejected.mp4",
    "midwsp_sweep_s0_fixedgate_triptych.mp4",
}


@pytest.fixture(scope="module")
def env_module():
    return smoke_test.load_env_module(smoke_test.resolve_assets())


def _pre(steps=60, seed=11, retention_error=16.0, target_error=6.0,
         lat_mean=0.020, lat_p95=0.040):
    return {
        "steps": steps,
        "seed": seed,
        "tokens_per_step": 0,
        "retention_error": retention_error,
        "target_error": target_error,
        "control_latency_ms_mean": lat_mean,
        "control_latency_ms_p95": lat_p95,
    }


def test_build_retention_block_deltas_and_flags():
    pre = _pre()
    post = _pre(retention_error=23.5, target_error=0.3, lat_mean=0.024)
    block = so101_sweep.build_retention_block(
        pre, post, patch_applied=True, gate_verdict=gate.PASS, reason_codes=()
    )
    assert block["retention_error_delta"] == 7.5  # positive = forgetting
    assert block["target_error_gain"] == 5.7  # positive = improvement
    assert block["latency_mean_delta_ms"] == 0.004
    assert block["forgetting"] is True
    assert block["patch_applied"] is True
    assert block["gate_verdict"] == gate.PASS
    assert block["tokens_per_step"] == 0
    assert "cost of retention" in block["interpretation"]
    assert block["pre_edit"] is pre and block["post_edit"] is post

    # Improvement without retention loss.
    keep = _pre(retention_error=16.0, target_error=0.3)
    block_keep = so101_sweep.build_retention_block(
        pre, keep, patch_applied=True, gate_verdict=gate.PASS, reason_codes=()
    )
    assert block_keep["retention_error_delta"] == 0.0
    assert block_keep["forgetting"] is False
    assert "without retention loss" in block_keep["interpretation"]


def test_build_retention_block_slope_and_null_guard():
    pre = _pre(retention_error=16.0, target_error=6.0)
    post = _pre(retention_error=23.5, target_error=0.3)
    block = so101_sweep.build_retention_block(
        pre, post, patch_applied=True, gate_verdict=gate.PASS, reason_codes=()
    )
    # retention_error_delta / target_error_gain = 7.5 / 5.7
    assert block["retention_to_gain_slope"] == round(7.5 / 5.7, 4)

    # |target_error_gain| <= 1e-12 -> slope is null / N/A.
    same = _pre(retention_error=18.0, target_error=6.0)
    zero_gain = so101_sweep.build_retention_block(
        pre, same, patch_applied=True, gate_verdict=gate.PASS, reason_codes=()
    )
    assert zero_gain["target_error_gain"] == 0.0
    assert zero_gain["retention_to_gain_slope"] is None


def test_opt_in_mid_wsp_5k_15k_arm():
    # Not part of the default arm set.
    default_names = {a.name for a in so101_sweep.build_arms()}
    assert "mid_wsp_5k_15k" not in default_names

    arms = so101_sweep.build_arms(include_5k15k=True)
    by_name = {a.name: a for a in arms}
    assert "mid_wsp_5k_15k" in by_name
    arm = by_name["mid_wsp_5k_15k"]
    assert arm.slug == "5k15k"
    assert arm.pre_steps == 5000
    assert arm.post_steps == 15000
    assert arm.patch_mode == wsp_policy.BOUNDED
    # Same fixed gate configuration and deterministic patch source for every arm.
    assert so101_sweep.SWEEP_THRESHOLDS is compare_rollouts.COMPARISON_THRESHOLDS
    assert arm.pre_steps + arm.post_steps == so101_sweep.TOTAL_OPT_STEPS

    # Opt-in arm still must fit the total budget / segment alignment.
    with pytest.raises(ValueError):
        so101_sweep.build_arms(TINY_TOTAL, TINY_SEGMENT, include_5k15k=True)


def test_build_retention_block_rejected_edit_is_zero_delta():
    pre = _pre(retention_error=16.75, target_error=6.13, lat_mean=0.0233)
    # A rejected edit leaves the policy unchanged -> identical post evaluation.
    post = _pre(retention_error=16.75, target_error=6.13, lat_mean=0.0233)
    block = so101_sweep.build_retention_block(
        pre,
        post,
        patch_applied=False,
        gate_verdict=gate.REJECT,
        reason_codes=(gate.JOINT_POSITION_LIMIT, gate.JOINT_DELTA_LIMIT, gate.WEIGHT_DELTA_NORM_LIMIT),
        fallback="hold_reset_pose",
    )
    assert block["retention_error_delta"] == 0.0
    assert block["target_error_gain"] == 0.0
    assert block["retention_to_gain_slope"] is None
    assert block["latency_mean_delta_ms"] == 0.0
    assert block["forgetting"] is False
    assert block["patch_applied"] is False
    assert block["gate_verdict"] == gate.REJECT
    assert block["fallback"] == "hold_reset_pose"
    assert block["reason_codes"] == [
        gate.JOINT_POSITION_LIMIT,
        gate.JOINT_DELTA_LIMIT,
        gate.WEIGHT_DELTA_NORM_LIMIT,
    ]
    assert "no forgetting and no gain" in block["interpretation"]


def test_aggressive_edit_rejected_under_fixed_gate():
    # Gate-rejection handling for the retention arm: the aggressive preset fails
    # all three checks under the one fixed threshold configuration.
    aggressive = wsp_policy.compute_patch(wsp_policy.AGGRESSIVE)
    result, diag = compare_rollouts.gate_wsp_patch(
        aggressive, so101_sweep.BASE_TARGET_POSE, so101_sweep.SWEEP_THRESHOLDS
    )
    assert result.verdict == gate.REJECT
    assert result.safe_fallback is True
    assert result.reason_codes == (
        gate.JOINT_POSITION_LIMIT,
        gate.JOINT_DELTA_LIMIT,
        gate.WEIGHT_DELTA_NORM_LIMIT,
    )
    assert diag["thresholds"]["max_joint_delta"] == 10.0
    assert diag["thresholds"]["max_weight_delta_l2"] == 20.0


def test_tiny_retention_sweep_end_to_end(env_module, tmp_path):
    prefix = "unit_ret_s0_fixedgate"
    results = so101_sweep.run_sweep(
        seed=0,
        total_steps=TINY_TOTAL,
        segment_steps=TINY_SEGMENT,
        arms=TINY_ARMS,
        prefix=prefix,
        output_dir=tmp_path,
        height=48,
        width=64,
        record=False,
        retention_split=True,
    )

    assert results["retention_split"] is True
    assert results["tokens_per_step"] == 0
    assert set(results["retention"]) == {arm.name for arm in TINY_ARMS}

    bounded = [e for e in results["arms"].values() if e["patch_mode"] == wsp_policy.BOUNDED]
    assert len(bounded) == 3
    for entry in bounded:
        r = entry["retention"]
        assert r is not None
        assert r["gate_verdict"] == gate.PASS
        assert r["patch_applied"] is True
        # Bounded edit: forgetting on the mastered regime, gain on the target regime.
        assert r["retention_error_delta"] > 0
        assert r["forgetting"] is True
        assert r["target_error_gain"] > 0
        for evals in (r["pre_edit"], r["post_edit"]):
            assert evals["tokens_per_step"] == 0
            assert evals["control_latency_ms_mean"] > 0
            # With 60 samples the 95th percentile can sit slightly below the
            # mean when a few slow calls skew the tail, so only require > 0.
            assert evals["control_latency_ms_p95"] > 0
            assert evals["retention_error"] > 0
            assert evals["target_error"] > 0
        assert r["pre_edit"]["target_error"] > r["post_edit"]["target_error"]
        assert r["pre_edit"]["retention_error"] < r["post_edit"]["retention_error"]
        assert "cost of retention" in r["interpretation"]

    rejected = results["arms"]["wsp_rejected"]
    r = rejected["retention"]
    assert r["gate_verdict"] == gate.REJECT
    assert r["patch_applied"] is False
    assert r["fallback"] == "hold_reset_pose"
    # Gate held the edit: identical pre/post policy -> zero forgetting, zero gain.
    assert r["retention_error_delta"] == 0.0
    assert r["target_error_gain"] == 0.0
    assert r["forgetting"] is False
    assert r["pre_edit"]["retention_error"] == r["post_edit"]["retention_error"]
    assert r["pre_edit"]["target_error"] == r["post_edit"]["target_error"]
    assert "no forgetting and no gain" in r["interpretation"]

    baseline = results["arms"]["baseline"]
    assert baseline["retention"] is None  # no edit point -> split not applicable
    assert results["retention"]["baseline"] is None

    # Prefixed, non-destructive outputs (nothing legacy, nothing unprefixed).
    created = {p.name for p in tmp_path.iterdir()}
    assert PROTECTED_ARTIFACT_NAMES.isdisjoint(created)
    assert all(name.startswith(prefix) for name in created)
    expected = {
        f"{prefix}_results.json",
        f"{prefix}_summary.md",
        f"{prefix}_latency_gain.png",
    }
    assert expected <= created

    # The PNG is a real, non-trivial image.
    png = tmp_path / f"{prefix}_latency_gain.png"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert png.stat().st_size > 10_000

    # Results JSON round-trips the retention blocks.
    loaded = json.loads((tmp_path / f"{prefix}_results.json").read_text())
    assert loaded["retention_split"] is True
    assert (
        loaded["arms"]["wsp_rejected"]["retention"]["retention_error_delta"] == 0.0
    )
    assert loaded["retention"]["baseline"] is None

    # Markdown and console summaries carry the side-by-side retention table.
    markdown = (tmp_path / f"{prefix}_summary.md").read_text()
    assert "Pre-edit vs post-edit retention split" in markdown
    assert "tokens_per_step: 0" in markdown
    assert "Retention error pre → post (Δ drop)" in markdown
    assert "zero forgetting, zero gain" in markdown
    console = so101_sweep.format_summary_text(results)
    assert "retention drop" in console and "target gain" in console
    assert "REJECT" in console  # rejected arm row carries its gate verdict


def test_retention_split_is_off_by_default(env_module, tmp_path):
    prefix = "unit_noret_s0_fixedgate"
    arms = tuple(a for a in TINY_ARMS if a.name in ("baseline", "mid_wsp_200_200"))
    results = so101_sweep.run_sweep(
        seed=0,
        total_steps=TINY_TOTAL,
        segment_steps=TINY_SEGMENT,
        arms=arms,
        prefix=prefix,
        output_dir=tmp_path,
        height=48,
        width=64,
        record=False,
    )
    assert results["retention_split"] is False
    assert "retention" not in results
    for entry in results["arms"].values():
        assert "retention" not in entry
    # No retention plot is written when the split is disabled.
    created = {p.name for p in tmp_path.iterdir()}
    assert all(name.startswith(prefix) for name in created)
    assert f"{prefix}_latency_gain.png" not in created
    assert so101_sweep._retention_table_lines(results) == []
    assert so101_sweep._retention_markdown_lines(results) == []
