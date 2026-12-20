"""Unit tests for the deterministic safety / feasibility gate."""

import json
import math

import pytest

from safety import gate

CURRENT = (0.0, -60.0, 60.0, 35.0, 0.0, 30.0)
VALID_TARGET = (1.0, -60.0, 60.0, 35.0, 0.0, 31.0)


def test_valid_patch_passes():
    result = gate.evaluate_patch(
        gate.CandidatePatch(VALID_TARGET, (0.1, -0.2)), CURRENT
    )
    assert result.verdict == gate.PASS
    assert result.passed is True
    assert result.reason_codes == ()
    assert result.safe_fallback is False
    assert set(result.checks) == {"joint_position_limits", "joint_delta_limit", "weight_delta_norm"}
    assert all(check["passed"] for check in result.checks.values())
    assert all(check["reason_code"] is None for check in result.checks.values())
    assert result.checks["joint_delta_limit"]["measured"]["max_abs_delta"] == 1.0
    assert result.checks["weight_delta_norm"]["measured"]["l2_norm"] == pytest.approx(
        math.hypot(0.1, 0.2)
    )
    assert result.checks["weight_delta_norm"]["threshold"]["max_weight_delta_l2"] == 1.0


def test_empty_weight_delta_passes():
    result = gate.evaluate_patch(gate.CandidatePatch(VALID_TARGET), CURRENT)
    assert result.verdict == gate.PASS
    assert result.checks["weight_delta_norm"]["measured"] == {"l2_norm": 0.0, "num_weights": 0}


@pytest.mark.parametrize(
    "target, joint, over",
    [
        ((0.0, -60.0, 60.0, 35.0, 0.0, 100.5), 5, 0.5),  # above max
        ((0.0, -60.0, 60.0, 35.0, 0.0, -0.25), 5, 0.25),  # below min
        ((0.0, -60.0, 60.0, 35.0, 181.0, 30.0), 4, 1.0),  # wrist_roll above max
    ],
)
def test_joint_position_limit_rejected(target, joint, over):
    # Current state equals target so only the position-limit check can fail.
    result = gate.evaluate_patch(gate.CandidatePatch(target), target)
    assert result.verdict == gate.REJECT
    assert result.passed is False
    assert result.reason_codes == (gate.JOINT_POSITION_LIMIT,)
    assert result.safe_fallback is True
    check = result.checks["joint_position_limits"]
    assert check["passed"] is False
    assert check["reason_code"] == gate.JOINT_POSITION_LIMIT
    assert check["measured"]["max_violation"] == pytest.approx(over)
    assert [v["joint"] for v in check["measured"]["violations"]] == [joint]
    assert result.checks["joint_delta_limit"]["passed"] is True
    assert result.checks["weight_delta_norm"]["passed"] is True


@pytest.mark.parametrize("target", [(3.0, -60.0, 60.0, 35.0, 0.0, 30.0), (0.0, -60.0, 60.0, 35.0, 0.0, 27.5)])
def test_joint_delta_limit_rejected(target):
    result = gate.evaluate_patch(gate.CandidatePatch(target), CURRENT)
    assert result.verdict == gate.REJECT
    assert result.reason_codes == (gate.JOINT_DELTA_LIMIT,)
    assert result.safe_fallback is True
    check = result.checks["joint_delta_limit"]
    assert check["passed"] is False
    assert check["reason_code"] == gate.JOINT_DELTA_LIMIT
    assert check["measured"]["max_abs_delta"] > check["threshold"]["max_joint_delta"]
    assert result.checks["joint_position_limits"]["passed"] is True


def test_weight_delta_norm_limit_rejected():
    result = gate.evaluate_patch(
        gate.CandidatePatch(VALID_TARGET, (0.6, 0.8, 0.5)), CURRENT
    )
    assert result.verdict == gate.REJECT
    assert result.reason_codes == (gate.WEIGHT_DELTA_NORM_LIMIT,)
    assert result.safe_fallback is True
    check = result.checks["weight_delta_norm"]
    assert check["passed"] is False
    assert check["reason_code"] == gate.WEIGHT_DELTA_NORM_LIMIT
    assert check["measured"]["l2_norm"] == pytest.approx(math.sqrt(1.25))
    assert check["threshold"]["max_weight_delta_l2"] == 1.0
    assert result.checks["joint_position_limits"]["passed"] is True
    assert result.checks["joint_delta_limit"]["passed"] is True


def test_joint_position_boundaries_are_inclusive():
    for target in (
        (110.0, -100.0, 100.0, 100.0, 180.0, 0.0),
        (-110.0, 100.0, -100.0, -100.0, -180.0, 100.0),
    ):
        result = gate.evaluate_patch(gate.CandidatePatch(target), target)
        assert result.verdict == gate.PASS, result.reason_codes


def test_joint_delta_boundary_is_inclusive():
    at_limit = gate.evaluate_patch(gate.CandidatePatch((2.0, -60.0, 60.0, 35.0, 0.0, 30.0)), CURRENT)
    assert at_limit.verdict == gate.PASS
    assert at_limit.checks["joint_delta_limit"]["measured"]["max_abs_delta"] == 2.0

    over_limit = gate.evaluate_patch(
        gate.CandidatePatch((2.0001, -60.0, 60.0, 35.0, 0.0, 30.0)), CURRENT
    )
    assert over_limit.verdict == gate.REJECT
    assert over_limit.reason_codes == (gate.JOINT_DELTA_LIMIT,)


def test_weight_delta_norm_boundary_is_inclusive():
    at_limit = gate.evaluate_patch(gate.CandidatePatch(VALID_TARGET, (1.0, 0.0)), CURRENT)
    assert at_limit.verdict == gate.PASS
    assert at_limit.checks["weight_delta_norm"]["measured"]["l2_norm"] == 1.0

    over_limit = gate.evaluate_patch(gate.CandidatePatch(VALID_TARGET, (1.0001,)), CURRENT)
    assert over_limit.verdict == gate.REJECT
    assert over_limit.reason_codes == (gate.WEIGHT_DELTA_NORM_LIMIT,)


def test_multiple_failures_report_all_reason_codes_in_order():
    result = gate.evaluate_patch(
        gate.CandidatePatch((0.0, -60.0, 60.0, 35.0, 0.0, 150.0), (2.0,)), CURRENT
    )
    assert result.verdict == gate.REJECT
    assert result.reason_codes == (
        gate.JOINT_POSITION_LIMIT,
        gate.JOINT_DELTA_LIMIT,
        gate.WEIGHT_DELTA_NORM_LIMIT,
    )
    assert result.safe_fallback is True


def test_invalid_shape_rejected():
    result = gate.evaluate_patch(gate.CandidatePatch((0.0, -60.0)), CURRENT)
    assert result.verdict == gate.REJECT
    assert result.reason_codes == (gate.INVALID_SHAPE,)
    assert result.safe_fallback is True

    result = gate.evaluate_patch(gate.CandidatePatch(VALID_TARGET), CURRENT[:3])
    assert result.reason_codes == (gate.INVALID_SHAPE,)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_values_rejected(bad):
    result = gate.evaluate_patch(gate.CandidatePatch(VALID_TARGET, (bad,)), CURRENT)
    assert result.verdict == gate.REJECT
    assert result.reason_codes == (gate.NON_FINITE_VALUE,)
    assert result.safe_fallback is True


def test_custom_thresholds_are_respected():
    thresholds = gate.GateThresholds(
        joint_pos_min=(0.0, 0.0),
        joint_pos_max=(1.0, 1.0),
        max_joint_delta=0.5,
        max_weight_delta_l2=0.1,
    )
    ok = gate.evaluate_patch(gate.CandidatePatch((0.5, 1.0), (0.06, 0.08)), (0.5, 1.0), thresholds)
    assert ok.verdict == gate.PASS
    bad = gate.evaluate_patch(gate.CandidatePatch((0.5, 1.5), (0.2,)), (0.5, 1.0), thresholds)
    assert bad.reason_codes == (gate.JOINT_POSITION_LIMIT, gate.WEIGHT_DELTA_NORM_LIMIT)


def test_thresholds_validation():
    with pytest.raises(ValueError):
        gate.GateThresholds(joint_pos_min=(1.0,), joint_pos_max=(0.0,))
    with pytest.raises(ValueError):
        gate.GateThresholds(joint_pos_min=(0.0,), joint_pos_max=(1.0, 2.0))
    with pytest.raises(ValueError):
        gate.GateThresholds(max_joint_delta=-1.0)


def test_result_is_deterministic_and_json_serializable():
    patch = gate.CandidatePatch((3.0, -60.0, 60.0, 35.0, 0.0, 30.0), (0.6, 0.8, 0.5))
    first = gate.evaluate_patch(patch, CURRENT)
    second = gate.evaluate_patch(patch, CURRENT)
    assert first == second
    data = first.to_dict()
    assert data["verdict"] == gate.REJECT
    assert data["reason_codes"] == [
        gate.JOINT_DELTA_LIMIT,
        gate.WEIGHT_DELTA_NORM_LIMIT,
    ]
    assert data["safe_fallback"] is True
    assert json.loads(json.dumps(data)) == data
