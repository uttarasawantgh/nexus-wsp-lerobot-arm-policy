"""Deterministic pre-execution safety / feasibility gate for candidate patches.

Pure Python (stdlib only). A candidate patch carries absolute joint-position
targets (degrees for the arm, 0-100 for the gripper) and an optional flattened
WSP weight-delta vector. The gate rejects a patch if any of three checks fail:

(a) joint position limits        -> ``JOINT_POSITION_LIMIT``
(b) max per-step joint delta     -> ``JOINT_DELTA_LIMIT``
(c) L2 norm of the weight delta  -> ``WEIGHT_DELTA_NORM_LIMIT``

Boundaries are inclusive: a value exactly at a limit passes. A rejected patch
sets ``safe_fallback=True`` so the caller executes its last known-safe action.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

PASS = "PASS"
REJECT = "REJECT"

# Reason codes (reported in deterministic check order when several checks fail).
JOINT_POSITION_LIMIT = "JOINT_POSITION_LIMIT"
JOINT_DELTA_LIMIT = "JOINT_DELTA_LIMIT"
WEIGHT_DELTA_NORM_LIMIT = "WEIGHT_DELTA_NORM_LIMIT"
INVALID_SHAPE = "INVALID_SHAPE"
NON_FINITE_VALUE = "NON_FINITE_VALUE"

# SO-101 follower joint units: degrees for the 5 arm joints, 0-100 gripper opening.
DEFAULT_JOINT_MIN = (-110.0, -100.0, -100.0, -100.0, -180.0, 0.0)
DEFAULT_JOINT_MAX = (110.0, 100.0, 100.0, 100.0, 180.0, 100.0)
DEFAULT_MAX_JOINT_DELTA = 2.0
DEFAULT_MAX_WEIGHT_DELTA_L2 = 1.0


@dataclass(frozen=True)
class GateThresholds:
    """Bounds enforced by the gate."""

    joint_pos_min: tuple[float, ...] = DEFAULT_JOINT_MIN
    joint_pos_max: tuple[float, ...] = DEFAULT_JOINT_MAX
    max_joint_delta: float = DEFAULT_MAX_JOINT_DELTA
    max_weight_delta_l2: float = DEFAULT_MAX_WEIGHT_DELTA_L2

    def __post_init__(self) -> None:
        if not self.joint_pos_min or len(self.joint_pos_min) != len(self.joint_pos_max):
            raise ValueError("joint_pos_min and joint_pos_max must be non-empty and the same length")
        if any(lo > hi for lo, hi in zip(self.joint_pos_min, self.joint_pos_max)):
            raise ValueError("joint_pos_min must not exceed joint_pos_max")
        if self.max_joint_delta < 0 or self.max_weight_delta_l2 < 0:
            raise ValueError("max_joint_delta and max_weight_delta_l2 must be non-negative")

    @property
    def num_joints(self) -> int:
        return len(self.joint_pos_min)


DEFAULT_THRESHOLDS = GateThresholds()


@dataclass(frozen=True)
class CandidatePatch:
    """Candidate to validate: absolute joint targets plus an optional weight delta."""

    joint_targets: tuple[float, ...]
    weight_delta: tuple[float, ...] = ()


@dataclass(frozen=True)
class GateResult:
    """Structured verdict with per-check measured values and thresholds."""

    verdict: str
    reason_codes: tuple[str, ...]
    safe_fallback: bool
    checks: dict[str, dict]

    @property
    def passed(self) -> bool:
        return self.verdict == PASS

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "reason_codes": list(self.reason_codes),
            "safe_fallback": self.safe_fallback,
            "checks": self.checks,
        }


def _check(measured: object, threshold: dict, passed: bool, reason_code: str | None) -> dict:
    return {
        "passed": passed,
        "measured": measured,
        "threshold": threshold,
        "reason_code": reason_code,
    }


def evaluate_patch(
    patch: CandidatePatch,
    current_joint_positions: Sequence[float],
    thresholds: GateThresholds = DEFAULT_THRESHOLDS,
) -> GateResult:
    """Evaluate a candidate patch against position, delta and weight-norm bounds."""
    targets = tuple(float(x) for x in patch.joint_targets)
    current = tuple(float(x) for x in current_joint_positions)
    weights = tuple(float(x) for x in patch.weight_delta)
    n = thresholds.num_joints

    pos_threshold = {"min": list(thresholds.joint_pos_min), "max": list(thresholds.joint_pos_max)}
    delta_threshold = {"max_joint_delta": thresholds.max_joint_delta}
    weight_threshold = {"max_weight_delta_l2": thresholds.max_weight_delta_l2}

    shape_ok = len(targets) == n and len(current) == n
    finite_ok = all(math.isfinite(v) for v in (*targets, *current, *weights))
    if not shape_ok or not finite_ok:
        reason = INVALID_SHAPE if not shape_ok else NON_FINITE_VALUE
        checks = {
            "joint_position_limits": _check(None, pos_threshold, False, reason),
            "joint_delta_limit": _check(None, delta_threshold, False, reason),
            "weight_delta_norm": _check(None, weight_threshold, False, reason),
        }
        return GateResult(REJECT, (reason,), True, checks)

    # (a) Joint position limits (inclusive).
    violations = []
    for i, (target, lo, hi) in enumerate(
        zip(targets, thresholds.joint_pos_min, thresholds.joint_pos_max)
    ):
        if target < lo or target > hi:
            violations.append(
                {
                    "joint": i,
                    "target": target,
                    "min": lo,
                    "max": hi,
                    "over_by": max(lo - target, target - hi),
                }
            )
    pos_ok = not violations
    pos_measured = {
        "joint_targets": list(targets),
        "violations": violations,
        "max_violation": max((v["over_by"] for v in violations), default=0.0),
    }

    # (b) Max per-step joint delta (inclusive).
    deltas = [t - c for t, c in zip(targets, current)]
    max_abs_delta = max((abs(d) for d in deltas), default=0.0)
    delta_ok = max_abs_delta <= thresholds.max_joint_delta
    delta_measured = {"joint_deltas": deltas, "max_abs_delta": max_abs_delta}

    # (c) L2 norm bound on the weight-delta vector (inclusive; empty vector has norm 0).
    l2_norm = math.sqrt(sum(w * w for w in weights))
    weight_ok = l2_norm <= thresholds.max_weight_delta_l2
    weight_measured = {"l2_norm": l2_norm, "num_weights": len(weights)}

    reasons: list[str] = []
    if not pos_ok:
        reasons.append(JOINT_POSITION_LIMIT)
    if not delta_ok:
        reasons.append(JOINT_DELTA_LIMIT)
    if not weight_ok:
        reasons.append(WEIGHT_DELTA_NORM_LIMIT)

    verdict = PASS if not reasons else REJECT
    checks = {
        "joint_position_limits": _check(
            pos_measured, pos_threshold, pos_ok, None if pos_ok else JOINT_POSITION_LIMIT
        ),
        "joint_delta_limit": _check(
            delta_measured, delta_threshold, delta_ok, None if delta_ok else JOINT_DELTA_LIMIT
        ),
        "weight_delta_norm": _check(
            weight_measured, weight_threshold, weight_ok, None if weight_ok else WEIGHT_DELTA_NORM_LIMIT
        ),
    }
    return GateResult(verdict, tuple(reasons), verdict == REJECT, checks)
