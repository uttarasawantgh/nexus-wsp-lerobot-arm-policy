"""Weight-Space Programming (WSP) patches for the SO-101 target-pose controller.

A WSP patch is a sparse weight-space delta ``delta_w`` over the controller's six
target-pose weights (degrees for the 5 arm joints, 0-100 for the gripper).
Applying a patch adds ``delta_w`` to the base target pose. Everything is pure
Python and deterministic; no LLM calls occur during rollout execution, so
``tokens_per_step`` is always 0.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

BOUNDED = "bounded"
AGGRESSIVE = "aggressive"
MODES = (BOUNDED, AGGRESSIVE)

# Aggressive preset: a large sparse push on shoulder_pan and gripper intended
# to be caught by the safety gate (joint limits, step delta and L2 norm).
AGGRESSIVE_DELTA_W = (140.0, 0.0, 0.0, 0.0, 0.0, 90.0)
# Residuals below this magnitude (degrees / gripper units) are zeroed so the
# bounded patch stays sparse (3 of 6 weights in the tabletop comparison).
SPARSITY_THRESHOLD = 0.05


@dataclass(frozen=True)
class WSPPatch:
    """A weight-space parameter delta for the joint-position controller."""

    mode: str
    delta_w: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if not self.delta_w:
            raise ValueError("delta_w must be non-empty")

    @property
    def l2_norm(self) -> float:
        return math.sqrt(sum(w * w for w in self.delta_w))

    @property
    def nonzero_count(self) -> int:
        return sum(1 for w in self.delta_w if w != 0.0)

    def apply(self, base_target_pose: Sequence[float]) -> tuple[float, ...]:
        """Return the adapted target pose ``base_target_pose + delta_w``."""
        if len(base_target_pose) != len(self.delta_w):
            raise ValueError(
                f"base_target_pose has {len(base_target_pose)} entries, "
                f"expected {len(self.delta_w)}"
            )
        return tuple(float(b) + float(w) for b, w in zip(base_target_pose, self.delta_w))


def sparsify(residual: Sequence[float], threshold: float = SPARSITY_THRESHOLD) -> tuple[float, ...]:
    """Zero out entries whose magnitude is below ``threshold``."""
    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    return tuple(0.0 if abs(float(r)) < threshold else float(r) for r in residual)


def bounded_patch(
    calibration_residual: Sequence[float], threshold: float = SPARSITY_THRESHOLD
) -> WSPPatch:
    """Sparse residual-cancelling patch: ``delta_w = sparsify(target - settled_state)``."""
    return WSPPatch(BOUNDED, sparsify(calibration_residual, threshold))


def aggressive_patch() -> WSPPatch:
    """Unbounded preset that deliberately exceeds the safety-gate bounds."""
    return WSPPatch(AGGRESSIVE, AGGRESSIVE_DELTA_W)


def compute_patch(
    mode: str,
    calibration_residual: Sequence[float] | None = None,
    threshold: float = SPARSITY_THRESHOLD,
) -> WSPPatch:
    """Build the WSP patch for ``mode`` (``"bounded"`` needs a calibration residual)."""
    if mode == AGGRESSIVE:
        return aggressive_patch()
    if mode == BOUNDED:
        if calibration_residual is None:
            raise ValueError("bounded mode requires calibration_residual")
        return bounded_patch(calibration_residual, threshold)
    raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
