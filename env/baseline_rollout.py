"""Baseline rollout for the SO-101 MuJoCo tabletop environment.

Runs a fixed-seed, unedited joint-position proportional controller toward a
shifted target pose, records headless ``MUJOCO_GL=egl`` frames to
``artifacts/baseline.mp4`` (side-by-side front | wrist by default), and writes
``artifacts/baseline_metrics.json``.

Run from the repo root:

    python env/baseline_rollout.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env import smoke_test

# Reset pose of the SO-101 tabletop env (degrees for the arm, 0-100 for the gripper).
HOME_POSE = (0.0, -60.0, 60.0, 35.0, 0.0, 30.0)
TARGET_SHIFT = (15.0, 5.0, 10.0, -5.0, 10.0, -10.0)
# Desired shifted target pose.
TARGET_POSE = tuple(h + d for h, d in zip(HOME_POSE, TARGET_SHIFT))
# The unedited baseline controller is under-compensated: it only applies half of
# the shift on the shoulder_pan, elbow_flex and gripper joints, so a clear
# tracking shortfall remains until a WSP patch adapts its target-pose weights.
BASELINE_AUTHORITY = (0.5, 1.0, 0.5, 1.0, 1.0, 0.5)
BASELINE_TARGET_POSE = tuple(
    h + a * d for h, a, d in zip(HOME_POSE, BASELINE_AUTHORITY, TARGET_SHIFT)
)
DEFAULT_STEPS = 60  # 2 seconds at 30 fps.
DEFAULT_FPS = 30
DEFAULT_MAX_STEP = 2.0
DEFAULT_GAIN = 0.5
DEFAULT_OUTPUT_DIR = smoke_test.REPO_ROOT / "artifacts"


class BaselineController:
    """Unedited base controller: rate-limited proportional joint-position target.

    Each step moves the commanded target toward the target pose, with the
    commanded change per joint clipped to ``max_step`` so consecutive actions
    never differ by more than ``max_step``.
    """

    name = "baseline_rate_limited_joint_position"

    def __init__(
        self,
        target_pose: Sequence[float] = BASELINE_TARGET_POSE,
        max_step: float = DEFAULT_MAX_STEP,
        gain: float = DEFAULT_GAIN,
    ):
        if max_step <= 0 or gain <= 0:
            raise ValueError("max_step and gain must be positive")
        self.target_pose = np.asarray(target_pose, dtype=np.float64)
        self.max_step = float(max_step)
        self.gain = float(gain)
        self._command: np.ndarray | None = None

    def reset(self, joint_state: Sequence[float]) -> None:
        self._command = np.asarray(joint_state, dtype=np.float64).copy()

    def act(self, joint_state: Sequence[float]) -> np.ndarray:
        state = np.asarray(joint_state, dtype=np.float64)
        if self._command is None:
            self.reset(state)
        desired = state + np.clip(self.gain * (self.target_pose - state), -self.max_step, self.max_step)
        delta = np.clip(desired - self._command, -self.max_step, self.max_step)
        self._command = self._command + delta
        return self._command.copy()


def run_rollout(
    steps: int = DEFAULT_STEPS,
    seed: int = 0,
    height: int = 480,
    width: int = 640,
    view: str = "side_by_side",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    controller=None,
    video_name: str = "baseline.mp4",
    record: bool = True,
    reference_target_pose: Sequence[float] = TARGET_POSE,
    controller_name: str | None = None,
) -> dict:
    """Run any joint-position controller on the SO-101 env and return metrics.

    ``reference_target_pose`` is the pose used to score final target error
    (distinct from a controller's possibly adapted internal target).
    """
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if view not in ("side_by_side", "front"):
        raise ValueError(f"view must be 'side_by_side' or 'front', got {view!r}")
    modules = dict(smoke_test.REQUIRED_MODULES)
    if record:
        modules.update(smoke_test.RECORD_MODULES)
    smoke_test.check_dependencies(modules)
    root = smoke_test.resolve_assets()
    module = smoke_test.load_env_module(root)
    controller = controller or BaselineController()
    reference_target = np.asarray(reference_target_pose, dtype=np.float64)

    env = module.SO101Env(
        **{**module.DEFAULTS, "observation_height": height, "observation_width": width}
    )
    out = Path(output_dir)
    video_path = out / video_name
    writer = None
    try:
        obs, _ = env.reset(seed=seed)
        smoke_test._check_obs(obs, height, width, "reset")
        fps = int(env.metadata.get("render_fps", DEFAULT_FPS))
        if record:
            import imageio.v2 as imageio

            out.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(
                video_path, fps=fps, codec="libx264", quality=8, macro_block_size=1
            )
        state = np.asarray(obs["agent_pos"], dtype=np.float64)
        controller.reset(state)
        prev_action = state.copy()
        prev_state = state.copy()
        max_joint_delta = 0.0
        max_observed_joint_delta = 0.0
        latencies_ms: list[float] = []
        completed = 0
        reward = 0.0
        info: dict = {}
        for _ in range(steps):
            t0 = time.perf_counter()
            action = controller.act(state)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            max_joint_delta = max(max_joint_delta, float(np.abs(action - prev_action).max()))
            obs, reward, terminated, truncated, info = env.step(action)
            completed += 1
            smoke_test._check_obs(obs, height, width, f"step {completed}")
            state = np.asarray(obs["agent_pos"], dtype=np.float64)
            max_observed_joint_delta = max(
                max_observed_joint_delta, float(np.abs(state - prev_state).max())
            )
            prev_action, prev_state = action.copy(), state.copy()
            if writer is not None:
                frame = obs["pixels"]["front"]
                if view == "side_by_side":
                    frame = np.concatenate([frame, obs["pixels"]["wrist"]], axis=1)
                writer.append_data(frame)
            if terminated or truncated:
                break

        final_error = reference_target - state
        lat = np.asarray(latencies_ms, dtype=np.float64)
        controller_target = getattr(controller, "target_pose", None)
        metrics = {
            "status": "ok",
            "controller": controller_name or getattr(controller, "name", type(controller).__name__),
            "mujoco_gl": os.environ.get("MUJOCO_GL"),
            "seed": seed,
            "steps": completed,
            "fps": fps,
            "tokens_per_step": 0,
            "target_pose": [float(x) for x in reference_target],
            "final_joint_state": [round(float(x), 4) for x in state],
            "final_target_error": round(float(np.linalg.norm(final_error)), 4),
            "final_target_error_max_abs": round(float(np.abs(final_error).max()), 4),
            "max_joint_delta": round(max_joint_delta, 4),
            "max_observed_joint_delta": round(max_observed_joint_delta, 4),
            "control_latency_ms": [round(float(x), 4) for x in lat],
            "control_latency_ms_mean": round(float(lat.mean()), 4),
            "control_latency_ms_p95": round(float(np.percentile(lat, 95)), 4),
            "control_latency_ms_max": round(float(lat.max()), 4),
            "reward": float(reward),
            "cubes_in_box": int(info.get("cubes_in_box", 0)),
            "view": view,
            "video": str(video_path) if record else None,
            "video_frames": completed if record else 0,
        }
        if controller_target is not None:
            metrics["controller_target_pose"] = [round(float(x), 4) for x in controller_target]
        return metrics
    finally:
        if writer is not None:
            writer.close()
        env.close()


def run_baseline(
    steps: int = DEFAULT_STEPS,
    seed: int = 0,
    height: int = 480,
    width: int = 640,
    view: str = "side_by_side",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    controller: BaselineController | None = None,
) -> dict:
    """Run the baseline rollout, write the MP4 + metrics JSON, and return the metrics."""
    metrics = run_rollout(
        steps=steps,
        seed=seed,
        height=height,
        width=width,
        view=view,
        output_dir=output_dir,
        controller=controller,
        video_name="baseline.mp4",
        record=True,
    )
    metrics_path = Path(output_dir) / "baseline_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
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
        help=f"directory for baseline.mp4 and baseline_metrics.json (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args(argv)

    try:
        metrics = run_baseline(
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
        print(f"ERROR: baseline rollout failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "Hint: headless rendering needs MUJOCO_GL=egl and working EGL/GPU libraries.",
            file=sys.stderr,
        )
        return 1

    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
