"""Tests for the baseline rollout script."""

import json

import numpy as np
import pytest

from env import baseline_rollout
from safety import gate


def test_controller_moves_toward_target_within_step_limit():
    controller = baseline_rollout.BaselineController()
    state = np.asarray(baseline_rollout.HOME_POSE, dtype=np.float64)
    assert np.abs(controller.target_pose - state).max() > 0
    controller.reset(state)
    prev_action = state
    for _ in range(100):
        action = controller.act(state)
        assert np.abs(action - prev_action).max() <= controller.max_step + 1e-12
        prev_action, state = action, action  # ideal tracking
    assert np.abs(controller.target_pose - state).max() == pytest.approx(0.0, abs=1e-6)


def test_baseline_actions_pass_default_safety_gate():
    controller = baseline_rollout.BaselineController()
    state = np.asarray(baseline_rollout.HOME_POSE, dtype=np.float64)
    controller.reset(state)
    for _ in range(30):
        action = controller.act(state)
        result = gate.evaluate_patch(
            gate.CandidatePatch(tuple(action.tolist())), tuple(state.tolist())
        )
        assert result.verdict == gate.PASS, result.reason_codes
        state = action


def test_run_baseline_writes_video_and_metrics(tmp_path):
    import imageio.v2 as imageio

    metrics = baseline_rollout.run_baseline(
        steps=4, seed=0, height=48, width=64, output_dir=tmp_path
    )
    metrics_path = tmp_path / "baseline_metrics.json"
    video_path = tmp_path / "baseline.mp4"
    assert metrics_path.is_file() and video_path.is_file()
    loaded = json.loads(metrics_path.read_text())
    assert loaded == metrics
    for key in (
        "seed",
        "steps",
        "final_target_error",
        "max_joint_delta",
        "control_latency_ms",
        "tokens_per_step",
        "video",
    ):
        assert key in loaded
    assert loaded["seed"] == 0
    assert loaded["steps"] == 4
    assert loaded["tokens_per_step"] == 0
    assert loaded["video"] == str(video_path)
    assert len(loaded["control_latency_ms"]) == 4
    assert all(v >= 0 for v in loaded["control_latency_ms"])
    assert loaded["max_joint_delta"] <= baseline_rollout.DEFAULT_MAX_STEP + 1e-6

    reader = imageio.get_reader(video_path, format="ffmpeg")
    try:
        assert reader.count_frames() == 4
        assert reader.get_data(0).shape[:2] == (48, 128)
    finally:
        reader.close()
