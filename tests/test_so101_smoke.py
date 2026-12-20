"""Tests for the SO-101 MuJoCo tabletop smoke test."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from env import smoke_test

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "env" / "smoke_test.py"


def test_missing_dependencies_are_reported():
    with pytest.raises(smoke_test.MissingDependencyError) as excinfo:
        smoke_test.check_dependencies({"definitely_missing_pkg_xyz": "definitely-missing-pkg"})
    message = str(excinfo.value)
    assert "definitely-missing-pkg" in message
    assert "pip install" in message


def test_resolve_assets_returns_complete_snapshot():
    root = smoke_test.resolve_assets()
    assert root.is_dir()
    for rel in smoke_test.REQUIRED_FILES:
        assert (root / rel).is_file(), rel


def test_headless_smoke_run_steps_and_renders():
    summary = smoke_test.run_smoke(steps=3, seed=0, height=64, width=80)

    assert summary["status"] == "ok"
    assert summary["mujoco_gl"] == "egl"
    assert summary["steps"] == 3
    assert summary["image_shape"] == [64, 80, 3]
    assert set(summary["cameras"]) == {"front", "wrist"}
    for stats in summary["cameras"].values():
        assert stats["mean"] > 0.0
        assert stats["std"] > 1.0
    assert len(summary["agent_pos"]) == 6
    assert summary["cubes_in_box"] == 0


def test_reset_is_seed_deterministic():
    root = smoke_test.resolve_assets()
    module = smoke_test.load_env_module(root)
    kwargs = {**module.DEFAULTS, "observation_height": 48, "observation_width": 64}
    first, second = module.SO101Env(**kwargs), module.SO101Env(**kwargs)
    try:
        obs_a, _ = first.reset(seed=123)
        obs_b, _ = second.reset(seed=123)
        assert (obs_a["agent_pos"] == obs_b["agent_pos"]).all()
    finally:
        first.close()
        second.close()


def test_cli_runs_headless():
    env = {**os.environ, "MUJOCO_GL": "egl"}
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--steps", "2", "--height", "48", "--width", "64"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["status"] == "ok"
    assert summary["steps"] == 2


def test_sweep_action_moves_joints_sinusoidally():
    import numpy as np

    base = np.array([0.0, -60.0, 60.0, 35.0, 0.0, 30.0])
    actions = np.stack([smoke_test.sweep_action(base, i, 90) for i in range(90)])
    assert actions.shape == (90, 6)
    assert np.abs(actions - base).max(axis=0).max() > 5.0
    assert np.all(np.abs(actions - base) <= np.asarray(smoke_test.SWEEP_AMPLITUDE) + 1e-9)


def test_save_video_writes_side_by_side_mp4_and_frame(tmp_path):
    import imageio.v2 as imageio

    summary = smoke_test.run_smoke(
        steps=4, seed=0, height=48, width=64, sweep=True, record_dir=tmp_path
    )
    video, frame = Path(summary["video"]), Path(summary["frame"])
    assert video == tmp_path / "smoke_preview.mp4"
    assert frame == tmp_path / "smoke_frame.png"
    assert video.stat().st_size > 0 and frame.stat().st_size > 0
    assert imageio.imread(frame).shape == (48, 128, 3)

    reader = imageio.get_reader(video, format="ffmpeg")
    try:
        assert reader.count_frames() == 4
        assert reader.get_data(0).shape[:2] == (48, 128)
    finally:
        reader.close()


def test_cli_save_video(tmp_path):
    env = {**os.environ, "MUJOCO_GL": "egl"}
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--save-video",
            "--steps",
            "4",
            "--height",
            "48",
            "--width",
            "64",
            "--output-dir",
            str(tmp_path),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["sweep"] is True
    assert Path(summary["video"]).is_file()
    assert Path(summary["frame"]).is_file()


def test_cli_reports_missing_dependency(monkeypatch, capsys):
    def fail(**_kwargs):
        raise smoke_test.MissingDependencyError("Missing Python package(s): mujoco")

    monkeypatch.setattr(smoke_test, "run_smoke", fail)
    assert smoke_test.main(["--steps", "1"]) == 1
    captured = capsys.readouterr()
    assert "Missing Python package(s): mujoco" in captured.err
