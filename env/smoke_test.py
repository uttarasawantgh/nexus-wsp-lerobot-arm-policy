"""Headless smoke test for the SO-101 MuJoCo tabletop environment.

Loads the official ``lerobot/so101-tabletop-mujoco`` EnvHub environment at a
pinned revision, resets it with a fixed seed, steps a few frames while holding
the current joint positions, and checks that both camera renders are valid,
non-blank RGB images under ``MUJOCO_GL=egl``.

Run from the repo root:

    python env/smoke_test.py --steps 5
    python env/smoke_test.py --save-video   # 90-step sinusoidal sweep -> artifacts/
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

# Must be set before MuJoCo loads its GL backend.
os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ID = "lerobot/so101-tabletop-mujoco"
# Pinned to the commit reviewed when this smoke test was written.
REVISION = "4684f500b94d07194f2c860314c4e27cb9349e8c"
ALLOW_PATTERNS = [
    "env.py",
    "so101_tabletop.xml",
    "robotstudio_so101/**",
    "textures/**",
]
REQUIRED_FILES = (
    "env.py",
    "so101_tabletop.xml",
    "robotstudio_so101/so101.xml",
    "textures/wood.png",
)
EXPECTED_CAMERAS = ("front", "wrist")
# Import name -> pip package name.
REQUIRED_MODULES = {
    "mujoco": "mujoco",
    "gymnasium": "gymnasium",
    "numpy": "numpy",
    "huggingface_hub": "huggingface_hub",
}
RECORD_MODULES = {
    "imageio": "imageio",
    "imageio_ffmpeg": "imageio-ffmpeg",
}
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts"
PREVIEW_STEPS = 90  # 3 seconds at 30 fps.
PREVIEW_FPS = 30
# Gentle sinusoidal sweep added to the reset pose: degrees for the arm, 0-100 for the gripper.
SWEEP_AMPLITUDE = (12.0, 8.0, 10.0, 6.0, 10.0, 15.0)
SWEEP_PHASE = (0.0, 0.25, 0.5, 0.75, 1.0, 0.5)


class MissingDependencyError(RuntimeError):
    """A Python package needed to run the smoke test is not installed."""


class MissingAssetError(RuntimeError):
    """The pinned SO-101 MuJoCo assets are unavailable locally and from the Hub."""


def check_dependencies(modules: dict[str, str] | None = None) -> None:
    """Raise ``MissingDependencyError`` naming every missing package."""
    modules = REQUIRED_MODULES if modules is None else modules
    missing = [pip_name for mod, pip_name in modules.items() if importlib.util.find_spec(mod) is None]
    if missing:
        raise MissingDependencyError(
            f"Missing Python package(s): {', '.join(missing)}. "
            f"Install with: {sys.executable} -m pip install {' '.join(missing)}"
        )


def resolve_assets() -> Path:
    """Return the local snapshot directory of the pinned SO-101 assets.

    Uses the local Hugging Face cache first so the test runs offline once
    downloaded; otherwise fetches the pinned snapshot from the Hub.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    kwargs = {"repo_id": REPO_ID, "revision": REVISION, "allow_patterns": ALLOW_PATTERNS}
    try:
        root = Path(snapshot_download(**kwargs, local_files_only=True))
    except (LocalEntryNotFoundError, FileNotFoundError):
        try:
            root = Path(snapshot_download(**kwargs))
        except Exception as exc:
            pre_download = (
                f"{sys.executable} -c \"from huggingface_hub import snapshot_download; "
                f"snapshot_download('{REPO_ID}', revision='{REVISION}', "
                f"allow_patterns={ALLOW_PATTERNS!r})\""
            )
            raise MissingAssetError(
                f"SO-101 MuJoCo assets '{REPO_ID}@{REVISION}' are not cached and could not be "
                f"downloaded ({type(exc).__name__}: {exc}). Pre-download them with: {pre_download}"
            ) from exc

    missing = [rel for rel in REQUIRED_FILES if not (root / rel).is_file()]
    if missing:
        raise MissingAssetError(f"Asset snapshot {root} is missing required file(s): {', '.join(missing)}")
    return root


def load_env_module(root: Path) -> ModuleType:
    """Import the downloaded ``env.py`` (which defines ``SO101Env``)."""
    env_py = root / "env.py"
    spec = importlib.util.spec_from_file_location("so101_tabletop_env", env_py)
    if spec is None or spec.loader is None:
        raise MissingAssetError(f"Could not load environment module from {env_py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_obs(obs: dict, height: int, width: int, label: str) -> dict[str, dict[str, float]]:
    """Validate one observation and return per-camera render statistics."""
    import numpy as np

    agent_pos = np.asarray(obs["agent_pos"])
    if agent_pos.shape != (6,) or not np.all(np.isfinite(agent_pos)):
        raise ValueError(f"{label}: expected finite agent_pos of shape (6,), got {agent_pos!r}")

    pixels = obs["pixels"]
    if set(pixels) != set(EXPECTED_CAMERAS):
        raise ValueError(f"{label}: expected cameras {EXPECTED_CAMERAS}, got {sorted(pixels)}")

    stats: dict[str, dict[str, float]] = {}
    for camera in EXPECTED_CAMERAS:
        image = np.asarray(pixels[camera])
        if image.shape != (height, width, 3) or image.dtype != np.uint8:
            raise ValueError(
                f"{label}: camera {camera!r} expected uint8 {(height, width, 3)}, "
                f"got {image.dtype} {image.shape}"
            )
        mean, std = float(image.mean()), float(image.std())
        if mean <= 0.0 or std <= 1.0:
            raise ValueError(
                f"{label}: camera {camera!r} render looks blank (mean={mean:.2f}, std={std:.2f})"
            )
        stats[camera] = {"mean": round(mean, 2), "std": round(std, 2)}
    return stats


def sweep_action(base: "np.ndarray", step: int, total_steps: int) -> "np.ndarray":
    """Sinusoidal joint targets around ``base`` for step ``step`` of ``total_steps``."""
    import numpy as np

    phase = step / max(1, total_steps)
    offset = np.asarray(SWEEP_AMPLITUDE) * np.sin(2 * np.pi * (phase + np.asarray(SWEEP_PHASE)))
    return np.asarray(base, dtype=np.float64) + offset


def run_smoke(
    steps: int = 5,
    seed: int = 0,
    height: int = 480,
    width: int = 640,
    sweep: bool = False,
    record_dir: str | Path | None = None,
) -> dict:
    """Load the SO-101 tabletop env, step it headlessly, and return a summary.

    With ``sweep`` the joints follow a gentle sinusoid instead of holding the
    reset pose. With ``record_dir`` a side-by-side (front | wrist) MP4 named
    ``smoke_preview.mp4`` and a mid-sweep PNG named ``smoke_frame.png`` are written there.
    """
    if steps < 1:
        raise ValueError("steps must be at least 1")
    modules = dict(REQUIRED_MODULES)
    if record_dir is not None:
        modules.update(RECORD_MODULES)
    check_dependencies(modules)
    import numpy as np

    root = resolve_assets()
    module = load_env_module(root)

    env = module.SO101Env(
        **{**module.DEFAULTS, "observation_height": height, "observation_width": width}
    )
    writer = None
    snapshot = None
    video_path = frame_path = None
    try:
        obs, _ = env.reset(seed=seed)
        _check_obs(obs, height, width, "reset")
        base_action = obs["agent_pos"].copy()
        if record_dir is not None:
            import imageio.v2 as imageio

            out = Path(record_dir)
            out.mkdir(parents=True, exist_ok=True)
            video_path, frame_path = out / "smoke_preview.mp4", out / "smoke_frame.png"
            writer = imageio.get_writer(
                video_path, fps=PREVIEW_FPS, codec="libx264", quality=8, macro_block_size=1
            )
        snapshot_step = (steps + 1) // 2
        completed = 0
        reward = 0.0
        info: dict = {}
        for i in range(steps):
            if sweep:
                # Gentle sinusoidal sweep in degrees (arm) and 0-100 (gripper).
                action = sweep_action(base_action, i, steps)
                action = np.clip(action, env.action_space.low, env.action_space.high)
            else:
                action = obs["agent_pos"]
            obs, reward, terminated, truncated, info = env.step(action)
            completed += 1
            _check_obs(obs, height, width, f"step {completed}")
            if writer is not None:
                frame = np.concatenate([obs["pixels"]["front"], obs["pixels"]["wrist"]], axis=1)
                writer.append_data(frame)
                if completed == snapshot_step:
                    snapshot = frame
            if terminated or truncated:
                break
        if not (isinstance(reward, (int, float)) and reward == reward):
            raise ValueError(f"non-finite reward after stepping: {reward!r}")
        if record_dir is not None:
            if snapshot is None:
                snapshot = frame
            import imageio.v2 as imageio

            imageio.imwrite(frame_path, snapshot)
        summary = {
            "status": "ok",
            "mujoco_gl": os.environ.get("MUJOCO_GL"),
            "repo_id": REPO_ID,
            "revision": REVISION,
            "assets": str(root),
            "task": env.task_description,
            "steps": completed,
            "seed": seed,
            "sweep": sweep,
            "image_shape": [height, width, 3],
            "cameras": {k: v for k, v in _check_obs(obs, height, width, "final").items()},
            "agent_pos": [round(float(x), 3) for x in obs["agent_pos"]],
            "reward": float(reward),
            "cubes_in_box": int(info.get("cubes_in_box", 0)),
        }
        if record_dir is not None:
            summary["video"] = str(video_path)
            summary["frame"] = str(frame_path)
        return summary
    finally:
        if writer is not None:
            writer.close()
        env.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help=f"control steps to run (default: {PREVIEW_STEPS} with --save-video, else 5)",
    )
    parser.add_argument("--seed", type=int, default=0, help="reset seed (default: 0)")
    parser.add_argument("--height", type=int, default=480, help="observation height (default: 480)")
    parser.add_argument("--width", type=int, default=640, help="observation width (default: 640)")
    parser.add_argument(
        "--save-video",
        action="store_true",
        help=f"run a sinusoidal joint sweep and write smoke_preview.mp4 + smoke_frame.png "
        f"(default: {PREVIEW_STEPS} steps, 30 fps)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"directory for --save-video outputs (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args(argv)
    steps = args.steps if args.steps is not None else (PREVIEW_STEPS if args.save_video else 5)

    try:
        summary = run_smoke(
            steps=steps,
            seed=args.seed,
            height=args.height,
            width=args.width,
            sweep=args.save_video,
            record_dir=args.output_dir if args.save_video else None,
        )
    except (MissingDependencyError, MissingAssetError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(
            f"ERROR: headless SO-101 MuJoCo smoke test failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        print(
            "Hint: headless rendering needs MUJOCO_GL=egl and working EGL/GPU libraries "
            "(check `ldconfig -p | grep -i egl` and `nvidia-smi`).",
            file=sys.stderr,
        )
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
