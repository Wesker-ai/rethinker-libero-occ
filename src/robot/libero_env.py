"""LIBERO environment factory for the Rethinker + EmbodiedPromptForge stack.

Constructs LIBERO / LIBERO-Occ task envs (robosuite ``OffScreenRenderEnv``,
MuJoCo) for consumption by :class:`robot.libero_backend.LiberoBackend`.
Works with both mujoco 2.3.x and 3.x installs — no version-specific MuJoCo
APIs are touched here; version shims live in ``robot.libero_backend``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger


class LiberoEnvError(RuntimeError):
    """Raised when a LIBERO environment cannot be constructed."""


# Root of the LIBERO-Occ benchmark assets (cloned separately); override with
# the LIBERO_OCC_ROOT environment variable on other machines.
_DEFAULT_OCC_ROOT = Path(
    os.environ.get(
        "LIBERO_OCC_ROOT",
        Path(__file__).resolve().parents[2] / "third_party/libero-occ/benchmark_assets",
    )
)


def _libero_root() -> Path:
    """Return the installed LIBERO package root."""
    try:
        import libero.libero

        return Path(libero.libero.__file__).resolve().parent
    except Exception as exc:
        raise LiberoEnvError(f"LIBERO package not importable: {exc}") from exc


def _resolve_bddl_path(
    task_name: str,
    suite_name: str,
    use_occ: bool = False,
    occ_root: str | Path | None = None,
) -> Path:
    """Resolve the BDDL file for a task.

    When ``use_occ`` is true, look under the LIBERO-Occ benchmark assets;
    otherwise use the stock LIBERO installation.
    """
    if use_occ:
        root = Path(occ_root) if occ_root else _DEFAULT_OCC_ROOT
        bddl_path = root / "bddl_files" / suite_name / f"{task_name}.bddl"
    else:
        root = _libero_root()
        bddl_path = root / "bddl_files" / suite_name / f"{task_name}.bddl"

    if not bddl_path.is_file():
        raise LiberoEnvError(f"BDDL file not found: {bddl_path}")
    return bddl_path


def register_occluded_suite(suite_name: str, task_order_index: int = 0) -> Any:
    """Register/resolve a LIBERO suite missing from ``libero_suite_task_map``.

    hf_libero's benchmark module only registers the 5 standard suites; the
    LIBERO-Occ occluded suites ship their BDDL / init-state files inside the
    installed package and must be registered dynamically.  Registration is
    idempotent per suite name.
    """
    from libero.libero import get_libero_path
    from libero.libero.benchmark import (
        Benchmark,
        Task,
        grab_language_from_filename,
        task_maps,
    )

    bddl_dir = Path(get_libero_path("bddl_files")) / suite_name
    if not bddl_dir.is_dir():
        raise LiberoEnvError(f"missing bddl dir for suite {suite_name!r}: {bddl_dir}")

    if suite_name not in task_maps:
        task_names = sorted(f[:-5] for f in os.listdir(bddl_dir) if f.endswith(".bddl"))
        task_maps[suite_name] = {
            name: Task(
                name=name,
                language=grab_language_from_filename(f"{name}.bddl"),
                problem="Libero",
                problem_folder=suite_name,
                bddl_file=f"{name}.bddl",
                init_states_file=f"{name}.pruned_init",
            )
            for name in task_names
        }

    class OccludedSuite(Benchmark):
        def __init__(self) -> None:
            super().__init__(task_order_index=task_order_index)
            self.name = suite_name
            self._make_benchmark()

    return OccludedSuite()


def _load_numeric_init_states(path: Path) -> np.ndarray:
    """Load local LIBERO NumPy states with PyTorch's restricted unpickler.

    LIBERO's upstream loader omits weights_only, which fails for legacy
    NumPy arrays on PyTorch >= 2.6. Only NumPy array reconstruction and the
    float32/float64 dtype classes are allowed here, in a scoped context.
    Unknown globals fail closed; unrestricted pickle is never a fallback.
    See https://docs.pytorch.org/docs/stable/notes/serialization.html
    """
    import torch

    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:  # NumPy < 2
        from numpy.core.multiarray import _reconstruct

    allowed = [
        np.ndarray,
        np.dtype,
        type(np.dtype(np.float32)),
        type(np.dtype(np.float64)),
        (_reconstruct, "numpy.core.multiarray._reconstruct"),
        (_reconstruct, "numpy._core.multiarray._reconstruct"),
    ]
    try:
        with torch.serialization.safe_globals(allowed):
            states = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise LiberoEnvError(f"Cannot safely load init states {path}: {exc}") from exc
    if not isinstance(states, np.ndarray) or states.dtype not in (
        np.dtype(np.float32),
        np.dtype(np.float64),
    ):
        raise LiberoEnvError(f"Init states {path} must be a float32/float64 NumPy array")
    if states.ndim != 2 or not all(states.shape):
        raise LiberoEnvError(f"Init states {path} must have nonempty [episodes, state] shape")
    if not np.isfinite(states).all():
        raise LiberoEnvError(f"Init states {path} contain nonfinite values")
    return states


def get_task_init_states(task_name: str, suite_name: str) -> np.ndarray:
    """Return validated local ``.pruned_init`` states for a registered task."""
    from libero.libero import get_libero_path

    suite = register_occluded_suite(suite_name)
    task_names = [suite.get_task(i).name for i in range(suite.get_num_tasks())]
    if task_name not in task_names:
        raise LiberoEnvError(f"task {task_name!r} not found in suite {suite_name!r}: {task_names}")
    task = suite.get_task(task_names.index(task_name))
    root = Path(get_libero_path("init_states")).resolve()
    relative = Path(task.problem_folder) / task.init_states_file
    if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".pruned_init":
        raise LiberoEnvError("Task init-state metadata must name a relative .pruned_init file")
    # LIBERO-Occ installs suite directories as symlinks into benchmark_assets.
    # Honor that configured layout while rejecting traversal in task metadata.
    return _load_numeric_init_states(root / relative)


def make_libero_env(
    task_name: str,
    suite_name: str = "libero_goal",
    use_occ: bool = False,
    occ_root: str | Path | None = None,
    seed: int = 0,
    render_freq: int = 0,
    camera_height: int = 256,
    camera_width: int = 256,
    init_state_idx: int | None = None,
    **kwargs: Any,
) -> Any:
    """Construct a LIBERO / LIBERO-Occ environment.

    Args:
        task_name: Task stem (e.g. ``"put_the_bowl_on_the_plate"``).
        suite_name: LIBERO suite name (e.g. ``"libero_goal"``).  When
            ``use_occ`` is true, append ``_occluded`` automatically if not
            present.
        use_occ: Whether to load the occluded variant from LIBERO-Occ.
        occ_root: Optional override for the LIBERO-Occ assets root.
        seed: Random seed applied to the underlying env before reset.
        render_freq: Ignored; kept for API compatibility with the forge
            task schema.  LIBERO envs always run headless.
        camera_height / camera_width: Offscreen render resolution.
        init_state_idx: When set, apply the task's ``.pruned_init`` init
            state at this index (0-49) after ``env.reset()``.  Requires the
            suite's init files in the installed ``libero`` package.

    Returns:
        A LIBERO ``ControlEnv`` instance, compatible with
        :class:`robot.libero_backend.LiberoBackend`.

    Raises:
        LiberoEnvError: If the BDDL file is missing or env creation fails.
    """
    try:
        from libero.libero.envs import OffScreenRenderEnv
    except Exception as exc:
        raise LiberoEnvError(f"LIBERO envs not importable: {exc}") from exc

    if use_occ and not suite_name.endswith("_occluded"):
        suite_name = f"{suite_name}_occluded"

    bddl_path = _resolve_bddl_path(task_name, suite_name, use_occ, occ_root)

    env_args = {
        "bddl_file_name": str(bddl_path),
        "camera_heights": camera_height,
        "camera_widths": camera_width,
        # NOTE: sideview was removed from the default camera set.  With
        # three offscreen cameras the EGL pipeline intermittently corrupts
        # the agentview / eye-in-hand images during policy-driven episodes
        # (bisected 2026-09-27: SmolVLA closed-loop eval goes 20% -> 0%),
        # which silently breaks any VLA policy consuming those frames.
        # Camera switching is gated behind allow_camera_switch (default
        # off) anyway; re-add sideview here only together with a fix for
        # the multi-camera render corruption.
        "camera_names": ["agentview", "robot0_eye_in_hand"],
        "has_renderer": False,
        "has_offscreen_renderer": True,
        "use_camera_obs": True,
        "control_freq": 20,
        "horizon": 1000,
    }
    # Filter out keys that belong to the task schema but not the env ctor
    _drop_keys = {
        "suite",
        "task_name",
        "seed",
        "render_freq",
        "save_data",
        "collect_data",
        "stack_scene",
    }
    env_args.update({k: v for k, v in kwargs.items() if k not in _drop_keys})

    env = None
    operation = "create LIBERO env"
    try:
        env = OffScreenRenderEnv(**env_args)
        # LIBERO exposes seeding through ControlEnv.seed(), rather than
        # its constructor. Apply it before reset samples object poses.
        env.seed(seed)
        env.reset()
        if init_state_idx is not None:
            operation = f"apply init state {init_state_idx}"
            init_states = get_task_init_states(task_name, suite_name)
            if not 0 <= init_state_idx < len(init_states):
                raise IndexError(f"init_state_idx must be in [0, {len(init_states) - 1}]")
            env.set_init_state(init_states[init_state_idx])
    except Exception as exc:
        # The caller cannot close an environment that this factory never
        # returned. Release MuJoCo/EGL resources on reset or init failures.
        if env is not None:
            try:
                env.close()
            except Exception as close_error:
                logger.warning("LIBERO setup cleanup failed: {}", close_error)
        raise LiberoEnvError(
            f"Failed to {operation} for {task_name!r} ({suite_name}): {exc}"
        ) from exc

    logger.info(
        "make_libero_env: task={!r} suite={!r} occ={} bddl={}",
        task_name,
        suite_name,
        use_occ,
        bddl_path,
    )
    return env
