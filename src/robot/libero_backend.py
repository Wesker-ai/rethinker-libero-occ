"""LIBERO/robosuite backend for the Rethinker + EmbodiedPromptForge stack.

Wraps a LIBERO ``ControlEnv`` (robosuite + MuJoCo) behind the
``RobotBackend`` protocol, plus actor-level skill shims so the symbolic
``PrimitiveLibrary`` can operate unchanged.

The backend exposes two operation modes:

* **skill mode** (default): high-level methods such as ``grasp_object`` and
  ``place_object_at`` are implemented with simple position-based heuristics
  on top of robosuite's OSC_POSE controller.  These are intentionally
  lightweight — they are meant to prove the pipeline, not to match a motion
  planner's quality.
* **policy mode**: a ``policy_fn`` callable can be injected; when set, skill
  methods delegate low-level action generation to the policy (e.g. a
  fine-tuned SmolVLA), while the backend still handles environment I/O,
  state reading and success checking.

Compatible with both mujoco 2.3.x (robosuite 1.4.x) and mujoco 3.x
(robosuite 1.5+): MuJoCo API differences are funnelled through
:func:`_body_id`.
"""

from __future__ import annotations

import time
import hashlib
from copy import deepcopy
from typing import Any, Callable

import numpy as np
from loguru import logger

from robot.interface import RobotBackend
from robot.state import Pose, RobotState


class LiberoObservationError(RuntimeError):
    """The requested camera did not provide a usable RGB observation."""


def _body_id(model: Any, name: str) -> int:
    """Resolve a MuJoCo body id across mujoco 2.x and 3.x.

    mujoco 2.3.x exposes ``model.body_name2id``; mujoco 3.x removed it in
    favour of ``mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)``.
    """
    name2id = getattr(model, "body_name2id", None)
    if callable(name2id):
        return name2id(name)
    import mujoco

    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


class LiberoBackend(RobotBackend):
    """Backend that wraps a LIBERO ``ControlEnv`` instance.

    Args:
        config: Optional configuration dict.
        env: A live LIBERO ``ControlEnv`` (or compatible) instance.
        object_mapping: Semantic label → MuJoCo body name mapping.  When
            ``None``, the backend falls back to the env's ``obj_of_interest``
            list and exact string matching.
        policy_fn: Optional callable ``(obs, instruction) -> action_chunk``
            used in policy mode.  If provided, ``grasp_object`` and
            ``place_object_at`` will run the policy in closed loop until
            success or a step budget is exhausted.
        max_policy_steps: Safety cap for policy-mode skill execution.
        task_name: LIBERO task stem this backend episode is running (e.g.
            ``"put_the_bowl_on_the_plate"``).  Used by the refiner gate:
            the learned grasp refiner only takes over skill-mode grasps
            for whitelisted tasks.

    Refiner gate (config dict, recorded into run_config.json by the
    caller so the configuration is reproducible)::

        config = {"refiner": {
            "enabled": True,                       # default False
            "ckpt": "results/libero_refiner_model_agentview.pt",
            "tasks": ["put_the_bowl_on_the_plate"],  # per-task whitelist
            "gate_tau": 0.25,
            "per_scene": 32, "n_attempts": 4,
        }}

    When ``enabled`` is false or ``task_name`` is not in ``tasks`` the
    skill path is exactly the old heuristic.  The can class is
    deliberately NOT whitelisted: skill is 3/3 there and the current
    single model is bowl-biased (see REPORT_LIBERO_REFINER.md).

    Grasp-proposal gate (same whitelist semantics; the network proposes
    its own candidates from the agentview depth map instead of reranking
    a hand-crafted grid)::

        config = {"grasp_proposal": {
            "enabled": True,                       # default False
            "ckpt": "results/grasp_proposal_model.pt",
            "tasks": ["pick_up_the_cream_cheese_and_place_it_in_the_basket"],
            "n_attempts": 3,
            "z_policy": {"bowl": "base", "can": "base", "box": "surf"},
        }}

    Precedence when several gates match: policy_fn > proposal > refiner >
    heuristic.  The two learned executors are validated on DISJOINT
    classes (proposal on box 9/16, refiner on bowl 5/8; both regress on
    can, which stays on the heuristic skill at 16/16), so whitelists
    SHOULD be mutually exclusive per task — the deployed config keeps
    them disjoint by construction.  If a config whitelists the same task
    for both, the proposal wins deterministically (it is class-aware via
    its per-class z_policy, while the refiner model is bowl-biased), and
    a warning is logged so the overlap shows up in the run record.
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        env: Any | None = None,
        object_mapping: dict[str, str] | None = None,
        policy_fn: Callable[[dict, str], np.ndarray] | None = None,
        max_policy_steps: int = 200,
        task_name: str | None = None,
    ) -> None:
        self.config = config or {}
        self.env = env
        self.object_mapping = dict(object_mapping or {})
        self.policy_fn = policy_fn
        self.max_policy_steps = max_policy_steps
        self.task_name = task_name
        self._refiner: Any | None = None
        self._proposer: Any | None = None
        self._grasped_label: str | None = None
        self._grasped_body: str | None = None
        self._camera = "agentview"
        self._terminated = False
        self._observation_read_index = 0
        self._last_observation_metadata: dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    # Environment lifecycle
    # ------------------------------------------------------------------ #

    def _require_env(self) -> Any:
        if self.env is None:
            raise NotImplementedError(
                "LiberoBackend requires a live LIBERO ControlEnv. Pass ``env`` at construction."
            )
        return self.env

    def reset(self) -> None:
        env = self._require_env()
        env.reset()
        self._grasped_label = None
        self._grasped_body = None
        self._camera = "agentview"
        self._terminated = False
        self._observation_read_index = 0
        self._last_observation_metadata = {}

    def close(self) -> None:
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass
            self.env = None

    def stop(self) -> None:
        # LIBERO/robosuite has no explicit emergency stop; sending zero
        # action is the practical equivalent.
        env = self._require_env()
        try:
            zero_action = np.zeros(env.env.action_dim)
            env.step(zero_action)
        except Exception as exc:
            logger.warning("LiberoBackend.stop() failed: {}", exc)

    # ------------------------------------------------------------------ #
    # State reading
    # ------------------------------------------------------------------ #

    # Keep the legacy cycle available to explicit callers. REOBSERVE itself
    # selects a named, configured camera; it does not implicitly cycle.
    # A different camera does not guarantee that a hidden target is revealed.
    _OBSERVATION_CAMERAS = ("agentview", "sideview")
    # Explicit reads may use the wrist image already provided by the env.
    # Keep the legacy opt-in cycle unchanged; this does not synchronize a
    # visibility provider or certify that a new camera verifies a condition.
    _EXPLICIT_OBSERVATION_CAMERAS = (*_OBSERVATION_CAMERAS, "robot0_eye_in_hand")

    @property
    def current_camera(self) -> str:
        return self._camera

    @property
    def available_observation_cameras(self) -> tuple[str, ...]:
        configured = getattr(getattr(self.env, "env", None), "camera_names", None)
        if isinstance(configured, str):
            configured = [configured]
        if configured is not None:
            return tuple(name for name in configured if name in self._EXPLICIT_OBSERVATION_CAMERAS)
        # Compatibility for wrappers that do not expose camera_names. The
        # subsequent image read must still fail if the image is unavailable.
        return self._EXPLICIT_OBSERVATION_CAMERAS

    def set_camera(self, name: str) -> None:
        """Switch the camera used by :meth:`read_state`."""
        if name not in self.available_observation_cameras:
            raise ValueError(
                f"unknown observation camera {name!r}; "
                f"choose from {self.available_observation_cameras}"
            )
        self._camera = name

    def cycle_camera(self) -> str:
        """Advance to the next observation camera; returns its name."""
        cameras = list(self._OBSERVATION_CAMERAS)
        if self._camera not in cameras:
            # An explicitly selected out-of-cycle camera rejoins at the
            # first legacy camera; no new entry is added to the cycle.
            self._camera = cameras[0]
            return self._camera
        idx = cameras.index(self._camera)
        self._camera = cameras[(idx + 1) % len(cameras)]
        return self._camera

    @property
    def last_observation_metadata(self) -> dict[str, Any]:
        """Audit of the last read; differing pixels are not verified evidence.

        ``sim_time`` is a state clock, not a camera exposure timestamp.
        Returning a copy prevents consumers from mutating the read record.
        """
        return deepcopy(self._last_observation_metadata)

    def read_state(self, arm_tag: str = "right") -> RobotState:
        env = self._require_env()
        previous = self._last_observation_metadata
        self._observation_read_index += 1
        image_key = f"{self._camera}_image"
        self._last_observation_metadata = {
            "valid": False,
            "camera": self._camera,
            "image_key": image_key,
            "source": "libero_get_observations",
            "acquisition_mode": "cached_observables",
            "force_update_requested": False,
            "read_index": self._observation_read_index,
            "read_at": time.time(),
            "sensor_frame_id": None,
            "sensor_timestamp": None,
            "new_evidence_verified": False,
            "same_camera_as_previous_read": (
                previous.get("camera") == self._camera if previous else None
            ),
        }
        try:
            obs = env.env._get_observations()
        except Exception as exc:
            self._last_observation_metadata["invalid_reason"] = "observation_read_failed"
            self._last_observation_metadata["error_type"] = type(exc).__name__
            raise LiberoObservationError("LIBERO observation read failed") from exc

        def invalid(reason: str) -> None:
            self._last_observation_metadata["invalid_reason"] = reason
            raise LiberoObservationError(f"Invalid LIBERO camera {self._camera!r}: {reason}")

        if not isinstance(obs, dict):
            invalid("observation_is_not_a_mapping")
        rgb = obs.get(image_key)
        if rgb is None:
            invalid("missing_camera_image")
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size:
            invalid("invalid_rgb_shape")
        if rgb.dtype != np.uint8:
            invalid("rgb_must_be_uint8")
        if not np.any(rgb):
            invalid("all_black_camera_image")
        # robosuite returns images flipped vertically. Never substitute a
        # black image or another camera when the requested source is invalid.
        rgb = rgb[::-1].copy()
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        sim_time = getattr(getattr(getattr(env, "sim", None), "data", None), "time", None)
        sim_time = float(sim_time) if sim_time is not None else None
        self._last_observation_metadata.update(
            {
                "image_sha256": digest,
                "image_shape": list(rgb.shape),
                "sim_time": sim_time,
                "same_pixels_as_previous_read": (
                    digest == previous["image_sha256"]
                    and list(rgb.shape) == previous.get("image_shape")
                    if "image_sha256" in previous
                    else None
                ),
                "same_sim_time_as_previous_read": (
                    sim_time == previous.get("sim_time")
                    if sim_time is not None and previous.get("sim_time") is not None
                    else None
                ),
            }
        )

        # End-effector pose (robosuite convention: robot0_eef_pos / _quat)
        eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        eef_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
        pose_vec = np.concatenate([eef_pos, eef_quat]).tolist()

        # Gripper opening: robosuite returns joint positions; normalise to
        # [0, 1] where 1 = fully open.  For Panda the two finger joints are
        # roughly [0, 0.04] each.
        gripper_qpos = np.asarray(obs.get("robot0_gripper_qpos", [0.0]))
        gripper = float(np.clip(np.mean(gripper_qpos) / 0.04, 0.0, 1.0))

        state = RobotState(
            pose=Pose.from_list(pose_vec),
            gripper=gripper,
            camera_image=rgb,
            timestamp=time.time(),
        )
        self._last_observation_metadata["valid"] = True
        return state

    def get_object_pose(self, label: str) -> list[float] | None:
        """Return the 3D position of the object mapped to ``label``.

        Looks up the MuJoCo body name in ``object_mapping`` and queries
        ``sim.data.body_xpos``.  Returns ``None`` when the label is unknown
        or the body is absent.
        LIBERO object bodies are actually named ``<label>_main`` (the bare
        label is the robosuite object name, not a body), so fall back to the
        ``_main`` / ``_obj`` suffixes when the exact name is absent.
        """
        env = self._require_env()
        body_name = self.object_mapping.get(label, label)
        for candidate in (body_name, f"{body_name}_main", f"{body_name}_obj"):
            try:
                body_id = _body_id(env.sim.model, candidate)
                pos = env.sim.data.body_xpos[body_id]
                return [float(v) for v in pos]
            except Exception:
                continue
        return None

    def list_objects(self) -> list[str]:
        """Return semantic labels of objects of interest."""
        env = self._require_env()
        try:
            return list(env.obj_of_interest)
        except Exception:
            return list(self.object_mapping.keys())

    # ------------------------------------------------------------------ #
    # Low-level motion primitives
    # ------------------------------------------------------------------ #

    def read_eef_pose_world(self) -> Pose:
        """Robot EEF site pose in world coordinates, matching motion targets.

        This reads site_xpos/site_xmat (robot proprioception), not objects,
        camera observations, or the legacy observation-state pose convention.
        """
        env = self._require_env()
        eef_site_id = env.env.robots[0].eef_site_id
        return Pose.from_list(self._motion_pose(env, eef_site_id).tolist())

    @staticmethod
    def _validate_motion_request(
        pose: Pose | list[float] | np.ndarray,
        steps: int,
        tol: float,
        ori_tol: float | None,
    ) -> tuple[np.ndarray, int, float, float | None]:
        """Reject malformed requests before any environment step is taken."""
        try:
            target = np.asarray(
                pose.to_list() if isinstance(pose, Pose) else pose, dtype=np.float64
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("Motion pose must be a finite 7-vector [xyz, xyzw]") from exc
        if target.shape != (7,) or not np.all(np.isfinite(target)):
            raise ValueError("Motion pose must be a finite 7-vector [xyz, xyzw]")
        norm = float(np.linalg.norm(target[3:]))
        if not np.isfinite(norm) or abs(norm - 1.0) > 1e-3:
            raise ValueError("Motion orientation must be a unit xyzw quaternion")
        target = target.copy()
        target[3:] /= norm  # absorb only floating-point-sized normalization error
        if (
            isinstance(steps, (bool, np.bool_))
            or not isinstance(steps, (int, np.integer))
            or steps < 1
        ):
            raise ValueError("Motion steps must be a positive integer")
        checked = []
        for name, value in (("tol", tol), ("ori_tol", ori_tol)):
            if value is None and name == "ori_tol":
                checked.append(None)
                continue
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.number))
                or not np.isrealobj(value)
            ):
                raise ValueError(f"Motion {name} must be a finite positive scalar")
            value = float(value)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"Motion {name} must be a finite positive scalar")
            checked.append(value)
        return target, int(steps), checked[0], checked[1]

    @staticmethod
    def _motion_pose(env: Any, eef_site_id: int) -> np.ndarray:
        """Read robot proprioception only; never query object poses or render."""
        pos = np.asarray(env.sim.data.site_xpos[eef_site_id], dtype=np.float64)
        rot = np.asarray(env.sim.data.site_xmat[eef_site_id], dtype=np.float64).reshape(3, 3)
        if (
            pos.shape != (3,)
            or not np.all(np.isfinite(pos))
            or not np.all(np.isfinite(rot))
            or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rot), 1.0, atol=1e-5)
        ):
            raise ValueError("Invalid end-effector proprioceptive pose")
        # Symmetric matrix method, vector-first xyzw; robust at pi rotations.
        r = rot
        k = (
            np.array(
                [
                    [
                        r[0, 0] - r[1, 1] - r[2, 2],
                        r[0, 1] + r[1, 0],
                        r[0, 2] + r[2, 0],
                        r[2, 1] - r[1, 2],
                    ],
                    [
                        r[0, 1] + r[1, 0],
                        r[1, 1] - r[0, 0] - r[2, 2],
                        r[1, 2] + r[2, 1],
                        r[0, 2] - r[2, 0],
                    ],
                    [
                        r[0, 2] + r[2, 0],
                        r[1, 2] + r[2, 1],
                        r[2, 2] - r[0, 0] - r[1, 1],
                        r[1, 0] - r[0, 1],
                    ],
                    [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], np.trace(r)],
                ]
            )
            / 3.0
        )
        _, vectors = np.linalg.eigh(k)
        quat = vectors[:, -1]
        if quat[3] < 0:
            quat = -quat
        return np.concatenate([pos, quat])

    @staticmethod
    def _motion_orientation_error(target: np.ndarray, actual: np.ndarray) -> np.ndarray:
        """Shortest world-frame axis-angle of target * inverse(actual), xyzw."""
        vector = -target[3] * actual[:3] + actual[3] * target[:3] - np.cross(target[:3], actual[:3])
        scalar = float(target[3] * actual[3] + np.dot(target[:3], actual[:3]))
        if scalar < 0:
            vector, scalar = -vector, -scalar
        magnitude = float(np.linalg.norm(vector))
        if magnitude < 1e-12:
            return np.zeros(3)
        return vector * (2.0 * np.arctan2(magnitude, scalar) / magnitude)

    def _move_to_checked(
        self,
        pose: Pose | list[float] | np.ndarray,
        arm_tag: str,
        steps: int,
        tol: float,
        ori_tol: float | None,
    ) -> dict[str, Any]:
        target, steps, tol, ori_tol = self._validate_motion_request(pose, steps, tol, ori_tol)
        env = self._require_env()
        eef_site_id = env.env.robots[0].eef_site_id
        terminated_before = self._terminated
        executed = 0
        actual = self._motion_pose(env, eef_site_id)

        def errors() -> tuple[np.ndarray, float, np.ndarray, float | None]:
            delta = target[:3] - actual[:3]
            rotation = (
                self._motion_orientation_error(target[3:], actual[3:])
                if ori_tol is not None
                else np.zeros(3)
            )
            return (
                delta,
                float(np.linalg.norm(delta)),
                rotation,
                (float(np.linalg.norm(rotation)) if ori_tol is not None else None),
            )

        delta, pos_err, rotation, ori_err = errors()
        reached = pos_err <= tol and (ori_tol is None or ori_err <= ori_tol)
        while not self._terminated and not reached and executed < steps:
            # Preserve the original OSC gain/ramp and zero gripper command.
            ramp = min(1.0, pos_err / 0.015)
            action = np.concatenate(
                [
                    np.clip(delta / 0.03, -1.0, 1.0) * ramp,
                    np.clip(rotation / 0.1, -1.0, 1.0),
                    [0.0],
                ]
            )
            _, _, done, _ = env.step(action)
            executed += 1
            if done:
                self._terminated = True
            # Recheck after EVERY step, including the final budget/termination step.
            actual = self._motion_pose(env, eef_site_id)
            delta, pos_err, rotation, ori_err = errors()
            reached = pos_err <= tol and (ori_tol is None or ori_err <= ori_tol)

        status = (
            "not_executed"
            if terminated_before
            else "reached"
            if reached
            else "environment_terminated"
            if self._terminated
            else "step_budget_exhausted"
        )
        return {
            "success": bool(reached and not terminated_before),
            "status": status,
            "reason": status,
            "arm_tag": arm_tag,
            "target": target.tolist(),
            "steps_executed": executed,
            "motion_executed": executed > 0,
            "actual_pose": actual.tolist(),
            "actual_pose_frame": "world",
            "target_pose_frame": "world",
            "actual_pose_source": "robot_eef_site_proprioception",
            "pos_err": pos_err,
            "ori_err": ori_err,
            "position_reached": pos_err <= tol,
            "orientation_reached": (ori_err <= ori_tol if ori_tol is not None else None),
            "orientation_controlled": ori_tol is not None,
            "terminated": bool(self._terminated),
            "terminated_before_call": bool(terminated_before),
        }

    def move_to(
        self,
        pose: Pose | list[float] | np.ndarray,
        arm_tag: str = "right",
        steps: int = 150,
        tol: float = 0.005,
    ) -> dict[str, Any]:
        """Track XYZ with OSC_POSE; report actual arrival or bounded failure.

        The seven-value request uses world XYZ and a unit xyzw quaternion,
        but this legacy position-only primitive sends zero rotation commands.
        ``ori_err`` and ``orientation_reached`` are therefore None. Arrival
        says nothing about contact, object effects, or collision-free motion.
        """
        return self._move_to_checked(pose, arm_tag, steps, tol, None)

    def move_to_with_orientation(
        self,
        pose: Pose | list[float] | np.ndarray,
        arm_tag: str = "right",
        steps: int = 200,
        tol: float = 0.005,
        ori_tol: float = 0.05,
    ) -> dict[str, Any]:
        """Track XYZ and unit xyzw orientation with bounded OSC_POSE control.

        Errors and ``actual_pose`` come from robot site proprioception after
        the final action. A call on an already terminated environment never
        executes or reports success, even when its requested pose matches.
        """
        if ori_tol is None:
            raise ValueError("Motion ori_tol must be a finite positive scalar")
        return self._move_to_checked(pose, arm_tag, steps, tol, ori_tol)

    def set_gripper(self, open: bool, arm_tag: str = "right") -> dict[str, Any]:
        env = self._require_env()
        if self._terminated:
            return {"success": True, "arm_tag": arm_tag, "open": open, "terminated": True}
        # LIBERO Panda gripper action: +1 = close, -1 = open (verified on
        # RT-openvla-oft robosuite 1.4.1: fingertip separation 1.8cm closed
        # vs 9.7cm open).
        grip_cmd = -1.0 if open else 1.0
        action = np.concatenate([np.zeros(6), [grip_cmd]])
        for _ in range(30):
            _, _, done, _ = env.step(action)
            if done:
                self._terminated = True
                break
        return {"success": True, "arm_tag": arm_tag, "open": open}

    # ------------------------------------------------------------------ #
    # Actor-level skills (skill mode / policy mode)
    # ------------------------------------------------------------------ #

    def grasp_object(
        self,
        attr_name: str,
        arm_tag: str = "auto",
        contact_point_id: bool = False,
        pre_grasp_dis: float = 0.1,
        multi_candidate: bool = False,
        learned: bool = False,
    ) -> dict[str, Any]:
        """Grasp the object labelled ``attr_name``.

        In policy mode (``policy_fn`` set) this runs the injected policy in
        closed loop.  In skill mode it uses a simple top-down heuristic:
        move above the object, descend, close gripper, verify by lift.
        """
        if self.policy_fn is not None:
            return self._policy_grasp(attr_name, arm_tag)
        if self._proposal_gated():
            if self._refiner_gated():
                logger.warning(
                    "task {!r} whitelisted for BOTH proposal and refiner; "
                    "proposal wins (see class docstring precedence note)",
                    self.task_name,
                )
            return self._proposal_grasp(attr_name, arm_tag)
        if self._refiner_gated():
            return self._refiner_grasp(attr_name, arm_tag)
        return self._heuristic_grasp(attr_name, arm_tag, pre_grasp_dis)

    # ------------------------------------------------------------------ #
    # Learned grasp proposal network (per-task gated; default off)
    # ------------------------------------------------------------------ #

    def _proposal_gated(self) -> bool:
        """True when the proposal network is enabled AND this episode's
        task is on the whitelist (config["grasp_proposal"], see class
        docstring).  Mirrors _refiner_gated."""
        cfg = (self.config or {}).get("grasp_proposal") or {}
        if not cfg.get("enabled"):
            return False
        tasks = cfg.get("tasks") or []
        return self.task_name is not None and self.task_name in tasks

    def _proposal_grasp(self, label: str, arm_tag: str) -> dict[str, Any]:
        """Skill-mode grasp delegated to the grasp proposal network
        (depth -> quality heatmap -> top-N candidates executed with the
        same open/descend/close/lift mechanics as the heuristic)."""
        from robot.grasp_proposal import GraspProposer

        cfg = self.config["grasp_proposal"]
        if self._proposer is None:
            self._proposer = GraspProposer(cfg["ckpt"], z_policy=cfg.get("z_policy"))
        result = self._proposer.grasp(
            self,
            self._require_env(),
            label,
            n_attempts=int(cfg.get("n_attempts", 3)),
            rng_seed=int(cfg.get("rng_seed", 0)),
        )
        if result.get("carried"):
            self._grasped_label = label
            self._grasped_body = label
        return {
            "success": bool(result.get("carried")),
            "arm_tag": arm_tag,
            "actor": label,
            "proposal": True,
            "lift": {"carried": bool(result.get("carried"))},
            "proposal_detail": result,
        }

    # ------------------------------------------------------------------ #
    # Learned grasp refiner (per-task gated; default off)
    # ------------------------------------------------------------------ #

    def _refiner_gated(self) -> bool:
        """True when the refiner is enabled AND this episode's task is on
        the whitelist (config["refiner"], see class docstring)."""
        cfg = (self.config or {}).get("refiner") or {}
        if not cfg.get("enabled"):
            return False
        tasks = cfg.get("tasks") or []
        return self.task_name is not None and self.task_name in tasks

    def _refiner_grasp(self, label: str, arm_tag: str) -> dict[str, Any]:
        """Skill-mode grasp delegated to the trained RefinerNet wrapper
        (candidate rerank + gated residual nudge)."""
        from robot.libero_refiner import LiberoRefiner

        cfg = self.config["refiner"]
        if self._refiner is None:
            self._refiner = LiberoRefiner(cfg["ckpt"], gate_tau=float(cfg.get("gate_tau", 0.25)))
        result = self._refiner.grasp(
            self,
            self._require_env(),
            label,
            per_scene=int(cfg.get("per_scene", 32)),
            n_attempts=int(cfg.get("n_attempts", 4)),
            gate_tau=float(cfg.get("gate_tau", 0.25)),
            rng_seed=int(cfg.get("rng_seed", 0)),
        )
        if result.get("carried"):
            self._grasped_label = label
            self._grasped_body = label
        return {
            "success": bool(result.get("carried")),
            "arm_tag": arm_tag,
            "actor": label,
            "refiner": True,
            "lift": {"carried": bool(result.get("carried"))},
            "refiner_detail": result,
        }

    def place_object_at(
        self,
        attr_name: str | None = None,
        target_attr_name: str | None = None,
        arm_tag: str | None = None,
        offset: list[float] | None = None,
        mirror_offset_with_arm: bool = False,
        pre_dis: float = 0.05,
        use_held_functional_point: bool = False,
    ) -> dict[str, Any]:
        """Place the grasped object at / beside a target.

        Skill mode: moves to the target position plus ``offset`` and opens
        the gripper.  Policy mode: delegates to the injected policy.
        """
        if self.policy_fn is not None:
            return self._policy_place(target_attr_name, offset)
        return self._heuristic_place(target_attr_name, offset)

    def place_aside(self, arm_tag: str | None = None) -> dict[str, Any]:
        """Place the grasped object at a safe aside spot."""
        # Simple table-centre bias: shift toward the workspace middle.
        return self._heuristic_place(None, offset=[-0.15, -0.15, 0.0])

    def move_by_displacement(
        self,
        arm_tag: str,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        quat: list | None = None,
        move_axis: str = "world",
    ) -> dict[str, Any]:
        """Move the end-effector by a relative displacement."""
        env = self._require_env()
        if self._terminated:
            return {"success": True, "arm_tag": arm_tag, "terminated": True}
        action = np.concatenate([[x, y, z], [0.0, 0.0, 0.0], [0.0]])
        for _ in range(10):
            _, _, done, _ = env.step(action)
            if done:
                self._terminated = True
                break
        return {"success": True, "arm_tag": arm_tag}

    @staticmethod
    def _skill_motion_feedback(motion: dict[str, Any]) -> dict[str, Any]:
        """Expose execution facts without oracle-derived motion target poses.

        Robot-only observation tools may keep their full motion record. These
        legacy object skills derive targets from privileged geometry, so their
        public feedback omits target/actual pose and any unknown payload keys.
        """
        keys = (
            "success",
            "status",
            "reason",
            "steps_executed",
            "motion_executed",
            "pos_err",
            "ori_err",
            "position_reached",
            "orientation_reached",
            "orientation_controlled",
            "terminated",
            "terminated_before_call",
        )
        return {key: motion[key] for key in keys if key in motion}

    def lift(self, arm_tag: str | None = None, dz: float = 0.08) -> dict[str, Any]:
        """Lift the end-effector and verify the grasped object follows."""
        env = self._require_env()
        z_before = None
        if self._grasped_body:
            z_before = self.get_object_pose(self._grasped_body)

        eef_site_id = env.env.robots[0].eef_site_id
        current = list(env.sim.data.site_xpos[eef_site_id])
        motion = self.move_to([current[0], current[1], current[2] + dz, 0.0, 0.0, 0.0, 1.0])

        carried = True
        if z_before is not None:
            z_after = self.get_object_pose(self._grasped_body)
            carried = (z_after[2] - z_before[2]) >= dz * 0.5
        return {
            "success": True,
            "arm_tag": arm_tag or "right",
            "dz": dz,
            "carried": carried,
            "motion": self._skill_motion_feedback(motion),
        }

    # ------------------------------------------------------------------ #
    # Skill-mode heuristics
    # ------------------------------------------------------------------ #

    def _heuristic_grasp(self, label: str, arm_tag: str, pre_grasp_dis: float) -> dict[str, Any]:
        pos = self.get_object_pose(label)
        if pos is None:
            return {"success": False, "arm_tag": arm_tag, "actor": label}

        # The object body origin sits at the object base; gripping AT the
        # base lets the fingers slide under/around small objects.  Aim the
        # grip site slightly above the base so the fingers straddle the
        # object walls.  Tall objects (bottles) are grasped higher, near
        # mid-height: a low grasp leaves the COM far above the grip and the
        # object pendulums during transport, missing the place target by
        # ~10cm (ketchup-into-basket diagnosis, sweep_container_release.log).
        grasp_pos = [pos[0], pos[1], pos[2] + self._grasp_lift_for(label)]
        # Approach from above with the gripper open
        above = [pos[0], pos[1], pos[2] + pre_grasp_dis]
        self.set_gripper(open=True, arm_tag=arm_tag)
        motions = [
            self._skill_motion_feedback(self.move_to(above + [0.0, 0.0, 0.0, 1.0], arm_tag=arm_tag))
        ]
        motions.append(
            self._skill_motion_feedback(
                self.move_to(grasp_pos + [0.0, 0.0, 0.0, 1.0], arm_tag=arm_tag)
            )
        )
        self.set_gripper(open=False, arm_tag=arm_tag)

        # Mark the intended carry target BEFORE lifting so ``lift`` can
        # honestly verify that the object follows (z_before is None and the
        # check vacuously passes when _grasped_body is unset).
        self._grasped_label = label
        self._grasped_body = label
        lift = self.lift(arm_tag=arm_tag, dz=0.08)
        success = lift.get("carried", False)
        if not success:
            self._grasped_label = None
            self._grasped_body = None
        return {
            "success": success,
            "arm_tag": arm_tag,
            "actor": label,
            "lift": lift,
            "motions": motions,
        }

    def _heuristic_place(
        self, target_label: str | None, offset: list[float] | None
    ) -> dict[str, Any]:
        if self._grasped_label is None:
            return {"success": False, "status": "no object grasped"}

        if target_label:
            target_pos = self.get_object_pose(target_label)
            if target_pos is None:
                return {"success": False, "status": f"target {target_label} not found"}
        else:
            current = self.read_state().pose.position
            target_pos = list(current)

        delta = list(offset or [0.0, 0.0, 0.0])
        place_pos = [
            target_pos[0] + delta[0],
            target_pos[1] + delta[1],
            target_pos[2] + delta[2],
        ]
        if target_label is not None and any(p in target_label for p in self._FLAT_PLACE_TARGETS):
            return self._place_flat_low(place_pos, target_label)
        # Release from a hover above the target: releasing AT the target
        # body centre collides with the target and knocks it over, and
        # descending INTO a container (basket, drawer) is blocked by its
        # walls — so release just above the rim and let the object drop in.
        # The success predicate (On / In) only checks the settled pose.
        # The release point is xy-compensated by the live held offset (same
        # trick as _place_flat_low): without it, rim grasps drop the object
        # 3-5cm off the opening and it lands on the container edge — the
        # exec-v2 debt where container targets carried 1.0 but check_success
        # stayed 0.0.  Drop reduced 10cm -> 6cm to cut rim bounces.
        env = self._require_env()
        off = [0.0, 0.0, 0.0]
        held_pos = self.get_object_pose(self._grasped_body) if self._grasped_body else None
        if held_pos is not None:
            eef_id = env.env.robots[0].eef_site_id
            eef = list(env.sim.data.site_xpos[eef_id])
            off = [eef[i] - held_pos[i] for i in range(3)]
        rx, ry = place_pos[0] + off[0], place_pos[1] + off[1]
        # Release height from the live held offset, not a fixed offset above
        # the target origin: with a top grasp the held object hangs far
        # below the eef, so a fixed +8cm parks the gripper centimeters
        # BELOW the rim and the fingers collide with it on the way in.
        # Aim: object bottom _CONTAINER_RELEASE_Z above the target origin
        # (basket origin == its floor), i.e. just inside the opening.
        rz = place_pos[2] + off[2] + self._CONTAINER_RELEASE_Z
        quat = [0.0, 0.0, 0.0, 1.0]
        motions = [
            self._skill_motion_feedback(self.move_to([rx, ry, rz + self._CONTAINER_HOVER_Z] + quat))
        ]
        motions.append(
            self._skill_motion_feedback(self.move_to([rx, ry, rz] + quat, steps=200, tol=0.004))
        )
        self.set_gripper(open=True)
        motions.append(
            self._skill_motion_feedback(self.move_to([rx, ry, rz + self._CONTAINER_HOVER_Z] + quat))
        )
        self._grasped_label = None
        self._grasped_body = None
        return {"success": True, "target": target_label, "motions": motions}

    # Target labels that are flat placement surfaces.  LIBERO's On
    # predicate (base_object_states.check_ontop) requires contact AND
    # origin-xy distance < 3cm, so the 10cm hover drop bounces wide
    # objects off them (diag: scripts/diagnose_libero_place.py,
    # results/libero_place_diag_bowl*.json — hover drop 0/8, the low
    # compensated release below 8/8).  Containers (basket, drawer,
    # microwave...) keep the hover drop: their walls block a low descent.
    def _grasp_lift_for(self, label: str) -> float:
        """Grasp height above the object base, from live geometry.

        From the object's MuJoCo geom extents: short objects keep the
        tuned base+2cm straddle band; tall bottles grasp near the top so
        the mass hangs stably below the grip (see container place debt).
        """
        env = self._require_env()
        body_name = self.object_mapping.get(label, label)
        body = None
        for candidate in (body_name, f"{body_name}_main", f"{body_name}_obj"):
            try:
                body = _body_id(env.sim.model, candidate)
                break
            except Exception:
                continue
        if body is None:
            return 0.02
        try:
            model = env.sim.model
            z_max = 0.0
            for gid in range(model.ngeom):
                if model.geom_bodyid[gid] != body:
                    continue
                cz = model.geom_pos[gid][2]
                hz = model.geom_size[gid][2]
                z_max = max(z_max, cz + hz)
            if z_max <= 0.12:
                # short object: the base+2cm straddle band is tuned and
                # verified (soup-can guard); a few mm higher already flips
                # marginal placements (deterministic seeds, place-fix v5).
                return 0.02
            # Tall object (bottle): grasp NEAR THE TOP, not mid-height.
            # Mass hanging below the grip is a stable pendulum; mass above
            # the grip (mid grasp) swings during transport and the bottom
            # sweeps the rim on the way into containers (ketchup diagnosis:
            # bottle kept landing ~11cm off, standing on the basket rim).
            return float(min(z_max - 0.035, 0.22))
        except Exception:
            return 0.02

    _FLAT_PLACE_TARGETS = ("plate", "stove", "table")
    _FLAT_RELEASE_DROP = 0.04  # held-object bottom above target origin (m)
    # Container release: class attrs so place diagnostics can sweep them.
    # Hover high enough to clear the rim on approach, then release just
    # above the target origin — walls block a genuinely low descent.
    _CONTAINER_HOVER_Z = 0.20
    _CONTAINER_RELEASE_Z = 0.08

    def _place_flat_low(self, place_pos: list[float], target_label: str) -> dict[str, Any]:
        """Low compensated release onto a flat target.

        The held offset (eef minus object origin, all 3 axes) is measured
        live while the object hangs in the gripper, so rim grasps — where
        the object centre hangs several cm off the grip axis — are
        compensated: the grip moves to ``place_xy + held_off_xy`` and
        releases with the object bottom ``_FLAT_RELEASE_DROP`` above the
        target origin, low enough that the drop cannot bounce/roll the
        object out of the 3cm On window, high enough that the fingers
        clear the target (a descend-until-contact variant knocked the
        plate away before contact registered).
        """
        env = self._require_env()
        held = self._grasped_body
        held_pos = self.get_object_pose(held)
        if held_pos is None:
            return {"success": False, "status": f"held {held} pose unknown"}
        eef_id = env.env.robots[0].eef_site_id
        eef = list(env.sim.data.site_xpos[eef_id])
        held_off = [eef[i] - held_pos[i] for i in range(3)]
        quat = [0.0, 0.0, 0.0, 1.0]
        motions = [
            self._skill_motion_feedback(
                self.move_to(
                    [
                        place_pos[0] + held_off[0],
                        place_pos[1] + held_off[1],
                        place_pos[2] + held_off[2] + self._FLAT_RELEASE_DROP,
                    ]
                    + quat,
                    steps=200,
                    tol=0.004,
                )
            )
        ]
        self.set_gripper(open=True)
        cur = list(env.sim.data.site_xpos[eef_id])
        motions.append(
            self._skill_motion_feedback(self.move_to([cur[0], cur[1], cur[2] + 0.15] + quat))
        )
        self._grasped_label = None
        self._grasped_body = None
        return {
            "success": True,
            "target": target_label,
            "flat_low_release": True,
            "motions": motions,
            "held_off": [round(v, 4) for v in held_off],
        }

    # ------------------------------------------------------------------ #
    # Policy-mode execution
    # ------------------------------------------------------------------ #

    def run_policy_episode(
        self,
        instruction: str,
        max_steps: int | None = None,
        check_fn: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Run one closed-loop policy episode for a subtask instruction.

        This is the hierarchical contract: the upper-level rethinker hands
        down a natural-language subtask instruction, and the injected
        ``policy_fn`` (e.g. ``SmolVLAHead.as_policy_fn()``) drives the env
        until ``check_fn`` succeeds or the step budget is exhausted.  When
        the policy callable exposes a ``reset`` attribute, it is invoked at
        episode start to clear any internal action queue.

        Args:
            instruction: Natural-language subtask instruction.
            max_steps: Step budget; defaults to ``self.max_policy_steps``.
            check_fn: Success predicate; defaults to ``self.check_success``.

        Returns:
            Dict with ``success``, ``steps``, ``elapsed_s``, ``instruction``
            and ``reason`` (``"success"`` / ``"max_steps"``).
        """
        env = self._require_env()
        if self.policy_fn is None:
            raise RuntimeError("run_policy_episode requires an injected policy_fn.")
        budget = max_steps if max_steps is not None else self.max_policy_steps
        check = check_fn or self.check_success

        reset = getattr(self.policy_fn, "reset", None)
        if callable(reset):
            reset()

        t0 = time.perf_counter()
        steps = 0
        for steps in range(1, budget + 1):
            obs = env.env._get_observations()
            action = self.policy_fn(obs, instruction)
            env.step(action)
            if check():
                return {
                    "success": True,
                    "steps": steps,
                    "elapsed_s": time.perf_counter() - t0,
                    "instruction": instruction,
                    "reason": "success",
                }
        return {
            "success": False,
            "steps": steps,
            "elapsed_s": time.perf_counter() - t0,
            "instruction": instruction,
            "reason": "max_steps",
        }

    def _policy_grasp(self, label: str, arm_tag: str) -> dict[str, Any]:
        instruction = f"pick up the {label}"
        result = self.run_policy_episode(instruction)
        if result["success"]:
            self._grasped_label = label
            self._grasped_body = label
        return {
            "success": result["success"],
            "arm_tag": arm_tag,
            "actor": label,
            "steps": result["steps"],
        }

    def _policy_place(self, target_label: str | None, offset: list[float] | None) -> dict[str, Any]:
        if target_label:
            instruction = f"place the object on the {target_label}"
        else:
            instruction = "place the object on the table"
        result = self.run_policy_episode(instruction)
        if result["success"]:
            self._grasped_label = None
            self._grasped_body = None
        return {
            "success": result["success"],
            "target": target_label,
            "steps": result["steps"],
        }

    # ------------------------------------------------------------------ #
    # Success checking
    # ------------------------------------------------------------------ #

    def check_success(self) -> bool:
        env = self._require_env()
        try:
            return bool(env.check_success())
        except Exception:
            return False

    # ------------------------------------------------------------------ #
    # Actor resolution compatibility (PrimitiveLibrary expects these)
    # ------------------------------------------------------------------ #

    def resolve_actor(self, attr_name: str) -> Any:
        """Return a lightweight actor proxy for the given label.

        The proxy only needs ``get_pose().p`` for PrimitiveLibrary's
        heuristic fallbacks.
        """
        pos = self.get_object_pose(attr_name)
        if pos is None:
            raise RuntimeError(
                f"LiberoBackend env has no actor {attr_name!r}; check the task's object_mapping."
            )
        return _LiberoActorProxy(attr_name, pos)


class _LiberoActorProxy:
    """Minimal stand-in for a simulator actor (label + world position)."""

    def __init__(self, name: str, position: list[float]) -> None:
        self.name = name
        self._position = list(position)

    def get_pose(self) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(p=self._position, q=[0.0, 0.0, 0.0, 1.0])
