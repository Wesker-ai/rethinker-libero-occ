"""Finite wrist-observation motions using robot proprioception only.

These diagnostic motions are bounded in world coordinates. Workspace admission
is NOT a collision certificate, image change is NOT information gain, and an
arrived wrist pose is NOT a verified object identity. No object pose, mask,
target label or simulator restore API is consumed here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from typing import Any

import numpy as np

from robot.state import Pose


VIEW_OFFSETS = {
    "left": (0.0, 0.06, 0.0),
    "right": (0.0, -0.06, 0.0),
    "forward": (0.06, 0.0, 0.0),
    "back": (-0.06, 0.0, 0.0),
    "up": (0.0, 0.0, 0.06),
    "closer": (0.0, 0.0, -0.04),
}


@dataclass(frozen=True)
class ObservationMotionConfig:
    """Fixed diagnostic support domain, not an inferred free-space model."""

    max_steps: int = 150
    position_tolerance_m: float = 0.005
    orientation_tolerance_rad: float = 0.05
    max_translation_m: float = 0.061
    max_restore_translation_m: float = 0.08
    workspace_lower: tuple[float, float, float] = (-0.35, -0.35, 0.18)
    workspace_upper: tuple[float, float, float] = (0.35, 0.35, 0.65)

    def __post_init__(self):
        if type(self.max_steps) is not int or not 1 <= self.max_steps <= 300:
            raise ValueError("max_steps must be an integer in 1..300")
        for value in (
            self.position_tolerance_m,
            self.orientation_tolerance_rad,
            self.max_translation_m,
            self.max_restore_translation_m,
        ):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Observation limits must be finite and positive")
        if max(self.max_translation_m, self.max_restore_translation_m) > 0.10:
            raise ValueError("Diagnostic translation limit cannot exceed 0.10 m")
        lo, hi = np.asarray(self.workspace_lower), np.asarray(self.workspace_upper)
        if (
            lo.shape != (3,)
            or hi.shape != (3,)
            or not np.isfinite([lo, hi]).all()
            or not (lo < hi).all()
        ):
            raise ValueError("Workspace must contain three ordered finite bounds")


class BoundedObserver:
    """One pending inspect/restore transaction with a fixed set of views.

    After every attempted physical motion, restore is required even on failure.
    It uses normal control, never resets physical state. The backend's declared
    held-object flag is a conservative rejection condition; absence of that flag
    does not certify an empty gripper or collision-free motion.
    """

    def __init__(self, backend: Any, config: dict | ObservationMotionConfig | None = None):
        self.backend = backend
        self.config = (
            config
            if isinstance(config, ObservationMotionConfig)
            else ObservationMotionConfig(**(config or {}))
        )
        self._anchor: Pose | None = None
        self._pending = False
        self._arm_tag = "right"

    @property
    def restore_required(self) -> bool:
        return self._pending

    def capabilities(self) -> dict:
        return {
            "schema": "verified_memory.bounded_observation_capabilities/v1",
            "pose_frame": "world",
            "view_offsets_m": {k: list(v) for k, v in VIEW_OFFSETS.items()},
            "limits": asdict(self.config),
            "admission": "fixed_workspace_and_declared_holding_guard",
            "collision_free_certified": False,
            "gripper_occupancy_verified": False,
            "target_guided_camera_placement": False,
            "required_robot_api": [
                "read_state",
                "read_eef_pose_world",
                "move_to_with_orientation",
                "set_camera",
            ],
            "observation_camera": "robot0_eye_in_hand",
        }

    def _snapshot(self, *, require_image: bool = True) -> dict:
        pose = self.backend.read_eef_pose_world()
        values = np.asarray(pose.to_list(), dtype=float)
        if (
            values.shape != (7,)
            or not np.isfinite(values).all()
            or not np.isclose(np.linalg.norm(values[3:]), 1.0, atol=1e-5)
        ):
            raise ValueError("Invalid world-frame robot pose")
        result = {
            "eef_pose_world": values.tolist(),
            "gripper": None,
            "image_sha256": None,
            "camera": "robot0_eye_in_hand",
            "sim_time": None,
            "pose_frame": "world",
            "image_read_success": False,
        }
        previous = getattr(self.backend, "current_camera", None)
        try:
            if previous != "robot0_eye_in_hand":
                self.backend.set_camera("robot0_eye_in_hand")
            state = self.backend.read_state(arm_tag=self._arm_tag)
            image = np.asarray(state.camera_image)
            if (
                image.ndim != 3
                or image.shape[-1] != 3
                or image.dtype != np.uint8
                or not image.size
                or not image.any()
            ):
                raise ValueError("Invalid observation image")
            metadata = getattr(self.backend, "last_observation_metadata", {})
            actual = metadata.get("camera", getattr(self.backend, "current_camera", None))
            if actual != "robot0_eye_in_hand":
                raise ValueError("Requested wrist camera was not actually read")
            result.update(
                gripper=float(state.gripper),
                image_read_success=True,
                image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                sim_time=metadata.get("sim_time"),
            )
        except Exception as exc:
            if require_image:
                raise
            result["image_error_type"] = type(exc).__name__
        finally:
            if previous is not None and previous != getattr(self.backend, "current_camera", None):
                try:
                    self.backend.set_camera(previous)
                except Exception as exc:
                    if require_image:
                        raise
                    result["camera_restore_error_type"] = type(exc).__name__
        return result

    def _inside(self, position) -> bool:
        p = np.asarray(position)
        return bool(
            (p >= self.config.workspace_lower).all() and (p <= self.config.workspace_upper).all()
        )

    def _base(self, view_id: str | None) -> dict:
        return {
            "schema": "verified_memory.bounded_observation_result/v1",
            "view_id": view_id,
            "pose_frame": "world",
            "success": False,
            "execution_status": "not_executed",
            "motion": None,
            "before": None,
            "after": None,
            "restore_required": self._pending,
            "evidence_new_verified": False,
            "new_evidence_verified": False,
            "information_effect": "unknown",
            "physical_state_change_possible": False,
            "collision_free_certified": False,
            "gripper_occupancy_verified": False,
        }

    @staticmethod
    def _status(motion: dict) -> str:
        status = motion.get("status")
        if status in {"reached", "step_budget_exhausted", "environment_terminated", "not_executed"}:
            return status
        return "unverified_controller_outcome"

    def _move(self, target: Pose) -> dict:
        return self.backend.move_to_with_orientation(
            target,
            arm_tag=self._arm_tag,
            steps=self.config.max_steps,
            tol=self.config.position_tolerance_m,
            ori_tol=self.config.orientation_tolerance_rad,
        )

    def _reached(self, motion: dict, after: dict, target: Pose) -> bool:
        p = after["eef_pose_world"]
        q1, q2 = np.asarray(p[3:]), np.asarray(target.orientation)
        angle = 2 * math.acos(float(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0)))
        return bool(
            motion.get("success") is True
            and self._status(motion) == "reached"
            and np.linalg.norm(np.asarray(p[:3]) - target.position)
            <= self.config.position_tolerance_m
            and angle <= self.config.orientation_tolerance_rad
        )

    def inspect(self, view_id: str, arm_tag: str = "right") -> dict:
        result = self._base(view_id)
        if view_id not in VIEW_OFFSETS:
            return {**result, "reason": "unsupported_view"}
        if arm_tag != "right":
            return {**result, "reason": "unsupported_arm"}
        if self._pending:
            return {**result, "reason": "restore_required_before_next_inspection"}
        if getattr(self.backend, "_grasped_label", None) is not None:
            return {**result, "reason": "declared_held_object"}
        if getattr(self.backend, "_terminated", False):
            return {**result, "reason": "environment_already_terminated"}
        self._arm_tag = arm_tag
        try:
            before = self._snapshot()
        except Exception as exc:
            return {
                **result,
                "reason": "pre_motion_observation_unavailable",
                "error_type": type(exc).__name__,
            }
        result["before"] = before
        anchor = Pose.from_list(before["eef_pose_world"])
        offset = np.asarray(VIEW_OFFSETS[view_id])
        target = Pose(
            position=(np.asarray(anchor.position) + offset).tolist(), orientation=anchor.orientation
        )
        result["requested_pose_world"] = target.to_list()
        if np.linalg.norm(offset) > self.config.max_translation_m:
            return {**result, "reason": "translation_outside_admitted_domain"}
        if not self._inside(anchor.position) or not self._inside(target.position):
            return {**result, "reason": "workspace_outside_admitted_domain"}
        self._anchor, self._pending = anchor, True
        result.update(restore_required=True, physical_state_change_possible=True)
        try:
            motion = self._move(target)
            result.update(motion=motion, execution_status=self._status(motion))
            after = self._snapshot()
            result.update(
                after=after,
                success=self._reached(motion, after, target),
                image_pixels_changed=before["image_sha256"] != after["image_sha256"],
            )
            if not result["success"] and self._status(motion) == "reached":
                result.update(execution_status="post_motion_pose_mismatch")
        except Exception as exc:
            # The controller may have partially moved. Keep the transaction and
            # do not expose arbitrary simulator exception strings as evidence.
            result.update(
                execution_status="execution_error",
                error_type=type(exc).__name__,
                reason="inspection_or_post_motion_observation_failed",
            )
        return result

    def restore(self) -> dict:
        result = self._base(None)
        if not self._pending or self._anchor is None:
            return {**result, "reason": "no_pending_inspection"}
        result.update(
            requested_pose_world=self._anchor.to_list(),
            restore_required=True,
            physical_state_change_possible=False,
        )
        try:
            result["before"] = self._snapshot(require_image=False)
            current = result["before"]["eef_pose_world"][:3]
            if (
                not self._inside(current)
                or not self._inside(self._anchor.position)
                or np.linalg.norm(np.asarray(current) - self._anchor.position)
                > self.config.max_restore_translation_m
            ):
                return {**result, "reason": "restore_outside_admitted_domain"}
            result["physical_state_change_possible"] = True
            motion = self._move(self._anchor)
            result.update(motion=motion, execution_status=self._status(motion))
            after = self._snapshot(require_image=False)
            reached = self._reached(motion, after, self._anchor)
            result.update(after=after, success=reached)
            if reached:
                self._pending = False
                self._anchor = None
                result["restore_required"] = False
        except Exception as exc:
            result.update(
                execution_status="execution_error",
                error_type=type(exc).__name__,
                reason="restoration_or_post_motion_observation_failed",
            )
        return result

    def handoff_at_view(self, observation: dict) -> None:
        """Release a reached observation pose to a caller that re-bound its target."""
        if not self._pending or observation.get("success") is not True:
            raise ValueError("handoff requires a reached pending view")
        if self.backend.read_eef_pose_world().to_list() != observation["after"]["eef_pose_world"]:
            raise ValueError("wrist pose changed after observation")
        self._pending = False
        self._anchor = None
