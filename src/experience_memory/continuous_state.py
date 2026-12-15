"""Episode-local observation/action history for continuous, non-reset rollouts.

This is bookkeeping, not a perception or belief-estimation algorithm. Detection
reports are not 3D localization, skill authorization, or verified physical
predicates. Missing detections never establish absence. No simulator state,
images, free-form environment metadata, or inferred failure causes are copied.
ConditionEvidenceLedger remains the separate API for explicit condition evidence;
this module deliberately does not manufacture that evidence from label reports.
"""

from __future__ import annotations

from copy import deepcopy
from enum import Enum
import json
import math
from typing import Any, Literal


ObservationRegime = Literal["vision", "state", "oracle_diagnostic"]


def _index(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _known_bool(value: Any) -> bool | None:
    return value if type(value) is bool else None


def _text(value: Any) -> str | None:
    if isinstance(value, Enum):
        value = value.value
    return value if isinstance(value, str) and value else None


def _finite_number(value: Any) -> float | None:
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


class ContinuousEpisodeState:
    """Append-only, allowlisted audit history plus bounded planning context.

    Call ``observe(initial_obs, 0)`` once, then ``record_action(...)`` after
    execution and *before* registering the resulting observation. Rejected plans
    are not executed actions. All physical/unknown missions invalidate prior
    reports for current use, including when primitive_success is False/unknown.
    REOBSERVE/STOP are the only declared non-manipulation missions; even then a
    new observation replaces the current detection set. No historical report is
    automatically promoted to a current fact when the target disappears.

    Provenance checks classify declared producers, not sensor accuracy. The
    caller's observation protocol still owns admission/rejection. Explicit vision
    mode suppresses privileged label reports from planning context, retaining
    them in audit only. Without a declared regime they remain visibly labelled
    privileged, never relabelled as vision.
    """

    def __init__(
        self,
        episode_id: str,
        *,
        observation_regime: ObservationRegime | None = None,
        max_context_chars: int = 6000,
        max_recent_events: int = 6,
    ):
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be nonempty")
        if observation_regime not in (None, "vision", "state", "oracle_diagnostic"):
            raise ValueError("Unknown observation_regime")
        if type(max_context_chars) is not int or max_context_chars < 1200:
            raise ValueError("max_context_chars must be at least 1200")
        if type(max_recent_events) is not int or max_recent_events < 1:
            raise ValueError("max_recent_events must be positive")
        self.episode_id = episode_id
        self.observation_regime = observation_regime
        self.max_context_chars = max_context_chars
        self.max_recent_events = max_recent_events
        self._observations: list[dict[str, Any]] = []
        self._actions: list[dict[str, Any]] = []
        self._hypotheses: list[dict[str, Any]] = []
        self._invalidations: list[dict[str, Any]] = []
        self._events: list[dict[str, Any]] = []
        self._pending_after_index: int | None = None
        self._current_invalidated = False

    def _provenance(self, observation: dict[str, Any]) -> dict[str, Any]:
        raw = observation.get("observation_metadata")
        data = raw if isinstance(raw, dict) else {}

        def source(key: str, accepted: set[str]) -> str | None:
            part = data.get(key)
            value = part.get("source") if isinstance(part, dict) else None
            if value is None:
                return None
            return value if isinstance(value, str) and value in accepted else "unrecognized"

        detector = source("detector", {"image_model", "oracle_labels"})
        localizer = source("localizer", {"simulator_actor_pose", "rgbd_estimate", "observed_pose"})
        backend = data.get("backend_read")
        valid_image = _known_bool(backend.get("valid")) if isinstance(backend, dict) else None
        privileged = detector == "oracle_labels" or localizer == "simulator_actor_pose"
        complete = (
            detector in {"image_model", "oracle_labels"}
            and localizer in {"simulator_actor_pose", "rgbd_estimate", "observed_pose"}
            and valid_image is True
        )
        excluded = self.observation_regime == "vision" and privileged
        return {
            "detector_source": detector,
            "localizer_source": localizer,
            "valid_image": valid_image,
            "privileged_inputs": privileged,
            "protocol_status": (
                "excluded_privileged_input"
                if excluded
                else "compatible_declared_sources"
                if complete
                else "unverified_input"
            ),
            "physical_evidence_verified": False,
        }

    def observe(self, observation: dict[str, Any], observation_index: int) -> None:
        """Append a report without treating non-detection as negative evidence."""
        index = _index(observation_index, "observation_index")
        if not isinstance(observation, dict):
            raise ValueError("observation must be a dict")
        expected = self._pending_after_index
        if expected is None:
            expected = (
                0 if not self._observations else self._observations[-1]["observation_index"] + 1
            )
        if index != expected:
            raise ValueError(f"Expected observation_index {expected}, got {index}")
        detections = []
        raw_detections = observation.get("detections", [])
        if not isinstance(raw_detections, (list, tuple)):
            raw_detections = []
        for item in raw_detections:
            if hasattr(item, "model_dump"):
                item = item.model_dump()
            if not isinstance(item, dict) or not _text(item.get("label")):
                continue
            box = item.get("bbox")
            bbox = (
                [_finite_number(v) for v in box]
                if isinstance(box, (list, tuple)) and len(box) == 4
                else None
            )
            if bbox is not None and any(v is None for v in bbox):
                bbox = None
            detections.append(
                {
                    "label": item["label"],
                    "bbox": bbox,
                    "confidence": _finite_number(item.get("confidence")),
                }
            )
        raw_meta = observation.get("observation_metadata")
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        raw_backend = meta.get("backend_read")
        backend = raw_backend if isinstance(raw_backend, dict) else {}
        raw_acquisition = meta.get("acquisition")
        acquisition = raw_acquisition if isinstance(raw_acquisition, dict) else {}
        view_audit: dict[str, Any] = {"new_evidence_verified": False}
        for key, value in (
            ("camera", meta.get("camera")),
            ("requested_camera", acquisition.get("requested_camera")),
            ("acquisition_mode", backend.get("acquisition_mode")),
        ):
            if isinstance(value, str) and value and len(value) <= 128:
                view_audit[key] = value
        digest = meta.get("image_sha256")
        if (
            isinstance(digest, str)
            and len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest)
        ):
            view_audit["image_sha256"] = digest
        for key in ("same_pixels_as_previous_observation", "same_camera_as_previous_observation"):
            value = _known_bool(meta.get(key))
            if value is not None:
                view_audit[key] = value
        sim_time = _finite_number(backend.get("sim_time"))
        if sim_time is not None:
            view_audit["sim_time"] = sim_time
        report = {
            "observation_index": index,
            "detections": detections,
            "provenance": self._provenance(observation),
            "view_audit": view_audit,
            "non_detection_means_absence": False,
        }
        self._observations.append(report)
        self._events.append({"kind": "observation", "observation_index": index})
        self._pending_after_index = None
        self._current_invalidated = False

    def record_action(
        self,
        action: Any,
        info: dict[str, Any],
        step_index: int,
        before_index: int,
        after_index: int,
        *,
        disposition: Literal["executed", "attempt_error"] = "executed",
    ) -> None:
        """Record an executed attempt; outcome booleans remain separate/unknown.

        ``info`` is allowlisted. Reported targets do not bound physical effects:
        contact, dragging, support changes and failed moves may affect others.
        A future qualified effect estimator may introduce scoped invalidation;
        this foundation invalidates all old reports for physical/unknown actions.
        """
        step = _index(step_index, "step_index")
        before = _index(before_index, "before_index")
        after = _index(after_index, "after_index")
        if not self._observations or before != self._observations[-1]["observation_index"]:
            raise ValueError("before_index must refer to the latest observation")
        if self._pending_after_index is not None:
            raise ValueError("Register the previous action's observation first")
        if disposition not in {"executed", "attempt_error"}:
            raise ValueError("Unknown action disposition")
        if disposition == "attempt_error" and after != before:
            raise ValueError("An attempt error cannot claim a returned observation")
        if disposition == "executed" and after != before + 1:
            raise ValueError("after_index must immediately follow before_index")
        if self._actions and step <= self._actions[-1]["step_index"]:
            raise ValueError("Action step_index must increase")
        if hasattr(action, "model_dump"):
            action = action.model_dump(mode="json")
        data = action if isinstance(action, dict) else {}
        values = info if isinstance(info, dict) else {}
        mission = _text(data.get("mission")) or "UNKNOWN"
        changes_scene = disposition == "attempt_error" or mission not in {"REOBSERVE", "STOP"}
        entry = {
            "step_index": step,
            "before_index": before,
            "after_index": after,
            "disposition": disposition,
            "observation_returned": disposition == "executed",
            "action": {
                "mission": mission,
                "target": _text(data.get("target")),
                "place_target": _text(data.get("place_target")),
                "observation_camera": _text(data.get("observation_camera")),
            },
            "primitive_success": _known_bool(values.get("primitive_success"))
            if disposition == "executed"
            else None,
            "task_success": _known_bool(values.get("success"))
            if disposition == "executed"
            else None,
            "carried": _known_bool(values.get("carried")) if disposition == "executed" else None,
            "scene_change_possible": changes_scene,
            "affected_scope": "unknown" if changes_scene else "no_manipulation_declared",
            "causal_failure_attribution": None,
        }
        self._actions.append(entry)
        self._events.append({"kind": "action", "action_index": len(self._actions) - 1})
        self._pending_after_index = before + 1
        if changes_scene:
            self._current_invalidated = True
            self._invalidations.append(
                {
                    "step_index": step,
                    "through_observation_index": before,
                    "affected_entities": None,
                    "reason": "action_attempt_unknown_physical_effects",
                }
            )

    def record_hypothesis(
        self,
        text: str,
        *,
        step_index: int,
        source: Literal["model_hypothesis", "historical_candidate"] = "model_hypothesis",
    ) -> None:
        """Save a planning candidate; it cannot authorize a manipulation."""
        step = _index(step_index, "step_index")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Hypothesis text must be nonempty")
        if source not in {"model_hypothesis", "historical_candidate"}:
            raise ValueError("Hypothesis source must remain explicitly unverified")
        self._hypotheses.append(
            {"step_index": step, "text": text, "source": source, "verified": False}
        )

    def current_detection_labels(self) -> tuple[str, ...]:
        """Latest *reported* labels, not proof of actionable localization."""
        if not self._observations or self._current_invalidated:
            return ()
        latest = self._observations[-1]
        if latest["provenance"]["protocol_status"] == "excluded_privileged_input":
            return ()
        return tuple(dict.fromkeys(item["label"] for item in latest["detections"]))

    def snapshot(self) -> dict[str, Any]:
        """Full detached audit; excluded sources must not be injected wholesale."""
        return deepcopy(
            {
                "schema_version": "continuous_episode_state/v1",
                "episode_id": self.episode_id,
                "observation_regime": self.observation_regime,
                "observations": self._observations,
                "actions": self._actions,
                "hypotheses": self._hypotheses,
                "invalidations": self._invalidations,
                "events": self._events,
                "awaiting_observation_index": self._pending_after_index,
                "current_report_invalidated": self._current_invalidated,
                "current_reported_labels": list(self.current_detection_labels()),
                "absence_established": False,
            }
        )

    def context_text(self) -> str:
        """Return bounded JSON, preserving epistemic limits even when truncated."""
        latest = self._observations[-1] if self._observations else None
        recent = []
        for event in self._events[-self.max_recent_events :]:
            if event["kind"] == "action":
                recent.append(
                    {"kind": "action_attempt", **deepcopy(self._actions[event["action_index"]])}
                )
            else:
                report = self._observations[event["observation_index"]]
                excluded = report["provenance"]["protocol_status"] == "excluded_privileged_input"
                recent.append(
                    {
                        "kind": "historical_detection_report",
                        "observation_index": report["observation_index"],
                        "reported_labels": []
                        if excluded
                        else [d["label"] for d in report["detections"]],
                        "provenance": report["provenance"],
                        "superseded_by_newer_observation": report is not latest,
                        "invalidated_for_current_use": any(
                            report["observation_index"] <= invalidation["through_observation_index"]
                            for invalidation in self._invalidations
                        ),
                    }
                )
        context = {
            "kind": "episode_working_state",
            "limits": (
                "Detection reports are not verified 3D localization or action authorization. "
                "Historical reports and hypotheses need current checks. Non-detection does not "
                "establish absence; no search coverage is verified here. Failed physical actions "
                "may change the scene. All original events remain in the audit snapshot."
            ),
            "declared_observation_regime": self.observation_regime,
            "latest_observation_index": latest["observation_index"] if latest else None,
            "latest_provenance": latest["provenance"] if latest else None,
            "latest_view_audit": deepcopy(latest["view_audit"]) if latest else {},
            "awaiting_observation_index": self._pending_after_index,
            "current_report_invalidated": self._current_invalidated,
            "current_reported_labels": list(self.current_detection_labels()),
            "recent_history": recent,
            "unverified_hypotheses": deepcopy(self._hypotheses[-self.max_recent_events :]),
            "context_items_omitted": max(0, len(self._events) - len(recent))
            + max(0, len(self._hypotheses) - self.max_recent_events),
        }
        while True:
            rendered = json.dumps(
                context, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
            if len(rendered) <= self.max_context_chars:
                return rendered
            for key in ("recent_history", "unverified_hypotheses", "current_reported_labels"):
                if context[key]:
                    context[key].pop(0)
                    context["context_items_omitted"] += 1
                    break
            else:  # Fixed metadata is bounded; keep the hard guarantee explicit.
                # Optional view detail remains in the full audit even when a
                # small planner budget cannot fit it. Never remove the limits
                # or turn repetition into physical evidence.
                removable = [
                    key for key in context["latest_view_audit"] if key != "new_evidence_verified"
                ]
                if removable:
                    del context["latest_view_audit"][removable[-1]]
                    context["context_items_omitted"] += 1
                else:
                    raise RuntimeError("Context budget cannot fit required provenance and limits")
