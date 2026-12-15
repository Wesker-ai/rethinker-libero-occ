"""Outcome-first review contracts; intermediate frames cannot adjudicate task state."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EndpointChange(Strict):
    target_description: str = Field(min_length=1, max_length=350)
    correspondence: Literal["identified_both", "partial", "unknown"]
    net_change: Literal["significant", "not_significant", "unknown"]
    scene_changes: str = Field(min_length=1, max_length=600)
    evidence: str = Field(min_length=1, max_length=600)
    limitations: str = Field(min_length=1, max_length=450)


class Region(Strict):
    image_id: str = Field(min_length=1, max_length=100)
    bbox_xyxy: tuple[float, float, float, float]

    @model_validator(mode="after")
    def valid_box(self):
        x0, y0, x1, y1 = self.bbox_xyxy
        if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
            raise ValueError("box must be nonempty and within normalized 0..1000")
        return self


class InterferenceCandidate(Strict):
    appearance: str = Field(min_length=1, max_length=350)
    relation: Literal[
        "visual_occlusion", "near_interaction_area", "possible_contact_risk", "unknown"
    ]
    temporal_evidence: str = Field(min_length=1, max_length=650)
    regions: list[Region] = Field(min_length=2, max_length=4)
    uncertainty: str = Field(min_length=1, max_length=450)


class WristTaskRegion(Strict):
    reference_object: str = Field(min_length=1, max_length=150)
    side: Literal["left", "center", "right", "unknown"]
    image_ids: tuple[str, str]

    def source_refs(self, refs):
        by_id = {ref["image_id"]: ref for ref in refs}
        selected = [by_id.get(image_id) for image_id in self.image_ids]
        if any(ref is None or ref["camera"] != "wrist" for ref in selected):
            raise ValueError("wrist task region requires wrist image references")
        if {ref["time_index"] for ref in selected} != {0, 1}:
            raise ValueError("wrist task region requires both adjacent times")
        return selected


class InterferenceReview(Strict):
    comparison: str = Field(min_length=1, max_length=650)
    candidates: list[InterferenceCandidate] = Field(max_length=2)
    limitations: str = Field(min_length=1, max_length=450)
    wrist_task_region: WristTaskRegion | None = None

    def validate_images(self, refs):
        allowed = {x["image_id"]: x for x in refs}
        if self.wrist_task_region is not None:
            self.wrist_task_region.source_refs(refs)
        for candidate in self.candidates:
            ids = [r.image_id for r in candidate.regions]
            if len(set(ids)) != len(ids) or any(i not in allowed for i in ids):
                raise ValueError("unknown or duplicated image reference")
            # Each proposed object must be localized in BOTH times of one camera.
            tracks = {}
            for i in ids:
                ref = allowed[i]
                tracks.setdefault(ref["camera"], set()).add(ref["time_index"])
            if not any(v == {0, 1} for v in tracks.values()):
                raise ValueError("candidate requires adjacent-time evidence in the same camera")
        return self


def recorded_outcome(success):
    if success is not None and type(success) is not bool:
        raise ValueError("task result must be bool or absent")
    return {
        "success": success,
        "completion": ("completed" if success else "not_completed")
        if success is not None
        else "unknown",
        "source": "benchmark_controller" if success is not None else "no_qualified_success_signal",
        "scope": "original_full_task",
        "priority": 1,
    }


def combine_priority(success, endpoint, windows):
    outcome = recorded_outcome(success)
    compact = []
    for window in windows:
        row = {
            k: window[k] for k in ("window", "status", "source_refs", "annotations") if k in window
        }
        analysis = window.get("analysis")
        if analysis:
            # Free prose can still disobey the model's role (e.g. "carton held").
            # Retain it in the raw audit, not in the Planner's memory payload.
            row["analysis"] = {
                k: analysis[k]
                for k in ("candidates", "limitations", "wrist_task_region")
                if k in analysis
            }
        compact.append(row)
    usable_net = endpoint.get("net_change", "unknown") if endpoint else "unknown"
    if endpoint and endpoint.get("correspondence") == "unknown":
        usable_net = "unknown"
    return {
        "recorded_task_state": outcome,
        "endpoint_comparison": {
            "priority": 2,
            "usable_net_change": usable_net,
            "visual_hypothesis": endpoint,
        },
        "interference_evidence": {"priority": 3, "windows": compact},
        "interpretation": {
            "task_completion": outcome["completion"],
            "target_unseen_without_success": "possible_occlusion_or_unidentified_location; never infer completion",
            "intermediate_frames_scope": "interference_only; no grasp, height, net motion, or task verdict",
            "causal_status": "hypothesis_not_established",
            "success_counterexample": "A candidate in a successful episode is not a universal failure cause.",
        },
        "admission": "advisory_hypotheses_require_current_scene_binding",
    }


def select_review_frames(manifest):
    by_step = {}
    for row in manifest:
        if "settle" in row.get("phase", ""):
            continue
        step = row.get("control_step")
        if type(step) is not int:
            raise ValueError("integer control step required")
        by_step[step] = row
    frames = [by_step[s] for s in sorted(by_step)]
    if len(frames) < 2:
        raise ValueError("two non-settle frames required")
    windows = []
    seen = set()
    if len(frames) >= 4:
        for fraction in (1 / 3, 2 / 3):
            i = max(1, min(len(frames) - 3, round((len(frames) - 1) * fraction)))
            key = (i, i + 1)
            if key not in seen:
                windows.append((frames[i], frames[i + 1]))
                seen.add(key)
    return (frames[0], frames[-1]), windows
