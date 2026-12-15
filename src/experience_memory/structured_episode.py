"""Ordered, source-linked candidate episode summaries, not physical truth."""

from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EvidenceNote(StrictModel):
    description: str = Field(min_length=1, max_length=600)
    status: Literal["visual_hypothesis", "controller_record", "unknown"]
    camera: Literal["agentview", "wrist", "both", "none"]
    frame_ids: tuple[str, ...] = Field(max_length=4)
    controller_event_ids: tuple[str, ...] = Field(default=(), max_length=4)

    @model_validator(mode="after")
    def evidence(self):
        if self.status == "visual_hypothesis" and (not self.frame_ids or self.camera == "none"):
            raise ValueError("visual hypothesis requires frame references and camera")
        if self.status == "unknown" and self.frame_ids:
            raise ValueError("unknown cannot cite a frame as evidence of the assertion")
        if self.status == "controller_record" and not self.controller_event_ids:
            raise ValueError("controller record requires controller event references")
        if self.status != "controller_record" and self.controller_event_ids:
            raise ValueError("only controller records may cite controller events")
        return self


class ViewpointHint(StrictModel):
    hypothesis: str = Field(min_length=1, max_length=600)
    camera: Literal["agentview", "wrist", "unknown"]
    direction: Literal["left", "right", "up", "down", "forward", "back", "unknown"]
    coordinate_frame: Literal["image_plane", "camera", "world", "unknown"]
    frame_ids: tuple[str, ...] = Field(max_length=4)
    action_verified: bool = False

    @model_validator(mode="after")
    def safe_direction(self):
        if self.direction != "unknown" and (
            self.camera == "unknown" or self.coordinate_frame == "unknown" or not self.frame_ids
        ):
            raise ValueError("direction needs camera, coordinate frame and evidence")
        if self.action_verified:
            raise ValueError("visual frame summaries cannot certify an executable motion")
        return self


class EpisodeSummary(StrictModel):
    episode_id: str = Field(min_length=1, max_length=200)
    target_description: EvidenceNote
    trajectory: tuple[EvidenceNote, ...] = Field(max_length=5)
    task_success: StrictBool
    outcome_source: Literal["recorded_benchmark"]
    vla_steps: int = Field(ge=0, le=100000)
    interference_observation: EvidenceNote
    interference_hypothesis: str = Field(min_length=1, max_length=600)
    viewpoint_hints: tuple[ViewpointHint, ...] = Field(max_length=2)
    limitations: tuple[str, ...] = Field(min_length=1, max_length=4)

    def validate_provenance(
        self, *, episode_id, task_success, vla_steps, allowed_frame_ids, allowed_controller_ids=()
    ):
        if (
            self.episode_id != episode_id
            or self.task_success is not task_success
            or self.vla_steps != vla_steps
        ):
            raise ValueError("source episode or official outcome differs from recorded result")
        allowed = set(allowed_frame_ids)
        if any(not isinstance(x, str) or not x for x in allowed):
            raise ValueError("invalid frame manifest")
        notes = [
            self.target_description,
            *self.trajectory,
            self.interference_observation,
            *self.viewpoint_hints,
        ]
        for note in notes:
            if not set(note.frame_ids) <= allowed:
                raise ValueError("frame reference is unavailable or from another episode")
            if getattr(note, "status", None) == "controller_record" and not set(
                note.controller_event_ids
            ) <= set(allowed_controller_ids):
                raise ValueError("controller evidence reference is unavailable")
        order = {frame: i for i, frame in enumerate(allowed_frame_ids)}
        last = -1
        for note in self.trajectory:
            indexes = [order[x] for x in note.frame_ids]
            if indexes and (indexes != sorted(indexes) or indexes[0] < last):
                raise ValueError("trajectory frame references are not chronological")
            if indexes:
                last = indexes[0]
        return self


def extract_episode_context(history, cards):
    """Attach only structured source records actually referenced by each card.

    Frame identity and stated benchmark outcome are structural checks, not a
    visual/causal verifier. Do not let the text-only Thinker manufacture frames.
    """
    import json

    records = {}
    marker = "Canonical structured episode: "
    for packet in history:
        for source in packet.get("source_records", []):
            text = source.get("source_text", "")
            if not isinstance(text, str) or marker not in text:
                continue
            try:
                data = json.loads(text.split(marker, 1)[1])
                # Generated visual summaries can contradict the images even
                # when every reference is structurally valid. Admit only an
                # explicitly reviewed diagnostic record, not a raw candidate.
                if data.get("admission") != "reviewed_for_advisory":
                    continue
                ep = EpisodeSummary.model_validate(data["episode"])
                ep.validate_provenance(
                    episode_id=source["event_id"],
                    task_success=data["recorded_task_success"],
                    vla_steps=data["recorded_vla_steps"],
                    allowed_frame_ids=data["manifest_frame_ids"],
                    allowed_controller_ids=data.get("controller_event_ids", []),
                )
                records[source["event_id"]] = {
                    "source_event_id": source["event_id"],
                    "visual_claims_status": "reviewed_diagnostic_still_hypotheses",
                    "review_provenance": data.get("review_provenance", "unknown"),
                    "frame_provenance": data.get("frame_provenance", []),
                    "episode": ep.model_dump(mode="json"),
                }
            except (ValueError, TypeError, KeyError):
                continue
    for card in cards:
        items = [records[eid] for eid in card.get("source_event_ids", []) if eid in records]
        if items:
            card["episode_context"] = items[:2]
    return cards
