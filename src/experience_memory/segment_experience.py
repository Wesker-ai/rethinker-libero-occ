"""Small evidence-linked stage summaries; terminal labels never label all actions."""

from dataclasses import replace
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class StageEffect(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_step: int = Field(ge=0)
    end_step: int = Field(ge=0)
    phase: str = Field(min_length=1, max_length=100)
    target_description: str = Field(min_length=1, max_length=2000)
    observed_effect: str = Field(min_length=1, max_length=2000)
    evidence_status: Literal["supported", "contradicted", "unknown"]
    evidence_ids: list[str] = Field(min_length=1, max_length=4)
    reuse_hint: str = Field(max_length=2000)
    conditions: list[str] = Field(max_length=3)
    counterexamples: list[str] = Field(max_length=3)
    executor_observed: str = Field(default="unknown", max_length=150)
    continue_with: str = Field(default="unknown", max_length=150)
    replace_only: str = Field(default="", max_length=1000)
    handoff_condition: str = Field(default="", max_length=1000)


class SegmentReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    episode_success: bool
    target_description: str = Field(min_length=1, max_length=2000)
    stages: list[StageEffect] = Field(min_length=1, max_length=5)
    next_attempt: str = Field(max_length=2000)
    uncertainty: str = Field(max_length=2000)


def task_family(scope):
    """Same named task and assets only; explicit cross-initial-state retrieval."""
    return replace(scope, init_index=-1)


def validate_review(value, *, official_success, frame_ids, last_step):
    result = SegmentReview.model_validate(value)
    if result.episode_success != official_success:
        raise ValueError("terminal outcome differs from controller record")
    for stage in result.stages:
        if not 0 <= stage.start_step <= stage.end_step <= last_step:
            raise ValueError("stage interval outside recorded episode")
        if not set(stage.evidence_ids) <= set(frame_ids):
            raise ValueError("stage references an unavailable frame")
    # supported is the model's evidence assessment, not a physical ground-truth label.
    return result.model_dump(mode="json")


def select_history(records, current_init, limit=3):
    """Expose both outcomes if present, then fill; never fabricate missing categories."""
    if limit < 1:
        raise ValueError("positive history limit required")
    ordered = sorted(
        records,
        key=lambda r: (r["telemetry"]["source_init_index"] != current_init, r["source_event_id"]),
    )
    selected = []
    for success in (True, False):
        match = next(
            (r for r in ordered if r["telemetry"]["official_task_success"] is success), None
        )
        if match and len(selected) < limit:
            selected.append(match)
    for r in ordered:
        if len(selected) >= limit:
            break
        if r not in selected:
            selected.append(r)
    return selected
