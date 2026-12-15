"""Source-linked task synthesis: derived advice never becomes a new episode."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class TaskLesson(BaseModel):
    model_config = ConfigDict(extra="forbid")
    useful_stage: str = Field(max_length=1000)
    continue_executor: str = Field(max_length=150)
    replace_only: str = Field(max_length=1000)
    applicability: str = Field(max_length=1000)
    support_ids: list[str] = Field(min_length=1, max_length=8)
    counterexample_ids: list[str] = Field(max_length=8)
    evidence_status: Literal["supported", "unknown"]


class TaskSynthesis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lessons: list[TaskLesson] = Field(max_length=4)
    bottleneck: str = Field(max_length=2000)
    uncertainty: str = Field(max_length=2000)


def consolidation_due(count, previous_count=0):
    if count < 3 or count <= previous_count:
        return False
    return previous_count == 0 or count // 5 > previous_count // 5


def route(record):
    """Actual motion dispatch, not a proposed tool or a causal success attribution."""
    t = record["telemetry"]
    if t.get("executor") == "smolvla_native":
        return "vla_only"
    motions = t.get("executor_spans")
    if motions is None:
        return "mixed_or_unknown_legacy"
    tools = {m["executor"] for m in motions}
    if tools == {"vla"}:
        return "vla_only"
    if "vla" in tools:
        return "vla_with_intervention"
    return "without_vla" if tools else "no_motion"


def distribution(records):
    unique = {r["source_event_id"]: r for r in records}
    if len(unique) != len(records):
        raise ValueError("duplicate source episodes")
    counts = {}
    for r in records:
        key = route(r)
        c = counts.setdefault(key, {"episodes": 0, "success": 0, "failure": 0})
        outcome = r["telemetry"]["official_task_success"]
        if type(outcome) is not bool:
            raise ValueError("official boolean required")
        c["episodes"] += 1
        c["success" if outcome else "failure"] += 1
    success = sum(c["success"] for c in counts.values())
    return {
        "episodes": len(records),
        "success": success,
        "failure": len(records) - success,
        "by_actual_route": counts,
        "caveat": "descriptive counts from selected online history, not causal executor success rates",
    }


def validate_synthesis(value, source_ids):
    result = TaskSynthesis.model_validate(value)
    for lesson in result.lessons:
        support, counter = set(lesson.support_ids), set(lesson.counterexample_ids)
        if not (support | counter) <= set(source_ids):
            raise ValueError("unknown source episode citation")
        if support & counter:
            raise ValueError("same episode cannot support and contradict the same lesson")
    return result.model_dump(mode="json")
