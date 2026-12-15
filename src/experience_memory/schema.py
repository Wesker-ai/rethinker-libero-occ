"""Canonical historical evidence; derived HMS memories are not physical truth."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ExperienceRecord(BaseModel):
    """A completed skill attempt or an explicitly labelled episode summary.

    Hidden simulator state belongs in the separate audit record, never here.
    A full-task failure does not imply that the preceding primitive failed.
    This schema records evidence; it does not infer causality or validity.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["verified_memory.experience/v1"] = "verified_memory.experience/v1"
    event_id: str = Field(min_length=1)
    granularity: Literal["skill_attempt", "episode_summary"]
    observed_at: datetime
    task_goal: str = Field(min_length=1)
    executor_version: str = Field(min_length=1)
    observation_regime: Literal["vision", "state", "oracle_diagnostic"]
    observation_provenance_status: Literal["legacy_unverified", "producer_audited"] = (
        "legacy_unverified"
    )
    task_split: Literal["train", "dev", "test", "diagnostic"]
    fixture_id: str | None = Field(default=None, min_length=1)
    executed_actions: tuple[str, ...] = ()
    disposition: Literal["executed", "rejected", "stopped", "error"]
    primitive_success: bool | None = None
    task_success: bool | None = None
    carried: bool | None = None
    termination_reason: str = Field(min_length=1)
    failure_stage: str | None = None
    infrastructure_error: bool = False
    evidence_refs: tuple[str, ...] = Field(min_length=1)

    @field_validator("observed_at")
    @classmethod
    def aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("observed_at must include a timezone")
        return value

    @property
    def can_retain_as_experience(self) -> bool:
        # Errors remain in the audit journal, without becoming strategy evidence.
        return (
            self.disposition == "executed"
            and bool(self.executed_actions)
            and not self.infrastructure_error
        )

    @property
    def document_id(self) -> str:
        return "vm-event-" + hashlib.sha256(self.event_id.encode()).hexdigest()

    def memory_content(self) -> str:
        """Deliberate allowlist: no task ID, seed, state hash, pose or source path.

        Provenance IDs are attached as metadata separately; the context is an
        observation record rather than an instruction to repeat an action.
        """
        data = {
            "record_kind": "historical_execution_evidence_not_a_general_rule",
            "granularity": self.granularity,
            "observation_regime": self.observation_regime,
            "observation_provenance_status": self.observation_provenance_status,
            "task_goal": self.task_goal,
            "executor_version": self.executor_version,
            "executed_actions": list(self.executed_actions),
            "primitive_success": self.primitive_success,
            "task_success": self.task_success,
            "carried": self.carried,
            "termination_reason": self.termination_reason,
            "failure_stage": self.failure_stage,
            "unknown_preconditions": True,
        }
        return json.dumps(data, sort_keys=True, ensure_ascii=False)

    def retain_arguments(self) -> dict:
        if not self.can_retain_as_experience:
            raise ValueError("No executed, non-infrastructure experience to retain")
        if self.task_split == "test":
            raise ValueError("Test events cannot populate the frozen training memory")
        if self.observation_regime == "oracle_diagnostic" and self.task_split != "diagnostic":
            raise ValueError("Oracle diagnostic evidence requires the diagnostic split")
        if self.task_split == "diagnostic" and not self.fixture_id:
            raise ValueError("Diagnostic evidence requires a fixture_id")
        return {
            "document_id": self.document_id,
            "content": self.memory_content(),
            "timestamp": self.observed_at.isoformat(),
            "metadata": {
                "event_id": self.event_id,
                "schema_version": self.schema_version,
                "content_sha256": hashlib.sha256(self.memory_content().encode()).hexdigest(),
                "task_split": self.task_split,
                "observation_regime": self.observation_regime,
                "observation_provenance_status": self.observation_provenance_status,
                "evidence_refs": json.dumps(self.evidence_refs),
                **({"fixture_id": self.fixture_id} if self.fixture_id else {}),
            },
        }


def append_event(path: Path, event: ExperienceRecord) -> bool:
    """Idempotent, single-writer JSONL journal; conflicting rewrites fail.

    The caller serializes writes. This is an experiment journal, not a
    concurrent database. Returns False for an identical event already present.
    """
    canonical = event.model_dump(mode="json")
    if path.exists():
        for line in path.read_text().splitlines():
            previous = json.loads(line)
            if previous["event_id"] == event.event_id:
                # Normalize additive defaults on legacy v1 records without
                # rewriting their original bytes or upgrading provenance.
                if ExperienceRecord.model_validate(previous).model_dump(mode="json") != canonical:
                    raise ValueError("Conflicting content for existing event_id")
                return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(canonical, sort_keys=True, ensure_ascii=False) + "\n")
    return True
