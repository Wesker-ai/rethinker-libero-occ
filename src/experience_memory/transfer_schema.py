"""Contracts for condition-based reuse; historical success is not current evidence."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Verdict = Literal["supported", "contradicted", "unknown"]
EvidenceSource = Literal["rgb", "rgbd", "proprioception", "tactile", "simulator", "hypothesis"]
Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class FrozenRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ConditionKey(FrozenRecord):
    """A bound predicate; motion conditions must name the actual skill version."""

    predicate: Identifier
    entities: tuple[Identifier, ...] = Field(min_length=1)
    skill_version: Identifier


class ConditionTemplate(FrozenRecord):
    predicate: Identifier
    roles: tuple[Identifier, ...] = Field(min_length=1)

    def bind(self, bindings: dict[str, str], skill_version: str) -> ConditionKey:
        return ConditionKey(
            predicate=self.predicate,
            entities=tuple(bindings[role] for role in self.roles),
            skill_version=skill_version,
        )


class TransferContract(FrozenRecord):
    experience_id: Identifier
    revision: Identifier
    source_event_ids: tuple[Identifier, ...] = Field(min_length=1)
    required_roles: tuple[Identifier, ...] = Field(min_length=1)
    executor_version: Identifier
    # A constraint is expressed positively, e.g. removal_preserves_support.
    conditions: tuple[ConditionTemplate, ...] = Field(min_length=1)
    counterexample_ids: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def check_roles(self):
        if len(set(self.required_roles)) != len(self.required_roles):
            raise ValueError("Contract roles must be unique")
        if any(not r.strip() for r in self.required_roles):
            raise ValueError("Contract roles must be nonempty")
        if any(role not in self.required_roles for c in self.conditions for role in c.roles):
            raise ValueError("Condition references an undeclared role")
        if len(set(self.conditions)) != len(self.conditions):
            raise ValueError("Contract conditions must be unique")
        return self


class ConditionEvidence(FrozenRecord):
    evidence_id: Identifier
    episode_id: Identifier
    key: ConditionKey
    verdict: Verdict
    source: EvidenceSource
    observation_refs: tuple[Identifier, ...] = Field(min_length=1)
    verifier_version: Identifier
    observed_at_seq: int = Field(ge=0)
    valid_through_seq: int = Field(ge=0)

    @model_validator(mode="after")
    def check_interval(self):
        if self.valid_through_seq < self.observed_at_seq:
            raise ValueError("Evidence validity cannot precede observation")
        return self


class EvidenceInvalidation(FrozenRecord):
    event_id: Identifier
    episode_id: Identifier
    at_seq: int = Field(ge=0)
    # None means the affected region is unknown: invalidate every condition.
    affected_entities: tuple[Identifier, ...] | None = None
    reason: Identifier


class ConditionAssessment(FrozenRecord):
    key: ConditionKey
    verdict: Verdict
    evidence_ids: tuple[str, ...] = ()
    reason: str


class TransferDecision(FrozenRecord):
    experience_id: str
    contract_revision: str
    status: Literal["accept", "reject", "needs_evidence"]
    reason: str
    conditions: tuple[ConditionAssessment, ...] = ()
    unknown_conditions: tuple[ConditionKey, ...] = ()
    # Audit-only: this is not a recommendation to pay for all unknowns.
    counterexample_ids: tuple[str, ...] = ()
