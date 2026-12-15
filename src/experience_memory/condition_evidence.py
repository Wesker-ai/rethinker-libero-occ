"""Episode-local, append-only evidence with explicit time and invalidation.

This module enforces a declared observation protocol. It does not infer physical
predicates from pixels, verify a caller's sensor claims, or calibrate a VLM.
Sequence numbers order both observations and actions, not just planner rounds.
"""

from __future__ import annotations

from typing import Literal

from experience_memory.transfer_schema import (
    ConditionAssessment,
    ConditionEvidence,
    ConditionKey,
    EvidenceInvalidation,
)


class ConditionEvidenceLedger:
    def __init__(self, episode_id: str, *, regime: Literal["vision", "state", "oracle_diagnostic"]):
        if not episode_id or regime not in ("vision", "state", "oracle_diagnostic"):
            raise ValueError("Explicit episode and observation regime required")
        self._episode_id = episode_id
        self._regime = regime
        self._evidence: dict[str, ConditionEvidence] = {}
        self._invalidations: dict[str, EvidenceInvalidation] = {}

    @property
    def episode_id(self):
        return self._episode_id

    @property
    def regime(self):
        return self._regime

    def add(self, evidence: ConditionEvidence) -> bool:
        evidence = ConditionEvidence.model_validate(evidence.model_dump())
        self._check_episode(evidence.episode_id)
        return self._append(self._evidence, evidence.evidence_id, evidence)

    def invalidate(self, event: EvidenceInvalidation) -> bool:
        event = EvidenceInvalidation.model_validate(event.model_dump())
        self._check_episode(event.episode_id)
        if event.affected_entities == ():
            raise ValueError("Empty invalidation is ambiguous; use None for unknown affected scope")
        return self._append(self._invalidations, event.event_id, event)

    def _check_episode(self, episode_id: str):
        if episode_id != self.episode_id:
            raise ValueError("Cross-episode facts cannot establish current conditions")

    @staticmethod
    def _append(store, key, value) -> bool:
        previous = store.get(key)
        if previous is not None:
            if previous != value:
                raise ValueError("Conflicting rewrite of an immutable evidence ID")
            return False
        store[key] = value
        return True

    def assess(self, key: ConditionKey, *, decision_seq: int) -> ConditionAssessment:
        if type(decision_seq) is not int or decision_seq < 0:
            raise ValueError("decision_seq must be nonnegative")
        usable = []
        for evidence in self._evidence.values():
            if (
                evidence.episode_id != self.episode_id
                or evidence.key != key
                or evidence.verdict == "unknown"
            ):
                continue
            if evidence.source == "hypothesis":
                continue
            if evidence.source == "simulator" and self.regime == "vision":
                continue
            if not evidence.observed_at_seq <= decision_seq <= evidence.valid_through_seq:
                continue
            invalidated = any(
                evidence.observed_at_seq <= event.at_seq <= decision_seq
                and (
                    event.affected_entities is None
                    or bool(set(key.entities) & set(event.affected_entities))
                )
                for event in self._invalidations.values()
            )
            if not invalidated:
                usable.append(evidence)
        verdicts = {item.verdict for item in usable}
        ids = tuple(sorted(item.evidence_id for item in usable))
        if len(verdicts) == 1:
            return ConditionAssessment(
                key=key,
                verdict=usable[0].verdict,
                evidence_ids=ids,
                reason="current_protocol_evidence",
            )
        return ConditionAssessment(
            key=key,
            verdict="unknown",
            evidence_ids=ids,
            reason="conflicting_evidence" if verdicts else "no_current_protocol_evidence",
        )

    def audit_snapshot(self) -> dict:
        """Includes excluded evidence for auditing; never directly inject into prompts."""
        return {
            "episode_id": self.episode_id,
            "regime": self.regime,
            "evidence": [v.model_dump(mode="json") for v in self._evidence.values()],
            "invalidations": [v.model_dump(mode="json") for v in self._invalidations.values()],
        }
