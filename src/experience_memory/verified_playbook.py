"""Bounded, evidence-linked prompt patches; no learned scorer or physical verifier.

Trusted ingestion registers source logs and already assessed ConditionEvidence.
An editing agent may only cite their IDs. These checks establish provenance and
structural consistency, NOT the correctness of a sensor claim, causal attribution,
or the efficacy of a procedure. All live use still needs the current-state gate.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal, Mapping

from pydantic import Field, model_validator

from experience_memory.transfer_schema import (
    ConditionEvidence,
    ConditionTemplate,
    FrozenRecord,
    Identifier,
    TransferContract,
)


def _json_copy(value):
    """Detach input dictionaries and normalize nested frozen schema records."""
    return json.loads(
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda obj: obj.model_dump(mode="json"),
        )
    )


class SourceEvent(FrozenRecord):
    event_id: Identifier
    episode_id: Identifier
    source_group_id: Identifier
    payload_json: str
    observation_regime: Literal["vision", "state", "oracle_diagnostic"]
    # Trusted adapters set this only for their qualified evidence fields. A
    # correctly parsed LLM response or a successful command is not sufficient.
    producer_audited: bool = False
    evidence: tuple[ConditionEvidence, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_source(self):
        json.loads(self.payload_json)
        if any(item.episode_id != self.episode_id for item in self.evidence):
            raise ValueError("Source evidence belongs to another episode")
        if len({item.evidence_id for item in self.evidence}) != len(self.evidence):
            raise ValueError("Duplicate evidence IDs in source event")
        return self

    @property
    def content_sha256(self) -> str:
        return hashlib.sha256(self.payload_json.encode("utf-8")).hexdigest()


def make_source(*, event_payload: Mapping, **metadata) -> SourceEvent:
    """Capture the supplied raw log; the caller, not an LLM patch, owns ingestion."""
    return SourceEvent(
        payload_json=json.dumps(
            dict(event_payload), sort_keys=True, ensure_ascii=False, allow_nan=False
        ),
        **metadata,
    )


class EvidenceCitation(FrozenRecord):
    event_id: Identifier
    evidence_id: Identifier
    use: Literal["support", "counterexample", "unknown"]


class PromptRule(FrozenRecord):
    contract: TransferContract
    parent_revision: Identifier | None = None
    # Exact scope tags. Restriction can remove tags; this module does not infer
    # semantic subset relations between arbitrary natural-language scopes.
    scope: tuple[Identifier, ...] = Field(min_length=1)
    status: Literal["candidate", "provisional", "suspended"] = "candidate"
    question: Identifier
    procedure: tuple[Identifier, ...] = Field(min_length=1)
    on_inconclusive: Identifier
    stop_conditions: tuple[Identifier, ...] = Field(min_length=1)
    limitations: tuple[Identifier, ...] = Field(min_length=1)
    citations: tuple[EvidenceCitation, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_references(self):
        if len(set(self.citations)) != len(self.citations):
            raise ValueError("Duplicate citation")
        if set(self.contract.source_event_ids) != {c.event_id for c in self.citations}:
            raise ValueError("Contract source_event_ids must match cited events")
        if set(self.contract.counterexample_ids) != {
            c.evidence_id for c in self.citations if c.use == "counterexample"
        }:
            raise ValueError("Contract counterexample_ids must match counterexample citations")
        if self.status == "provisional" and not any(c.use == "support" for c in self.citations):
            raise ValueError("Provisional rule requires supported source evidence")
        return self


class PlaybookPatch(FrozenRecord):
    operation: Literal["add", "restrict", "suspend"]
    expected_revision: Identifier | None = None
    rationale: Identifier
    rule: PromptRule


class PromptDelta(FrozenRecord):
    """Small editor response; unchanged fields are inherited by deterministic code."""

    operation: Literal["restrict", "suspend"]
    rule_id: Identifier
    expected_revision: Identifier
    revision: Identifier
    rationale: Identifier
    citations: tuple[EvidenceCitation, ...] = Field(min_length=1)
    add_conditions: tuple[ConditionTemplate, ...] = ()
    add_limitations: tuple[Identifier, ...] = ()
    add_stop_conditions: tuple[Identifier, ...] = ()
    scope: tuple[Identifier, ...] | None = Field(default=None, min_length=1)


class CompiledContext(FrozenRecord):
    text: str
    included: tuple[tuple[str, str], ...]
    omitted: tuple[tuple[str, str], ...]
    char_count: int


class VerifiedPlaybook:
    """Single-writer in-memory store with immutable history and JSON audit.

    ``sources`` must come from trusted log adapters. Never construct them from an
    editor response. Source groups identify correlated evidence; their size is
    not treated as independent success counts. No method promotes to validated.
    """

    def __init__(self, *, sources=(), write_enabled: bool = True):
        self._sources: dict[str, SourceEvent] = {}
        self._evidence: dict[str, tuple[SourceEvent, ConditionEvidence]] = {}
        self._latest: dict[str, PromptRule] = {}
        self._history: dict[tuple[str, str], PromptRule] = {}
        self._audit: list[dict] = []
        self._write_enabled = bool(write_enabled)
        for source in sources:
            self._register_source(source)

    @property
    def write_enabled(self) -> bool:
        return self._write_enabled

    def freeze(self):
        """Disable future persistent changes while retaining read/audit access."""
        self._write_enabled = False

    def register_source(self, source: SourceEvent) -> bool:
        if not self.write_enabled:
            raise ValueError("Playbook writes are frozen")
        return self._register_source(source)

    def _register_source(self, source: SourceEvent) -> bool:
        source = SourceEvent.model_validate(source.model_dump())
        previous = self._sources.get(source.event_id)
        if previous is not None:
            if previous != source:
                raise ValueError("Conflicting rewrite of immutable source event")
            return False
        if any(e.evidence_id in self._evidence for e in source.evidence):
            raise ValueError("Evidence ID already belongs to a source event")
        self._sources[source.event_id] = source
        for evidence in source.evidence:
            self._evidence[evidence.evidence_id] = (source, evidence)
        return True

    def get(self, rule_id: str, revision: str | None = None) -> PromptRule:
        return self._latest[rule_id] if revision is None else self._history[(rule_id, revision)]

    def apply_delta(self, delta: PromptDelta | dict) -> PromptRule:
        """Translate a typed local delta without repairing any model output."""
        raw = _json_copy(delta)
        try:
            if not self.write_enabled:
                raise ValueError("Playbook writes are frozen")
            delta = PromptDelta.model_validate(raw)
            previous = self.get(delta.rule_id)
        except (ValueError, KeyError) as exc:
            self._audit.append({"outcome": "rejected", "reason": str(exc), "delta": raw})
            raise
        citations = tuple(dict.fromkeys(previous.citations + delta.citations))
        contract = previous.contract.model_dump() | {
            "revision": delta.revision,
            "conditions": tuple(dict.fromkeys(previous.contract.conditions + delta.add_conditions)),
            "source_event_ids": tuple(dict.fromkeys(c.event_id for c in citations)),
            "counterexample_ids": tuple(
                dict.fromkeys(c.evidence_id for c in citations if c.use == "counterexample")
            ),
        }
        rule = previous.model_dump() | {
            "contract": contract,
            "parent_revision": delta.expected_revision,
            "scope": previous.scope if delta.scope is None else delta.scope,
            "status": "suspended" if delta.operation == "suspend" else previous.status,
            "citations": citations,
            "limitations": tuple(dict.fromkeys(previous.limitations + delta.add_limitations)),
            "stop_conditions": tuple(
                dict.fromkeys(previous.stop_conditions + delta.add_stop_conditions)
            ),
        }
        return self.apply(
            {
                "operation": delta.operation,
                "expected_revision": delta.expected_revision,
                "rationale": delta.rationale,
                "rule": rule,
            }
        )

    def apply(self, patch: PlaybookPatch | dict) -> PromptRule:
        """Validate a local change atomically; rejected proposals remain auditable."""
        raw = _json_copy(patch)
        try:
            if not self.write_enabled:
                raise ValueError("Playbook writes are frozen")
            patch = PlaybookPatch.model_validate(raw)
            rule = patch.rule
            rule_id, revision = rule.contract.experience_id, rule.contract.revision
            if (rule_id, revision) in self._history:
                raise ValueError("Revision already exists")
            previous = self._latest.get(rule_id)
            if patch.operation == "add":
                if previous or patch.expected_revision or rule.parent_revision:
                    raise ValueError("Add requires a new rule without a parent revision")
                if rule.status == "suspended":
                    raise ValueError("Cannot add an already suspended rule")
            else:
                if previous is None:
                    raise ValueError("Cannot revise a missing rule")
                if (
                    patch.expected_revision != previous.contract.revision
                    or rule.parent_revision != previous.contract.revision
                ):
                    raise ValueError("Stale or missing parent revision")
                self._check_restriction(previous, rule, patch.operation)
            self._check_citations(rule)
        except (ValueError, TypeError) as exc:
            self._audit.append({"outcome": "rejected", "reason": str(exc), "patch": raw})
            raise
        self._history[(rule_id, revision)] = rule
        self._latest[rule_id] = rule
        self._audit.append({"outcome": "applied", "patch": patch.model_dump(mode="json")})
        return rule

    @staticmethod
    def _check_restriction(previous: PromptRule, rule: PromptRule, operation: str):
        if previous.status == "suspended":
            raise ValueError("Suspended rule cannot be silently reactivated")
        if rule.status != ("suspended" if operation == "suspend" else previous.status):
            raise ValueError("Restriction cannot promote status")
        for field in ("question", "procedure", "on_inconclusive"):
            if getattr(rule, field) != getattr(previous, field):
                raise ValueError(f"Local patch cannot rewrite {field}")
        if (
            rule.contract.required_roles != previous.contract.required_roles
            or rule.contract.executor_version != previous.contract.executor_version
        ):
            raise ValueError("Local patch cannot change roles or executor")
        # 适用场景可以减少，已有约束和反例必须保留，所以这两处的子集方向相反。
        if not set(rule.scope) <= set(previous.scope):
            raise ValueError("Restriction cannot broaden scope")
        for old, new, label in (
            (previous.contract.conditions, rule.contract.conditions, "conditions"),
            (
                previous.contract.counterexample_ids,
                rule.contract.counterexample_ids,
                "counterexamples",
            ),
            (previous.citations, rule.citations, "citations"),
            (previous.limitations, rule.limitations, "limitations"),
            (previous.stop_conditions, rule.stop_conditions, "stop conditions"),
        ):
            if not set(old) <= set(new):
                raise ValueError(f"Local patch must inherit all {label}")
        if set(rule.citations) == set(previous.citations):
            raise ValueError("Revision requires new source evidence")

    def _check_citations(self, rule: PromptRule):
        expected = {"support": "supported", "counterexample": "contradicted", "unknown": "unknown"}
        for citation in rule.citations:
            pair = self._evidence.get(citation.evidence_id)
            if pair is None or pair[0].event_id != citation.event_id:
                raise ValueError("Missing or mismatched source evidence")
            source, evidence = pair
            if evidence.verdict != expected[citation.use]:
                raise ValueError(
                    "Citation use does not match evidence verdict; unknown is not a counterexample"
                )
            if citation.use != "unknown":
                if (
                    not source.producer_audited
                    or evidence.source == "hypothesis"
                    or source.observation_regime == "oracle_diagnostic"
                    or (source.observation_regime == "vision" and evidence.source == "simulator")
                ):
                    raise ValueError(
                        "Unqualified or privileged evidence cannot support reusable rules"
                    )
            if evidence.key.skill_version != rule.contract.executor_version:
                raise ValueError("Evidence executor version differs from rule")

    def compile_context(self, rule_ids, *, max_chars: int = 4000) -> CompiledContext:
        """Pack whole cards; never truncate conditions, exceptions, or citations.

        These are historical candidates, not current applicability decisions.
        Suspended cards contain their limits but no actionable procedure.
        """
        if type(max_chars) is not int or max_chars < 0:
            raise ValueError("max_chars must be a nonnegative integer")
        parts, included, omitted = [], [], []
        for rule_id in dict.fromkeys(rule_ids):
            if rule_id not in self._latest:
                omitted.append((rule_id, "missing_rule"))
                continue
            rule = self._latest[rule_id]
            data = rule.model_dump(mode="json")
            if rule.status == "suspended":
                data.pop("procedure")
            data["current_applicability"] = "unknown_requires_current_condition_gate"
            data["historical_evidence"] = [
                {
                    "event_id": c.event_id,
                    "source_group_id": self._sources[c.event_id].source_group_id,
                    "content_sha256": self._sources[c.event_id].content_sha256,
                    "evidence": self._evidence[c.evidence_id][1].model_dump(mode="json"),
                }
                for c in rule.citations
            ]
            card = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            # 整张卡放不下就跳过，避免 Planner 只读到做法，却看不到使它失效的反例。
            if len("\n".join(parts + [card])) > max_chars:
                omitted.append((rule_id, "whole_card_exceeds_budget"))
                continue
            parts.append(card)
            included.append((rule_id, rule.contract.revision))
        text = "\n".join(parts)
        return CompiledContext(
            text=text, included=tuple(included), omitted=tuple(omitted), char_count=len(text)
        )

    def audit_snapshot(self) -> dict:
        # JSON round-trip also prevents callers mutating the internal audit list.
        return json.loads(
            json.dumps(
                {
                    "schema_version": "verified_playbook/v1",
                    "write_enabled": self.write_enabled,
                    "sources": [
                        s.model_dump(mode="json") | {"content_sha256": s.content_sha256}
                        for s in self._sources.values()
                    ],
                    "history": [r.model_dump(mode="json") for r in self._history.values()],
                    "latest": {key: value.contract.revision for key, value in self._latest.items()},
                    "patches": self._audit,
                    "validation_scope": "provenance_and_structure_only_not_physical_or_causal_validation",
                },
                ensure_ascii=False,
            )
        )
