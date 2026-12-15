"""Provenance and write-recovery tests; no physical/causal validation claims."""

from datetime import datetime, timezone
import hashlib
import json

import pytest

from experience_memory.hms_playbook import (
    HMSPlaybookStore,
    HMSPlaybookWriteError,
    ReviewOutput,
    build_review_prompt,
    execution_review_facts,
)
from experience_memory.schema import ExperienceRecord
from experience_memory.transfer_schema import (
    ConditionEvidence,
    ConditionKey,
    ConditionTemplate,
    TransferContract,
)
from experience_memory.verified_playbook import (
    EvidenceCitation,
    PlaybookPatch,
    PromptRule,
    make_source,
)

NOW = datetime(2026, 11, 3, tzinfo=timezone.utc)


class Backend:
    mode = "train"
    bank_id = "test-bank"
    scope_tags = ["split:dev", "provenance:vision", "hms-bank:test-bank"]

    def __init__(self):
        self.docs = {}
        self.calls = []
        self.fail_write = False
        self.fail_read = False
        self.zero = False

    def retain(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_write:
            raise RuntimeError("transport failure")
        content = kwargs["content"]
        self.docs[kwargs["document_id"]] = {
            "id": kwargs["document_id"],
            "bank_id": self.bank_id,
            "original_text": content,
            "content_hash": hashlib.sha256(content.encode()).hexdigest(),
            "tags": list(self.scope_tags),
            "memory_unit_count": 0 if self.zero else 1,
        }
        return {"success": True}

    def document_info(self, doc_id):
        if self.fail_read:
            raise RuntimeError("read failed")
        return self.docs[doc_id]


def source(name="one", verdict="supported", *, sensor="proprioception", audited=True):
    evidence = ConditionEvidence(
        evidence_id=f"{name}-evidence",
        episode_id=f"ep-{name}",
        key=ConditionKey(
            predicate="motion_checked", entities=("camera",), skill_version="observe-v1"
        ),
        verdict=verdict,
        source=sensor,
        observation_refs=(f"{name}-frame",),
        verifier_version="test-fixture",
        observed_at_seq=1,
        valid_through_seq=1,
    )
    return make_source(
        event_id=name,
        episode_id=f"ep-{name}",
        source_group_id=f"group-{name}",
        observation_regime="vision",
        producer_audited=audited,
        event_payload={"executed_actions": ["observe"], "vla_steps": 0},
        evidence=(evidence,),
    )


def cite(name="one", use="support"):
    return EvidenceCitation(event_id=name, evidence_id=f"{name}-evidence", use=use)


def rule():
    return PromptRule(
        contract=TransferContract(
            experience_id="new-view",
            revision="v1",
            source_event_ids=("one",),
            required_roles=("camera",),
            executor_version="observe-v1",
            conditions=(ConditionTemplate(predicate="motion_checked", roles=("camera",)),),
        ),
        scope=("public-dev",),
        status="candidate",
        question="Can the view distinguish hypotheses?",
        procedure=("Use the admitted observation skill.",),
        on_inconclusive="Keep identity unknown.",
        stop_conditions=("Stop at budget.",),
        limitations=("A reached camera pose does not prove identity.",),
        citations=(cite(),),
    )


def addition():
    return PlaybookPatch(
        operation="add", rationale="Declared source supports bounded candidate.", rule=rule()
    )


def delta(name="counter", use="counterexample", **kwargs):
    return (
        dict(
            operation="restrict",
            rule_id="new-view",
            expected_revision="v1",
            revision="v2",
            rationale="Preserve original limits and add new evidence.",
            citations=[cite(name, use).model_dump()],
            add_limitations=["No effect after a repeated view is not target absence."],
        )
        | kwargs
    )


def store(tmp_path, backend=None):
    return HMSPlaybookStore(
        backend or Backend(),
        receipt_dir=tmp_path,
        mode="online",
        metadata={"task_split": "dev", "observation_regime": "vision"},
    )


def seeded(tmp_path):
    s = store(tmp_path)
    s.register_source(source(), observed_at=NOW)
    s.apply(addition(), observed_at=NOW)
    return s


def test_roundtrip_uses_hms_originals_and_pinned_chain_not_receipt_contents(tmp_path):
    s = seeded(tmp_path)
    s.register_source(source("counter", "contradicted"), observed_at=NOW)
    revised = s.apply(delta(), observed_at=NOW)
    assert revised.contract.counterexample_ids == ("counter-evidence",)
    ids = s.snapshot()["document_ids"]
    # Receipts are deliberately corrupt: restore reads only HMS canonical docs.
    for file in tmp_path.glob("*.json"):
        file.write_text("not memory")
    restored = HMSPlaybookStore(s.backend, mode="frozen")
    restored.restore_from_hms(list(reversed(ids)))
    assert restored.get("new-view") == revised
    assert restored.get("new-view", "v1") == rule()
    assert restored.snapshot()["write_enabled"] is False
    assert "counter-evidence" in restored.compile_context(["new-view"], max_chars=15000).text


def test_frozen_store_rejects_writes_before_backend_or_model(tmp_path):
    backend = Backend()
    s = HMSPlaybookStore(backend)
    with pytest.raises(ValueError, match="frozen"):
        s.register_source(source(), observed_at=NOW)
    with pytest.raises(ValueError, match="frozen"):
        s.apply(addition(), observed_at=NOW)
    with pytest.raises(ValueError, match="frozen"):
        s.review(
            lambda *_: pytest.fail("model must not be called"),
            task_goal="milk",
            source_event_ids=[],
            rule_ids=[],
            observed_at=NOW,
        )
    assert backend.calls == []


def test_unknown_hypothesis_cannot_be_promoted_to_physical_support(tmp_path):
    s = store(tmp_path)
    s.register_source(source(sensor="hypothesis", audited=False), observed_at=NOW)
    with pytest.raises(ValueError, match="Unqualified"):
        s.apply(addition(), observed_at=NOW)
    assert len(s.backend.calls) == 1
    assert not s.snapshot()["history"]


def test_unknown_is_not_a_counterexample(tmp_path):
    s = seeded(tmp_path)
    s.register_source(
        source("unknown", "unknown", sensor="hypothesis", audited=False), observed_at=NOW
    )
    with pytest.raises(ValueError, match="verdict"):
        s.apply(delta("unknown", "counterexample"), observed_at=NOW)
    updated = s.apply(delta("unknown", "unknown"), observed_at=NOW)
    assert updated.contract.counterexample_ids == ()


def test_restriction_preserves_counterexamples_and_rejects_stale_parent(tmp_path):
    s = seeded(tmp_path)
    s.register_source(source("counter", "contradicted"), observed_at=NOW)
    first = s.apply(
        delta(add_conditions=[{"predicate": "return_available", "roles": ["camera"]}]),
        observed_at=NOW,
    )
    s.register_source(source("unknown", "unknown"), observed_at=NOW)
    calls = len(s.backend.calls)
    with pytest.raises(ValueError, match="Stale"):
        s.apply(delta("unknown", "unknown", revision="v3"), observed_at=NOW)
    assert len(s.backend.calls) == calls
    second = s.apply(
        delta("unknown", "unknown", expected_revision="v2", revision="v3"), observed_at=NOW
    )
    assert second.contract.counterexample_ids == first.contract.counterexample_ids
    assert set(first.limitations) <= set(second.limitations)
    assert first.contract.conditions == second.contract.conditions


@pytest.mark.parametrize(
    "failure,expected",
    [
        ("fail_write", "commit_unknown_no_retry"),
        ("fail_read", "accepted_verification_unknown"),
        ("zero", "committed_zero_facts_unactivated"),
    ],
)
def test_uncertain_or_zero_fact_source_never_activates_or_auto_retries(tmp_path, failure, expected):
    backend = Backend()
    setattr(backend, failure, True)
    s = store(tmp_path, backend)
    with pytest.raises(HMSPlaybookWriteError):
        s.register_source(source(), observed_at=NOW)
    assert s.snapshot()["sources"] == []
    receipt = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert receipt["status"] == expected
    with pytest.raises(FileExistsError):
        s.register_source(source(), observed_at=NOW)
    assert len(backend.calls) == 1


def test_source_conflict_is_rejected_before_persist(tmp_path):
    s = store(tmp_path)
    s.register_source(source(), observed_at=NOW)
    original_calls = len(s.backend.calls)
    assert s.register_source(source(), observed_at=NOW) == s.snapshot()["document_ids"][0]
    with pytest.raises(ValueError, match="Conflicting"):
        s.register_source(source(verdict="unknown"), observed_at=NOW)
    assert len(s.backend.calls) == original_calls


def test_bad_source_scope_and_timestamp_are_rejected(tmp_path):
    s = store(tmp_path)
    changed = source().model_copy(update={"observation_regime": "state"})
    with pytest.raises(ValueError, match="regime"):
        s.register_source(changed, observed_at=NOW)
    with pytest.raises(ValueError, match="timezone"):
        s.register_source(source(), observed_at=NOW.replace(tzinfo=None))
    assert not s.backend.calls


def test_failed_revision_persistence_preserves_old_rule(tmp_path):
    s = seeded(tmp_path)
    s.register_source(source("counter", "contradicted"), observed_at=NOW)
    s.backend.fail_read = True
    with pytest.raises(HMSPlaybookWriteError):
        s.apply(delta(), observed_at=NOW)
    assert s.get("new-view").contract.revision == "v1"


def test_restore_refuses_tampered_scope_hash_and_missing_source(tmp_path):
    s = seeded(tmp_path)
    ids = s.snapshot()["document_ids"]
    s.backend.docs[ids[0]]["tags"].append("provenance:oracle")
    with pytest.raises(HMSPlaybookWriteError, match="scope"):
        HMSPlaybookStore(s.backend).restore_from_hms(ids)
    s.backend.docs[ids[0]]["tags"].remove("provenance:oracle")
    with pytest.raises(ValueError, match="source documents"):
        HMSPlaybookStore(s.backend).restore_from_hms(ids[1:])
    s.backend.docs[ids[0]]["original_text"] += "changed"
    with pytest.raises(HMSPlaybookWriteError, match="content"):
        HMSPlaybookStore(s.backend).restore_from_hms(ids)


def test_review_noop_uses_one_model_call_and_saves_raw_audit(tmp_path):
    s = seeded(tmp_path)
    calls = []
    raw = '{"summary":"Not enough evidence for a change.","additions":[],"deltas":[]}'

    def model(prompt, schema):
        calls.append((prompt, schema))
        return raw

    result = s.review(
        model,
        task_goal="Put milk in basket.",
        source_event_ids=["one"],
        rule_ids=["new-view"],
        observed_at=NOW,
    )
    assert result["committed"] == []
    assert len(calls) == 1
    audit = json.loads(open(result["audit_path"]).read())
    assert audit["status"] == "complete"
    assert audit["raw_response"] == raw


def test_review_unknown_candidate_addition_and_hms_reload(tmp_path):
    s = store(tmp_path)
    s.register_source(
        source(verdict="unknown", sensor="hypothesis", audited=False), observed_at=NOW
    )
    candidate = rule().model_dump(mode="json")
    candidate["citations"] = [cite(use="unknown").model_dump(mode="json")]
    raw = {
        "summary": "Keep a conditional candidate, no physical claim.",
        "additions": [
            {
                "operation": "add",
                "rationale": "Unknown result motivates a bounded question.",
                "rule": candidate,
            }
        ],
        "deltas": [],
    }
    result = s.review(
        lambda *_: raw, task_goal="milk", source_event_ids=["one"], rule_ids=[], observed_at=NOW
    )
    assert result["committed"] == [{"rule_id": "new-view", "revision": "v1"}]
    assert s.get("new-view").status == "candidate"
    new = HMSPlaybookStore(s.backend)
    new.restore_from_hms(s.snapshot()["document_ids"])
    assert new.get("new-view") == s.get("new-view")


def test_review_delta_retains_parent_conditions_and_counterexample(tmp_path):
    s = seeded(tmp_path)
    s.register_source(source("counter", "contradicted"), observed_at=NOW)
    result = s.review(
        lambda *_: {"summary": "Restrict the old candidate.", "deltas": [delta()]},
        task_goal="milk",
        source_event_ids=["counter"],
        rule_ids=["new-view"],
        observed_at=NOW,
    )
    assert result["committed"][0]["revision"] == "v2"
    assert s.get("new-view").parent_revision == "v1"
    assert s.get("new-view").contract.counterexample_ids == ("counter-evidence",)


@pytest.mark.parametrize(
    "raw",
    [
        '{"summary":"invalid JSON"',
        '{"summary":"first","summary":"second"}',
        json.dumps({"summary": "Invented source.", "deltas": [delta("missing", "unknown")]}),
    ],
)
def test_invalid_review_saves_raw_and_never_changes_rule(tmp_path, raw):
    s = seeded(tmp_path)
    count = len(s.backend.calls)
    with pytest.raises(ValueError):
        s.review(
            lambda *_: raw,
            task_goal="milk",
            source_event_ids=["one"],
            rule_ids=["new-view"],
            observed_at=NOW,
        )
    audit = json.loads(next(tmp_path.glob("review-*.json")).read_text())
    assert audit["status"] == "failed"
    assert audit["raw_response"] == raw
    assert len(s.backend.calls) == count
    assert s.get("new-view").contract.revision == "v1"


def test_review_may_not_publish_provisional_or_revise_unseen_rule(tmp_path):
    s = seeded(tmp_path)
    candidate = rule().model_dump(mode="json")
    candidate["contract"]["experience_id"] = "another"
    candidate["status"] = "provisional"
    with pytest.raises(ValueError, match="candidate"):
        s.review(
            lambda *_: {
                "summary": "Invalid promotion.",
                "additions": [
                    {"operation": "add", "rationale": "No validation.", "rule": candidate}
                ],
            },
            task_goal="milk",
            source_event_ids=["one"],
            rule_ids=[],
            observed_at=NOW,
        )


def test_review_packets_do_not_truncate_conditions_or_exceptions():
    with pytest.raises(ValueError, match="whole"):
        build_review_prompt(task_goal="milk", sources=[source()], rules=[rule()], max_chars=100)
    with pytest.raises(ValueError, match="bounds"):
        build_review_prompt(task_goal="milk", sources=[source()] * 9, rules=[])
    assert ReviewOutput.model_validate({"summary": "No changes."}).deltas == ()


def test_format_only_failure_is_not_vla_failure_evidence():
    record = ExperienceRecord(
        event_id="stopped",
        granularity="episode_summary",
        observed_at=NOW,
        task_goal="milk",
        executor_version="vla-v1",
        observation_regime="vision",
        task_split="dev",
        executed_actions=("observe",),
        disposition="executed",
        task_success=False,
        termination_reason="agent_invalid_output_no_vla",
        evidence_refs=("run/route.json",),
    )
    facts = execution_review_facts(record, vla_steps=0)
    assert facts["recorded_task_success"] is False
    assert facts["vla_attempted"] is False
    assert facts["vla_failure_evidence"] is False
    assert execution_review_facts(record)["vla_attempted"] is None
    assert execution_review_facts(record, vla_steps=3)["vla_failure_evidence"] is True
