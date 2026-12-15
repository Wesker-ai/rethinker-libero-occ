"""Structural protocol tests with synthetic sources, not physical validation."""

import json

import pytest
from pydantic import ValidationError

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
    VerifiedPlaybook,
    make_source,
)


def source(name="support", verdict="supported", **kwargs):
    evidence = ConditionEvidence(
        evidence_id=f"{name}-evidence",
        episode_id=f"episode-{name}",
        key=ConditionKey(
            predicate="motion_checked", entities=("wrist",), skill_version="observe-v1"
        ),
        verdict=verdict,
        source=kwargs.pop("sensor", "proprioception"),
        observation_refs=(f"{name}.json#feedback",),
        verifier_version="synthetic-fixture-v1",
        observed_at_seq=1,
        valid_through_seq=1,
    )
    return make_source(
        event_id=name,
        episode_id=f"episode-{name}",
        source_group_id=f"group-{name}",
        event_payload={"fixture": True, "name": name, "verdict": verdict},
        evidence=(evidence,),
        **({"observation_regime": "vision", "producer_audited": True} | kwargs),
    )


def citation(name="support", use="support"):
    return EvidenceCitation(event_id=name, evidence_id=f"{name}-evidence", use=use)


def seed(**changes):
    return PromptRule(
        **(
            dict(
                contract=TransferContract(
                    experience_id="observe",
                    revision="v1",
                    source_event_ids=("support",),
                    required_roles=("camera",),
                    executor_version="observe-v1",
                    conditions=(ConditionTemplate(predicate="motion_checked", roles=("camera",)),),
                ),
                scope=("public-development", "public-secondary"),
                status="provisional",
                question="Can a bounded new view help?",
                procedure=("Use the admitted view skill.",),
                on_inconclusive="Keep identity unknown.",
                stop_conditions=("Stop when budget is exhausted.",),
                limitations=("Motion success does not establish object identity.",),
                citations=(citation(),),
            )
            | changes
        )
    )


def started(*extra):
    book = VerifiedPlaybook(sources=(source(), *extra))
    book.apply(
        PlaybookPatch(operation="add", rationale="Seed from declared synthetic source", rule=seed())
    )
    return book


def delta(name="unknown", use="unknown", **changes):
    return (
        dict(
            operation="restrict",
            rule_id="observe",
            expected_revision="v1",
            revision="v2",
            rationale="Record the outcome without inventing physical meaning.",
            citations=[citation(name, use).model_dump()],
            add_limitations=["An inconclusive image cannot establish target absence."],
        )
        | changes
    )


def test_unknown_can_add_a_limit_but_is_not_a_counterexample():
    book = started(source("unknown", "unknown"))
    result = book.apply_delta(delta())
    assert result.parent_revision == "v1"
    assert len(result.limitations) == 2
    assert result.contract.counterexample_ids == ()
    assert book.get("observe", "v1") == seed()
    with pytest.raises(ValueError, match="verdict"):
        started(source("unknown", "unknown")).apply_delta(delta(use="counterexample"))


@pytest.mark.parametrize(
    "event_id,evidence_id", [("missing", "missing-evidence"), ("wrong-event", "support-evidence")]
)
def test_editor_cannot_create_or_rebind_source_evidence(event_id, evidence_id):
    book = started()
    proposal = delta(citations=[dict(event_id=event_id, evidence_id=evidence_id, use="unknown")])
    with pytest.raises(ValueError, match="source evidence"):
        book.apply_delta(proposal)
    assert book.get("observe").contract.revision == "v1"
    assert book.audit_snapshot()["patches"][-1]["outcome"] == "rejected"


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(producer_audited=False),
        dict(sensor="hypothesis"),
        dict(sensor="simulator"),
        dict(observation_regime="oracle_diagnostic", sensor="simulator"),
    ],
)
def test_unqualified_or_privileged_source_cannot_support_reusable_rule(kwargs):
    book = VerifiedPlaybook(sources=(source(**kwargs),))
    with pytest.raises(ValueError, match="Unqualified or privileged"):
        book.apply(PlaybookPatch(operation="add", rationale="invalid provenance", rule=seed()))
    assert book.audit_snapshot()["history"] == []


def test_candidate_from_unknown_cannot_be_promoted_by_an_editor():
    candidate = seed(
        contract=seed().contract.model_copy(update={"source_event_ids": ("unknown",)}),
        status="candidate",
        citations=(citation("unknown", "unknown"),),
    )
    book = VerifiedPlaybook(sources=(source("unknown", "unknown"), source("later")))
    book.apply(
        PlaybookPatch(operation="add", rationale="Question for later verification", rule=candidate)
    )
    revised = candidate.model_dump() | {
        "status": "provisional",
        "parent_revision": "v1",
        "contract": candidate.contract.model_dump()
        | {"revision": "v2", "source_event_ids": ("unknown", "later")},
        "citations": candidate.citations + (citation("later"),),
    }
    with pytest.raises(ValueError, match="promote"):
        book.apply(
            dict(
                operation="restrict",
                expected_revision="v1",
                rationale="Unsupported promotion",
                rule=revised,
            )
        )


def test_stale_patch_and_revision_collision_are_rejected_atomically():
    book = started(source("unknown", "unknown"), source("later", "unknown"))
    book.apply_delta(delta())
    with pytest.raises(ValueError, match="Stale"):
        book.apply_delta(delta(name="later", revision="v3"))
    with pytest.raises(ValueError, match="Revision already exists"):
        book.apply_delta(delta(name="later", expected_revision="v2"))
    assert book.get("observe").contract.revision == "v2"


def test_counterexamples_conditions_and_limits_survive_later_revisions():
    book = started(source("counter", "contradicted"), source("unknown", "unknown"))
    first = book.apply_delta(
        delta(
            "counter",
            "counterexample",
            add_conditions=[dict(predicate="restoration_available", roles=["camera"])],
            scope=["public-development"],
        )
    )
    second = book.apply_delta(delta(expected_revision="v2", revision="v3"))
    assert second.contract.counterexample_ids == ("counter-evidence",)
    assert second.contract.conditions == first.contract.conditions
    assert second.scope == ("public-development",)
    assert set(first.citations) <= set(second.citations)
    raw = second.model_dump()
    raw["parent_revision"] = "v3"
    raw["contract"] |= {"revision": "v4", "counterexample_ids": ()}
    raw["citations"] = tuple(c for c in second.citations if c.use != "counterexample")
    raw["contract"]["source_event_ids"] = tuple(c.event_id for c in raw["citations"])
    with pytest.raises(ValueError, match="inherit all counterexamples"):
        book.apply(
            dict(
                operation="restrict",
                expected_revision="v3",
                rationale="Attempt to erase known exception",
                rule=raw,
            )
        )


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"scope": ["new-scope"]}, "broaden scope"),
        ({"citations": [citation().model_dump()]}, "new source evidence"),
    ],
)
def test_restriction_is_local_and_has_new_evidence(changes, match):
    with pytest.raises(ValueError, match=match):
        started(source("unknown", "unknown")).apply_delta(delta(**changes))


def test_full_patch_cannot_rewrite_procedure_or_drop_limits():
    book = started(source("unknown", "unknown"))
    result = book.apply_delta(delta())
    changed = result.model_dump() | {
        "procedure": ("Invent a different skill.",),
        "parent_revision": "v2",
    }
    changed["contract"]["revision"] = "v3"
    with pytest.raises(ValueError, match="rewrite procedure"):
        book.apply(
            dict(
                operation="restrict",
                expected_revision="v2",
                rationale="Not a local edit",
                rule=changed,
            )
        )


def test_budget_packs_whole_card_and_keeps_all_exceptions():
    book = started(source("counter", "contradicted"))
    book.apply_delta(delta("counter", "counterexample"))
    whole = book.compile_context(["observe"], max_chars=10000)
    assert whole.char_count == len(whole.text)
    card = json.loads(whole.text)
    assert card["contract"]["counterexample_ids"] == ["counter-evidence"]
    assert len(card["limitations"]) == 2
    assert card["current_applicability"] == "unknown_requires_current_condition_gate"
    assert book.compile_context(["observe"], max_chars=whole.char_count).text == whole.text
    insufficient = book.compile_context(["observe"], max_chars=whole.char_count - 1)
    assert insufficient.text == ""
    assert insufficient.included == ()
    assert insufficient.omitted == (("observe", "whole_card_exceeds_budget"),)


def test_suspend_retains_constraints_without_actionable_procedure():
    book = started(source("unknown", "unknown"), source("later", "unknown"))
    suspended = book.apply_delta(delta(operation="suspend"))
    assert suspended.status == "suspended"
    card = json.loads(book.compile_context(["observe"], max_chars=10000).text)
    assert "procedure" not in card
    assert card["limitations"] == list(suspended.limitations)
    with pytest.raises(ValueError, match="reactivated"):
        book.apply_delta(delta(name="later", expected_revision="v2", revision="v3"))


def test_frozen_writes_preserve_rules_sources_and_compilation():
    book = started(source("unknown", "unknown"))
    before = book.compile_context(["observe"], max_chars=10000)
    book.freeze()
    with pytest.raises(ValueError, match="frozen"):
        book.apply_delta(delta())
    with pytest.raises(ValueError, match="frozen"):
        book.register_source(source("new"))
    assert book.get("observe").contract.revision == "v1"
    assert book.compile_context(["observe"], max_chars=10000) == before
    assert book.audit_snapshot()["write_enabled"] is False


def test_sources_are_immutable_and_audit_is_json_serializable_and_detached():
    original = source()
    book = VerifiedPlaybook(sources=(original,))
    assert book.register_source(original) is False
    with pytest.raises(ValueError, match="immutable"):
        book.register_source(source(verdict="contradicted"))
    with pytest.raises(ValidationError):
        original.event_id = "rewritten"
    snapshot = json.loads(json.dumps(book.audit_snapshot()))
    assert len(snapshot["sources"][0]["content_sha256"]) == 64
    snapshot["sources"].clear()
    assert len(book.audit_snapshot()["sources"]) == 1


def test_evidence_skill_version_must_match_and_missing_citations_fail():
    wrong = seed().model_dump()
    wrong["contract"]["executor_version"] = "new-skill"
    with pytest.raises(ValueError, match="executor version"):
        VerifiedPlaybook(sources=(source(),)).apply(
            dict(operation="add", rationale="wrong skill", rule=wrong)
        )
    wrong["citations"] = ()
    with pytest.raises(ValidationError):
        PromptRule.model_validate(wrong)
