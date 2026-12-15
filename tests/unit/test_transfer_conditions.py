"""Contract semantics with synthetic evidence; no claims of physical validation."""

import pytest
from pydantic import ValidationError

from experience_memory.applicability import evaluate_contract
from experience_memory.condition_evidence import ConditionEvidenceLedger
from experience_memory.transfer_schema import (
    ConditionEvidence,
    ConditionKey,
    ConditionTemplate,
    EvidenceInvalidation,
    TransferContract,
)


def contract():
    return TransferContract(
        experience_id="memory-1",
        revision="v1",
        source_event_ids=("train-event",),
        required_roles=("target", "receptacle"),
        executor_version="skill-v1",
        conditions=(
            ConditionTemplate(predicate="action_localizable", roles=("target",)),
            ConditionTemplate(predicate="approach_corridor_clear", roles=("target", "receptacle")),
        ),
        counterexample_ids=("counterexample-1",),
    )


def key(predicate="action_localizable"):
    return ConditionKey(
        predicate=predicate,
        entities=("cup",) if predicate == "action_localizable" else ("cup", "tray"),
        skill_version="skill-v1",
    )


def evidence(**kwargs):
    return ConditionEvidence(
        **(
            dict(
                evidence_id="obs-1-condition",
                episode_id="episode",
                key=key(),
                verdict="supported",
                source="rgbd",
                observation_refs=("image-1",),
                verifier_version="fixture-only",
                observed_at_seq=1,
                valid_through_seq=10,
            )
            | kwargs
        )
    )


def decision(ledger, **kwargs):
    return evaluate_contract(
        contract(),
        **(
            dict(
                bindings={"target": "cup", "receptacle": "tray"},
                executor_version="skill-v1",
                ledger=ledger,
                decision_seq=2,
            )
            | kwargs
        ),
    )


def test_historical_success_cannot_establish_current_conditions():
    result = decision(ConditionEvidenceLedger("episode", regime="vision"))
    assert result.status == "needs_evidence" and len(result.unknown_conditions) == 2
    assert result.counterexample_ids == ("counterexample-1",)


def test_all_supported_accept_then_contradiction_rejects():
    ledger = ConditionEvidenceLedger("episode", regime="vision")
    ledger.add(evidence())
    ledger.add(evidence(evidence_id="path-1", key=key("approach_corridor_clear")))
    assert decision(ledger).status == "accept"
    ledger.invalidate(
        EvidenceInvalidation(
            event_id="move",
            episode_id="episode",
            at_seq=3,
            affected_entities=("tray",),
            reason="receptacle moved",
        )
    )
    ledger.add(
        evidence(
            evidence_id="path-2",
            key=key("approach_corridor_clear"),
            verdict="contradicted",
            observed_at_seq=4,
        )
    )
    result = decision(ledger, decision_seq=4)
    assert result.status == "reject" and result.reason == "condition_contradicted"


@pytest.mark.parametrize("source", ["simulator", "hypothesis"])
def test_vision_rejects_privileged_or_imagined_evidence(source):
    ledger = ConditionEvidenceLedger("episode", regime="vision")
    ledger.add(evidence(source=source))
    assert ledger.assess(key(), decision_seq=2).verdict == "unknown"
    assert len(ledger.audit_snapshot()["evidence"]) == 1


def test_oracle_is_only_explicit_diagnostic_input_not_hypothesis():
    ledger = ConditionEvidenceLedger("episode", regime="oracle_diagnostic")
    ledger.add(evidence(source="simulator"))
    assert ledger.assess(key(), decision_seq=2).verdict == "supported"


def test_future_and_expired_evidence_do_not_count():
    ledger = ConditionEvidenceLedger("episode", regime="vision")
    ledger.add(evidence())
    assert ledger.assess(key(), decision_seq=0).verdict == "unknown"
    assert ledger.assess(key(), decision_seq=11).verdict == "unknown"


def test_older_valid_localization_survives_visibility_unknown():
    ledger = ConditionEvidenceLedger("episode", regime="vision")
    ledger.add(evidence())
    ledger.add(evidence(evidence_id="occluded-now", observed_at_seq=2, verdict="unknown"))
    assert ledger.assess(key(), decision_seq=2).verdict == "supported"


def test_conflicting_evidence_stays_unknown_instead_of_last_writer_winning():
    ledger = ConditionEvidenceLedger("episode", regime="vision")
    ledger.add(evidence())
    ledger.add(evidence(evidence_id="other-view", verdict="contradicted", observed_at_seq=2))
    result = ledger.assess(key(), decision_seq=2)
    assert result.verdict == "unknown" and result.reason == "conflicting_evidence"
    assert len(result.evidence_ids) == 2


def test_entity_invalidation_and_new_evidence_do_not_rewrite_history():
    ledger = ConditionEvidenceLedger("episode", regime="vision")
    ledger.add(evidence())
    ledger.invalidate(
        EvidenceInvalidation(
            event_id="motion",
            episode_id="episode",
            at_seq=3,
            affected_entities=("cup",),
            reason="target moved",
        )
    )
    assert ledger.assess(key(), decision_seq=2).verdict == "supported"
    assert ledger.assess(key(), decision_seq=3).verdict == "unknown"
    ledger.add(evidence(evidence_id="new-frame", observed_at_seq=4))
    assert ledger.assess(key(), decision_seq=4).evidence_ids == ("new-frame",)
    assert len(ledger.audit_snapshot()["evidence"]) == 2


def test_unrelated_motion_retains_fact_unknown_motion_scope_invalidates():
    ledger = ConditionEvidenceLedger("episode", regime="vision")
    ledger.add(evidence())
    ledger.invalidate(
        EvidenceInvalidation(
            event_id="unrelated",
            episode_id="episode",
            at_seq=2,
            affected_entities=("other",),
            reason="known isolated move",
        )
    )
    assert ledger.assess(key(), decision_seq=2).verdict == "supported"
    ledger.invalidate(
        EvidenceInvalidation(
            event_id="unknown-impact",
            episode_id="episode",
            at_seq=3,
            reason="affected region unknown",
        )
    )
    assert ledger.assess(key(), decision_seq=3).verdict == "unknown"


def test_cross_episode_and_conflicting_rewrites_rejected():
    ledger = ConditionEvidenceLedger("episode", regime="vision")
    assert ledger.add(evidence()) is True
    assert ledger.add(evidence()) is False
    with pytest.raises(ValueError, match="Conflicting"):
        ledger.add(evidence(verdict="contradicted"))
    with pytest.raises(ValueError, match="Cross-episode"):
        ledger.add(evidence(episode_id="past-training-episode"))


def test_current_entity_and_skill_binding_required():
    ledger = ConditionEvidenceLedger("episode", regime="vision")
    ledger.add(evidence(key=key().model_copy(update={"entities": ("old-cup",)})))
    assert ledger.assess(key(), decision_seq=2).verdict == "unknown"
    ledger.add(
        evidence(evidence_id="old-skill", key=key().model_copy(update={"skill_version": "old"}))
    )
    assert ledger.assess(key(), decision_seq=2).verdict == "unknown"
    assert decision(ledger, executor_version="skill-v2").reason == "executor_mismatch"
    assert decision(ledger, bindings={"target": "cup"}).reason == "incomplete_role_binding"


@pytest.mark.parametrize(
    "changes",
    [
        {"conditions": ()},
        {"required_roles": ("target", "target")},
        {"required_roles": ("target",)},
        {"source_event_ids": ()},
    ],
)
def test_malformed_contract_cannot_silently_become_unconditional_rule(changes):
    with pytest.raises(ValidationError):
        TransferContract.model_validate(contract().model_dump() | changes)


def test_bad_evidence_interval_and_ambiguous_invalidation_rejected():
    with pytest.raises(ValidationError):
        evidence(observed_at_seq=4, valid_through_seq=3)
    ledger = ConditionEvidenceLedger("episode", regime="vision")
    with pytest.raises(ValueError, match="Empty invalidation"):
        ledger.invalidate(
            EvidenceInvalidation(
                event_id="empty",
                episode_id="episode",
                at_seq=2,
                affected_entities=(),
                reason="ambiguous",
            )
        )


@pytest.mark.parametrize("field", ["source_event_ids", "counterexample_ids"])
def test_blank_contract_evidence_ids_are_rejected(field):
    with pytest.raises(ValidationError):
        TransferContract.model_validate(contract().model_dump() | {field: ("  ",)})


def test_blank_observation_reference_is_rejected():
    with pytest.raises(ValidationError):
        evidence(observation_refs=("",))


def test_episode_and_regime_cannot_be_reassigned():
    ledger = ConditionEvidenceLedger("episode", regime="vision")
    ledger.add(evidence())
    with pytest.raises(AttributeError):
        ledger.episode_id = "other-episode"
    with pytest.raises(AttributeError):
        ledger.regime = "oracle_diagnostic"
    assert ledger.assess(key(), decision_seq=2).verdict == "supported"
