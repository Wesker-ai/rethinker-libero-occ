"""Pure interface tests; they do not execute a robot or validate perception."""

import pytest

from experience_memory.hybrid_intervention import HybridInterventionEpisode
from experience_memory.transfer_schema import ConditionEvidence, ConditionKey


def key(predicate, *, skill="grasp-v1", entity="book-1"):
    return ConditionKey(predicate=predicate, entities=(entity,), skill_version=skill)


def evidence(episode, predicate, verdict, *, source="rgbd", skill="grasp-v1", eid=None):
    return ConditionEvidence(
        evidence_id=eid or f"{predicate}-{episode.seq}",
        episode_id=episode.episode_id,
        key=key(predicate, skill=skill),
        verdict=verdict,
        source=source,
        observation_refs=(episode.snapshot()["observation_ref"],),
        verifier_version="external-test",
        observed_at_seq=episode.seq,
        valid_through_seq=100,
    )


def init(budget=3):
    episode = HybridInterventionEpisode(
        "ep", regime="vision", max_attempts=budget, vla_version="vla-v1"
    )
    episode.observe("frame-0")
    return episode


def test_direct_vla_baseline_allowed_and_completion_requires_reported_evidence():
    ep = init()
    assert ep.choose("vla", reason="direct baseline")
    ep.record_outcome(disposition="executed", control_success=True)
    with pytest.raises(ValueError, match="observation"):
        ep.verify(task_success=True, task_evidence_ref="task-check")
    ep.observe("frame-1")
    with pytest.raises(ValueError, match="evidence reference"):
        ep.verify(task_success=True)
    result = ep.verify(task_success=True, task_evidence_ref="task-check")
    assert result["task_success"] is True
    assert ep.phase == "completed"


def test_unknown_or_privileged_preconditions_block_intervention_and_do_not_consume_attempt():
    ep = init()
    bound = key("bound")
    assert not ep.choose("intervene", reason="test", target="book-1", preconditions=(bound,))
    ep.add_evidence(evidence(ep, "bound", "supported", source="simulator"))
    assert not ep.choose("intervene", reason="test", target="book-1", preconditions=(bound,))
    assert ep.snapshot()["attempts"] == 0
    ep.add_evidence(evidence(ep, "bound", "supported", eid="sensor-bound"))
    assert ep.choose(
        "intervene", reason="qualified candidate", target="book-1", preconditions=(bound,)
    )


def test_failed_control_does_not_establish_relation_and_invalidates_prior_evidence():
    ep = init()
    ep.add_evidence(evidence(ep, "bound", "supported"))
    assert ep.choose(
        "intervene", reason="candidate", target="book-1", preconditions=(key("bound"),)
    )
    ep.record_outcome(disposition="attempt_error")
    with pytest.raises(ValueError, match="current observation"):
        ep.assess(key("bound"))
    ep.observe("frame-1")
    assert ep.assess(key("bound")).verdict == "unknown"
    report = ep.verify(effect_condition=key("removed"))
    assert report["effect"]["verdict"] == "unknown"
    assert report["causal_failure_attribution"] is None
    assert ep.phase == "ready"
    assert not ep.choose(
        "intervene", reason="still uncertain", target="book-1", preconditions=(key("bound"),)
    )


def test_verified_effect_is_separate_from_vla_handoff_and_task_success():
    ep = init()
    ep.add_evidence(evidence(ep, "bound", "supported"))
    assert ep.choose(
        "intervene", reason="remove candidate", target="book-1", preconditions=(key("bound"),)
    )
    ep.record_outcome(disposition="executed", control_success=True)
    ep.observe("frame-1")
    ep.add_evidence(evidence(ep, "removed", "supported"))
    report = ep.verify(
        effect_condition=key("removed"), task_success=False, task_evidence_ref="goal-check"
    )
    assert report["effect"]["verdict"] == "supported"
    assert report["task_success"] is False
    with pytest.raises(ValueError, match="vla_handoff_ready"):
        ep.choose("vla", reason="continue")
    handoff = key("vla_handoff_ready", skill="vla-v1")
    assert not ep.choose("vla", reason="continue", handoff_condition=handoff)
    ep.add_evidence(evidence(ep, "vla_handoff_ready", "supported", skill="vla-v1"))
    assert ep.choose("vla", reason="continue", handoff_condition=handoff)
    assert ep.snapshot()["phase"] == "awaiting_outcome"


def test_attempt_budget_and_unexecuted_action():
    ep = init(budget=1)
    assert ep.choose("observe", reason="search")
    ep.record_outcome(disposition="not_executed")
    assert ep.snapshot()["attempts"] == 0
    assert ep.choose("observe", reason="retry")
    ep.record_outcome(disposition="executed", control_success=False)
    ep.observe("frame-1")
    ep.verify()
    assert not ep.choose("observe", reason="budget exhausted")
    assert ep.choose("stop", reason="budget exhausted, outcome unknown")
    assert ep.phase == "stopped"


def test_evidence_must_be_from_current_observation_and_episode():
    ep = init()
    wrong = evidence(ep, "bound", "supported").model_copy(update={"episode_id": "other"})
    with pytest.raises(ValueError, match="Cross-episode"):
        ep.add_evidence(wrong)
    wrong_ref = evidence(ep, "bound", "supported").model_copy(update={"observation_refs": ("old",)})
    with pytest.raises(ValueError, match="current observation"):
        ep.add_evidence(wrong_ref)


def test_reused_observation_reference_cannot_stand_in_for_post_action_observation():
    ep = init()
    assert ep.choose("observe", reason="new view")
    ep.record_outcome(disposition="executed")
    with pytest.raises(ValueError, match="distinct reference"):
        ep.observe("frame-0")
    assert ep.phase == "awaiting_observation"
    ep.observe("frame-1")
    ep.verify()
    assert ep.phase == "ready"
