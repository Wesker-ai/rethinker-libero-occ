"""Runtime evidence isolation and decision-boundary tests, with no model/GPU calls."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from experience_memory.robot_hms import RobotTaskContract
from experience_memory.robot_thinker_runtime import (
    RobotThinkerRuntime,
    planner_advice_contract,
    state_version,
    validate_planner_advice_use,
)


TASK = RobotTaskContract("pick up the milk and place it in the basket", "milk", "basket")
IMAGES = (SimpleNamespace(sha256="same-front-frame"), SimpleNamespace(sha256="same-wrist-frame"))
HISTORY = [
    {
        "evidence_id": "history-1",
        "source_event_ids": ["previous:step:1"],
        "source_fact_ids": ["fact-1"],
        "historical_fact": "A prior attempt stopped before VLA was called.",
    }
]


class Memory:
    snapshot_id = "fixed-v1"

    def __init__(self, history=None):
        self.history = deepcopy(HISTORY if history is None else history)
        self.calls = []

    def recall_evidence(self, **kwargs):
        self.calls.append(kwargs)
        return deepcopy(self.history), {"backend": "fake-hms", "retrieved": len(self.history)}


class Model:
    def __init__(self):
        self.requests = []

    def __call__(self, messages, schema):
        request = json.loads(messages[-1]["content"].split("\n", 1)[1])
        self.requests.append(request)
        return json.dumps(
            {
                "state_version": request["state_version"],
                "snapshot_id": request["snapshot_id"],
                "cards": [],
            }
        )


def feedback(**changes):
    return {
        "event": "post_observation",
        "stage": "decision",
        "observation_count": 1,
        "inspection_budget_remaining": 9,
        "available_routes": ["direct_vla", "inspect", "stop"],
        **changes,
    }


def advise(runtime, *, episode_id="current", data=None, images=IMAGES):
    return runtime.advise(
        images=images,
        task=TASK,
        episode_id=episode_id,
        feedback=feedback() if data is None else data,
        query="original task and controller feedback",
    )


def test_same_observation_reuses_advice_without_retrieval_or_model_charge():
    memory, model = Memory(), Model()
    runtime = RobotThinkerRuntime(memory, model, max_model_calls=2)
    _, first = advise(runtime)
    _, second = advise(runtime)
    assert first["model_calls"] == 1 and not first["cache_hit"]
    assert second["cache_hit"] and second["model_calls"] == 1
    assert runtime.model_calls == 1 and len(memory.calls) == len(model.requests) == 1
    assert second["action_authorized"] is False


@pytest.mark.parametrize(
    "change",
    [
        {"inspection_budget_remaining": 8},
        {"available_routes": ["direct_vla", "stop"]},
        {"stage": "after_relocation"},
        {"observation_count": 2},
    ],
)
def test_same_frame_new_budget_or_capability_invalidates_cached_advice(change):
    memory, model = Memory(), Model()
    runtime = RobotThinkerRuntime(memory, model, max_model_calls=3)
    _, before = advise(runtime)
    _, after = advise(runtime, data=feedback(**change))
    assert before["state_version"] != after["state_version"]
    assert after["cache_hit"] is False and runtime.model_calls == 2
    assert len(memory.calls) == len(model.requests) == 2
    assert model.requests[1]["available_routes"] == feedback(**change)["available_routes"]


def test_current_images_change_invalidates_even_when_feedback_unchanged():
    memory, model = Memory(), Model()
    runtime = RobotThinkerRuntime(memory, model)
    _, old = advise(runtime)
    _, new = advise(runtime, images=(SimpleNamespace(sha256="new-front"), IMAGES[1]))
    assert old["state_version"] != new["state_version"] and len(model.requests) == 2


def test_memory_snapshot_change_invalidates_same_scene_advice():
    memory, model = Memory(), Model()
    runtime = RobotThinkerRuntime(memory, model)
    _, before = advise(runtime)
    memory.snapshot_id = "fixed-v2"
    _, after = advise(runtime)
    assert not after["cache_hit"] and after["snapshot_id"] == "fixed-v2"
    assert before["snapshot_id"] == "fixed-v1" and len(model.requests) == 2


def test_no_historical_evidence_uses_zero_model_calls_and_cache_is_safe():
    memory = Memory(history=[])

    def forbidden(*args):
        pytest.fail("No historical evidence must not invoke model")

    runtime = RobotThinkerRuntime(memory, forbidden, max_model_calls=1)
    _, first = advise(runtime)
    _, second = advise(runtime)
    assert first["status"] == "no_historical_evidence" and first["model_calls"] == 0
    assert second["cache_hit"] and runtime.model_calls == 0 and len(memory.calls) == 1


def test_unknown_condition_cannot_smuggle_an_unseen_visual_absence_to_planner():
    def model(messages, schema):
        request = json.loads(messages[-1]["content"].split("\n", 1)[1])
        return json.dumps(
            {
                "state_version": request["state_version"],
                "snapshot_id": request["snapshot_id"],
                "cards": [
                    {
                        "card_id": "card1",
                        "source_event_ids": ["previous:step:1"],
                        "counterexample_event_ids": [],
                        "historical_lesson": "A dark item caused the failure.",
                        "conditions": [
                            {
                                "condition": "dark item visible",
                                "status": "unknown",
                                "evidence_ids": [],
                                "reason": "There is no dark object in the current image.",
                            }
                        ],
                        "suggested_route": "inspect",
                        "recommendation": "Check the scene.",
                        "expected_evidence": "Resolve item visibility.",
                        "alternatives": ["Other causes remain possible."],
                        "limitations": ["Past outcome does not prove causation."],
                        "on_inconclusive": "Keep unknown.",
                    }
                ],
            }
        )

    cards, audit = advise(RobotThinkerRuntime(Memory(), model))
    assert cards[0]["conditions"][0]["status"] == "unknown"
    assert (
        cards[0]["conditions"][0]["reason"]
        == "No qualified current evidence has established this condition."
    )
    assert "There is no dark object" in audit["raw_response"]
    assert audit["normalized_unknown_reasons"] == 1
    assert "cause is not established" in cards[0]["historical_lesson"]
    assert "caused the failure" in audit["raw_response"] and audit["softened_causal_claims"] == 1


def test_budget_exhaustion_retains_independent_planner_option_and_new_episode_resets():
    memory, model = Memory(), Model()
    runtime = RobotThinkerRuntime(memory, model, max_model_calls=1)
    advise(runtime)
    cards, exhausted = advise(runtime, data=feedback(inspection_budget_remaining=8))
    assert cards == [] and exhausted["status"] == "thinker_budget_exhausted"
    assert exhausted["action_authorized"] is False and len(memory.calls) == 1
    _, reset = advise(runtime, episode_id="next-episode")
    assert reset["status"] == "accepted" and reset["model_calls"] == 1
    assert model.requests[-1]["episode_id"] == "next-episode" and len(model.requests) == 2


def test_controller_result_and_model_description_keep_different_evidence_kinds():
    memory, model = Memory(), Model()
    runtime = RobotThinkerRuntime(memory, model)
    data = feedback(
        recent_observations=[
            {
                "requested": "inspect",
                "reached": True,
                "physical_restore_success": True,
                "previous_model_hypothesis_not_verified": {
                    "route": "inspect",
                    "current_evidence": "milk is grasped",
                },
            }
        ]
    )
    advise(runtime, data=data)
    evidence = model.requests[0]["current_evidence"]
    control = next(item for item in evidence if item["evidence_id"] == "current:observation:0")
    hypothesis = next(item for item in evidence if item["evidence_id"] == "current:hypothesis:0")
    assert control["kind"] == "controller_feedback" and "milk is grasped" not in control["text"]
    assert json.loads(control["text"])["reached"] is True
    assert hypothesis["kind"] == "model_hypothesis" and "milk is grasped" in hypothesis["text"]


def test_same_frame_changed_capability_does_not_reuse_unavailable_recommendation():
    memory, requests = Memory(), []

    def model(messages, schema):
        request = json.loads(messages[-1]["content"].split("\n", 1)[1])
        requests.append(request)
        return json.dumps(
            {
                "state_version": request["state_version"],
                "snapshot_id": request["snapshot_id"],
                "cards": [
                    {
                        "card_id": "prior-experience",
                        "source_event_ids": ["previous:step:1"],
                        "counterexample_event_ids": [],
                        "historical_lesson": "Observe only when another view is informative.",
                        "conditions": [
                            {
                                "condition": "Identity remains unknown",
                                "status": "unknown",
                                "evidence_ids": [],
                                "reason": "No qualified identity observation.",
                            }
                        ],
                        "suggested_route": "inspect",
                        "recommendation": "Consider an informative supported view.",
                        "expected_evidence": "A different view may distinguish identity.",
                        "alternatives": ["The original VLA may act under its own contract."],
                        "limitations": [
                            "Observation cannot create unsupported manipulation skills."
                        ],
                        "on_inconclusive": "Keep identity unknown and consider independent supported options.",
                    }
                ],
            }
        )

    runtime = RobotThinkerRuntime(memory, model)
    cards, first = advise(runtime)
    assert cards and first["status"] == "accepted"
    cards, second = advise(runtime, data=feedback(available_routes=["direct_vla", "stop"]))
    assert cards == [] and second["status"] == "rejected" and not second["cache_hit"]
    assert len(requests) == 2 and "unavailable" in second["error"]


def test_planner_reports_each_offered_card_once_and_preserves_action_payload():
    cards = [{"card_id": "a"}, {"card_id": "b"}]
    payload = {
        "route": "direct_vla",
        "expected_effect": "The original milk goal makes progress.",
        "advice_use": [
            {"card_id": "a", "disposition": "verify", "reason": "Condition unresolved."},
            {"card_id": "b", "disposition": "reject", "reason": "Different executor."},
        ],
    }
    extension = validate_planner_advice_use(payload, cards)
    assert payload == {"route": "direct_vla"}
    assert len(extension["advice_use"]) == 2 and extension["expected_effect"]
    assert 'Offered IDs: ["a", "b"]' in planner_advice_contract(cards)
    assert (
        validate_planner_advice_use({"expected_effect": "Continue task.", "advice_use": []}, [])[
            "advice_use"
        ]
        == []
    )


@pytest.mark.parametrize(
    "uses",
    [
        [],
        [{"card_id": "fabricated", "disposition": "adopt", "reason": "invented"}],
        [
            {"card_id": "a", "disposition": "adopt", "reason": "x"},
            {"card_id": "a", "disposition": "verify", "reason": "x"},
        ],
        [{"card_id": "a", "disposition": "execute", "reason": "x"}],
        [{"card_id": "a", "disposition": "adopt", "reason": ""}],
        [{"card_id": "a", "disposition": "adopt", "reason": "x", "execute_now": True}],
    ],
)
def test_planner_missing_fabricated_duplicate_or_invalid_card_assessment_rejected(uses):
    with pytest.raises((ValueError, TypeError)):
        validate_planner_advice_use(
            {"expected_effect": "Original task progress.", "advice_use": uses}, [{"card_id": "a"}]
        )


def test_state_identity_contains_only_observation_bytes_and_explicit_feedback():
    assert state_version(IMAGES, feedback()) == state_version(IMAGES, deepcopy(feedback()))
    assert state_version(IMAGES, feedback(inspection_budget_remaining=8)) != state_version(
        IMAGES, feedback()
    )
