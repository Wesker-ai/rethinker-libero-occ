import json

import pytest

from experience_memory.robot_thinker import (
    AdviceResponse,
    BoundedThinker,
    ThinkerContractError,
    build_thinker_request,
    parse_advice,
)


def request(*, linked=False, history=True, state="state-a"):
    return build_thinker_request(
        episode_id="current",
        state_version=state,
        snapshot_id="snapshot-a",
        task_instruction="pick up the milk and place it in the basket",
        current_evidence=[
            {
                "evidence_id": "feedback:0",
                "kind": "controller_feedback",
                "text": "VLA has not been attempted.",
            },
            {
                "evidence_id": "hypothesis:0",
                "kind": "model_hypothesis",
                "text": "The book may interfere.",
            },
        ],
        history_candidates=(
            [
                {
                    "evidence_id": "past:1",
                    "historical_fact": "A prior VLA did not complete the task.",
                    "source_event_ids": ["past-failure:step:0"],
                    "source_fact_ids": ["fact-failure"],
                    "counterexample_event_ids": ["past-success:step:0"] if linked else [],
                    "metadata": {"audit": True},
                },
                {
                    "evidence_id": "past:2",
                    "historical_fact": "Another VLA completed the task with the book present.",
                    "source_event_ids": ["past-success:step:0"],
                    "source_fact_ids": ["fact-success"],
                },
            ]
            if history
            else []
        ),
        available_routes=["direct_vla", "inspect", "stop"],
    )


def response(req=None):
    req = req or request()
    return {
        "state_version": req.state_version,
        "snapshot_id": req.snapshot_id,
        "cards": [
            {
                "card_id": "check-vla",
                "source_event_ids": ["past-failure:step:0"],
                "counterexample_event_ids": ["past-success:step:0"],
                "historical_lesson": "Some past VLA attempts failed; the book was not always an obstacle.",
                "conditions": [
                    {
                        "condition": "The current book is a physical blocker",
                        "status": "unknown",
                        "evidence_ids": [],
                        "reason": "No current qualified physical evidence.",
                    }
                ],
                "suggested_route": "direct_vla",
                "recommendation": "Consider the original full task under its own skill contract.",
                "expected_evidence": "Whether execution makes task progress.",
                "alternatives": ["Pose shift may explain earlier failure."],
                "limitations": ["No evidence establishes this book as the cause."],
                "on_inconclusive": "Inspect a different view if it can distinguish the hypotheses.",
            }
        ],
    }


def test_unknown_is_advisory_and_does_not_veto_independent_vla():
    req = request(linked=True)
    parsed = parse_advice(json.dumps(response(req)), req)
    assert parsed.cards[0].applicability == "unknown"
    assert parsed.cards[0].suggested_route == "direct_vla"


@pytest.mark.parametrize(
    "field,value", [("snapshot_id", "new-snapshot"), ("state_version", "new-state")]
)
def test_stale_advice_rejected(field, value):
    raw = response()
    raw[field] = value
    with pytest.raises(ThinkerContractError, match="Stale"):
        parse_advice(json.dumps(raw), request())


@pytest.mark.parametrize("field", ["source_event_ids", "counterexample_event_ids"])
def test_fabricated_historical_source_rejected(field):
    raw = response()
    raw["cards"][0][field] = ["fabricated:step:0"]
    with pytest.raises(ThinkerContractError, match="historical source"):
        parse_advice(json.dumps(raw), request())


def test_linked_counterexample_must_be_preserved():
    raw = response()
    raw["cards"][0]["counterexample_event_ids"] = []
    with pytest.raises(ThinkerContractError, match="counterexample omitted"):
        parse_advice(json.dumps(raw), request(linked=True))


def test_unavailable_linked_counterexample_cannot_be_ignored():
    req = request(linked=True)
    req = req.model_copy(update={"history_candidates": req.history_candidates[:1]})
    with pytest.raises(ThinkerContractError, match="unavailable historical source"):
        parse_advice(json.dumps(response()), req)


def test_hydrated_counterexample_record_is_available_evidence():
    kwargs = request(linked=True).model_dump()
    kwargs["history_candidates"] = kwargs["history_candidates"][:1]
    kwargs["history_candidates"][0]["source_records"] = [
        {
            "event_id": "past-success:step:0",
            "fact_id": "success-fact",
            "source_text": "The original task succeeded with the book present.",
            "metadata": {"only_audit": True},
        }
    ]
    req = build_thinker_request(**kwargs)
    assert req.history_candidates[0].source_records[0].event_id == "past-success:step:0"
    assert parse_advice(json.dumps(response()), req).cards


@pytest.mark.parametrize("eid", ["past-failure:step:0", "invented-current"])
def test_history_cannot_establish_current_condition(eid):
    raw = response()
    raw["cards"][0]["conditions"][0].update(status="supported", evidence_ids=[eid])
    with pytest.raises(ThinkerContractError, match="current-condition evidence"):
        parse_advice(json.dumps(raw), request())


def test_model_hypothesis_is_not_current_physical_evidence():
    raw = response()
    raw["cards"][0]["conditions"][0].update(status="supported", evidence_ids=["hypothesis:0"])
    with pytest.raises(ThinkerContractError, match="hypothesis"):
        parse_advice(json.dumps(raw), request())


def test_nonunknown_needs_cited_current_evidence():
    raw = response()
    raw["cards"][0]["conditions"][0]["status"] = "contradicted"
    with pytest.raises(ThinkerContractError, match="requires current evidence"):
        parse_advice(json.dumps(raw), request())


def test_unavailable_skill_rejected():
    raw = response()
    raw["cards"][0]["suggested_route"] = "graspnet_intervene"
    with pytest.raises(ThinkerContractError, match="unavailable"):
        parse_advice(json.dumps(raw), request())


def test_duplicate_keys_and_unexpected_actions_rejected():
    with pytest.raises(ThinkerContractError, match="Duplicate JSON key"):
        parse_advice('{"state_version":"a","state_version":"b"}', request())
    raw = response()
    raw["execute_now"] = True
    with pytest.raises(ThinkerContractError, match="schema"):
        parse_advice(json.dumps(raw), request())


def test_three_card_cap_and_duplicate_card_rejected():
    raw = response()
    raw["cards"] *= 4
    with pytest.raises(ThinkerContractError, match="schema"):
        parse_advice(json.dumps(raw), request())
    raw["cards"] = raw["cards"][:2]
    with pytest.raises(ThinkerContractError, match="Duplicate card"):
        parse_advice(json.dumps(raw), request())


def test_zero_cards_valid_no_history_uses_no_model_calls():
    def forbidden(*args):
        raise AssertionError("No history should not spend a model call")

    result = BoundedThinker(forbidden).advise(request(history=False))
    assert result.cards == ()
    assert result.audit["model_calls"] == 0
    assert result.audit["status"] == "no_historical_evidence"


def test_cache_includes_state_snapshot_and_prompt_is_fixed(tmp_path):
    calls = []

    def complete(messages, schema):
        calls.append(messages)
        assert schema == AdviceResponse.model_json_schema()
        req = json.loads(messages[-1]["content"].split("\n", 1)[1])
        return json.dumps(
            {"state_version": req["state_version"], "snapshot_id": req["snapshot_id"], "cards": []}
        )

    prompt = tmp_path / "prompt.md"
    prompt.write_text("Fixed Thinker instruction")
    thinker = BoundedThinker(complete, prompt_path=prompt)
    prompt.write_text("Changed on disk")
    first = thinker.advise(request())
    cached = thinker.advise(request())
    thinker.advise(request(state="state-b"))
    assert first.audit["model_calls"] == 1 and not first.audit["cache_hit"]
    assert cached.audit["model_calls"] == 0 and cached.audit["cache_hit"]
    assert len(calls) == 2 and calls[0][0]["content"] == "Fixed Thinker instruction"


def test_invalid_output_is_retained_and_cached_without_authorization():
    calls = []

    def complete(*args):
        calls.append(True)
        return "not JSON"

    thinker = BoundedThinker(complete)
    result = thinker.advise(request())
    again = thinker.advise(request())
    assert result.cards == () and result.raw_response == "not JSON"
    assert result.audit["status"] == "rejected" and result.audit["action_authorized"] is False
    assert again.audit["cache_hit"] and len(calls) == 1


def test_valid_cards_are_marked_as_not_authorized():
    thinker = BoundedThinker(lambda *args: json.dumps(response()))
    result = thinker.advise(request())
    cards = result.planner_cards()
    assert cards[0]["action_authorized"] is False
    assert cards[0]["current_applicability"] == "unknown"
    assert cards[0]["state_version"] == "state-a"


def test_request_rejects_self_history_and_missing_real_ids():
    req = request()
    kwargs = req.model_dump()
    kwargs["history_candidates"][0]["source_event_ids"] = ["current:step:0"]
    with pytest.raises(ValueError, match="Current episode"):
        build_thinker_request(**kwargs)
    del kwargs["history_candidates"][0]["source_event_ids"]
    with pytest.raises(KeyError):
        build_thinker_request(**kwargs)


def test_packet_limit_does_not_silently_truncate_counterexamples():
    kwargs = request().model_dump()
    kwargs["history_candidates"][0]["historical_fact"] = "x" * 12001
    with pytest.raises(ValueError):
        build_thinker_request(**kwargs)
