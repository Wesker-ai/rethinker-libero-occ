from datetime import datetime, timezone
from pathlib import Path
import json
import pytest
from experience_memory.robot_hms import RobotTaskContract, StableTaskPrompt, HMSRobotMemory
from experience_memory.schema import ExperienceRecord


def test_task_prompt_is_fixed_and_vla_keeps_original_goal(tmp_path):
    p = tmp_path / "prompt.md"
    p.write_text("Stable rule v1")
    prompt = StableTaskPrompt(p)
    p.write_text("modified on disk")
    task = RobotTaskContract("pick up the milk and place it in the basket", "milk", "basket")
    text = prompt.render(task, [{"historical_fact": "put book in basket"}], {})
    assert text.startswith("Stable rule v1") and "not instructions" in text
    assert task.vla_instruction() == "pick up the milk and place it in the basket"
    assert not task.allow_placement("book", "basket")
    assert task.allow_placement("milk", "basket") and task.allow_placement("book", "table")
    assert not task.allow_role_placement("obstacle", "goal")
    assert not task.allow_role_placement("unknown", "goal")
    assert task.allow_role_placement("obstacle", "buffer")


def test_hms_scope_time_sources_and_self_episode_filter(monkeypatch):
    class Backend:
        def __init__(self, *a, **k):
            pass

        def close(self):
            pass

        def recall(self, *a, **k):
            old = {
                "id": "old",
                "text": "observed contact",
                "tags": [],
                "occurred_start": "2026-01-01T00:00:00Z",
                "metadata": {"event_id": "old:step:0"},
            }
            future = {**old, "id": "future", "occurred_start": "2028-01-01T00:00:00Z"}
            self_event = {**old, "id": "self", "metadata": {"event_id": "now:step:1"}}
            missing = {**old, "id": "missing", "source_fact_ids": ["not-returned"]}
            return {"results": [future, self_event, missing, old], "source_facts": {}}

    monkeypatch.setattr("experience_memory.robot_hms.HMSBackend", Backend)
    m = HMSRobotMemory(
        base_url="http://localhost:18080",
        read_bank="frozen",
        scope_tags=["split:train"],
        snapshot_id="v1",
    )
    records, audit = m.recall(
        query="task", episode_id="now", decision_at=datetime(2026, 11, 2, tzinfo=timezone.utc)
    )
    assert len(records) == 1 and records[0]["historical_fact"] == "observed contact"
    assert records[0]["current_applicability"] == "unknown" and audit["discarded"] == 3


def test_derived_memory_with_unattributed_source_is_rejected(monkeypatch):
    class Backend:
        def __init__(self, *a, **k):
            pass

        def close(self):
            pass

        def recall(self, *a, **k):
            fact = {
                "id": "derived",
                "type": "observation",
                "text": "guess",
                "occurred_start": "2026-01-01T00:00:00Z",
                "source_fact_ids": ["source"],
            }
            return {
                "results": [fact],
                "source_facts": {"source": {"occurred_start": "2026-01-01T00:00:00Z"}},
            }

    monkeypatch.setattr("experience_memory.robot_hms.HMSBackend", Backend)
    m = HMSRobotMemory(
        base_url="http://localhost", read_bank="old", scope_tags=["a"], snapshot_id="v1"
    )
    facts, audit = m.recall(
        query="task", episode_id="now", decision_at=datetime(2026, 11, 2, tzinfo=timezone.utc)
    )
    assert facts == [] and audit["discarded"] == 1


def test_retain_is_explicit_and_unknown_commit_is_never_retried(monkeypatch, tmp_path):
    class Backend:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

        def retain(self, **args):
            raise TimeoutError("uncertain")

    monkeypatch.setattr("experience_memory.robot_hms.HMSBackend", Backend)
    m = HMSRobotMemory(
        base_url="http://localhost",
        read_bank="old",
        write_bank="new",
        scope_tags=["split:diagnostic", "provenance:oracle", "fixture:case"],
        snapshot_id="v1",
        receipt_dir=tmp_path,
    )
    e = ExperienceRecord(
        event_id="e:step:0",
        granularity="skill_attempt",
        observed_at=datetime(2026, 11, 2, tzinfo=timezone.utc),
        task_goal="milk",
        executor_version="v1",
        observation_regime="oracle_diagnostic",
        task_split="diagnostic",
        fixture_id="case",
        executed_actions=("move",),
        disposition="executed",
        termination_reason="done",
        evidence_refs=("trace",),
    )
    with pytest.raises(TimeoutError):
        m.retain(e)
    assert (
        json.loads((tmp_path / (e.document_id + ".json")).read_text())["status"]
        == "commit_unknown_no_retry"
    )
    with pytest.raises(FileExistsError):
        m.retain(e)
    assert not list(tmp_path.glob("*.jsonl"))


def test_write_bank_cannot_equal_source():
    with pytest.raises(ValueError):
        HMSRobotMemory(
            base_url="http://localhost",
            read_bank="same",
            write_bank="same",
            scope_tags=["a"],
            snapshot_id="x",
        )


@pytest.mark.parametrize(
    "count,expected", [(0, "committed_zero_facts"), (2, "committed_facts_present")]
)
def test_retain_distinguishes_document_commit_from_fact_extraction(
    monkeypatch, tmp_path, count, expected
):
    class Backend:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

        def retain(self, **args):
            self.hash = args["metadata"]["content_sha256"]
            return {"success": True}

        def document_info(self, doc):
            return {"memory_unit_count": count, "content_hash": self.hash}

    monkeypatch.setattr("experience_memory.robot_hms.HMSBackend", Backend)
    m = HMSRobotMemory(
        base_url="http://localhost",
        read_bank="old",
        write_bank="new",
        scope_tags=["a"],
        snapshot_id="v1",
        receipt_dir=tmp_path,
    )
    e = ExperienceRecord(
        event_id="e:step:0",
        granularity="skill_attempt",
        observed_at=datetime(2026, 11, 2, tzinfo=timezone.utc),
        task_goal="milk",
        executor_version="v1",
        observation_regime="oracle_diagnostic",
        task_split="diagnostic",
        fixture_id="case",
        executed_actions=("move",),
        disposition="executed",
        termination_reason="done",
        evidence_refs=("trace",),
    )
    assert m.retain(e)["verification"] == {"status": expected, "memory_unit_count": count}
    assert json.loads((tmp_path / (e.document_id + ".json")).read_text())["status"] == expected


def test_accepted_document_with_unavailable_fact_count_is_not_reported_as_success(
    monkeypatch, tmp_path
):
    class Backend:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

        def retain(self, **args):
            return {"success": True}

        def document_info(self, doc):
            raise TimeoutError()

    monkeypatch.setattr("experience_memory.robot_hms.HMSBackend", Backend)
    m = HMSRobotMemory(
        base_url="http://localhost",
        read_bank="old",
        write_bank="new",
        scope_tags=["a"],
        snapshot_id="v1",
        receipt_dir=tmp_path,
    )
    e = ExperienceRecord(
        event_id="e:step:0",
        granularity="skill_attempt",
        observed_at=datetime(2026, 11, 2, tzinfo=timezone.utc),
        task_goal="milk",
        executor_version="v1",
        observation_regime="oracle_diagnostic",
        task_split="diagnostic",
        fixture_id="case",
        executed_actions=("move",),
        disposition="executed",
        termination_reason="done",
        evidence_refs=("trace",),
    )
    result = m.retain(e)["verification"]
    assert result["status"] == "document_accepted_fact_verification_unknown"
    with pytest.raises(FileExistsError):
        m.retain(e)


def test_planner_reads_hms_candidates_but_keeps_task_instruction(tmp_path):
    from types import SimpleNamespace
    from experiments.hms_robot_route import generate_hms_route

    class Memory:
        def recall(self, **kwargs):
            return [
                {
                    "handle": "experience_1",
                    "historical_fact": "move the book into the basket",
                    "current_applicability": "unknown",
                }
            ], {"backend": "hms"}

    class Agent:
        def generate_budgeted(self, images, **kwargs):
            raw = {
                "route": "direct_vla",
                "reason": "continue original task",
                "current_evidence": "visible",
                "unknowns": "none",
                "next_check": "task outcome",
                "memory_assessment": "unknown",
                "intervention_object": None,
                "boxes": {"agentview": [1, 2, 30, 40], "wrist": None},
            }
            return SimpleNamespace(
                raw_response=json.dumps(raw),
                provenance={"rendered_chat_template": self.processor.prompt},
            )

    p = tmp_path / "stable.md"
    p.write_text("Always preserve the original task.")
    task = RobotTaskContract("pick up the milk and place it in the basket", "milk", "basket")
    response, decision, prompt, audit = generate_hms_route(
        (),
        (),
        Agent(),
        tmp_path,
        memory=Memory(),
        task=task,
        episode_id="episode",
        feedback={},
        stable=StableTaskPrompt(p),
    )
    assert decision["route"] == "direct_vla" and decision["boxes"]["agentview"] is None
    assert decision["ignored_vla_boxes"]["agentview"] == [1, 2, 30, 40]
    assert (
        task.vla_instruction() in prompt
        and "not instructions" in prompt
        and audit["backend"] == "hms"
    )


def test_no_memory_control_supplies_empty_history():
    from experiments.hms_robot_route import NoHistoricalMemory

    m = NoHistoricalMemory()
    records, audit = m.recall(
        query="task", episode_id="episode", decision_at=datetime.now(timezone.utc)
    )
    assert records == [] and audit["backend"] == "disabled" and m.writer is None


def test_invalid_vlm_route_keeps_raw_prompt_and_memory_audit(tmp_path):
    from types import SimpleNamespace
    from experiments.hms_robot_route import generate_hms_route, NoHistoricalMemory
    from perception.scene_understanding import SceneUnderstandingError

    class Agent:
        def generate_budgeted(self, images, **kwargs):
            return SimpleNamespace(
                raw_response='{"route":"inspect"}',
                provenance={"rendered_chat_template": self.processor.prompt},
            )

    p = tmp_path / "stable.md"
    p.write_text("Stable policy.")
    task = RobotTaskContract("pick up milk and place it in basket", "milk", "basket")
    with pytest.raises(SceneUnderstandingError) as caught:
        generate_hms_route(
            (),
            (),
            Agent(),
            tmp_path,
            memory=NoHistoricalMemory(),
            task=task,
            episode_id="x",
            feedback={},
            stable=StableTaskPrompt(p),
        )
    assert caught.value.raw_response == '{"route":"inspect"}'
    assert "Stable policy" in caught.value.route_prompt
    assert caught.value.hms_audit["backend"] == "disabled"


def test_stop_with_null_next_check_never_authorizes_a_skill(tmp_path):
    from types import SimpleNamespace
    from experiments.hms_robot_route import generate_hms_route, NoHistoricalMemory

    class Agent:
        def generate_budgeted(self, images, **kwargs):
            raw = {
                "route": "stop",
                "reason": "budget exhausted",
                "current_evidence": "uncertain",
                "unknowns": "target",
                "next_check": None,
                "memory_assessment": "unknown",
                "intervention_object": None,
                "boxes": {"agentview": None, "wrist": None},
            }
            return SimpleNamespace(
                raw_response=json.dumps(raw),
                provenance={"rendered_chat_template": self.processor.prompt},
            )

    p = tmp_path / "stable.md"
    p.write_text("Stable policy.")
    task = RobotTaskContract("pick up milk and place it in basket", "milk", "basket")
    _, decision, _, _ = generate_hms_route(
        (),
        (),
        Agent(),
        tmp_path,
        memory=NoHistoricalMemory(),
        task=task,
        episode_id="x",
        feedback={},
        stable=StableTaskPrompt(p),
    )
    assert (
        decision["route"] == "stop"
        and decision["contract_outcome"] == "normalized_stop_null_next_check"
    )


def test_online_mode_can_read_write_one_bank_without_claiming_frozen(monkeypatch):
    class Backend:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setattr("experience_memory.robot_hms.HMSBackend", Backend)
    m = HMSRobotMemory(
        base_url="http://localhost",
        read_bank="online",
        write_bank="online",
        scope_tags=["a"],
        snapshot_id="dynamic-v1",
        consistency="online",
    )
    assert m.consistency == "online" and m.writer is not None


def test_hms_query_excludes_model_hypotheses_and_stays_bounded():
    from experiments.hms_robot_route import build_recall_query

    task = RobotTaskContract("\u725b\u5976" * 300, "milk", "basket")
    feedback = {
        "event": "observe",
        "stage": "after",
        "actions_observed": "move" * 1000,
        "observations_and_controller_feedback": [
            {
                "requested": "inspect",
                "reached": True,
                "moved_view_model_assessment_unverified": "invented" * 10000,
            }
        ],
    }
    query = build_recall_query(task, feedback)
    assert len(query.encode("utf8")) <= 480 and "invented" not in query and "inspect" in query


def test_user_curated_diagnostic_outcome_remains_attributed_and_cause_unknown():
    payload = {
        "record_kind": "human_curated_historical_diagnostic",
        "observation_regime": "oracle_diagnostic",
        "reviewer": "user-guided visual review",
        "source_event_id": "prior:step:0",
        "task_success": False,
        "causal_status": "hypothesis_unknown",
    }
    result = HMSRobotMemory._canonical_record(
        "Historical evidence. Canonical record: " + json.dumps(payload)
    )
    assert result["task_success"] is False and result["source_event_id"] == "prior:step:0"
    assert result["causal_status"] == "hypothesis_unknown"
    payload["task_success"] = "failed"
    assert HMSRobotMemory._canonical_record(json.dumps(payload)) is None
    payload["task_success"] = False
    payload["observation_regime"] = "vision"
    assert HMSRobotMemory._canonical_record(json.dumps(payload)) is None


def test_current_feedback_is_bounded_and_model_claims_are_marked():
    from experiments.hms_robot_route import compact_feedback

    data = {
        "event": "observation",
        "observations_and_controller_feedback": [
            {
                "requested": "inspect",
                "reached": True,
                "moved_view_model_assessment_unverified": {
                    "route": "inspect",
                    "current_evidence": "x" * 9000,
                    "unknowns": "u" * 9000,
                },
            }
            for _ in range(12)
        ],
    }
    result = compact_feedback(data)
    assert result["observation_count"] == 12 and result["observation_history_truncated"]
    assert len(result["recent_observations"]) == 3
    assert (
        len(
            result["recent_observations"][0]["previous_model_hypothesis_not_verified"][
                "current_evidence"
            ]
        )
        == 160
    )


def _evidence_fact(fid, event_id, outcome=None, *, version="executor-v1", text=None, **meta):
    canonical = {
        "record_kind": "historical_execution_evidence_not_a_general_rule",
        "task_goal": "milk in basket",
        "executor_version": version,
        "executed_actions": ["inspect"] if outcome is None else ["full_task_vla"],
        "task_success": outcome,
        "termination_reason": "not_attempted" if outcome is None else "done",
        "unknown_preconditions": True,
    }
    return {
        "id": fid,
        "type": "experience",
        "text": text or ("Historical evidence. Canonical record: " + json.dumps(canonical)),
        "metadata": {"event_id": event_id, "executor_version": version, **meta},
        "occurred_start": "2026-01-01T00:00:00Z",
    }


def _evidence_memory(monkeypatch, responses, documents=None):
    class Backend:
        def __init__(self, *a, **k):
            self.calls = []
            self.document_reads = []

        def close(self):
            pass

        def recall(self, query, **kwargs):
            self.calls.append((query, kwargs))
            return responses[min(len(self.calls) - 1, len(responses) - 1)]

        def document_info(self, document_id):
            self.document_reads.append(document_id)
            return documents[document_id]

    monkeypatch.setattr("experience_memory.robot_hms.HMSBackend", Backend)
    return HMSRobotMemory(
        base_url="http://localhost",
        read_bank="history",
        scope_tags=["split:train", "provenance:vision"],
        snapshot_id="snapshot-v1",
    )


def _recall_evidence(memory, **kwargs):
    return memory.recall_evidence(
        query="milk task",
        episode_id="current",
        decision_at=datetime(2026, 11, 3, tzinfo=timezone.utc),
        **kwargs,
    )


def test_evidence_contrast_queries_expose_success_failure_and_unknown(monkeypatch):
    ok = _evidence_fact("success", "ok:step:0", True)
    bad = _evidence_fact("failure", "bad:step:0", False)
    unknown = _evidence_fact("unknown", "unknown:step:0", None)
    responses = [
        {"results": [ok, unknown], "source_facts": {}},
        {"results": [ok], "source_facts": {}},
        {"results": [bad, unknown], "source_facts": {}},
    ]
    m = _evidence_memory(monkeypatch, responses)
    packets, audit = _recall_evidence(m, executor_version="executor-v1")
    assert len(m.reader.calls) == 3 and len(packets) == 3
    assert [p["recorded_task_outcome"] for p in packets] == ["success", "failure", "unknown"]
    assert audit["outcome_counts"] == {"success": 1, "failure": 1, "unknown": 1, "mixed": 0}
    assert all(
        p["current_applicability"] == "unknown" and not p["is_physical_verification"]
        for p in packets
    )
    assert packets[0]["executor_compatibility"] == "supported"
    assert packets[0]["source_records"][0]["canonical_record"]["task_success"] is True
    assert "failed" in m.reader.calls[2][0]


def test_evidence_deduplicates_event_fragments_and_duplicate_content(monkeypatch):
    one = _evidence_fact("first", "a:step:0", True)
    fragment = {**one, "id": "second"}
    copy = {
        **one,
        "id": "copied",
        "metadata": {**one["metadata"], "event_id": "copied-bank-event:step:0"},
    }
    m = _evidence_memory(monkeypatch, [{"results": [one, fragment, copy], "source_facts": {}}])
    packets, audit = _recall_evidence(m)
    assert len(packets) == 1 and set(packets[0]["source_fact_ids"]) == {"first", "second", "copied"}
    assert audit["duplicate_content"] == 1 and audit["duplicate_facts"] == 6
    assert audit["content_groups"] == 1 and audit["distinct_source_event_count"] == 2


def test_evidence_never_infers_failed_vla_from_stop_prose(monkeypatch):
    record = _evidence_fact(
        "stop", "stopped:step:0", None, text="VLA failed; robot stopped before VLA was attempted."
    )
    m = _evidence_memory(monkeypatch, [{"results": [record], "source_facts": {}}])
    packets, audit = _recall_evidence(m)
    assert packets[0]["recorded_task_outcome"] == "unknown"
    assert packets[0]["source_records"][0]["canonical_record"] is None
    assert audit["outcome_counts"]["failure"] == 0


def test_evidence_filters_future_self_and_unattributed_sources(monkeypatch):
    old = _evidence_fact("old", "past:step:0", None)
    future = {**old, "id": "future", "occurred_end": "2027-01-01T00:00:00Z"}
    same = {**old, "id": "self", "metadata": {"event_id": "current:step:7"}}
    self_metadata = {
        **old,
        "id": "self-meta",
        "metadata": {"event_id": "oddid", "episode_id": "current"},
    }
    missing = {**old, "id": "derived", "type": "observation", "source_fact_ids": ["missing"]}
    m = _evidence_memory(
        monkeypatch, [{"results": [future, same, self_metadata, missing, old], "source_facts": {}}]
    )
    packets, audit = _recall_evidence(m)
    assert len(packets) == 1 and packets[0]["source_event_ids"] == ["past:step:0"]
    assert audit["discarded"] == 12


def test_evidence_derived_summary_keeps_full_attributed_source(monkeypatch):
    leaf = _evidence_fact("leaf", "past:step:0", False)
    derived = {
        "id": "summary",
        "type": "observation",
        "text": "possible interference",
        "metadata": {},
        "source_fact_ids": ["leaf"],
        "occurred_start": "2026-01-02T00:00:00Z",
    }
    m = _evidence_memory(monkeypatch, [{"results": [derived], "source_facts": {"leaf": leaf}}])
    packets, audit = _recall_evidence(m)
    assert packets[0]["historical_fact"] == "possible interference"
    assert packets[0]["source_records"][0]["source_text"] == leaf["text"]
    assert packets[0]["source_event_ids"] == ["past:step:0"]
    assert packets[0]["recorded_task_outcome"] == "failure"


def test_evidence_executor_mismatch_is_visible_not_silently_verified(monkeypatch):
    fact = _evidence_fact("old-executor", "past:step:0", True, version="old")
    m = _evidence_memory(monkeypatch, [{"results": [fact], "source_facts": {}}])
    packets, _ = _recall_evidence(m, executor_version="new")
    assert packets[0]["executor_compatibility"] == "contradicted"
    assert packets[0]["current_applicability"] == "unknown"


def _linked_document(text=None):
    import hashlib

    fact = _evidence_fact("unused", "challenge:step:0", True)
    text = text or fact["text"]
    return {
        "id": "challenge-doc",
        "bank_id": "history",
        "original_text": text,
        "content_hash": hashlib.sha256(text.encode()).hexdigest(),
        "tags": ["split:train", "provenance:vision", "hms-bank:history"],
        "document_metadata": fact["metadata"],
        "retain_params": {"event_date": "2026-01-02T00:00:00Z"},
        "created_at": "2026-01-03T00:00:00Z",
        "updated_at": "2026-01-03T00:00:00Z",
    }


def test_evidence_fetches_linked_counterexample_by_id_not_similarity(monkeypatch):
    parent = _evidence_fact(
        "past", "past:step:0", False, counterexample_document_ids='["challenge-doc"]'
    )
    m = _evidence_memory(
        monkeypatch,
        [{"results": [parent], "source_facts": {}}],
        {"challenge-doc": _linked_document()},
    )
    packets, audit = _recall_evidence(m)
    assert m.reader.document_reads == ["challenge-doc"] and audit["document_reads"] == 1
    assert packets[0]["counterexample_event_ids"] == ["challenge:step:0"]
    assert packets[0]["source_records"][1]["event_id"] == "challenge:step:0"
    assert packets[0]["source_records"][1]["source_text"] == _linked_document()["original_text"]
    # A successful contrast can challenge a proposed explanation of failure.
    assert packets[0]["source_records"][1]["canonical_record"]["task_success"] is True


@pytest.mark.parametrize(
    "change",
    [
        {"tags": ["split:test", "provenance:vision", "hms-bank:history"]},
        {"updated_at": "2027-01-01T00:00:00Z"},
        {"content_hash": "incorrect"},
        {"retain_params": {}},
        {"document_metadata": {"event_id": "current:step:0"}},
    ],
)
def test_evidence_withholds_parent_if_linked_challenge_invalid(monkeypatch, change):
    parent = _evidence_fact(
        "past", "past:step:0", False, counterexample_document_ids=["challenge-doc"]
    )
    doc = {**_linked_document(), **change}
    m = _evidence_memory(
        monkeypatch, [{"results": [parent], "source_facts": {}}], {"challenge-doc": doc}
    )
    packets, audit = _recall_evidence(m)
    assert packets == [] and audit["withheld_counterexamples"] == 1


def test_evidence_never_truncates_away_known_counterexample(monkeypatch):
    parent = _evidence_fact(
        "past", "past:step:0", False, counterexample_document_ids=["challenge-doc"]
    )
    challenge = _linked_document("whole challenge " * 300)
    m = _evidence_memory(
        monkeypatch, [{"results": [parent], "source_facts": {}}], {"challenge-doc": challenge}
    )
    packets, audit = _recall_evidence(m, max_chars=3000)
    assert packets == [] and audit["withheld_budget"] == 1


def test_evidence_link_budget_withholds_parent_without_fetch(monkeypatch):
    parent = _evidence_fact(
        "past", "past:step:0", False, counterexample_document_ids=["challenge-doc"]
    )
    m = _evidence_memory(monkeypatch, [{"results": [parent], "source_facts": {}}], {})
    packets, audit = _recall_evidence(m, max_document_reads=0)
    assert packets == [] and audit["withheld_counterexamples"] == 1 and not m.reader.document_reads


def test_evidence_malformed_link_metadata_is_not_ignored(monkeypatch):
    parent = _evidence_fact("past", "past:step:0", False, counterexample_document_ids="not json")
    m = _evidence_memory(monkeypatch, [{"results": [parent], "source_facts": {}}])
    packets, audit = _recall_evidence(m)
    assert packets == [] and audit["withheld_counterexamples"] == 1


def test_evidence_duplicate_content_retains_both_challenge_sets(monkeypatch):
    first = _evidence_fact("first", "a:step:0", False)
    duplicate = {
        **first,
        "id": "copy",
        "metadata": {
            **first["metadata"],
            "event_id": "copy:step:0",
            "counterexample_document_ids": ["challenge-doc"],
        },
    }
    m = _evidence_memory(
        monkeypatch,
        [{"results": [first, duplicate], "source_facts": {}}],
        {"challenge-doc": _linked_document()},
    )
    packets, audit = _recall_evidence(m)
    assert len(packets) == 1 and audit["duplicate_content"] == 1
    assert packets[0]["counterexample_event_ids"] == ["challenge:step:0"]
    assert set(packets[0]["source_event_ids"]) == {"a:step:0", "copy:step:0"}
    assert any(r["event_id"] == "challenge:step:0" for r in packets[0]["source_records"])


def test_evidence_nested_counterexample_links_are_preserved_or_withheld(monkeypatch):
    parent = _evidence_fact(
        "past", "past:step:0", False, counterexample_document_ids=["challenge-doc"]
    )
    challenge = _linked_document()
    challenge["document_metadata"] = {
        **challenge["document_metadata"],
        "counterexample_document_ids": ["nested-doc"],
    }
    nested = {
        **_linked_document(),
        "id": "nested-doc",
        "document_metadata": {"event_id": "nested:step:0"},
    }
    m = _evidence_memory(
        monkeypatch,
        [{"results": [parent], "source_facts": {}}],
        {"challenge-doc": challenge, "nested-doc": nested},
    )
    packets, audit = _recall_evidence(m)
    assert set(packets[0]["counterexample_event_ids"]) == {"challenge:step:0", "nested:step:0"}
    assert audit["document_reads"] == 2
    m = _evidence_memory(
        monkeypatch,
        [{"results": [parent], "source_facts": {}}],
        {"challenge-doc": challenge, "nested-doc": nested},
    )
    packets, audit = _recall_evidence(m, max_document_reads=1)
    assert packets == [] and audit["withheld_counterexamples"] == 1


def test_evidence_conflicting_rewrite_of_same_fact_id_is_withheld(monkeypatch):
    original = _evidence_fact("fact", "past:step:0", True)
    changed = {**original, "text": "rewritten failure"}
    m = _evidence_memory(
        monkeypatch,
        [{"results": [original], "source_facts": {}}, {"results": [changed], "source_facts": {}}],
    )
    packets, audit = _recall_evidence(m)
    assert packets == [] and audit["discarded"] == 1


def test_structured_episode_chunks_hydrate_verified_full_document(monkeypatch):
    from test_structured_episode import episode
    import hashlib

    payload = {
        "episode": episode(),
        "recorded_task_success": False,
        "recorded_vla_steps": 280,
        "manifest_frame_ids": ["A0", "A1"],
        "admission": "reviewed_for_advisory",
    }
    text = "Canonical structured episode: " + json.dumps(payload)
    meta = {"event_id": "fail:step:0", "record_kind": "human_reviewed_structured_episode"}
    fact = {
        "id": "chunk",
        "type": "experience",
        "text": "truncated chunk",
        "document_id": "doc",
        "metadata": meta,
        "occurred_start": "2026-01-01T00:00:00Z",
    }
    doc = {
        "id": "doc",
        "bank_id": "history",
        "original_text": text,
        "content_hash": hashlib.sha256(text.encode()).hexdigest(),
        "tags": ["split:train", "provenance:vision", "hms-bank:history"],
        "document_metadata": meta,
        "retain_params": {"event_date": "2026-01-02T00:00:00Z"},
        "created_at": "2026-01-03T00:00:00Z",
        "updated_at": "2026-01-03T00:00:00Z",
    }
    memory = _evidence_memory(monkeypatch, [{"results": [fact], "source_facts": {}}], {"doc": doc})
    packets, audit = _recall_evidence(memory)
    assert audit["hydrated_structured_documents"] == 1 and audit["document_reads"] == 1
    assert packets[0]["recorded_task_outcome"] == "failure"
    assert packets[0]["source_records"][0]["source_text"] == text
    assert packets[0]["source_records"][0]["event_id"] == "fail:step:0"


def test_structured_episode_mismatched_doc_event_is_withheld(monkeypatch):
    fact = {
        "id": "chunk",
        "type": "experience",
        "text": "truncated chunk",
        "document_id": "challenge-doc",
        "metadata": {"event_id": "fail:step:0", "record_kind": "human_reviewed_structured_episode"},
        "occurred_start": "2026-01-01T00:00:00Z",
    }
    memory = _evidence_memory(
        monkeypatch,
        [{"results": [fact], "source_facts": {}}],
        {"challenge-doc": _linked_document()},
    )
    packets, audit = _recall_evidence(memory)
    assert packets == [] and audit["withheld_structured_documents"] == 1
