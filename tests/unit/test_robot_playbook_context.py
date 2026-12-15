"""Pinned canonical HMS playbook consumption and next-episode REVIEW tests."""

from datetime import datetime, timezone
import json
from types import SimpleNamespace

import pytest

from experience_memory.robot_playbook_context import load_pinned_playbook, export_history_packets
from experience_memory.robot_thinker import build_thinker_request
from experience_memory.schema import ExperienceRecord
from experiments import hms_episode_review
from test_hms_playbook import Backend, NOW, source, seeded, delta, addition


def descriptor(tmp_path, store, **changes):
    path = tmp_path / "manifest.json"
    value = store.snapshot() | {"bank_id": store.backend.bank_id} | changes
    path.write_text(json.dumps(value))
    return path


def memory(store):
    return SimpleNamespace(writer=store.backend, reader=None)


def event():
    return ExperienceRecord(
        event_id="new-episode:step:0",
        granularity="episode_summary",
        observed_at=NOW,
        task_goal="Put milk into basket.",
        executor_version="observe-v1",
        observation_regime="vision",
        task_split="dev",
        executed_actions=("observe",),
        disposition="executed",
        task_success=None,
        termination_reason="agent_invalid_output_no_vla",
        evidence_refs=("new-episode/summary.json",),
    )


def test_manifest_contents_never_supply_rules_or_sources(tmp_path):
    original = seeded(tmp_path / "receipts")
    path = descriptor(
        tmp_path, original, history=[{"procedure": ["Fake move milk!"]}], sources=["fake"]
    )
    restored, audit = load_pinned_playbook(memory(original), manifest_path=path)
    assert restored.get("new-view") == original.get("new-view")
    packets, report = export_history_packets(restored)
    assert len(packets) == 1
    assert packets[0]["rule_status"] == "candidate"
    assert packets[0]["current_applicability"] == "unknown"
    assert packets[0]["action_authorized"] is False
    assert "Fake move milk" not in json.dumps(packets)
    assert report["current_physical_applicability_checked"] is False
    assert audit["latest_database_state_proven"] is False
    request = build_thinker_request(
        episode_id="next-episode",
        state_version="state-v1",
        snapshot_id=audit["manifest_sha256"],
        task_instruction="milk",
        current_evidence=[],
        history_candidates=packets,
        available_routes=["inspect", "direct_vla", "stop"],
    )
    assert request.history_candidates[0].source_records[0].event_id == "one"


def test_known_counterexample_text_is_in_same_whole_packet(tmp_path):
    original = seeded(tmp_path / "receipts")
    original.register_source(source("counter", "contradicted"), observed_at=NOW)
    original.apply(delta(), observed_at=NOW)
    packets, audit = export_history_packets(original)
    assert packets[0]["counterexample_event_ids"] == ["counter"]
    assert {"one", "counter"} == set(packets[0]["source_event_ids"])
    assert any(
        s["event_id"] == "counter" and "contradicted" in s["source_text"]
        for s in packets[0]["source_records"]
    )
    assert "counter-evidence" in packets[0]["historical_fact"]
    assert audit["included_rules"][0]["revision"] == "v2"


def test_suspended_rules_do_not_export_procedure(tmp_path):
    original = seeded(tmp_path / "receipts")
    original.register_source(source("counter", "contradicted"), observed_at=NOW)
    original.apply(delta(operation="suspend"), observed_at=NOW)
    packets, audit = export_history_packets(original)
    assert packets == []
    assert audit["omitted_rules"] == [{"rule_id": "new-view", "reason": "suspended"}]


def test_tight_budget_omits_whole_rule_instead_of_dropping_exceptions(tmp_path):
    original = seeded(tmp_path / "receipts")
    packets, audit = export_history_packets(original, max_chars=100)
    assert packets == []
    assert audit["omitted_rules"][0]["reason"] == "whole_packet_exceeds_budget"
    assert export_history_packets(original, max_rules=0)[0] == []


def test_bank_mismatch_cannot_fall_back_to_local_manifest(tmp_path):
    original = seeded(tmp_path / "receipts")
    path = descriptor(tmp_path, original, bank_id="other-bank")
    with pytest.raises(ValueError, match="bank"):
        load_pinned_playbook(memory(original), manifest_path=path)


def test_manifest_fingerprint_depends_only_on_actual_bank_and_document_ids(tmp_path):
    original = seeded(tmp_path / "receipts")
    path = descriptor(tmp_path, original)
    first = load_pinned_playbook(memory(original), manifest_path=path)[1]
    value = json.loads(path.read_text())
    value["document_ids"].reverse()
    value["history"] = ["untrusted changed local history"]
    path.write_text(json.dumps(value))
    second = load_pinned_playbook(memory(original), manifest_path=path)[1]
    assert first["manifest_sha256"] == second["manifest_sha256"]


def test_environment_descriptor_and_explicit_pinned_docs(tmp_path, monkeypatch):
    original = seeded(tmp_path / "receipts")
    path = descriptor(tmp_path, original)
    monkeypatch.setenv("HMS_PLAYBOOK_MANIFEST", str(path))
    assert load_pinned_playbook(memory(original))[0].get("new-view").contract.revision == "v1"
    assert (
        load_pinned_playbook(
            memory(original), pinned_documents=original.snapshot()["document_ids"]
        )[0]
        is not None
    )


def test_review_restores_old_rule_and_sources_then_restricts_with_new_unknown(
    tmp_path, monkeypatch
):
    original = seeded(tmp_path / "old-receipts")
    path = descriptor(tmp_path, original)
    seen = []

    def model(prompt, schema):
        seen.append(prompt)
        return {
            "summary": "The new outcome remains inconclusive.",
            "deltas": [
                delta(
                    "new-episode:step:0",
                    "unknown",
                    citations=[
                        {
                            "event_id": "new-episode:step:0",
                            "evidence_id": "new-episode:step:0:cause_unknown",
                            "use": "unknown",
                        }
                    ],
                )
            ],
        }

    monkeypatch.setattr(hms_episode_review, "local_qwen_review", model)
    result = hms_episode_review.review_episode(
        memory(original), event(), vla_steps=0, output_dir=tmp_path / "new", manifest_path=path
    )
    assert result["status"] == "completed"
    assert result["committed"] == [{"rule_id": "new-view", "revision": "v2"}]
    assert result["selected_rule_ids"] == ["new-view"]
    assert set(result["selected_source_event_ids"]) == {"one", "new-episode:step:0"}
    packet = json.loads(seen[0].split("\n", 1)[1])
    new_source = next(s for s in packet["sources"] if s["event_id"] == event().event_id)
    assert json.loads(new_source["payload_json"])["vla_attempted"] is False
    again, audit = load_pinned_playbook(
        memory(original), manifest_path=tmp_path / "new/playbook_manifest.json"
    )
    assert again.get("new-view").parent_revision == "v1"
    assert again.get("new-view").contract.counterexample_ids == ()
    packets, _ = export_history_packets(again)
    assert "new-episode:step:0" in packets[0]["source_event_ids"]


def test_failed_review_still_publishes_confirmed_source_manifest(tmp_path, monkeypatch):
    backend = Backend()
    monkeypatch.setattr(hms_episode_review, "local_qwen_review", lambda *_: "invalid JSON")
    result = hms_episode_review.review_episode(
        SimpleNamespace(writer=backend, reader=None),
        event(),
        vla_steps=0,
        output_dir=tmp_path / "new",
    )
    assert result["status"] == "failed_no_rule_activated"
    assert result["committed"] == []
    descriptor = json.loads((tmp_path / "new/playbook_manifest.json").read_text())
    assert len(descriptor["document_ids"]) == 1
    assert descriptor["bank_id"] == backend.bank_id
    restored, _ = load_pinned_playbook(
        SimpleNamespace(writer=backend), manifest_path=tmp_path / "new/playbook_manifest.json"
    )
    assert restored.snapshot()["history"] == []
    assert restored.snapshot()["sources"][0]["event_id"] == event().event_id
    audit = json.loads(open(result["review_audits"][0]).read())
    assert audit["raw_response"] == "invalid JSON"


def test_no_manifest_no_history_and_descriptor_bounds(tmp_path, monkeypatch):
    monkeypatch.delenv("HMS_PLAYBOOK_MANIFEST", raising=False)
    s, audit = load_pinned_playbook(SimpleNamespace())
    assert s is None
    assert audit["status"] == "no_pinned_playbook"
    assert export_history_packets(None)[0] == []
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"document_ids": ["same", "same"]}))
    with pytest.raises(ValueError, match="document list"):
        load_pinned_playbook(SimpleNamespace(), manifest_path=path)


def test_review_partial_transport_failure_keeps_committed_rule_and_manifest(tmp_path, monkeypatch):
    backend = Backend()
    retain = backend.retain

    def fail_third_write(**kwargs):
        if len(backend.calls) == 2:
            backend.fail_write = True
        return retain(**kwargs)

    backend.retain = fail_third_write
    additions = []
    for name in ("first-rule", "second-rule"):
        proposal = addition().model_dump(mode="json")
        proposal["rule"]["contract"]["experience_id"] = name
        proposal["rule"]["contract"]["source_event_ids"] = [event().event_id]
        proposal["rule"]["citations"] = [
            {
                "event_id": event().event_id,
                "evidence_id": event().event_id + ":cause_unknown",
                "use": "unknown",
            }
        ]
        additions.append(proposal)
    monkeypatch.setattr(
        hms_episode_review,
        "local_qwen_review",
        lambda *_: {"summary": "Two conditional candidates.", "additions": additions},
    )
    result = hms_episode_review.review_episode(
        SimpleNamespace(writer=backend, reader=None),
        event(),
        vla_steps=0,
        output_dir=tmp_path / "new",
    )
    assert result["status"] == "failed_after_partial_commits"
    assert result["committed"] == [{"rule_id": "first-rule", "revision": "v1"}]
    descriptor = json.loads((tmp_path / "new/playbook_manifest.json").read_text())
    assert len(descriptor["document_ids"]) == 2
    restored, _ = load_pinned_playbook(
        SimpleNamespace(writer=backend), manifest_path=tmp_path / "new/playbook_manifest.json"
    )
    assert restored.get("first-rule").status == "candidate"
    with pytest.raises(KeyError):
        restored.get("second-rule")
