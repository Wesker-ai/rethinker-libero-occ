import hashlib, json
from datetime import datetime, timezone
from types import SimpleNamespace
import pytest
from PIL import Image
from experience_memory.evidence_priority import combine_priority
from experience_memory.visual_history import (
    load_visual_history,
    MARKER,
    KIND,
    ANNOTATION_AUDIT_MARKER,
)
from experience_memory.visual_history import OUTCOME_AUDIT_MARKER, outcome_audit_id


def memory_fixture(tmp_path):
    annotations = []
    for i in (0, 1):
        path = tmp_path / f"frame{i}.png"
        Image.new("RGB", (20, 20), "red").save(path)
        annotations.append(
            {
                "candidate_id": "C0",
                "camera": "wrist",
                "time_index": i,
                "file": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    docs = {}
    for name, value in (("failure", False), ("success", True)):
        record = {
            "record_kind": KIND,
            "source_episode": name,
            "review": combine_priority(
                value,
                None,
                [
                    {
                        "window": 0,
                        "analysis": {"candidates": [{"appearance": "dark object"}]},
                        "annotations": annotations,
                    }
                ],
            ),
        }
        docs["priority-review-" + name] = {
            "metadata": {"record_kind": KIND},
            "text": MARKER + json.dumps(record),
        }

    class Memory:
        reader = SimpleNamespace(
            recall=lambda *a, **kw: {
                "results": [{"document_id": k} for k in docs],
                "source_facts": {},
            }
        )

        def _linked_document_fact(self, doc, *args):
            return docs[doc]

    return Memory(), annotations


def load(memory, tmp_path, episode="current"):
    return load_visual_history(
        memory,
        query="milk",
        episode_id=episode,
        decision_at=datetime.now(timezone.utc),
        artifact_root=tmp_path,
    )


def test_success_failure_counterexamples_and_adjacent_annotated_images_are_hydrated(tmp_path):
    memory, _ = memory_fixture(tmp_path)
    cards, images, audit = load(memory, tmp_path)
    assert [c["recorded_task_state"]["success"] for c in cards] == [False, True]
    assert len(images) == 4 and all(c["annotated_adjacent_pair_provided"] for c in cards)
    assert all("HISTORICAL ONLY" in im["label"] for im in images)
    assert all(c["action_authorized"] is False for c in cards)
    assert audit["document_reads"] == 2


def test_tampered_annotation_is_not_provided_as_visual_history(tmp_path):
    memory, annotations = memory_fixture(tmp_path)
    from pathlib import Path

    Path(annotations[0]["file"]).write_bytes(b"tampered")
    cards, images, audit = load(memory, tmp_path)
    assert len(cards) == 2 and images == []
    assert len(audit["rejected"]) == 2
    assert all(not c["annotated_adjacent_pair_provided"] for c in cards)


def test_current_episode_is_excluded_and_history_budget_is_bounded(tmp_path):
    memory, _ = memory_fixture(tmp_path)
    cards, _, _ = load(memory, tmp_path, episode="failure")
    assert len(cards) == 1 and cards[0]["recorded_task_state"]["success"] is True
    with pytest.raises(ValueError):
        load_visual_history(
            memory,
            query="milk",
            episode_id="now",
            decision_at=datetime.now(timezone.utc),
            artifact_root=tmp_path,
            max_documents=5,
        )


def test_visual_model_claim_is_not_promoted_to_strong_controller_success(tmp_path):
    memory, _ = memory_fixture(tmp_path)
    original = memory._linked_document_fact

    def altered(doc, *args):
        fact = original(doc, *args).copy()
        data = json.loads(fact["text"][len(MARKER) :])
        data["review"]["recorded_task_state"]["source"] = "model_guess"
        fact["text"] = MARKER + json.dumps(data)
        return fact

    memory._linked_document_fact = altered
    cards, images, audit = load(memory, tmp_path)
    assert cards == [] and images == [] and len(audit["rejected"]) == 2


def test_source_linked_annotation_rejection_blocks_overlay_but_keeps_task_outcomes(tmp_path):
    memory, annotations = memory_fixture(tmp_path)
    original = memory._linked_document_fact

    def with_audit(doc, *args):
        if doc.startswith("annotation-audit-"):
            return {
                "metadata": {"record_kind": "visual_annotation_audit"},
                "text": ANNOTATION_AUDIT_MARKER
                + json.dumps(
                    {
                        "source_document_id": "priority-review-" + doc[len("annotation-audit-") :],
                        "revoked_annotation_hashes": [annotations[0]["sha256"]],
                    }
                ),
            }
        return original(doc, *args)

    memory._linked_document_fact = with_audit
    cards, images, audit = load(memory, tmp_path)
    assert [c["recorded_task_state"]["success"] for c in cards] == [False, True]
    assert images == [] and len(audit["rejected"]) == 2


def test_reviewed_wrong_object_failure_supersedes_generic_failure_for_same_task(tmp_path):
    memory, _ = memory_fixture(tmp_path)
    original = memory._linked_document_fact
    event = "reviewed:step:0"
    reviewed_source = (
        "priority-review-" + hashlib.sha256((event + ":prioritized-review").encode()).hexdigest()
    )
    companion = outcome_audit_id(reviewed_source)
    task = "pick up the milk and place it in the basket"
    memory.reader.recall = lambda *args, **kwargs: {
        "results": [
            {"document_id": "priority-review-failure"},
            {"document_id": "vm-event-reviewed", "metadata": {"event_id": event}},
        ]
    }

    def linked(doc, *args):
        if doc == reviewed_source:
            return original("priority-review-failure", *args)
        if doc == companion:
            return {
                "metadata": {"record_kind": "visual_execution_outcome_audit"},
                "text": OUTCOME_AUDIT_MARKER
                + json.dumps(
                    {
                        "source_document_id": reviewed_source,
                        "task_instruction": task,
                        "failure_mode": "wrong_object_transport",
                        "reviewer": "assistant_visual_and_evaluator_diagnostic_review",
                        "observed_result": "Book moved; milk stayed put.",
                        "non_target": "black book",
                        "counterexample_document_id": "priority-review-success",
                    }
                ),
            }
        return original(doc, *args)

    memory._linked_document_fact = linked
    kwargs = dict(
        query="milk",
        episode_id="current",
        decision_at=datetime.now(timezone.utc),
        artifact_root=tmp_path,
    )
    cards, images, _ = load_visual_history(memory, task_instruction=task, **kwargs)
    assert [c["recorded_task_state"]["success"] for c in cards] == [False, True]
    assert cards[0]["reviewed_execution_outcome"]["source_document_id"] == companion
    assert cards[0]["route_preference"]["prefer"] == "graspnet_intervene"
    assert cards[0]["action_authorized"] is False
    assert len(images) == 2 and not cards[0]["annotated_adjacent_pair_provided"]
    other, _, _ = load_visual_history(memory, task_instruction="open the drawer", **kwargs)
    assert "route_preference" not in other[0]
