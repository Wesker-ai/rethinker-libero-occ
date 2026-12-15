"""HMS-backed bounded outcome/annotation memories; historical boxes never act as current boxes."""

from datetime import datetime, timezone
import hashlib, json, os
from pathlib import Path
from PIL import Image
from experience_memory.evidence_priority import WristTaskRegion, combine_priority

MARKER = "Canonical prioritized review: "
KIND = "prioritized_visual_episode_review"
ANNOTATION_AUDIT_MARKER = "Canonical annotation audit: "
OUTCOME_AUDIT_MARKER = "Canonical execution outcome audit: "


def outcome_audit_id(source_document_id):
    return "execution-outcome-audit-" + source_document_id.removeprefix("priority-review-")


def retain_execution_outcome_audit(memory, *, source_episode, record, out_dir):
    """Append reviewed execution evidence beside the original Thinker review."""
    doc = outcome_audit_id(record["source_document_id"])
    record = {**record, "reviewer": "assistant_visual_and_evaluator_diagnostic_review"}
    content = OUTCOME_AUDIT_MARKER + json.dumps(record, ensure_ascii=False)
    sha = hashlib.sha256(content.encode()).hexdigest()
    path = Path(out_dir) / "execution_outcome_audit_receipt.json"
    receipt = {"document_id": doc, "content_sha256": sha, "status": "commit_unknown_no_retry"}
    with path.open("x") as f:
        json.dump(receipt, f)
        f.flush()
        os.fsync(f.fileno())
    memory.writer.retain(
        document_id=doc,
        content=content,
        timestamp=datetime.now(timezone.utc).isoformat(),
        metadata={
            "event_id": source_episode + ":step:0:execution-outcome-audit",
            "task_split": "diagnostic",
            "observation_regime": "oracle_diagnostic",
            "fixture_id": "occ_milk_manual_grasp_20261102",
            "record_kind": "visual_execution_outcome_audit",
            "content_sha256": sha,
        },
    )
    info = memory.writer.document_info(doc)
    if info.get("content_hash") != sha:
        raise ValueError("execution outcome audit hash mismatch")
    receipt.update(status="committed", memory_unit_count=info["memory_unit_count"])
    path.write_text(json.dumps(receipt, indent=2))
    return receipt


def retain_annotation_rejection(
    memory, *, source_document_id, source_episode, annotation_hashes, reason, out_dir
):
    """Explicit diagnostic review; preserve the source and revoke only known-wrong overlays."""
    doc = "annotation-audit-" + source_document_id.removeprefix("priority-review-")
    record = {
        "record_kind": "visual_annotation_audit",
        "source_document_id": source_document_id,
        "revoked_annotation_hashes": list(annotation_hashes),
        "reason": reason,
        "reviewer": "assistant_visual_diagnostic_review",
        "scope": "annotation_identity_only_not_task_outcome",
    }
    content = ANNOTATION_AUDIT_MARKER + json.dumps(record, ensure_ascii=False)
    sha = hashlib.sha256(content.encode()).hexdigest()
    path = Path(out_dir) / "annotation_rejection_receipt.json"
    receipt = {"document_id": doc, "content_sha256": sha, "status": "commit_unknown_no_retry"}
    with path.open("x") as f:
        json.dump(receipt, f)
        f.flush()
        os.fsync(f.fileno())
    memory.writer.retain(
        document_id=doc,
        content=content,
        timestamp=datetime.now(timezone.utc).isoformat(),
        metadata={
            "event_id": source_episode + ":step:0:annotation-audit",
            "task_split": "diagnostic",
            "observation_regime": "oracle_diagnostic",
            "fixture_id": "occ_milk_manual_grasp_20261102",
            "record_kind": "visual_annotation_audit",
            "content_sha256": sha,
        },
    )
    info = memory.writer.document_info(doc)
    if info.get("content_hash") != sha:
        raise ValueError("annotation audit hash mismatch")
    receipt.update(status="committed", memory_unit_count=info["memory_unit_count"])
    path.write_text(json.dumps(receipt, indent=2))
    return receipt


def retain_visual_review(memory, review, episode_id, out_dir):
    out = Path(out_dir)
    eid = episode_id + ":step:0:prioritized-review"
    document = "priority-review-" + hashlib.sha256(eid.encode()).hexdigest()
    parsed = combine_priority(
        review["parsed"]["recorded_task_state"]["success"],
        review["endpoint"].get("analysis"),
        review["process_windows"],
    )
    record = {
        "record_kind": KIND,
        "source_episode": episode_id,
        "review_status": review["status"],
        "review": parsed,
        "endpoint_source_refs": review["endpoint"].get("source_refs", []),
        "audit_path": review["audit_path"],
        "admission": "advisory_hypotheses_require_current_scene_binding",
    }
    content = MARKER + json.dumps(record, ensure_ascii=False)
    sha = hashlib.sha256(content.encode()).hexdigest()
    path = out / "prioritized_hms_receipt.json"
    receipt = {
        "event_id": eid,
        "document_id": document,
        "content_sha256": sha,
        "status": "commit_unknown_no_retry",
    }
    with path.open("x") as f:
        json.dump(receipt, f)
        f.flush()
        os.fsync(f.fileno())
    memory.writer.retain(
        document_id=document,
        content=content,
        timestamp=datetime.now(timezone.utc).isoformat(),
        metadata={
            "event_id": eid,
            "task_split": "diagnostic",
            "observation_regime": "oracle_diagnostic",
            "fixture_id": "occ_milk_manual_grasp_20261102",
            "record_kind": KIND,
            "content_sha256": sha,
        },
    )
    info = memory.writer.document_info(document)
    if info.get("content_hash") != sha:
        raise ValueError("stored priority review hash mismatch")
    receipt.update(status="committed", memory_unit_count=info["memory_unit_count"])
    path.write_text(json.dumps(receipt, indent=2))
    return receipt


def load_visual_history(
    memory, *, query, episode_id, decision_at, artifact_root, max_documents=2, task_instruction=None
):
    if type(max_documents) is not int or not 1 <= max_documents <= 2:
        raise ValueError("one or two historical documents allowed")
    root = Path(artifact_root).resolve()
    ids = []
    audit = {
        "status": "started",
        "searches": [],
        "document_reads": 0,
        "annotation_review_reads": 0,
        "execution_audit_reads": 0,
        "rejected": [],
        "history_images": [],
        "controller_outcomes": [],
    }
    for suffix in (
        " recorded failed executions with possible interference",
        " recorded successful executions as counterexamples",
    ):
        response = memory.reader.recall(
            query + suffix,
            types=["experience", "world"],
            max_tokens=1024,
            max_source_facts_tokens=2048,
            include_source_facts=True,
        )
        audit["searches"].append({"retrieved": len(response["results"])})
        facts = list(response["results"])
        for value in (response.get("source_facts") or {}).values():
            facts.extend(value if isinstance(value, list) else [])
        for fact in facts:
            doc = fact.get("document_id")
            if isinstance(doc, str) and doc.startswith("execution-outcome-audit-"):
                doc = "priority-review-" + doc.removeprefix("execution-outcome-audit-")
            if isinstance(doc, str) and doc.startswith("vm-event-"):
                # HMS can rank the short execution event above its visual review.
                # Follow the existing episode key to the matching review document.
                event_id = (fact.get("metadata") or {}).get("event_id")
                if isinstance(event_id, str) and event_id.endswith(":step:0"):
                    review_id = event_id + ":prioritized-review"
                    doc = "priority-review-" + hashlib.sha256(review_id.encode()).hexdigest()
            if isinstance(doc, str) and doc.startswith("priority-review-") and doc not in ids:
                ids.append(doc)
    records = []
    for index in range(6):
        if index >= len(ids):
            break
        doc = ids[index]
        try:
            audit["document_reads"] += 1
            fact = memory._linked_document_fact(doc, episode_id, decision_at)
            if fact["metadata"].get("record_kind") != KIND or not fact["text"].startswith(MARKER):
                continue
            record = json.loads(fact["text"][len(MARKER) :])
            if record.get("source_episode") == episode_id or record.get("record_kind") != KIND:
                continue
            outcome = record["review"]["recorded_task_state"]
            if outcome["success"] is not None and type(outcome["success"]) is not bool:
                raise ValueError("invalid controller outcome")
            if outcome["scope"] != "original_full_task" or (
                outcome["success"] is not None and outcome["source"] != "benchmark_controller"
            ):
                raise ValueError("task outcome is not a qualified full-task controller signal")
            # Read-time projection also protects older archived review versions.
            record["review"] = combine_priority(
                outcome["success"],
                record["review"]["endpoint_comparison"].get("visual_hypothesis"),
                record["review"]["interference_evidence"]["windows"],
            )
            if outcome["success"] is False and task_instruction:
                audit["execution_audit_reads"] += 1
                try:
                    checked = memory._linked_document_fact(
                        outcome_audit_id(doc), episode_id, decision_at
                    )
                    if checked["metadata"].get(
                        "record_kind"
                    ) == "visual_execution_outcome_audit" and checked["text"].startswith(
                        OUTCOME_AUDIT_MARKER
                    ):
                        note = json.loads(checked["text"][len(OUTCOME_AUDIT_MARKER) :])
                        if (
                            note["source_document_id"] == doc
                            and note["task_instruction"] == task_instruction
                            and note["failure_mode"] == "wrong_object_transport"
                            and note["reviewer"]
                            == "assistant_visual_and_evaluator_diagnostic_review"
                            and all(
                                isinstance(note.get(key), str) and note[key].strip()
                                for key in ("observed_result", "non_target")
                            )
                        ):
                            record["execution_outcome_audit"] = note
                            counterexample = note.get("counterexample_document_id")
                            if (
                                isinstance(counterexample, str)
                                and counterexample.startswith("priority-review-")
                                and counterexample not in ids[: index + 1]
                            ):
                                if counterexample in ids:
                                    ids.remove(counterexample)
                                ids.insert(index + 1, counterexample)
                except (KeyError, ValueError, RuntimeError):
                    # A missing or unusable supplement leaves the original review available.
                    pass
            records.append((doc, record))
        except Exception as exc:
            audit["rejected"].append({"document_id": doc, "reason": str(exc)[:200]})
    # Prefer one failed and one successful source rather than repeated chunks of one run.
    ordered = []
    for value in (False, True, None):
        matches = [x for x in records if x[1]["review"]["recorded_task_state"]["success"] is value]
        ordered.extend(sorted(matches, key=lambda row: "execution_outcome_audit" not in row[1]))
    selected = []
    for row in ordered:
        state = row[1]["review"]["recorded_task_state"]["success"]
        if any(x[1]["review"]["recorded_task_state"]["success"] is state for x in selected):
            continue
        selected.append(row)
        if len(selected) >= max_documents:
            break
    cards = []
    images = []
    for doc, record in selected:
        review = record["review"]
        candidates = []
        chosen = []
        wrist_hint = None
        view_windows = review["interference_evidence"]["windows"]
        for window in view_windows:
            analysis = window.get("analysis") or {}
            hint = analysis.get("wrist_task_region")
            if wrist_hint is None:
                wrist_hint = project_wrist_hint(hint, window.get("source_refs", []))
            for candidate in analysis.get("candidates", []):
                candidates.append(candidate)
            if chosen:
                continue
            # Show one same-camera adjacent pair, never one isolated historical frame.
            groups = {}
            for annotation in window.get("annotations", []):
                groups.setdefault((annotation["candidate_id"], annotation["camera"]), []).append(
                    annotation
                )
            for group in groups.values():
                if {x["time_index"] for x in group} == {0, 1}:
                    chosen = sorted(group, key=lambda x: x["time_index"])
                    break
        if "execution_outcome_audit" in record:
            # The reviewed outcome identifies the object retrospectively. The
            # unverified model overlay from this run does not establish that identity.
            chosen = []
        if chosen:
            audit_doc = "annotation-audit-" + doc.removeprefix("priority-review-")
            audit["annotation_review_reads"] += 1
            try:
                checked = memory._linked_document_fact(audit_doc, episode_id, decision_at)
                if checked["metadata"].get(
                    "record_kind"
                ) != "visual_annotation_audit" or not checked["text"].startswith(
                    ANNOTATION_AUDIT_MARKER
                ):
                    raise ValueError("not a qualified annotation audit")
                note = json.loads(checked["text"][len(ANNOTATION_AUDIT_MARKER) :])
                if note["source_document_id"] != doc:
                    raise ValueError("annotation audit links another source")
                if any(x["sha256"] in note["revoked_annotation_hashes"] for x in chosen):
                    audit["rejected"].append(
                        {
                            "document_id": doc,
                            "reason": "annotated pair revoked by source-linked diagnostic review",
                        }
                    )
                    chosen = []
                    wrist_hint = None
            except Exception:
                # Missing review means unverified proposal, never verified identity.
                pass
        loaded = []
        try:
            for item in chosen:
                file = Path(item["file"]).resolve()
                if (
                    root not in file.parents
                    or hashlib.sha256(file.read_bytes()).hexdigest() != item["sha256"]
                ):
                    raise ValueError("historical annotation path/hash rejected")
                loaded.append(
                    {
                        "image": Image.open(file).convert("RGB"),
                        "label": f"HISTORICAL ONLY source={record['source_episode']} time={item['time_index']} camera={item['camera']}; red box is Thinker hypothesis, not a current action box",
                        "file": str(file),
                        "sha256": item["sha256"],
                    }
                )
        except Exception as exc:
            audit["rejected"].append({"document_id": doc, "reason": str(exc)[:200]})
            loaded = []
        images.extend(loaded)
        card = {
            "card_id": "visual:" + doc[-16:],
            "source_event_ids": [record["source_episode"] + ":step:0"],
            "recorded_task_state": review["recorded_task_state"],
            "endpoint_comparison": review["endpoint_comparison"],
            "historical_lesson": "Inspect possible interference against the CURRENT images. A successful source is a counterexample to inevitable failure; annotations are model hypotheses, not certified object identity or physical cause.",
            "interference_candidates": [
                {
                    k: c[k]
                    for k in ("appearance", "relation", "temporal_evidence", "uncertainty")
                    if k in c
                }
                for c in candidates[:2]
            ],
            "annotated_adjacent_pair_provided": len(loaded) == 2,
            "action_authorized": False,
        }
        if "execution_outcome_audit" in record:
            note = record["execution_outcome_audit"]
            reviewed_hint = project_wrist_hint(
                note.get("wrist_task_region"), note.get("wrist_task_region_refs", [])
            )
            if reviewed_hint:
                wrist_hint = {**reviewed_hint, "provenance": "reviewed_diagnostic"}
            card["reviewed_execution_outcome"] = {
                "source_document_id": outcome_audit_id(doc),
                "failure_mode": note["failure_mode"],
                "observed_result": note["observed_result"],
                "non_target": note["non_target"],
                "provenance": note["reviewer"],
            }
            card["route_preference"] = {
                "prefer": "graspnet_intervene",
                "when": "The current images independently show the matching non-target near the target or its approach, with a fresh box in a current camera. A view occlusion or a wrong-object risk is sufficient to propose bounded assessment.",
                "check_after": "Reobserve the resulting scene and run the unchanged original VLA task when appropriate.",
                "withhold_when": "The object is already clear, the current relation differs, or the non-target cannot be bound from a current image.",
            }
        if wrist_hint:
            card["historical_wrist_task_region"] = wrist_hint
        cards.append(card)
        audit["controller_outcomes"].append(review["recorded_task_state"])
    audit.update(
        status="loaded" if cards else "no_eligible_visual_history",
        cards=len(cards),
        reviewed_execution_cards=[c["card_id"] for c in cards if "reviewed_execution_outcome" in c],
        history_images=[{k: x[k] for k in ("file", "sha256", "label")} for x in images],
    )
    return cards, images, audit


def project_wrist_hint(hint, refs):
    if hint is None:
        return None
    try:
        region = WristTaskRegion.model_validate(hint)
        frames = region.source_refs(refs)
    except (ValueError, KeyError, TypeError):
        return None
    if region.side == "unknown":
        return None
    return {
        **region.model_dump(mode="json"),
        "camera": "wrist",
        "source_frames": [
            {key: ref.get(key) for key in ("image_id", "control_step", "phase")} for ref in frames
        ],
    }
