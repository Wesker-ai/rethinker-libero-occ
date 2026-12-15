"""End-of-episode REVIEW using the local Qwen service and canonical HMS records."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import requests

from experience_memory.hms_playbook import (
    HMSPlaybookStore,
    execution_review_facts,
    build_review_prompt,
)
from experience_memory.verified_playbook import make_source, SourceEvent
from experience_memory.transfer_schema import ConditionEvidence, ConditionKey
from experience_memory.robot_playbook_context import resolve_pinned_playbook


def local_qwen_review(prompt, schema):
    response = requests.post(
        os.environ.get("RETHINKER_REVIEW_URL", "http://127.0.0.1:18081/v1/chat/completions"),
        json={
            "model": os.environ.get("RETHINKER_REVIEW_MODEL", "local-qwen3-vl-8b-instruct"),
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "robot_review", "schema": schema},
            },
            "max_tokens": 2048,
        },
        timeout=(10, 300),
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def _save_manifest(store, output_dir):
    # This file is a release descriptor and audit snapshot. On a future load only
    # bank_id/document_ids select data; source/rule contents are reread from HMS.
    snapshot = store.snapshot() | {"bank_id": store.backend.bank_id}
    path = Path(output_dir) / "playbook_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2))
    os.replace(tmp, path)
    return snapshot


def _history_source_candidates(memory, event, historical_packets):
    """Use declared structured provenance only; never classify outcomes from prose."""
    if historical_packets is None:
        audits = getattr(getattr(memory, "_robot_thinker", None), "audits", [])
        historical_packets = (
            (audits[-1].get("request") or {}).get("history_candidates", []) if audits else []
        )
    if not isinstance(historical_packets, (tuple, list)):
        raise ValueError("historical_packets must be a bounded sequence")
    if len(historical_packets) > 8:
        raise ValueError("historical packet count exceeds ADVISE budget")
    episode_id = event.event_id.split(":step:", 1)[0]
    groups = {}
    omitted = []
    text_chars = 0
    for packet in historical_packets:
        if not isinstance(packet, dict):
            continue
        declared = set(packet.get("source_event_ids") or ()) | set(
            packet.get("counterexample_event_ids") or ()
        )
        for record in packet.get("source_records") or ():
            if not isinstance(record, dict):
                continue
            eid = record.get("event_id")
            text = record.get("source_text")
            if (
                not isinstance(eid, str)
                or not eid.strip()
                or eid not in declared
                or eid.split(":step:", 1)[0] == episode_id
            ):
                omitted.append(
                    {
                        "event_id": eid if isinstance(eid, str) else None,
                        "reason": "unattributed_or_current_episode",
                    }
                )
                continue
            if not isinstance(text, str) or not text.strip() or len(text) > 12000:
                omitted.append({"event_id": eid, "reason": "missing_or_oversized_source_text"})
                continue
            candidate = text.split("Canonical record: ", 1)[-1].strip()
            try:
                structured = json.loads(candidate)
            except (TypeError, ValueError):
                structured = None
            # Metadata/canonical_record may have been removed by ADVISE's typed
            # packet builder; the preserved structured original is authoritative
            # for its declaration only, not the correctness of its claims.
            regime = structured.get("observation_regime") if isinstance(structured, dict) else None
            metadata = record.get("metadata") or {}
            stated_meta = metadata.get("observation_regime") if isinstance(metadata, dict) else None
            if regime != event.observation_regime or (
                stated_meta is not None and stated_meta != regime
            ):
                omitted.append({"event_id": eid, "reason": "missing_or_mismatched_declared_regime"})
                continue
            version = structured.get("executor_version")
            if not isinstance(version, str) or not version.strip():
                version = "historical_executor_unverified"
            payload = {"source_text": text, "fact_id": record.get("fact_id")}
            group = groups.setdefault(
                eid, {"records": [], "versions": set(), "counterexamples": set()}
            )
            if eid in (packet.get("source_event_ids") or ()):
                group["counterexamples"].update(packet.get("counterexample_event_ids") or ())
            if payload not in group["records"]:
                if text_chars + len(text) > 8000:
                    omitted.append({"event_id": eid, "reason": "whole_historical_text_budget"})
                    continue
                group["records"].append(payload)
                group["versions"].add(version)
                text_chars += len(text)
    sources = []
    for eid, group in groups.items():
        if not group["records"]:
            continue
        if len(group["versions"]) != 1:
            omitted.append({"event_id": eid, "reason": "conflicting_declared_executor_versions"})
            continue
        past_episode = eid.split(":step:", 1)[0]
        sources.append(
            make_source(
                event_id=eid,
                episode_id=past_episode,
                source_group_id=past_episode,
                observation_regime=event.observation_regime,
                producer_audited=False,
                event_payload={
                    "record_kind": "unverified_historical_source_text",
                    "records": group["records"],
                    "known_counterexample_event_ids": sorted(group["counterexamples"]),
                    "observation_regime": event.observation_regime,
                    "executor_version": next(iter(group["versions"])),
                    "outcome_inferred_from_prose": False,
                    "causal_explanation": "unknown; raw history is context, not current physical truth",
                },
                evidence=(
                    ConditionEvidence(
                        evidence_id=eid + ":historical_cause_unknown",
                        episode_id=past_episode,
                        key=ConditionKey(
                            predicate="interference_cause_established",
                            entities=("task_scene",),
                            skill_version=next(iter(group["versions"])),
                        ),
                        verdict="unknown",
                        source="hypothesis",
                        observation_refs=tuple(
                            str(r["fact_id"]) for r in group["records"] if r["fact_id"]
                        )
                        or ("historical-source:" + eid,),
                        verifier_version="review_historical_context/v1",
                        observed_at_seq=0,
                        valid_through_seq=0,
                    ),
                ),
            )
        )
    return sources, {
        "offered_distinct_events": len(sources),
        "imported_event_ids": [],
        "omitted": omitted,
        "max_imported_events": 4,
        "source_claims_physically_verified": False,
    }


def review_episode(
    memory,
    event,
    *,
    vla_steps,
    output_dir,
    pinned_documents=(),
    manifest_path=None,
    execution_feedback=None,
    historical_packets=None,
):
    """Update a pinned single-writer playbook, preserving receipts on any failure.

    Even a no-op/invalid model response preserves the confirmed source manifest.
    Partial commits are identified from the canonical store, never rolled back or
    retried. Different source/write banks require an explicit migration, not an
    implicit copy of local manifest payloads.
    """
    if memory.writer is None:
        return {"status": "disabled_read_only"}
    now = datetime.now(timezone.utc)
    facts = execution_review_facts(event, vla_steps=vla_steps)
    if execution_feedback is None:
        summary_path = Path(output_dir) / "summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text())
            hand = summary.get("handoff", {})
            observations = hand.get("agent_replan", {}).get("observation_events", [])
            execution_feedback = {
                "observation_count": len(observations),
                "observations": [
                    {
                        k: o[k]
                        for k in (
                            "attempt",
                            "requested",
                            "direction",
                            "reached",
                            "physical_restore_success",
                        )
                        if k in o
                    }
                    for o in observations
                ],
                "planner_routes": [
                    d["answer"]["route"] for d in hand.get("agent_replan", {}).get("decisions", [])
                ],
                "physical_return_success": hand.get("restore_final", {}).get("success"),
            }
    if execution_feedback is not None:
        # This packet is built by the controller adapter, not by copying the
        # simulator report or the Planner's unverified descriptions.
        facts["controller_execution_feedback"] = execution_feedback
    episode_id = event.event_id.split(":step:", 1)[0]
    source = make_source(
        event_id=event.event_id,
        episode_id=episode_id,
        source_group_id=episode_id,
        event_payload=facts,
        observation_regime=event.observation_regime,
        producer_audited=False,
        evidence=(
            ConditionEvidence(
                evidence_id=event.event_id + ":cause_unknown",
                episode_id=episode_id,
                key=ConditionKey(
                    predicate="interference_cause_established",
                    entities=("task_scene",),
                    skill_version=event.executor_version,
                ),
                verdict="unknown",
                source="hypothesis",
                observation_refs=event.evidence_refs,
                verifier_version="episode_review_unknown_cause/v1",
                observed_at_seq=0,
                valid_through_seq=0,
            ),
        ),
    )
    backend, documents, pin_audit = resolve_pinned_playbook(
        memory, pinned_documents=pinned_documents, manifest_path=manifest_path
    )
    if backend is not None and backend.bank_id != memory.writer.bank_id:
        raise ValueError("REVIEW must extend the pinned write bank; explicit migration required")
    store = HMSPlaybookStore(
        memory.writer,
        receipt_dir=Path(output_dir) / "playbook_receipts",
        mode="online",
        metadata={
            "task_split": event.task_split,
            "observation_regime": event.observation_regime,
            "fixture_id": event.fixture_id or "",
        },
    )
    if documents:
        store.restore_from_hms(documents)
    doc = store.register_source(source, observed_at=now)
    _save_manifest(store, output_dir)
    snapshot = store.snapshot()
    # Two whole existing rules at most, retaining every parent source and room
    # for this episode's new evidence. No rule is selected with missing sources.
    source_ids = [event.event_id]
    rule_ids = []
    for rule_id in snapshot["latest"]:
        rule = store.get(rule_id)
        if rule.status == "suspended":
            continue
        union = list(dict.fromkeys(source_ids + list(rule.contract.source_event_ids)))
        if len(union) > 8 or len(rule_ids) >= 2:
            continue
        rule_ids.append(rule_id)
        source_ids = union
    historical_sources, history_audit = _history_source_candidates(
        memory, event, historical_packets
    )
    source_map = {
        item["event_id"]: SourceEvent.model_validate(
            {k: v for k, v in item.items() if k != "content_sha256"}
        )
        for item in snapshot["sources"]
    }
    candidates = {item.event_id: item for item in historical_sources}
    try:
        for historical in historical_sources:
            if historical.event_id in source_ids:
                continue
            required = [historical.event_id] + json.loads(historical.payload_json).get(
                "known_counterexample_event_ids", []
            )
            needed = list(dict.fromkeys(eid for eid in required if eid not in source_ids))
            if any(eid not in source_map and eid not in candidates for eid in needed):
                history_audit["omitted"].append(
                    {"event_id": historical.event_id, "reason": "missing_linked_counterexample"}
                )
                continue
            if (
                len(history_audit["imported_event_ids"]) + len(needed) > 4
                or len(source_ids) + len(needed) > 8
            ):
                history_audit["omitted"].append(
                    {"event_id": historical.event_id, "reason": "whole_history_group_count_budget"}
                )
                continue
            # Already canonical sources keep their original representation. Repeated
            # fact text must not rewrite an immutable episode under the same ID.
            selected = [source_map.get(eid) or candidates[eid] for eid in needed]
            try:
                build_review_prompt(
                    task_goal=event.task_goal,
                    sources=[source_map[eid] for eid in source_ids] + selected,
                    rules=[store.get(rid) for rid in rule_ids],
                )
            except ValueError:
                history_audit["omitted"].append(
                    {"event_id": historical.event_id, "reason": "whole_review_packet_budget"}
                )
                continue
            for item in selected:
                if item.event_id not in source_map:
                    store.register_source(item, observed_at=now)
                    source_map[item.event_id] = item
                    _save_manifest(store, output_dir)
                source_ids.append(item.event_id)
                history_audit["imported_event_ids"].append(item.event_id)
    except Exception as exc:
        snapshot = _save_manifest(store, output_dir)
        return {
            "status": "historical_source_commit_unconfirmed",
            "error_type": type(exc).__name__,
            "error": str(exc)[:500],
            "source_document_id": doc,
            "historical_context": history_audit,
            "review_called": False,
            "committed": [],
            "manifest": snapshot,
            "write_policy": "unconfirmed source not activated; no automatic retry",
        }
    old_revisions = dict(snapshot["latest"])
    try:
        result = store.review(
            local_qwen_review,
            task_goal=event.task_goal,
            source_event_ids=source_ids,
            rule_ids=rule_ids,
            observed_at=now,
        )
        result.update(
            status="completed",
            source_document_id=doc,
            pinned_playbook=pin_audit,
            selected_rule_ids=rule_ids,
            selected_source_event_ids=source_ids,
            historical_context=history_audit,
            causal_validation="unknown; only candidate additions or local restrictions permitted",
        )
    except Exception as exc:
        after = store.snapshot()
        committed = [
            {"rule_id": rid, "revision": revision}
            for rid, revision in after["latest"].items()
            if old_revisions.get(rid) != revision
        ]
        result = {
            "status": ("failed_after_partial_commits" if committed else "failed_no_rule_activated"),
            "error_type": type(exc).__name__,
            "error": str(exc)[:500],
            "source_document_id": doc,
            "committed": committed,
            "pinned_playbook": pin_audit,
            "selected_rule_ids": rule_ids,
            "selected_source_event_ids": source_ids,
            "historical_context": history_audit,
            "review_audits": [
                str(p)
                for p in sorted((Path(output_dir) / "playbook_receipts").glob("review-*.json"))
            ],
        }
    finally:
        snapshot = _save_manifest(store, output_dir)
    result["manifest"] = snapshot
    return result
