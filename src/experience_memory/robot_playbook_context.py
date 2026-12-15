"""Read pinned rule versions from canonical HMS documents for the next episode.

The local manifest selects document IDs and a bank, never supplies rule contents.
Selection below is bounded deterministic packing, not learned relevance ranking.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from experience_memory.hms_playbook import HMSPlaybookStore


def _json(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def resolve_pinned_playbook(memory, *, manifest_path=None, pinned_documents=(), bank_id=None):
    """Fetch a complete pinned source/revision chain from its matching HMS bank.

    A JSON manifest is only a document-ID release descriptor. No history, source,
    prompt, or rule content in that file is used as memory. Single-writer branch
    consistency is checked by HMSPlaybookStore; latest DB completeness is not.
    """
    document_ids = list(pinned_documents)
    path = manifest_path or (None if document_ids else os.environ.get("HMS_PLAYBOOK_MANIFEST"))
    if document_ids and path:
        raise ValueError("choose explicit pinned documents or a manifest path")
    if path:
        path = Path(path)
        if path.stat().st_size > 2000000:
            raise ValueError("playbook manifest exceeds descriptor budget")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or not isinstance(manifest.get("document_ids"), list):
            raise ValueError("playbook manifest requires document_ids")
        document_ids = manifest["document_ids"]
        selected_bank = manifest.get("bank_id")
        if bank_id is not None and selected_bank is not None and bank_id != selected_bank:
            raise ValueError("conflicting pinned playbook bank")
        bank_id = bank_id or selected_bank
    if not document_ids:
        return (
            None,
            [],
            {
                "status": "no_pinned_playbook",
                "document_ids": [],
                "manifest_sha256": None,
                "action_authorized": False,
            },
        )
    if (
        len(document_ids) > 80
        or any(not isinstance(x, str) or not x.strip() for x in document_ids)
        or len(document_ids) != len(set(document_ids))
    ):
        raise ValueError("invalid or oversized pinned document list")
    if bank_id is not None and (not isinstance(bank_id, str) or not bank_id.strip()):
        raise ValueError("invalid pinned playbook bank")
    candidates = []
    for attr in ("writer", "reader"):
        backend = getattr(memory, attr, None)
        if backend is not None and backend not in candidates:
            candidates.append(backend)
    if bank_id is None:
        if not candidates:
            raise ValueError("no HMS backend for pinned playbook")
        # Explicit document IDs with no bank selector default to the write bank,
        # which is where this entrypoint publishes canonical rule documents.
        backend = candidates[0]
    else:
        backend = next((b for b in candidates if b.bank_id == bank_id), None)
        if backend is None:
            raise ValueError("pinned playbook bank does not match reader or writer")
    fingerprint = hashlib.sha256(
        _json({"bank_id": backend.bank_id, "document_ids": sorted(document_ids)}).encode()
    ).hexdigest()
    return (
        backend,
        document_ids,
        {
            "status": "loaded_pinned_manifest",
            "bank_id": backend.bank_id,
            "document_ids": document_ids,
            "manifest_sha256": fingerprint,
            "latest_database_state_proven": False,
            "action_authorized": False,
        },
    )


def load_pinned_playbook(memory, *, manifest_path=None, pinned_documents=(), bank_id=None):
    """Restore canonical content after resolving a document-ID-only descriptor."""
    backend, document_ids, audit = resolve_pinned_playbook(
        memory, manifest_path=manifest_path, pinned_documents=pinned_documents, bank_id=bank_id
    )
    if backend is None:
        return None, audit
    store = HMSPlaybookStore(backend, mode="frozen")
    store.restore_from_hms(document_ids)
    return store, audit


def export_history_packets(store, *, max_rules=2, max_chars=16000, rule_ids=None):
    """Pack whole active conditional rules and their canonical source records.

    Every linked counterexample remains in the same packet. Candidate/provisional
    status is preserved, with applicability unknown. Suspended procedures are not
    exposed. No old source event can establish a current physical condition.
    """
    if type(max_rules) is not int or not 0 <= max_rules <= 3:
        raise ValueError("max_rules must be in [0, 3]")
    if type(max_chars) is not int or max_chars < 0:
        raise ValueError("max_chars must be nonnegative")
    if store is None:
        return [], {"included_rules": [], "omitted_rules": [], "char_count": 0}
    snapshot = store.snapshot()
    source_map = {source["event_id"]: source for source in snapshot["sources"]}
    selected = list(dict.fromkeys(rule_ids if rule_ids is not None else snapshot["latest"]))
    packets, included, omitted = [], [], []
    for rule_id in selected:
        if rule_id not in snapshot["latest"]:
            omitted.append({"rule_id": rule_id, "reason": "missing_rule"})
            continue
        rule = store.get(rule_id)
        if rule.status == "suspended":
            omitted.append({"rule_id": rule_id, "reason": "suspended"})
            continue
        if len(packets) >= max_rules:
            omitted.append({"rule_id": rule_id, "reason": "rule_count_budget"})
            continue
        event_ids = list(dict.fromkeys(rule.contract.source_event_ids))
        if len(event_ids) > 8:
            omitted.append({"rule_id": rule_id, "reason": "whole_source_set_exceeds_budget"})
            continue
        compiled = store.compile_context([rule_id], max_chars=12000)
        if not compiled.text:
            omitted.append({"rule_id": rule_id, "reason": "whole_rule_exceeds_budget"})
            continue
        source_records = []
        too_large = False
        for event_id in event_ids:
            if event_id not in source_map:
                raise ValueError("canonical rule is missing a source event")
            text = _json(source_map[event_id])
            if len(text) > 12000:
                too_large = True
                break
            source_records.append({"event_id": event_id, "source_text": text, "fact_id": None})
        if too_large:
            omitted.append({"rule_id": rule_id, "reason": "whole_source_exceeds_budget"})
            continue
        packet = {
            "evidence_id": "playbook:" + rule_id + ":" + rule.contract.revision,
            "historical_fact": compiled.text,
            "source_event_ids": event_ids,
            "source_fact_ids": [],
            "counterexample_event_ids": list(
                dict.fromkeys(c.event_id for c in rule.citations if c.use == "counterexample")
            ),
            "source_records": source_records,
            "rule_id": rule_id,
            "rule_revision": rule.contract.revision,
            "rule_status": rule.status,
            "current_applicability": "unknown",
            "action_authorized": False,
        }
        if len(_json(packets + [packet])) > max_chars:
            omitted.append({"rule_id": rule_id, "reason": "whole_packet_exceeds_budget"})
            continue
        packets.append(packet)
        included.append(
            {"rule_id": rule_id, "revision": rule.contract.revision, "status": rule.status}
        )
    return packets, {
        "included_rules": included,
        "omitted_rules": omitted,
        "char_count": len(_json(packets)) if packets else 0,
        "current_physical_applicability_checked": False,
    }
