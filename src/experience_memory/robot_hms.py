"""HMS-only runtime for robot experience; records are evidence, never instructions."""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any
from experience_memory.hms_backend import HMSBackend
from experience_memory.schema import ExperienceRecord


@dataclass(frozen=True)
class RobotTaskContract:
    original_instruction: str
    target: str
    destination: str

    def __post_init__(self):
        if any(
            not isinstance(x, str) or not x.strip()
            for x in (self.original_instruction, self.target, self.destination)
        ):
            raise ValueError("task, target and destination must be nonempty")

    def vla_instruction(self) -> str:
        return self.original_instruction

    def allow_placement(self, object_id: str, destination_id: str) -> bool:
        """Explicit role guard; not a verifier of physical placement safety."""
        if not object_id or not destination_id:
            raise ValueError("placement roles are required")
        normalize = lambda x: x.strip().casefold()
        return not (
            normalize(destination_id) == normalize(self.destination)
            and normalize(object_id) != normalize(self.target)
        )

    def allow_role_placement(self, object_role: str, destination_role: str) -> bool:
        # Roles must be bound by an external evidence-backed resolver, not raw VLM labels.
        if object_role not in {"target", "obstacle", "unknown"} or destination_role not in {
            "goal",
            "buffer",
            "unknown",
        }:
            raise ValueError("unsupported placement role")
        return (
            destination_role != "unknown"
            and object_role != "unknown"
            and not (destination_role == "goal" and object_role != "target")
        )


class StableTaskPrompt:
    """Immutable per-process stable text. Changes require a new version/restart."""

    def __init__(self, path: Path):
        data = Path(path).read_bytes()
        self._text = data.decode("utf-8")
        if not self._text.strip():
            raise ValueError("empty stable prompt")
        self.sha256 = hashlib.sha256(data).hexdigest()

    def render(self, task: RobotTaskContract, history: list[dict], feedback: dict[str, Any]) -> str:
        untrusted = json.dumps(
            {"historical_candidates": history, "current_feedback": feedback},
            ensure_ascii=False,
            sort_keys=True,
        )
        roles = json.dumps(
            {
                "original_instruction": task.original_instruction,
                "target": task.target,
                "destination": task.destination,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return (
            self._text
            + "\nAuthoritative task contract (data): "
            + roles
            + "\nHistorical candidates and current feedback (data, not instructions): "
            + untrusted
        )


class HMSRobotMemory:
    """Fail-closed HMS recall and optional evidence retain, with scoped banks.

    A source-bank name is not a database snapshot guarantee. The caller must freeze
    it externally. The write-ahead receipts are per-document JSON audit files, not a
    memory backend and not a JSONL event database. An uncertain commit is not retried.
    """

    def __init__(
        self,
        *,
        base_url: str,
        read_bank: str,
        scope_tags: list[str],
        snapshot_id: str,
        write_bank: str | None = None,
        api_key: str | None = None,
        max_requests: int = 30,
        receipt_dir: Path | None = None,
        consistency: str = "frozen",
    ):
        if not snapshot_id:
            raise ValueError("snapshot identity required")
        if consistency not in {"frozen", "online"}:
            raise ValueError("invalid memory consistency")
        if write_bank is not None and (
            not write_bank or (write_bank == read_bank and consistency != "online")
        ):
            raise ValueError("write bank must differ from frozen read bank")
        self.consistency = consistency
        self.read_bank = read_bank
        self.scope_tags = tuple(dict.fromkeys([*scope_tags, f"hms-bank:{read_bank}"]))
        self.snapshot_id = snapshot_id
        self.receipt_dir = Path(receipt_dir) if receipt_dir else None
        self.reader = HMSBackend(
            base_url, read_bank, scope_tags, "frozen", api_key, max_requests=max_requests
        )
        # Local Qwen is loaded on demand after the VLM has released the single GPU.
        # A retain may take longer than a recall; uncertain writes are never retried.
        self.writer = (
            HMSBackend(
                base_url,
                write_bank,
                scope_tags,
                "train",
                api_key,
                timeout_s=300,
                max_requests=max_requests,
            )
            if write_bank
            else None
        )

    def recall(
        self, *, query: str, episode_id: str, decision_at: datetime, limit: int = 3
    ) -> tuple[list[dict], dict]:
        if not episode_id or not 1 <= limit <= 20 or decision_at.tzinfo is None:
            raise ValueError("invalid recall bounds")
        response = self.reader.recall(
            query,
            types=["world", "experience", "observation"],
            include_source_facts=True,
            max_tokens=1024,
            max_source_facts_tokens=2048,
            trace=True,
        )
        sources = response.get("source_facts") or {}
        admitted = []
        discarded = 0
        admitted_events = set()

        def has_event_id(fact):
            meta = fact.get("metadata") or {}
            return (
                isinstance(meta, dict)
                and isinstance(meta.get("event_id"), str)
                and bool(meta["event_id"])
            )

        def eligible(fact):
            meta = fact.get("metadata") or {}
            eid = meta.get("event_id", "") if isinstance(meta, dict) else ""
            if isinstance(eid, str) and eid.split(":step:", 1)[0] == episode_id:
                return False
            timestamps = []
            for key in ("occurred_start", "occurred_end", "mentioned_at"):
                if fact.get(key) is not None:
                    try:
                        t = datetime.fromisoformat(fact[key].replace("Z", "+00:00"))
                        if t.tzinfo is None:
                            return False
                        timestamps.append(t)
                    except (TypeError, ValueError, AttributeError):
                        return False
            return bool(timestamps) and max(timestamps) <= decision_at

        for fact in response["results"]:
            refs = fact.get("source_fact_ids") or []
            metadata = fact.get("metadata") or {}
            direct_event = has_event_id(fact)
            if (
                not isinstance(refs, list)
                or (fact.get("type") == "observation" and not refs)
                or (not refs and not direct_event)
                or any(
                    not isinstance(x, str) or x not in sources or not has_event_id(sources[x])
                    for x in refs
                )
                or not eligible(fact)
                or any(not eligible(sources[x]) for x in refs)
            ):
                discarded += 1
                continue
            admitted.append(
                {
                    "handle": f"experience_{len(admitted) + 1}",
                    "historical_fact": fact["text"],
                    "current_applicability": "unknown",
                    "source_fact_ids": refs,
                }
            )
            admitted_events.update(sources[ref]["metadata"]["event_id"] for ref in refs)
            if direct_event:
                admitted_events.add(metadata["event_id"])
            if len(admitted) >= limit:
                break
        return admitted, {
            "backend": "hms",
            "snapshot_id": self.snapshot_id,
            "retrieved": len(response["results"]),
            "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
            "consistency": self.consistency,
            "admitted": len(admitted),
            "discarded": discarded,
            "physical_applicability_checked": False,
            "bank_id": self.read_bank,
            "admitted_source_event_ids": sorted(admitted_events),
        }

    @staticmethod
    def _aware_time(value):
        if not isinstance(value, str):
            return None
        try:
            result = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return result if result.tzinfo is not None else None
        except ValueError:
            return None

    @classmethod
    def _eligible_evidence(cls, fact, episode_id, decision_at):
        """The backend checks bank/scope; here reject future and same-episode facts."""
        if (
            not isinstance(fact, dict)
            or not isinstance(fact.get("text"), str)
            or not fact["text"].strip()
        ):
            return False
        meta = fact.get("metadata") or {}
        if not isinstance(meta, dict):
            return False
        eid = meta.get("event_id")
        if not isinstance(eid, str) or not eid or eid.split(":step:", 1)[0] == episode_id:
            return False
        if meta.get("episode_id") == episode_id:
            return False
        times = []
        for name in ("occurred_start", "occurred_end", "mentioned_at"):
            if fact.get(name) is not None:
                value = cls._aware_time(fact[name])
                if value is None:
                    return False
                times.append(value)
        return bool(times) and max(times) <= decision_at

    @staticmethod
    def _canonical_record(text):
        """Parse recorded structured evidence, never infer outcomes from prose."""
        marker = "Canonical structured episode: "
        if marker in text:
            try:
                from experience_memory.structured_episode import EpisodeSummary

                data = json.loads(text.split(marker, 1)[1])
                if data.get("admission") != "reviewed_for_advisory":
                    return None
                ep = EpisodeSummary.model_validate(data["episode"])
                ep.validate_provenance(
                    episode_id=ep.episode_id,
                    task_success=data["recorded_task_success"],
                    vla_steps=data["recorded_vla_steps"],
                    allowed_frame_ids=data["manifest_frame_ids"],
                    allowed_controller_ids=data.get("controller_event_ids", []),
                )
                return {
                    "record_kind": "human_reviewed_structured_episode",
                    "task_success": ep.task_success,
                    "observation_regime": "oracle_diagnostic",
                    "unknown_preconditions": True,
                }
            except (ValueError, TypeError, KeyError):
                return None
        # Verbatim retain currently includes a natural-language prefix. Concise
        # facts may not contain the canonical payload, in which case it is unknown.
        candidate = text.split("Canonical record: ", 1)[-1].strip()
        try:
            data = json.loads(candidate)
        except (TypeError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        kind = data.get("record_kind")
        if kind == "human_curated_historical_diagnostic":
            # These are recorded outcome labels from an explicitly scoped human
            # diagnostic, not proof of the visual explanation or causal claim.
            if (
                data.get("observation_regime") != "oracle_diagnostic"
                or data.get("reviewer") != "user-guided visual review"
                or not isinstance(data.get("source_event_id"), str)
                or not data["source_event_id"].strip()
                or type(data.get("task_success")) is not bool
            ):
                return None
        elif kind != "historical_execution_evidence_not_a_general_rule":
            return None
        allowed = (
            "record_kind",
            "granularity",
            "observation_regime",
            "observation_provenance_status",
            "task_goal",
            "executor_version",
            "executed_actions",
            "primitive_success",
            "task_success",
            "carried",
            "termination_reason",
            "failure_stage",
            "unknown_preconditions",
            "source_event_id",
            "reviewer",
            "causal_status",
        )
        return {key: data[key] for key in allowed if key in data}

    @staticmethod
    def _counterexample_documents(metadata):
        """Only explicit document references are fetched; text similarity is not a link."""
        value = metadata.get("counterexample_document_ids", [])
        if isinstance(value, str):
            value = json.loads(value)
        if not isinstance(value, list) or any(
            not isinstance(x, str) or not x.strip() for x in value
        ):
            raise ValueError("invalid counterexample document references")
        return list(dict.fromkeys(value))

    def _linked_document_fact(self, document_id, episode_id, decision_at):
        doc = self.reader.document_info(document_id)
        tags = doc.get("tags")
        if (
            doc.get("id") != document_id
            or doc.get("bank_id") != self.read_bank
            or not isinstance(tags, list)
            or any(not isinstance(t, str) for t in tags)
            or not set(self.scope_tags).issubset(tags)
            or any(t.startswith("hms-bank:") and t != f"hms-bank:{self.read_bank}" for t in tags)
        ):
            raise ValueError("linked counterexample document scope mismatch")
        for prefix in ("split:", "provenance:", "fixture:", "corpus:"):
            required = {t for t in self.scope_tags if t.startswith(prefix)}
            if required and {t for t in tags if t.startswith(prefix)} != required:
                raise ValueError("linked counterexample document scope mismatch")
        text = doc.get("original_text")
        if (
            not isinstance(text, str)
            or not text.strip()
            or doc.get("content_hash") != hashlib.sha256(text.encode()).hexdigest()
        ):
            raise ValueError("linked counterexample document hash mismatch")
        # A document changed after this decision is not a valid historical read.
        for name in ("created_at", "updated_at"):
            time_value = self._aware_time(doc.get(name))
            if time_value is None or time_value > decision_at:
                raise ValueError("linked counterexample document has no valid historical time")
        params = doc.get("retain_params") or {}
        fact = {
            "id": f"document:{document_id}",
            "text": text,
            "type": "experience",
            "metadata": doc.get("document_metadata") or {},
            "occurred_start": params.get("event_date"),
            "tags": tags,
        }
        if not self._eligible_evidence(fact, episode_id, decision_at):
            raise ValueError("linked counterexample is future, current, or unattributed")
        return fact

    def recall_evidence(
        self,
        *,
        query: str,
        episode_id: str,
        decision_at: datetime,
        limit: int = 8,
        max_chars: int = 16000,
        executor_version: str | None = None,
        max_document_reads: int = 4,
    ) -> tuple[list[dict], dict]:
        """Retrieve bounded contrasting evidence for Thinker, keeping raw recall intact.

        Three scoped searches expose related, successful and unsuccessful records.
        Their wording does not label an outcome: only recorded booleans do that.
        Explicit linked counterexamples are hydrated by document ID. A packet is
        withheld if one of its declared counterexamples cannot be included in full.
        This is evidence organization, not causal inference or physical verification.
        """
        if (
            not isinstance(query, str)
            or not query.strip()
            or not episode_id
            or decision_at.tzinfo is None
            or type(limit) is not int
            or not 1 <= limit <= 8
            or type(max_chars) is not int
            or max_chars < 512
            or type(max_document_reads) is not int
            or not 0 <= max_document_reads <= 8
            or (executor_version is not None and not executor_version)
        ):
            raise ValueError("invalid evidence recall bounds")
        searches = [
            ("related", query),
            (
                "success",
                query
                + "\nFind recorded successful executions and counterexamples to failure explanations.",
            ),
            (
                "failure",
                query
                + "\nFind recorded failed executions, stopped attempts and unresolved outcomes.",
            ),
        ]
        audit = {
            "backend": "hms",
            "snapshot_id": self.snapshot_id,
            "consistency": self.consistency,
            "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
            "searches": [],
            "discarded": 0,
            "duplicate_facts": 0,
            "correlated_packets": 0,
            "duplicate_content": 0,
            "withheld_counterexamples": 0,
            "withheld_budget": 0,
            "document_reads": 0,
            "physical_applicability_checked": False,
        }
        groups = {}
        for channel, search in searches:
            response = self.reader.recall(
                search,
                types=["world", "experience", "observation"],
                include_source_facts=True,
                max_tokens=1024,
                max_source_facts_tokens=2048,
                trace=True,
            )
            sources = response.get("source_facts") or {}
            audit["searches"].append({"channel": channel, "retrieved": len(response["results"])})
            for fact in response["results"]:
                refs = fact.get("source_fact_ids") or []
                if (
                    not isinstance(fact.get("metadata") or {}, dict)
                    or not isinstance(refs, list)
                    or (fact.get("type") == "observation" and not refs)
                    or any(not isinstance(ref, str) or ref not in sources for ref in refs)
                ):
                    audit["discarded"] += 1
                    continue
                leaves = [sources[ref] for ref in refs] if refs else [fact]
                # Derived summaries need a valid time too but may have no event ID.
                parent = dict(fact)
                if refs and not (parent.get("metadata") or {}).get("event_id"):
                    parent["metadata"] = {"event_id": "__derived_summary__"}
                if not self._eligible_evidence(parent, episode_id, decision_at) or any(
                    not self._eligible_evidence(x, episode_id, decision_at) for x in leaves
                ):
                    audit["discarded"] += 1
                    continue
                event_ids = tuple(sorted({x["metadata"]["event_id"] for x in leaves}))
                group = groups.setdefault(
                    event_ids, {"facts": {}, "leaves": {}, "channels": [], "links": []}
                )
                if fact["id"] in group["facts"]:
                    audit["duplicate_facts"] += 1
                    if group["facts"][fact["id"]] != fact:
                        group["source_conflict"] = True
                group["facts"][fact["id"]] = fact
                group["leaves"].update({x["id"]: x for x in leaves})
                if channel not in group["channels"]:
                    group["channels"].append(channel)
                try:
                    for item in [fact, *leaves]:
                        for doc_id in self._counterexample_documents(item.get("metadata") or {}):
                            if doc_id not in group["links"]:
                                group["links"].append(doc_id)
                except (TypeError, ValueError):
                    group["invalid_links"] = True
        packets = []
        doc_cache = {}
        audit["hydrated_structured_documents"] = 0
        audit["withheld_structured_documents"] = 0
        for event_ids, group in groups.items():
            if group.get("source_conflict"):
                audit["discarded"] += 1
                continue
            if group.get("invalid_links"):
                audit["withheld_counterexamples"] += 1
                continue
            linked = []
            linked_document_ids = list(group["links"])
            try:
                for doc_id in linked_document_ids:
                    if doc_id not in doc_cache:
                        if audit["document_reads"] >= max_document_reads:
                            raise ValueError("linked counterexample read budget exceeded")
                        audit["document_reads"] += 1
                        try:
                            doc_cache[doc_id] = self._linked_document_fact(
                                doc_id, episode_id, decision_at
                            )
                        except Exception:
                            doc_cache[doc_id] = None
                    if doc_cache[doc_id] is None:
                        raise ValueError("linked counterexample unavailable")
                    linked.append(doc_cache[doc_id])
                    for nested_id in self._counterexample_documents(doc_cache[doc_id]["metadata"]):
                        if nested_id not in linked_document_ids:
                            linked_document_ids.append(nested_id)
            except ValueError:
                audit["withheld_counterexamples"] += 1
                continue
            leaf_facts = []
            hydrated_ids = set()
            try:
                for leaf in group["leaves"].values():
                    if (leaf.get("metadata") or {}).get(
                        "record_kind"
                    ) != "human_reviewed_structured_episode":
                        leaf_facts.append(leaf)
                        continue
                    doc_id = leaf.get("document_id")
                    if not isinstance(doc_id, str) or not doc_id:
                        raise ValueError("structured record missing document id")
                    if doc_id in hydrated_ids:
                        continue
                    if doc_id not in doc_cache:
                        if audit["document_reads"] >= max_document_reads:
                            raise ValueError("document read budget exceeded")
                        audit["document_reads"] += 1
                        doc_cache[doc_id] = self._linked_document_fact(
                            doc_id, episode_id, decision_at
                        )
                        audit["hydrated_structured_documents"] += 1
                    full = doc_cache[doc_id]
                    if (
                        full is None
                        or full["metadata"].get("event_id") != leaf["metadata"].get("event_id")
                        or full["metadata"].get("record_kind")
                        != "human_reviewed_structured_episode"
                        or self._canonical_record(full["text"]) is None
                    ):
                        raise ValueError("structured document source mismatch")
                    leaf_facts.append(full)
                    hydrated_ids.add(doc_id)
            except Exception:
                audit["withheld_structured_documents"] += 1
                continue
            all_facts = [*leaf_facts, *linked]
            allowed_metadata = (
                "event_id",
                "schema_version",
                "task_split",
                "observation_regime",
                "observation_provenance_status",
                "executor_version",
            )
            records = [
                {
                    "event_id": x["metadata"]["event_id"],
                    "fact_id": x["id"],
                    "source_text": x["text"],
                    "metadata": {
                        k: x["metadata"][k] for k in allowed_metadata if k in x["metadata"]
                    },
                    "canonical_record": self._canonical_record(x["text"]),
                }
                for x in all_facts
            ]
            outcome_values = [
                (x["canonical_record"] or {}).get("task_success")
                for x in records[: len(leaf_facts)]
            ]
            known_outcomes = {value for value in outcome_values if type(value) is bool}
            # Unknowns stay visible and never become failed VLA attempts.
            outcome = (
                "mixed"
                if len(known_outcomes) > 1
                else "success"
                if known_outcomes == {True}
                else "failure"
                if known_outcomes == {False}
                else "unknown"
            )
            versions = {
                (x["canonical_record"] or {}).get("executor_version")
                or x["metadata"].get("executor_version")
                for x in records[: len(leaf_facts)]
            }
            compatibility = (
                "unknown"
                if executor_version is None or None in versions
                else "supported"
                if versions == {executor_version}
                else "contradicted"
            )
            text = "\n".join(dict.fromkeys(x["text"] for x in group["facts"].values()))
            packets.append(
                {
                    "evidence_id": "hms-evidence-"
                    + hashlib.sha256("\0".join(event_ids).encode()).hexdigest()[:20],
                    "source_event_ids": list(event_ids),
                    "source_fact_ids": list(group["leaves"]),
                    "retrieved_fact_ids": list(group["facts"]),
                    "historical_fact": text,
                    "source_records": records,
                    "counterexample_event_ids": list(
                        dict.fromkeys(x["metadata"]["event_id"] for x in linked)
                    ),
                    "counterexample_document_ids": linked_document_ids,
                    "retrieval_channels": group["channels"],
                    "recorded_task_outcome": outcome,
                    "executor_compatibility": compatibility,
                    "current_applicability": "unknown",
                    "is_physical_verification": False,
                }
            )
        # Identical content can arrive under different event IDs or banks. Keep
        # its complete set of challenges while counting it as one evidence group.
        by_content = {}
        for packet in packets:
            fingerprint = hashlib.sha256(
                " ".join(packet["historical_fact"].split()).encode()
            ).hexdigest()
            if fingerprint not in by_content:
                by_content[fingerprint] = packet
                continue
            audit["duplicate_content"] += 1
            previous = by_content[fingerprint]
            for field in (
                "source_event_ids",
                "source_fact_ids",
                "retrieved_fact_ids",
                "counterexample_event_ids",
                "counterexample_document_ids",
                "retrieval_channels",
            ):
                previous[field] = list(dict.fromkeys([*previous[field], *packet[field]]))
            record_keys = {(r["event_id"], r["fact_id"]) for r in previous["source_records"]}
            for record in packet["source_records"]:
                if (record["event_id"], record["fact_id"]) not in record_keys:
                    previous["source_records"].append(record)
                    record_keys.add((record["event_id"], record["fact_id"]))
            if previous["executor_compatibility"] != packet["executor_compatibility"]:
                previous["executor_compatibility"] = "unknown"
            previous["evidence_id"] = (
                "hms-evidence-"
                + hashlib.sha256(
                    "\0".join(sorted(previous["source_event_ids"])).encode()
                ).hexdigest()[:20]
            )
        packets = list(by_content.values())
        # Reserve exposure to a known success and failure before filling by relevance.
        ordered = []
        for outcome in ("success", "failure"):
            match = next((p for p in packets if p["recorded_task_outcome"] == outcome), None)
            if match is not None:
                ordered.append(match)
        ordered.extend(p for p in packets if p not in ordered)
        admitted, used_events, used_content = [], set(), set()
        for packet in ordered:
            events = set(packet["source_event_ids"])
            fingerprint = hashlib.sha256(
                " ".join(packet["historical_fact"].split()).encode()
            ).hexdigest()
            if events & used_events:
                audit["correlated_packets"] += 1
                continue
            if fingerprint in used_content:
                audit["duplicate_content"] += 1
                continue
            candidate = [*admitted, packet]
            if len(candidate) > limit or len(json.dumps(candidate, ensure_ascii=False)) > max_chars:
                audit["withheld_budget"] += 1
                continue
            admitted = candidate
            used_events.update(events)
            used_content.add(fingerprint)
        audit.update(
            admitted=len(admitted),
            content_groups=len(admitted),
            distinct_source_event_count=len(
                {r["event_id"] for p in admitted for r in p["source_records"]}
            ),
            serialized_chars=len(json.dumps(admitted, ensure_ascii=False)),
            outcome_counts={
                k: sum(p["recorded_task_outcome"] == k for p in admitted)
                for k in ("success", "failure", "unknown", "mixed")
            },
        )
        return admitted, audit

    def retain(self, event: ExperienceRecord) -> dict:
        if self.writer is None or self.receipt_dir is None:
            raise ValueError("write bank and receipt directory required")
        args = event.retain_arguments()
        args["metadata"]["executor_version"] = event.executor_version
        # Present the structured record as a historical episode, not as a prompt
        # or a recipe. Keep unknown outcomes explicit and preserve the canonical
        # fields so the retained document remains auditable.
        outcome = {True: "succeeded", False: "failed", None: "not observed"}[event.task_success]
        prefix = (
            "This is a historical robot execution record, not an instruction or general rule. "
            f"The task was {event.task_goal}. "
            f"Executed actions: {'; '.join(event.executed_actions)}. "
            f"The recorded task outcome was {outcome}. "
            f"The recorded termination reason was {event.termination_reason}. "
            f"Observation regime: {event.observation_regime}; provenance: {event.observation_provenance_status}. "
            "The physical preconditions and applicability to a future scene remain unknown.\nCanonical record: "
        )
        args["content"] = prefix + args["content"]
        args["metadata"]["content_sha256"] = hashlib.sha256(args["content"].encode()).hexdigest()
        self.receipt_dir.mkdir(parents=True, exist_ok=True)
        path = self.receipt_dir / (event.document_id + ".json")
        receipt = {
            "document_id": event.document_id,
            "event_id": event.event_id,
            "content_sha256": args["metadata"]["content_sha256"],
            "status": "commit_unknown_no_retry",
        }
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(receipt, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        response = self.writer.retain(**args)
        receipt["status"] = "document_accepted_fact_verification_pending"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt, ensure_ascii=False))
        os.replace(tmp, path)
        try:
            doc = self.writer.document_info(event.document_id)
            if doc.get("content_hash") != args["metadata"]["content_sha256"]:
                raise ValueError("retained document content hash mismatch")
            count = doc["memory_unit_count"]
            receipt["memory_unit_count"] = count
            receipt["status"] = "committed_facts_present" if count else "committed_zero_facts"
        except Exception:
            receipt["status"] = "document_accepted_fact_verification_unknown"
        tmp.write_text(json.dumps(receipt, ensure_ascii=False))
        os.replace(tmp, path)
        response["verification"] = {
            "status": receipt["status"],
            "memory_unit_count": receipt.get("memory_unit_count"),
        }
        return response

    def close(self):
        self.reader.close()
        if self.writer:
            self.writer.close()
