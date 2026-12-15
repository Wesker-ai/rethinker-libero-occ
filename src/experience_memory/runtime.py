"""Opt-in evidence-memory plumbing, not a physical applicability verifier.

Local retrieval is deterministic lexical overlap over an immutable JSONL snapshot.
It is an integration baseline, not an implementation of HMS. Both backends expose
only historical candidates; no candidate is declared valid in the current scene.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from experience_memory.hms_backend import HMSBackend
from experience_memory.schema import ExperienceRecord, append_event


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _sha(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def _aware(value: datetime | None) -> datetime:
    value = value or datetime.now(timezone.utc)
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Memory timestamps must include a timezone")
    return value


class MemoryRuntimeError(RuntimeError):
    """A sanitized runtime failure; credentials and backend error bodies stay private."""


class MemoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["off", "record", "read", "read_write"] = "off"
    backend: Literal["local", "hms"] = "local"
    source_path: Path | None = None
    journal_dir: Path | None = None
    source_split: Literal["train", "dev", "diagnostic"] = "train"
    observation_regime: Literal["vision", "state", "oracle_diagnostic"] = "vision"
    require_observation_provenance: bool = False
    fixture_id: str | None = Field(default=None, min_length=1)
    executor_version: str = Field(default="unspecified", min_length=1)
    source_executor_version: str | None = Field(default=None, min_length=1)
    read_policy: Literal["always", "on_feedback"] = "always"
    top_k: int = Field(default=3, ge=1, le=100)
    max_context_chars: int = Field(default=4000, ge=128, le=100000)
    max_requests: int = Field(default=100, ge=0)
    error_policy: Literal["raise", "continue_empty"] = "raise"
    hms_base_url: str | None = None
    hms_bank_id: str | None = None
    hms_scope_tags: tuple[str, ...] = ()
    hms_key_env: str | None = None
    hms_timeout_s: float = Field(default=30.0, gt=0, le=60)
    hms_snapshot_id: str | None = None
    hms_write_bank_id: str | None = None

    @model_validator(mode="after")
    def validate_active_mode(self) -> "MemoryConfig":
        if self.mode == "off":
            return self
        if self.journal_dir is None:
            raise ValueError("Active memory requires journal_dir")
        if self.mode == "record":
            return self  # Recording must not require a source or a service.
        if self.observation_regime == "oracle_diagnostic" and self.source_split != "diagnostic":
            raise ValueError("Oracle source evidence requires source_split=diagnostic")
        if self.source_split == "diagnostic" and not self.fixture_id:
            raise ValueError("Diagnostic source requires fixture_id")
        if self.backend == "local":
            if self.source_path is None:
                raise ValueError("Local reads require source_path")
            if self.source_path.resolve() == (self.journal_dir / "retained.jsonl").resolve():
                raise ValueError("Source snapshot must differ from writeback journal")
        else:
            if not self.hms_base_url or not self.hms_bank_id or not self.hms_snapshot_id:
                raise ValueError("HMS reads require URL, bank and explicit snapshot identity")
            if self.mode == "read_write" and (
                not self.hms_write_bank_id or self.hms_write_bank_id == self.hms_bank_id
            ):
                raise ValueError("HMS read_write needs a separate destination bank")
        return self

    def safe_manifest(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        # Even malformed inactive URLs may contain credentials. Never serialize them.
        data.pop("hms_base_url", None)
        data["hms_endpoint_configured"] = bool(self.hms_base_url)
        return data

    def to_safe_dict(self) -> dict[str, Any]:
        return self.safe_manifest()


@dataclass(frozen=True, slots=True)
class MemoryContext:
    text: str
    record_ids: tuple[str, ...]
    step_index: int
    trigger: str
    retrieved: int
    snapshot_id: str | None
    degraded: bool = False


class LocalJSONLBackend:
    """Single-load immutable snapshot; filtered lexical retrieval, without inference.

    The entire input is validated and hashed, including records outside the scope.
    Identical repeated events count once; conflicting IDs reject the snapshot.
    A shared instance freezes one corpus for every episode in a run.
    """

    def __init__(self, config: MemoryConfig) -> None:
        if config.source_path is None:
            raise ValueError("Local snapshot requires source_path")
        raw = config.source_path.read_bytes()
        self.snapshot_id = _sha(raw)
        self.scope = self.scope_for(config)
        events: dict[str, ExperienceRecord] = {}
        for line in raw.decode("utf-8").splitlines():
            if not line.strip():
                continue
            record = ExperienceRecord.model_validate_json(line)
            previous = events.get(record.event_id)
            if previous is not None and previous != record:
                raise ValueError("Snapshot contains conflicting event IDs")
            events[record.event_id] = record
        self.total_records = len(events)
        self._records = tuple(
            record
            for record in events.values()
            if record.task_split == config.source_split
            and record.observation_regime == config.observation_regime
            and record.fixture_id == config.fixture_id
            and (
                not config.require_observation_provenance
                or record.observation_provenance_status == "producer_audited"
            )
            and (
                config.source_executor_version is None
                or record.executor_version == config.source_executor_version
            )
            and record.can_retain_as_experience
        )

    @staticmethod
    def scope_for(config: MemoryConfig) -> tuple[Any, ...]:
        return (
            str(config.source_path.resolve()) if config.source_path else None,
            config.source_split,
            config.observation_regime,
            config.fixture_id,
            config.source_executor_version,
            config.require_observation_provenance,
        )

    @property
    def eligible_records(self) -> int:
        return len(self._records)

    def recall(
        self, query: str, *, decision_at: datetime, exclude_episode_id: str, top_k: int
    ) -> tuple[ExperienceRecord, ...]:
        decision_at = _aware(decision_at)
        tokens = set(re.findall(r"[\w]+", query.casefold()))
        ranked = []
        for record in self._records:
            if record.observed_at > decision_at:
                continue
            source_episode = record.event_id.split(":step:", 1)[0]
            if source_episode == exclude_episode_id:
                continue
            words = set(re.findall(r"[\w]+", record.task_goal.casefold()))
            words.update(re.findall(r"[\w]+", " ".join(record.executed_actions).casefold()))
            score = len(tokens & words)
            if score:
                ranked.append((-score, record.event_id, record))
        ranked.sort(key=lambda item: (item[0], item[1]))
        return tuple(item[2] for item in ranked[:top_k])


class _MemoryView:
    """Read-only prompt view; summarize never performs a backend operation."""

    def __init__(self, local_memory: Any, context: MemoryContext) -> None:
        self._local = local_memory
        self._context = context

    def summarize(self, k: int = 2) -> str:
        return self._local.summarize(k=k) + "\n\n" + self._context.text


class EpisodeMemoryController:
    """Owns one episode's reads, evidence journal, and deferred writeback.

    Modes: off has no file/network effects; explicit strict observation checks
    still apply without enabling retrieval or journaling. Record journals only; read never
    retains; read_write retains executed evidence only after train/diagnostic
    episodes. Local writes never alter the loaded snapshot. HMS callers must
    freeze their source bank externally; its snapshot ID is an audit assertion,
    not a database snapshot created or verified by this client.
    """

    def __init__(
        self,
        config: MemoryConfig,
        backend: Any | None = None,
        *,
        source_initialization_failed: bool = False,
    ) -> None:
        # Pydantic model_copy(update=...) intentionally skips validation.
        self.config = MemoryConfig.model_validate(config.model_dump())
        self._backend = None
        self._owned_backends: list[Any] = []
        self._writer = None
        self._snapshot_id: str | None = None
        self._initialization_error = False
        self._started = False
        self._ended = False
        self._events: list[ExperienceRecord] = []
        self._contexts: list[MemoryContext] = []
        self._context_inputs: dict[int, str] = {}
        self._audit_records: list[dict[str, Any]] = []
        self._request_count = 0
        self._retain_count = 0
        self._read_count = 0
        self._degraded = False
        self._observation_violation = False
        self._provenance_seen = False
        # A later complete observation cannot verify inputs used by an earlier
        # decision. Conservatively keep that uncertainty for this episode.
        self._unverified_observation_seen = False
        self._last_goal: str | None = None
        self._episode_dir: Path | None = None
        if self.config.mode in {"read", "read_write"}:
            # A runner can freeze a failed preload for its complete cohort. Do
            # not retry the source per episode: a repaired file would otherwise
            # silently change the effective source midway through the run.
            if source_initialization_failed:
                if self.config.error_policy == "raise":
                    raise MemoryRuntimeError("Memory source initialization failed")
                self._initialization_error = True
                self._degraded = True
                return
            try:
                if self.config.backend == "local":
                    self._backend = backend or LocalJSONLBackend(self.config)
                    if not isinstance(self._backend, LocalJSONLBackend):
                        raise ValueError("Local mode requires LocalJSONLBackend")
                    if self._backend.scope != LocalJSONLBackend.scope_for(self.config):
                        raise ValueError("Shared snapshot scope differs from runtime configuration")
                    self._snapshot_id = self._backend.snapshot_id
                else:
                    self._backend = backend or self._new_hms(self.config.hms_bank_id, "frozen")
                    self._snapshot_id = self.config.hms_snapshot_id
                    if not isinstance(self._backend, HMSBackend):
                        raise ValueError("HMS mode requires the scope-validating HMSBackend")
                    if getattr(self._backend, "mode", None) != "frozen":
                        raise ValueError("HMS reader must be frozen")
                    if getattr(self._backend, "bank_id", None) != self.config.hms_bank_id:
                        raise ValueError("HMS reader bank differs from configuration")
                    if set(getattr(self._backend, "scope_tags", ())) != set(self._scope_tags()):
                        raise ValueError("HMS reader scope differs from configuration")
            except Exception:
                if self.config.error_policy == "raise":
                    raise MemoryRuntimeError("Memory source initialization failed") from None
                self._initialization_error = True
                self._degraded = True

    @property
    def enabled(self) -> bool:
        return self.config.mode != "off"

    @property
    def snapshot_id(self) -> str | None:
        return self._snapshot_id

    @property
    def last_context(self) -> MemoryContext | None:
        return self._contexts[-1] if self._contexts else None

    @property
    def contexts(self) -> tuple[MemoryContext, ...]:
        return tuple(self._contexts)

    @property
    def audits(self) -> list[dict[str, Any]]:
        return deepcopy(self._audit_records)

    def _scope_tags(self, *, split: str | None = None, bank_id: str | None = None) -> list[str]:
        provenance = {"vision": "vision", "state": "state", "oracle_diagnostic": "oracle"}
        required = [
            f"split:{split or self.config.source_split}",
            f"provenance:{provenance[self.config.observation_regime]}",
            f"hms-bank:{bank_id or self.config.hms_bank_id}",
        ]
        if self.config.fixture_id:
            required.append(f"fixture:{self.config.fixture_id}")
        extras = []
        for tag in self.config.hms_scope_tags:
            if tag.startswith(("split:", "provenance:", "fixture:", "hms-bank:")):
                if tag not in required:
                    raise ValueError("HMS scope contains a conflicting reserved tag")
            else:
                extras.append(tag)
        return list(dict.fromkeys([*required, *extras]))

    def _new_hms(self, bank_id: str | None, mode: str, split: str | None = None) -> HMSBackend:
        key = os.environ.get(self.config.hms_key_env) if self.config.hms_key_env else None
        backend = HMSBackend(
            base_url=self.config.hms_base_url or "",
            bank_id=bank_id or "",
            scope_tags=self._scope_tags(split=split, bank_id=bank_id),
            mode=mode,
            api_key=key,
            timeout_s=self.config.hms_timeout_s,
            max_requests=self.config.max_requests,
        )
        self._owned_backends.append(backend)
        return backend

    def _audit(self, operation: str, **data: Any) -> None:
        if not self.enabled:
            return
        item = {
            "schema_version": "verified_memory.runtime_audit/v1",
            "operation": operation,
            **data,
        }
        self._audit_records.append(item)
        if self._episode_dir:
            with (self._episode_dir / "audit.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(_json(item) + "\n")

    def begin_episode(
        self,
        *,
        episode_id: str,
        task_goal: str,
        task_split: str,
        started_at: datetime | None = None,
    ) -> None:
        if self._started:
            raise ValueError("A controller owns exactly one episode")
        if not episode_id or not task_goal:
            raise ValueError("Episode identity and task goal are required")
        if task_split not in {"train", "dev", "test", "diagnostic"}:
            raise ValueError("Unsupported episode split")
        if self.config.mode == "read_write" and task_split not in {"train", "diagnostic"}:
            raise ValueError("read_write is allowed only for train or diagnostic episodes")
        if self.enabled and task_split == "diagnostic" and not self.config.fixture_id:
            raise ValueError("Diagnostic episodes require fixture_id")
        if (
            self.config.mode == "read_write"
            and self.config.observation_regime == "oracle_diagnostic"
            and task_split != "diagnostic"
        ):
            raise ValueError("Oracle writeback requires diagnostic split")
        self._started_at = _aware(started_at)
        self._episode_id, self._task_goal, self._task_split = episode_id, task_goal, task_split
        self._started = True
        if self.enabled:
            self._episode_dir = self.config.journal_dir / _sha(episode_id)[:24]
            self._episode_dir.mkdir(parents=True, exist_ok=True)
            self._audit(
                "begin_episode",
                episode_id=episode_id,
                task_split=task_split,
                started_at=self._started_at.isoformat(),
                config=self.config.safe_manifest(),
                snapshot_id=self.snapshot_id,
                source_executor_compatibility=(
                    "explicit_version_filter"
                    if self.config.source_executor_version
                    else "not_established"
                ),
                degraded=self._degraded,
                hms_snapshot_guarantee=(
                    "externally_managed_not_verified_by_client"
                    if self.config.backend == "hms"
                    else None
                ),
            )

    def _active(self) -> None:
        if not self._started or self._ended:
            raise ValueError("Episode must be active")

    def observe_provenance(self, *, observation_index: int, metadata: dict | None) -> None:
        """Audit actual producers before retrieval; never relabel oracle as vision.

        Strict mode also rejects unavailable/unverified producer metadata,
        including when cross-episode memory is off. The legacy off default is
        unchanged; other legacy modes record missing metadata as unverified.
        These checks validate declared producer types, not sensor calibration or
        the accuracy of physical predicates. No metadata enters recall queries.
        """
        self._active()
        if not self.enabled and not self.config.require_observation_provenance:
            return
        if type(observation_index) is not int or observation_index < 0:
            raise ValueError("observation_index must be a nonnegative integer")
        data = metadata if isinstance(metadata, dict) else {}

        def source(name):
            part = data.get(name)
            value = part.get("source") if isinstance(part, dict) else None
            return value if isinstance(value, str) else None

        detector, localizer = source("detector"), source("localizer")
        backend = data.get("backend_read")
        valid_image = backend.get("valid") if isinstance(backend, dict) else None
        privileged = detector == "oracle_labels" or localizer == "simulator_actor_pose"
        known_sources = detector in {"oracle_labels", "image_model"} and localizer in {
            "simulator_actor_pose",
            "rgbd_estimate",
            "observed_pose",
        }
        mismatch = self.config.observation_regime == "vision" and privileged
        incomplete = not known_sources or valid_image is not True
        violation = mismatch or (self.config.require_observation_provenance and incomplete)
        self._unverified_observation_seen |= incomplete
        self._audit(
            "observation_provenance",
            observation_index=observation_index,
            declared_regime=self.config.observation_regime,
            detector_source=detector if isinstance(detector, str) else None,
            localizer_source=localizer if isinstance(localizer, str) else None,
            valid_image=valid_image if type(valid_image) is bool else None,
            privileged_inputs=privileged,
            protocol_status=(
                "rejected"
                if violation
                else "compatible_declared_sources"
                if not incomplete
                else "unverified_legacy_input"
            ),
            episode_has_unverified_input=self._unverified_observation_seen,
            physical_evidence_verified=False,
        )
        if violation:
            self._observation_violation = True
            raise MemoryRuntimeError("Observation provenance conflicts with the memory protocol")
        self._provenance_seen = not incomplete

    def _check_observation_protocol(self) -> None:
        checks_enabled = self.enabled or self.config.require_observation_provenance
        if checks_enabled and not self._provenance_seen:
            self._unverified_observation_seen = True
        if checks_enabled and (
            self._observation_violation
            or (self.config.require_observation_provenance and not self._provenance_seen)
        ):
            raise MemoryRuntimeError("Observation provenance must be established before memory use")

    def _reserve_request(self) -> None:
        if self._request_count >= self.config.max_requests:
            raise MemoryRuntimeError("Memory request budget exhausted")
        self._request_count += 1

    def _hms_candidates(
        self, response: dict[str, Any], decision_at: datetime
    ) -> list[tuple[str, Any]]:
        """Apply leakage guards, not physical validity judgments, to native facts.

        HMS's query timestamp is not an as-of filter. A derived observation needs
        all cited source facts within the returned budget; missing provenance is
        not treated as proof of eligibility. This can reduce usable native results
        and the drop counts are included in the audit.
        """
        sources = response.get("source_facts") or {}
        filtered = {
            "future_or_unavailable_time": 0,
            "same_episode": 0,
            "missing_sources": 0,
            "source_executor_mismatch": 0,
            "source_provenance_unverified": 0,
        }

        def eligible(fact: dict[str, Any]) -> bool:
            dates = []
            for name in ("occurred_start", "occurred_end", "mentioned_at"):
                value = fact.get(name)
                if value is not None:
                    try:
                        dates.append(_aware(datetime.fromisoformat(value.replace("Z", "+00:00"))))
                    except (TypeError, AttributeError, ValueError):
                        filtered["future_or_unavailable_time"] += 1
                        return False
            if not dates or max(dates) > decision_at:
                filtered["future_or_unavailable_time"] += 1
                return False
            metadata = fact.get("metadata")
            metadata = metadata if isinstance(metadata, dict) else {}
            if (
                self.config.require_observation_provenance
                and metadata.get("observation_provenance_status") != "producer_audited"
            ):
                filtered["source_provenance_unverified"] += 1
                return False
            event_id = metadata.get("event_id")
            if isinstance(event_id, str) and event_id.split(":step:", 1)[0] == self._episode_id:
                filtered["same_episode"] += 1
                return False
            if (
                self.config.source_executor_version
                and metadata.get("executor_version") != self.config.source_executor_version
            ):
                filtered["source_executor_mismatch"] += 1
                return False
            return True

        records = []
        for fact in response["results"]:
            refs = fact.get("source_fact_ids") or []
            if not isinstance(refs, list) or any(
                not isinstance(ref, str) or ref not in sources for ref in refs
            ):
                filtered["missing_sources"] += 1
                continue
            if not eligible(fact) or any(not eligible(sources[ref]) for ref in refs):
                continue
            records.append(
                (fact["id"], {"historical_fact": fact["text"], "unknown_preconditions": True})
            )
            if len(records) >= self.config.top_k:
                break
        self._audit(
            "hms_eligibility_filter",
            filtered=filtered,
            decision_at=decision_at.isoformat(),
            returned=len(response["results"]),
            eligible=len(records),
            physical_applicability_checked=False,
        )
        return records

    @staticmethod
    def _query(task_goal: str, visible_labels: Any, feedback: dict[str, Any] | None) -> str:
        clean_feedback = {}
        for key in ("primitive_success", "task_success"):
            value = (feedback or {}).get(key)
            if value is None or type(value) is bool:
                clean_feedback[key] = value
        for key in ("failure_stage", "termination_reason"):
            value = (feedback or {}).get(key)
            if isinstance(value, str):
                clean_feedback[key] = value[:200]
        if isinstance(visible_labels, str):
            visible_labels = (visible_labels,)
        labels = sorted({label[:120] for label in visible_labels if isinstance(label, str)})[:100]
        return _json(
            {
                "task_goal": task_goal[:4000],
                "visible_labels": labels,
                "previous_execution_feedback": clean_feedback,
            }
        )

    def prepare_context(
        self,
        *,
        step_index: int,
        task_goal: str,
        visible_labels: Any = (),
        previous_feedback: dict[str, Any] | None = None,
        decision_at: datetime | None = None,
    ) -> MemoryContext:
        self._active()
        self._check_observation_protocol()
        if type(step_index) is not int or step_index < 0:
            raise ValueError("step_index must be a nonnegative integer")
        query = self._query(task_goal, visible_labels, previous_feedback)
        fingerprint = _sha(query)
        if step_index in self._context_inputs:
            if self._context_inputs[step_index] != fingerprint:
                raise ValueError("A step cannot silently change its retrieval query")
            return next(context for context in self._contexts if context.step_index == step_index)
        if self._contexts and step_index <= self._contexts[-1].step_index:
            raise ValueError("Decision steps must advance monotonically")
        timestamp = _aware(decision_at)
        if timestamp < self._started_at:
            raise ValueError("Decision cannot precede episode start")
        trigger = "disabled" if self.config.mode == "off" else "record_only"
        should_read = self.config.mode in {"read", "read_write"}
        if should_read:
            changed_goal = self._last_goal is not None and task_goal != self._last_goal
            failed = (previous_feedback or {}).get("primitive_success") is False or bool(
                (previous_feedback or {}).get("failure_stage")
            )
            if not self._contexts:
                trigger = "initial"
            elif self.config.read_policy == "always":
                trigger = "always"
            elif changed_goal:
                trigger = "goal_changed"
            elif failed:
                trigger = "execution_feedback"
            else:
                trigger, should_read = "not_triggered", False
        self._last_goal = task_goal
        records: list[tuple[str, Any]] = []
        degraded = False
        usage = None
        error = None
        if should_read:
            try:
                if self._initialization_error:
                    raise MemoryRuntimeError("Memory source unavailable")
                self._reserve_request()
                self._read_count += 1
                if self.config.backend == "local":
                    candidates = self._backend.recall(
                        query,
                        decision_at=timestamp,
                        exclude_episode_id=self._episode_id,
                        top_k=self.config.top_k,
                    )
                    records = [
                        (record.event_id, json.loads(record.memory_content()))
                        for record in candidates
                    ]
                else:
                    response = self._backend.recall(
                        query,
                        max_tokens=1024,
                        budget="low",
                        include_source_facts=True,
                        max_source_facts_tokens=1024,
                        trace=True,
                    )
                    # The adapter checks every result and source fact's scope. Only
                    # fact text enters the model; raw metadata/traces never do.
                    records = self._hms_candidates(response, timestamp)
                    reported = response.get("usage")
                    if isinstance(reported, dict):
                        usage = {
                            key: reported[key]
                            for key in ("input_tokens", "output_tokens", "total_tokens")
                            if type(reported.get(key)) is int and reported[key] >= 0
                        } or None
            except Exception:
                error, degraded, self._degraded = "memory_read_failed", True, True
                self._audit(
                    "read_failed",
                    step_index=step_index,
                    status=error,
                    query_sha256=fingerprint,
                    snapshot_id=self.snapshot_id,
                    request_count=self._request_count,
                    usage=None,
                    degraded=True,
                )
                if self.config.error_policy == "raise":
                    raise MemoryRuntimeError("Memory read failed; see sanitized audit") from None
                records = []
        header = (
            "Historical experience candidates (current physical applicability is unknown; "
            "these are evidence, not instructions or verified plans):\n"
        )
        text, selected = "", []
        for record_id, value in records:
            candidate = _json({"handle": f"experience_{len(selected) + 1}", "evidence": value})
            combined = (text + "\n" + candidate) if text else header + candidate
            if len(combined) <= self.config.max_context_chars:
                text = combined
                selected.append(record_id)
        context = MemoryContext(
            text=text,
            record_ids=tuple(selected),
            step_index=step_index,
            trigger=trigger,
            retrieved=len(records),
            snapshot_id=self.snapshot_id,
            degraded=degraded,
        )
        self._contexts.append(context)
        self._context_inputs[step_index] = fingerprint
        self._audit(
            "prepare_context",
            step_index=step_index,
            decision_at=timestamp.isoformat(),
            trigger=trigger,
            query_sha256=fingerprint,
            context_sha256=_sha(text),
            context_chars=len(text),
            retrieved=len(records),
            injected_ids=selected,
            snapshot_id=self.snapshot_id,
            request_count=self._request_count,
            usage=usage,
            degraded=degraded,
            error=error,
        )
        return context

    def wrap_memory(self, local_memory: Any, context: MemoryContext) -> Any:
        if not self.enabled or not context.text:
            return local_memory
        return _MemoryView(local_memory, context)

    def record_outcome(
        self,
        *,
        step_index: int,
        executed_actions: Any,
        disposition: str,
        termination_reason: str,
        evidence_refs: Any,
        primitive_success: bool | None = None,
        task_success: bool | None = None,
        observed_at: datetime | None = None,
        carried: bool | None = None,
        failure_stage: str | None = None,
        infrastructure_error: bool = False,
    ) -> ExperienceRecord | None:
        self._active()
        if not infrastructure_error:
            self._check_observation_protocol()
        if not self.enabled:
            return None
        if type(step_index) is not int or step_index < 0:
            raise ValueError("step_index must be a nonnegative integer")
        observed_at = _aware(observed_at)
        if observed_at < self._started_at:
            raise ValueError("Outcome cannot precede episode start")
        if isinstance(executed_actions, str) or isinstance(evidence_refs, str):
            raise ValueError("Actions and evidence references must be sequences of strings")
        if any(
            value is not None and type(value) is not bool
            for value in (primitive_success, task_success, carried)
        ):
            raise ValueError("Outcome success fields must be bool or None")
        if disposition in {"rejected", "stopped"} and executed_actions:
            raise ValueError("Rejected or stopped decisions cannot claim executed actions")
        event = ExperienceRecord(
            event_id=f"{self._episode_id}:step:{step_index}",
            granularity="skill_attempt",
            observed_at=observed_at,
            task_goal=self._task_goal,
            executor_version=self.config.executor_version,
            observation_regime=self.config.observation_regime,
            task_split=self._task_split,
            observation_provenance_status=(
                "producer_audited"
                if (
                    self._provenance_seen
                    and not self._observation_violation
                    and not self._unverified_observation_seen
                )
                else "legacy_unverified"
            ),
            fixture_id=self.config.fixture_id,
            executed_actions=tuple(executed_actions),
            disposition=disposition,
            primitive_success=primitive_success,
            task_success=task_success,
            carried=carried,
            termination_reason=termination_reason,
            failure_stage=failure_stage,
            infrastructure_error=infrastructure_error,
            evidence_refs=tuple(evidence_refs),
        )
        inserted = append_event(self._episode_dir / "events.jsonl", event)
        if inserted:
            self._events.append(event)
        self._audit(
            "record_outcome",
            event_id=event.event_id,
            event_sha256=_sha(event.model_dump_json()),
            inserted=inserted,
            disposition=event.disposition,
            primitive_success=event.primitive_success,
            task_success=event.task_success,
        )
        return event

    def end_episode(
        self, *, task_success: bool | None = None, termination_reason: str = "completed"
    ) -> dict[str, Any]:
        if self._ended:
            return self.summary()
        self._active()
        self._ended = True  # A timeout must never lead to an automatic second retain.
        try:
            if self.config.mode == "read_write" and self._observation_violation:
                self._audit("retain_blocked", reason="observation_protocol_violation")
            if self.config.mode == "read_write" and not self._observation_violation:
                for event in self._events:
                    if not event.can_retain_as_experience:
                        continue
                    args = event.retain_arguments()
                    args["metadata"]["executor_version"] = event.executor_version
                    try:
                        self._reserve_request()
                        # The immutable episode event already exists. An HMS
                        # outbox admission is not a confirmed remote commit.
                        # Local retention is itself the committed backend file.
                        ledger_name = (
                            "hms_outbox.jsonl" if self.config.backend == "hms" else "retained.jsonl"
                        )
                        inserted = append_event(self.config.journal_dir / ledger_name, event)
                        if not inserted:
                            self._audit(
                                "retain_skipped",
                                event_id=event.event_id,
                                status="already_journaled_no_automatic_retry",
                            )
                            continue
                        if self.config.backend == "hms":
                            if self._writer is None:
                                self._writer = self._new_hms(
                                    self.config.hms_write_bank_id, "train", self._task_split
                                )
                            response = self._writer.retain(**args)
                            response_digest = _sha(_json(response))
                        else:
                            response_digest = None
                        self._retain_count += 1
                        self._audit(
                            "retain",
                            event_id=event.event_id,
                            status="committed",
                            response_sha256=response_digest,
                            backend=self.config.backend,
                            ledger_name=ledger_name,
                            destination_is_source_snapshot=False,
                        )
                    except Exception:
                        self._degraded = True
                        self._audit(
                            "retain",
                            event_id=event.event_id,
                            status="commit_unknown_or_failed_no_retry",
                            backend=self.config.backend,
                        )
                        if self.config.error_policy == "raise":
                            raise MemoryRuntimeError(
                                "Memory retain failed; outcome not retried"
                            ) from None
        finally:
            self._audit(
                "end_episode",
                task_success=task_success,
                termination_reason=termination_reason,
                summary=self.summary(),
            )
            for backend in self._owned_backends:
                backend.close()
        return self.summary()

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.config.mode,
            "backend": self.config.backend,
            "snapshot_id": self.snapshot_id,
            "events": len(self._events),
            "context_steps": len(self._contexts),
            "read_requests": self._read_count,
            "retained_events": self._retain_count,
            "request_count": self._request_count,
            "injected_records": sum(len(context.record_ids) for context in self._contexts),
            "injected_chars": sum(len(context.text) for context in self._contexts),
            "degraded": self._degraded,
            "ended": self._ended,
            "physical_applicability_verifier": False,
            "source_executor_compatibility": (
                "explicit_version_filter"
                if self.config.source_executor_version
                else "not_established"
            ),
        }
