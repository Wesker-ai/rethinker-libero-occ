"""Bounded HTTP access to HMS; no automatic retention or LLM prompt rewriting.

Contract inspected at Shadow-Weave/HMS commit 9ba0184d482f8bccf5ad5b97f85395fe6a292083.
``frozen`` is a client write guard, not a server/database snapshot guarantee.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import math
from threading import Lock
import time
from typing import Any
from urllib.parse import quote, urlsplit

import requests


class HMSBackendError(RuntimeError):
    """Sanitized transport, protocol, scope, or policy failure."""


class HMSBackend:
    """One bank and scope per instance; callers own the evidence and train split.

    Responses are returned unchanged. Audits contain no URL, key, query, content,
    raw error body, or memory text. ``usage=None`` means unreported, not zero.
    Request timeouts are requests' connect/read timeouts, not total job deadlines.
    """

    def __init__(
        self,
        base_url: str,
        bank_id: str,
        scope_tags: list[str],
        mode: str = "frozen",
        api_key: str | None = None,
        timeout_s: float = 30.0,
        max_requests: int = 100,
    ) -> None:
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("base_url must be an HTTP(S) URL without credentials/query/fragment")
        if not isinstance(bank_id, str) or not bank_id.strip():
            raise ValueError("bank_id must be nonempty")
        if (
            not isinstance(scope_tags, list)
            or not scope_tags
            or any(not isinstance(tag, str) or not tag.strip() for tag in scope_tags)
        ):
            raise ValueError("scope_tags must contain nonempty strings")
        if mode not in {"frozen", "train"}:
            raise ValueError("mode must be frozen or train")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or not 0 < timeout_s <= 600
        ):
            raise ValueError("timeout_s must be in (0, 600]")
        if isinstance(max_requests, bool) or not isinstance(max_requests, int) or max_requests < 0:
            raise ValueError("max_requests must be a nonnegative integer")
        bank_tag = f"hms-bank:{bank_id}"
        if any(tag.startswith("hms-bank:") and tag != bank_tag for tag in scope_tags):
            raise ValueError("scope_tags contain a conflicting bank tag")
        self._url = base_url.rstrip("/") + "/v1/default/banks/" + quote(bank_id, safe="")
        self._bank_id = bank_id
        self._scope_tags = tuple(dict.fromkeys([*scope_tags, bank_tag]))
        self._mode = mode
        self._timeout_s = float(timeout_s)
        self._max_requests = max_requests
        self._request_count = 0
        self._lock = Lock()
        self._audits: list[dict[str, Any]] = []
        self._session = requests.Session()
        # Make the no-retry contract explicit, including on server 5xx errors.
        self._session.mount("http://", requests.adapters.HTTPAdapter(max_retries=0))
        self._session.mount("https://", requests.adapters.HTTPAdapter(max_retries=0))
        if api_key:
            self._session.headers["Authorization"] = f"Bearer {api_key}"

    @property
    def bank_id(self) -> str:
        return self._bank_id

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def scope_tags(self) -> list[str]:
        return list(self._scope_tags)

    @property
    def request_count(self) -> int:
        return self._request_count

    @property
    def audits(self) -> list[dict[str, Any]]:
        return deepcopy(self._audits)

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> "HMSBackend":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @staticmethod
    def _nonempty(value: str, name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be nonempty")

    @staticmethod
    def _token_limit(value: int, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")

    def _validate_experience_scope(self, metadata: dict[str, str]) -> None:
        """Prevent accidental writes across this project's evidence boundaries.

        Generic HMS documents keep their original contract. Typed experiences
        must agree with their destination tags; this is not server authorization
        or proof that caller-supplied metadata describes the actual observation.
        """
        if not (
            metadata.get("schema_version") == "verified_memory.experience/v1"
            or "task_split" in metadata
            or "observation_regime" in metadata
        ):
            return
        split = metadata.get("task_split")
        if split not in {"train", "dev", "diagnostic"}:
            raise HMSBackendError("typed experience task_split must be train, dev, or diagnostic")
        regime = metadata.get("observation_regime")
        provenance = {"vision": "vision", "state": "state", "oracle_diagnostic": "oracle"}
        if regime not in provenance:
            raise HMSBackendError("typed experience observation_regime is missing or unsupported")
        if regime == "oracle_diagnostic" and split != "diagnostic":
            raise HMSBackendError("oracle_diagnostic experience requires diagnostic split")

        def require_tag(prefix: str, expected: str) -> None:
            found = [tag for tag in self._scope_tags if tag.startswith(prefix)]
            if found != [prefix + expected]:
                raise HMSBackendError(
                    f"typed experience requires exactly one matching {prefix} tag"
                )

        require_tag("split:", split)
        require_tag("provenance:", provenance[regime])
        if split == "diagnostic":
            fixture_id = metadata.get("fixture_id", "")
            if not fixture_id.strip():
                raise HMSBackendError("diagnostic experience requires nonempty fixture_id")
            require_tag("fixture:", fixture_id)

    def retain(
        self,
        document_id: str,
        content: str,
        timestamp: str,
        metadata: dict[str, str],
    ) -> dict[str, Any]:
        """Retain one finalized evidence document, synchronously with replace mode.

        A successful response establishes document acceptance, not that any
        searchable facts were extracted. No automatic retry is safe after a timeout.
        """
        if self._mode != "train":
            raise HMSBackendError("retain forbidden in frozen mode")
        self._nonempty(document_id, "document_id")
        self._nonempty(content, "content")
        self._nonempty(timestamp, "timestamp")
        try:
            parsed_time = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError("timestamp must be an ISO datetime with timezone") from None
        if parsed_time.tzinfo is None:
            raise ValueError("timestamp must be an ISO datetime with timezone")
        if not isinstance(metadata, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in metadata.items()
        ):
            raise ValueError("metadata must map strings to strings")
        self._validate_experience_scope(metadata)
        body = {
            "items": [
                {
                    "content": content,
                    "timestamp": timestamp,
                    "document_id": document_id,
                    "metadata": dict(metadata),
                    "tags": self.scope_tags,
                    "update_mode": "replace",
                }
            ],
            "async": False,
        }
        return self._post("retain", "/memories", body)

    def document_info(self, document_id: str) -> dict[str, Any]:
        """Inspect a retained document without treating acceptance as fact extraction."""
        self._nonempty(document_id, "document_id")
        with self._lock:
            if self._request_count >= self._max_requests:
                raise HMSBackendError("HMS request budget exhausted")
            self._request_count += 1
            audit = {
                "operation": "document_info",
                "request_index": self._request_count,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "elapsed_s": None,
                "http_status": None,
                "status": "started",
                "usage": None,
            }
            self._audits.append(audit)
        started = time.monotonic()
        try:
            response = self._session.get(
                self._url + "/documents/" + quote(document_id, safe=""),
                timeout=self._timeout_s,
                allow_redirects=False,
            )
            audit["http_status"] = response.status_code
            if not 200 <= response.status_code < 300:
                raise HMSBackendError("HMS document inspection failed")
            data = response.json()
            if (
                not isinstance(data, dict)
                or data.get("id") != document_id
                or data.get("bank_id") != self._bank_id
                or type(data.get("memory_unit_count")) is not int
                or data["memory_unit_count"] < 0
            ):
                raise HMSBackendError("invalid HMS document inspection response")
            audit["status"] = "ok"
            return data
        except (requests.RequestException, ValueError):
            audit["status"] = "transport_or_parse_error"
            raise HMSBackendError("HMS document inspection failed") from None
        except HMSBackendError:
            audit["status"] = "rejected_response"
            raise
        finally:
            audit["elapsed_s"] = time.monotonic() - started

    def recall(
        self,
        query: str,
        *,
        max_tokens: int = 1024,
        budget: str = "low",
        types: list[str] | None = None,
        include_source_facts: bool = True,
        max_source_facts_tokens: int = 1024,
        trace: bool = True,
    ) -> dict[str, Any]:
        """Recall explicit fact types; source-fact budget is additional to max_tokens."""
        self._nonempty(query, "query")
        self._token_limit(max_tokens, "max_tokens")
        self._token_limit(max_source_facts_tokens, "max_source_facts_tokens")
        if budget not in {"low", "mid", "high"}:
            raise ValueError("budget must be low, mid, or high")
        types = ["world", "experience", "observation"] if types is None else types
        if (
            not isinstance(types, list)
            or not types
            or any(t not in {"world", "experience", "observation"} for t in types)
        ):
            raise ValueError("types must be a nonempty list of supported fact types")
        if not isinstance(include_source_facts, bool) or not isinstance(trace, bool):
            raise ValueError("include_source_facts and trace must be booleans")
        body = {
            "query": query,
            "types": list(types),
            "max_tokens": max_tokens,
            "budget": budget,
            "trace": trace,
            "tags": self.scope_tags,
            "tags_match": "all_strict",
            "include": {
                "entities": None,
                "chunks": None,
                "source_facts": {"max_tokens": max_source_facts_tokens}
                if include_source_facts
                else None,
            },
        }
        return self._post("recall", "/memories/recall", body)

    def _validate_response(self, operation: str, data: dict[str, Any]) -> None:
        # Recall's official schema has no bank_id. Check it if a deployment adds
        # it, and require our bank tag on every fact as an additional scope guard.
        if "bank_id" in data and data["bank_id"] != self._bank_id:
            raise HMSBackendError("response bank mismatch")
        if operation == "retain":
            if data.get("bank_id") != self._bank_id or data.get("success") is not True:
                raise HMSBackendError("retain response did not confirm success in this bank")
            if data.get("async") is not False:
                raise HMSBackendError("retain response is asynchronous or readiness is unknown")
            if type(data.get("items_count")) is not int or data["items_count"] != 1:
                raise HMSBackendError("retain response item count mismatch")
            return
        if not isinstance(data.get("results"), list):
            raise HMSBackendError("recall response lacks results list")
        source_facts = data.get("source_facts")
        if source_facts is not None and not isinstance(source_facts, dict):
            raise HMSBackendError("recall source_facts is not a mapping")
        for fact in [*data["results"], *(source_facts or {}).values()]:
            if (
                not isinstance(fact, dict)
                or not isinstance(fact.get("id"), str)
                or not isinstance(fact.get("text"), str)
            ):
                raise HMSBackendError("recall fact has invalid structure")
            tags = fact.get("tags")
            if (
                not isinstance(tags, list)
                or any(not isinstance(tag, str) for tag in tags)
                or not set(self._scope_tags).issubset(tags)
                or any(
                    tag.startswith("hms-bank:") and tag != f"hms-bank:{self._bank_id}"
                    for tag in tags
                )
            ):
                raise HMSBackendError("recall fact violates required scope tags")
            # HMS all_strict is subset matching. A consolidated observation may
            # carry extra scope values, so constrain each dimension requested by
            # this client to an exact set; ordinary additional tags remain valid.
            for prefix in ("split:", "provenance:", "fixture:", "corpus:"):
                expected = {tag for tag in self._scope_tags if tag.startswith(prefix)}
                if expected and {tag for tag in tags if tag.startswith(prefix)} != expected:
                    raise HMSBackendError("recall fact mixes incompatible scope dimensions")
            if "bank_id" in fact and fact["bank_id"] != self._bank_id:
                raise HMSBackendError("recall fact bank mismatch")

    def _post(self, operation: str, suffix: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._request_count >= self._max_requests:
                raise HMSBackendError("HMS request budget exhausted")
            self._request_count += 1
            audit: dict[str, Any] = {
                "operation": operation,
                "request_index": self._request_count,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "elapsed_s": None,
                "http_status": None,
                "status": "started",
                "usage": None,
            }
            self._audits.append(audit)
        started = time.monotonic()
        try:
            response = self._session.post(
                self._url + suffix,
                json=body,
                timeout=self._timeout_s,
                allow_redirects=False,
            )
            audit["http_status"] = response.status_code
            if not 200 <= response.status_code < 300:
                raise HMSBackendError(f"HMS HTTP failure ({response.status_code})")
            try:
                data = response.json()
            except ValueError:
                raise HMSBackendError("HMS returned invalid JSON") from None
            if not isinstance(data, dict):
                raise HMSBackendError("HMS response must be a JSON object")
            usage = data.get("usage")
            if isinstance(usage, dict):
                # Keep only numeric reported counters, never arbitrary response text.
                audit["usage"] = {
                    key: usage[key]
                    for key in ("input_tokens", "output_tokens", "total_tokens")
                    if type(usage.get(key)) is int and usage[key] >= 0
                } or None
            self._validate_response(operation, data)
            audit["status"] = "ok"
            return data
        except requests.RequestException:
            audit["status"] = "transport_error"
            raise HMSBackendError("HMS transport failure; commit outcome may be unknown") from None
        except HMSBackendError:
            audit["status"] = "rejected_response"
            raise
        finally:
            audit["elapsed_s"] = time.monotonic() - started

    def audit_summary(self) -> dict[str, Any]:
        """Reported counters only; one missing counter makes its total unknown."""
        audits = self.audits
        totals = {}
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            values = [(item.get("usage") or {}).get(key) for item in audits]
            totals[key] = sum(values) if values and all(v is not None for v in values) else None
        return {
            "request_count": self.request_count,
            "max_requests": self._max_requests,
            "mode": self.mode,
            "usage": totals,
            "elapsed_s": sum(item["elapsed_s"] or 0.0 for item in audits),
        }
