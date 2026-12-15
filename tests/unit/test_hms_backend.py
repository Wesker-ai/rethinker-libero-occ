"""HMS HTTP contract and isolation tests; no running HMS server or model needed."""

from copy import deepcopy
import json
from unittest.mock import MagicMock

import pytest
import requests

from experience_memory.hms_backend import HMSBackend, HMSBackendError


def backend(mode="frozen", **kwargs):
    result = HMSBackend(
        "http://hms.invalid",
        "experiment-a",
        ["split:train", "corpus:v1"],
        mode=mode,
        api_key="secret-key",
        **kwargs,
    )
    result._session.post = MagicMock()
    return result


def respond(client, body, status=200):
    response = MagicMock(status_code=status)
    response.json.return_value = body
    client._session.post.return_value = response
    return response


def fact(client, **updates):
    result = {
        "id": "fact-1",
        "text": "A prior attempt could not lift the blocked object.",
        "type": "experience",
        "entities": ["object"],
        "context": "measured feedback",
        "occurred_start": "2026-10-27T00:00:00+00:00",
        "occurred_end": None,
        "mentioned_at": "2026-10-27T00:00:00+00:00",
        "document_id": "episode-1",
        "metadata": {"event_hash": "sha256:example"},
        "chunk_id": "chunk-1",
        "tags": client.scope_tags,
        "source_fact_ids": None,
    }
    result.update(updates)
    return result


def retained(**updates):
    result = {
        "success": True,
        "bank_id": "experiment-a",
        "items_count": 1,
        "async": False,
        "operation_id": None,
        "operation_ids": None,
        "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
    }
    result.update(updates)
    return result


def retain(client):
    return client.retain(
        "episode-1",
        "Observed action outcome.",
        "2026-10-27T00:00:00Z",
        {"event_hash": "sha256:example", "split": "train"},
    )


def test_recall_real_schema_strict_scope_and_unmodified_provenance():
    client = backend()
    original = {
        "results": [
            fact(
                client,
                id="observation-1",
                type="observation",
                document_id=None,
                source_fact_ids=["fact-1"],
            )
        ],
        "trace": {"retrieval": {"method": "rrf"}},
        "entities": None,
        "chunks": None,
        "source_facts": {"fact-1": fact(client)},
    }
    before = deepcopy(original)
    respond(client, original)
    assert client.recall("blocked object", max_tokens=300, max_source_facts_tokens=200) == before
    assert original == before
    call = client._session.post.call_args
    assert call.args[0].endswith("/v1/default/banks/experiment-a/memories/recall")
    body = call.kwargs["json"]
    assert body["tags_match"] == "all_strict"
    assert body["tags"] == ["split:train", "corpus:v1", "hms-bank:experiment-a"]
    assert body["types"] == ["world", "experience", "observation"]
    assert body["budget"] == "low" and body["max_tokens"] == 300
    assert body["include"] == {
        "entities": None,
        "chunks": None,
        "source_facts": {"max_tokens": 200},
    }
    assert client.audits[0]["usage"] is None
    assert client.audit_summary()["usage"]["total_tokens"] is None
    assert client.audits[0]["elapsed_s"] >= 0


def test_retain_exact_http_contract_and_usage():
    client = backend("train", timeout_s=12, max_requests=1)
    respond(client, retained())
    assert retain(client)["success"] is True
    call = client._session.post.call_args
    assert call.args[0].endswith("/v1/default/banks/experiment-a/memories")
    assert call.kwargs["allow_redirects"] is False
    assert call.kwargs["timeout"] == 12
    body = call.kwargs["json"]
    assert body["async"] is False
    assert body["items"][0]["document_id"] == "episode-1"
    assert body["items"][0]["update_mode"] == "replace"
    assert body["items"][0]["tags"] == client.scope_tags
    assert "secret-key" not in json.dumps(client.audits)
    assert client.audit_summary()["usage"]["total_tokens"] == 14
    assert client._session.get_adapter("https://").max_retries.total == 0


def test_frozen_rejects_writes_before_any_request():
    client = backend()
    with pytest.raises(HMSBackendError, match="frozen"):
        retain(client)
    assert client.request_count == 0 and client.audits == []
    client._session.post.assert_not_called()


def test_document_inspection_reports_count_and_is_audited():
    client = backend("train")
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "id": "episode-1",
        "bank_id": "experiment-a",
        "memory_unit_count": 0,
    }
    client._session.get = MagicMock(return_value=response)
    assert client.document_info("episode-1")["memory_unit_count"] == 0
    assert client.request_count == 1 and client.audits[0]["status"] == "ok"
    response.json.return_value["bank_id"] = "other"
    with pytest.raises(HMSBackendError):
        client.document_info("episode-1")
    assert client.audits[-1]["status"] == "rejected_response"


@pytest.mark.parametrize(
    "updates",
    [
        {"async": True, "operation_id": "queued-op"},
        {"async": None},
        {"bank_id": "other-bank"},
        {"success": False},
        {"items_count": 0},
    ],
)
def test_nonready_or_wrong_retain_response_is_never_success(updates):
    client = backend("train")
    respond(client, retained(**updates))
    with pytest.raises(HMSBackendError):
        retain(client)
    assert client.audits[0]["status"] == "rejected_response"


@pytest.mark.parametrize(
    "tags", [None, [], ["split:train"], ["split:test", "corpus:v1", "hms-bank:experiment-a"]]
)
@pytest.mark.parametrize("source", [False, True])
def test_scope_violation_in_results_or_source_facts_fails_closed(tags, source):
    client = backend()
    body = {"results": [fact(client)]}
    if source:
        body["source_facts"] = {"bad-fact": fact(client, id="bad-fact", tags=tags)}
    else:
        body["results"][0]["tags"] = tags
    respond(client, body)
    with pytest.raises(HMSBackendError, match="scope"):
        client.recall("query")


def test_optional_bank_echo_is_checked_and_empty_result_is_valid():
    client = backend()
    respond(client, {"results": [], "bank_id": "wrong"})
    with pytest.raises(HMSBackendError, match="bank"):
        client.recall("query")
    respond(client, {"results": [], "trace": None})
    assert client.recall("query")["results"] == []


def test_conflicting_bank_tag_is_rejected_even_if_required_tags_are_present():
    client = backend()
    respond(client, {"results": [fact(client, tags=client.scope_tags + ["hms-bank:other"])]})
    with pytest.raises(HMSBackendError, match="scope"):
        client.recall("query")


@pytest.mark.parametrize(
    "extra_tag", ["split:test", "provenance:oracle", "fixture:other", "corpus:v2"]
)
@pytest.mark.parametrize("source", [False, True])
def test_mixed_scope_dimensions_in_results_or_sources_are_never_adopted(extra_tag, source):
    client = HMSBackend(
        "http://hms.invalid",
        "experiment-a",
        ["split:train", "provenance:vision", "fixture:phase0-20261027", "corpus:v1"],
    )
    client._session.post = MagicMock()
    observation = fact(client, id="observation-1", type="observation", source_fact_ids=["fact-1"])
    body = {"results": [observation], "source_facts": {"fact-1": fact(client)}}
    target = body["source_facts"]["fact-1"] if source else body["results"][0]
    target["tags"] = client.scope_tags + [extra_tag]
    before = deepcopy(body)
    respond(client, body)
    with pytest.raises(HMSBackendError, match="scope dimensions"):
        client.recall("query")
    assert client.request_count == 1
    assert client.audits[0]["status"] == "rejected_response"
    assert body == before  # Fail closed instead of rewriting a mixed observation.


def test_additional_ordinary_tags_are_preserved_on_results_and_sources():
    client = backend()
    original = {
        "results": [fact(client, tags=client.scope_tags + ["topic:grasp", "reviewed"])],
        "source_facts": {"fact-1": fact(client, tags=client.scope_tags + ["source:robot"])},
    }
    before = deepcopy(original)
    respond(client, original)
    assert client.recall("query") == before
    assert original == before


def test_dimension_exactness_only_applies_to_dimensions_in_client_scope():
    client = backend()  # Requires split/corpus; does not constrain provenance or fixture.
    body = {"results": [fact(client, tags=client.scope_tags + ["provenance:vision", "fixture:a"])]}
    respond(client, body)
    assert client.recall("query") == body


@pytest.mark.parametrize("status", [302, 401, 429, 500])
def test_errors_never_retry_redirect_or_leak_body(status):
    client = backend(max_requests=1)
    respond(client, {"detail": "secret-key http://hms.invalid query contents"}, status)
    with pytest.raises(HMSBackendError) as error:
        client.recall("private query")
    with pytest.raises(HMSBackendError, match="budget"):
        client.recall("private query")
    assert client._session.post.call_count == 1
    assert client.request_count == 1
    safe = str(error.value) + json.dumps(client.audits)
    assert "secret-key" not in safe and "hms.invalid" not in safe and "private query" not in safe


def test_timeout_outcome_is_unknown_and_counted_without_retry():
    client = backend("train", max_requests=1)
    client._session.post.side_effect = requests.Timeout("secret-key http://hms.invalid")
    with pytest.raises(HMSBackendError, match="unknown") as error:
        retain(client)
    assert client._session.post.call_count == client.request_count == 1
    assert client.audits[0]["status"] == "transport_error"
    assert "secret-key" not in str(error.value)
    assert client.audit_summary()["usage"]["total_tokens"] is None


@pytest.mark.parametrize(
    "body",
    [[], None, {}, {"results": {}}, {"results": ["bad"]}, {"results": [], "source_facts": []}],
)
def test_bad_json_shapes_are_not_silently_empty_memory(body):
    client = backend()
    respond(client, body)
    with pytest.raises(HMSBackendError):
        client.recall("query")


def test_invalid_json_is_sanitized():
    client = backend()
    response = respond(client, None)
    response.json.side_effect = ValueError("secret-key")
    with pytest.raises(HMSBackendError, match="invalid JSON") as error:
        client.recall("query")
    assert "secret-key" not in str(error.value)


def test_partial_or_missing_usage_is_not_zero_and_audit_is_copied():
    client = backend("train")
    respond(client, retained())
    retain(client)
    respond(client, {"results": []})
    client.recall("query")
    assert client.audit_summary()["usage"] == {
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
    }
    audits = client.audits
    audits[0]["usage"]["total_tokens"] = 999
    assert client.audits[0]["usage"]["total_tokens"] == 14


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout_s": 601},
        {"timeout_s": 0},
        {"timeout_s": float("nan")},
        {"max_requests": -1},
        {"max_requests": True},
        {"mode": "online"},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        backend(**kwargs)


def test_empty_scopes_and_credential_urls_rejected():
    with pytest.raises(ValueError):
        HMSBackend("http://hms.invalid", "bank", [])
    with pytest.raises(ValueError):
        HMSBackend("http://user:password@hms.invalid", "bank", ["train"])
    with pytest.raises(ValueError):
        HMSBackend("http://hms.invalid", "bank", ["hms-bank:other"])


def test_invalid_input_does_not_consume_budget():
    client = backend("train", max_requests=0)
    with pytest.raises(ValueError):
        client.retain("doc", "event", "not-a-timestamp", {})
    with pytest.raises(ValueError):
        client.recall("query", types=["opinion"])
    assert client.request_count == 0
    with pytest.raises(HMSBackendError, match="budget"):
        client.recall("query")


def typed_client(tags):
    client = HMSBackend("http://hms.invalid", "experiment-a", tags, mode="train")
    client._session.post = MagicMock()
    return client


def experience_metadata(**updates):
    metadata = {
        "schema_version": "verified_memory.experience/v1",
        "task_split": "diagnostic",
        "observation_regime": "oracle_diagnostic",
        "fixture_id": "phase0-20261027",
    }
    metadata.update(updates)
    return metadata


@pytest.mark.parametrize(
    "metadata,tags",
    [
        # Diagnostic evidence must never be silently relabelled by destination tags.
        (experience_metadata(), ["split:train", "provenance:oracle", "fixture:phase0-20261027"]),
        (experience_metadata(), ["split:dev", "provenance:oracle", "fixture:phase0-20261027"]),
        (
            experience_metadata(task_split="dev", observation_regime="vision"),
            ["split:train", "provenance:vision"],
        ),
        # Even matching split tags cannot legitimize oracle evidence in train/dev.
        (experience_metadata(task_split="train"), ["split:train", "provenance:oracle"]),
        (experience_metadata(task_split="dev"), ["split:dev", "provenance:oracle"]),
        (
            experience_metadata(task_split="test", observation_regime="vision"),
            ["split:test", "provenance:vision"],
        ),
        (
            experience_metadata(task_split="train", observation_regime="vision"),
            ["split:train", "provenance:state"],
        ),
        (
            experience_metadata(task_split="dev", observation_regime="state"),
            ["split:dev", "provenance:vision"],
        ),
        (experience_metadata(), ["split:diagnostic", "provenance:oracle", "fixture:other"]),
        (experience_metadata(), ["split:diagnostic", "provenance:oracle"]),
        (
            experience_metadata(fixture_id=""),
            ["split:diagnostic", "provenance:oracle", "fixture:phase0-20261027"],
        ),
        (
            experience_metadata(fixture_id="   "),
            ["split:diagnostic", "provenance:oracle", "fixture:phase0-20261027"],
        ),
        (
            experience_metadata(),
            ["split:diagnostic", "split:train", "provenance:oracle", "fixture:phase0-20261027"],
        ),
        (
            experience_metadata(),
            [
                "split:diagnostic",
                "provenance:oracle",
                "provenance:vision",
                "fixture:phase0-20261027",
            ],
        ),
        (
            experience_metadata(),
            ["split:diagnostic", "provenance:oracle", "fixture:phase0-20261027", "fixture:other"],
        ),
        # Partial typed metadata also activates validation, even without schema_version.
        ({"task_split": "train"}, ["split:train", "provenance:vision"]),
        ({"observation_regime": "vision"}, ["split:train", "provenance:vision"]),
        ({"schema_version": "verified_memory.experience/v1"}, ["split:train", "provenance:vision"]),
    ],
)
def test_typed_scope_rejections_make_zero_http_requests(metadata, tags):
    client = typed_client(tags)
    with pytest.raises(HMSBackendError):
        client.retain("typed-event", "Observed feedback.", "2026-10-27T00:00:00Z", metadata)
    assert client.request_count == 0 and client.audits == []
    client._session.post.assert_not_called()


def test_typed_diagnostic_retain_preserves_matching_fixture_and_provenance():
    tags = ["split:diagnostic", "provenance:oracle", "fixture:phase0-20261027"]
    client = typed_client(tags)
    respond(client, retained())
    metadata = experience_metadata()
    assert (
        client.retain("typed-event", "Observed feedback.", "2026-10-27T00:00:00Z", metadata)[
            "success"
        ]
        is True
    )
    item = client._session.post.call_args.kwargs["json"]["items"][0]
    assert item["metadata"] == metadata
    assert item["tags"] == tags + ["hms-bank:experiment-a"]
    assert client.request_count == 1


@pytest.mark.parametrize(
    "split,regime,provenance", [("train", "vision", "vision"), ("dev", "state", "state")]
)
def test_typed_train_and_dev_retain_with_matching_scope(split, regime, provenance):
    client = typed_client([f"split:{split}", f"provenance:{provenance}"])
    respond(client, retained())
    metadata = {"task_split": split, "observation_regime": regime}
    assert (
        client.retain("typed-event", "Observed feedback.", "2026-10-27T00:00:00Z", metadata)[
            "success"
        ]
        is True
    )
    assert client.request_count == 1
