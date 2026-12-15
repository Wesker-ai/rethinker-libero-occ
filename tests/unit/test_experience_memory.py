from datetime import datetime, timezone
import importlib.util
from pathlib import Path

import pytest

from experience_memory.schema import ExperienceRecord, append_event


def event(**updates):
    data = dict(
        event_id="episode/1",
        granularity="skill_attempt",
        observed_at=datetime(2026, 10, 27, tzinfo=timezone.utc),
        task_goal="Put target in basket",
        executor_version="fixed-controller",
        observation_regime="vision",
        task_split="train",
        executed_actions=("move_aside(blocker)",),
        disposition="executed",
        primitive_success=True,
        task_success=False,
        termination_reason="continue",
        evidence_refs=("frames/after.png",),
    )
    return ExperienceRecord(**(data | updates))


def test_subgoal_success_survives_task_failure():
    record = event()
    assert '"primitive_success": true' in record.memory_content()
    assert '"task_success": false' in record.memory_content()
    assert record.can_retain_as_experience


@pytest.mark.parametrize(
    "updates",
    [
        dict(disposition="rejected", executed_actions=()),
        dict(disposition="stopped", executed_actions=()),
        dict(disposition="error", infrastructure_error=True),
    ],
)
def test_no_phantom_experience(updates):
    record = event(**updates)
    assert not record.can_retain_as_experience
    with pytest.raises(ValueError):
        record.retain_arguments()


def test_frozen_test_data_is_not_training_memory():
    with pytest.raises(ValueError, match="Test events"):
        event(task_split="test").retain_arguments()


def test_diagnostic_evidence_requires_explicit_fixture_and_split():
    with pytest.raises(ValueError, match="diagnostic split"):
        event(observation_regime="oracle_diagnostic").retain_arguments()
    with pytest.raises(ValueError, match="fixture_id"):
        event(task_split="diagnostic").retain_arguments()
    record = event(
        task_split="diagnostic",
        observation_regime="oracle_diagnostic",
        fixture_id="phase0-20261027",
    )
    assert record.retain_arguments()["metadata"]["fixture_id"] == "phase0-20261027"
    assert "phase0-20261027" not in record.memory_content()


def test_journal_is_idempotent_and_conflicts_fail(tmp_path):
    path = tmp_path / "events.jsonl"
    assert append_event(path, event())
    assert not append_event(path, event())
    with pytest.raises(ValueError, match="Conflicting"):
        append_event(path, event(task_success=True))
    assert len(path.read_text().splitlines()) == 1


def test_provenance_not_in_model_text():
    record = event(event_id="hidden-seed-42", evidence_refs=("secret/state.json",))
    assert "hidden-seed" not in record.memory_content()
    assert "secret/state" not in record.memory_content()
    assert record.retain_arguments()["metadata"]["event_id"] == "hidden-seed-42"


def test_timestamp_must_be_aware():
    with pytest.raises(ValueError, match="timezone"):
        event(observed_at=datetime(2026, 10, 27))


def test_hidden_state_changes_do_not_affect_fixture_content():
    path = Path(__file__).resolve().parents[2] / "scripts/experiments/prepare_hms_fixture.py"
    spec = importlib.util.spec_from_file_location("prepare_hms_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raw = dict(
        episode=0,
        started_at="2026-10-27T00:00:00+00:00",
        elapsed_s=2,
        grasp={},
        pick_label="milk",
        place_label="basket",
        place_attempted=True,
        check_success=True,
        carried=True,
        termination_reason="success",
        initial_positions={"hidden": [1, 2, 3]},
        initial_state_sha256="a",
    )
    manifest = dict(
        run_id="run",
        task={"instruction": "Put milk in basket"},
        source_sha256={"src/robot/libero_backend.py": "abc"},
    )
    before = module.convert_record(raw, manifest, "source#L1")
    raw.update(initial_positions={"hidden": [9, 9, 9]}, initial_state_sha256="b", seed=999)
    after = module.convert_record(raw, manifest, "source#L1")
    assert before.memory_content() == after.memory_content()
    assert after.primitive_success is None
    assert after.observed_at.second == 2
