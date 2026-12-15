"""Continuous bookkeeping/provenance tests; no visual or robot evaluation."""

import json

import pytest

from experience_memory.continuous_state import ContinuousEpisodeState


def obs(*labels, detector="image_model", localizer="rgbd_estimate", valid=True):
    return {
        "detections": [
            {"label": label, "bbox": [0, 0, 10, 10], "confidence": 0.9} for label in labels
        ],
        "observation_metadata": {
            "detector": {"source": detector},
            "localizer": {"source": localizer},
            "backend_read": {"valid": valid},
        },
    }


def act(state, *, mission="MOVE_ASIDE", success=False, before=0, step=0):
    state.record_action(
        {"mission": mission, "target": "box"},
        {"primitive_success": success, "success": False},
        step_index=step,
        before_index=before,
        after_index=before + 1,
    )


def test_failed_physical_attempt_invalidates_then_reobserves_without_losing_history():
    state = ContinuousEpisodeState("episode")
    state.observe(obs("apple", "box"), 0)
    act(state)
    assert state.current_detection_labels() == ()
    assert state.snapshot()["current_report_invalidated"] is True
    state.observe(obs("box"), 1)
    snapshot = state.snapshot()
    assert snapshot["current_reported_labels"] == ["box"]
    assert snapshot["observations"][0]["detections"][0]["label"] == "apple"
    assert snapshot["invalidations"][0]["affected_entities"] is None
    assert snapshot["actions"][0]["primitive_success"] is False
    assert snapshot["absence_established"] is False
    history = json.loads(state.context_text())["recent_history"]
    assert history[0]["invalidated_for_current_use"] is True


@pytest.mark.parametrize("outcome", [True, False, None, "false", 0])
def test_unknown_action_and_every_outcome_invalidate_other_objects(outcome):
    state = ContinuousEpisodeState("episode")
    state.observe(obs("apple", "box", "plate"), 0)
    act(state, mission="UNRECOGNIZED_PHYSICAL_OPERATION", success=outcome)
    assert state.current_detection_labels() == ()
    event = state.snapshot()["actions"][0]
    assert event["primitive_success"] is (outcome if type(outcome) is bool else None)
    assert event["causal_failure_attribution"] is None


def test_reobservation_non_detection_never_proves_absence_or_restores_old_detection():
    state = ContinuousEpisodeState("episode")
    state.observe(obs("apple"), 0)
    act(state, mission="REOBSERVE")
    state.observe(obs(), 1)
    assert not state.current_detection_labels()
    assert state.snapshot()["absence_established"] is False
    assert state.snapshot()["invalidations"] == []
    assert "Non-detection does not establish absence" in state.context_text()
    history = json.loads(state.context_text())["recent_history"]
    assert history[0]["superseded_by_newer_observation"] is True


def test_hypothesis_cannot_create_detection_or_verified_evidence():
    state = ContinuousEpisodeState("episode")
    state.observe(obs("box"), 0)
    state.record_hypothesis("apple might be behind the box", step_index=0)
    assert state.current_detection_labels() == ("box",)
    assert state.snapshot()["hypotheses"][0]["verified"] is False
    with pytest.raises(ValueError):
        state.record_hypothesis("apple exists", step_index=0, source="verified")


@pytest.mark.parametrize(
    "detector,localizer",
    [
        ("oracle_labels", "rgbd_estimate"),
        ("image_model", "simulator_actor_pose"),
        ("oracle_labels", "simulator_actor_pose"),
    ],
)
def test_explicit_vision_excludes_privileged_reports_but_preserves_audit(detector, localizer):
    state = ContinuousEpisodeState("episode", observation_regime="vision")
    state.observe(obs("secret_apple", detector=detector, localizer=localizer), 0)
    assert state.current_detection_labels() == ()
    assert "secret_apple" not in state.context_text()
    report = state.snapshot()["observations"][0]
    assert report["detections"][0]["label"] == "secret_apple"
    assert report["provenance"]["protocol_status"] == "excluded_privileged_input"
    assert report["provenance"]["physical_evidence_verified"] is False


def test_oracle_diagnostic_context_keeps_source_and_no_physical_claim():
    state = ContinuousEpisodeState("episode", observation_regime="oracle_diagnostic")
    state.observe(obs("apple", detector="oracle_labels", localizer="simulator_actor_pose"), 0)
    context = json.loads(state.context_text())
    assert context["current_reported_labels"] == ["apple"]
    assert context["latest_provenance"]["privileged_inputs"] is True
    assert context["latest_provenance"]["physical_evidence_verified"] is False


def test_late_valid_sources_never_upgrade_past_missing_or_invalid_sources():
    state = ContinuousEpisodeState("episode", observation_regime="vision")
    first = obs("apple")
    first.pop("observation_metadata")
    state.observe(first, 0)
    state.observe(obs("box"), 1)
    reports = state.snapshot()["observations"]
    assert reports[0]["provenance"]["protocol_status"] == "unverified_input"
    assert reports[1]["provenance"]["protocol_status"] == "compatible_declared_sources"
    assert all(not r["provenance"]["physical_evidence_verified"] for r in reports)


def test_hidden_state_and_arbitrary_metadata_never_enter_working_memory():
    state = ContinuousEpisodeState("episode")
    observation = obs("box")
    observation["hidden_state"] = "SECRET_POSE"
    observation["observation_metadata"]["private_data"] = "SECRET_POSE"
    observation["image"] = object()
    state.observe(observation, 0)
    state.record_action(
        {"mission": "MOVE_ASIDE", "target": "box", "hidden_pose": "SECRET_POSE"},
        {"simulator_contacts": "SECRET_POSE", "primitive_status": "SECRET_POSE"},
        0,
        0,
        1,
    )
    assert "SECRET_POSE" not in json.dumps(state.snapshot())
    assert "SECRET_POSE" not in state.context_text()


def test_snapshot_and_input_mutation_cannot_rewrite_audit():
    state = ContinuousEpisodeState("episode")
    observation = obs("apple")
    state.observe(observation, 0)
    observation["detections"][0]["bbox"][0] = 999
    snapshot = state.snapshot()
    snapshot["observations"][0]["detections"][0]["label"] = "rewrite"
    assert state.current_detection_labels() == ("apple",)
    assert state.snapshot()["observations"][0]["detections"][0]["bbox"][0] == 0


def test_context_is_bounded_and_audit_complete_even_for_long_inputs():
    state = ContinuousEpisodeState("episode", max_context_chars=1200, max_recent_events=3)
    for i in range(12):
        state.observe(obs("apple" + "x" * 3000), i)
        state.record_hypothesis("candidate " + "x" * 3000, step_index=i)
    text = state.context_text()
    context = json.loads(text)
    assert len(text) <= 1200
    assert context["context_items_omitted"] > 0
    assert "not verified 3D localization" in context["limits"]
    assert len(state.snapshot()["observations"]) == 12
    assert len(state.snapshot()["hypotheses"]) == 12


def test_safe_camera_and_repetition_audit_enters_context_without_absence_claims():
    state = ContinuousEpisodeState("camera-episode")
    observation = obs("apple")
    observation["observation_metadata"].update(
        {
            "camera": "robot0_eye_in_hand",
            "image_sha256": "a" * 64,
            "same_pixels_as_previous_observation": True,
            "same_camera_as_previous_observation": True,
            "new_evidence_verified": True,  # untrusted producer assertion
            "acquisition": {"requested_camera": "robot0_eye_in_hand"},
        }
    )
    observation["observation_metadata"]["backend_read"].update(
        {"sim_time": 1.25, "acquisition_mode": "cached_observables", "oracle_pose": "SECRET"}
    )
    state.observe(observation, 0)
    context = json.loads(state.context_text())
    view = context["latest_view_audit"]
    assert view["camera"] == "robot0_eye_in_hand"
    assert view["image_sha256"] == "a" * 64
    assert view["sim_time"] == 1.25
    assert view["same_pixels_as_previous_observation"] is True
    assert view["new_evidence_verified"] is False
    assert state.snapshot()["absence_established"] is False
    assert "SECRET" not in state.context_text()


def test_indices_prevent_rewrite_and_wrong_action_observation_binding():
    state = ContinuousEpisodeState("episode")
    state.observe(obs("box"), 0)
    with pytest.raises(ValueError, match="Expected observation_index"):
        state.observe(obs("apple"), 0)
    with pytest.raises(ValueError, match="latest observation"):
        state.record_action({}, {}, 0, 1, 2)
    act(state)
    with pytest.raises(ValueError, match="previous action"):
        act(state, step=1)
    with pytest.raises(ValueError, match="Expected observation_index"):
        state.observe(obs("apple"), 2)
    state.observe(obs("apple"), 1)
    with pytest.raises(ValueError, match="must increase"):
        act(state, before=1, step=0)


def test_malformed_provenance_remains_unverified_without_crashing():
    state = ContinuousEpisodeState("episode")
    state.observe(obs("apple", detector=["oracle_labels"], valid="true"), 0)
    provenance = state.snapshot()["observations"][0]["provenance"]
    assert provenance["protocol_status"] == "unverified_input"
    assert provenance["detector_source"] == "unrecognized"
    assert provenance["valid_image"] is None


def test_step_exception_keeps_unknown_outcomes_and_invalidates_without_fabricating_observation():
    state = ContinuousEpisodeState("episode")
    state.observe(obs("apple"), 0)
    state.record_action(
        {"mission": "MOVE_ASIDE", "target": "box"},
        {"primitive_success": True, "success": True},
        0,
        0,
        0,
        disposition="attempt_error",
    )
    snapshot = state.snapshot()
    assert snapshot["awaiting_observation_index"] == 1
    assert len(snapshot["observations"]) == 1
    assert snapshot["current_reported_labels"] == []
    event = snapshot["actions"][0]
    assert event["disposition"] == "attempt_error"
    assert event["observation_returned"] is False
    assert event["primitive_success"] is None
    assert event["task_success"] is None
    state.observe(obs("box"), 1)
    assert state.current_detection_labels() == ("box",)
