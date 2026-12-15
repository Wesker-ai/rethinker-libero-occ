import json
import pytest
from pydantic import ValidationError
from experience_memory.structured_episode import EpisodeSummary, extract_episode_context
from experience_memory.planner_scene_contract import pop_scene_assessment


def note(text, ids=("A0",), camera="wrist", status="visual_hypothesis"):
    return {"description": text, "status": status, "camera": camera, "frame_ids": list(ids)}


def episode():
    return {
        "episode_id": "fail:step:0",
        "target_description": note("red package"),
        "trajectory": [note("first", ("A0",)), note("later", ("A1",))],
        "task_success": False,
        "outcome_source": "recorded_benchmark",
        "vla_steps": 280,
        "interference_observation": note("dark object", ("A1",)),
        "interference_hypothesis": "Possible visual distraction",
        "viewpoint_hints": [
            {
                "hypothesis": "May reveal target",
                "camera": "wrist",
                "direction": "right",
                "coordinate_frame": "image_plane",
                "frame_ids": ["A1"],
                "action_verified": False,
            }
        ],
        "limitations": ["Cause unknown"],
    }


def test_frame_refs_and_chronology_must_belong_to_source_episode():
    value = EpisodeSummary.model_validate(episode())
    value.validate_provenance(
        episode_id="fail:step:0", task_success=False, vla_steps=280, allowed_frame_ids=["A0", "A1"]
    )
    with pytest.raises(ValueError, match="another episode"):
        value.validate_provenance(
            episode_id="fail:step:0",
            task_success=False,
            vla_steps=280,
            allowed_frame_ids=["B0", "B1"],
        )
    item = episode()
    item["trajectory"].reverse()
    with pytest.raises(ValueError, match="chronological"):
        EpisodeSummary.model_validate(item).validate_provenance(
            episode_id="fail:step:0",
            task_success=False,
            vla_steps=280,
            allowed_frame_ids=["A0", "A1"],
        )


def test_direction_is_not_action_without_coordinate_evidence():
    item = episode()
    item["viewpoint_hints"][0]["coordinate_frame"] = "unknown"
    with pytest.raises(ValidationError):
        EpisodeSummary.model_validate(item)
    item = episode()
    item["viewpoint_hints"][0]["action_verified"] = True
    with pytest.raises(ValidationError):
        EpisodeSummary.model_validate(item)


def test_controller_trajectory_requires_authorized_event_id():
    item = episode()
    item["trajectory"][0] = {
        "description": "The observation motion reached its pose",
        "status": "controller_record",
        "camera": "none",
        "frame_ids": [],
        "controller_event_ids": ["controller:segment:1"],
    }
    value = EpisodeSummary.model_validate(item)
    with pytest.raises(ValueError, match="controller evidence"):
        value.validate_provenance(
            episode_id="fail:step:0",
            task_success=False,
            vla_steps=280,
            allowed_frame_ids=["A0", "A1"],
        )
    value.validate_provenance(
        episode_id="fail:step:0",
        task_success=False,
        vla_steps=280,
        allowed_frame_ids=["A0", "A1"],
        allowed_controller_ids=["controller:segment:1"],
    )


def test_only_source_linked_valid_episode_reaches_matching_card():
    payload = {
        "episode": episode(),
        "recorded_task_success": False,
        "recorded_vla_steps": 280,
        "manifest_frame_ids": ["A0", "A1"],
        "admission": "reviewed_for_advisory",
        "review_provenance": "human diagnostic review",
    }
    history = [
        {
            "source_records": [
                {
                    "event_id": "fail:step:0",
                    "source_text": "Canonical structured episode: " + json.dumps(payload),
                }
            ]
        }
    ]
    cards = [{"source_event_ids": ["fail:step:0"]}, {"source_event_ids": ["other:step:0"]}]
    result = extract_episode_context(history, cards)
    assert (
        result[0]["episode_context"][0]["visual_claims_status"]
        == "reviewed_diagnostic_still_hypotheses"
    )
    assert "episode_context" not in result[1]
    payload["recorded_task_success"] = True
    history[0]["source_records"][0]["source_text"] = "Canonical structured episode: " + json.dumps(
        payload
    )
    assert (
        "episode_context"
        not in extract_episode_context(history, [{"source_event_ids": ["fail:step:0"]}])[0]
    )


def test_unreviewed_visual_summary_is_not_admitted_to_planner():
    payload = {
        "episode": episode(),
        "recorded_task_success": False,
        "recorded_vla_steps": 280,
        "manifest_frame_ids": ["A0", "A1"],
        "admission": "candidate_unverified",
    }
    history = [
        {
            "source_records": [
                {
                    "event_id": "fail:step:0",
                    "source_text": "Canonical structured episode: " + json.dumps(payload),
                }
            ]
        }
    ]
    assert (
        "episode_context"
        not in extract_episode_context(history, [{"source_event_ids": ["fail:step:0"]}])[0]
    )


def test_scene_direction_needs_coordinate_frame_and_is_advisory():
    scene = {
        "target": {
            "visibility": "unknown",
            "appearance": "unknown",
            "camera": "unknown",
            "image_region": "unknown",
        },
        "candidate_obstacle": {
            "description": "dark object",
            "relation_to_target": "unknown",
            "identity_status": "candidate",
        },
        "observation": {
            "question": "Find target",
            "direction": "right",
            "coordinate_frame": "image_plane",
            "camera": "wrist",
            "evidence": "frame",
        },
        "history_match": "unknown",
    }
    payload = {"scene_assessment": scene}
    out = pop_scene_assessment(payload)
    assert out["observation"]["coordinate_frame"] == "image_plane" and payload == {}
    scene["observation"]["coordinate_frame"] = "unknown"
    with pytest.raises(ValueError):
        pop_scene_assessment({"scene_assessment": scene})
    scene["observation"].update(direction="unknown", camera="both")
    assert pop_scene_assessment({"scene_assessment": scene})["observation"]["camera"] == "both"
    scene["observation"].update(direction="right", coordinate_frame="image_plane")
    with pytest.raises(ValueError):
        pop_scene_assessment({"scene_assessment": scene})
