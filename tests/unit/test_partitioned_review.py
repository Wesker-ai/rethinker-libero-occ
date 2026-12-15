import json
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import ValidationError

from experience_memory.partitioned_review import (
    EndpointReview,
    ProcessReview,
    choose_partition_frames,
    combine_review,
)
from experiments.partitioned_visual_review import review_episode


def endpoint(**updates):
    result = dict(
        target_description="red carton partly hidden",
        start_visibility="partial",
        end_visibility="partial",
        net_target_displacement="not_significant",
        target_end_relation_to_goal="outside",
        environment_changes=[],
        evidence="START and END show a similar position.",
        limitations="No full trajectory.",
    )
    result.update(updates)
    return result


def process(**updates):
    result = dict(
        visible_interaction="Dark surface near gripper.",
        interfering_object="dark surface",
        interference_hypothesis="May obscure the target.",
        wrong_object_interaction="possible",
        local_target_motion="not_established",
        grasp_status="not_established",
        possible_execution_error="Target selection uncertain.",
        limitations="Only two frames.",
    )
    result.update(updates)
    return result


def test_partition_uses_execution_boundaries_and_adjacent_saved_frames():
    frames = [
        dict(file=str(i), phase="vla", control_step=50 + i * 4, vla_step=i * 4) for i in range(10)
    ]
    duplicate = dict(frames[-1], file="exact_final")
    endpoints, windows = choose_partition_frames(
        [dict(phase="settle", control_step=48), *reversed(frames), duplicate]
    )
    assert [x["control_step"] for x in endpoints] == [50, 86]
    assert endpoints[-1]["file"] == "exact_final"
    assert [[a["control_step"], b["control_step"]] for a, b in windows] == [[62, 66], [74, 78]]


def test_empty_execution_does_not_replace_it_with_settle_frames():
    with pytest.raises(ValueError):
        choose_partition_frames(
            [dict(phase="settle", control_step=4), dict(phase="vla", control_step=8)]
        )


def test_net_displacement_does_not_decide_whether_motion_occurred_or_task_completed():
    window = dict(
        window=0,
        status="parsed_candidate",
        analysis=process(local_target_motion="observed"),
        raw="full private audit",
        prompt="not retrieved",
        step_gap=4,
    )
    out = combine_review(endpoint(), [window], official_task_success=False)
    assert out["interpretation"]["net_displacement_visual_verdict"] == "not_significant"
    assert (
        out["interpretation"]["intermediate_transport_history"]
        == "not_reconstructed_from_endpoints"
    )
    assert out["interpretation"]["local_motion_evidence_present"] is True
    assert out["recorded_task_state"]["completion"] == "not_completed"
    assert "raw" not in out["process_visual_hypotheses"][0]
    assert "prompt" not in out["process_visual_hypotheses"][0]
    moved = combine_review(
        endpoint(net_target_displacement="significant"), [], official_task_success=False
    )
    assert moved["interpretation"]["net_displacement_visual_verdict"] == "significant"


def test_unseen_target_and_visual_controller_conflicts_are_preserved():
    out = combine_review(
        endpoint(start_visibility="not_identified", target_end_relation_to_goal="inside"),
        [],
        official_task_success=False,
    )
    assert len(out["conflicts"]) == 2
    assert out["endpoint_visual_hypothesis"]["target_end_relation_to_goal"] == "inside"
    assert out["recorded_task_state"]["success"] is False
    with pytest.raises(ValueError):
        combine_review(None, [], official_task_success="false")


def test_role_contracts_reject_cross_stage_claims():
    EndpointReview.model_validate(endpoint())
    ProcessReview.model_validate(process())
    with pytest.raises(ValidationError):
        EndpointReview.model_validate(endpoint(grasp_status="supported"))
    with pytest.raises(ValidationError):
        ProcessReview.model_validate(process(task_success=True))


class FakeBackend:
    def __init__(self):
        self.calls = []

    def content(self, content, budget):
        self.calls.append(content)
        result = endpoint() if len(self.calls) == 1 else process()
        return SimpleNamespace(raw_response=json.dumps(result), provenance={"mock": True})


def test_actual_inputs_crop_camera_only_and_isolate_outcome_from_both_visual_jobs(tmp_path):
    rows = []
    for i in range(10):
        im = Image.new("RGB", (40, 12), "red")
        im.paste(Image.new("RGB", (20, 12), "blue"), (20, 0))
        im.save(tmp_path / f"{i}.png")
        rows.append(dict(file=f"{i}.png", phase="vla", control_step=50 + i * 4, vla_step=i * 4))
    (tmp_path / "frame_manifest.json").write_text(json.dumps(rows))
    backend = FakeBackend()
    result = review_episode(
        tmp_path, {"task_success": True, "decisions": "PLANNER_SECRET"}, backend=backend
    )
    assert result["status"] == "complete_candidate_unverified"
    assert len(backend.calls) == 3
    for index, content in enumerate(backend.calls):
        images = [x["image"] for x in content if x["type"] == "image"]
        assert len(images) == 2
        assert all(im.size == ((20, 12) if index == 0 else (40, 12)) for im in images)
        assert all(
            im.getpixel((im.width - 1, 0)) == ((255, 0, 0) if index == 0 else (0, 0, 255))
            for im in images
        )
        text = " ".join(x["text"] for x in content if x["type"] == "text")
        assert "PLANNER_SECRET" not in text and "task_success" not in text
    assert result["parsed"]["recorded_task_state"]["success"] is True
    assert result["official_task_state_to_visual_model"] is False
    assert result["prompt_version"] == "v3_full_task"
    assert (
        '"$defs"' in backend.calls[0][-1]["text"]
    )  # Nested objects are specified, not merely named.
    assert all(
        "pick up the milk and place it in the basket" in call[-1]["text"] for call in backend.calls
    )
    assert result["parsed"]["conflicts"]  # The mock sees outside; controller says success.


def test_invalid_model_json_stays_invalid_without_fallback_or_retry(tmp_path):
    for i in range(2):
        Image.new("RGB", (40, 12)).save(tmp_path / f"{i}.png")
    (tmp_path / "frame_manifest.json").write_text(
        json.dumps(
            [dict(file=f"{i}.png", phase="vla", control_step=i, vla_step=i) for i in range(2)]
        )
    )

    class BadBackend:
        calls = 0

        def content(self, content, budget):
            self.calls += 1
            return SimpleNamespace(raw_response="not json", provenance={})

    backend = BadBackend()
    result = review_episode(tmp_path, {"task_success": False}, backend=backend)
    assert backend.calls == 1 and result["status"] == "partial_or_invalid"
    assert result["parsed"]["interpretation"]["net_displacement_visual_verdict"] == "unknown"
