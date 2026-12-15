"""Separate endpoint net change, local interaction and recorded task outcome."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ObjectChange(Strict):
    object_description: str = Field(min_length=1, max_length=250)
    change: str = Field(min_length=1, max_length=450)


class EndpointReview(Strict):
    target_description: str = Field(min_length=1, max_length=350)
    start_visibility: Literal["visible", "partial", "not_identified"]
    end_visibility: Literal["visible", "partial", "not_identified"]
    net_target_displacement: Literal["significant", "not_significant", "unknown"]
    target_end_relation_to_goal: Literal["inside", "outside", "unknown"]
    environment_changes: list[ObjectChange] = Field(max_length=3)
    evidence: str = Field(min_length=1, max_length=600)
    limitations: str = Field(min_length=1, max_length=450)


class ProcessReview(Strict):
    visible_interaction: str = Field(min_length=1, max_length=500)
    interfering_object: str = Field(min_length=1, max_length=350)
    interference_hypothesis: str = Field(min_length=1, max_length=500)
    wrong_object_interaction: Literal["supported", "possible", "unknown"]
    local_target_motion: Literal["observed", "not_established"]
    grasp_status: Literal["supported", "not_established"]
    possible_execution_error: str = Field(min_length=1, max_length=450)
    limitations: str = Field(min_length=1, max_length=450)


def choose_partition_frames(manifest):
    """Fixed endpoints plus two uniformly selected adjacent process windows."""
    by_step = {}
    for row in manifest:
        if row.get("phase") == "vla":
            n = row.get("control_step")
            if type(n) is not int:
                raise ValueError("control step must be integer")
            by_step[n] = row
    frames = [by_step[k] for k in sorted(by_step)]
    if len(frames) < 2:
        raise ValueError("two execution frames required")
    windows = []
    seen = set()
    if len(frames) >= 4:
        for fraction in (1 / 3, 2 / 3):
            i = max(1, min(len(frames) - 3, round((len(frames) - 1) * fraction)))
            pair = (frames[i], frames[i + 1])
            key = tuple(x["control_step"] for x in pair)
            if key not in seen:
                windows.append(pair)
                seen.add(key)
    return (frames[0], frames[-1]), windows


def combine_review(endpoint, process, *, official_task_success):
    """Never infer whether motion ever occurred from endpoint similarity alone."""
    if type(official_task_success) is not bool:
        raise ValueError("official outcome must be boolean")
    net = endpoint.get("net_target_displacement") if endpoint else "unknown"
    warnings = []
    if (
        endpoint
        and "not_identified" in (endpoint["start_visibility"], endpoint["end_visibility"])
        and net != "unknown"
    ):
        warnings.append(
            "Net displacement claim has an endpoint with unidentified target; applicability requires verification."
        )
    if endpoint and (
        (official_task_success and endpoint["target_end_relation_to_goal"] == "outside")
        or (not official_task_success and endpoint["target_end_relation_to_goal"] == "inside")
    ):
        warnings.append(
            "Visual goal relation and official task state disagree; retain both and investigate."
        )
    # Keep full prompts/model output in the audit file, not in the retrieved memory.
    process_evidence = [
        {k: x[k] for k in ("window", "status", "source_refs", "step_gap", "analysis") if k in x}
        for x in process
    ]
    return {
        "endpoint_visual_hypothesis": endpoint,
        "process_visual_hypotheses": process_evidence,
        "recorded_task_state": {
            "success": official_task_success,
            "source": "benchmark_controller",
            "completion": "completed" if official_task_success else "not_completed",
        },
        "interpretation": {
            "net_displacement_visual_verdict": net,
            "intermediate_transport_history": "not_reconstructed_from_endpoints",
            "local_motion_evidence_present": any(
                x.get("analysis", {}).get("local_target_motion") == "observed" for x in process
            ),
            "note": "Endpoint net change, local interaction, and task completion are distinct. Failure does not negate every useful scene change.",
        },
        "conflicts": warnings,
        "admission": "candidate_unverified_no_automatic_rule_activation",
    }
