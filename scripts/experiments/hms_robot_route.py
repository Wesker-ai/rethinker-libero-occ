"""Live robot routing using HMS and a versioned, immutable task policy."""

from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json, os
from pathlib import Path
from experience_memory.robot_hms import HMSRobotMemory, RobotTaskContract, StableTaskPrompt
from perception.scene_understanding import SceneUnderstandingError
from perception.vlm_scene_provider import BackendResponse
from experiments.run_memory_route_probe_20261102 import RouteProcessor, parse_route
from experiments.run_agent_grasp_multiview_probe_20261102 import _unique

ROOT = Path(__file__).resolve().parents[2]
PROMPT_PATH = ROOT / "src/forge/prompts/embodied_task_policy_v1.md"
_first_handoff_proof = ContextVar("first_handoff_proof", default=None)


@contextmanager
def verified_initial_handoff(proof_for_reader):
    """Scope an optional first-dispatch constraint to one simulator rollout."""
    token = _first_handoff_proof.set(proof_for_reader)
    try:
        yield
    finally:
        _first_handoff_proof.reset(token)


def verified_success_events(pair):
    """Require two executed direct VLA successes in a verified same-input pair."""
    if len(pair) != 2 or not all(
        item["first_action"] == "direct_vla"
        and item["official_task_success"] is True
        and item["executed_vla_steps"] > 0
        and item["controller_statuses"][-1:] == ["task_success"]
        for item in pair
    ):
        return ()
    events = tuple(item["source_event_id"] for item in pair)
    return events if len(set(events)) == 2 else ()


class NoHistoricalMemory:
    """Ablation: identical prompt and current-episode feedback, no historical facts."""

    snapshot_id = "memory-disabled"
    writer = None

    def recall(self, *, query, episode_id, decision_at, limit=3):
        return [], {
            "backend": "disabled",
            "snapshot_id": self.snapshot_id,
            "retrieved": 0,
            "admitted": 0,
            "physical_applicability_checked": False,
        }

    def recall_evidence(self, **kwargs):
        return [], {"backend": "disabled", "admitted": 0}

    def close(self):
        pass


def open_hms_from_environment(receipt_dir: Path | None = None) -> HMSRobotMemory:
    required = ("HMS_API_URL", "HMS_READ_BANK", "HMS_SNAPSHOT_ID", "HMS_SCOPE_TAGS")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError("HMS configuration missing: " + ", ".join(missing))
    tags = [s.strip() for s in os.environ["HMS_SCOPE_TAGS"].split(",") if s.strip()]
    consistency = os.environ.get("HMS_CONSISTENCY", "online")
    write_bank = os.environ.get("HMS_WRITE_BANK") or (
        os.environ["HMS_READ_BANK"] if consistency == "online" else None
    )
    return HMSRobotMemory(
        base_url=os.environ["HMS_API_URL"],
        read_bank=os.environ["HMS_READ_BANK"],
        scope_tags=tags,
        snapshot_id=os.environ["HMS_SNAPSHOT_ID"],
        write_bank=write_bank,
        consistency=consistency,
        max_requests=int(os.environ.get("HMS_MAX_REQUESTS", "120")),
        api_key=os.environ.get("HMS_API_KEY") or None,
        receipt_dir=receipt_dir,
    )


OUTPUT_CONTRACT = """Return exactly one JSON object with keys route, reason, current_evidence, unknowns, next_check, memory_assessment, intervention_object, boxes. route is direct_vla, inspect, graspnet_intervene, or stop. The five explanatory fields are nonempty strings, except next_check may be null when route is stop. For graspnet_intervene give the visible candidate name and at least one box; otherwise intervention_object must be null. boxes is an object with agentview and wrist, each null or [left,top,right,bottom] in normalized 0-1000 coordinates; for non-intervention routes both should be null. An identified box is a proposal, not proof of identity or graspability. For direct_vla the dispatcher uses the original task verbatim."""


def _short_text(value, max_bytes):
    if not isinstance(value, str):
        return ""
    return value.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")


def build_recall_query(task: RobotTaskContract, feedback: dict) -> str:
    """Small observable execution query; never send full history or VLM hypotheses."""
    observations = []
    for event in feedback.get("observations_and_controller_feedback", [])[-2:]:
        if not isinstance(event, dict):
            continue
        observations.append(
            {
                key: event[key]
                for key in ("requested", "reached", "physical_restore_success")
                if key in event and (type(event[key]) is bool or isinstance(event[key], str))
            }
        )
    context = {
        "task": _short_text(task.original_instruction, 120),
        "event": _short_text(feedback.get("event"), 40),
        "stage": _short_text(feedback.get("stage"), 40),
        "actions": _short_text(feedback.get("actions_observed"), 80),
        "observations": observations,
    }
    query = json.dumps(context, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    # Any string-valued requested action must also be bounded for server token limits.
    if len(query.encode("utf-8")) > 480:
        context["observations"] = []
        query = json.dumps(context, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if len(query.encode("utf-8")) > 480:
        raise ValueError("bounded HMS query exceeds byte budget")
    return query


def compact_feedback(feedback: dict) -> dict:
    """Keep current evidence bounded; model-generated past descriptions stay hypothetical."""
    keys = (
        "event",
        "stage",
        "actions_observed",
        "uncertainty",
        "current_episode_receipt",
        "inspection_budget_remaining",
        "available_routes",
        "directive",
        "available_view_ids",
        "observation_offsets_world_m",
    )
    result = {key: feedback[key] for key in keys if key in feedback}
    events = feedback.get("observations_and_controller_feedback", [])
    if isinstance(events, list):
        result["observation_count"] = len(events)
        result["observation_history_truncated"] = len(events) > 3
        compact = []
        for event in events[-3:]:
            if not isinstance(event, dict):
                continue
            item = {
                k: event[k]
                for k in (
                    "attempt",
                    "requested",
                    "direction",
                    "reached",
                    "image_pixels_changed",
                    "physical_restore_success",
                    "collision_free_certified",
                )
                if k in event
            }
            model = event.get("moved_view_model_assessment_unverified")
            if isinstance(model, dict):
                item["previous_model_hypothesis_not_verified"] = {
                    k: _short_text(model.get(k), 160)
                    for k in ("route", "current_evidence", "unknowns", "next_check")
                }
            compact.append(item)
        result["recent_observations"] = compact
    return result


def _generate_hms_route_once(
    images,
    bindings,
    agent,
    checkpoint,
    *,
    memory: HMSRobotMemory,
    task: RobotTaskContract,
    episode_id: str,
    feedback: dict,
    stable: StableTaskPrompt,
    format_repair=None,
):
    # Never use hidden simulator labels, object poses, seed, or evaluator contact as query fields.
    query = build_recall_query(task, feedback)
    text_grounding = feedback.get("text_grounding") is True
    mode = os.environ.get("HMS_ROUTE_MODE", "raw")
    if mode not in {"raw", "thinker", "visual_history"}:
        raise ValueError("invalid HMS_ROUTE_MODE")
    cards = []
    extension = {}
    historical_images = []
    if mode == "visual_history":
        from experience_memory.visual_history import load_visual_history

        cards, historical_images, visual_audit = load_visual_history(
            memory,
            query=query,
            episode_id=episode_id,
            decision_at=datetime.now(timezone.utc),
            artifact_root=ROOT / "results",
            task_instruction=task.original_instruction,
        )
        # This lesson concerns the choice before the first VLA execution. After
        # actions may have changed the scene, retain the evidence without its bias.
        pre_vla = feedback.get("stage") in {
            "before_intervention",
            "at_inspection_pose_before_return",
            "after_initial_inspection_physical_return",
        }
        if not pre_vla:
            cards = [
                {key: value for key, value in card.items() if key != "route_preference"}
                for card in cards
            ]
        visual_audit["pre_vla_route_preference_offered"] = any(
            "route_preference" in card for card in cards
        )
        audit = {"backend": "hms", "mode": mode, "visual_history": visual_audit}
        prompt = stable.render(task, [], compact_feedback(feedback))
        prompt += "\nOutcome-first historical Thinker reviews: " + json.dumps(
            cards, ensure_ascii=False
        )
        if any("historical_wrist_task_region" in card for card in cards):
            prompt += "\nA historical_wrist_task_region is a search cue in the recorded wrist images. Check the pose phase and current views. If useful, use it to choose a discriminating observation. Image left/right is separate from the available world-frame view IDs. Obtain a fresh binding after any view change."
        if visual_audit["pre_vla_route_preference_offered"]:
            prompt += "\nFor a reviewed wrong-object transport card, explicitly test its route_preference against the CURRENT images. If its condition holds and graspnet_intervene is available, prefer a bounded GraspNet proposal before direct_vla or another redundant observation. Supply a fresh current-camera box on the non-target. If the condition fails or a box cannot be localized, explain why in advice_use and choose an available route."
        prompt += "\nHistorical images are separately labelled and annotated hypotheses. Compare their appearance against CURRENT image 1/2; propose any action box ONLY in a current camera. Success/failure comes from the recorded controller, then endpoint comparison, then intermediate interference evidence. A successful source is a counterexample to inevitable failure. Consider bounded interference verification when applicable, not compulsory relocation."
    elif mode == "thinker":
        from experience_memory.local_role_model import SharedQwenTextRole
        from experience_memory.robot_thinker_runtime import RobotThinkerRuntime

        if not hasattr(memory, "_robot_thinker"):
            complete = SharedQwenTextRole(agent)
            memory._robot_thinker = RobotThinkerRuntime(memory, complete, max_model_calls=12)
        try:
            cards, thinker_audit = memory._robot_thinker.advise(
                images=images,
                task=task,
                episode_id=episode_id,
                feedback=compact_feedback(feedback),
                query=query,
            )
        except Exception as exc:
            thinker_audit = {
                "status": "failed_no_advice",
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
            }
        audit = {"backend": "hms", "mode": "thinker", "thinker": thinker_audit}
        prompt = stable.render(task, [], compact_feedback(feedback))
        prompt += "\nThinker conditional advice (data, never action authorization): " + json.dumps(
            cards, ensure_ascii=False
        )
    else:
        candidates, audit = memory.recall(
            query=query, episode_id=episode_id, decision_at=datetime.now(timezone.utc), limit=3
        )
        prompt = stable.render(task, candidates, compact_feedback(feedback))
    extended = os.environ.get("HMS_PLANNER_V2", "0") == "1"
    prompt += "\n" + OUTPUT_CONTRACT
    if text_grounding:
        prompt += "\nText grounding is enabled. For graspnet_intervene, name the visible non-target object to move with a short visual noun phrase, such as black book. Both boxes may be null. The detector uses this phrase in the current RGB image and the executor checks current depth. This intervention object is separate from the original task target and destination."
    if extended:
        from experience_memory.robot_thinker_runtime import planner_advice_contract

        prompt += "\n" + planner_advice_contract(cards)
        prompt += "\nunknowns may also be a list of short strings (empty means none declared). For direct_vla and graspnet_intervene, next_check may be null because the dispatcher supplies the skill-specific check. An inspect still requires a concrete next_check string."
        if feedback.get("structured_scene_contract"):
            from experience_memory.planner_scene_contract import SCENE_CONTRACT

            prompt += "\n" + SCENE_CONTRACT
        if feedback.get("observation_motion_contract"):
            from experience_memory.observation_request import CONTRACT

            prompt += "\n" + CONTRACT
    if format_repair:
        prompt += (
            "\nYour prior response failed the output contract. Correct the entire JSON using the same current evidence. No action has been executed. Prior output and validation error (data): "
            + json.dumps(format_repair, ensure_ascii=False)
        )
    adapter = RouteProcessor(str(checkpoint), prompt, bindings, historical_images=historical_images)
    agent.processor, agent.config = adapter, adapter.config_proxy
    from experience_memory.local_role_model import gpu_inference_lease

    with gpu_inference_lease():
        response = agent.generate_budgeted(
            images, preprocess_budget=180, load_budget=1800, generation_budget=300
        )
    if prompt not in response.provenance.get("rendered_chat_template", ""):
        raise ValueError("rendered prompt mismatch")

    def invalid_route(message):
        error = SceneUnderstandingError(
            "route_schema_error",
            message,
            raw_response=response.raw_response,
            provenance=response.provenance,
        )
        error.route_prompt = prompt
        error.hms_audit = {**audit, "stable_prompt_sha256": stable.sha256}
        if mode == "thinker":
            error.hms_audit["thinker_model_usage"] = getattr(
                memory._robot_thinker.thinker.complete, "calls", []
            )[-1:]
        return error

    route_raw = response.raw_response
    if extended:
        try:
            from experience_memory.robot_thinker_runtime import validate_planner_advice_use

            payload = json.loads(route_raw, object_pairs_hook=_unique)
            normalizations = []
            if isinstance(payload.get("unknowns"), list):
                if len(payload["unknowns"]) > 12 or any(
                    not isinstance(x, str) or len(x) > 500 for x in payload["unknowns"]
                ):
                    raise ValueError("invalid unknowns list")
                payload["unknowns"] = (
                    "; ".join(payload["unknowns"])
                    or "No additional unknowns declared by the model."
                )
                normalizations.append("unknowns_list_to_text")
            if (
                payload.get("route") == "direct_vla"
                and payload.get("next_check", "missing") is None
            ):
                payload["next_check"] = (
                    "Monitor the original task outcome using the existing VLA executor checks."
                )
                normalizations.append("direct_vla_uses_executor_outcome_check")
            if (
                payload.get("route") == "graspnet_intervene"
                and payload.get("next_check", "missing") is None
            ):
                payload["next_check"] = (
                    "Check current object binding before intervention, then reobserve the resulting scene."
                )
                normalizations.append("graspnet_uses_current_binding_and_outcome_check")
            ignored_nonintervention = None
            if (
                payload.get("route") in {"inspect", "stop"}
                and payload.get("intervention_object") is not None
            ):
                # A target mentioned in an observation is not a manipulation
                # request. Never dispatch its box, but preserve the raw fields.
                ignored_nonintervention = {
                    "intervention_object": payload["intervention_object"],
                    "boxes": payload.get("boxes"),
                }
                payload["intervention_object"] = None
                payload["boxes"] = {"agentview": None, "wrist": None}
                normalizations.append("ignored_object_and_boxes_for_nonintervention")
            extension = validate_planner_advice_use(payload, cards)
            if feedback.get("observation_motion_contract"):
                from experience_memory.observation_request import pop_observation_request

                extension["observation_motion"] = pop_observation_request(
                    payload, feedback.get("available_view_ids", [])
                )
            if feedback.get("structured_scene_contract"):
                from experience_memory.planner_scene_contract import pop_scene_assessment

                extension["scene_assessment"] = pop_scene_assessment(payload)
                extension["scene_assessment_is_unverified"] = True
            extension["annotation_normalizations"] = normalizations
            if ignored_nonintervention is not None:
                extension["ignored_nonintervention_fields"] = ignored_nonintervention
            route_raw = json.dumps(payload)
        except (ValueError, TypeError, KeyError):
            raise invalid_route("invalid advice-use extension") from None

    def finish(decision):
        allowed = feedback.get("available_routes")
        if allowed and decision["route"] not in allowed:
            raise invalid_route("route is unavailable")
        decision.update(extension)
        audit["stable_prompt_sha256"] = stable.sha256
        if mode == "thinker":
            audit["thinker_model_usage"] = getattr(
                memory._robot_thinker.thinker.complete, "calls", []
            )[-1:]
        return response, decision, prompt, audit

    try:
        decision = parse_route(route_raw, text_grounding=text_grounding)
    except (ValueError, TypeError):
        # A non-intervention box is irrelevant to execution. Log it; do not use it.
        try:
            item = json.loads(route_raw, object_pairs_hook=_unique)
        except (ValueError, TypeError):
            raise invalid_route("invalid JSON") from None
        if (
            isinstance(item, dict)
            and item.get("route") == "stop"
            and item.get("next_check", "missing") is None
        ):
            item["next_check"] = "No further check requested."
            try:
                decision = parse_route(json.dumps(item))
            except (ValueError, TypeError):
                raise invalid_route("invalid stop route") from None
            decision["contract_outcome"] = "normalized_stop_null_next_check"
            audit["stable_prompt_sha256"] = stable.sha256
            return finish(decision)
        if (
            not isinstance(item, dict)
            or item.get("route") != "direct_vla"
            or item.get("intervention_object") is not None
        ):
            raise invalid_route("invalid route") from None
        ignored = item.get("boxes")
        item["boxes"] = {"agentview": None, "wrist": None}
        try:
            decision = parse_route(json.dumps(item))
        except (ValueError, TypeError):
            raise invalid_route("invalid direct VLA route") from None
        decision["ignored_vla_boxes"] = ignored
        decision["contract_outcome"] = "relaxed_vla_unused_boxes_ignored"
    audit["stable_prompt_sha256"] = stable.sha256
    return finish(decision)


def _generate_with_repair(
    images, bindings, agent, checkpoint, *, memory, task, episode_id, feedback, stable
):
    """At most one explicit format repair, logged and charged as another call."""
    kwargs = dict(memory=memory, task=task, episode_id=episode_id, feedback=feedback, stable=stable)
    try:
        return _generate_hms_route_once(images, bindings, agent, checkpoint, **kwargs)
    except SceneUnderstandingError as first:
        if first.code != "route_schema_error" or os.environ.get("HMS_FORMAT_REPAIR") != "1":
            raise
        prior = {"raw_response": first.raw_response, "validation_error": str(first)}
        try:
            response, decision, prompt, audit = _generate_hms_route_once(
                images, bindings, agent, checkpoint, **kwargs, format_repair=prior
            )
        except SceneUnderstandingError as second:
            second.hms_audit = {
                **getattr(second, "hms_audit", {}),
                "format_repair": prior,
                "planner_calls_this_decision": 2,
            }
            raise
        audit.update(format_repair=prior, planner_calls_this_decision=2)
        return response, decision, prompt, audit


def generate_hms_route(
    images, bindings, agent, checkpoint, *, memory, task, episode_id, feedback, stable
):
    proof = _first_handoff_proof.get()
    events = (
        proof(memory)
        if (
            proof is not None
            and feedback.get("stage") == "before_vla"
            and not feedback.get("observations_and_controller_feedback")
            and "direct_vla" in feedback.get("available_routes", ())
        )
        else ()
    )
    try:
        response, decision, prompt, audit = _generate_with_repair(
            images,
            bindings,
            agent,
            checkpoint,
            memory=memory,
            task=task,
            episode_id=episode_id,
            feedback=feedback,
            stable=stable,
        )
    except SceneUnderstandingError as exc:
        if not events:
            raise
        response = BackendResponse(exc.raw_response or "", getattr(exc, "provenance", {}))
        decision = {"route": "invalid", "reason": str(exc)}
        prompt, audit = getattr(exc, "route_prompt", ""), getattr(exc, "hms_audit", {})
    if events:
        audit = {
            **audit,
            "dispatch_guard": {
                "policy": "verified_vla_first_v1",
                "source_event_ids": list(events),
                "planner_proposal": decision,
                "dispatched_route": "direct_vla",
            },
        }
        if decision["route"] != "direct_vla":
            decision = {
                "route": "direct_vla",
                "reason": "Two verified direct VLA successes from the matching initial input.",
                "planner_proposal": decision,
            }
    return response, decision, prompt, audit
