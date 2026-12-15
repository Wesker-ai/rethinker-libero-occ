"""Shared LIBERO-Occ helpers from the run_memory_route_probe_20261102 experiments."""

from __future__ import annotations

import json

import math

from experiments.run_agent_grasp_multiview_probe_20261102 import BudgetedMultiviewBackend, _unique

from perception.occ_reasoning_probe import MODELS, STRUCTURED_PROMPT

from perception.occ_reasoning_view_contract_v2 import (
    CurrentViewProcessorAdapter,
    bind_unit_views,
    labelled_messages,
    public_contract,
)


def parse_route(raw, *, text_grounding=False):
    def nonfinite(value):
        raise ValueError("nonfinite JSON")

    item = json.loads(raw, object_pairs_hook=_unique, parse_constant=nonfinite)
    required = {
        "route",
        "reason",
        "current_evidence",
        "unknowns",
        "next_check",
        "memory_assessment",
        "intervention_object",
        "boxes",
    }
    if not isinstance(item, dict) or set(item) != required:
        raise ValueError("route schema mismatch")
    if item["route"] not in {"direct_vla", "inspect", "graspnet_intervene", "stop"}:
        raise ValueError("invalid route")
    for key in ("reason", "current_evidence", "unknowns", "next_check", "memory_assessment"):
        if not isinstance(item[key], str) or not item[key].strip() or len(item[key]) > 2000:
            raise ValueError("invalid " + key)
    boxes = item["boxes"]
    if not isinstance(boxes, dict) or set(boxes) != {"agentview", "wrist"}:
        raise ValueError("invalid camera boxes")
    for box in boxes.values():
        if box is None:
            continue
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(
                type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1000
                for v in box
            )
            or box[0] >= box[2]
            or box[1] >= box[3]
        ):
            raise ValueError("invalid box")
    if item["route"] == "graspnet_intervene":
        if (
            not isinstance(item["intervention_object"], str)
            or not item["intervention_object"].strip()
            or (not text_grounding and not any(v is not None for v in boxes.values()))
        ):
            raise ValueError("intervention needs named visible candidate and camera box")
    elif item["intervention_object"] is not None:
        raise ValueError("non-intervention must not specify a target")
    elif any(v is not None for v in boxes.values()):
        if item["route"] not in {"inspect", "stop"}:
            raise ValueError("direct_vla must not specify boxes")
        # Relaxed inspect/stop only: ignore and audit boxes, never use them.
        item["ignored_nonintervention_fields"] = {"intervention_object": None, "boxes": boxes}
        item["boxes"] = {"agentview": None, "wrist": None}
        item["contract_outcome"] = "relaxed_inspect_or_stop_auxiliary_boxes_ignored"
    else:
        item["contract_outcome"] = "strict_schema_passed"
    return item


class RouteProcessor(CurrentViewProcessorAdapter):
    def __init__(self, checkpoint, prompt, bindings, historical_images=()):
        super().__init__(checkpoint)
        self.prompt = prompt
        self.bindings = bindings
        self.historical_images = tuple(historical_images)

    def apply_chat_template(self, messages, **kwargs):
        labelled = labelled_messages(messages, self.bindings)
        if labelled[0]["content"][-1]["text"] != STRUCTURED_PROMPT:
            raise ValueError("unexpected prompt sentinel")
        labelled[0]["content"][-1] = {"type": "text", "text": self.prompt}
        historical = []
        for item in self.historical_images:
            historical.extend(
                [{"type": "text", "text": item["label"]}, {"type": "image", "image": item["image"]}]
            )
        labelled[0]["content"][-1:-1] = historical
        self.ensure_loaded()
        return self.native_processor.apply_chat_template(labelled, **kwargs)
