"""Shared LIBERO-Occ helpers from the occ_reasoning_view_contract_v2 experiments."""

from __future__ import annotations

from dataclasses import dataclass, asdict

import hashlib

import json

from perception.occ_reasoning_probe import (
    RGBInput,
    OPEN_PROMPT,
    STRUCTURED_PROMPT,
    TIMEOUT_SECONDS,
    MultiImageReasoningBackend,
    BackendResponse,
)

CONTRACT_VERSION = "b4_current_multiview/v2"

OBSERVATION_GROUP = "current_observation"

SINGLE_VIEW_CONTEXT = (
    "Observation group: current_observation. The supplied image is one current view of the current scene. "
    "It is not a history or a before-and-after sequence."
)

MULTI_VIEW_CONTEXT = (
    "Observation group: current_observation. The two supplied images show the same current scene at the same time "
    "from different camera views. No robot action or scene change occurs between them. "
    "These are simultaneous current views, not a before-and-after sequence or a history."
)

CONDITION_CAMERAS = {
    "A": ("agentview",),
    "B": ("agentview",),
    "C": ("agentview", "robot0_eye_in_hand"),
    "D": ("agentview", "birdview"),
}

CAMERA_ROLES = {"agentview": "agentview", "robot0_eye_in_hand": "wrist", "birdview": "birdview"}

CAMERA_NAMES = {role: name for name, role in CAMERA_ROLES.items()}

CAMERA_DESCRIPTIONS = {
    "agentview": "external primary camera",
    "wrist": "robot wrist camera",
    "birdview": "fixed overhead camera",
}


def _sha_string(value):
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


@dataclass(frozen=True)
class ViewBinding:
    image_index: int
    camera_role: str
    rgb_sha256: str
    state_sha256: str
    observation_group: str = OBSERVATION_GROUP

    def __post_init__(self):
        if (
            type(self.image_index) is not int
            or self.image_index not in (1, 2)
            or self.camera_role not in CAMERA_ROLES.values()
            or not _sha_string(self.rgb_sha256)
            or not _sha_string(self.state_sha256)
            or self.observation_group != OBSERVATION_GROUP
        ):
            raise ValueError("invalid current-view binding")


def validate_bindings(bindings):
    if (
        not isinstance(bindings, tuple)
        or not 1 <= len(bindings) <= 2
        or any(not isinstance(b, ViewBinding) for b in bindings)
        or [b.image_index for b in bindings] != list(range(1, len(bindings) + 1))
        or len({b.state_sha256 for b in bindings}) != 1
        or bindings[0].camera_role != "agentview"
        or (len(bindings) == 2 and bindings[1].camera_role not in ("wrist", "birdview"))
    ):
        raise ValueError("views must be ordered qualified cameras from one current state")


def bind_unit_views(unit, sources, state_sha256):
    """Whitelist camera/order/state/pixels from this unit's actual loaded sources."""
    expected = CONDITION_CAMERAS[unit["condition"]]
    if tuple(unit["ordered_images"]) != expected or len(sources) != len(expected):
        raise ValueError("unit image order differs from its fixed condition")
    bindings = []
    for index, (camera, source) in enumerate(zip(expected, sources), 1):
        if (
            source.get("camera") != camera
            or source.get("image_order") != index
            or source.get("state_sha256") != state_sha256
        ):
            raise ValueError("source camera/order/current-state proof differs from unit")
        bindings.append(
            ViewBinding(index, CAMERA_ROLES[camera], source["rgb_sha256"], state_sha256)
        )
    bindings = tuple(bindings)
    validate_bindings(bindings)
    return bindings


def public_contract(bindings):
    validate_bindings(bindings)
    return {
        "version": CONTRACT_VERSION,
        "observation_group": OBSERVATION_GROUP,
        "time_group": OBSERVATION_GROUP,
        "same_scene": True,
        "same_current_time": True,
        "intervening_actions": 0,
        "context_text": SINGLE_VIEW_CONTEXT if len(bindings) == 1 else MULTI_VIEW_CONTEXT,
        "is_temporal_history": False,
        "views": [
            {
                "image_index": b.image_index,
                "camera_role": b.camera_role,
                "camera_name": CAMERA_NAMES[b.camera_role],
                "camera_description": CAMERA_DESCRIPTIONS[b.camera_role],
                "observation_group": b.observation_group,
                "time_group": OBSERVATION_GROUP,
                "temporal_role": "current",
            }
            for b in bindings
        ],
    }


def labelled_messages(messages, bindings):
    """Bind every actual separate PIL image to adjacent whitelisted metadata."""
    validate_bindings(bindings)
    if len(messages) != 1 or messages[0].get("role") != "user":
        raise ValueError("expected one current-image user message")
    content = messages[0]["content"]
    if (
        len(content) != len(bindings) + 1
        or content[-1].get("type") != "text"
        or content[-1].get("text") not in (OPEN_PROMPT, STRUCTURED_PROMPT)
    ):
        raise ValueError("unexpected image/prompt message structure")
    contract = public_contract(bindings)
    output = [{"type": "text", "text": contract["context_text"]}]
    for item, binding, metadata in zip(content[:-1], bindings, contract["views"]):
        image = item.get("image")
        if (
            item.get("type") != "image"
            or getattr(image, "mode", None) != "RGB"
            or hashlib.sha256(image.tobytes()).hexdigest() != binding.rgb_sha256
        ):
            raise ValueError("actual ordered image pixels differ from trusted view binding")
        label = f"Image {binding.image_index} metadata: " + json.dumps(metadata, sort_keys=True)
        output.extend(({"type": "text", "text": label}, {"type": "image", "image": image}))
    output.append(content[-1])
    return [{"role": "user", "content": output}]


class _LazyConfig:
    def __init__(self, owner):
        self.owner = owner

    def __getattr__(self, name):
        self.owner.ensure_loaded()
        return getattr(self.owner.native_config, name)


class CurrentViewProcessorAdapter:
    """Local lazy CPU processor, with a per-call immutable binding tuple.

    Delegation preserves the original processor/template implementation. Loading
    occurs at apply_chat_template inside the inherited timed generate method.
    No transformer globals are changed and no model weights are loaded here.
    """

    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.native_processor = self.native_config = None
        self.bindings = None
        self.load_error = None
        self.config_proxy = _LazyConfig(self)

    def ensure_loaded(self):
        if self.load_error is not None:
            raise self.load_error
        if self.native_processor is None:
            try:
                from transformers import AutoConfig, AutoProcessor

                config = AutoConfig.from_pretrained(
                    self.checkpoint, local_files_only=True, trust_remote_code=False
                )
                processor = AutoProcessor.from_pretrained(
                    self.checkpoint, local_files_only=True, trust_remote_code=False
                )
                self.native_config, self.native_processor = config, processor
            except Exception as exc:
                self.load_error = exc
                raise

    def apply_chat_template(self, messages, **kwargs):
        labelled = labelled_messages(messages, self.bindings)
        self.ensure_loaded()
        return self.native_processor.apply_chat_template(labelled, **kwargs)

    def __getattr__(self, name):
        self.ensure_loaded()
        return getattr(self.native_processor, name)
