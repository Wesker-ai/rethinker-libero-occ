"""Shared LIBERO-Occ helpers from the scene_understanding experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import hashlib

import json

import math

from typing import Any, Mapping, Protocol

SCHEMA_VERSION = "verified_memory.scene_understanding/v1"

COORDINATE_CONVENTION = {
    "model_units": "normalized_0_1000",
    "origin": "top_left",
    "point_order": "xy",
    "box_order": "xyxy",
    "point_conversion": "x * width / 1000, y * height / 1000",
    "box_conversion": "x * width / 1000, y * height / 1000",
    "point_pixels": "continuous_image_coordinates_right_bottom_exclusive",
    "box_pixels": "continuous_image_edges",
    "external_crop_or_resize": "none",
}


class SceneUnderstandingError(RuntimeError):
    """An explicit failed attempt, retaining raw output and measured costs."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        raw_response: str | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.raw_response = raw_response
        self.provenance = dict(provenance or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "error",
            "code": self.code,
            "message": str(self),
            "raw_response": self.raw_response,
            "provenance": self.provenance,
            "execution_authorized": False,
            "identity_verified": False,
        }


def _text(value: Any, name: str, *, limit: int = 8192) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{name} must be a nonempty string of at most {limit} characters")
    return value


@dataclass(frozen=True)
class ObservationSnapshot:
    rgb_bytes: bytes
    width: int
    height: int
    observation_id: str
    camera_id: str
    scene_version: int

    def __post_init__(self) -> None:
        if type(self.rgb_bytes) is not bytes:
            raise ValueError("rgb_bytes must be immutable bytes")
        if any(type(v) is not int or v <= 0 for v in (self.width, self.height)):
            raise ValueError("image dimensions must be positive integers")
        if len(self.rgb_bytes) != self.width * self.height * 3:
            raise ValueError("RGB byte count does not match HxWx3")
        _text(self.observation_id, "observation_id", limit=256)
        _text(self.camera_id, "camera_id", limit=256)
        if type(self.scene_version) is not int or self.scene_version < 0:
            raise ValueError("scene_version must be a nonnegative integer")

    @property
    def image_sha256(self) -> str:
        return hashlib.sha256(self.rgb_bytes).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "camera_id": self.camera_id,
            "scene_version": self.scene_version,
            "image_sha256": self.image_sha256,
            "width": self.width,
            "height": self.height,
            "image_format": "uint8_RGB_HWC",
            "coordinate_convention": dict(COORDINATE_CONVENTION),
        }


def snapshot_from_rgb(
    rgb: Any, *, observation_id: str, camera_id: str, scene_version: int
) -> ObservationSnapshot:
    """Copy a NumPy-compatible uint8 RGB array without importing NumPy."""
    shape = getattr(rgb, "shape", ())
    if len(shape) != 3 or shape[-1] != 3 or str(getattr(rgb, "dtype", None)) != "uint8":
        raise ValueError("rgb must be a nonempty uint8 HxWx3 array")
    return ObservationSnapshot(
        bytes(rgb.tobytes(order="C")),
        int(shape[1]),
        int(shape[0]),
        observation_id,
        camera_id,
        scene_version,
    )


@dataclass(frozen=True)
class VisibleCandidate:
    instance_id: str
    label: str
    description: str
    status: str
    point_norm: tuple[float, float] | None
    box_norm: tuple[float, float, float, float] | None
    point_px: tuple[float, float] | None
    box_px: tuple[float, float, float, float] | None
    evidence_refs: tuple[str, ...]


@dataclass(frozen=True)
class HiddenHypothesis:
    hypothesis_id: str
    description: str
    status: str
    evidence_refs: tuple[str, ...]
    related_instance_ids: tuple[str, ...]


@dataclass(frozen=True)
class SceneUnderstandingResult:
    observation: ObservationSnapshot
    visible_candidates: tuple[VisibleCandidate, ...]
    hidden_hypotheses: tuple[HiddenHypothesis, ...]
    unknown: tuple[str, ...]
    raw_response: str
    provenance: dict[str, Any]

    @property
    def identity_verified(self) -> bool:
        return False

    @property
    def execution_authorized(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            **self.observation.to_dict(),
            "visible_candidates": [asdict(x) for x in self.visible_candidates],
            "hidden_hypotheses": [asdict(x) for x in self.hidden_hypotheses],
            "unknown": list(self.unknown),
            "raw_response": self.raw_response,
            "provenance": dict(self.provenance),
            "identity_verified": False,
            "execution_authorized": False,
            "empty_candidates_mean": "not_observed_not_absent",
        }


def _keys(value: Any, expected: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{name} must have exactly fields {sorted(expected)}")
    return value


def _array(value: Any, name: str, limit: int = 64) -> list[Any]:
    if not isinstance(value, list) or len(value) > limit:
        raise ValueError(f"{name} must be a list with at most {limit} items")
    return value


def _coords(value: Any, size: int, name: str) -> tuple[float, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"{name} must contain {size} coordinates or be null")
    if any(
        type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1000 for x in value
    ):
        raise ValueError(f"{name} coordinates must be finite numbers in [0, 1000]")
    if size == 2 and any(x >= 1000 for x in value):
        raise ValueError("point coordinates must lie in [0, 1000), inside the image")
    coords = tuple(float(x) for x in value)
    if size == 4 and (coords[0] >= coords[2] or coords[1] >= coords[3]):
        raise ValueError("box must have positive width and height in xyxy order")
    return coords


def _references(value: Any, observation: ObservationSnapshot, *, required: bool) -> tuple[str, ...]:
    refs = _array(value, "evidence_refs", 1)
    if refs not in ([], ["current_image"]) or (required and not refs):
        raise ValueError(
            "evidence_refs may only cite current_image; visible candidates must cite it"
        )
    # The model never sees identifiers, paths, camera names or scene versions.
    return (observation.observation_id,) if refs else ()


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_scene_response(
    raw_response: str,
    observation: ObservationSnapshot,
    *,
    provenance: Mapping[str, Any] | None = None,
) -> SceneUnderstandingResult:
    """Strict parse; no repair, inferred coordinates, or partial-result fallback.

    A single JSON code fence is accepted; prose, multiple objects and arbitrary
    embedded JSON are rejected. All status and evidence claims remain proposals.
    """
    try:
        if not isinstance(raw_response, str) or len(raw_response) > 1_000_000:
            raise ValueError("response must be a string with at most 1000000 characters")
        text = raw_response.strip()
        if text.startswith("```json\n") and text.endswith("\n```"):
            text = text[8:-4].strip()

        def reject_constant(value: str) -> None:
            raise ValueError(f"non-finite JSON constant: {value}")

        payload = json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=reject_constant)
        _keys(payload, {"visible_candidates", "hidden_hypotheses", "unknown"}, "response")
        candidates: list[VisibleCandidate] = []
        instance_ids: set[str] = set()
        for item in _array(payload["visible_candidates"], "visible_candidates"):
            _keys(
                item,
                {"instance_id", "label", "description", "status", "point", "box", "evidence_refs"},
                "candidate",
            )
            identifier = _text(item["instance_id"], "instance_id", limit=128)
            if identifier in instance_ids:
                raise ValueError("duplicate instance_id")
            instance_ids.add(identifier)
            if item["status"] not in ("candidate", "ambiguous"):
                raise ValueError(
                    "candidate status must be candidate or ambiguous; model cannot verify identity"
                )
            point = _coords(item["point"], 2, "point")
            box = _coords(item["box"], 4, "box")
            if point is None and box is None:
                raise ValueError("visible candidate requires point or box")
            if (
                point is not None
                and box is not None
                and not (box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3])
            ):
                raise ValueError("candidate point must lie inside its supplied box")
            point_px = (
                None
                if point is None
                else (point[0] * observation.width / 1000, point[1] * observation.height / 1000)
            )
            box_px = (
                None
                if box is None
                else (
                    box[0] * observation.width / 1000,
                    box[1] * observation.height / 1000,
                    box[2] * observation.width / 1000,
                    box[3] * observation.height / 1000,
                )
            )
            candidates.append(
                VisibleCandidate(
                    identifier,
                    _text(item["label"], "label", limit=256),
                    _text(item["description"], "description"),
                    item["status"],
                    point,
                    box,
                    point_px,
                    box_px,
                    _references(item["evidence_refs"], observation, required=True),
                )
            )
        hypotheses: list[HiddenHypothesis] = []
        hypothesis_ids: set[str] = set()
        for item in _array(payload["hidden_hypotheses"], "hidden_hypotheses"):
            _keys(
                item,
                {"hypothesis_id", "description", "status", "evidence_refs", "related_instance_ids"},
                "hypothesis",
            )
            identifier = _text(item["hypothesis_id"], "hypothesis_id", limit=128)
            if identifier in hypothesis_ids:
                raise ValueError("duplicate hypothesis_id")
            hypothesis_ids.add(identifier)
            if item["status"] != "hypothesis":
                raise ValueError("hidden hypothesis status must be hypothesis")
            related = _array(item["related_instance_ids"], "related_instance_ids")
            if any(not isinstance(x, str) or x not in instance_ids for x in related) or len(
                set(related)
            ) != len(related):
                raise ValueError("hypothesis references unknown or duplicate instance ids")
            hypotheses.append(
                HiddenHypothesis(
                    identifier,
                    _text(item["description"], "description"),
                    "hypothesis",
                    _references(item["evidence_refs"], observation, required=False),
                    tuple(related),
                )
            )
        unknown = tuple(_text(x, "unknown") for x in _array(payload["unknown"], "unknown"))
        return SceneUnderstandingResult(
            observation,
            tuple(candidates),
            tuple(hypotheses),
            unknown,
            raw_response,
            dict(provenance or {}),
        )
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise SceneUnderstandingError(
            "parse_error", str(exc), raw_response=raw_response, provenance=provenance
        ) from exc
