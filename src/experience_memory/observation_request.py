"""Explicit world-frame observation requests; there is no default direction."""

VIEW_IDS = ("left", "right", "forward", "back", "up", "closer")
CONTRACT = """Also return observation_motion: for inspect give {"view_id":"left|right|forward|back|up|closer","coordinate_frame":"world"}, selecting a single available_view_ids entry; for every other route use null. These names refer to the supplied world offsets, not image-plane directions. No default upward move is permitted."""


def pop_observation_request(payload, available_view_ids):
    if payload.get("route") != "inspect":
        if payload.pop("observation_motion", None) is not None:
            raise ValueError("non-inspect cannot request observation motion")
        return None
    motion = payload.pop("observation_motion")
    if (
        not isinstance(motion, dict)
        or set(motion) != {"view_id", "coordinate_frame"}
        or motion["coordinate_frame"] != "world"
        or motion["view_id"] not in VIEW_IDS
        or motion["view_id"] not in available_view_ids
    ):
        raise ValueError("inspect needs an available explicit world-frame motion")
    return dict(motion)
