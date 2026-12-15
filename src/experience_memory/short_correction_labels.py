"""Evidence levels for executed experience; independent of student pixel resolution."""

import numpy as np


KINDS = ("episode_success_imitation", "local_progress_imitation", "paired_effective_correction")


def valid_rows(data, alpha=0.75):
    base, actual = np.asarray(data["base"]), np.asarray(data["actual"])
    w = np.asarray(data["window_weight"])
    return (
        (w > 0)
        & np.isfinite(base).all(1)
        & np.isfinite(actual).all(1)
        & (base[:, 3:] == actual[:, 3:]).all(1)
        & (np.abs(actual[:, :3] - base[:, :3]) <= alpha * w[:, None] * 0.1 + 1e-6).all(1)
    )


def evidence_kind(official_success, segment=None, paired=None):
    """Whole-task success supports imitation, not causal correction credit.

    Pixel visibility and reasoning-text plausibility are deliberately not gates.
    An explicitly contradicted local event can be excluded without rejecting
    every other stage of an officially successful episode.
    """
    segment = segment or {}
    if paired == "worse":
        return None
    if paired == "better":
        return "paired_effective_correction"
    if segment.get("clear_harm") or segment.get("task_object") == "contradicted":
        return None
    if official_success:
        return "episode_success_imitation"
    if segment.get("local_progress") == "supported" and segment.get("task_object") == "supported":
        return "local_progress_imitation"
    return None


def select_labels(data, official_success, segments, paired_verdicts=None):
    valid = valid_rows(data)
    labels = []
    paired_verdicts = paired_verdicts or {}
    for i in np.flatnonzero(valid):
        segment = next((s for s in segments if s["start_step"] <= i <= s["end_step"]), None)
        event = int(data["event_id"][i])
        changed = bool((np.abs(data["actual"][i, :3] - data["base"][i, :3]) > 1e-7).any())
        paired = paired_verdicts.get(str(event)) if changed and event >= 0 else None
        kind = evidence_kind(official_success, segment, paired)
        if kind:
            labels.append(
                {
                    "step": int(i),
                    "kind": kind,
                    "changed_action": changed,
                    "event_id": event,
                    "segment_id": segment.get("segment_id") if segment else None,
                }
            )
    return labels


def active_segments(weights):
    active = np.asarray(weights) > 0
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    ends = np.flatnonzero(active & ~np.r_[active[1:], False])
    return [
        {"segment_id": j, "start_step": int(a), "end_step": int(b)}
        for j, (a, b) in enumerate(zip(starts, ends))
    ]
