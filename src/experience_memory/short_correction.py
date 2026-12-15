"""Contracts for the isolated, student-compatible data collection experiment."""

import numpy as np


def json_ready(value):
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def validate_correction(command):
    if not isinstance(command, dict) or not isinstance(command.get("reason"), str):
        raise ValueError("one object with an evidence-based reason is required")
    if command.get("tool") == "continue":
        return command
    if command.get("tool") != "correct":
        raise ValueError("choose correct or continue after measurements")
    delta = np.asarray(command.get("delta_xyz_normalized"), dtype=float)
    if delta.shape != (3,) or not np.isfinite(delta).all() or (np.abs(delta) > 0.1 + 1e-9).any():
        raise ValueError("three finite normalized translation deltas, each <=0.1")
    if type(command.get("steps")) is not int or not 1 <= command["steps"] <= 2:
        raise ValueError("correction is one or two control steps")
    return command


def apply_correction(base, delta, weight):
    base = np.asarray(base, dtype=np.float32)
    delta = np.asarray(delta, dtype=np.float32)
    if base.shape != (7,) or delta.shape != (3,) or not 0 <= weight <= 1:
        raise ValueError("invalid action contract")
    if not np.isfinite(np.r_[base, delta]).all() or (np.abs(delta) > 0.100001).any():
        raise ValueError("invalid or unbounded action")
    result = base.copy()
    result[:3] = np.clip(result[:3] + delta * weight, -1, 1)
    return result


def eligible_targets(data, support, alpha=0.75):
    """Never clip an incompatible target into a fabricated correction."""
    weight = np.asarray(data["window_weight"]) * alpha
    base, actual = np.asarray(data["base"]), np.asarray(data["actual"])
    finite = np.isfinite(base).all(1) & np.isfinite(actual).all(1)
    same_unmodified = (base[:, 3:] == actual[:, 3:]).all(1)
    bounded = (np.abs(actual[:, :3] - base[:, :3]) <= 0.1 * weight[:, None] + 1e-6).all(1)
    changed = (np.abs(actual[:, :3] - base[:, :3]) > 1e-7).any(1)
    return np.asarray(support, bool) & (weight > 0) & finite & same_unmodified & bounded & changed


class DeltaRefresh:
    """Keep gate evaluation per step even when predictions are reused."""

    def __init__(self, stride=1):
        if stride not in (1, 2):
            raise ValueError("only registered refresh periods 1 and 2")
        self.stride, self.age, self.value = stride, 0, None

    def needs_prediction(self, active):
        if not active:
            self.value, self.age = None, 0
            return False
        return self.value is None or self.age >= self.stride

    def update(self, value):
        self.value, self.age = np.asarray(value).copy(), 0

    def action_delta(self, active):
        if not active:
            self.value, self.age = None, 0
            return np.zeros(3, dtype=np.float32)
        if self.value is None:
            raise ValueError("fresh prediction required")
        self.age += 1
        return self.value.copy()
