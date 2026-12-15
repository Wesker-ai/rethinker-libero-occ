import numpy as np
import pytest
from experience_memory.short_correction import (
    apply_correction,
    eligible_targets,
    DeltaRefresh,
    validate_correction,
)
from experience_memory.short_correction import json_ready
import json


def test_delta_cannot_change_gripper_or_escape_gate():
    base = np.array([0.8, 0, 0, 0.1, 0.2, 0.3, -1], dtype=np.float32)
    np.testing.assert_array_equal(apply_correction(base, [0.1, 0, 0], 0), base)
    changed = apply_correction(base, [0.1, 0, 0], 0.75)
    np.testing.assert_array_equal(changed[3:], base[3:])
    assert changed[0] - base[0] == pytest.approx(0.075)


def test_unexecuted_or_incompatible_targets_are_not_accepted():
    base = np.zeros((4, 7), dtype=np.float32)
    actual = base.copy()
    actual[:, 0] = 0.05
    actual[1, 6] = 1
    actual[2, 0] = 0.2
    result = eligible_targets(
        {"base": base, "actual": actual, "window_weight": np.ones(4)}, [1, 1, 1, 0]
    )
    assert result.tolist() == [True, False, False, False]


def test_refresh_cannot_cross_inactive_window():
    refresh = DeltaRefresh(2)
    assert refresh.needs_prediction(True)
    refresh.update([0.1, 0, 0])
    refresh.action_delta(True)
    assert not refresh.needs_prediction(True)
    refresh.action_delta(True)
    assert refresh.needs_prediction(True)
    assert not refresh.needs_prediction(False)
    assert refresh.needs_prediction(True)
    with pytest.raises(ValueError):
        refresh.action_delta(True)


def test_instruction_limits():
    validate_correction(
        {
            "tool": "correct",
            "reason": "current visible offset",
            "delta_xyz_normalized": [0.1, 0, 0],
            "steps": 2,
        }
    )
    for delta, steps in [([float("nan"), 0, 0], 1), ([0.2, 0, 0], 1), ([0, 0, 0], 3)]:
        with pytest.raises(ValueError):
            validate_correction(
                {"tool": "correct", "reason": "x", "delta_xyz_normalized": delta, "steps": steps}
            )


def test_actual_numpy_window_state_can_reach_the_planner():
    state = {
        "window": {"aperture": np.float32(0.04), "holding_proxy": np.bool_(False)},
        "action": np.zeros(7),
    }
    decoded = json.loads(json.dumps(json_ready(state)))
    assert decoded["window"]["holding_proxy"] is False
    assert decoded["window"]["aperture"] == pytest.approx(0.04)
