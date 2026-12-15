import numpy as np
from experience_memory.short_correction_labels import evidence_kind, select_labels, active_segments


def test_success_is_imitation_despite_low_resolution_uncertainty():
    assert (
        evidence_kind(True, {"student_observation_support": False, "local_progress": "unknown"})
        == "episode_success_imitation"
    )


def test_failed_task_can_keep_local_progress_without_causal_claim():
    assert (
        evidence_kind(False, {"local_progress": "supported", "task_object": "supported"})
        == "local_progress_imitation"
    )
    assert evidence_kind(False, {"local_progress": "unknown", "task_object": "supported"}) is None


def test_paired_credit_is_separate_and_harm_is_not_positive():
    assert evidence_kind(True, paired="equivalent") == "episode_success_imitation"
    assert evidence_kind(False, paired="better") == "paired_effective_correction"
    assert evidence_kind(True, paired="worse") is None
    assert evidence_kind(True, {"clear_harm": True}) is None


def test_actual_contract_and_retention_rows():
    base = np.zeros((5, 7), np.float32)
    actual = base.copy()
    actual[1, 0] = 0.02
    actual[2, 0] = 0.08
    actual[3, 6] = 1
    data = {
        "base": base,
        "actual": actual,
        "window_weight": np.array([1, 1, 1, 1, 0]),
        "event_id": np.array([-1, 0, 1, 2, -1]),
    }
    labels = select_labels(data, True, [], {"0": "better"})
    assert [x["step"] for x in labels] == [0, 1]
    assert labels[0]["kind"] == "episode_success_imitation" and not labels[0]["changed_action"]
    assert labels[1]["kind"] == "paired_effective_correction"


def test_windows_are_actual_active_intervals():
    assert active_segments([0, 0.5, 1, 0, 1]) == [
        {"segment_id": 0, "start_step": 1, "end_step": 2},
        {"segment_id": 1, "start_step": 4, "end_step": 4},
    ]
