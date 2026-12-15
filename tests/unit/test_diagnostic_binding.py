import numpy as np
import pytest
from experience_memory.diagnostic_binding import evaluate_book_box


def test_actual_proposed_object_must_overlap_oracle_only_mask():
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:40, 20:40] = True
    assert evaluate_book_box(
        "dark rectangular object", [("agentview", mask, [180, 180, 410, 410])]
    )["qualified"]
    assert not evaluate_book_box(
        "dark rectangular object", [("agentview", mask, [600, 600, 800, 800])]
    )["qualified"]
    assert not evaluate_book_box("milk", [("agentview", mask, [180, 180, 410, 410])])["qualified"]


def test_invalid_coordinates_reject_before_any_dispatch():
    with pytest.raises(ValueError):
        evaluate_book_box("black object", [("wrist", np.ones((4, 4)), [0, 2, 1001, 100])])
