import pytest

from experience_memory.demonstration_value import exception_route, rank_sources


def evidence(layout, source, x, success, initial=()):
    return {
        "layout": layout,
        "donor": source,
        "context": [x],
        "stable": success,
        "lift": None,
        "steps": 100,
        "initial": initial,
    }


def test_rank_ignores_insertion_order_and_uses_actual_transfer():
    rows = [evidence(1, 2, 0, True), evidence(2, 2, 0.1, False)]
    best = [evidence(1, 3, 0, True), evidence(2, 3, 0.1, True)]
    assert rank_sources({2: rows, 3: best}, [0]) == rank_sources({3: best, 2: rows}, [0]) == [3, 2]


def test_paired_rescue_locality_and_harm():
    rows = [
        evidence(1, 1, 0, False),
        evidence(1, 2, 0, True),
        evidence(2, 1, 0.04, True),
        evidence(2, 2, 0.04, False),
    ]
    assert exception_route(1, [1, 2], rows, [0.01])[0] == 2
    assert exception_route(1, [1, 2], rows, [0.035])[0] == 1
    assert exception_route(1, [1, 2], rows, [0.2])[0] == 1


def test_mismatched_start_never_creates_a_paired_rescue():
    rows = [evidence(1, 1, 0, False, ["first"]), evidence(1, 2, 0, True, ["second"])]
    assert exception_route(1, [1, 2], rows, [0])[0] == 1
    with pytest.raises(ValueError, match="Conflicting"):
        exception_route(1, [1, 2], [*rows, evidence(1, 2, 0, False, ["second"])], [0])
