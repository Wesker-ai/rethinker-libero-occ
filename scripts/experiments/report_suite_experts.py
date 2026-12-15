"""Shared LIBERO-Occ helpers from the report_suite_experts experiments."""

import json

import numpy as np

from experiments.suite_expert_data import BREADTH, OUT, SUITES, read, write


def baseline(name, key, entry):
    folder = OUT / "panel" / name / "native"
    if (folder / "evaluation.json").exists():
        record = read(folder / "evaluation.json")
        with np.load(folder / "actions.npz") as sample:
            actions = sample["applied"]
        assert record["resets"] == 1 and not record["restores"]
        return record, actions, "live"
    folder = BREADTH / "episodes" / (name + "_direct_vla")
    r = read(folder / "episode.json")
    assert (
        r["entry"]["init_state_idx"] == entry["init_state_idx"]
        and r["entry"]["case_seed"] == entry["case_seed"]
    )
    assert (
        r["native_reset_calls"] == 1
        and r["state_restore_calls"] == []
        and r["control_budget"] == 600
    )
    actions = [json.loads(s) for s in (folder / "control_steps.jsonl").open()]
    return (
        dict(
            success=r["official_task_success"],
            controls=r["control_steps"],
            initial_state_sha256=r["initial_state_sha256"],
            initial_input_audit=r["initial_input_audit"],
        ),
        np.asarray([s["action"] for s in actions if s["phase"] != "native_dummy"]),
        "archive",
    )
