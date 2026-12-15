"""Shared LIBERO-Occ helpers from the occ_multitask_recap experiments."""

from collections import Counter, defaultdict

import json

from pathlib import Path

import numpy as np

from experiments import occ_recap_branch as recap

from experiments.occ_factorial_train_audit import digest, read, write

NATIVE = "_pair_negative"

TEACHER = "_pair_positive"


def json_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def episode_tape(result_file):
    entries = json_rows(result_file.parent / "control_steps.jsonl")
    assert len(entries) > 10 and all(row["phase"] == "native_dummy" for row in entries[:10])
    assert all(row["phase"] != "native_dummy" for row in entries[10:])
    return np.asarray([row["action"] for row in entries[10:]]), entries[10:]


def signed_samples(sample):
    row, images, state, actions, mask = sample
    receipt = Path(row["receipt"])
    if receipt.name in ("source.json", "paired.json"):
        neg = recap._paired_negative(sample)
        start, idx = neg[0]["branch_start"], 0
        controls = neg[3][0, mask[0]]
        fail_path = neg[0]["outcome_receipt"]
    else:
        fail_path = row["paired_failure_receipt"]
        fail = read(Path(fail_path))
        if "executed_steps" in row:
            good_path = Path(fail_path).parent.parent / "teacher/result.json"
            good = read(good_path)
            same = read(receipt)
            edits = row["executed_steps"]
            assert same["rescue"] and not fail["success"] and good["success"]
            assert same["initial"] == fail["initial"] == good["initial"]
            assert same["seed"] == fail["seed"] == good["seed"] == row["seed"]
            assert same["edits"] == edits == list(range(edits[0], edits[-1] + 1))
            with np.load(Path(fail_path).with_name("actions.npz")) as f:
                bad = f["applied"]
            with np.load(good_path.with_name("actions.npz")) as g:
                good_tape = g["applied"]
            start, idx = edits[0], 0
            length = len(edits)
        elif receipt.name == "episode.json":
            good = read(receipt)
            assert good["official_task_success"] and not fail["official_task_success"]
            assert all(
                good[k] == fail[k]
                for k in ("initial_state_sha256", "initial_input_audit", "control_budget")
            )
            assert good["entry"]["case_seed"] == fail["entry"]["case_seed"] == row["seed"]
            bad, b = episode_tape(Path(fail_path))
            good_tape, g = episode_tape(receipt)
            shared = min(len(bad), len(good_tape))
            at = np.flatnonzero((bad[:shared] != good_tape[:shared]).any(axis=1))
            if not len(at):
                raise ValueError("No actual divergence between the archived branches")
            start = int(at[0])
            assert start % 10 == 0
            idx = start // 10
            length = int(mask[idx].sum())
            assert all(x["phase"] == "native_vla" for x in b[start : start + length])
            assert all(
                x["phase"] == g[start]["phase"] != "native_vla" for x in g[start : start + length]
            )
        else:
            raise ValueError(f"No matched first-chunk reader for {receipt}")
        assert np.array_equal(bad[:start], good_tape[:start])
        np.testing.assert_allclose(
            good_tape[start : start + length], actions[idx, mask[idx]], rtol=0, atol=1e-6
        )
        controls = bad[start : start + length]
    assert int(mask[idx].sum()) == len(controls) > 0
    assert np.isfinite(controls).all() and np.abs(controls).max() <= 1.00001
    assert not np.allclose(controls, actions[idx, mask[idx]], rtol=0, atol=1e-6)
    observation = (images[idx : idx + 1], state[idx : idx + 1])
    neg_actions = np.zeros_like(actions[idx : idx + 1])
    neg_actions[0, mask[idx]] = controls
    tag = {**row, "branch_start": int(start), "no_stitch": True}
    pos = {
        **tag,
        "episode": row["episode"] + TEACHER,
        "advantage_condition": "positive",
        "action_origin": "paired_successful_first_block",
    }
    neg = {
        **tag,
        "episode": row["episode"] + NATIVE,
        "advantage_condition": "negative",
        "official_success": False,
        "outcome_receipt": str(fail_path),
        "action_origin": "paired_unsuccessful_first_block",
    }
    return (
        (pos, *observation, actions[idx : idx + 1], mask[idx : idx + 1]),
        (neg, *observation, neg_actions, mask[idx : idx + 1]),
    )


def paired_bank(bank):
    out = defaultdict(list)
    for kind, samples in bank.items():
        for sample in samples:
            if kind == "rescue":
                out[kind].extend(signed_samples(sample))
            else:
                row, *arrays = sample
                out[kind].append(
                    ({**row, "advantage_condition": "none", "action_origin": kind}, *arrays)
                )
    return out
