"""Shared LIBERO-Occ helpers from the occ_recap_branch experiments."""

from collections import defaultdict

import json

from pathlib import Path

import numpy as np


def condition_instruction(instruction, sign):
    if sign == "none":
        return instruction
    if sign not in ("positive", "negative"):
        raise ValueError(f"Unknown advantage condition {sign!r}")
    return f"{instruction}\nAdvantage: {sign}"


def condition_sample(sample, dropout_draw):
    row, *arrays = sample
    sign = row["advantage_condition"]
    if not 0 <= dropout_draw <= 1:
        raise ValueError("Expected a uniform conditioning-dropout draw")
    if dropout_draw < 0.30:
        sign = "none"
    return (
        {
            **row,
            "instruction": condition_instruction(row["instruction"], sign),
            "used_condition": sign,
        },
        *arrays,
    )


def _read(path):
    return json.loads(path.read_text())


def _branch_dirs(row):
    receipt = Path(row["receipt"])
    provenance = _read(receipt)
    if receipt.name == "paired.json":
        teacher = receipt.parent / "wrist_teacher"
        native = receipt.parent / "native"
        if not (
            provenance["teacher"]
            and provenance["teacher_release_stable"]
            and provenance["grasp_verified"]
            and provenance["native"] is False
        ):
            raise ValueError(f"Unverified teacher or counterpart in {receipt}")
    elif receipt.name == "source.json":
        teacher = Path(provenance["source"])
        native = teacher.parent / "continue_clean"
    else:
        raise ValueError(f"Unsupported rescue provenance {receipt}")
    return teacher, native


def _paired_negative(sample):
    row, images, state, actions, mask = sample
    teacher, native = _branch_dirs(row)
    good, bad = (_read(path / "result.json") for path in (teacher, native))
    split = good["checkpoint"]
    if (
        good["success"] is not True
        or bad["success"] is not False
        or split != bad["checkpoint"]
        or split["queue"]
        or good["layout"] != row["layout"]
        or bad["layout"] != row["layout"]
        or good["seed"] != bad["seed"]
    ):
        raise ValueError(f"Mismatch in matched positive/negative branches of {row['episode']}")
    at = split["step"]
    end = at + int(mask[0].sum())
    if not mask[0, : end - at].all() or mask[0, end - at :].any():
        raise ValueError("Expected a contiguous first decision window")
    with np.load(native / "trajectory.npz", allow_pickle=False) as base:
        with np.load(teacher / "trajectory.npz", allow_pickle=False) as expert:
            a, b = base["applied"], expert["applied"]
            if (
                len(a) < end
                or len(b) < end
                or not np.array_equal(a[:at], b[:at])
                or not np.all(base["stage"][at:end] == "vla")
                or not np.allclose(b[at:end], actions[0, mask[0]], rtol=0, atol=1e-6)
            ):
                raise ValueError(f"Action ledger does not match saved windows for {row['episode']}")
            failed_chunk = np.zeros_like(actions[:1])
            failed_chunk[0, mask[0]] = a[at:end]
    negative = {
        **row,
        "episode": row["episode"] + "_matched_native_negative",
        "official_success": False,
        "action_origin": "failed_native",
        "advantage_condition": "negative",
        "branch_start": at,
        "action_key": "applied",
        "action_path": str(native / "trajectory.npz"),
        "outcome_receipt": str(native / "result.json"),
    }
    return negative, images[:1], state[:1], failed_chunk, mask[:1]


def expand_bank(bank):
    """Use the existing source mixer; split its rescue budget between paired arms."""
    expanded = defaultdict(list)
    for kind, samples in bank.items():
        for sample in samples:
            row, *arrays = sample
            if kind == "rescue":
                negative = _paired_negative(sample)
                teacher = {
                    **row,
                    "advantage_condition": "positive",
                    "action_origin": "verified_teacher",
                    "branch_start": negative[0]["branch_start"],
                }
                expanded[kind].extend([(teacher, *arrays), negative])
            else:
                expanded[kind].append(
                    ({**row, "advantage_condition": "none", "action_origin": kind}, *arrays)
                )
    if not expanded["rescue"]:
        raise ValueError("Paired outcome conditioning requires a matched rescue")
    return expanded
