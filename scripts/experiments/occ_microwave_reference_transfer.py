"""Shared LIBERO-Occ helpers from the occ_microwave_reference_transfer experiments."""

import json

from functools import lru_cache

from hashlib import sha256

import numpy as np

from experiments.occ_wrist_microwave_panel import PREVIOUS

from scipy.spatial.transform import Rotation

BANK = PREVIOUS.parent / "occ_microwave_contact_policy_20261130" / "reference_bank"


@lru_cache(maxsize=3)
def load_source(source):
    path = BANK / f"native{source}.npz"
    manifest = json.loads((BANK / "manifest.json").read_text())
    expected = next(row["sha256"] for row in manifest if row["source"] == source)
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Changed reference {source}")
    with np.load(path) as data:
        poses = list(
            zip(*(data[k] for k in ("hand", "cup", "hand_rot", "cup_rot", "held", "in_oven")))
        )
        return data["actions"], poses, int(data["grip"]), int(data["inside"])


def mapped_replay(policy, on_missed_grasp=None):
    """Optionally let a caller continue the same stream after its first missed grasp."""
    checked_miss = False
    m = policy.m
    d = m.sim.data
    spec = policy.spec
    O = policy.axes()
    origin = d.site_xpos[m.heating]
    if spec.source == 0:
        # Nearest in the current mug-to-oven offset among prior native successes.
        c = np.array(m.read()["cup"])
        source = min((21, 25, 39), key=lambda i: np.linalg.norm(load_source(i)[1][0][1] - c))
    else:
        source = spec.source
    acts, poses, grip, inside = load_source(source)
    shift = np.array(m.read()["cup"]) - poses[0][1]
    yaw = O.T @ d.body_xmat[m.cup].reshape(3, 3) @ poses[0][3].T
    for k, (a, (hand, cup, rot, cup_rot, held, in_oven)) in enumerate(zip(acts, poses)):
        # Fade the correction as the mug moves from the pickup frame into the oven frame.
        entry = np.clip(k / max(1, grip - 48), 0, 1)
        exit = np.clip((inside - k) / max(1, inside - grip), 0, 1)
        w = entry * exit
        pos = hand + w * (shift + (yaw - np.eye(3)) @ (hand - poses[0][1]))
        angle = Rotation.from_rotvec(w * Rotation.from_matrix(yaw).as_rotvec()).as_matrix() @ rot
        dp = origin + O @ pos - d.site_xpos[m.tcp]
        dr = Rotation.from_matrix(O @ angle @ d.site_xmat[m.tcp].reshape(3, 3).T).as_rotvec()
        action = a.copy()
        action[:6] += np.clip(spec.gain * np.r_[dp / 0.05, dr / 0.5], -1, 1)
        yield action, "source_" + str(source)
        if (
            not checked_miss
            and k > grip + 26
            and k < inside
            and not m.read()["held"]
            and not m.read()["goals"][0]
        ):
            checked_miss = True
            if on_missed_grasp is None or on_missed_grasp(k + 1):
                return
