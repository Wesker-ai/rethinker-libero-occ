"""Shared LIBERO-Occ helpers from the occ_dagger_branch experiments."""

import numpy as np

from experiments import occ_full_posttrain as fit

TRAIN_LAYOUTS = tuple(range(34, 40))


def load_queries(manifest, root):
    """Return standard training tuples for a separate, source-balanced DAgger stratum."""
    bank = []
    seen = set()
    for row in manifest["dagger_queries"]:
        key = row["task_id"], row["layout"]
        teacher_outcome = (
            row["official_success"]
            if manifest.get("credit_endpoint") == "official_common_budget"
            else row["stable_success"]
        )
        if (
            row["layout"] not in TRAIN_LAYOUTS
            or key in seen
            or row["layout"] in manifest["heldout_layouts"].get(row["task_id"], [])
            or row["source"] != "dagger_query"
            or row["policy_hash"] != manifest["student_sha256"]
            or row["advantage"] != int(teacher_outcome) - int(row["learner_success"])
        ):
            raise ValueError("Invalid DAgger query provenance or held-out layout")
        seen.add(key)
        file = root / row["path"]
        if fit.q.digest(file) != row["path_sha256"]:
            raise ValueError("Training query changed after registration")
        with np.load(file, allow_pickle=False) as data:
            images, states, actions, mask = [
                data[k] for k in ("images", "state", "actions", "mask")
            ]
        n = len(states)
        if (
            not n
            or states.shape != (n, 8)
            or images.shape[:2] != (n, 2)
            or images.shape[-1] != 3
            or images.dtype != np.uint8
            or actions.shape != (n, fit.HORIZON, 7)
            or mask.shape != actions.shape[:2]
            or mask.dtype != bool
            or not np.all(mask.any(axis=1))
            or not np.isfinite(actions[mask]).all()
            or not np.isfinite(states).all()
            or np.abs(actions[mask]).max() > 1.00001
        ):
            raise ValueError("Invalid DAgger teacher action or observation")
        bank.append((row, images, states, actions, mask))
    return bank
