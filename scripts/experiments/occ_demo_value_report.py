"""Shared LIBERO-Occ helpers from the occ_demo_value_report experiments."""

import numpy as np

from experiments.occ_basket_transfer import fingerprint, read

from experiments.occ_demo_value_env import CAL, OUT, Geometry, fast_scene, settle, write


def audit_native(task, i):
    folder = OUT / task / "native" / f"i{i}"
    r = read(folder / "result.json")
    with np.load(folder / "actions.npz") as z, fast_scene(task, i) as s:
        g = Geometry(s)
        assert fingerprint(s) == r["initial"]
        for a in z["actions"]:
            s.env.step(a)
        assert fingerprint(s) == r["end"] and s.success() == r["official"]
        assert settle(s, g, r["steps"], s.env.step) == r["checks"]
    return r
