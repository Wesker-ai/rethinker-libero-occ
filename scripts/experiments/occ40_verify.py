"""Shared LIBERO-Occ helpers from the occ40_verify experiments."""

import numpy as np

from experiments.occ40_threshold import (
    LIMIT,
    OPEN,
    OUT,
    edge,
    entry,
    fast_entry,
    fingerprint,
    parallel,
    read,
    settle,
    stable,
    write,
)


def verify(path):
    r = read(path)
    key = r["key"]
    i = r["i"]
    with np.load(path.parent / "actions.npz") as z, fast_entry(entry(key, i)) as s:
        tape = z["actions"]
        assert len(tape) == r["steps"] and fingerprint(s) == r["initial"]
        for a in tape:
            s.env.step(a)
        assert fingerprint(s) == r["end"] and bool(s.success()) == r["official"], (
            key,
            i,
        )
        checks = settle(s, len(tape))
        assert (
            checks == r["checks"]
            and stable(checks) == r["stable"]
            and len(tape) + len(checks) <= LIMIT
        ), (key, i)
    return {"key": key, "i": i, "stable": r["stable"], "total": len(tape) + len(checks)}
