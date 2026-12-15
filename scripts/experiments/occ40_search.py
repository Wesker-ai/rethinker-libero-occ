"""Execute ranked reference transfer; separately measure prospective perfect-simulator search."""

import argparse
import itertools

import numpy as np
from experiments.occ40_threshold import (
    LIMIT,
    OUT,
    PANEL,
    edge,
    fast_entry,
    fingerprint,
    parallel,
    read,
    settle,
    stable,
    write,
)
from experiments.occ40_transfer import anchors, deficit, warp


def order(key, s):
    folder = OUT / "bank" / key
    items = []
    for row in read(folder / "index.json")["rows"]:
        with np.load(folder / f"i{row['i']}.npz") as f:
            scores = np.linalg.norm(anchors(s)[0] - f["pos"], axis=1)
        items.append((float(scores.max() + scores.mean()), row["i"]))
    return [i for _, i in sorted(items)]


def commands(s, key, native, route):
    name, v = route
    if name == "native":
        yield from native
        return
    if name == "geometry":
        from experiments.occ40_skills import sequence

        yield from sequence(s, key, native, v)
        return
    with np.load(OUT / "bank" / key / f"i{v}.npz") as z:
        yield from warp(s, dict(z), name)


def run(s, key, native, route):
    tape = []
    initial = fingerprint(s)
    for a in itertools.islice(commands(s, key, native, route), LIMIT):
        if s.success():
            break
        a = np.asarray(a)
        assert a.shape == (7,) and np.isfinite(a).all() and np.max(np.abs(a)) <= 1.00001
        s.env.step(a)
        tape.append(a.copy())
        if s.success():
            break
    official = bool(s.success())
    end = fingerprint(s)
    checks = settle(s, len(tape))
    return {
        "stable": stable(checks),
        "official": official,
        "steps": len(tape),
        "checks": checks,
        "initial": initial,
        "end": end,
    }, np.array(tape)


def test(job):
    key, i, version = job
    dest = OUT / version / key / f"i{i}"
    if (dest / "result.json").is_file():
        return
    dest.mkdir(parents=True, exist_ok=True)
    name, e = edge.panel()[key, i]
    record, native, _ = edge.baseline(name, key, e)
    with fast_entry(e) as s:
        donors = order(key, s)
    from experiments.occ40_skills import choices

    skill = [("geometry", v) for v in choices(key)] if version != "reference" else []
    ranked = skill + [(mode, j) for mode in ("shift", "turn", "raw") for j in donors]
    routes = [("native", -1), *ranked]
    ledger = []
    # Evaluate one-shot retrieval on all placements even when native would succeed.
    one = None
    best = None
    selected = None
    for k, route in enumerate(routes):
        if k > 1 and best is not None:
            break
        with fast_entry(e) as s:
            r, _tape = run(s, key, native, route)
        assert r["initial"][0] == record["initial_state_sha256"]
        if k == 0:
            assert r["stable"] == read(OUT / "native" / key / f"i{i}.json")["stable"]
        if k == 1:
            one = dict(r, route=route)
        ledger.append(
            {
                "route": route,
                "stable": r["stable"],
                "steps": r["steps"],
                "checks": len(r["checks"]),
            }
        )
        if k == 0 or r["stable"] and best is None:
            selected = route
        if r["stable"] and best is None:
            best = r
    with fast_entry(e) as s:
        result, actual = run(s, key, native, selected)
    assert result["stable"] == (best is not None)
    if best:
        assert result["end"] == best["end"]
    np.savez_compressed(dest / "actions.npz", actions=actual)
    write(
        dest / "result.json",
        dict(
            **result,
            selected=selected,
            one_shot=one,
            ledger=ledger,
            key=key,
            i=i,
            prediction_steps=sum(
                r["steps"] + r["checks"]
                for r in ledger[
                    : next(
                        (j + 1 for j, r in enumerate(ledger) if r["stable"]),
                        len(ledger),
                    )
                ]
            ),
        ),
    )
    print(key, i, result["stable"], selected, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("version")
    p.add_argument("--keys", nargs="*")
    p.add_argument("--jobs", type=int, default=10)
    a = p.parse_args()
    jobs = [(k, i, a.version) for i in PANEL for k in (a.keys or deficit())]
    parallel(test, jobs, a.jobs)
