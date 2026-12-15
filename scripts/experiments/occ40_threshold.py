"""Audit stable native completions on the eight shared LIBERO-Occ placements."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from experiments.occ_basket_transfer import edge, fingerprint, read, write
from experiments.occ_demo_value_env import fast_entry
from experiments.suite_expert_data import bilaterals, first_subjects

OUT = edge.OUT.parent / "occ40_stable_threshold_20261130"
PANEL = tuple(range(36, 44))
LIMIT = 600
OPEN = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])


def freeze_skill(name, layouts, expected_candidates):
    """Select only from complete development trials, before loading the test layouts."""
    folder = OUT / name
    candidates = {}
    for path in sorted((folder / "develop").glob("i*/*/result.json")):
        row = read(path)
        key = tuple(row["policy"]) if "policy" in row else (row["donor"], row["mode"])
        group = candidates.setdefault(key, {})
        if row["i"] in group:
            raise ValueError(f"Duplicate development record at {path}")
        group[row["i"]] = row
    if len(candidates) != expected_candidates or any(
        set(g) != set(layouts) for g in candidates.values()
    ):
        raise ValueError(f"Incomplete {name} calibration")
    ranking = sorted(
        (
            (
                key,
                sum(r["stable"] for r in group.values()),
                sum(r["steps"] for r in group.values()),
            )
            for key, group in candidates.items()
        ),
        key=lambda row: (-row[1], row[2], row[0]),
    )
    chosen = list(ranking[0][0])
    dest = folder / "frozen.json"
    if dest.is_file():
        if read(dest)["policy"] != chosen:
            raise ValueError(f"Existing {name} selection disagrees with evidence")
    else:
        write(
            dest,
            {
                "policy": chosen,
                "layouts": list(layouts),
                "ranking": ranking,
                "selection": "stable completions then total controls",
            },
        )
    return chosen


def entry(key, i):
    if i in PANEL:
        return edge.panel()[key, i][1]
    return dict(
        edge.archive()["tasks"][key],
        init_state_idx=i,
        environment_seed=i,
        case_seed=18530 + i,
    )


def settle(s, steps):
    fingers, partners = first_subjects(Path(s.assets["bddl"]["path"]), s.env.sim)
    checks = []
    if s.success():
        for _ in range(min(10, LIMIT - steps)):
            s.env.step(OPEN)
            checks.append(bool(s.success()) and not bilaterals(s.env.sim, fingers, partners))
    return checks


def stable(checks):
    # 末五步须持续满足目标，且双指不能同时接触同一目标物。预算不够验证五步也不计放稳。
    return len(checks) >= 5 and all(checks[-5:])


def play(s, tape):
    n = 0
    for a in tape:
        if s.success() or n == LIMIT:
            break
        s.env.step(a)
        n += 1
    return n


def audit(key, i):
    name, e = edge.panel()[key, i]
    r, actions, src = edge.baseline(name, key, e)
    with fast_entry(e) as s:
        initial = fingerprint(s)
        assert initial[0] == r["initial_state_sha256"], (key, i)
        n = play(s, actions)
        ok = bool(s.success())
        end = fingerprint(s)
        checks = settle(s, n)
        assert ok == bool(r["success"])
        return {
            "key": key,
            "i": i,
            "official": ok,
            "stable": stable(checks),
            "steps": n,
            "checks": checks,
            "initial": initial,
            "end": end,
            "source": src,
            "seed": e["case_seed"],
        }


def audit_one(job):
    key, i = job
    p = OUT / "native" / key / f"i{i}.json"
    if not p.exists():
        write(p, audit(key, i))
    return read(p)["stable"]


def parallel(fn, jobs, n):
    with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
        return list(pool.map(fn, jobs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=9)
    a = p.parse_args()
    keys = sorted(edge.archive()["tasks"])
    assert len(keys) == 40
    result = parallel(audit_one, [(k, i) for k in keys for i in PANEL], a.jobs)
    print("native stable", sum(result), len(result), flush=True)
