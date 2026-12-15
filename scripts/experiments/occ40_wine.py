"""Receiver-relative bottle placement with contact-verified pickup and pose feedback."""

import argparse

import numpy as np
from experiments.occ40_skills import Pick
from experiments.occ40_threshold import (
    LIMIT,
    OPEN,
    OUT,
    PANEL,
    entry,
    fast_entry,
    fingerprint,
    freeze_skill,
    parallel,
    settle,
    stable,
    write,
)
from experiments.occ_demo_value_env import Geometry
from scipy.spatial.transform import Rotation

KEY = "occ_libero_goal_09"


def prepare(i):
    dest = OUT / "wine" / "bank" / f"i{i}.npz"
    dest.parent.mkdir(exist_ok=True, parents=True)
    with fast_entry(entry(KEY, i)) as s, np.load(OUT / "bank" / KEY / f"i{i}.npz") as z:
        g = Geometry(s)
        states = []
        contacts = []
        for a in z["actions"]:
            states.append(g.state())
            contacts.append(g.held())
            s.env.step(a)
        end = g.state()
        assert s.success()
    ix = [j for j in range(len(contacts) - 6) if all(contacts[j : j + 6])]
    if not ix:
        return
    t = ix[0]
    obj, rot, hand, ori = states[t]
    inhand = [j for j in range(t, len(states)) if contacts[j]]
    p, r, _h, _o = zip(*states[t : inhand[-1] + 1], strict=True)
    np.savez_compressed(
        dest,
        offset=rot.T @ (hand - obj),
        rotation=rot.T @ ori,
        positions=p,
        rotations=r,
        final=end[0],
        endrot=end[1],
    )


def solve(s, donor, mode):
    w = Pick(s)
    g = Geometry(s)
    name = g.name
    d = g.sim.data
    with np.load(OUT / "wine" / "bank" / f"i{donor}.npz") as ref:
        ref = dict(ref)
    yield from w.pick(name, "donor", ref)
    if not w.held(name):
        return
    o, R = g.receiver_frame()
    _obj, rot, _h, _ori = g.state()
    endp = o + R @ ref["final"]
    endrot = R @ ref["endrot"]
    curr = w.pos(name)
    center = endp.copy()
    if mode == "center":
        center[0] = o[0]
    if mode == "trace":
        # Track the bottle path, so a small amount of slip does not shift the handoff pose.
        waypoints = [
            (o + R @ p, R @ a, 15) for p, a in zip(ref["positions"][::5], ref["rotations"][::5])
        ]
    else:
        high = max(curr[2], endp[2] + 0.095)
        waypoints = [
            (np.r_[curr[:2], high], R @ rot, 75),
            (np.r_[center[:2], high], endrot, 100),
        ]
    waypoints.append((center, endrot, 100))
    for p, a, limit in waypoints:
        for _ in range(limit):
            if not w.held(name):
                return
            xo = w.pos(name)
            O = d.body_xmat[w.body[name]].reshape(3, 3)
            change = a @ O.T
            delta = p + change @ (d.site_xpos[w.site] - xo) - d.site_xpos[w.site]
            if np.linalg.norm(p - xo) < 0.007 and Rotation.from_matrix(change).magnitude() < 0.12:
                break
            yield w.action(delta, change @ w.rotation(), 1, 0.62)
    for _ in range(18):
        yield OPEN


def trial(job):
    from itertools import islice

    i, donor, mode, section = job
    dest = OUT / "wine" / section / f"i{i}" / f"{donor}_{mode}"
    if (dest / "result.json").is_file():
        return
    with fast_entry(entry(KEY, i)) as s:
        initial = fingerprint(s)
        tape = []
        for a in islice(solve(s, donor, mode), LIMIT):
            if s.success():
                break
            s.env.step(a)
            tape.append(a)
        official = bool(s.success())
        end = fingerprint(s)
        checks = settle(s, len(tape))
        r = {
            "key": KEY,
            "i": i,
            "donor": donor,
            "mode": mode,
            "stable": stable(checks),
            "official": official,
            "steps": len(tape),
            "checks": checks,
            "initial": initial,
            "end": end,
        }
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest / "actions.npz", actions=tape)
    write(dest / "result.json", r)
    print(i, donor, mode, r["stable"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("section")
    a = p.parse_args()
    ds = [10, 13, 16, 22, 25]
    if a.section == "develop":
        parallel(prepare, ds, 3)
        jobs = [
            (i, j, m, a.section)
            for i in (5, 7, 9)
            for j in ds
            for m in ("trace", "direct", "center")
        ]
    else:
        j, m = freeze_skill("wine", (5, 7, 9), 15)
        jobs = [(i, j, m, a.section) for i in PANEL]
    parallel(trial, jobs, 5)
