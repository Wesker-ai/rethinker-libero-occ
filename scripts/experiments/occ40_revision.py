"""Revise the four fragile task cards, keeping the first release and all its outcomes."""

import argparse
from itertools import islice
from types import SimpleNamespace

import numpy as np
from experiments.occ40_release import scope
from experiments.occ40_search import commands
from experiments.occ40_skills import Pick
from experiments.occ40_threshold import (
    LIMIT,
    OUT,
    PANEL,
    entry,
    fast_entry,
    fingerprint,
    parallel,
    read,
    settle,
    stable,
    write,
)
from experiments.occ_demo_value_panel import recall, retain
from experiments.occ_microwave_reference_transfer import mapped_replay
from experiments.occ_microwave_stages import Measure

NS = "occ40-repair-v2"
KEYS = ["occ_libero_" + t for t in ("10_01", "10_07", "10_09", "spatial_05")]


def proposal(key):
    if key.endswith("10_09"):
        return ["retry_microwave", 21, 13]
    return read(OUT / "calibration" / key / "frozen.json")["selected"]


def groups(key):
    old = read(OUT / "registry" / f"{key}.json")
    exclude = (
        {r["i"] for r in old["donors"]}
        | set(old["calibration"]["layouts"])
        | set(old["additional"])
        | set(PANEL)
        | set(range(4))
        | {21, 25}
    )
    confirm = [
        i
        for i in (
            12,
            17,
            19,
            20,
            23,
            29,
            35,
            49,
            11,
            18,
            33,
            46,
            28,
            22,
            15,
            16,
            10,
            7,
            8,
            5,
            6,
            4,
        )
        if i not in exclude
    ][:8]
    assert len(confirm) == 8
    return {"shared": list(PANEL), "reserve": old["additional"], "confirm": confirm}


def publish(key):
    old = read(OUT / "registry" / f"{key}.json")
    bad = [
        i
        for i in old["additional"]
        if not read(OUT / "release/reserve" / key / f"i{i}/result.json")["stable"]
    ]
    card = {
        "key": key,
        "policy": proposal(key),
        "prior_card": old["receipt"]["sha"],
        "counterexamples": bad,
        "groups": groups(key),
        "budget": LIMIT,
        "input": "same-task demonstrations and simulator pose/contact, no lookahead",
        "reason": "Select calibrated alternative for a task below six stable reserve successes; for mug use verified failure of grasp before trying another same-task reference.",
    }
    receipt = retain(key, card, scope(entry(key, 36)), NS, root=OUT / "hms")
    write(OUT / "revision/cards" / f"{key}.json", dict(card, receipt=receipt))


def microwave(s, first, second):
    m = Measure(s)
    d = m.sim.data
    policy = SimpleNamespace(
        m=m,
        spec=SimpleNamespace(source=first, gain=2.0),
        axes=lambda: d.site_xmat[m.heating].reshape(3, 3),
    )
    for a, _ in mapped_replay(policy):
        yield np.clip(a, -1, 1)
    if s.success():
        return
    # 杯子已入炉就转去关门。否则从当前现场张爪退让并换示范，沿用剩余预算。
    if not m.read()["goals"][0]:
        # An unproductive pickup ends this simulation's own attempt early. All withdrawal and retry steps are real.
        for _ in range(14):
            yield np.array([0.0, 0.0, 0.45, 0.0, 0.0, 0.0, -1.0])
        yield from commands(s, "occ_libero_10_09", [], ("shift", second))
    yield from finish_door(s, m)


def finish_door(s, m):
    if s.success() or not m.read()["goals"][0]:
        return
    w = Pick(s)
    d = m.sim.data
    rot = w.rotation()
    for tag, tangent, limit in [("dock", -0.058, 36), ("close", 0.031, 80)]:
        for _ in range(limit):
            if s.success() or not m.read()["goals"][0]:
                return
            door = d.body_xmat[m.door].reshape(3, 3)
            aim = d.body_xpos[m.door] + door @ np.array([0.195, tangent, 0.04])
            if tag == "dock" and np.linalg.norm(aim - d.site_xpos[m.tcp]) < 0.009:
                break
            yield w.action(aim - d.site_xpos[m.tcp], rot, 1.0, 0.55)


def trial(job):
    key, i, section = job
    dest = OUT / "revision" / section / key / f"i{i}"
    if (dest / "result.json").is_file():
        return
    e = entry(key, i)
    policy, receipt = recall(key, scope(e), NS, root=OUT / "hms")
    route = policy["policy"]
    with fast_entry(e) as s:
        tape = []
        initial = fingerprint(s)
        stream = (
            microwave(s, *route[1:])
            if route[0] == "retry_microwave"
            else commands(s, key, [], route)
        )
        for a in islice(stream, LIMIT):
            if s.success():
                break
            a = np.asarray(a)
            assert a.shape == (7,) and np.isfinite(a).all() and np.max(np.abs(a)) <= 1.00001
            s.env.step(a)
            tape.append(a.copy())
            if s.success():
                break
        end = fingerprint(s)
        official = bool(s.success())
        checks = settle(s, len(tape))
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest / "actions.npz", actions=tape)
    write(
        dest / "result.json",
        {
            "key": key,
            "i": i,
            "steps": len(tape),
            "stable": stable(checks),
            "official": official,
            "checks": checks,
            "initial": initial,
            "end": end,
            "route": route,
            "seed": e["case_seed"],
            "receipt": receipt,
            "lookahead_steps": 0,
        },
    )
    print(key, section, i, stable(checks), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    for key in KEYS:
        publish(key)
    jobs = [
        (key, i, sec)
        for sec in ("shared", "reserve", "confirm")
        for key in KEYS
        for i in groups(key)[sec]
    ]
    parallel(trial, jobs, a.jobs)
    from experiments.occ40_verify import verify

    fs = sorted((OUT / "revision").glob("*/*/i*/result.json"))
    assert len(fs) == 96
    write(OUT / "revision/physics_replay.json", parallel(verify, fs, a.jobs))
