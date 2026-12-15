"""Screen one phase-aligned alternative per task; validate abstentions on a separate panel."""

import itertools
import random

import numpy as np
from experiments.occ40_threshold import (
    LIMIT,
    entry,
    fast_entry,
    fingerprint,
    parallel,
    read,
    settle,
    stable,
    write,
)
from experiments.occ40_threshold import (
    OUT as ARCHIVE,
)
from experiments.occ40_transfer import anchors, warp
from experiments.occ_demo_value_panel import save_freeze

OUT = ARCHIVE.parent / "occ_source_applicability_20261201"
PRIMARY = {"occ_libero_goal_06", "occ_libero_goal_09", "occ_libero_10_09"}


def close_phase(actions):
    # Three positive closure commands, preceded by an actual opening command.
    pos = actions[:, 6] > 0
    for k in range(2, len(pos)):
        if all(pos[k - 2 : k + 1]) and np.any(actions[: k - 2, 6] < 0):
            return k + 1
    return None


def make_plan():
    plan = {}
    for path in sorted((ARCHIVE / "registry").glob("occ_libero*.json")):
        card = read(path)
        key = card["key"]
        if card["policy"][0] == "native" or key in PRIMARY:
            continue
        ids = [r["i"] for r in card["donors"]]
        if len(ids) < 2:
            plan[key] = {
                "eligible": False,
                "donors": ids,
                "reason": "fewer than two verified references",
            }
            continue
        cal = card["calibration"]["layouts"]
        tab = {i: {} for i in cal}
        for i in cal:
            for r in read(ARCHIVE / "calibration" / key / f"i{i}.json"):
                if r["policy"][0] == "shift":
                    tab[i][r["policy"][1]] = r
        fixed = min(
            ids,
            key=lambda d: (
                -sum(z[d]["stable"] for z in tab.values()),
                sum(z[d]["steps"] if z[d]["stable"] else 600 for z in tab.values()),
                d,
            ),
        )
        alt = min(
            (d for d in ids if d != fixed),
            key=lambda d: (
                -sum(not z[fixed]["stable"] and z[d]["stable"] for z in tab.values()),
                sum(z[fixed]["stable"] and not z[d]["stable"] for z in tab.values()),
                sum(z[d]["steps"] if z[d]["stable"] else 600 for z in tab.values()),
                d,
            ),
        )
        phases = []
        for j in (fixed, alt):
            with np.load(ARCHIVE / "bank" / key / f"i{j}.npz") as f:
                phases.append(close_phase(f["actions"]))
        if None in phases:
            plan[key] = {
                "eligible": False,
                "donors": ids,
                "reason": "no matched close phase",
            }
            continue
        available = sorted(
            set(range(50)) - set(ids) - set(cal) - set(card["additional"]) - set(card["panel"])
        )
        sample = random.Random("gate-general-1201-" + key).sample(available, 12)
        plan[key] = {
            "eligible": True,
            "fixed": fixed,
            "alternate": alt,
            "phase": phases,
            "search": sample[:4],
            "validation": sample[4:],
            "donor_count": len(ids),
        }
    save_freeze(OUT / "breadth_protocol.json", plan)
    return plan


def trial(job, record=None):
    key, section, i, change = job
    arm = "switch" if change else "fixed"
    d = OUT / "breadth" / key / section / f"i{i}" / arm
    if record is None and (d / "result.json").exists():
        return read(d / "result.json")
    spec = read(OUT / "breadth_protocol.json")[key]
    donors = spec["fixed"], spec["alternate"]
    t, j = spec["phase"]
    with (
        fast_entry(entry(key, i)) as s,
        np.load(ARCHIVE / "bank" / key / f"i{donors[0]}.npz") as first,
        np.load(ARCHIVE / "bank" / key / f"i{donors[1]}.npz") as second,
    ):
        initial = fingerprint(s)
        if record is not None:
            step = s.env.step
            tick = 0
            record(s, tick)

            def observed_step(action):
                nonlocal tick
                outcome = step(action)
                tick += 1
                if tick % 4 == 0 or tick == t:
                    record(s, tick)
                return outcome

            s.env.step = observed_step

        frame = anchors(s)
        src = warp(s, first, "shift", task_frame=frame)
        tape = []
        fork = None
        for a in itertools.islice(src, t):
            if s.success():
                break
            s.env.step(a)
            tape.append(a)
        if not s.success() and len(tape) == t:
            fork = fingerprint(s)
            if change:
                src = warp(s, second, "shift", start_index=j, task_frame=frame)
            for a in itertools.islice(src, LIMIT - len(tape)):
                if s.success():
                    break
                s.env.step(a)
                tape.append(a)
        end = fingerprint(s)
        checks = settle(s, len(tape))
        if record is not None:
            record(s, len(tape) + len(checks))
    import hashlib

    row = {
        "i": i,
        "initial": initial,
        "end": end,
        "fork": fork,
        "step": t if fork is not None else None,
        "applied": change and fork is not None,
        "prefix_sha": hashlib.sha256(np.asarray(tape[:t]).tobytes()).hexdigest(),
        "stable": stable(checks),
        "total": len(tape) + len(checks),
    }
    if record is not None:
        assert row == read(d / "result.json")
        return row
    d.mkdir(parents=True, exist_ok=True)
    write(d / "result.json", row)
    return row


def summarize(key, spec, section):
    wins = []
    loss = []
    fixed = alt = hits = 0
    steps = []
    for i in spec[section]:
        d = OUT / "breadth" / key / section / f"i{i}"
        a, b = [read(d / k / "result.json") for k in ("fixed", "switch")]
        assert all(a[k] == b[k] for k in ("initial", "fork", "prefix_sha", "step"))
        fixed += a["stable"]
        alt += b["stable"]
        hits += b["applied"]
        if b["applied"]:
            steps.append(b["step"])
        if b["stable"] and not a["stable"]:
            wins.append(i)
        if a["stable"] and not b["stable"]:
            loss.append(i)
    return {
        "fixed": fixed,
        "switched": alt,
        "rescues": wins,
        "harms": loss,
        "triggered": hits,
        "steps": steps,
    }


def run():
    specs = make_plan()
    for section in ("search", "validation"):
        jobs = [
            (k, section, i, b)
            for k, s in specs.items()
            if s["eligible"]
            for i in s[section]
            for b in (False, True)
        ]
        parallel(trial, jobs, 5)
        stats = {k: summarize(k, s, section) for k, s in specs.items() if s["eligible"]}
        if section == "search":
            for r in stats.values():
                r["admit"] = bool(r["rescues"]) and not r["harms"]
        save_freeze(OUT / f"breadth_{section}.json", stats)


if __name__ == "__main__":
    run()
