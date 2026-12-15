"""One fixed task-scoped route, one real rollout. Online selection cannot see terminal outcomes."""

import argparse
import os
from itertools import islice
from pathlib import Path

import numpy as np
from experiments.occ40_search import commands, order
from experiments.occ40_threshold import (
    LIMIT,
    OUT,
    PANEL,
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
from experiments.occ40_transfer import short
from experiments.occ_demo_value_panel import recall, retain
from experiments.occ_grasp_route_memory import family

NS = "occ40-release-v1"


def scope(e):
    root = Path(os.environ["LIBERO_OCC_ROOT"])
    suite = e["suite"]
    name = e["task_name"]
    assets = {
        k: {"sha256": edge.q.digest(root / d / suite / (name + ext))}
        for k, d, ext in [
            ("bddl", "bddl_files", ".bddl"),
            ("native_init", "init_files", ".pruned_init"),
        ]
    }
    return family(e, assets)


def policy(key):
    n = sum(read(OUT / "native" / key / f"i{i}.json")["stable"] for i in PANEL)
    if n >= 6:
        return ["native", None]
    task = short(key)
    if task in ("10_00", "10_01"):
        return ["geometry", "basket"]
    if task == "spatial_05":
        return ["geometry", "bowl"]
    if task in ("10_04", "10_06"):
        return ["geometry", "grip"]
    if task == "10_08":
        return ["moka", read(OUT / "moka/frozen.json")["policy"]]
    if task == "goal_09":
        return ["wine", read(OUT / "wine/frozen.json")["policy"]]
    if task == "10_09":
        return read(OUT / "calibration" / key / "frozen.json")["selected"]
    return ["near", "shift"]


def probe_layouts(key):
    bank = OUT / "bank" / key / "index.json"
    cal = OUT / "calibration" / key / "frozen.json"
    seen = set(PANEL) | set(range(4)) | set(range(4, 10)) | {11, 14}
    if bank.exists():
        seen.update(r["i"] for r in read(bank)["rows"])
    if cal.exists():
        seen.update(read(cal)["layouts"])
    # Separate from this panel's task-specific donors and calibration, not a new benchmark.
    return [
        i
        for i in (
            26,
            32,
            45,
            24,
            34,
            48,
            27,
            31,
            23,
            46,
            33,
            44,
            49,
            29,
            17,
            20,
            21,
            35,
        )
        if i not in seen
    ][:8]


def publish(key):
    e = entry(key, PANEL[0])
    p = policy(key)
    card = {
        "key": key,
        "policy": p,
        "geometry_inputs": "simulator poses and contacts",
        "lookahead": False,
        "budget": LIMIT,
        "threshold": 6,
        "panel": list(PANEL),
        "additional": probe_layouts(key),
    }
    if p[0] != "native":
        f = OUT / "bank" / key / "index.json"
        card["donors"] = read(f)["rows"] if f.exists() else []
        cal = OUT / "calibration" / key / "frozen.json"
        if cal.exists():
            card["calibration"] = read(cal)
        extra = {
            "moka": OUT / "moka/frozen.json",
            "wine": OUT / "wine/frozen.json",
        }.get(p[0])
        if extra:
            card["geometry_calibration"] = read(extra)
        assert not {r["i"] for r in card["donors"]} & set(PANEL)
        receipt = retain(key, card, scope(e), NS, root=OUT / "hms")
        recalled, _ = recall(key, scope(e), NS, root=OUT / "hms")
        assert recalled == card
        card = dict(card, receipt=receipt)
    write(OUT / "registry" / f"{key}.json", card)


def needs_prefix(route):
    return route in (["geometry", "basket"], ["geometry", "bowl"])


def prefix(job):
    key, i = job
    path = OUT / "new_prefix" / key / f"i{i}.npz"
    if path.exists():
        return
    from experiments.suite_expert_data import get_policy

    e = entry(key, i)
    with edge.scene(e) as (s, c):
        model = get_policy()
        model.reset()
        edge.q.seed_case(e["case_seed"], "cuda:0")
        tape = []
        initial = fingerprint(s)
        for _ in range(50):
            obs = edge.q.encode_observation(s.observe(), e["instruction"], c)[0]
            a, _ = model.select_action(obs)
            sent, gate = edge.q.action_gate(np.clip(a, -1, 1), c, s.action_spec)
            assert gate["allowed"]
            s.step(sent, "native")
            tape.append(sent.copy())
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, actions=tape, initial=initial)


def deploy(job):
    key, i, panel = job
    dest = OUT / "release" / panel / key / f"i{i}"
    if (dest / "result.json").is_file():
        return
    card = read(OUT / "registry" / f"{key}.json")
    e = entry(key, i)
    receipt = None
    if card["policy"][0] != "native":
        recalled, receipt = recall(key, scope(e), NS, root=OUT / "hms")
        assert recalled["key"] == key and recalled["policy"] == card["policy"]
        chosen = recalled["policy"]
    else:
        chosen = card["policy"]
    native = []
    expected = None
    if panel == "shared":
        name, e = edge.panel()[key, i]
        if chosen[0] == "native" or needs_prefix(chosen):
            r, native, _ = edge.baseline(name, key, e)
            expected = r["initial_state_sha256"]
    elif needs_prefix(chosen):
        with np.load(OUT / "new_prefix" / key / f"i{i}.npz") as z:
            native = z["actions"]
            expected = z["initial"][0]
    elif chosen[0] == "native":
        raise ValueError("No fresh native tape for reserve baseline")
    with fast_entry(e) as s:
        initial = fingerprint(s)
        assert expected is None or initial[0] == expected
        name, v = chosen
        actual = chosen
        if name == "moka":
            from experiments.occ40_moka import Moka

            angle, part, axis, o = v
            stream = Moka(s).solve(angle, part, axis, o == "rev")
        elif name == "wine":
            from experiments.occ40_wine import solve

            stream = solve(s, *v)
        else:
            if name == "near":
                actual = [v, order(key, s)[0]]
            stream = commands(s, key, native, actual)
        tape = []
        for a in islice(stream, LIMIT):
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
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest / "actions.npz", actions=tape)
    write(
        dest / "result.json",
        {
            "key": key,
            "i": i,
            "seed": e["case_seed"],
            "initial": initial,
            "end": end,
            "official": official,
            "stable": stable(checks),
            "steps": len(tape),
            "checks": checks,
            "route": actual,
            "receipt": receipt,
            "lookahead_steps": 0,
        },
    )
    print(key, i, stable(checks), len(tape), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("publish", "prefix", "shared", "reserve"))
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    keys = sorted(edge.archive()["tasks"])
    if args.phase == "publish":
        for key in keys:
            publish(key)
    elif args.phase == "prefix":
        for key in keys:
            card = read(OUT / "registry" / f"{key}.json")
            if needs_prefix(card["policy"]):
                for i in card["additional"]:
                    prefix((key, i))
    else:
        jobs = [
            (k, i, args.phase)
            for k in keys
            if args.phase == "shared"
            or read(OUT / "registry" / f"{k}.json")["policy"][0] != "native"
            for i in (
                PANEL
                if args.phase == "shared"
                else read(OUT / "registry" / f"{k}.json")["additional"]
            )
        ]
        parallel(deploy, jobs, args.jobs)
