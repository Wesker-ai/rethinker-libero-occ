"""Paired counterfactuals at the first missed source-21 grasp. Times count actions already sent."""

import argparse
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
from experiments.occ40_release import scope
from experiments.occ40_revision import finish_door
from experiments.occ40_search import commands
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
    OUT as PREVIOUS,
)
from experiments.occ40_transfer import anchors, warp
from experiments.occ_demo_value_panel import recall
from experiments.occ_microwave_reference_transfer import load_source, mapped_replay
from experiments.occ_microwave_stages import Measure

KEY = "occ_libero_10_09"
ROOT = PREVIOUS.parent / "occ_microwave_source_forks_20261201"
NAMESPACE = "occ-microwave-fork-rethink-v1"
# All variables are observable at the fork, before either continuation is applied.
GATES = {
    "continue21": "keep the running source 21",
    "switch_on_miss": "switch on the first released and outside miss",
    "switch_if_no_recent_hold": "switch only if the last 10 controls contained no bilateral contact",
    "switch_if_no_lift": "switch only if cup gained at most 5 mm in the last 10 controls",
    "switch_if_both": "switch only if both no recent hold and no lift apply",
}


def repeat_reference():
    """Build the same shift-controller representation used by archived donor 13."""
    actions = load_source(21)[0]
    with fast_entry(entry(KEY, 21)) as s:
        m = Measure(s)
        d = m.sim.data
        pos, rot = anchors(s)
        hand, handrot = [], []
        for a in actions:
            if s.success():
                break
            hand.append(d.site_xpos[m.tcp].copy())
            handrot.append(d.site_xmat[m.tcp].reshape(3, 3).copy())
            s.env.step(a)
        assert s.success()
        checks = settle(s, len(hand))
        write(
            ROOT / "repeat21_reference.json",
            {"source": 21, "steps": len(hand), "checks": checks},
        )
    np.savez_compressed(
        ROOT / "repeat21_reference.npz",
        actions=actions[: len(hand)],
        pos=pos,
        rot=rot,
        hand=hand,
        handrot=handrot,
    )


def should_switch(gate, f):
    if gate not in GATES:
        raise ValueError(gate)
    return {
        "continue21": False,
        "switch_on_miss": True,
        "switch_if_no_recent_hold": not f["held_last10"],
        "switch_if_no_lift": f["lift_mm_last10"] <= 5,
        "switch_if_both": not f["held_last10"] and f["lift_mm_last10"] <= 5,
    }[gate]


def trial(job, *, destination=ROOT, memory_root=None, namespace=NAMESPACE):
    group, i, arm = job
    e = entry(KEY, i)
    dest = destination / group / f"i{i}" / arm
    receipt = None
    gate = "continue21" if arm == "continue21" else "switch_on_miss"
    if arm in ("hms", "updated"):
        card, receipt = recall(KEY, scope(e), namespace, root=memory_root or ROOT / "hms")
        gate = card["reflection"]["gate"]
    if (dest / "result.json").exists():
        saved = read(dest / "result.json")
        assert saved["receipt"] == receipt and gate == saved["gate"]
        return saved
    dest.mkdir(parents=True, exist_ok=True)
    actions, history, decision = [], [], {}
    using_backup = False
    with fast_entry(e) as s:
        m = Measure(s)
        state0 = fingerprint(s)
        history.append(m.read())

        def miss(t):
            nonlocal using_backup
            assert t == len(actions)
            now, earlier = history[-1], history[-11]
            f = {
                "held": now["held"],
                "inside": now["goals"][0],
                "held_last10": any(x["held"] for x in history[-10:]),
                "lift_mm_last10": 1000 * (now["cup"][2] - earlier["cup"][2]),
                "wrist_cup_distance_mm": 1000
                * float(np.linalg.norm(np.subtract(now["hand"], now["cup"]))),
            }
            assert not f["held"] and not f["inside"]
            using_backup = should_switch(gate, f)
            decision.update(
                step=t,
                features=f,
                switch=using_backup,
                fork=fingerprint(s),
                prefix_sha=sha256(np.asarray(actions).tobytes()).hexdigest(),
            )
            return using_backup

        def stream():
            teacher = SimpleNamespace(
                m=m,
                spec=SimpleNamespace(source=21, gain=2.0),
                axes=lambda: m.sim.data.site_xmat[m.heating].reshape(3, 3),
            )
            for a, _ in mapped_replay(teacher, on_missed_grasp=miss):
                yield np.clip(a, -1, 1)
            if using_backup:
                for _ in range(14):
                    yield np.array([0.0, 0.0, 0.45, 0.0, 0.0, 0.0, -1.0])
                if arm == "repeat21":
                    with np.load(ROOT / "repeat21_reference.npz") as z:
                        yield from warp(s, dict(z), "shift")
                else:
                    yield from commands(s, KEY, [], ("shift", 13))
            yield from finish_door(s, m)

        for a in stream():
            if len(actions) >= LIMIT or s.success():
                break
            a = np.asarray(a)
            assert a.shape == (7,) and np.isfinite(a).all() and abs(a).max() <= 1.00001
            s.env.step(a)
            actions.append(a.copy())
            history.append(m.read())
            if s.success() or len(actions) == LIMIT:
                break
        official = bool(s.success())
        end = fingerprint(s)
        checks = settle(s, len(actions))
        result = {
            "i": i,
            "seed": e["case_seed"],
            "arm": arm,
            "gate": gate,
            "receipt": receipt,
            "steps": len(actions),
            "total": len(actions) + len(checks),
            "official": official,
            "stable": stable(checks),
            "initial": state0,
            "end": end,
            "checks": checks,
            "decision": decision,
            "resume_step": decision["step"] + 14 if using_backup else None,
            "first_held": next((t for t, h in enumerate(history) if h["held"]), None),
            "first_inside": next((t for t, h in enumerate(history) if h["goals"][0]), None),
            "final_goals": history[-1]["goals"],
        }
    np.savez_compressed(dest / "actions.npz", actions=actions)
    write(dest / "trace.json", history)
    if group == "development":
        archive = next((PREVIOUS / "revision").glob(f"*/{KEY}/i{i}/actions.npz"))
        with np.load(archive) as z:
            assert np.array_equal(
                z["actions"][: decision["step"]],
                np.asarray(actions)[: decision["step"]],
            )
            if arm == "switch13":
                assert np.array_equal(z["actions"], actions)
                prior = read(archive.parent / "result.json")
                assert prior["end"] == end and prior["checks"] == checks
    write(dest / "result.json", result)
    return result


def compare(group):
    protocol = read(ROOT / "protocol.json")
    panel = protocol["development" if group == "development" else "panel"]
    arms = (
        ["continue21", "switch13", "repeat21"] if group == "development" else ["continue21", "hms"]
    )
    rows = []
    for i in panel:
        d = ROOT / group / f"i{i}"
        group_rows = {a: read(d / a / "result.json") for a in arms}
        base = group_rows["continue21"]
        for r in group_rows.values():
            assert r["initial"] == base["initial"] and r["total"] <= LIMIT
            for k in ("step", "prefix_sha", "fork", "features"):
                assert r["decision"].get(k) == base["decision"].get(k)
            if not r["decision"].get("switch"):
                assert r["end"] == base["end"] and r["checks"] == base["checks"]
        rows.append(group_rows)
    write(ROOT / (group + "_paired.json"), rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["development", "test"])
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    prot = read(ROOT / "protocol.json")
    if args.phase == "development":
        repeat_reference()
        cases = prot["development"]
        arms = ["continue21", "switch13", "repeat21"]
    else:
        cases = prot["panel"]
        arms = ["continue21", "hms"]
    parallel(trial, [(args.phase, i, a) for i in cases for a in arms], args.jobs)
    compare(args.phase)
