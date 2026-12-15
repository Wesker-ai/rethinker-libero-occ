"""Task-scoped card execution with a single verified-lift or failed-pick handoff."""

import argparse
from hashlib import sha256

import numpy as np
from experiments.occ40_release import scope
from experiments.occ40_threshold import OPEN, parallel
from experiments.occ_demo_value_env import (
    LIMIT,
    Geometry,
    entry,
    fast_scene,
    fingerprint,
    settle,
    write,
)
from experiments.occ_demo_value_env import (
    OUT as PRIOR,
)
from experiments.occ_demo_value_panel import grouped, read, recall, save_freeze
from experiments.occ_demo_value_release import RELEASE
from experiments.occ_demo_value_transfer import checksum, reference_commands
from experiments.occ_demo_value_update import NAMESPACE as PREVIOUS
from experiments.occ_source_breadth import OUT
from scipy.spatial.transform import Rotation

from experience_memory.demonstration_value import exception_route, rank_sources

NS = "physical-source-gate-20261201"
FEATURES = (
    "held",
    "lift_mm",
    "lift_last5_mm",
    "object_wrist_x_mm",
    "object_wrist_y_mm",
    "object_wrist_z_mm",
    "tilt_deg",
    "receiver_xy_mm",
)
INITIAL_FEATURES = (
    "obj_x_mm",
    "obj_y_mm",
    "obj_z_mm",
    "wrist_dx_mm",
    "wrist_dy_mm",
    "yaw_deg",
)


def initial_features(g):
    obj, rot, hand, _ = g.state()
    return {
        "obj_x_mm": float(obj[0] * 1000),
        "obj_y_mm": float(obj[1] * 1000),
        "obj_z_mm": float(obj[2] * 1000),
        "wrist_dx_mm": float((hand[0] - obj[0]) * 1000),
        "wrist_dy_mm": float((hand[1] - obj[1]) * 1000),
        "yaw_deg": float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))),
    }


def matches(rule, features):
    if rule["mode"] in ("keep", "switch"):
        return rule["mode"] == "switch"
    return all(
        (
            features[q["feature"]] <= q["value"]
            if q["op"] == "le"
            else features[q["feature"]] >= q["value"]
        )
        for q in rule["conditions"]
    )


def old_route(task, ctx, context):
    rel, receipt = recall(task, ctx, RELEASE)
    bank, old = recall(task, ctx, PREVIOUS)
    assert rel["update_sha"] == old["sha"] and rel["old_sha"] == bank["parent_hash"]
    base = rank_sources(grouped(bank["calibration"], bank["survivors"]), context)[0]
    route = base
    if rel["next_version"]:
        route, _ = exception_route(
            base,
            [r["id"] for r in bank["sources"]],
            bank["calibration"] + bank["deployed"] + bank["challenges"],
            context,
        )
    return route, receipt


def refs(task):
    d = PRIOR / task / "bank"
    result = {}
    for item in read(d / "manifest.json"):
        key = item["id"]
        p = d / f"i{key}.npz"
        assert checksum(p) == item["sha"]
        with np.load(p) as z:
            result[key] = dict(z)
    return result


def trial(job):
    task, panel, i, arm = job
    spec = read(OUT / "protocol.json")[task]
    d = OUT / task / panel / f"i{i}" / arm
    if (d / "result.json").exists():
        return read(d / "result.json")
    bank = refs(task)
    default = spec["fixed"]
    alt = spec["alternate"]
    e = entry(task, i)
    receipt = None
    with fast_scene(task, i) as s:
        g = Geometry(s)
        obj0, rot0, _, _ = g.state()
        source = default
        if arm == "old":
            source, receipt = old_route(task, scope(e), g.context().tolist())
        elif arm == "updated":
            card, receipt = recall(task, scope(e), NS, root=OUT / "hms")
            assert card["task"] == task and card["default"] == default and card["backup"] == alt
            source = card["default"]
            alt = card["backup"]
            rule = card["execution_rule"]
        init_features = initial_features(g)
        initial_switch = arm == "initial_forced" or (
            arm == "updated" and rule["when"] == "initial" and matches(rule, init_features)
        )
        if initial_switch:
            source = alt
        ref = bank[source]
        initial = fingerprint(s)
        tape = []
        dec = None
        height0 = float(g.sim.data.body_xpos[g.obj, 2])
        heights = [height0]
        nheld = 0
        first_held = None
        first_lift = None
        gen = reference_commands(g, ref, obj0, rot0)
        while len(tape) < LIMIT and not s.success():
            t = len(tape)
            held = g.held()
            height = float(g.sim.data.body_xpos[g.obj, 2])
            nheld = nheld + 1 if held else 0
            if held and first_held is None:
                first_held = t
            lifted = (height - height0) * 1000
            if nheld >= 4 and lifted >= 12 and first_lift is None:
                first_lift = t
            if (
                arm not in ("old", "initial_forced")
                and not initial_switch
                and dec is None
                and (first_lift is not None or t >= int(ref["grip"]) + 20)
            ):
                obj, rot, hand, handrot = g.state()
                offset = handrot.T @ (obj - hand) * 1000
                f = {
                    "held": int(held),
                    "lift_mm": lifted,
                    "lift_last5_mm": (height - heights[max(0, t - 5)]) * 1000,
                    "object_wrist_x_mm": float(offset[0]),
                    "object_wrist_y_mm": float(offset[1]),
                    "object_wrist_z_mm": float(offset[2]),
                    "tilt_deg": float(np.degrees(Rotation.from_matrix(rot0.T @ rot).magnitude())),
                    "receiver_xy_mm": float(np.linalg.norm(obj[:2]) * 1000),
                }
                change = arm == "forced" or (
                    arm == "updated" and rule["when"] == "checkpoint" and matches(rule, f)
                )
                dec = {
                    "t": t,
                    "phase": "lift" if first_lift is not None else "pickup_deadline",
                    "features": f,
                    "change": change,
                    "physical": fingerprint(s),
                    "prefix_sha": sha256(np.asarray(tape).tobytes()).hexdigest(),
                }
                if change:
                    backup = bank[alt]
                    # 持物时按已抬升的高度接入另一段搬运。空手时用物体当前位姿重新对齐抓取起点。
                    if held:
                        # Match the achieved rise to the backup's witnessed early carry, preserving its grasp phase.
                        lo = int(backup["grip"])
                        hi = min(
                            len(backup["actions"]),
                            max(lo + 1, (lo + int(backup["release"])) // 2 + 1),
                        )
                        rise = (backup["obj"][lo:hi, 2] - backup["obj"][0, 2]) * 1000
                        j = lo + int(np.argmin(abs(rise - lifted)))
                        gen = reference_commands(g, backup, obj0, rot0, j)
                    else:
                        j = 0
                        gen = reference_commands(g, backup, obj, rot, j)
                    dec["alternate_index"] = j
            a = next(gen, None)
            if a is None:
                break
            s.env.step(a)
            tape.append(a.copy())
            heights.append(float(g.sim.data.body_xpos[g.obj, 2]))
        for _ in range(min(16, LIMIT - len(tape))):
            if s.success():
                break
            s.env.step(OPEN)
            tape.append(OPEN.copy())
        official = bool(s.success())
        end = fingerprint(s)
        checks = settle(s, g, len(tape), s.env.step)
    r = {
        "task": task,
        "i": i,
        "panel": panel,
        "arm": arm,
        "source": source,
        "initial_features": init_features,
        "start_choice": initial_switch or (arm == "old" and source != default),
        "alternate": alt,
        "seed": e["case_seed"],
        "decision": dec,
        "receipt": receipt,
        "initial": initial,
        "end": end,
        "steps": len(tape),
        "total": len(tape) + len(checks),
        "checks": checks,
        "stable": len(checks) >= 5 and all(checks[-5:]),
        "official": official,
        "first_held": first_held,
        "first_lift": first_lift,
    }
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "actions.npz", actions=tape)
    write(d / "result.json", r)
    return r


def cases(task, section):
    spec = read(OUT / "protocol.json")[task]
    table = []
    for i in spec[section]:
        arms = (
            ["fixed", "forced"]
            if section == "dev"
            else ["fixed", "old", "updated", "forced", "initial_forced"]
        )
        d = OUT / task / section / f"i{i}"
        records = {arm: read(d / arm / "result.json") for arm in arms}
        base = records["fixed"]
        for arm, r in records.items():
            assert (
                r["initial"] == base["initial"]
                and r["total"] <= LIMIT
                and r["seed"] == base["seed"]
            )
            if arm not in ("old", "initial_forced") and not r.get("start_choice"):
                assert (r["decision"] is None) == (base["decision"] is None)
                if r["decision"]:
                    assert all(
                        base["decision"][k] == r["decision"][k]
                        for k in ("t", "phase", "physical", "prefix_sha", "features")
                    )
            if r["source"] == base["source"] and not (r["decision"] or {}).get("change"):
                assert base["end"] == r["end"] and base["checks"] == r["checks"]
            if section == "dev" and arm == "fixed":
                origin = next((PRIOR / task).glob(f"*/i{i}/d{spec['fixed']}/result.json"))
                archive = read(origin)
                with (
                    np.load(origin.parent / "actions.npz") as x,
                    np.load(d / arm / "actions.npz") as y,
                ):
                    assert (
                        np.array_equal(x["actions"], y["actions"])
                        and archive["checks"] == base["checks"]
                    )
        table.append(records)
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["dev", "holdout", "forced-audit"])
    a = p.parse_args()
    prot = read(OUT / "protocol.json")
    section = "holdout" if a.phase == "forced-audit" else a.phase
    arms = {
        "dev": ["fixed", "forced"],
        "holdout": ["fixed", "old", "updated"],
        "forced-audit": ["forced", "initial_forced"],
    }[a.phase]
    if a.phase == "forced-audit":
        assert all(
            (OUT / t / section / f"i{i}" / "updated/result.json").exists()
            for t in prot
            for i in prot[t][section]
        )
    parallel(
        trial,
        [(t, section, i, arm) for t in prot for i in prot[t][section] for arm in arms],
        4,
    )
    if a.phase != "holdout":
        for t in prot:
            save_freeze(OUT / t / (section + "_pairs.json"), cases(t, section))
