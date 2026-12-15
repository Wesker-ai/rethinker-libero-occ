"""Extract physically verified native references and transfer them with matched feedback."""

from hashlib import sha256

import numpy as np
from experiments.occ_basket_transfer import read
from experiments.occ_demo_value_env import (
    CAL,
    DONORS,
    LIMIT,
    OUT,
    TASKS,
    TEST,
    Geometry,
    edge,
    fast_scene,
    fingerprint,
    settle,
    write,
)
from scipy.spatial.transform import Rotation


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def archived(task, i):
    key = TASKS[task]
    old = edge.OUT / "episodes" / key / f"i{i}" / "native"
    if (old / "result.json").exists():
        r = read(old / "result.json")
        if r["success"]:
            with np.load(old / "actions.npz") as z:
                yield z["applied"], r["initial"], str(old)
    if i in (40, 41, 42, 43):
        name, e = edge.panel()[key, i]
        record, tape, provenance = edge.baseline(name, key, e)
        if record["success"]:
            yield tape, record["initial_state_sha256"], provenance + ":" + name
    local = OUT / task / "native" / f"i{i}"
    if (local / "result.json").exists() and read(local / "result.json")["stable"]:
        with np.load(local / "actions.npz") as z:
            yield z["actions"], read(local / "result.json")["initial"][0], str(local)


def extract(task, i, tape, initial, dest):
    with fast_scene(task, i) as s:
        g = Geometry(s)
        assert initial == fingerprint(s)[0]
        poses = []
        touch = []
        height = []
        context = g.context()
        for a in tape:
            if s.success():
                break
            poses.append(g.state())
            touch.append(g.held())
            height.append(float(g.sim.data.body_xpos[g.obj, 2]))
            s.env.step(a)
        if not s.success():
            return None
        checks = settle(s, g, len(poses), s.env.step)
        if len(checks) < 5 or not all(checks[-5:]):
            return None
    # Find a continuous two-finger hold which physically lifted the object.
    start = None
    productive = []
    for k, held in enumerate(touch):
        if held and start is None:
            start = k
        if start is not None and (not held or k == len(touch) - 1):
            end = k if not held else k + 1
            if end - start >= 4 and max(height[start:end]) - height[start] >= 0.012:
                productive.append((start, end))
            start = None
    if not productive:
        return None
    grip, release = productive[-1]
    objs, orots, hands, hrots = zip(*poses, strict=True)
    np.savez_compressed(
        dest,
        actions=tape[: len(poses)],
        obj=objs,
        obj_rot=orots,
        hand=hands,
        hand_rot=hrots,
        grip=grip,
        release=release,
        context=context,
    )
    return {
        "id": i,
        "sha": checksum(dest),
        "initial": initial,
        "steps": len(poses),
        "grip": grip,
        "release": release,
        "context": context.tolist(),
    }


def prepare(task):
    bank = OUT / task / "bank"
    bank.mkdir(parents=True, exist_ok=True)
    if (bank / "manifest.json").exists():
        return
    rows = []
    checked = []
    for i in DONORS:
        assert i not in CAL + TEST
        for actions, initial, src in archived(task, i):
            f = bank / f"i{i}.npz"
            row = extract(task, i, actions, initial, f)
            checked.append([i, src, bool(row)])
            if row:
                row["source"] = src
                rows.append(row)
                break
        if len(rows) == 4:
            break
    write(bank / "candidates_checked.json", checked)
    if len(rows) < 2:
        raise ValueError(f"{task}: found only {len(rows)} independent verified references")
    write(bank / "manifest.json", rows)
    print(task, [(r["id"], r["steps"]) for r in rows], flush=True)


def reference_commands(g, ref, initial_obj, initial_rot, start_index=0):
    """Apply the frozen pose-feedback controller, optionally starting at a witnessed phase."""
    obj, rot = initial_obj, initial_rot
    shift = obj - ref["obj"][0]
    rotation_change = Rotation.from_matrix(rot @ ref["obj_rot"][0].T).as_rotvec()
    grip = int(ref["grip"])
    release = max(grip + 1, int(ref["release"]))
    for k in range(start_index, len(ref["actions"])):
        command = ref["actions"][k]
        w = np.clip(k / max(1, grip - 48), 0, 1) * np.clip((release - k) / (release - grip), 0, 1)
        turn = Rotation.from_rotvec(w * rotation_change).as_matrix()
        target = ref["obj"][0] + turn @ (ref["hand"][k] - ref["obj"][0]) + w * shift
        o, R = g.receiver_frame()
        d = g.sim.data
        dp = o + R @ target - d.site_xpos[g.tcp]
        dr = Rotation.from_matrix(
            R @ turn @ ref["hand_rot"][k] @ d.site_xmat[g.tcp].reshape(3, 3).T
        ).as_rotvec()
        a = command.copy()
        a[:6] += np.clip(2 * np.r_[dp / 0.05, dr / 0.5], -1, 1)
        a = np.clip(a, -1, 1)
        yield a


def control(s, task, ref):
    g = Geometry(s)
    start = fingerprint(s)
    ctx = g.context().tolist()
    obj, rot, _, _ = g.state()
    actions = []
    first_touch = None
    first_lift = None
    first_height = g.sim.data.body_xpos[g.obj, 2]
    for k, a in enumerate(reference_commands(g, ref, obj, rot)):
        if s.success():
            break
        contact = g.held()
        if first_touch is None and contact:
            first_touch = k
        if first_lift is None and contact and g.sim.data.body_xpos[g.obj, 2] > first_height + 0.025:
            first_lift = k
        s.env.step(a)
        actions.append(a)
    # Give a released object a short time to settle into the official receiver.
    for _ in range(min(16, LIMIT - len(actions))):
        if s.success():
            break
        a = np.array([0.0, 0, 0, 0, 0, 0, -1])
        s.env.step(a)
        actions.append(a)
    n = len(actions)
    official = bool(s.success())
    end = fingerprint(s)
    checks = settle(s, g, n, s.env.step)
    return {
        "context": ctx,
        "initial": start,
        "end": end,
        "official": official,
        "stable": len(checks) >= 5 and all(checks[-5:]),
        "checks": checks,
        "steps": n,
        "contact": first_touch,
        "lift": first_lift,
    }, np.array(actions)


def evaluate(task, i, donor, section):
    folder = OUT / task / section / f"i{i}" / f"d{donor}"
    bank = OUT / task / "bank"
    f = bank / f"i{donor}.npz"
    row = next(x for x in read(bank / "manifest.json") if x["id"] == donor)
    assert checksum(f) == row["sha"] and row["id"] != i
    if (folder / "result.json").is_file():
        return read(folder / "result.json")
    with fast_scene(task, i) as s, np.load(f) as ref:
        r, a = control(s, task, ref)
    folder.mkdir(parents=True, exist_ok=True)
    r.update(task=task, layout=i, donor=donor, source_sha=row["sha"])
    np.savez_compressed(folder / "actions.npz", actions=a)
    write(folder / "result.json", r)
    return r


if __name__ == "__main__":
    import sys

    for t in sys.argv[1:]:
        prepare(t)
