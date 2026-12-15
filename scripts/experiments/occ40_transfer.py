"""Transfer autonomous same-task controls across disjoint placements using task frames."""

import argparse
import json
from pathlib import Path

import numpy as np
from experiments.occ40_threshold import (
    LIMIT,
    OPEN,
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
from scipy.spatial.transform import Rotation

ROOT = edge.OUT.parent
SPECIAL = {"10_01": "01", "10_07": "07", "spatial_05": "sp05"}


def short(key):
    return key.removeprefix("occ_libero_")


def source_cases(key):
    task = short(key)
    for spec in sorted(
        edge.archive()["sources"].values(),
        key=lambda s: (s["entry"]["init_state_idx"], s["entry"]["case_seed"]),
    ):
        e = spec["entry"]
        if spec["key"] != key or spec["kind"] != "native" or e["init_state_idx"] in PANEL:
            continue
        path = Path(spec["folder"]) / "control_steps.jsonl"
        if path.exists():
            from hashlib import sha256

            assert sha256(path.read_bytes()).hexdigest() == spec["controls_sha"]
            tape = [
                r["action"]
                for r in map(json.loads, path.read_text().splitlines())
                if r["phase"] != "native_dummy"
            ]
            yield e, np.asarray(tape), str(path)
    folders = []
    if task in SPECIAL:
        folders += sorted((ROOT / "occ_basket_transfer_20261130" / SPECIAL[task]).glob("i*/hms"))
    if task in ("goal_06", "goal_09"):
        label = "wine" if task == "goal_09" else "cheese"
        folders += sorted((ROOT / "occ_demo_value_20261130" / label / "native").glob("i*"))
    if task == "10_09":
        folders += sorted((ROOT / "occ_wrist_microwave_20261130").glob("i*/native"))
        folders += sorted(
            (ROOT / "occ_microwave_grasp_choices_20261130" / "fresh_controls").glob("i*/native")
        )
    for d in folders:
        i = int(d.parent.name[1:] if d.name in ("native", "hms") else d.name[1:])
        if i in PANEL or not (d / "result.json").exists() or not (d / "actions.npz").exists():
            continue
        r = read(d / "result.json")
        if not r.get("stable", r.get("official", False)):
            continue
        e = dict(
            entry(key, i),
            case_seed=r.get("seed", r.get("policy_seed", entry(key, i)["case_seed"])),
        )
        with np.load(d / "actions.npz") as z:
            yield e, z["actions"], str(d)


def anchors(s):
    m, d = s.env.sim.model, s.env.sim.data
    names = sorted(
        {v for g in s.env.env.parsed_problem["goal_state"] for v in g[1:]}
        | set(s.env.env.parsed_problem["obj_of_interest"])
    )
    refs = []
    for name in names:
        if name in m.site_names:
            b = m.site_name2id(name)
            refs.append((d.site_xpos[b], d.site_xmat[b]))
        elif name + "_main" in m.body_names:
            b = m.body_name2id(name + "_main")
            refs.append((d.body_xpos[b], d.body_xmat[b]))
    p = np.stack([r[0].copy() for r in refs])
    rot = np.stack([r[1].reshape(3, 3).copy() for r in refs])
    return p, rot


def bank(key):
    folder = OUT / "bank" / key
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "index.json").exists():
        return
    rows = []
    attempts = []
    for e, tape, source in source_cases(key):
        i = e["init_state_idx"]
        assert i not in PANEL
        if any(r["i"] == i for r in rows):
            continue
        with fast_entry(e) as s:
            sim = s.env.sim
            tcp = sim.model.site_name2id("gripper0_grip_site")
            start = fingerprint(s)
            pos, rot = anchors(s)
            hand = []
            handrot = []
            for a in tape[:LIMIT]:
                if s.success():
                    break
                hand.append(sim.data.site_xpos[tcp].copy())
                handrot.append(sim.data.site_xmat[tcp].reshape(3, 3).copy())
                s.env.step(a)
            checks = settle(s, len(hand))
        attempts.append([i, source, stable(checks)])
        if stable(checks):
            path = folder / f"i{i}.npz"
            np.savez_compressed(
                path,
                actions=tape[: len(hand)],
                pos=pos,
                rot=rot,
                hand=hand,
                handrot=handrot,
            )
            rows.append({"i": i, "source": source, "initial": start[0], "steps": len(hand)})
        if len(rows) >= 10:
            break
    write(folder / "index.json", {"rows": rows, "attempts": attempts})
    print(key, "bank", len(rows), flush=True)


def warp(s, ref, mode, *, start_index=0, task_frame=None):
    sim = s.env.sim
    tcp = sim.model.site_name2id("gripper0_grip_site")
    p, R = task_frame if task_frame is not None else anchors(s)
    yaw = Rotation.from_matrix(R @ ref["rot"].transpose(0, 2, 1)).as_rotvec()
    # Positions not involved in yaw-sensitive tasks are covered by the translation-only alternative.
    yaws = np.zeros_like(yaw)
    if mode == "turn":
        yaws[:, 2] = yaw[:, 2]
    rotations = Rotation.from_rotvec(yaws).as_matrix()
    hands = ref["hand"]
    orient = ref["handrot"]
    source = ref["pos"]
    # 示范中手腕越靠近某个参考点，该点在新场景中的位姿变化对这一步的影响就越大。
    distance = np.linalg.norm(hands[:, None, :] - source, axis=-1)
    weights = np.exp(-(distance - distance.min(axis=1, keepdims=True)) / 0.045)
    weights /= weights.sum(axis=1, keepdims=True)
    start = np.minimum(1, np.arange(len(hands)) / 18)[:, None]
    mapped = np.einsum("nij,tnj->tni", rotations, hands[:, None] - source) + p
    target = hands + start * (weights[:, :, None] * (mapped - hands[:, None])).sum(axis=1)
    ot = Rotation.from_rotvec(start * (weights @ yaws)).as_matrix() @ orient
    for k in range(start_index, len(ref["actions"])):
        a = ref["actions"][k]
        if mode == "raw":
            yield a
            continue
        # 只对六维腕姿做闭环纠偏，第七维沿用示范的开合时序。
        poserr = target[k] - sim.data.site_xpos[tcp]
        angerr = Rotation.from_matrix(ot[k] @ sim.data.site_xmat[tcp].reshape(3, 3).T).as_rotvec()
        action = a.copy()
        action[:6] += np.clip(2 * np.r_[poserr / 0.05, angerr / 0.5], -1, 1)
        yield np.clip(action, -1, 1)
    for _ in range(16):
        yield OPEN


def deficit():
    return [
        k
        for k in sorted(edge.archive()["tasks"])
        if sum(read(OUT / "native" / k / f"i{i}.json")["stable"] for i in PANEL) < 6
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=9)
    a = p.parse_args()
    parallel(bank, deficit(), a.jobs)
