"""Run frozen real-physics control policies and audit the two official predicates after release."""

import argparse
import json
import os
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from experiments.occ_microwave_contact_policy import ContactPolicy, PolicySpec
from experiments.occ_microwave_repair import milestones
from experiments.occ_microwave_stages import KEY, Measure, edge, fingerprint, write
from experiments.occ_wrist_microwave_panel import OUT as HIST
from libero.libero.envs import OffScreenRenderEnv

from robot.libero_env import _load_numeric_init_states

OUT = HIST.parent / "occ_microwave_contact_policy_20261130"


@contextmanager
def scene(i):
    e = edge.archive()["tasks"][KEY]
    assets = Path(os.environ["LIBERO_OCC_ROOT"])
    bddl = assets / "bddl_files" / e["suite"] / (e["task_name"] + ".bddl")
    init = assets / "init_files" / e["suite"] / (e["task_name"] + ".pruned_init")
    edge.q.seed_case(11530 + i, "cpu")
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl),
        has_renderer=False,
        use_camera_obs=False,
        has_offscreen_renderer=True,
        control_freq=20,
        horizon=700,
    )
    try:
        env.seed(i)
        env.reset()
        env.set_init_state(_load_numeric_init_states(init)[i])
        for _ in range(10):
            env.step([0, 0, 0, 0, 0, 0, -1])
        yield SimpleNamespace(
            env=env, success=env.check_success, assets={"bddl": {"path": str(bddl)}}
        )
    finally:
        env.close()


def evaluate(s, spec):
    m = Measure(s)
    p = ContactPolicy(m, spec)
    initial = fingerprint(s)
    actions = []
    rows = []
    events = []
    program = p.program()
    for t in range(600):
        if s.success():
            break
        item = next(program, None)
        if item is None:
            break
        a, tag = item
        sent = np.asarray(np.clip(a, -1, 1), dtype=np.float64)
        assert sent.shape == (7,) and np.isfinite(sent).all()
        label = f"{p.kind}/{tag}"
        if not events or events[-1][1] != label:
            events.append((t, label))
        rows.append(dict(m.read(), command=label))
        actions.append(sent.copy())
        s.env.step(sent)
    final = m.read()
    rows.append(final)
    official = bool(s.success())
    end = fingerprint(s)
    post = []
    if official:
        for _ in range(min(10, 600 - len(actions))):
            s.env.step([0, 0, 0, 0, 0, 0, -1])
            post.append(bool(s.success()) and not m.read()["held"])
    rec = {
        "spec": asdict(spec),
        "steps": len(actions),
        "official": official,
        "stable": len(post) >= 5 and all(post[-5:]),
        "open_check": post,
        "initial": initial,
        "end_hash": end,
        "milestones": milestones(rows),
        "events": events,
    }
    return rec, np.array(actions)


def run(row):
    i, spec, name, section = row
    dest = OUT / section / name / f"i{i}"
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "result.json").exists():
        return
    with scene(i) as s:
        old = HIST / f"i{i}" / "native" / "states.json"
        if old.exists():
            assert fingerprint(s) == json.loads(old.read_text())[0]
        rec, actions = evaluate(s, spec)
        rec["layout"] = i
        np.savez_compressed(dest / "actions.npz", actions=actions)
        write(dest / "result.json", rec)
        print(name, i, rec["official"], len(actions), rec["stable"], flush=True)


SPECS = {
    "base": PolicySpec(),
    "static": PolicySpec(pickup="static"),
    "handle40": PolicySpec(pickup="handle"),
    "handle20": PolicySpec(pickup="handle", approach_pitch=20),
    "ref80": PolicySpec(transfer="deep", tilt=80),
    "ref94": PolicySpec(transfer="deep", tilt=94),
    "rim80": PolicySpec(pickup="rim", transfer="deep", tilt=80),
    "rim50": PolicySpec(pickup="rim", transfer="deep", tilt=50),
}

for _prefix, _pickup in [("r", "rim"), ("d", "reference")]:
    for _n, (_z, _depth, _pitch) in enumerate(
        [
            (-0.025, -0.015, 15),
            (-0.045, -0.005, 15),
            (-0.015, 0.02, 0),
            (-0.045, 0.015, 30),
            (-0.005, 0.008, 25),
        ]
    ):
        SPECS[_prefix + "seat" + str(_n)] = PolicySpec(
            pickup=_pickup,
            transfer="deep",
            tilt=80,
            push_z=_z,
            push_y=_depth,
            push_pitch=_pitch,
        )

for _pitch in (5, 25, 45, 65):
    for _yaw in (0, 35, -35):
        for _mode in ("demo", "servo"):
            SPECS[f"b{_pitch}_{_yaw}_{_mode}"] = PolicySpec(
                pickup="bridge", approach_pitch=_pitch, handle_yaw=_yaw, transfer=_mode
            )

for _pitch in (35, 52, 68):
    for _yaw in (-45, 0, 45, 135, 180, 225):
        SPECS[f"a{_pitch}_{_yaw}"] = PolicySpec(
            pickup="angle", approach_pitch=_pitch, handle_yaw=_yaw, grasp_height=0.033
        )
for _x in (-0.09, -0.045, 0.0):
    for _y in (-0.22, -0.26, -0.31):
        SPECS[f"s{round(_x * 1000)}_{round(_y * 1000)}"] = PolicySpec(
            pickup="stage", lateral=_x, depth=_y
        )

for _source in (0, 21, 25, 39):
    for _gain in (0.0, 0.5, 1.0, 2.0):
        SPECS[f"l{_source}_{_gain}"] = PolicySpec(pickup="library", source=_source, gain=_gain)

for _tilt in (65, 85, 105, 125):
    for _height in (-0.048, -0.031, -0.013):
        for _depth in (0.012, 0.04):
            SPECS[f"c{_tilt}_{round(-1000 * _height)}_{round(1000 * _depth)}"] = PolicySpec(
                pickup="rim",
                transfer="continuous",
                tilt=_tilt,
                height=_height,
                depth=_depth,
            )

for _tilt in (8, 30, 55, 80, 100):
    for _yaw in (-90, -130, -45, 90):
        SPECS[f"y{_tilt}_{_yaw}"] = PolicySpec(
            pickup="rim",
            transfer="continuous",
            tilt=_tilt,
            height=-0.047,
            depth=0.015,
            handle_yaw=_yaw,
        )

if __name__ == "__main__":
    from multiprocessing import get_context

    parser = argparse.ArgumentParser()
    parser.add_argument("section")
    parser.add_argument("names")
    parser.add_argument("cases")
    parser.add_argument("-j", type=int, default=6)
    a = parser.parse_args()
    jobs = [
        (i, SPECS[k], k, a.section)
        for k in a.names.split(",")
        for i in map(int, a.cases.split(","))
    ]
    with get_context("spawn").Pool(a.j) as pool:
        list(pool.imap_unordered(run, jobs))
