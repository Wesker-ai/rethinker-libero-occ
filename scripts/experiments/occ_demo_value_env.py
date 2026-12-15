"""Physical rollout and shared observations for same-task demonstration retrieval."""

import argparse
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from experiments.occ_basket_transfer import edge, fingerprint, get_policy, write
from experiments.suite_expert_data import bilaterals, first_subjects
from libero.libero.envs import OffScreenRenderEnv

from robot.libero_env import _load_numeric_init_states

OUT = edge.OUT.parent / "occ_demo_value_20261130"
TASKS = {
    "wine": "occ_libero_goal_09",
    "cheese": "occ_libero_goal_06",
    "microwave": "occ_libero_10_09",
}
DONORS = (
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    0,
    1,
    2,
    3,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    35,
)
CAL = (4, 5, 6, 7, 8, 9)
TEST = tuple(range(20, 28))
LIMIT = 600


def entry(task, i):
    return dict(
        edge.archive()["tasks"][TASKS[task]],
        init_state_idx=i,
        environment_seed=i,
        case_seed=(11530 if task == "microwave" else 15630) + i,
    )


@contextmanager
def fast_scene(task, i):
    with fast_entry(entry(task, i)) as s:
        yield s


@contextmanager
def fast_entry(e):
    i = e["init_state_idx"]
    assets = Path(os.environ["LIBERO_OCC_ROOT"])
    bddl = assets / "bddl_files" / e["suite"] / (e["task_name"] + ".bddl")
    init = assets / "init_files" / e["suite"] / (e["task_name"] + ".pruned_init")
    edge.q.seed_case(e["case_seed"], "cpu")
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl),
        has_renderer=False,
        use_camera_obs=False,
        has_offscreen_renderer=True,
        control_freq=20,
        horizon=700,
    )
    try:
        env.seed(e["environment_seed"])
        env.reset()
        env.set_init_state(_load_numeric_init_states(init)[i])
        for _ in range(10):
            env.step([0, 0, 0, 0, 0, 0, -1])
        yield SimpleNamespace(
            env=env, success=env.check_success, assets={"bddl": {"path": str(bddl)}}
        )
    finally:
        env.close()


class Geometry:
    def __init__(self, s):
        self.s = s
        self.sim = s.env.sim
        m = self.sim.model
        goal = s.env.env.parsed_problem["goal_state"][0]
        _, self.name, receiver = goal
        self.obj = m.body_name2id(self.name + "_main")
        self.site = receiver in m.site_names
        self.receiver = (
            m.site_name2id(receiver) if self.site else m.body_name2id(receiver + "_main")
        )
        self.tcp = m.site_name2id("gripper0_grip_site")
        self.fingers, self.partners = first_subjects(Path(s.assets["bddl"]["path"]), self.sim)

    def receiver_frame(self):
        d = self.sim.data
        j = self.receiver
        return (
            (d.site_xpos[j], d.site_xmat[j].reshape(3, 3))
            if self.site
            else (d.body_xpos[j], d.body_xmat[j].reshape(3, 3))
        )

    def state(self):
        d = self.sim.data
        o, R = self.receiver_frame()
        return (
            R.T @ (d.body_xpos[self.obj] - o),
            R.T @ d.body_xmat[self.obj].reshape(3, 3),
            R.T @ (d.site_xpos[self.tcp] - o),
            R.T @ d.site_xmat[self.tcp].reshape(3, 3),
        )

    def context(self):
        obj, _, wrist, _ = self.state()
        return np.r_[obj, wrist - obj]

    def held(self):
        return self.name in bilaterals(self.sim, self.fingers, self.partners)


def settle(s, geo, steps, step):
    checks = []
    if s.success():
        for _ in range(min(10, LIMIT - steps)):
            step([0, 0, 0, 0, 0, 0, -1])
            checks.append(bool(s.success()) and not geo.held())
    return checks


def native(task, i):
    dest = OUT / task / "native" / f"i{i}"
    if (dest / "result.json").exists():
        return
    dest.mkdir(exist_ok=True, parents=True)
    e = entry(task, i)
    with edge.scene(e) as (s, c):
        geom = Geometry(s)
        initial = fingerprint(s)
        policy = get_policy()
        policy.reset()
        edge.q.seed_case(e["case_seed"], "cuda:0")
        actions = []
        while not s.success() and len(actions) < LIMIT:
            obs = edge.q.encode_observation(s.observe(), e["instruction"], c)[0]
            a, _ = policy.select_action(obs)
            sent, gate = edge.q.action_gate(np.clip(a, -1, 1), c, s.action_spec)
            assert gate["allowed"]
            actions.append(sent.copy())
            s.step(sent, "native")
        official = bool(s.success())
        end = fingerprint(s)
        checks = settle(s, geom, len(actions), lambda a: s.step(a, "stability"))
        np.savez_compressed(dest / "actions.npz", actions=actions)
        write(
            dest / "result.json",
            {
                "layout": i,
                "initial": initial,
                "end": end,
                "official": official,
                "checks": checks,
                "stable": len(checks) >= 5 and all(checks[-5:]),
                "steps": len(actions),
                "policy_seed": e["case_seed"],
            },
        )
        print(task, i, official, len(actions), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("layouts")
    args = p.parse_args()
    for layout in map(int, args.layouts.split(",")):
        native(args.task, layout)
