"""Shared LIBERO-Occ helpers from the occ_microwave_stages experiments."""

from pathlib import Path

from experiments.occ_basket_transfer import edge, fingerprint, read, write, get_policy, LIMIT

from experiments.suite_expert_data import first_subjects, bilaterals

KEY = "occ_libero_10_09"

MUG = "white_yellow_mug_1"

OVEN = "microwave_1"

OUT = edge.OUT.parent / "occ_microwave_stages_20261130"

DEV = range(36, 40)

TEST = range(20, 28)


def entry(i):
    if i in DEV:
        return edge.panel()[KEY, i][1]
    assert i in TEST
    return dict(
        edge.archive()["tasks"][KEY], init_state_idx=i, environment_seed=i, case_seed=9130 + i
    )


class Measure:
    def __init__(self, s):
        sim = s.env.sim
        self.sim = sim
        self.m = sim.model
        self.s = s
        self.fingers, self.partners = first_subjects(Path(s.assets["bddl"]["path"]), sim)
        self.heating = self.m.site_name2id(OVEN + "_heating_region")
        self.door = self.m.body_name2id(OVEN + "_microdoorroot")
        self.hinge = self.m.jnt_qposadr[self.m.body_jntadr[self.door]]
        self.tcp = self.m.site_name2id("gripper0_grip_site")
        self.cup = self.m.body_name2id(MUG + "_main")
        self.goals = s.env.env.parsed_problem["goal_state"]
        assert self.goals == [["in", MUG, OVEN + "_heating_region"], ["close", OVEN]]

    def read(self):
        d = self.sim.data
        origin = d.site_xpos[self.heating]
        R = d.site_xmat[self.heating].reshape(3, 3)
        cup = R.T @ (d.body_xpos[self.cup] - origin)
        hand = R.T @ (d.site_xpos[self.tcp] - origin)
        angle = float(d.qpos[self.hinge])
        held = MUG in bilaterals(self.sim, self.fingers, self.partners)
        goals = [bool(self.s.env.env._eval_predicate(g)) for g in self.goals]
        return dict(
            cup=cup.tolist(),
            hand=hand.tolist(),
            angle=angle,
            held=held,
            goals=goals,
            through=bool(cup[1] >= -0.098 and abs(cup[0] + 0.04) < 0.104 and abs(cup[2]) < 0.084),
        )

    def observation(self, c):
        return edge.q.encode_observation(
            self.s.observe(), entry(self.s.entry["init_state_idx"])["instruction"], c
        )[0]
