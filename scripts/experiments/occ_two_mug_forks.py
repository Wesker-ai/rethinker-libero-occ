"""Shared LIBERO-Occ helpers from the occ_two_mug_forks experiments."""

import hashlib

import numpy as np

from scipy.spatial.transform import Rotation

from experiments.suite_expert_data import first_subjects, bilaterals, read, write

WHITE, YELLOW = "porcelain_mug_1", "white_yellow_mug_1"


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def bounds(sim, name):
    m, d = sim.model, sim.data
    ids = [
        g
        for g in range(m.ngeom)
        if (m.geom_id2name(g) or "").startswith(name + "_")
        and m.geom_type[g] == 6
        and (m.geom_contype[g] or m.geom_conaffinity[g])
    ]
    if not ids:
        raise ValueError("no collision boxes for " + name)
    extent = np.einsum("nij,nj->ni", abs(d.geom_xmat[ids].reshape(-1, 3, 3)), m.geom_size[ids])
    return (d.geom_xpos[ids] - extent).min(axis=0), (d.geom_xpos[ids] + extent).max(axis=0)


class Geometry:
    def __init__(self, env, bddl):
        self.env = env
        self.sim = env.sim
        model = self.sim.model
        self.site = model.site_name2id("gripper0_grip_site")
        self.body = {
            k: model.body_name2id(k + "_main") for k in (WHITE, YELLOW, "plate_1", "plate_2")
        }
        self.fingers, self.partners = first_subjects(bddl, self.sim)
        self.goals = {g[1]: g for g in env.env.parsed_problem["goal_state"]}
        assert {k: g[2] for k, g in self.goals.items()} == {WHITE: "plate_1", YELLOW: "plate_2"}

    def held(self, name):
        return name in bilaterals(self.sim, self.fingers, self.partners)

    def pos(self, name):
        return self.sim.data.body_xpos[self.body[name]].copy()

    def rotation(self):
        return self.sim.data.site_xmat[self.site].reshape(3, 3).copy()

    def goals_now(self):
        return [bool(self.env.env._eval_predicate(self.goals[k])) for k in (WHITE, YELLOW)]

    def action(self, delta, orientation, grip, speed=0.35):
        angle = Rotation.from_matrix(orientation @ self.rotation().T).as_rotvec()
        return np.r_[np.clip(delta / 0.05, -speed, speed), np.clip(angle / 0.5, -0.40, 0.40), grip]

    def place(self, mug, plate, side_clearance=False):
        hold_rot, start = self.rotation(), self.pos(mug)
        bottom = start[2] - bounds(self.sim, mug)[0][2]
        clearance = max(start[2], bounds(self.sim, plate)[1][2] + bottom + 0.075)
        stages = [("raise", 42), ("across", 85), ("lower", 55)]
        if side_clearance:
            cabinet_low, _ = bounds(self.sim, "wooden_cabinet_1")
            tcp_offset = self.sim.data.site_xpos[self.site][0] - start[0]
            corridor_x = min(start[0], cabinet_low[0] - 0.12 - tcp_offset)
            stages = [
                ("back_clear", 54),
                ("raise", 40),
                ("along_clear", 80),
                ("across", 55),
                ("lower", 55),
            ]
        for stage, limit in stages:
            for _ in range(limit):
                if not self.held(mug):
                    return
                lo, hi = bounds(self.sim, plate)
                xy = start[:2] if stage == "raise" else (lo[:2] + hi[:2]) / 2
                if side_clearance:
                    if stage in ("back_clear", "raise"):
                        xy = np.array([corridor_x, start[1]])
                    if stage == "along_clear":
                        xy = np.array([corridor_x, (lo[1] + hi[1]) / 2])
                z = hi[2] + bottom + 0.003 if stage == "lower" else clearance
                if stage == "back_clear":
                    z = start[2]
                delta = np.r_[xy, z] - self.pos(mug)
                if np.linalg.norm(delta) < 0.005:
                    break
                yield self.action(delta, hold_rot, 1.0), mug + "_" + stage
        if side_clearance:
            lo, hi = bounds(self.sim, plate)
            if np.linalg.norm(self.pos(mug)[:2] - (lo[:2] + hi[:2]) / 2) > 0.018:
                return
        for _ in range(16):
            yield np.array([0, 0, 0, 0, 0, 0, -1.0]), mug + "_release"
        for _ in range(12):
            yield np.array([0, 0, 0.22, 0, 0, 0, -1.0]), mug + "_withdraw"

    def grip(self, mug, reference):
        body = self.body[mug]
        start_z = self.pos(mug)[2]
        # Freeze the achieved wrist pose at alignment, before contact can move the mug.
        anchor = frozen_rot = None
        for stage, limit in [("above", 55), ("align", 35), ("close", 12), ("lift", 50)]:
            for _ in range(limit):
                tcp = self.sim.data.site_xpos[self.site].copy()
                rot = self.sim.data.body_xmat[body].reshape(3, 3)
                goal_rot = rot @ reference["rotation"]
                target = self.pos(mug) + rot @ reference["offset"]
                if stage == "above":
                    target[2] += 0.095
                if stage in ("close", "lift"):
                    if anchor is None or frozen_rot is None:
                        raise RuntimeError("Closing requires a completed alignment")
                    target, goal_rot = anchor.copy(), frozen_rot
                    if stage == "lift":
                        target[2] += 0.105
                        if self.held(mug) and self.pos(mug)[2] >= start_z + 0.055:
                            return
                delta = target - tcp
                if stage in ("above", "align") and np.linalg.norm(delta) < 0.005:
                    break
                yield (
                    self.action(delta, goal_rot, 1.0 if stage in ("close", "lift") else -1.0),
                    mug + "_" + stage,
                )
            if stage == "align":
                anchor = self.sim.data.site_xpos[self.site].copy()
                frozen_rot = self.rotation()
