"""Shared LIBERO-Occ helpers from the occ_wrist_microwave_solver experiments."""

import numpy as np

from scipy.spatial.transform import Rotation

from experiments.occ_microwave_repair import Controller

from experiments.occ_wrist_microwave_panel import PREVIOUS, read


class Solver(Controller):
    def __init__(self, m):
        self.m = m
        self.ref = read(PREVIOUS / "native39_reference.json")
        self.attempts = 0
        self.caddy = {
            j for j in range(m.m.ngeom) if (m.m.geom_id2name(j) or "").startswith("desk_caddy_1_")
        }
        self.gripper = {
            j for j in range(m.m.ngeom) if (m.m.geom_id2name(j) or "").startswith("gripper")
        }
        self.wall = m.m.geom_name2id("desk_caddy_1_g4")
        self.caddy_hits = 0

    def contacts(self):
        d = self.m.sim.data
        for c in d.contact[: d.ncon]:
            if (c.geom1 in self.gripper and c.geom2 in self.caddy) or (
                c.geom2 in self.gripper and c.geom1 in self.caddy
            ):
                return True
        return False

    def grasp_transform(self, side):
        m = self.m
        d = m.sim.data
        r = self.ref[115]
        C = d.body_xmat[m.cup].reshape(3, 3)
        offset = C @ r["offset"]
        orient = C @ r["cup_rot"]
        center = d.body_xpos[m.cup].copy()
        wall = d.geom_xpos[self.wall]
        away = center - wall
        away[2] = 0
        away /= max(np.linalg.norm(away), 1e-5)
        if not side:
            return offset, orient, away
        # Project the palm and both finger pads on the axis away from the divider.
        # The offset remains tied to the local handle; swivel the wrist around its working point.
        best = None
        for angle in (-85, -60, -35, 35, 60, 85):
            yaw = Rotation.from_euler("z", angle, degrees=True).as_matrix()
            rot = yaw @ orient
            aim = center + offset
            pads = [aim - 0.095 * rot[:, 2] + sgn * 0.032 * rot[:, 0] for sgn in (-1, 1)]
            score = min((p - wall) @ away for p in pads) - 0.0001 * abs(angle)
            if best is None or score > best[0]:
                best = (score, rot)
        return offset, best[1], away

    def grasp(self, side, at_start):
        m = self.m
        d = m.sim.data
        offset, rot, away = self.grasp_transform(side)
        if not side:
            # Match the prior teacher in the early handoff comparison.
            if at_start:
                for _ in range(65):
                    aim = d.body_xpos[m.cup] + offset + [0, 0, 0.095]
                    if np.linalg.norm(aim - d.site_xpos[m.tcp]) < 0.018:
                        break
                    yield self.pose(aim, rot, -1), "approach_entry"
            yield from self.acquire()
            return
        # Retract before rotating; descend outside the divider and slide inward only at grasp height.
        start = d.body_xpos[m.cup].copy()
        anchor = None
        self.attempts += 1
        for label, shift, z, limit in [
            ("clear", 0.09, 0.098, 40),
            ("side_pregrasp", 0.07, 0.012, 42),
            ("slide", 0, 0, 45),
        ]:
            for _ in range(limit):
                aim = d.body_xpos[m.cup] + offset + shift * away + np.array([0, 0, z])
                if np.linalg.norm(aim - d.site_xpos[m.tcp]) < 0.005:
                    break
                yield self.pose(aim, rot, -1, 0.48), label
        aim = d.body_xpos[m.cup] + offset
        if np.linalg.norm(aim - d.site_xpos[m.tcp]) > 0.024:
            return
        anchor = d.site_xpos[m.tcp].copy()
        for _ in range(14):
            yield self.pose(anchor, rot, 1), "side_squeeze"
        for _ in range(34):
            if m.read()["held"] and d.body_xpos[m.cup, 2] - start[2] > 0.035:
                return
            yield self.pose(anchor + away * 0.015 + [0, 0, 0.061], rot, 1), "side_lift"

    def deliver(self):
        # Move the cup center along the successful inserted-cup corridor. The tool may
        # start with a different cup-to-hand transform, so servo on the cup itself.
        m = self.m
        d = m.sim.data
        rot = d.site_xmat[m.tcp].reshape(3, 3).copy()
        axis = d.site_xmat[m.heating].reshape(3, 3)
        start = np.array(m.read()["cup"])
        for xyz, limit in [
            (np.r_[start[:2], -0.031], 30),
            ([-0.04, -0.15, -0.039], 65),
            ([-0.04, -0.042, -0.047], 65),
            ([-0.04, -0.042, -0.060], 25),
        ]:
            for _ in range(limit):
                st = m.read()
                if not st["held"]:
                    return
                delta = axis @ (xyz - np.array(st["cup"]))
                if np.linalg.norm(delta) < 0.007:
                    break
                yield self.pose(d.site_xpos[m.tcp] + delta, rot, 1, 0.47), "mug_to_doorway"
        if m.read()["goals"][0]:
            for _ in range(12):
                yield np.r_[np.zeros(6), -1], "release"
            for _ in range(28):
                yield np.r_[axis @ np.array([0.0, -0.30, 0.0]), np.zeros(3), -1.0], "withdraw"

    def shut(self):
        # Align the contact portion of the successful sweep with the actual hinge angle.
        m = self.m
        d = m.sim.data
        axis = d.site_xmat[m.heating].reshape(3, 3)
        o = d.site_xpos[m.heating]
        hinge = d.body_xpos[m.door].copy()
        initial = float(d.qpos[m.hinge])
        for k in range(205, 269, 2):
            r = self.ref[k]
            aim = o + axis @ r["hand"]
            rot = axis @ r["oven_rot"]
            blend = np.clip((k - 214) / 25.0, 0.0, 1.0) * np.clip((268 - k) / 13.0, 0.0, 1.0)
            yaw = Rotation.from_rotvec(
                axis[:, 2] * (initial - self.ref[205]["angle"]) * blend
            ).as_matrix()
            aim = hinge + yaw @ (aim - hinge)
            rot = yaw @ rot
            for _ in range(45 if k == 205 else 4):
                if not m.read()["goals"][0] or m.s.success():
                    return
                if np.linalg.norm(aim - d.site_xpos[m.tcp]) < 0.005:
                    break
                yield self.pose(aim, rot, r["grip"], 0.47), "hinge_sweep"
