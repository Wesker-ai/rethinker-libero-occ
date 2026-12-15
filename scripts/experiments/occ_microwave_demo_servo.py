"""Shared LIBERO-Occ helpers from the occ_microwave_demo_servo experiments."""

import numpy as np

from scipy.spatial.transform import Rotation

from experiments.occ_wrist_microwave_solver import Solver

from experiments.occ_wrist_microwave_panel import PREVIOUS


class DemoServo(Solver):
    def __init__(self, m):
        super().__init__(m)
        self.tape = np.load(PREVIOUS / "i39/native/actions.npz")["actions"]
        self.residuals = []
        self.resume = 132
        self.side_count = 0

    def correction(self, k, target, rotation):
        m = self.m
        d = m.sim.data
        err = target - d.site_xpos[m.tcp]
        angle = Rotation.from_matrix(rotation @ d.site_xmat[m.tcp].reshape(3, 3).T).as_rotvec()
        delta = np.clip(np.r_[err / 0.052, angle / 0.60], -0.55, 0.55)
        if np.linalg.norm(err) < 0.0008:
            delta[:3] = 0
        if np.linalg.norm(angle) < 0.008:
            delta[3:] = 0
        act = self.tape[k].copy()
        act[:6] = np.clip(act[:6] + delta, -1, 1)
        self.residuals.append(
            dict(ref=int(k), change=float(np.linalg.norm(act[:6] - self.tape[k, :6])))
        )
        return act

    def grasp(self, side, at_start):
        m = self.m
        d = m.sim.data
        if side:
            self.side_count += 1
            yield from super().grasp(True, at_start)
            self.resume = 133
            return
        origin = d.body_xpos[m.cup].copy()
        oven = d.site_xmat[m.heating].reshape(3, 3)
        site = d.site_xpos[m.heating]
        c0 = d.body_xmat[m.cup].reshape(3, 3).copy()
        if at_start:
            k0 = 0
        else:
            hand = c0.T @ (d.site_xpos[m.tcp] - origin)
            k0 = min(range(65, 111), key=lambda k: np.linalg.norm(hand - self.ref[k]["offset"]))
            for _ in range(32):
                aim = d.body_xpos[m.cup] + c0 @ self.ref[k0]["offset"]
                if np.linalg.norm(aim - d.site_xpos[m.tcp]) < 0.012:
                    break
                yield self.pose(aim, c0 @ self.ref[k0]["cup_rot"], -1), "match_approach"
        # Preserve convergence in free space. Anchor the final few cm to the current mug;
        # freeze the cup-relative anchor at closure so a moving target cannot drag the grasp.
        closed_origin = None
        shift = None
        for k in range(k0, 141):
            r = self.ref[k]
            C = d.body_xmat[m.cup].reshape(3, 3)
            cup = d.body_xpos[m.cup]
            weight = min(1.0, k / 55.0) if at_start else 1.0
            if k < 115:
                target = (1 - weight) * (site + oven @ r["hand"]) + weight * (cup + C @ r["offset"])
                rot = C @ r["cup_rot"]
            else:
                if closed_origin is None:
                    closed_origin = cup.copy()
                    shift = closed_origin - (site + oven @ self.ref[k]["cup"])
                target = site + oven @ r["hand"] + shift
                rot = oven @ r["oven_rot"]
            if k >= 120 and m.read()["held"] and cup[2] - origin[2] >= 0.032:
                self.resume = k
                return
            yield self.correction(k, target, rot), "reference_grasp"

    def deliver(self):
        m = self.m
        d = m.sim.data
        origin = d.site_xpos[m.heating]
        R = d.site_xmat[m.heating].reshape(3, 3)
        k0 = max(120, min(self.resume, 140))
        shift = np.array(m.read()["cup"]) - self.ref[k0]["cup"]
        for k in range(k0, 205):
            r = self.ref[k]
            st = m.read()
            if k < 157 and not st["held"] and not st["goals"][0]:
                return
            delta = shift * max(0, (157 - k) / (157 - k0))
            aim = origin + R @ (r["hand"] + delta)
            rot = R @ r["oven_rot"]
            if st["held"] and k < 158:
                # Align cube-to-wrist discrepancy with the actual held transform.
                aim += R @ np.clip(np.array(r["cup"]) + delta - st["cup"], -0.035, 0.035) * 0.48
            if k >= 158 and not st["goals"][0] and st["held"]:
                yield from super().deliver()
                return
            yield self.correction(k, aim, rot), "reference_insert_exit"
        if m.read()["held"]:
            yield from super().deliver()

    def shut(self):
        m = self.m
        d = m.sim.data
        origin = d.site_xpos[m.heating]
        R = d.site_xmat[m.heating].reshape(3, 3)
        for k in range(205, len(self.tape)):
            r = self.ref[k]
            if not m.read()["goals"][0] or m.s.success():
                return
            yield self.correction(k, origin + R @ r["hand"], R @ r["oven_rot"]), "reference_door"
        if m.read()["goals"][0] and not m.s.success():
            yield from super().shut()
