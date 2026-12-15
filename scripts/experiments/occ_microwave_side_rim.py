"""Shared LIBERO-Occ helpers from the occ_microwave_side_rim experiments."""

import numpy as np

from experiments.occ_microwave_demo_servo import DemoServo

from experiments.occ_wrist_microwave_solver import Solver


class RimSolver(DemoServo):
    def __init__(self, m, hybrid):
        super().__init__(m)
        self.hybrid = hybrid
        self.last_grasp = None

    def grasp(self, side, at_start):
        self.last_grasp = "side" if side else "approach"
        if not side:
            if self.hybrid:
                yield from Solver.grasp(self, False, at_start)
            else:
                yield from super().grasp(False, at_start)
            return
        m = self.m
        d = m.sim.data
        body = m.m.body_name2id("white_yellow_mug_1_main")
        # This asset's upper shell consists of 19 thin wall boxes; locate their centers
        # and axes in the live scene instead of storing world positions for an initial state.
        walls = [m.m.geom_name2id("white_yellow_mug_1_g" + str(k)) for k in range(4, 23)]
        center = d.geom_xpos[walls].mean(axis=0)
        away = center - d.geom_xpos[self.wall]
        away[2] = 0
        away /= max(1e-8, np.linalg.norm(away))
        angle = np.radians((0, -48, 48, -78, 78)[self.side_count % 5])
        self.side_count += 1
        radial = np.array(
            [
                away[0] * np.cos(angle) - away[1] * np.sin(angle),
                away[0] * np.sin(angle) + away[1] * np.cos(angle),
                0,
            ]
        )
        g = max(walls, key=lambda j: np.dot(d.geom_xpos[j] - center, radial))
        up = d.body_xmat[body].reshape(3, 3)[:, 2].copy()
        if up[2] < 0:
            up = -up
        z = -up
        axis = d.geom_xpos[g] - center
        axis -= up * (axis @ up)
        axis /= max(1e-8, np.linalg.norm(axis))
        if axis @ d.site_xmat[m.tcp].reshape(3, 3)[:, 0] < 0:
            axis = -axis
        rot = np.column_stack([axis, np.cross(z, axis), z])
        start = d.body_xpos[body].copy()
        for label, offset, height, limit in [
            ("back_out", 0.07, 0.115, 48),
            ("rim_above", 0, 0.10, 46),
            ("rim_descend", 0, 0.023, 48),
        ]:
            for _ in range(limit):
                aim = d.geom_xpos[g] + away * offset + up * height
                if np.linalg.norm(aim - d.site_xpos[m.tcp]) < 0.004:
                    break
                yield self.pose(aim, rot, -1, 0.46), label
        if np.linalg.norm(d.geom_xpos[g] + up * 0.023 - d.site_xpos[m.tcp]) > 0.019:
            return
        anchor = d.site_xpos[m.tcp].copy()
        for _ in range(16):
            yield self.pose(anchor, rot, 1), "rim_pinch"
        for _ in range(34):
            if m.read()["held"] and d.body_xpos[body, 2] - start[2] > 0.033:
                return
            yield self.pose(anchor + up * 0.059 + away * 0.012, rot, 1), "rim_lift"

    def deliver(self):
        if self.last_grasp == "side":
            yield from Solver.deliver(self)
        else:
            yield from super().deliver()
