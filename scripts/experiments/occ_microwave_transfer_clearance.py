"""Shared LIBERO-Occ helpers from the occ_microwave_transfer_clearance experiments."""

import numpy as np

from scipy.spatial.transform import Rotation

from experiments.occ_microwave_side_rim import RimSolver

from experiments.occ_wrist_microwave_solver import Solver


class ClearanceSolver(RimSolver):
    def deliver(self):
        if self.last_grasp != "side":
            yield from super().deliver()
            return
        m = self.m
        d = m.sim.data
        oven = d.site_xmat[m.heating].reshape(3, 3)
        initial = d.site_xmat[m.tcp].reshape(3, 3).copy()
        for _ in range(45):
            st = m.read()
            if not st["held"]:
                return
            delta = oven @ (np.array([-0.04, -0.21, -0.021]) - st["cup"])
            if np.linalg.norm(delta) < 0.01:
                break
            yield self.pose(d.site_xpos[m.tcp] + delta, initial, 1, 0.44), "outside_door"
        # Roll the held pair together in free space, keeping the cup around its anchor.
        start = d.body_xpos[m.cup].copy()
        lever = d.site_xpos[m.tcp] - start
        for angle in range(2, 67, 2):
            tilt = Rotation.from_rotvec(oven[:, 0] * np.radians(angle)).as_matrix()
            for _ in range(2):
                if not m.read()["held"]:
                    return
                yield (
                    self.pose(start + tilt @ lever, tilt @ initial, 1, 0.38),
                    "tilt_clear_of_lintel",
                )
        yield from Solver.deliver(self)
