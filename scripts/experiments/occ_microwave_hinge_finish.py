"""Shared LIBERO-Occ helpers from the occ_microwave_hinge_finish experiments."""

import numpy as np

from experiments.occ_microwave_transfer_clearance import ClearanceSolver


class HingeSolver(ClearanceSolver):
    def shut(self):
        for a, stage in super().shut():
            if stage == "hinge_sweep":
                break
            yield a, stage
        m = self.m
        d = m.sim.data
        rot = d.site_xmat[m.tcp].reshape(3, 3).copy()
        for phase, tangent, limit in [("dock_at_door", -0.058, 32), ("push_live_door", 0.031, 80)]:
            for _ in range(limit):
                if m.s.success() or not m.read()["goals"][0]:
                    return
                door = d.body_xmat[m.door].reshape(3, 3)
                aim = d.body_xpos[m.door] + door @ np.array([0.195, tangent, 0.04])
                if phase == "dock_at_door" and np.linalg.norm(aim - d.site_xpos[m.tcp]) < 0.009:
                    break
                yield self.pose(aim, rot, 1.0, 0.55), phase
