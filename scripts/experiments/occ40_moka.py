"""A cabinet-facing approach to the second moka pot with a tested diagonal retreat."""

import numpy as np
from experiments.occ40_skills import Pick, bounds


class Moka(Pick):
    def outer_grip(self, n, angle, part, axis):
        m, d = self.sim.model, self.sim.data
        tcp = d.site_xpos[self.site]
        start = self.pos(n)
        _lo, hi = bounds(self.sim, n)
        body = m.geom_name2id(n + "_g2")
        c = d.geom_xpos[body].copy()
        target = c.copy()
        target[2] = hi[2] - 0.027
        if part == "handle":
            parts = [m.geom_name2id(n + "_g" + str(j)) for j in range(9, 17)]
            handle = max(parts, key=lambda j: np.linalg.norm(d.geom_xpos[j, :2] - c[:2]))
            target = d.geom_xpos[handle].copy()
            target[2] += 0.007
        rz = d.body_xmat[self.body[n]].reshape(3, 3)
        offset = rz.T @ (target - start)

        def aim():
            return self.pos(n) + d.body_xmat[self.body[n]].reshape(3, 3) @ offset

        theta = np.deg2rad(angle)
        z = np.array([np.sin(theta), 0.0, -np.cos(theta)])
        x = (
            np.array([0.0, 1.0, 0.0])
            if axis == "y"
            else np.array([np.cos(theta), 0.0, np.sin(theta)])
        )
        if x @ self.rotation()[:, 0] < 0:
            x = -x
        ori = np.column_stack([x, np.cross(z, x), z])
        for back, speed in ((0.14, 0.80), (0.055, 0.65), (0.0, 0.36)):
            yield from self.approach(lambda back=back: aim() - z * back, ori, -1.0, 70, speed)
        if np.linalg.norm(tcp - aim()) > 0.027:
            self.events.append((n, "descent_gap", float(np.linalg.norm(tcp - aim()))))
            return
        anchor = tcp.copy()
        for _ in range(16):
            yield self.action(anchor - tcp, ori, 1)
        for dx, dz in ((-0.045, 0.025), (-0.085, 0.08)):
            for _ in range(40):
                delta = anchor + [dx, 0.0, dz] - tcp
                if np.linalg.norm(delta) < 0.007:
                    break
                yield self.action(delta, ori, 1, 0.5)
        self.events.append((n, "angled_lift", self.held(n), self.pos(n).tolist()))

    def solve(self, angle, part, axis, reverse=False):
        m, d = self.sim.model, self.sim.data
        for n in ["moka_pot_1", "moka_pot_2"] if not reverse else ["moka_pot_2", "moka_pot_1"]:
            if n.endswith("1"):
                yield from self.pick(n, "handle")
            else:
                yield from self.outer_grip(n, angle, part, axis)
            if not self.held(n):
                return
            j = m.site_name2id("flat_stove_1_cook_region")
            lo, _hi = bounds(self.sim, n)
            bottom = self.pos(n)[2] - lo[2]
            point = d.site_xpos[j] + np.array(
                [-0.048 if n.endswith("1") else 0.048, 0, 0.022 + bottom]
            )
            yield from self.deposit(n, point)
            self.events.append(
                (
                    n,
                    "placed",
                    bool(self.env.env._eval_predicate(self.goals[n])),
                    self.pos(n).tolist(),
                )
            )
