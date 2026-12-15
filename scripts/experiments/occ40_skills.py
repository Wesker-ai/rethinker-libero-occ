"""Geometry routes using physical grasp, carry and release, with no object-state edits."""

from pathlib import Path

import numpy as np
from experiments.occ40_threshold import OPEN, OUT, edge, read
from experiments.occ40_transfer import short
from experiments.occ_basket_transfer import BasketGeometry, BowlGeometry
from experiments.occ_two_mug_forks import Geometry, bounds
from experiments.suite_expert_data import first_subjects


def choices(key):
    task = short(key)
    if task == "10_08":
        return ["body", "handle", "body_reverse", "handle_reverse", "deep", "side"]
    if task in ("10_00", "10_01", "10_07", "object_00", "object_05"):
        return ["basket", "basket_reverse"]
    if task.startswith("spatial"):
        return ["bowl", "bowl_early"]
    if task in ("10_04", "10_06"):
        return ["grip", "grip_reverse", "grip_side"]
    return []


class Pick(Geometry):
    def __init__(self, s):
        self.env = s.env
        self.sim = s.env.sim
        m = self.sim.model
        self.site = m.site_name2id("gripper0_grip_site")
        self.goals = {g[1]: g for g in self.env.env.parsed_problem["goal_state"]}
        self.body = {n[:-5]: m.body_name2id(n) for n in m.body_names if n and n.endswith("_main")}
        self.fingers, self.partners = first_subjects(Path(s.assets["bddl"]["path"]), self.sim)
        self.events = []

    def approach(self, target, orientation, grip, limit, speed=0.72, tol=0.006):
        for _ in range(limit):
            delta = target() - self.sim.data.site_xpos[self.site]
            if np.linalg.norm(delta) < tol:
                break
            yield self.action(delta, orientation, grip, speed)

    def choose_grip(self, n, mode):
        m, d = self.sim.model, self.sim.data
        lo, hi = bounds(self.sim, n)
        body = self.body[n]
        rot = d.body_xmat[body].reshape(3, 3)
        if n.startswith("moka"):
            base = m.geom_name2id(n + "_g2")
            center = d.geom_xpos[base].copy()
            gids = [m.geom_name2id(n + "_g" + str(j)) for j in range(9, 17)]
            furthest = max(gids, key=lambda g: np.linalg.norm((d.geom_xpos[g] - center)[:2]))
            v = d.geom_xpos[furthest] - center
            v[2] = 0
            v /= np.linalg.norm(v)
            x = np.cross(v, [0.0, 0.0, 1.0])
            if mode == "handle":
                point = d.geom_xpos[furthest].copy()
                point[2] += 0.005
            else:
                point = center.copy()
                point[2] = hi[2] - (0.040 if mode == "deep" else 0.029)
            if mode == "side":
                x = v
        else:
            center = (lo + hi) * 0.5
            point = center.copy()
            if "mug" in n:
                gid = m.geom_name2id(n + "_g1")
                point = d.geom_xpos[gid].copy()
                v = point - self.pos(n)
                v[2] = 0
                v /= max(np.linalg.norm(v), 1e-6)
                x = np.cross(v, [0.0, 0.0, 1.0])
                point[2] += 0.01
            else:
                dims = hi - lo
                x = np.eye(3)[np.argmin(dims[:2])]
        if x @ self.rotation()[:, 0] < 0:
            x = -x
        z = np.array([0.0, 0.0, -1.0])
        ori = np.column_stack([x, np.cross(z, x), z])
        return {"offset": rot.T @ (point - self.pos(n)), "rotation": rot.T @ ori}

    def pick(self, n, mode, ref=None):
        ref = ref or self.choose_grip(n, mode)
        d = self.sim.data
        body = self.body[n]
        start = self.pos(n)
        rot = d.body_xmat[body].reshape(3, 3)
        ori = rot @ ref["rotation"]

        def aim():
            return self.pos(n) + d.body_xmat[body].reshape(3, 3) @ ref["offset"]

        tcp = d.site_xpos[self.site]
        over = max(tcp[2], aim()[2] + 0.12)
        x0 = tcp.copy()
        for point, limit in [
            (lambda: np.r_[x0[:2], over], 35),
            (lambda: np.r_[aim()[:2], over], 75),
            (aim, 65),
        ]:
            yield from self.approach(point, ori, -1, limit)
        anchor = tcp.copy()
        for _ in range(16):
            yield self.action(anchor - tcp, ori, 1)
        for _ in range(50):
            if self.held(n) and self.pos(n)[2] > start[2] + 0.055:
                break
            yield self.action(anchor + [0, 0, 0.115] - tcp, ori, 1, 0.46)
        self.events.append((n, "lift", self.held(n), float(self.pos(n)[2] - start[2])))

    def deposit(self, n, point):
        ori = self.rotation()
        start = self.pos(n)
        high = max(start[2], point[2] + 0.114)
        for goal in [np.r_[start[:2], high], np.r_[point[:2], high], point]:
            for _ in range(85):
                if not self.held(n):
                    return
                delta = goal - self.pos(n)
                if np.linalg.norm(delta) < 0.006:
                    break
                yield self.action(delta, ori, 1, 0.65)
        for _ in range(14):
            yield OPEN
        for _ in range(12):
            yield np.array([0.0, 0.0, 0.4, 0.0, 0.0, 0.0, -1.0])

    def program(self, key, variant):
        m, d = self.sim.model, self.sim.data
        goals = self.goals
        objects = [n for n, g in goals.items() if g[0] in ("in", "on")]
        if "reverse" in variant:
            objects = objects[::-1]
        for n in objects:
            g = goals[n]
            if self.env.env._eval_predicate(g):
                continue
            for attempt in range(2):
                if self.env.env._eval_predicate(g):
                    break
                mode = variant.split("_")[0]
                if attempt:
                    mode = "handle" if mode != "handle" else "body"
                ref = None
                path = OUT / "grasps" / key / (n + ".json")
                if path.exists() and attempt == 0 and variant != "grip_side":
                    r = read(path)
                    if r:
                        ref = {k: np.array(r[0][k]) for k in ("offset", "rotation")}
                yield from self.pick(n, mode, ref)
                if not self.held(n):
                    continue
                bottom = self.pos(n)[2] - bounds(self.sim, n)[0][2]
                if n.startswith("moka"):
                    j = m.site_name2id(g[2])
                    point = d.site_xpos[j] + np.array(
                        [
                            -0.048 if n.endswith("1") else 0.048,
                            0,
                            0.021 + bottom + 0.002,
                        ]
                    )
                elif g[2] in self.body:
                    lo, hi = bounds(self.sim, g[2])
                    point = np.r_[(lo[:2] + hi[:2]) / 2, hi[2] + bottom + 0.003]
                else:
                    j = m.site_name2id(g[2])
                    point = d.site_xpos[j].copy()
                    point[2] = self.pos(n)[2] - 0.052
                yield from self.deposit(n, point)
                self.events.append(
                    (
                        n,
                        "placed",
                        bool(self.env.env._eval_predicate(g)),
                        self.pos(n).tolist(),
                    )
                )


def sequence(s, key, native, v):
    task = short(key)
    if v.startswith("bowl"):
        if v == "bowl":
            yield from native[:50]
        geo = BowlGeometry(s, ("akita_black_bowl_1",))
        for a, _ in geo.sequence("adaptive", []):
            yield np.clip(a, -1, 1)
    elif v.startswith("basket"):
        subjects = [g[1] for g in s.env.env.parsed_problem["goal_state"]]
        if v.endswith("reverse"):
            subjects.reverse()
        geo = BasketGeometry(s, tuple(subjects))
        targets = {
            "alphabet_soup_1": "object_00",
            "tomato_sauce_1": "object_05",
            "cream_cheese_1": "object_01",
            "butter_1": "object_06",
        }

        def ref(n):
            from experiments.occ40_threshold import PANEL

            for link in [key, "occ_libero_" + targets[n]]:
                r = read(edge.OUT / "refs" / (link + ".json"))["reference"]
                if r and r["target"] == n and r["layout"] not in PANEL:
                    return {k: np.array(r[k]) for k in ("offset", "rotation")}
            return geo.top_reference(n)

        geo.reference = ref
        yield from native[:50]
        for a, _ in geo.sequence("composed" if task == "10_01" else "adaptive", []):
            yield np.clip(a, -1, 1)
    else:
        yield from Pick(s).program(key, v)
