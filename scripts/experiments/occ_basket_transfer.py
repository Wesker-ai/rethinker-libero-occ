"""Shared LIBERO-Occ helpers from the occ_basket_transfer experiments."""

from pathlib import Path

import numpy as np

from experiments import occ_edge_distribution as edge

from experiments.occ_two_mug_forks import Geometry, bounds, digest

from experiments.suite_expert_data import first_subjects, get_policy, read, write

SOURCES = {
    "cream_cheese_1": "occ_libero_10_01",
    "butter_1": "occ_libero_object_06",
    "alphabet_soup_1": "occ_libero_10_07",
}

LIMIT = 600

STAY_OPEN = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])


class SingleReceiverGeometry(Geometry):
    receiver = None

    def __init__(self, session, objects):
        self.env, self.sim = session.env, session.env.sim
        model = self.sim.model
        self.site = model.site_name2id("gripper0_grip_site")
        self.objects = objects
        self.body = {n: model.body_name2id(n + "_main") for n in (*objects, self.receiver)}
        self.fingers, self.partners = first_subjects(Path(session.assets["bddl"]["path"]), self.sim)
        self.goals = {g[1]: g for g in self.env.env.parsed_problem["goal_state"]}
        assert set(self.goals) == set(objects)

    def goals_now(self):
        return [bool(self.env.env._eval_predicate(self.goals[n])) for n in self.objects]


class BasketGeometry(SingleReceiverGeometry):
    receiver = "basket_1"

    def __init__(self, session, objects):
        super().__init__(session, objects)
        assert all(g[0] == "in" and g[2] == "basket_1_contain_region" for g in self.goals.values())

    def reference(self, name):
        ref = read(edge.OUT / "refs" / (SOURCES[name] + ".json"))["reference"]
        assert ref["target"] == name
        return dict(offset=np.array(ref["offset"]), rotation=np.array(ref["rotation"]))

    def top_reference(self, name):
        # First development variant aligned TCP y. The measured pad axis is TCP x;
        # the collision-screened carton variant measures this axis explicitly.
        model, data = self.sim.model, self.sim.data
        body = self.body[name]
        rotation = data.body_xmat[body].reshape(3, 3)
        gids = [
            j
            for j in self.partners
            if self.partners[j] == name
            and model.geom_type[j] == 6
            and (model.geom_contype[j] or model.geom_conaffinity[j])
        ]
        assert gids
        yaw = np.arange(18) * np.pi / 18
        dirs = np.c_[np.cos(yaw), np.sin(yaw), np.zeros(len(yaw))]
        centers = data.geom_xpos[gids] @ dirs.T
        projections = np.einsum("gka,nk->gna", data.geom_xmat[gids].reshape(-1, 3, 3), dirs)
        half = (abs(projections) * model.geom_size[gids, None, :]).sum(axis=-1)
        widths = (centers + half).max(axis=0) - (centers - half).min(axis=0)
        y = dirs[np.argmin(widths)].copy()
        if y @ self.rotation()[:, 1] < 0:
            y *= -1
        z = np.array([0.0, 0.0, -1.0])
        ori = np.column_stack((np.cross(y, z), y, z))
        lo, hi = bounds(self.sim, name)
        target = (hi + lo) / 2
        target[2] += min(0.012, (hi[2] - lo[2]) * 0.15)
        return dict(offset=rotation.T @ (target - self.pos(name)), rotation=rotation.T @ ori)

    def carry(self, name, xy_offset):
        hold = self.rotation()
        start = self.pos(name)
        bottom = start[2] - bounds(self.sim, name)[0][2]
        rim = bounds(self.sim, "basket_1")[1][2]
        high = max(start[2], rim + bottom + 0.045)
        # Release over the interior just above the rim. The official predicate
        # and the settled open-gripper check determine whether it landed inside.
        for stage, limit in [("raise", 45), ("across", 95), ("lower", 50)]:
            for _ in range(limit):
                if not self.held(name):
                    return
                xy = start[:2] if stage == "raise" else self.pos("basket_1")[:2] + xy_offset
                z = high if stage != "lower" else rim + bottom + 0.006
                delta = np.r_[xy, z] - self.pos(name)
                if np.linalg.norm(delta) < 0.007:
                    break
                yield self.action(delta, hold, 1.0), name + "_" + stage
        for _ in range(16):
            yield STAY_OPEN, name + "_release"
        for _ in range(12):
            yield np.array([0.0, 0, 0.3, 0, 0, 0, -1]), name + "_withdraw"

    def guard_grip(self, name, attempt, screened=False, raised_reference=False):
        ref = self.top_reference(name) if attempt == 0 else self.reference(name)
        body = self.body[name]
        origin = self.pos(name)
        lo, hi = bounds(self.sim, name)
        # For a flat carton, move the contact point along its long edge away
        # from the caddy instead of opening the fingers against the wall.
        if screened:
            from experiments.occ_carton_grasp import candidate_grasp

            ref = candidate_grasp(self, name, attempt)
        elif attempt == 0 and hi[2] - lo[2] < 0.04:
            axis = int(np.argmax((hi - lo)[:2]))
            delta = np.zeros(3)
            cupboard, _ = bounds(self.sim, "desk_caddy_1")
            delta[axis] = np.sign(origin[axis] - cupboard[axis]) * min(
                0.018, (hi[axis] - lo[axis]) * 0.22
            )
            ref["offset"] += self.sim.data.body_xmat[body].reshape(3, 3).T @ delta
        tcp = self.sim.data.site_xpos[self.site]
        start = tcp.copy()
        guard = (
            max(bounds(self.sim, "basket_1")[1][2], bounds(self.sim, "desk_caddy_1")[1][2]) + 0.073
        )
        initial_rot = self.rotation()
        for stage, limit in [
            ("clear", 45),
            ("over", 65),
            ("descend", 85 if screened or raised_reference else 50),
        ]:
            for _ in range(limit):
                rot = self.sim.data.body_xmat[body].reshape(3, 3)
                target = self.pos(name) + rot @ ref["offset"]
                ori = rot @ ref["rotation"]
                if stage == "clear":
                    target = np.r_[start[:2], max(guard, start[2])]
                    ori = initial_rot
                if stage == "over":
                    target[2] = guard
                delta = target - tcp
                if np.linalg.norm(delta) < 0.004:
                    break
                yield (
                    self.action(
                        delta,
                        ori,
                        -1.0,
                        speed=0.5
                        if stage != "descend"
                        else (0.42 if screened or raised_reference else 0.27),
                    ),
                    name + "_" + stage,
                )
            if np.linalg.norm(target - tcp) > (0.014 if stage == "descend" else 0.025):
                return
        anchor = tcp.copy()
        for _ in range(14):
            yield self.action(anchor - tcp, ori, 1.0), name + "_guard_close"
        if not self.held(name):
            return
        for _ in range(40):
            delta = anchor + np.array([0.0, 0.0, 0.11]) - tcp
            yield self.action(delta, ori, 1.0, speed=0.28), name + "_guard_lift"
            if not self.held(name) or self.pos(name)[2] - origin[2] > 0.055:
                return

    def sequence(self, arm, events):
        for index, name in enumerate(self.objects):
            if self.goals_now()[index]:
                continue
            for attempt in range(1 if arm == "fixed" else 2):
                if self.goals_now()[index]:
                    break
                start = self.pos(name)
                if not self.held(name):
                    if attempt:
                        for _ in range(10):
                            yield np.array([0.0, 0, 0.3, 0, 0, 0, -1]), name + "_reset_grip"
                    if arm == "composed":
                        if name == "butter_1" and attempt == 0:
                            yield from self.guard_grip(name, 1, raised_reference=True)
                        elif attempt:
                            yield from self.guard_grip(name, 0, screened=True)
                        else:
                            ref = self.reference(name)
                            for action, stage in self.grip(name, ref):
                                if stage == name + "_close":
                                    rot = self.sim.data.body_xmat[self.body[name]].reshape(3, 3)
                                    aim = self.pos(name) + rot @ ref["offset"]
                                    if (
                                        np.linalg.norm(aim - self.sim.data.site_xpos[self.site])
                                        > 0.022
                                    ):
                                        break
                                yield action, stage
                    elif arm in ("guarded", "screened"):
                        yield from self.guard_grip(name, attempt, screened=arm == "screened")
                    else:
                        ref = self.reference(name) if attempt == 0 else self.top_reference(name)
                        yield from self.grip(name, ref)
                held = self.held(name)
                events.append(
                    dict(
                        target=name,
                        attempt=attempt + 1,
                        held=held,
                        rise_m=float(self.pos(name)[2] - start[2]),
                    )
                )
                if held:
                    offset = np.zeros(2)
                    if arm in ("adaptive", "guarded", "screened", "composed"):
                        # Split the interior along the longest horizontal world extent.
                        lo, hi = bounds(self.sim, "basket_1")
                        axis = int(np.argmax((hi - lo)[:2]))
                        offset[axis] = -0.032 if index == 0 else 0.032
                        if index and self.goals_now()[0]:
                            occupied = self.pos(self.objects[0])[axis] - self.pos("basket_1")[axis]
                            offset[axis] = -0.032 if occupied >= 0 else 0.032
                    yield from self.carry(name, offset)
                events[-1]["placed"] = self.goals_now()[index]
        return


class BowlGeometry(SingleReceiverGeometry):
    receiver = "plate_1"

    def sequence(self, arm, events):
        (name,) = self.objects
        assert self.goals[name] == ["on", name, self.receiver]
        sources = ["occ_libero_spatial_02"]
        if arm == "adaptive":
            sources += ["occ_libero_spatial_01", "occ_libero_spatial_00"]
        for donor in sources:
            if self.goals_now()[0]:
                break
            if not self.held(name):
                if events:
                    for _ in range(12):
                        yield np.array([0.0, 0, 0.3, 0, 0, 0, -1]), name + "_reset_grip"
                ref = read(edge.OUT / "refs" / (donor + ".json"))["reference"]
                assert ref["target"] == name
                yield from self.grip(
                    name, dict(offset=np.array(ref["offset"]), rotation=np.array(ref["rotation"]))
                )
            events.append(dict(target=name, donor=donor, held=self.held(name)))
            if self.held(name):
                yield from self.place(name, self.receiver)
            events[-1]["placed"] = self.goals_now()[0]


def fingerprint(session):
    sim = session.env.sim
    return [digest(x) for x in (sim.get_state().flatten(), sim.data.qacc_warmstart, sim.data.ctrl)]
