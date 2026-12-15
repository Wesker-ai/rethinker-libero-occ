"""Closed-loop microwave teacher with object-relative handle acquisition and phase feedback."""

from dataclasses import dataclass

import numpy as np
from experiments.occ_microwave_hinge_finish import HingeSolver
from experiments.occ_wrist_microwave_solver import Solver
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class PolicySpec:
    pickup: str = "reference"
    approach_pitch: float = 40.0
    transfer: str = "inherited"
    tilt: float = 68.0
    depth: float = -0.015
    lateral: float = -0.04
    height: float = -0.045
    pad: float = 0.006
    push_z: float | None = None
    push_y: float = 0.005
    push_pitch: float = 0.0
    handle_yaw: float = 0.0
    handle_part: int = 3
    grasp_height: float = 0.004
    source: int = 39
    gain: float = 1.0


class ContactPolicy(HingeSolver):
    def __init__(self, measure, spec):
        super().__init__(measure, False)
        self.spec = spec
        self.kind = None

    def axes(self):
        d = self.m.sim.data
        return d.site_xmat[self.m.heating].reshape(3, 3)

    def handle(self, pitch):
        m = self.m
        d = m.sim.data
        axis = self.axes()
        geom = m.m.geom_name2id("white_yellow_mug_1_g1")
        start = d.body_xpos[m.cup].copy()
        # Pinch across the handle, with the palm on the open side of the vessel.
        C = d.body_xmat[m.cup].reshape(3, 3)
        up = C[:, 2].copy()
        towards = d.body_xpos[m.cup] - d.geom_xpos[geom]
        towards -= up * (towards @ up)
        towards /= np.linalg.norm(towards)
        a = np.radians(pitch)
        z = towards * np.sin(a) - up * np.cos(a)
        x = np.cross(towards, up)
        x /= np.linalg.norm(x)
        if x @ d.site_xmat[m.tcp].reshape(3, 3)[:, 0] < 0:
            x = -x
        rot = np.column_stack((x, np.cross(z, x), z))
        for name, offset, limit in [("align", 0.095, 85), ("descend", 0.0, 55)]:
            for _ in range(limit):
                aim = d.geom_xpos[geom] - z * (self.spec.pad + offset)
                dp = aim - d.site_xpos[m.tcp]
                if np.linalg.norm(dp) < 0.005:
                    break
                yield self.pose(aim, rot, -1, 0.68), "handle_" + name
        if np.linalg.norm(aim - d.site_xpos[m.tcp]) > 0.023:
            return
        anchor = d.site_xpos[m.tcp].copy()
        for _ in range(16):
            yield self.pose(anchor, rot, 1), "handle_pinch"
        for _ in range(42):
            if m.read()["held"] and d.body_xpos[m.cup, 2] - start[2] > 0.034:
                return
            yield (
                self.pose(anchor + axis @ np.array([0.0, -0.012, 0.075]), rot, 1, 0.58),
                "handle_lift",
            )

    def bridge(self):
        """Approach the handle's upper bridge from above the caddy; close across its thin side."""
        m = self.m
        d = m.sim.data
        self.axes()
        g = m.m.geom_name2id(f"white_yellow_mug_1_g{self.spec.handle_part}")
        start = d.body_xpos[m.cup].copy()
        C = d.body_xmat[m.cup].reshape(3, 3)
        up = C[:, 2].copy()
        towards = d.body_xpos[m.cup] - d.geom_xpos[g]
        towards -= up * (up @ towards)
        towards /= np.linalg.norm(towards)
        towards = Rotation.from_rotvec(up * np.radians(self.spec.handle_yaw)).apply(towards)
        z = towards * np.sin(np.radians(self.spec.approach_pitch)) - up * np.cos(
            np.radians(self.spec.approach_pitch)
        )
        x = np.cross(towards, up)
        x /= np.linalg.norm(x)
        if x @ d.site_xmat[m.tcp].reshape(3, 3)[:, 0] < 0:
            x = -x
        rot = np.column_stack([x, np.cross(z, x), z])
        for name, offset, limit in [
            ("above", 0.115, 80),
            ("align", 0.045, 40),
            ("descend", 0.0, 50),
        ]:
            for _ in range(limit):
                aim = d.geom_xpos[g] + up * (self.spec.grasp_height + offset)
                if np.linalg.norm(aim - d.site_xpos[m.tcp]) < 0.004:
                    break
                yield self.pose(aim, rot, -1.0, 0.70), "bridge_" + name
        if np.linalg.norm(aim - d.site_xpos[m.tcp]) > 0.024:
            return
        anchor = d.site_xpos[m.tcp].copy()
        for _ in range(16):
            yield self.pose(anchor, rot, 1.0), "bridge_pinch"
        for _ in range(38):
            if m.read()["held"] and d.body_xpos[m.cup, 2] - start[2] > 0.034:
                return
            yield self.pose(anchor + up * 0.076, rot, 1.0, 0.50), "bridge_lift"

    def stage_mug(self):
        """Move the upright mug into free workspace and acquire the handle there."""
        m = self.m
        d = m.sim.data
        O = self.axes()
        start = np.array(m.read()["cup"])
        rot = d.site_xmat[m.tcp].reshape(3, 3).copy()
        xy = np.array([self.spec.lateral, self.spec.depth])
        for pos, limit in [
            (np.r_[start[:2], 0.012], 48),
            (np.r_[xy, 0.012], 65),
            (np.r_[xy, start[2] - 0.028], 60),
        ]:
            for _ in range(limit):
                diff = pos - m.read()["cup"]
                if np.linalg.norm(diff) < 0.005:
                    break
                if not m.read()["held"]:
                    break
                yield (
                    self.pose(d.site_xpos[m.tcp] + O @ diff, rot, 1, 0.64),
                    "stage_carry",
                )
        anchor = d.site_xpos[m.tcp].copy()
        for _ in range(12):
            yield self.pose(anchor, rot, -1), "stage_put_down"
        for _ in range(22):
            yield self.pose(anchor + O[:, 2] * 0.13, rot, -1, 0.75), "stage_withdraw"

    def angled_wall(self):
        """Keep the mug upright while approaching the furnace with an oblique wrist."""
        m = self.m
        d = m.sim.data
        O = self.axes()
        walls = [m.m.geom_name2id(f"white_yellow_mug_1_g{k}") for k in range(4, 23)]
        centers = d.geom_xpos[walls]
        center = centers.mean(axis=0)
        angle = np.radians(self.spec.handle_yaw)
        radial = O @ np.array([np.cos(angle), np.sin(angle), 0])
        wall = walls[np.argmax((centers - center) @ radial)]
        up = d.body_xmat[m.cup].reshape(3, 3)[:, 2].copy()
        pitch = np.radians(self.spec.approach_pitch)
        z = O[:, 1] * np.sin(pitch) - up * np.cos(pitch)
        x = radial - z * (z @ radial)
        x /= np.linalg.norm(x)
        if x @ d.site_xmat[m.tcp].reshape(3, 3)[:, 0] < 0:
            x = -x
        rot = np.column_stack([x, np.cross(z, x), z])
        for name, h, limit in [
            ("align", 0.145, 74),
            ("lower", 0.072, 41),
            ("insert", self.spec.grasp_height, 40),
        ]:
            for _ in range(limit):
                aim = d.geom_xpos[wall] + up * h
                if np.linalg.norm(aim - d.site_xpos[m.tcp]) < 0.004:
                    break
                yield self.pose(aim, rot, -1, 0.65), "angled_" + name
        if np.linalg.norm(aim - d.site_xpos[m.tcp]) > 0.023:
            return
        anchor = d.site_xpos[m.tcp].copy()
        start = d.body_xpos[m.cup].copy()
        for _ in range(16):
            yield self.pose(anchor, rot, 1), "angled_close"
        for _ in range(35):
            if m.read()["held"] and d.body_xpos[m.cup, 2] - start[2] > 0.033:
                return
            yield self.pose(anchor + up * 0.073, rot, 1, 0.55), "angled_lift"

    def adapted_approach(self):
        m = self.m
        d = m.sim.data
        oven = self.axes()
        origin = d.site_xpos[m.heating]
        shift = np.asarray(m.read()["cup"]) - self.ref[0]["cup"]
        for k in range(150):
            r = self.ref[k]
            w = min(1.0, k / 55.0)
            aim = origin + oven @ (r["hand"] + w * shift)
            rot = oven @ r["oven_rot"]
            if k >= 120 and m.read()["held"] and m.read()["cup"][2] - self.ref[0]["cup"][2] > 0.032:
                self.resume = k
                return
            yield self.correction(k, aim, rot), "scene_relative_grasp"

    def cup_to(self, xyz, rot, steps, tol=0.007):
        m = self.m
        d = m.sim.data
        oven = self.axes()
        for _ in range(steps):
            st = m.read()
            if not st["held"]:
                return
            delta = oven @ (np.asarray(xyz) - st["cup"])
            if np.linalg.norm(delta) < tol:
                break
            yield self.pose(d.site_xpos[m.tcp] + delta, rot, 1, 0.64), "cup_waypoint"

    def side_transfer(self):
        m = self.m
        d = m.sim.data
        oven = self.axes()
        spec = self.spec
        rot = d.site_xmat[m.tcp].reshape(3, 3).copy()
        yield from self.cup_to([spec.lateral, -0.225, -0.025], rot, 75)
        if not m.read()["held"]:
            return
        cup = d.body_xpos[m.cup].copy()
        lever = d.site_xpos[m.tcp] - cup
        for angle in np.linspace(0, spec.tilt, 56):
            tilt = Rotation.from_rotvec(oven[:, 0] * np.radians(angle)).as_matrix()
            if not m.read()["held"]:
                return
            yield self.pose(cup + tilt @ lever, tilt @ rot, 1, 0.55), "tilt_outside"
        rot = tilt @ rot
        yield from self.cup_to([spec.lateral, -0.14, spec.height], rot, 45)
        yield from self.cup_to([spec.lateral, spec.depth, spec.height], rot, 85)
        if not m.read()["goals"][0]:
            return
        yield from self.cup_to([spec.lateral, spec.depth, -0.067], rot, 22)
        for _ in range(14):
            yield np.r_[np.zeros(6), -1.0], "release"
        for _ in range(28):
            yield np.r_[oven @ np.array([0.0, -0.32, 0.0]), np.zeros(3), -1.0], "exit"

    def continuous_insert(self):
        """Keep a closed-hand approach through a transient drop at the oven lip."""
        m = self.m
        d = m.sim.data
        O = self.axes()
        origin = d.site_xpos[m.heating]
        spec = self.spec
        rot = d.site_xmat[m.tcp].reshape(3, 3).copy()
        yield from self.cup_to([spec.lateral, -0.23, -0.022], rot, 65)
        if not m.read()["held"]:
            return
        cup = d.body_xpos[m.cup].copy()
        lever = d.site_xpos[m.tcp] - cup
        if spec.handle_yaw:
            current = O.T @ lever
            desired = np.radians(spec.handle_yaw)
            yaw = (desired - np.arctan2(current[1], current[0]) + np.pi) % (2 * np.pi) - np.pi
            for alpha in np.linspace(0, yaw, 42):
                swivel = Rotation.from_rotvec(O[:, 2] * alpha).as_matrix()
                yield (
                    self.pose(cup + swivel @ lever, swivel @ rot, 1, 0.60),
                    "orient_rim_towards_opening",
                )
            if not m.read()["held"]:
                return
            cup = d.body_xpos[m.cup].copy()
            lever = d.site_xpos[m.tcp] - cup
            rot = d.site_xmat[m.tcp].reshape(3, 3).copy()
        for angle in np.linspace(0, spec.tilt, 48):
            tilt = Rotation.from_rotvec(O[:, 0] * np.radians(angle)).as_matrix()
            yield self.pose(cup + tilt @ lever, tilt @ rot, 1, 0.62), "pitch_clear"
        rot = tilt @ rot
        lever = d.site_xpos[m.tcp] - d.body_xpos[m.cup]
        for goal, limit in [
            ([spec.lateral, -0.145, spec.height], 40),
            ([spec.lateral, spec.depth, spec.height], 68),
            ([spec.lateral, spec.depth, -0.063], 24),
        ]:
            for _ in range(limit):
                if m.read()["held"]:
                    observed = d.site_xpos[m.tcp] - d.body_xpos[m.cup]
                    if np.linalg.norm(observed - lever) < 0.025:
                        lever = 0.8 * lever + 0.2 * observed
                target = origin + O @ goal + lever
                if np.linalg.norm(target - d.site_xpos[m.tcp]) < 0.005:
                    break
                yield self.pose(target, rot, 1, 0.72), "closed_insert"
        if not m.read()["goals"][0]:
            return
        for _ in range(15):
            yield np.r_[np.zeros(6), -1.0], "release_seated"
        target = d.site_xpos[m.tcp].copy() - O[:, 1] * 0.145
        for _ in range(35):
            if np.linalg.norm(target - d.site_xpos[m.tcp]) < 0.006:
                break
            yield self.pose(target, rot, -1, 0.64), "withdraw_straight"

    def clear_doorway(self):
        """Press the already released mug inward with closed pads before sweeping the door."""
        m = self.m
        d = m.sim.data
        O = self.axes()
        origin = d.site_xpos[m.heating]
        pitch = np.radians(self.spec.push_pitch)
        z = O @ np.array([0.0, np.cos(pitch), -np.sin(pitch)])
        x = O[:, 0].copy()
        if x @ d.site_xmat[m.tcp].reshape(3, 3)[:, 0] < 0:
            x = -x
        rot = np.column_stack([x, np.cross(z, x), z])
        walls = [m.m.geom_name2id(f"white_yellow_mug_1_g{k}") for k in range(4, 23)]
        center = np.mean(d.geom_xpos[walls], axis=0)
        column = np.clip((O.T @ (center - origin))[0], -0.09, 0.015)
        for name, y, limit in [
            ("line_up", -0.215, 48),
            ("touch", -0.148, 35),
            ("seat", self.spec.push_y, 75),
            ("retract", -0.215, 55),
        ]:
            for _ in range(limit):
                aim = origin + O @ np.array([column, y, self.spec.push_z])
                if np.linalg.norm(aim - d.site_xpos[m.tcp]) < 0.005:
                    break
                yield self.pose(aim, rot, 1.0, 0.60), "seat_" + name

    def program(self):
        m = self.m
        order = ["reference", "rim", "rim", "handle"]
        if self.spec.pickup == "static":
            order = ["static", "rim", "handle", "rim"]
        if self.spec.pickup == "handle":
            order = ["handle", "rim", "reference", "rim"]
        if self.spec.pickup == "bridge":
            order = ["bridge", "rim", "handle", "rim"]
        if self.spec.pickup == "rim":
            order = ["rim", "handle", "reference", "rim"]
        if self.spec.pickup == "library":
            from experiments.occ_microwave_reference_transfer import mapped_replay

            self.kind = "library"
            yield from mapped_replay(self)
            if m.s.success():
                return
            if m.read()["goals"][0]:
                yield from self.shut()
                return
            order = ["rim", "reference"]
        if self.spec.pickup == "angle":
            order = ["angle", "rim", "reference"]
        if self.spec.pickup == "stage":
            order = ["stage", "reference", "bridge", "rim"]
        for idx, kind in enumerate(order):
            self.kind = kind
            if kind == "stage":
                yield from self.grasp(True, idx == 0)
                if m.read()["held"]:
                    yield from self.stage_mug()
                continue
            if kind == "angle":
                yield from self.angled_wall()
            elif kind == "bridge":
                yield from self.bridge()
            elif kind == "handle":
                yield from self.handle(self.spec.approach_pitch)
            elif kind == "static":
                yield from self.adapted_approach()
            else:
                yield from self.grasp(kind == "rim", idx == 0)
            if m.read()["goals"][0] and not m.read()["held"]:
                break
            if not m.read()["held"]:
                continue
            if kind == "rim" and self.spec.transfer == "continuous":
                yield from self.continuous_insert()
            elif kind == "rim" and self.spec.transfer == "deep":
                yield from self.side_transfer()
            elif kind in ("handle", "bridge", "angle") and self.spec.transfer != "demo":
                yield from Solver.deliver(self)
            else:
                self.last_grasp = "side" if kind == "rim" else "approach"
                yield from self.deliver()
            if m.read()["goals"][0] and not m.read()["held"]:
                break
        if m.read()["goals"][0] and not m.read()["held"]:
            if self.spec.push_z is not None and (self.kind == "rim" or self.kind == "handle"):
                yield from self.clear_doorway()
            if m.read()["goals"][0]:
                yield from self.shut()
