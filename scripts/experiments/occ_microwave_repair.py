"""Shared LIBERO-Occ helpers from the occ_microwave_repair experiments."""

from collections import Counter

from hashlib import sha256

import numpy as np

from scipy.spatial.transform import Rotation

from experiments.occ_microwave_stages import OUT, DEV, KEY, entry, edge, Measure, read, write


def milestones(rows):
    def first(fn):
        return next((t for t, r in enumerate(rows) if fn(r)), None)

    released = next(
        (
            t
            for t in range(7, len(rows))
            if all(x["goals"][0] and not x["held"] for x in rows[t - 7 : t + 1])
            and np.linalg.norm(np.subtract(rows[t]["cup"], rows[t - 7]["cup"])) < 0.008
        ),
        None,
    )
    withdrawn = next(
        (t for t in range(released or len(rows), len(rows)) if rows[t]["hand"][1] < -0.115), None
    )
    return dict(
        open_start=rows[0]["angle"] < -1.3,
        grip=first(lambda x: x["held"]),
        through=first(lambda x: x["through"]),
        inside=first(lambda x: x["goals"][0]),
        settled=released,
        withdrawn=withdrawn,
        closed=first(lambda x: x["goals"][1]),
        official=all(rows[-1]["goals"]),
        end=rows[-1]["goals"],
    )


class Controller:
    def __init__(self, card, m):
        self.m = m
        self.p = card["params"]
        self.allowed = card["routes"]
        self.ref = read(OUT / "native39_reference.json")
        assert (
            sha256((OUT / "native39_reference.json").read_bytes()).hexdigest()
            == card["reference_sha"]
        )
        self.gen = None
        self.ready = 0
        self.count = Counter()

    def candidate(self, t, rows):
        p = self.p
        w = p["watch"]
        now = rows[-1]
        if t < p["earliest_grip"] or t < self.ready:
            return
        recent = rows[-w:]
        cup = np.array([r["cup"] for r in recent])
        hand = np.array([r["hand"] for r in recent])
        if now["goals"][0]:
            if t < p["door_grace"] or not all(
                r["goals"][0] and not r["held"] for r in rows[-p["door_grace"] :]
            ):
                return
            if (
                max(r["angle"] for r in recent) - min(r["angle"] for r in recent)
                < p["door_stall_rad"]
            ):
                return "close"
        elif now["held"]:
            if sum(r["held"] for r in recent) >= w // 2 and np.ptp(cup[:, 1]) < p["insert_stall_m"]:
                return "insert"
        elif not any(r["held"] for r in recent) and now["angle"] < -0.8 and cup[-1, 2] > -0.22:
            distance = np.linalg.norm(hand - cup, axis=1)
            if (
                distance[0] - distance[-1] < p["grip_stall_m"]
                and np.linalg.norm(cup[-1] - cup[0]) < p["grip_stall_m"]
            ):
                return "acquire"

    def pose(self, point, rot, grip, speed=0.43):
        m = self.m
        d = m.sim.data
        delta = point - d.site_xpos[m.tcp]
        ang = Rotation.from_matrix(rot @ d.site_xmat[m.tcp].reshape(3, 3).T).as_rotvec()
        return np.r_[np.clip(delta / 0.05, -speed, speed), np.clip(ang / 0.5, -0.42, 0.42), grip]

    def acquire(self):
        m = self.m
        d = m.sim.data
        r = self.ref[115]
        objrot = d.body_xmat[m.cup].reshape(3, 3).copy()
        goalrot = objrot @ np.array(r["cup_rot"])
        start = d.body_xpos[m.cup].copy()
        # Keep the pose reached at descent while the fingers close.
        anchor = None
        for stage, height, limit in [
            ("above", 0.065, 42),
            ("descend", 0, 45),
            ("squeeze", 0, 14),
            ("lift", 0.052, 36),
        ]:
            for j in range(limit):
                if stage in ("above", "descend"):
                    cup = d.body_xpos[m.cup].copy()
                    aim = cup + objrot @ np.array(r["offset"])
                    aim[2] += height
                    if np.linalg.norm(aim - d.site_xpos[m.tcp]) < 0.0035:
                        break
                else:
                    if anchor is None:
                        raise RuntimeError("Closing requires a completed descent")
                    aim = anchor.copy()
                    aim[2] += height
                    if (
                        stage == "lift"
                        and m.read()["held"]
                        and d.body_xpos[m.cup, 2] - start[2] > 0.032
                    ):
                        return
                yield self.pose(aim, goalrot, 1 if stage in ("squeeze", "lift") else -1), stage
            if stage == "descend":
                anchor = d.site_xpos[m.tcp].copy()

    def insert(self):
        m = self.m
        d = m.sim.data
        R = d.site_xmat[m.heating].reshape(3, 3)
        rot = d.site_xmat[m.tcp].reshape(3, 3).copy()
        for goal, limit in [
            ([-0.04, -0.145, -0.033], 48),
            ([-0.04, -0.035, -0.040], 55),
            ([-0.04, -0.035, -0.061], 26),
        ]:
            for _ in range(limit):
                state = m.read()
                if not state["held"]:
                    return
                delta = R @ (np.array(goal) - state["cup"])
                if np.linalg.norm(delta) < 0.009:
                    break
                yield self.pose(d.site_xpos[m.tcp] + delta, rot, 1.0), "deliver"
        if m.read()["goals"][0]:
            for _ in range(10):
                yield np.r_[np.zeros(6), -1.0], "release"
            for _ in range(16):
                yield (
                    np.r_[np.clip(R @ np.array([0.0, -0.30, 0.0]), -1, 1), np.zeros(3), -1.0],
                    "exit",
                )

    def close(self):
        m = self.m
        d = m.sim.data
        R = d.site_xmat[m.heating].reshape(3, 3)
        origin = d.site_xpos[m.heating]
        for k in range(207, 269, 2):
            r = self.ref[k]
            aim = origin + R @ r["hand"]
            rot = R @ r["oven_rot"]
            for _ in range(9 if k == 207 else 4):
                if not m.read()["goals"][0] or self.m.s.success():
                    return
                if np.linalg.norm(aim - d.site_xpos[m.tcp]) < 0.006:
                    break
                yield self.pose(aim, rot, r["grip"]), "door_sweep"

    def act(self, t, rows, events):
        if self.gen is None:
            phase = self.candidate(t, rows)
            if not phase or phase not in self.allowed or self.count[phase] >= self.p["max_each"]:
                return
            self.count[phase] += 1
            self.gen = getattr(self, phase)()
            events.append(dict(stage=phase, start=t, trigger=rows[-1].copy()))
        try:
            a, label = next(self.gen)
            return a, events[-1]["stage"] + "/" + label
        except StopIteration:
            events[-1]["end"] = t
            events[-1]["outcome"] = rows[-1].copy()
            self.gen = None
            self.ready = t + self.p["cooldown"]
            return
