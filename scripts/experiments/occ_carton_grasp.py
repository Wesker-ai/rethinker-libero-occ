"""Shared LIBERO-Occ helpers from the occ_carton_grasp experiments."""

import numpy as np

from scipy.spatial.transform import Rotation

from experiments.occ_two_mug_forks import bounds


def candidate_grasp(geo, name, attempt):
    sim = geo.sim
    model, data = sim.model, sim.data
    lo, hi = bounds(sim, name)
    center = (lo + hi) / 2
    center[2] += min(0.006, (hi[2] - lo[2]) * 0.18)
    rotation = geo.rotation()
    tcp = data.site_xpos[geo.site].copy()
    grip = []
    obs = []
    pads = []
    for j in range(model.ngeom):
        n = model.geom_id2name(j) or ""
        if not (model.geom_contype[j] or model.geom_conaffinity[j]):
            continue
        r = data.geom_xmat[j].reshape(3, 3)
        c = data.geom_xpos[j] + r @ model.geom_aabb[j, :3]
        h = model.geom_aabb[j, 3:]
        if n.startswith("gripper0_"):
            grip.append((rotation.T @ (c - tcp), rotation.T @ r, h.copy()))
            if "_pad_collision" in n:
                pads.append(rotation.T @ (c - tcp))
        elif (
            model.geom_type[j] == 6
            and not n.startswith((name + "_", "robot0_"))
            and c[2] + (abs(r) @ h)[2] > lo[2] + 0.005
            and np.linalg.norm(c[:2] - center[:2]) < 0.4
        ):
            obs.append((c, r, h.copy()))
    axis = pads[0] - pads[1]
    assert abs(axis[0]) / np.linalg.norm(axis) > 0.98
    corners = tuple(np.array([v[k] for v in obs]) for k in range(3)) if obs else None

    def clearance(pos, ori):
        if corners is None:
            return 0.05
        centers, axes, half = corners
        lowest = 0.05
        for local, rot, size in grip:
            gr = ori @ rot
            gc = pos + ori @ local
            # Separating axes of the two boxes. Positive separation on a face
            # normal certifies clearance; corner-only separations are conservative.
            rel = centers - gc
            a = (
                abs(rel @ gr)
                - size
                - (abs(np.einsum("gji,jk->gik", axes, gr)) * half[:, :, None]).sum(axis=1)
            )
            b = (
                abs(np.einsum("gj,gji->gi", rel, axes))
                - half
                - (abs(np.einsum("gji,jk->gik", axes, gr)) * size).sum(axis=2)
            )
            lowest = min(lowest, float(np.maximum(a.max(axis=1), b.max(axis=1)).min()))
        return lowest

    body = geo.body[name]
    obj_rot = data.body_xmat[body].reshape(3, 3)
    long_axis = int(np.argmax((hi - lo)[:2]))
    best = None
    for angle in np.arange(0, 360, 30):
        x = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle)), 0.0])
        # Horizontal footprint between the open pads. This branch is for flat cartons.
        if abs(x) @ (hi - lo) > 0.078:
            continue
        down = np.array([0.0, 0.0, -1.0])
        straight = np.column_stack([x, np.cross(down, x), down])
        for tilt in [0, -18, 18] if attempt == 0 else [-28, 28, 0]:
            ori = straight @ Rotation.from_euler("y", tilt, degrees=True).as_matrix()
            for off in (0.0, -0.22, 0.22):
                point = center.copy()
                point[long_axis] += off * (hi - lo)[long_axis]
                quality = min(
                    clearance(point + np.array([0.0, 0.0, dz]), ori) for dz in (0, 0.05, 0.10)
                )
                turn = Rotation.from_matrix(ori @ rotation.T).magnitude()
                score = (
                    min(0.022, quality) - 0.0015 * turn - 0.002 * abs(off) - 0.000025 * abs(tilt)
                )
                if best is None or score > best[0]:
                    best = (score, point, ori, quality)
    if best is None:
        return geo.reference(name)
    _, point, ori, _ = best
    return dict(offset=obj_rot.T @ (point - geo.pos(name)), rotation=obj_rot.T @ ori)
