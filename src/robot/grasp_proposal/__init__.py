"""Shared LIBERO-Occ helpers from the grasp_proposal experiments."""

from __future__ import annotations

from pathlib import Path

from typing import Any

import numpy as np

CAMERA = "agentview"

IMG = 256  # render resolution

NET_IMG = 128  # network input resolution (depth downsampled x0.5)

CLASSES: dict[str, dict[str, Any]] = {
    # radius: horizontal mask radius around the body base (m)
    # zmax: keep visible points below base+zmax (m)
    # symmetric: rotationally symmetric -> angle head unsupervised
    "bowl": dict(radius=0.095, zmax=0.10, symmetric=True),
    "can": dict(radius=0.055, zmax=0.16, symmetric=True),
    "box": dict(radius=0.085, zmax=0.07, symmetric=False),
    "bottle": dict(radius=0.06, zmax=0.25, symmetric=True),
    "mug": dict(radius=0.06, zmax=0.13, symmetric=True),
    "book": dict(radius=0.11, zmax=0.06, symmetric=False),
    "pot": dict(radius=0.08, zmax=0.15, symmetric=True),
    "cup": dict(radius=0.06, zmax=0.08, symmetric=True),
}

LABEL_CLASS = [
    ("akita_black_bowl", "bowl"),
    ("alphabet_soup", "can"),
    ("tomato_sauce", "can"),
    ("bbq_sauce", "bottle"),
    ("ketchup", "bottle"),
    ("salad_dressing", "bottle"),
    ("orange_juice", "can"),
    ("milk", "can"),
    ("cream_cheese", "box"),
    ("butter", "box"),
    ("chocolate_pudding", "cup"),
    ("wine_bottle", "bottle"),
    ("white_yellow_mug", "mug"),
    ("porcelain_mug", "mug"),
    ("black_book", "book"),
    ("moka_pot", "pot"),
]


def class_of(label: str) -> str:
    for pat, cls in LABEL_CLASS:
        if pat in label:
            return cls
    return "can"  # fallback: small upright cylinder params


def render_scene(env: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (depth_flipped float32 metres, tf, inv_tf) for agentview."""
    from robosuite.utils.camera_utils import get_camera_transform_matrix, get_real_depth_map

    _, depth = env.sim.render(camera_name=CAMERA, width=IMG, height=IMG, depth=True)
    depth = get_real_depth_map(env.sim, depth)[::-1].astype(np.float32)
    tf = get_camera_transform_matrix(env.sim, CAMERA, IMG, IMG)
    return depth, tf, np.linalg.inv(tf)


def backproject(depth: np.ndarray, inv_tf: np.ndarray) -> np.ndarray:
    """(H,W) depth -> (H,W,3) world points (validated convention)."""
    h, w = depth.shape
    rows, cols = np.mgrid[0:h, 0:w]
    hom = np.stack([cols * depth, rows * depth, depth, np.ones_like(depth)], 0).reshape(4, -1)
    pts = (inv_tf @ hom).T[:, :3]
    return pts.reshape(h, w, 3)


def object_mask(
    pts: np.ndarray,
    pos: np.ndarray,
    cls: str,
    others: list[np.ndarray] | None = None,
    other_clear: float = 0.06,
) -> np.ndarray:
    """Visible-surface mask of the target object: within the class radius
    of the body xy, above the base, below base+zmax, and not closer to a
    neighbouring object's axis."""
    spec = CLASSES[cls]
    r = np.linalg.norm(pts[:, :, :2] - np.asarray(pos)[:2], axis=2)
    mask = (
        (r < spec["radius"])
        & (pts[:, :, 2] > pos[2] + 0.003)
        & (pts[:, :, 2] < pos[2] + spec["zmax"])
    )
    for op in others or []:
        ro = np.linalg.norm(pts[:, :, :2] - np.asarray(op)[:2], axis=2)
        mask &= ro > other_clear
    return mask


def build_model() -> Any:
    import torch
    import torch.nn as nn

    class GraspProposalNet(nn.Module):
        """depth (B,1,H,W) -> quality/cos2t/sin2t/width maps (same H,W)."""

        def __init__(self) -> None:
            super().__init__()
            self.enc1 = nn.Sequential(  # /2
                nn.Conv2d(1, 32, 9, stride=2, padding=4), nn.ReLU()
            )
            self.enc2 = nn.Sequential(  # /4
                nn.Conv2d(32, 64, 5, stride=2, padding=2), nn.ReLU()
            )
            self.enc3 = nn.Sequential(  # /8
                nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU()
            )
            self.enc4 = nn.Sequential(  # /16
                nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU()
            )
            self.dec3 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.ReLU())
            self.dec2 = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.ReLU())
            self.dec1 = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.ReLU())
            self.head_q = nn.Conv2d(32, 1, 3, padding=1)
            self.head_cos = nn.Conv2d(32, 1, 3, padding=1)
            self.head_sin = nn.Conv2d(32, 1, 3, padding=1)
            self.head_w = nn.Conv2d(32, 1, 3, padding=1)

        def forward(self, x: torch.Tensor):
            e1 = self.enc1(x)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            e4 = self.enc4(e3)
            import torch.nn.functional as F

            d3 = (
                self.dec3(F.interpolate(e4, scale_factor=2, mode="bilinear", align_corners=False))
                + e3
            )
            d2 = (
                self.dec2(F.interpolate(d3, scale_factor=2, mode="bilinear", align_corners=False))
                + e2
            )
            d1 = (
                self.dec1(F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False))
                + e1
            )
            up = F.interpolate(d1, size=x.shape[-2:], mode="bilinear", align_corners=False)
            return (self.head_q(up), self.head_cos(up), self.head_sin(up), self.head_w(up))

    return GraspProposalNet()


class GraspProposer:
    """Propose grasp points from the agentview depth map and execute the
    top-N with the same open/above/descend/close/lift mechanics the skill
    and refiner modes use."""

    def __init__(
        self,
        ckpt_path: str | Path,
        z_policy: dict[str, str] | None = None,
        device: str | None = None,
    ) -> None:
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model()
        state = torch.load(ckpt_path, map_location=self.device)
        self.model.load_state_dict(state["model"] if "model" in state else state)
        self.model.to(self.device).eval()
        # per-class grasp-height convention; "surf" = depth surface z,
        # "base" = table-estimate + 0.02 (skill convention)
        self.z_policy = dict(z_policy or {})
        meta = state.get("meta", {}) if isinstance(state, dict) else {}
        self.z_policy = {**meta.get("z_policy", {}), **self.z_policy}

    def quality_map(self, depth: np.ndarray) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            d = torch.from_numpy(depth[None, None].astype(np.float32)).to(self.device)
            d = F.interpolate(d, size=(NET_IMG, NET_IMG), mode="bilinear", align_corners=False)
            q, cos, sin, w = self.model(torch.clamp(d / 2.0, 0.0, 1.2))
            q = torch.sigmoid(q)
            q = F.interpolate(q, size=depth.shape, mode="bilinear", align_corners=False)
        return q[0, 0].cpu().numpy()

    def propose(self, env: Any, backend: Any, label: str, nms_px: int = 6) -> dict:
        """Rank candidate pixels by quality inside the target's visible
        mask. Returns quality map, mask, candidates (pixel + xyz), and
        the scene geometry needed to execute them."""
        pos = backend.get_object_pose(label)
        if pos is None:
            return {"error": "not found", "candidates": []}
        pos = np.asarray(pos, dtype=np.float64)
        cls = class_of(label)
        depth, tf, inv_tf = render_scene(env)
        pts = backproject(depth, inv_tf)
        others = []
        for o in backend.list_objects():
            if o == label:
                continue
            op = backend.get_object_pose(o)
            if op is not None:
                others.append(np.asarray(op))
        mask = object_mask(pts, pos, cls, others)
        q = self.quality_map(depth)
        qm = np.where(mask, q, -1.0)

        cands = []
        work = qm.copy()
        for _ in range(64):
            idx = int(np.argmax(work))
            r, c = divmod(idx, work.shape[1])
            if work[r, c] < 0:
                break
            cands.append(
                {
                    "row": int(r),
                    "col": int(c),
                    "quality": float(q[r, c]),
                    "xyz": [float(v) for v in pts[r, c]],
                }
            )
            r0, r1 = max(0, r - nms_px), min(work.shape[0], r + nms_px + 1)
            c0, c1 = max(0, c - nms_px), min(work.shape[1], c + nms_px + 1)
            work[r0:r1, c0:c1] = -1.0
        # table height estimate: annulus around the object base
        rr = np.linalg.norm(pts[:, :, :2] - pos[:2], axis=2)
        band = (rr > CLASSES[cls]["radius"] + 0.02) & (rr < CLASSES[cls]["radius"] + 0.10)
        table_z = float(np.median(pts[:, :, 2][band])) if band.any() else float(pos[2])
        return {
            "candidates": cands,
            "quality": q,
            "mask": mask,
            "pos": pos,
            "cls": cls,
            "table_z": table_z,
            "n_mask_px": int(mask.sum()),
        }

    def grasp(
        self,
        backend: Any,
        env: Any,
        label: str,
        n_attempts: int = 3,
        z_policy: str | None = None,
        rng_seed: int = 0,
    ) -> dict:
        """propose -> execute top-N. Same result-dict shape as
        LiberoRefiner.grasp so the backend gate can swap modes."""
        prop = self.propose(env, backend, label)
        if not prop["candidates"]:
            return {
                "success": False,
                "actor": label,
                "attempts": [],
                "ranking": [],
                "carried": False,
                "error": prop.get("error", "no candidates"),
                "n_mask_px": prop.get("n_mask_px", 0),
            }
        cls = prop["cls"]
        policy = z_policy or self.z_policy.get(cls, "base")
        attempts = []
        carried = False
        for cand in prop["candidates"][:n_attempts]:
            x, y, z_surf = cand["xyz"]
            z = z_surf if policy == "surf" else prop["table_z"] + 0.02
            backend._grasped_body = label
            backend.set_gripper(open=True)
            backend.move_to([x, y, z + 0.08, 0, 0, 0, 1])
            backend.move_to([x, y, z, 0, 0, 0, 1])
            backend.set_gripper(open=False)
            lift = backend.lift(dz=0.08)
            carried = bool(lift.get("carried"))
            attempts.append(
                {
                    "quality": round(cand["quality"], 3),
                    "pixel": [cand["row"], cand["col"]],
                    "z_policy": policy,
                    "z": round(float(z), 4),
                    "carried": carried,
                }
            )
            if carried:
                break
        if carried:
            backend._grasped_label = label
        return {
            "success": carried,
            "actor": label,
            "ranking": [{"quality": round(c["quality"], 3)} for c in prop["candidates"][:6]],
            "attempts": attempts,
            "carried": carried,
            "proposal": True,
            "z_policy": policy,
            "n_mask_px": prop["n_mask_px"],
        }
