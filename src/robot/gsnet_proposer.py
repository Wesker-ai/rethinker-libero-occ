"""Shared LIBERO-Occ helpers from the gsnet_proposer experiments."""

from __future__ import annotations

import os

import sys

from pathlib import Path

from typing import Any

import numpy as np

from loguru import logger

GSNET_ROOT = Path(os.environ.get("GSNET_ROOT", str(Path.home() / "code" / "graspnet-baseline")))

GSNET_CHECKPOINT = Path(os.environ.get("GSNET_CHECKPOINT", str(GSNET_ROOT / "checkpoint-rs.tar")))

_FLIP = np.diag([1.0, -1.0, -1.0])  # OpenGL -> OpenCV camera frame

WS_XY = 0.45

WS_Z_LO, WS_Z_HI = -0.05, 0.60

_NET = None

_PRED_DECODE = None


def _load_net():
    """Lazy-load GSNet once per process (spawn workers each load their own)."""
    global _NET, _PRED_DECODE
    if _NET is not None:
        return _NET, _PRED_DECODE
    import torch

    for sub in ("models", "dataset", "utils", "pointnet2", "knn"):
        p = str(GSNET_ROOT / sub)
        if p not in sys.path:
            sys.path.append(p)
    if str(GSNET_ROOT) not in sys.path:
        sys.path.insert(0, str(GSNET_ROOT))
    from graspnet import GraspNet, pred_decode

    net = GraspNet(
        input_feature_dim=0,
        num_view=300,
        num_angle=12,
        num_depth=4,
        cylinder_radius=0.05,
        hmin=-0.02,
        hmax_list=[0.01, 0.02, 0.03, 0.04],
        is_training=False,
    )
    ckpt = torch.load(GSNET_CHECKPOINT, map_location="cpu", weights_only=False)
    net.load_state_dict(ckpt["model_state_dict"])
    net.cuda().eval()
    _NET, _PRED_DECODE = net, pred_decode
    logger.info("GsnetProposer: loaded {} (epoch {})", GSNET_CHECKPOINT, ckpt.get("epoch"))
    return _NET, _PRED_DECODE


def _head_camera(env: Any) -> Any:
    cameras = env.cameras
    names = list(cameras.static_camera_name)
    return cameras.static_camera_list[names.index("head_camera")]


def _observer_camera(env: Any) -> Any | None:
    """Fixed overhead scene camera with an unobstructed table view.

    The head camera's view of SHORT objects is blocked by the home-pose
    arm (panda_link5 eats the rays, verified by raycast dumps); tall
    objects poke above the arm silhouette but cans do not. The observer
    camera (0, 0.23, 1.33, looking down at the table) always sees them.
    """
    return getattr(env.cameras, "observer_camera", None)


def _world_points_cv(env: Any, camera: str = "head") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Point cloud in the OpenCV camera frame.

    Returns (points_cv [M,3], extrinsic [3,4], model_matrix [4,4]).
    """
    if camera == "observer":
        cam = _observer_camera(env)
        if cam is None:
            raise RuntimeError("env has no observer_camera")
    else:
        cam = _head_camera(env)
    # sync actor poses to the renderer first: stack_scene spawns/teleports
    # happen after the env's last render, and take_picture() on a stale
    # render state silently drops the spawned actors (observer-fallback
    # proposals landed on the can/pot instead of the spawned occluder)
    scene = getattr(env, "scene", None)
    if scene is not None:
        scene.update_render()
    cam.take_picture()
    pos = cam.get_picture("Position")[..., :3].reshape(-1, 3)
    valid = (pos[:, 2] < -0.05) & (pos[:, 2] > -2.5)
    pts_cv = pos[valid] * np.array([1.0, -1.0, -1.0])
    return (
        pts_cv.astype(np.float64),
        np.asarray(cam.get_extrinsic_matrix(), dtype=np.float64),
        np.asarray(cam.get_model_matrix(), dtype=np.float64),
    )


def _workspace_crop(pts_cv: np.ndarray, model: np.ndarray, pivot_w: np.ndarray) -> np.ndarray:
    """Drop camera-frame points outside the workspace box around ``pivot_w``.

    Pivot is the target actor's world position; the box is WS_XY in x/y and
    [WS_Z_LO, WS_Z_HI] above it, which keeps the table and objects but
    removes floor, walls and the robot base.
    """
    rot_w = model[:3, :3] @ _FLIP
    t_w = model[:3, 3]
    pts_w = pts_cv @ rot_w.T + t_w
    m = (
        (np.abs(pts_w[:, 0] - pivot_w[0]) <= WS_XY)
        & (np.abs(pts_w[:, 1] - pivot_w[1]) <= WS_XY)
        & (pts_w[:, 2] >= pivot_w[2] + WS_Z_LO)
        & (pts_w[:, 2] <= pivot_w[2] + WS_Z_HI)
    )
    return pts_cv[m]


def propose_grasps(
    env: Any,
    actor: Any,
    top_k: int = 4,
    crop_xy: float = 0.12,
    num_point: int = 20000,
    min_world_down: float = 0.5,
    max_width: float = 0.09,
    target_radius: float = 0.05,
    min_target_points: int = 20,
    clearance_fn: Any | None = None,
    rng: np.random.Generator | None = None,
) -> list[dict[str, Any]]:
    """Score GSNet grasp proposals near ``actor``; return top_k dicts.

    Each proposal: ``point_world`` (grasp centre), ``approach_world``
    (unit approach direction), ``yaw_world`` (approach azimuth),
    ``score``, ``width``, ``depth``, plus the raw camera-frame rotation
    (``rot_cv``) for the stage-2 refiner. Filtered to downward-ish
    approaches (world approach z < -min_world_down), gripper width, and
    optional neighbourhood clearance via ``clearance_fn(point_world)``.
    """
    net, pred_decode = _load_net()
    import torch

    rng = rng or np.random.default_rng(0)
    pts_cv, extr_gl, model = _world_points_cv(env)
    actor_w = np.asarray(actor.get_pose().p, dtype=np.float64)
    # sapien get_extrinsic_matrix() is already OpenCV (world -> cam,
    # z forward): no flip needed here.
    actor_cv = extr_gl[:3, :3] @ actor_w + extr_gl[:3, 3]
    pts_cv = _workspace_crop(pts_cv, model, actor_w)

    def _crop(pc, ac):
        dx = pc[:, 0] - ac[0]
        dy = pc[:, 1] - ac[1]
        dz = pc[:, 2] - ac[2]
        return pc[(dx * dx + dy * dy < crop_xy * crop_xy) & (dz > -0.05) & (dz < 0.3)]

    def _usable(pc, ac):
        """Crop must contain the target itself, not just >=200 points near
        the anchor ray. With randomcam the head camera often misses short
        targets entirely; the bare count gate then passes on arm/table
        points and GSNet confidently proposes grasps on the wrong surface
        at a fixed offset (standalone eval: tight ~8-10cm clusters). Target
        surfaces sit within ~4cm of the actor origin, so require enough
        points within target_radius of the anchor."""
        if len(pc) < 200:
            return False
        d = pc - ac
        near = int((np.einsum("ij,ij->i", d, d) < target_radius * target_radius).sum())
        return near >= min_target_points

    pts = _crop(pts_cv, actor_cv)
    cam_used = "head"
    if not _usable(pts, actor_cv) and _observer_camera(env) is not None:
        # Head camera blocked by the home-pose arm (short targets): fall
        # back to the fixed overhead observer camera.
        pts_cv, extr_gl, model = _world_points_cv(env, camera="observer")
        actor_cv = extr_gl[:3, :3] @ actor_w + extr_gl[:3, 3]
        pts_cv = _workspace_crop(pts_cv, model, actor_w)
        pts = _crop(pts_cv, actor_cv)
        cam_used = "observer"

        if _usable(pts, actor_cv):
            logger.info("GsnetProposer: head camera blocked, using observer camera")
    if not _usable(pts, actor_cv):
        logger.warning(
            "GsnetProposer: target not in {} cloud ({} crop points); no proposals",
            cam_used,
            len(pts),
        )
        return []
    idx = rng.choice(len(pts), num_point, replace=len(pts) < num_point)
    cloud = torch.from_numpy(pts[idx][None].astype(np.float32)).cuda()
    with torch.no_grad():
        gg = pred_decode(net({"point_clouds": cloud}))
    raw = gg[0].cpu().numpy().astype(np.float64)  # (N,17) in cv frame
    if len(raw) == 0:
        return []

    rot_w = model[:3, :3] @ _FLIP  # cv -> world rotation
    t_w = model[:3, 3]
    out: list[dict[str, Any]] = []
    for g in raw:
        score, width, depth = float(g[0]), float(g[1]), float(g[3])
        rot_cv = g[4:13].reshape(3, 3)
        t_cv = g[13:16]
        approach_w = rot_w @ rot_cv[:, 0]
        n = float(np.linalg.norm(approach_w))
        if n < 1e-6:
            continue
        approach_w /= n
        if approach_w[2] > -min_world_down:
            continue  # not a downward-ish approach; execution is top-down
        if not (0.01 <= width <= max_width):
            continue
        point_w = rot_w @ t_cv + t_w
        prop = {
            "camera": cam_used,
            "point_world": point_w,
            "approach_world": approach_w,
            "yaw_world": float(np.arctan2(approach_w[1], approach_w[0])),
            "score": score,
            "width": width,
            "depth": depth,
            "rot_cv": rot_cv,
        }
        if clearance_fn is not None and clearance_fn(point_w) < 0.02:
            continue
        out.append(prop)
    out.sort(key=lambda p: -p["score"])
    return out[:top_k]
