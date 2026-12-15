"""Shared LIBERO-Occ helpers from the libero_refiner experiments."""

from __future__ import annotations

import importlib.util

from pathlib import Path

from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]

_TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train_grasp_refiner.py"

VIEWS = ["agentview"]


def _load_train_module() -> Any:
    spec = importlib.util.spec_from_file_location("train_grasp_refiner", _TRAIN_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def render_patch(env: Any, camera: str, point: np.ndarray) -> np.ndarray:
    """Same 64x64 uint16-mm patch the collector renders."""
    from robosuite.utils.camera_utils import (
        get_camera_transform_matrix,
        get_real_depth_map,
        project_points_from_world_to_camera,
    )

    _rgb, depth = env.sim.render(camera_name=camera, width=256, height=256, depth=True)
    depth = get_real_depth_map(env.sim, depth)[::-1]
    tf = get_camera_transform_matrix(env.sim, camera, 256, 256)
    uv = project_points_from_world_to_camera(
        np.asarray(point, dtype=np.float64)[None], tf, 256, 256
    )[0]
    col, row = int(round(float(uv[0]))), int(round(float(uv[1])))
    h = 32
    canvas = np.full((64, 64), 2000, dtype=np.uint16)
    r0, r1, c0, c1 = row - h, row + h, col - h, col + h
    sr0, sr1 = max(0, r0), min(256, r1)
    sc0, sc1 = max(0, c0), min(256, c1)
    if sr1 > sr0 and sc1 > sc0:
        patch = np.clip(depth * 1000.0, 0, 2000).astype(np.uint16)
        canvas[sr0 - r0 : sr0 - r0 + (sr1 - sr0), sc0 - c0 : sc0 - c0 + (sc1 - sc0)] = patch[
            sr0:sr1, sc0:sc1
        ]
    return canvas


class LiberoRefiner:
    """Rerank top-down grasp candidates with a trained RefinerNet and
    apply gated dxy+dz residual nudges."""

    def __init__(
        self, ckpt_path: str | Path, gate_tau: float = 0.25, device: str | None = None
    ) -> None:
        import torch

        self._tm = _load_train_module()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._tm.RefinerNet()
        state = torch.load(ckpt_path, map_location=self.device)
        self.model.load_state_dict(state["model"] if "model" in state else state)
        self.model.to(self.device).eval()
        self.gate_tau = gate_tau

    def score(
        self,
        env: Any,
        pos: np.ndarray,
        label: str,
        cands: list[list[float]],
        near_dists: list[float],
        patches: np.ndarray | None = None,
    ) -> list[dict]:
        """Score candidates; returns per-candidate hold_p/gate_p/res.

        Single-view (agentview) scoring: one patch per scene, shared by
        all candidates — the candidate discrimination comes from the
        geometry features.
        """
        import torch

        if patches is None:
            patches = np.stack([render_patch(env, cam, pos) for cam in VIEWS])
        rec_target = "can" if "soup" in label or "sauce" in label else label
        out = []
        with torch.no_grad():
            for ci, xyz in enumerate(cands):
                rec = {
                    "source": "mc",
                    "target": rec_target,
                    "rel_xy": [xyz[0] - pos[0], xyz[1] - pos[1]],
                    "rel_z": xyz[2] - pos[2],
                    "target_dis": 0.0,
                    "gripper_pos": 1.0,
                    "near_dist": near_dists[ci],
                    "gsnet_score": 0.0,
                    "gsnet_width": 0.0,
                    # see collect_libero_refiner.py: afford_score slot
                    # carries |rel_xy| (14-dim contract preserved)
                    "afford_score": float(np.linalg.norm([xyz[0] - pos[0], xyz[1] - pos[1]])),
                    "cpid": 0,
                }
                feat = torch.tensor(self._tm._feat(rec), dtype=torch.float32)[None].to(self.device)
                patch = torch.from_numpy(patches[0].astype(np.float32) / 500.0)[None, None].to(
                    self.device
                )
                logit, res, gate_logit = self.model(patch, feat)
                out.append(
                    {
                        "grasp_xyz": list(xyz),
                        "hold_p": float(torch.sigmoid(logit)[0]),
                        "gate_p": float(torch.sigmoid(gate_logit)[0]),
                        "res": [float(v_) for v_ in res[0]],
                    }
                )
        return out

    def grasp(
        self,
        backend: Any,
        env: Any,
        label: str,
        per_scene: int = 32,
        n_attempts: int = 4,
        gate_tau: float | None = None,
        rng_seed: int = 0,
    ) -> dict:
        """Candidate grid -> rerank -> gated residual -> execute top-N."""
        tau = self.gate_tau if gate_tau is None else gate_tau
        pos = backend.get_object_pose(label)
        if pos is None:
            return {"success": False, "actor": label, "error": "not found"}
        pos = np.asarray(pos, dtype=np.float64)
        rng = np.random.default_rng(rng_seed)
        offs = [-0.045, -0.03, -0.015, 0.0, 0.015, 0.03, 0.045]
        grid = [
            [pos[0] + dx, pos[1] + dy, pos[2] + 0.02 + dz]
            for dx in offs
            for dy in offs
            for dz in (0.0, 0.02)
        ]
        idx = rng.choice(len(grid), size=min(per_scene, len(grid)), replace=False)
        cands = [grid[i] for i in idx]
        others = [o for o in backend.list_objects() if o != label]
        near = [
            min(
                (
                    float(
                        np.linalg.norm(
                            np.asarray(backend.get_object_pose(o) or (pos + 9.0))[:2]
                            - np.asarray(c[:2])
                        )
                    )
                    for o in others
                ),
                default=0.3,
            )
            for c in cands
        ]
        patches = np.stack([render_patch(env, cam, pos) for cam in VIEWS])
        scored = self.score(env, pos, label, cands, near, patches)
        scored.sort(key=lambda s: -s["hold_p"])

        attempts = []
        carried = False
        residual_triggered = 0
        for s in scored[:n_attempts]:
            xyz = list(s["grasp_xyz"])
            used_res = False
            delta = None
            if s["gate_p"] > tau:
                dxy = np.clip(s["res"][:2], -0.03, 0.03)
                dz = float(np.clip(s["res"][2], -0.02, 0.02))
                xyz = [xyz[0] + float(dxy[0]), xyz[1] + float(dxy[1]), xyz[2] + dz]
                used_res = True
                residual_triggered += 1
                delta = {"dxy": [float(v) for v in dxy], "dz": dz, "dyaw_ignored": s["res"][3]}
            backend._grasped_body = label
            backend.set_gripper(open=True)
            backend.move_to([xyz[0], xyz[1], xyz[2] + 0.08, 0, 0, 0, 1])
            backend.move_to(list(xyz) + [0, 0, 0, 1])
            backend.set_gripper(open=False)
            lift = backend.lift(dz=0.08)
            carried = bool(lift.get("carried"))
            attempts.append(
                {
                    "hold_p": round(s["hold_p"], 3),
                    "gate_p": round(s["gate_p"], 3),
                    "residual": used_res,
                    "delta": delta,
                    "carried": carried,
                }
            )
            if carried:
                break
        return {
            "success": carried,
            "actor": label,
            "ranking": [
                {"hold_p": round(s["hold_p"], 3), "gate_p": round(s["gate_p"], 3)}
                for s in scored[:6]
            ],
            "attempts": attempts,
            "residual_triggered": residual_triggered,
            "carried": carried,
        }
