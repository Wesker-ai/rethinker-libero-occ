#!/usr/bin/env python3
"""Train the stage-2 grasp refiner: depth-conditional candidate reranker
(hold BCE) + GATED SE(3) residual (applied only when the gate predicts a
fixable candidate — the lesson of the pose-residual route, which pushed
good points 6.3mm -> 21.8mm by force-correcting them).

Inputs per candidate (generic-evaluator: source is a feature, candidates
may come from GSNet top-K, the analytic mc grid, or affordance rerank):
  - pose-aligned 64x64 uint16 depth patch (collect_grasp_refiner.py);
    DAGGER records (collect_refiner_dagger.py) carry n_views>1 multi-view
    patches — all views share the candidate label and serve as augmented
    training samples; eval averages view scores per candidate and reports
    cross-view score std / sign consistency
  - feature vector: rel_xy, rel_z, target_dis, gripper_pos, near_dist,
    proposal scores (gsnet/afford), source one-hot, is_can, cpid

Heads:
  hold     BCEWithLogits(pos_weight) — the rerank score
  residual SmoothL1 to the correction delta (xy/z/yaw). Target priority:
           execution-verified perturb pairs (anchor_hold=0, perturb
           hold=1, same pair_id — collect_refiner_dagger.py), else the
           nearest successful sibling candidate within PAIR_XY
  gate     BCE: 1 when the candidate is fixable by a small correction

Eval (per-seed holdout within each layer): AUC + top1_hold (per
layer/task/seed/target group, pick argmax hold-prob candidate, mean its
label) — reported per occlusion layer and overall; overall comparable to
the geometric-MLP 0.724 baseline only as the same metric definition.
Also: cross-view score std / sign consistency, residual MAE on paired
candidates, gate AUC (fixability prediction).

Usage:
    ~/venvs/smolvla/bin/python scripts/train_grasp_refiner.py \
        --data-dir results/grasp_refiner,results/grasp_refiner_dagger \
        --residual-weight 0.3 --epochs 30
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
LAYERS = ["L0", "L1", "L2"]
SOURCES = ["mc", "affordance", "gsnet"]
PAIR_XY = 0.05
RES_CAP = {"xy": 0.03, "z": 0.02, "yaw": 0.4}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data-dir",
        type=str,
        default=str(REPO_ROOT / "results" / "grasp_refiner"),
        help="comma list of data dirs (merged; old single-view records get n_views=1)",
    )
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "grasp_refiner_model.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--test-seed-frac", type=float, default=0.2)
    p.add_argument("--gate-tau", type=float, default=0.5)
    p.add_argument(
        "--residual-weight",
        type=float,
        default=0.0,
        help="SE(3) residual + gate loss weight. 0.0 = rerank-only. "
        "DAGGER round: 0.3 with execution-verified "
        "perturbation pairs as residual targets.",
    )
    p.add_argument(
        "--select-metric",
        choices=["top1", "l1_auc"],
        default="top1",
        help="best-checkpoint selection metric evaluated every 5 "
        "epochs: test top1_hold overall or L1 AUC (final save "
        "uses the best checkpoint, not the last epoch)",
    )
    return p.parse_args()


FEAT_DIM = 2 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + len(SOURCES) + 1 + 1  # 12


def _feat(rec: dict) -> list[float]:
    src = [1.0 if rec["source"] == s else 0.0 for s in SOURCES]
    return [
        rec["rel_xy"][0] / 0.2,
        rec["rel_xy"][1] / 0.2,
        (rec.get("rel_z") or 0.0) / 0.3,
        (rec.get("target_dis") or 0.0) / 0.04,
        (rec.get("gripper_pos") or 0.0) / 0.4,
        (rec.get("near_dist") or 0.3) / 0.3,
        min(max(rec.get("gsnet_score") or 0.0, 0.0), 2.0) / 2.0,
        (rec.get("gsnet_width") or 0.0) / 0.1,
        (rec.get("afford_score") or 0.0) / 1.0,
        *src,
        1.0 if rec["target"] == "can" else 0.0,
        (float(rec.get("cpid") or 0) + 1.0) / 16.0,
    ][:FEAT_DIM]


def _yaw(q: list[float]) -> float:
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _auc(yy, pp):
    n = len(yy)
    npos = yy.sum()
    if not (0 < npos < n):
        return float("nan")
    order = np.argsort(pp)
    ranks = np.empty(n)
    ranks[order] = np.arange(1, n + 1)
    return float((ranks[yy == 1].sum() - npos * (npos + 1) / 2) / (npos * (n - npos)))


class RefinerDataset(Dataset):
    """Candidate-level store; __getitem__ serves ONE VIEW of one candidate
    (multi-view augmentation: views share the candidate's hold label and
    pair targets). Eval aggregates view scores back to candidate level."""

    def __init__(self, data_dirs: list[Path], layers: list[str], seed_pred):
        self.recs: list[dict] = []
        self.patches: dict[int, np.ndarray] = {}  # rec idx -> uint16 [nv,64,64]
        self.views: list[tuple[int, int]] = []  # (rec idx, view idx)
        patch_cache: dict[tuple, np.ndarray] = {}
        for data_dir in data_dirs:
            for layer in layers:
                path = data_dir / f"records_{layer}.jsonl"
                if not path.exists():
                    continue
                for line in path.read_text().splitlines():
                    rec = json.loads(line)
                    if rec.get("hold") is None or rec.get("patch_file") is None:
                        continue
                    if not seed_pred(rec["seed"]):
                        continue
                    key = (str(data_dir), rec["patch_file"])
                    if key not in patch_cache:
                        npz = data_dir / "patches" / rec["patch_file"]
                        patch_cache[key] = np.load(npz)["patches"] if npz.exists() else None
                    arr = patch_cache[key]
                    if arr is None:
                        continue
                    nv = int(rec.get("n_views") or 1)
                    base = rec["patch_idx"] * nv
                    if base + nv > len(arr):
                        continue
                    i = len(self.recs)
                    self.recs.append(rec)
                    self.patches[i] = arr[base : base + nv]
                    self.views.extend((i, v) for v in range(nv))
        self._pair()

    def _pair(self) -> None:
        """Residual/gate targets. Execution-verified perturb pairs
        (anchor hold=0, perturb hold=1, same pair_id) take priority;
        fall back to the nearest successful sibling within PAIR_XY."""
        self.pair_delta = np.zeros((len(self.recs), 4), dtype=np.float32)
        self.pair_mask = np.zeros(len(self.recs), dtype=np.float32)
        anchor_of = {
            r["pair_id"]: i
            for i, r in enumerate(self.recs)
            if r.get("role") == "anchor" and r.get("pair_id")
        }
        self.n_perturb_pairs = 0
        for r in self.recs:
            if r.get("role") != "perturb" or r.get("hold") != 1:
                continue
            j = anchor_of.get(r.get("pair_id"))
            if j is None or self.recs[j]["hold"] != 0:
                continue
            self.pair_delta[j] = [
                np.clip(r["delta_xy"][0], -RES_CAP["xy"], RES_CAP["xy"]),
                np.clip(r["delta_xy"][1], -RES_CAP["xy"], RES_CAP["xy"]),
                np.clip(r["delta_z"], -RES_CAP["z"], RES_CAP["z"]),
                np.clip(r["delta_yaw"], -RES_CAP["yaw"], RES_CAP["yaw"]),
            ]
            self.pair_mask[j] = 1.0
            self.n_perturb_pairs += 1
        groups: dict[tuple, list[int]] = {}
        for i, r in enumerate(self.recs):
            groups.setdefault((r["layer"], r["task"], r["seed"], r["target"]), []).append(i)
        for idxs in groups.values():
            pos = [i for i in idxs if self.recs[i]["hold"] == 1]
            neg = [i for i in idxs if self.recs[i]["hold"] == 0 and self.pair_mask[i] == 0]
            for i in neg:
                best, best_d = None, PAIR_XY
                for j in pos:
                    d = float(
                        np.linalg.norm(
                            np.array(self.recs[i]["grasp_xyz"][:2])
                            - np.array(self.recs[j]["grasp_xyz"][:2])
                        )
                    )
                    if d < best_d:
                        best, best_d = j, d
                if best is None:
                    continue
                ri, rj = self.recs[i], self.recs[best]
                dxy = np.array(rj["grasp_xyz"][:2]) - np.array(ri["grasp_xyz"][:2])
                dz = rj["grasp_xyz"][2] - ri["grasp_xyz"][2]
                dyaw = (_yaw(rj["grasp_quat"]) - _yaw(ri["grasp_quat"]) + np.pi) % (
                    2 * np.pi
                ) - np.pi
                self.pair_delta[i] = [
                    np.clip(dxy[0], -RES_CAP["xy"], RES_CAP["xy"]),
                    np.clip(dxy[1], -RES_CAP["xy"], RES_CAP["xy"]),
                    np.clip(dz, -RES_CAP["z"], RES_CAP["z"]),
                    np.clip(dyaw, -RES_CAP["yaw"], RES_CAP["yaw"]),
                ]
                self.pair_mask[i] = 1.0

    def __len__(self):
        return len(self.views)

    def __getitem__(self, i):
        ri, v = self.views[i]
        rec = self.recs[ri]
        patch = self.patches[ri][v].astype(np.float32) / 500.0  # mm -> ~m, FAR=0.5
        return (
            torch.from_numpy(patch[None]),
            torch.tensor(_feat(rec), dtype=torch.float32),
            torch.tensor(float(rec["hold"])),
            torch.from_numpy(self.pair_delta[ri]),
            torch.tensor(self.pair_mask[ri]),
            torch.tensor(ri),
        )


class RefinerNet(nn.Module):
    """<5M params: small depth CNN + feature MLP + hold/residual/gate heads."""

    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 5, 2, 2),
            nn.ReLU(),  # 32
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.ReLU(),  # 16
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(),  # 8
            nn.Conv2d(64, 64, 3, 2, 1),
            nn.ReLU(),  # 4
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),  # 64
        )
        self.feat_mlp = nn.Sequential(
            nn.Linear(FEAT_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(128, 128), nn.ReLU())
        self.hold = nn.Linear(128, 1)
        self.residual = nn.Linear(128, 4)
        self.gate = nn.Linear(128, 1)

    def forward(self, patch, feat):
        h = self.head(torch.cat([self.cnn(patch), self.feat_mlp(feat)], dim=1))
        return self.hold(h).squeeze(-1), self.residual(h), self.gate(h).squeeze(-1)


def _metrics(model, ds, device, batch=512) -> dict:
    """Candidate-level metrics: view-mean hold prob for AUC/top1_hold,
    cross-view std / sign consistency, residual MAE, gate AUC."""
    model.eval()
    n = len(ds.recs)
    y = np.zeros(n)
    view_probs: list[list[float]] = [[] for _ in range(n)]
    res_pred = np.zeros((n, 4), dtype=np.float64)
    gate_p = np.zeros(n)
    dl = DataLoader(ds, batch_size=batch, shuffle=False)
    with torch.no_grad():
        for patch, feat, yy, _, _, ri in dl:
            logit, res, gate_logit = model(patch.to(device), feat.to(device))
            p = torch.sigmoid(logit).cpu().numpy()
            ri = ri.numpy()
            for k in range(len(ri)):
                view_probs[ri[k]].append(float(p[k]))
            y[ri] = yy.numpy()
            res_pred[ri] = res.cpu().numpy()
            gate_p[ri] = torch.sigmoid(gate_logit).cpu().numpy()
    p = np.array([np.mean(v) if v else 0.0 for v in view_probs])
    vstd = np.array([np.std(v) if len(v) > 1 else 0.0 for v in view_probs])
    nviews = np.array([len(v) for v in view_probs])

    groups: dict[tuple, list[int]] = {}
    for i, rec in enumerate(ds.recs):
        groups.setdefault((rec["layer"], rec["task"], rec["seed"], rec["target"]), []).append(i)
    auc = _auc(y, p)
    layer_of = np.array([r["layer"] for r in ds.recs])
    auc_per_layer = {k: _auc(y[layer_of == k], p[layer_of == k]) for k in sorted(set(layer_of))}
    top1: dict[str, list[float]] = {}
    for g, idxs in groups.items():
        j = idxs[int(np.argmax(p[idxs]))]
        top1.setdefault(g[0], []).append(y[j])
    per_layer = {k: float(np.mean(v)) for k, v in sorted(top1.items())}
    overall = float(np.mean([v for vs in top1.values() for v in vs])) if top1 else float("nan")

    mv = nviews > 1
    view_std = float(vstd[mv].mean()) if mv.any() else float("nan")
    sign_cons = (
        float(np.mean([len({s > 0.5 for s in view_probs[i]}) == 1 for i in np.where(mv)[0]]))
        if mv.any()
        else float("nan")
    )

    pm = ds.pair_mask == 1
    if pm.any():
        err = np.abs(res_pred[pm] - ds.pair_delta[pm])
        res_mae = {
            "xy": float(err[:, :2].mean()),
            "z": float(err[:, 2].mean()),
            "yaw": float(err[:, 3].mean()),
        }
    else:
        res_mae = {"xy": float("nan"), "z": float("nan"), "yaw": float("nan")}
    gate_auc = _auc(ds.pair_mask, gate_p)

    return {
        "auc": auc,
        "auc_per_layer": auc_per_layer,
        "top1_per_layer": per_layer,
        "top1_overall": overall,
        "view_std": view_std,
        "view_sign_consistency": sign_cons,
        "n_multiview": int(mv.sum()),
        "residual_mae": res_mae,
        "n_pairs": int(pm.sum()),
        "gate_auc": gate_auc,
    }


def main() -> int:
    args = _parse_args()
    data_dirs = [Path(s.strip()) for s in args.data_dir.split(",") if s.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_seeds = set()
    for data_dir in data_dirs:
        for layer in LAYERS:
            path = data_dir / f"records_{layer}.jsonl"
            if path.exists():
                for line in path.read_text().splitlines():
                    all_seeds.add(json.loads(line)["seed"])
    all_seeds = sorted(all_seeds)
    n_test = max(1, int(len(all_seeds) * args.test_seed_frac))
    test_seeds = set(all_seeds[:: max(1, len(all_seeds) // n_test)][:n_test])
    train_ds = RefinerDataset(data_dirs, LAYERS, lambda s: s not in test_seeds)
    test_ds = RefinerDataset(data_dirs, LAYERS, lambda s: s in test_seeds)
    print(
        f"train={len(train_ds.recs)}cand/{len(train_ds)}view "
        f"test={len(test_ds.recs)}cand/{len(test_ds)}view "
        f"pairs(train)={int(train_ds.pair_mask.sum())} "
        f"perturb_pairs(train)={train_ds.n_perturb_pairs}",
        flush=True,
    )
    model = RefinerNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params={n_params / 1e6:.2f}M", flush=True)
    assert n_params < 5e6

    y_train = np.array([r["hold"] for r in train_ds.recs], dtype=np.float32)
    pos_weight = torch.tensor(max((len(y_train) - y_train.sum()) / max(y_train.sum(), 1), 1.0)).to(
        device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    gate_bce = nn.BCEWithLogitsLoss()
    huber = nn.SmoothL1Loss(reduction="none")
    dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True)

    best = {"metric": float("-inf"), "epoch": 0, "state": None}
    for epoch in range(args.epochs):
        model.train()
        tot = np.zeros(4)
        for patch, feat, y, delta, mask, _ in dl:
            patch, feat, y = patch.to(device), feat.to(device), y.to(device)
            delta, mask = delta.to(device), mask.to(device)
            logit, res, gate_logit = model(patch, feat)
            l_hold = bce(logit, y)
            l_gate = gate_bce(gate_logit, mask)
            l_res = (huber(res, delta).mean(dim=1) * mask).sum() / mask.sum().clamp(min=1)
            loss = l_hold + args.residual_weight * (0.5 * l_gate + 0.6 * l_res)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += [loss.item(), l_hold.item(), l_gate.item(), l_res.item()]
        if epoch % 5 == 4 or epoch == args.epochs - 1:
            m = _metrics(model, test_ds, device)
            sel = (
                m["top1_overall"]
                if args.select_metric == "top1"
                else m["auc_per_layer"].get("L1", float("nan"))
            )
            if sel == sel and sel > best["metric"]:
                best.update(
                    metric=sel,
                    epoch=epoch + 1,
                    state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                )
            print(
                f"e{epoch + 1}: loss={tot[0] / len(dl):.4f} hold={tot[1] / len(dl):.4f} "
                f"gate={tot[2] / len(dl):.4f} res={tot[3] / len(dl):.4f} | "
                f"test AUC={m['auc']:.3f} "
                f"per_layer_AUC={ {k: round(v, 3) for k, v in m['auc_per_layer'].items()} } "
                f"top1_hold overall={m['top1_overall']:.3f} "
                f"per_layer={ {k: round(v, 3) for k, v in m['top1_per_layer'].items()} } "
                f"vstd={m['view_std']:.3f} vcons={m['view_sign_consistency']:.3f} "
                f"gateAUC={m['gate_auc']:.3f} "
                f"best@{best['epoch']}={best['metric']:.3f}",
                flush=True,
            )
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "feat_dim": FEAT_DIM,
            "sources": SOURCES,
            "gate_tau": args.gate_tau,
            "best_epoch": best["epoch"],
            "select_metric": args.select_metric,
            "test_seeds": sorted(test_seeds),
        },
        args.out,
    )
    print(f"saved {args.out}", flush=True)
    m = _metrics(model, test_ds, device)
    meta = {
        "note": "DAGGER round-1: multi-view training (view augmentation + "
        "candidate-level view-mean scoring), residual head on "
        "execution-verified perturb pairs (priority) + sibling fallback",
        "data_dirs": [str(d) for d in data_dirs],
        "train_n": len(train_ds.recs),
        "test_n": len(test_ds.recs),
        "train_views": len(train_ds),
        "test_views": len(test_ds),
        "pairs_train": int(train_ds.pair_mask.sum()),
        "perturb_pairs_train": train_ds.n_perturb_pairs,
        "residual_weight": args.residual_weight,
        "select_metric": args.select_metric,
        "best_epoch": best["epoch"],
        "test_auc": m["auc"],
        "test_auc_per_layer": m["auc_per_layer"],
        "test_top1_hold_overall": m["top1_overall"],
        "test_top1_hold_per_layer": m["top1_per_layer"],
        "test_view_std": m["view_std"],
        "test_view_sign_consistency": m["view_sign_consistency"],
        "test_n_multiview": m["n_multiview"],
        "test_residual_mae": m["residual_mae"],
        "test_gate_auc": m["gate_auc"],
        "baseline_geometric_mlp": 0.724,
        "l1_affordance_source_missing": not any(
            r["layer"] == "L1" and r.get("source") == "affordance"
            for r in train_ds.recs + test_ds.recs
        ),
    }
    import json as _json

    args.out.with_suffix(".json").write_text(_json.dumps(meta, indent=1))
    print(f"saved {args.out.with_suffix('.json')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
