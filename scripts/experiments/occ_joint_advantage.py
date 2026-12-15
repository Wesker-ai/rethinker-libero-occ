"""Success-only, task-specific n-step value proxy. No test or failure action labels."""

from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.occ_joint_recheck import OUT, SALAD, CHEESE, read, save


def features(images, state):
    # Keep each camera and the proprioceptive block at comparable weight.
    cameras = [
        np.asarray(
            Image.fromarray(frame).resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float64
        ).ravel()
        / 255
        for frame in images
    ]
    return np.concatenate([*cameras, state.astype(np.float64)])


def task_scores(episodes):
    # All stored autonomous segments end at official success. A step costs one.
    layouts, x, targets, indices = [], [], [], {}
    for row in episodes:
        with np.load(row["path"], allow_pickle=False) as data:
            n = int(data["mask"].sum())
            assert np.array_equal(data["mask"].ravel(), np.arange(data["mask"].size) < n)
            if "skipped_prefix_controls" in row:
                assert n + row["skipped_prefix_controls"] == row["episode_controls"]
            for w in range(len(data["state"])):
                indices[row["episode"], w] = len(x)
                x.append(features(data["images"][w], data["state"][w]))
                layouts.append(row["layout"])
                targets.append(n - 10 * w)
    x = np.stack(x)
    targets = np.array(targets)
    layouts = np.array(layouts)
    values = []
    for i, layout in enumerate(layouts):
        # Only other physical layouts supply labels and scale factors, even for repeated seeds.
        train = layouts != layout
        scale = x[train].std(axis=0)
        scale[:-8] = np.maximum(scale[:-8], 0.04)
        scale[-8:] = np.maximum(scale[-8:], 0.01)
        e = ((x - x[i]) / scale) ** 2
        dist = e[:, :-8].mean(axis=1) * 2 + e[:, -8:].mean(axis=1)
        neighbors = []
        for other in np.unique(layouts[train]):
            ids = np.flatnonzero(layouts == other)
            j = ids[dist[ids].argmin()]
            neighbors.append((dist[j], float(targets[j])))
        nearest = sorted(neighbors)[:3]
        assert len(nearest) == 3
        values.append(-float(np.mean([n[1] for n in nearest])))
    scores = {}
    for (ep, w), i in indices.items():
        if targets[i] < 10:
            continue
        future = values[indices[ep, w + 5]] if targets[i] > 50 else 0.0
        reward = -float(min(50, targets[i]))
        scores[ep, w] = reward + future - values[i]
    return scores, float(np.mean(np.abs(targets + np.array(values)))), float(np.std(targets))


def register():
    reg = OUT / "registration"
    manifest = reg / "manifest.json"
    rows = read(manifest)["records"]
    plan = read(reg / "draws.json")["rows"]
    annotations = defaultdict(dict)
    audit = {}
    for task in (SALAD, CHEESE):
        pool = [r for r in rows if r["task_id"] == task and r["source"] == "occ_success"]
        scores, mae, spread = task_scores(pool)
        threshold = float(np.quantile(list(scores.values()), 0.6))
        for (ep, idx), score in scores.items():
            annotations[ep][str(idx)] = "positive" if score > threshold else "negative"
        audit[task] = {
            "threshold": threshold,
            "unique": len(scores),
            "positive": sum(s > threshold for s in scores.values()),
            "held_layout_value_mae_steps": mae,
            "return_std_steps": spread,
            "scores": {f"{ep}/{i}": v for (ep, i), v in scores.items()},
        }
    for r in rows:
        if r["source"] == "rescue":
            assert r["stable"] and r["official_success"] and not r["native_success"]
            for slot in plan:
                if slot["episode"] == r["episode"]:
                    annotations[r["episode"]][str(slot["window"])] = "positive"
    rng = np.random.default_rng(121105 + 201)
    exposure = defaultdict(Counter)
    for slot in plan:
        label = (
            "none"
            if slot["source"] == "libero_demo"
            else annotations[slot["episode"]][str(slot["window"])]
        )
        if rng.random() < 0.30:
            label = "none"
        exposure[slot["task_id"]][label] += 1
    save(
        reg / "labels.json",
        {
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "labels": annotations,
            "exposure": exposure,
            "by_task": audit,
        },
    )
    print(dict(exposure))
    print({t: {k: v for k, v in a.items() if k != "scores"} for t, a in audit.items()})


if __name__ == "__main__":
    register()
