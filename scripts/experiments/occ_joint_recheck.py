"""Two-task SmolVLA experiment. Only change the autonomous cheese donors."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/verified_memory/occ_joint_recheck_20261215"
OLD = ROOT / "results/verified_memory/occ_rescue_transfer_round2_20261210"
BASE = ROOT / "models/smolvla-libero-a24f1f380461"
CHEESE = "occ_libero_goal_06"
SALAD = "occ_libero_object_02"


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def register():
    import numpy as np

    prior = OLD / "registration/sites8"
    manifest = read(prior / "manifest.json")
    records = manifest["records"]
    layouts = [r for r in records if r["task_id"] == CHEESE and r["source"] == "occ_success"]
    assert len(layouts) == 1 and layouts[0]["layout"] == 1
    base_sha = read(OLD / "training/sites8/protocol.json")["base_sha256"]
    for i in (19, 20, 30):
        receipt = OUT / "data" / f"i{i}.json"
        labels = receipt.with_suffix(".npz")
        meta = read(receipt)
        assert meta["success"] and meta["stable"] and meta["teacher_steps"] == 0
        assert meta["task"] == CHEESE and meta["layout"] == i and meta["weight"] == base_sha
        digest = hashlib.sha256(labels.read_bytes()).hexdigest()
        assert digest == meta["npz_sha256"]
        row = dict(
            layouts[0],
            episode=f"cheese_i{i}_s{meta['seed']}_autonomous",
            layout=i,
            path=str(labels),
            receipt=str(receipt),
            episode_controls=meta["steps"],
            sha256=digest,
        )
        records.append(row)
        layouts.append(row)
    for r in records:
        assert (
            r["official_success"]
            and r["no_stitch"]
            and r["source"] in ("libero_demo", "occ_success", "rescue")
        )
        if r["source"] == "rescue":
            assert r["stable"] and not r["native_success"]
            assert hashlib.sha256(Path(r["path"]).read_bytes()).hexdigest() == r["sha256"]
        if r["source"] == "libero_demo":
            assert r["observation_action_offset"] == 1
        else:
            assert r["layout"] not in manifest["heldout_layouts"][r["task_id"]]
    for r in layouts:
        with np.load(r["path"]) as f:
            assert np.flatnonzero(f["mask"].all(1)).tolist() == list(range(8))
    original = read(prior / "draws.json")["rows"]
    plan = [dict(x) for x in original]
    by_window = Counter()
    balance = Counter()
    for draw in plan:
        if draw["task_id"] == CHEESE and draw["source"] == "occ_success":
            w = draw["window"]
            donor = layouts[(by_window[w] + w) % 4]
            draw["episode"] = donor["episode"]
            balance[donor["layout"]] += 1
            by_window[w] += 1
    assert len(plan) == 1024 and sum(balance.values()) == 256
    changed = [i for i in range(1024) if plan[i] != original[i]]
    assert all(original[i] == dict(plan[i], episode=layouts[0]["episode"]) for i in changed)
    masks = {}
    for r in records:
        with np.load(r["path"]) as f:
            masks[r["episode"]] = f["mask"]
    assert all(masks[d["episode"]][d["window"]].all() for d in plan)
    reg = OUT / "registration"
    save(reg / "manifest.json", manifest)
    save(reg / "draws.json", {"rows": plan})
    info = {
        "changed": len(changed),
        "cheese_layouts": balance,
        "cheese_windows": by_window,
        "source_counts": Counter(x["source"] for x in plan),
        "base_sha": base_sha,
    }
    save(reg / "balance.json", info)
    print(info)


if __name__ == "__main__":
    register()
