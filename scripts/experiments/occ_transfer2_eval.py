"""Paired original-instruction deployment of the two-task experience transfer students."""

import argparse
import fcntl
import json
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/verified_memory/occ_rescue_transfer_round2_20261210"
BASE = ROOT / "models/smolvla-libero-a24f1f380461"
TASKS = {"salad": "occ_libero_object_02", "cheese": "occ_libero_goal_06"}
CASES = {
    "dev": [0, 40, 41, 42, 43, 44, 45, 46],
    "confirmA": list(range(2, 18)),
    "confirmB": list(range(2, 18)),
    "std": [4, 6, 8, 10],
    "drawer": [4, 6, 8, 10],
    "std_hold": [12, 14, 16, 17],
    "drawer_hold": [12, 14, 16, 17],
}
SEEDS = {
    "dev": (121201000, 121202000),
    "confirmA": (121203000, 121204000),
    "confirmB": (121205000, 121206000),
}


def evaluate(arm, panel, task, checkpoint=None):
    from experiments import occ_three_routes_eval as rollout

    catalog = json.loads(
        (ROOT / "results/verified_memory/full_env_breadth_20261119/manifest.json").read_text()
    )["tasks"]
    template = catalog[TASKS[task]]
    checkpoint = checkpoint or (BASE if arm == "frozen" else OUT / "training" / arm / "step_000256")
    directory = OUT / "eval" / arm / panel / task
    env_panel = {
        "std": "standard",
        "drawer": "drawer_registry",
        "std_hold": "standard",
        "drawer_hold": "drawer_registry",
    }.get(panel, "replication")

    def entry(i, seed):
        return {
            **template,
            "case_id": f"{task}/{panel}/i{i}",
            "environment_seed": i,
            "init_state_idx": i,
            "case_seed": seed,
        }

    def result(i):
        return directory / f"i{i}.json"

    args = argparse.Namespace(
        arm=arm, checkpoint=checkpoint, condition="none", device="cuda:0", panels=[env_panel]
    )
    rollout.run(
        args,
        cases={env_panel: CASES[panel]},
        reuse_chunk=True,
        record_runtime=True,
        defer_unused_rgb=True,
        policy_seed_offsets=SEEDS.get(panel),
        entry_factory=entry,
        result_file=result,
    )
    verify_receipts(arm, panel, task)


def verify_receipts(arm, panel, task, weight_sha=None):
    directory = OUT / "eval" / arm / panel / task
    for i in CASES[panel]:
        row = json.loads((directory / f"i{i}.json").read_text())
        assert row["budget"] == 600 and (row["success"] or row["steps"] == 600)
        assert row["condition"] == "none" and row["layout"] == i
        if weight_sha is not None and row["sha"] != weight_sha:
            raise ValueError(f"Weight fingerprint differs for {arm} {panel} {task} {i}")
        if panel in SEEDS:
            assert (row["seed"], row["reseed_at_40"]) == tuple(s + i for s in SEEDS[panel])
        if arm != "frozen":
            base = json.loads((OUT / "eval/frozen" / panel / task / f"i{i}.json").read_text())
            for key in (
                "observation",
                "initial",
                "assets",
                "suite",
                "instruction",
                "task_name",
                "budget",
                "seed",
                "reseed_at_40",
            ):
                if row.get(key) != base.get(key):
                    raise ValueError(f"Mismatched {key} for {arm} {panel} {task} {i}")
    (directory / "checked").write_text(f"{len(CASES[panel])}\n")


@contextmanager
def inference_slot():
    # Each simulator and FP32 policy uses about 5 GiB of host memory.
    # Acquire a slot before importing the simulator or opening the CUDA context.
    while True:
        for idx in range(3):
            slot = (OUT / "eval" / "logs" / f"host_slot_{idx}.lock").open("a")
            try:
                fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                slot.close()
                continue
            try:
                yield
            finally:
                slot.close()
            return
        time.sleep(2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("panel", choices=CASES)
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--checkpoint", type=Path)
    args = ap.parse_args()
    directory = OUT / "eval" / args.arm / args.panel / args.task
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".evaluate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # The paired 3090 also trains full FP32 students. The trainer holds this same
        # file exclusively; simultaneous inference readers may share the GPU between fits.
        proof = OUT / "training" / args.arm / "checkpoint.json"
        if args.checkpoint is None and (directory / "checked").is_file() and proof.is_file():
            verify_receipts(
                args.arm, args.panel, args.task, json.loads(proof.read_text())["sha256"]
            )
        else:
            with inference_slot(), (OUT / "train.lock").open("a") as gpu_lease:
                fcntl.flock(gpu_lease, fcntl.LOCK_SH)
                evaluate(args.arm, args.panel, args.task, args.checkpoint)
