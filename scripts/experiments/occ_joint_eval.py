"""Common paired evaluation with reused, hashed 2026-12-10 references."""

import argparse
from unittest.mock import patch
from experiments.occ_joint_recheck import OUT, ROOT, OLD, SALAD, CHEESE, read, save

TASKS = {"salad": SALAD, "cheese": CHEESE}
OCC = [2, 4, 8, 9, 11, 12, 15, 17]
REG = [4, 6, 8, 10]
PAIRS = (
    "initial",
    "observation",
    "assets",
    "layout",
    "seed",
    "reseed_at_40",
    "setup_seed",
    "environment_seed",
    "suite",
    "task_name",
    "budget",
    "panel",
    "rgb_rendering",
)
PANELS = (
    ("confirmA", "salad"),
    ("confirmA", "cheese"),
    ("std", "salad"),
    ("std", "cheese"),
    ("drawer", "salad"),
)


def panels(arm):
    # The two control prompts differ only on the trained, occluded tasks.
    return PANELS[:2] if arm in ("mixed_plus", "conditioned_raw") else PANELS


def file(arm, panel, task, i):
    parent = OLD if arm in ("sites8", "frozen") else OUT
    return parent / "eval" / arm / panel / task / f"i{i}.json"


def check(arm, panel, task, i):
    row = read(file(arm, panel, task, i))
    ref = read(file("frozen", panel, task, i))
    for key in PAIRS:
        if row.get(key) != ref.get(key):
            raise ValueError((arm, panel, task, i, key))
    assert row["budget"] == 600 and (row["success"] or row["steps"] == 600)
    positive = arm in ("mixed_plus", "conditioned") and panel == "confirmA"
    expected = ref["instruction"] + ("\nAdvantage: positive" if positive else "")
    assert row["instruction"] == expected
    if panel == "confirmA":
        assert row["external_text_calls"] == 0
    return row


def evaluate(arm):
    from experiments import occ_three_routes_eval as rollout
    from safetensors.torch import load_model

    catalog = read(ROOT / "results/verified_memory/full_env_breadth_20261119/manifest.json")[
        "tasks"
    ]
    weights = OUT / "training" / arm.split("_")[0] / "step_000256"
    policy = rollout.fit.load_policy(
        weights, "cuda:0", rollout.fit.read(rollout.fit.CONTRACT), True
    )
    load_model(policy.policy, weights / "model.safetensors", strict=True, device="cpu")
    sha = rollout.fit.q.digest(weights / "model.safetensors")
    # Keep the exact same read-only student across tasks, with the queue reset per rollout.
    for panel, task in panels(arm):
        template = catalog[TASKS[task]]

        def entry(i, seed):
            return dict(
                template,
                case_id=f"{task}/{panel}/i{i}",
                environment_seed=i,
                init_state_idx=i,
                case_seed=seed,
            )

        def result(i):
            return file(arm, panel, task, i)

        condition = (
            "positive" if arm in ("mixed_plus", "conditioned") and panel == "confirmA" else "none"
        )
        env_panel = {"std": "standard", "drawer": "drawer_registry", "confirmA": "replication"}[
            panel
        ]
        ids = OCC if panel == "confirmA" else REG
        offsets = (121203000, 121204000) if panel == "confirmA" else None
        args = argparse.Namespace(
            arm=arm, checkpoint=weights, condition=condition, device="cuda:0", panels=[env_panel]
        )
        with (
            patch.object(rollout.fit, "load_policy", return_value=policy),
            patch.object(rollout, "load_model", return_value=None),
            patch.object(
                rollout.fit.q,
                "digest",
                side_effect=cached_digest(rollout.fit.q.digest, weights, sha),
            ),
        ):
            rollout.run(
                args,
                cases={env_panel: ids},
                entry_factory=entry,
                result_file=result,
                policy_seed_offsets=offsets,
                reuse_chunk=True,
                record_runtime=True,
                defer_unused_rgb=True,
            )
        for i in ids:
            assert check(arm, panel, task, i)["sha"] == sha


def cached_digest(original, weights, sha):
    def digest(path):
        return sha if path == weights / "model.safetensors" else original(path)

    return digest


def compare(arm, baseline):
    result = {}
    for panel, task in panels(arm):
        if (panel, task) not in panels(baseline):
            continue
        x = {"pass": [], "gain": [], "loss": [], "steps": {}}
        for i in OCC if panel == "confirmA" else REG:
            r = check(arm, panel, task, i)
            ref = check(baseline, panel, task, i)
            x["steps"][i] = r["steps"]
            if r["success"]:
                x["pass"].append(i)
            if r["success"] != ref["success"]:
                x["gain" if r["success"] else "loss"].append(i)
        result[panel + "_" + task] = x
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "arm",
        choices=(
            "mixed",
            "gentle",
            "conditioned",
            "conditioned_raw",
            "mixed_plus",
            "frozen",
            "sites8",
        ),
    )
    a = cli.parse_args()
    if a.arm not in ("frozen", "sites8"):
        evaluate(a.arm)
    x = compare(a.arm, "frozen")
    save(OUT / (a.arm + ".json"), x)
    print(a.arm, [(k, len(v["pass"]), v["gain"], v["loss"]) for k, v in x.items()])
