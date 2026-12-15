"""Paired SmolVLA trials. Keep the prior 28 controls and score a disjoint 28 separately."""

import argparse
from unittest.mock import patch

from experiments import occ_joint_eval as prior
from experiments.occ_joint_recheck import ROOT, read, save
from experiments.occ_transfer2_eval import CASES, SEEDS

OUT = ROOT / "results/verified_memory/occ_balanced_joint_20261215"
ARMS = ("frozen", "c1", "c1b", "c2", "c3")
HOLD = sorted(set(CASES["confirmA"]) - set(prior.OCC))
PANELS = {
    "dev": ("confirmA", prior.OCC),
    "hold": ("confirmA", HOLD),
    "std": ("std", prior.REG),
    "drawer": ("drawer", prior.REG),
    "std_hold": ("std_hold", CASES["std_hold"]),
    "drawer_hold": ("drawer_hold", CASES["drawer_hold"]),
}
REUSED = {"dev", "std", "drawer"}


def groups():
    for panel, (archive, layouts) in PANELS.items():
        for task in ("salad",) if panel.startswith("drawer") else prior.TASKS:
            yield panel, archive, task, layouts


def receipt(arm, panel, task, layout):
    if arm == "frozen" or (arm == "c1" and panel in REUSED):
        alias = "frozen" if arm == "frozen" else "mixed"
        return prior.file(alias, PANELS[panel][0], task, layout)
    return OUT / "eval" / arm / panel / task / f"i{layout}.json"


def check(arm, panel, task, layout, sha):
    path = receipt(arm, panel, task, layout)
    row = read(path)
    ref = read(receipt("frozen", panel, task, layout))
    for key in (*prior.PAIRS, "instruction"):
        if row.get(key) != ref.get(key):
            raise ValueError(f"Unpaired {key} at {path}")
    expected_arm = "mixed" if arm == "c1" and panel in REUSED else arm
    assert row["sha"] == sha and row["arm"] == expected_arm, path
    assert row["condition"] == "none" and not row.get("semantic_inputs"), path
    assert row.get("external_text_calls", 0) == 0 and row["layout"] == layout, path
    assert (
        row["budget"] == 600 and 0 < row["steps"] <= 600 and (row["success"] or row["steps"] == 600)
    ), path
    if PANELS[panel][0] == "confirmA":
        assert (row["seed"], row["reseed_at_40"]) == tuple(x + layout for x in SEEDS["confirmA"]), (
            path
        )
        assert row["action_chunk_executed"] == 10 and row["external_text_calls"] == 0, path
    else:
        assert row["seed"] == 142091 + layout, path
    return row


def evaluate(arm):
    from experiments import occ_three_routes_eval as rollout
    from safetensors.torch import load_model

    catalog = read(ROOT / "results/verified_memory/full_env_breadth_20261119/manifest.json")[
        "tasks"
    ]
    train = prior.OUT / "training/mixed" if arm == "c1" else OUT / "training" / arm
    weights = train / "step_000256"
    model = weights / "model.safetensors"
    sha = rollout.fit.q.digest(model)
    if arm == "c1":
        assert sha == read(prior.OUT / "scores.json")["weights"]["mixed"]
    proof = OUT / "eval" / arm / "checkpoint.json"
    if proof.exists() and read(proof)["sha"] != sha:
        raise ValueError(f"Checkpoint changed for {arm}")
    save(proof, {"sha": sha, "checkpoint": str(model.relative_to(ROOT))})
    policy = rollout.fit.load_policy(weights, "cuda:0", read(rollout.fit.CONTRACT), True)
    load_model(policy.policy, model, strict=True, device="cpu")
    digest = prior.cached_digest(rollout.fit.q.digest, weights, sha)
    with (
        patch.object(rollout.fit, "load_policy", return_value=policy),
        patch.object(rollout, "load_model", return_value=None),
        patch.object(rollout.fit.q, "digest", side_effect=digest),
    ):
        for panel, archive, task, layouts in groups():
            if arm == "c1" and panel in REUSED:
                continue
            template = catalog[prior.TASKS[task]]
            env_panel = {"std": "standard", "drawer": "drawer_registry"}.get(
                panel.split("_")[0], "replication"
            )

            def entry(i, seed):
                return dict(
                    template,
                    case_id=f"{task}/{archive}/i{i}",
                    environment_seed=i,
                    init_state_idx=i,
                    case_seed=seed,
                )

            def result(i):
                return receipt(arm, panel, task, i)

            args = argparse.Namespace(
                arm=arm, checkpoint=weights, condition="none", device="cuda:0", panels=[env_panel]
            )
            rollout.run(
                args,
                cases={env_panel: layouts},
                entry_factory=entry,
                result_file=result,
                policy_seed_offsets=SEEDS.get(archive),
                reuse_chunk=True,
                record_runtime=True,
                defer_unused_rgb=True,
            )
            for layout in layouts:
                check(arm, panel, task, layout, sha)
    return sha


def score(arms):
    history = read(prior.OUT / "scores.json")["weights"]
    hashes = {"frozen": history["frozen"]}
    for arm in arms[1:]:
        hashes[arm] = read(OUT / "eval" / arm / "checkpoint.json")["sha"]
    assert hashes["c1"] == history["mixed"]
    manifest = read(prior.OUT / "registration/manifest.json")
    assert len(HOLD) == 8 and not set(HOLD).intersection(prior.OCC)
    for row in manifest["records"]:
        if row["source"] != "libero_demo":
            assert row["layout"] not in CASES["confirmA"]
    records = []
    for panel, archive, task, layouts in groups():
        for layout in layouts:
            paired = {arm: check(arm, panel, task, layout, hashes[arm]) for arm in arms}
            ref = paired["frozen"]
            records.append(
                {
                    "panel": panel,
                    "task": "drawer" if panel.startswith("drawer") else task,
                    "layout": layout,
                    "seed": ref["seed"],
                    "initial": ref["initial"],
                    "outcomes": {
                        arm: {
                            "success": r["success"],
                            "steps": r["steps"],
                            "receipt": str(receipt(arm, panel, task, layout).relative_to(ROOT)),
                        }
                        for arm, r in paired.items()
                    },
                }
            )
    subsets = {}
    for r in records:
        panel = r["panel"]
        domain = "target" if panel in ("dev", "hold") else "regression"
        split = "hold" if "hold" in panel else "dev"
        for key in (panel + "_" + r["task"], domain + "_" + split, domain):
            subsets.setdefault(key, []).append(r)
    totals = {}
    contrasts = {}
    for key, rows in subsets.items():
        totals[key] = {
            "n": len(rows),
            **{a: sum(r["outcomes"][a]["success"] for r in rows) for a in arms},
        }
        for idx, arm in enumerate(arms):
            for base in arms[:idx]:
                delta = {"gain": [], "loss": []}
                for r in rows:
                    x = r["outcomes"][arm]["success"]
                    if x != r["outcomes"][base]["success"]:
                        delta["gain" if x else "loss"].append(
                            f"{r['panel']}/{r['task']}/i{r['layout']}"
                        )
                contrasts.setdefault(f"{arm}_vs_{base}", {})[key] = delta
    assert len(records) == 56 and totals["target"]["n"] == 32 and totals["regression"]["n"] == 24
    return {"weights": hashes, "totals": totals, "contrasts": contrasts, "episodes": records}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=(*ARMS[1:], "score"))
    arm = cli.parse_args().arm
    if arm == "score":
        result = score(ARMS)
        save(OUT / "scores.json", result)
        for key, counts in result["totals"].items():
            print(key, counts)
    else:
        sha = evaluate(arm)
        for panel, _, task, layouts in groups():
            rows = [check(arm, panel, task, i, sha) for i in layouts]
            print(arm, panel, task, sum(row["success"] for row in rows), "/", len(rows), flush=True)
