"""Paired closed-loop tests of deterministically trained SmolVLA students.

Inference uses the same default CUDA path as the archived frozen controls. The
check panel changes policy seeds on existing layouts, not the physical scenes.
"""

import argparse
from collections import defaultdict
from functools import lru_cache
import os
from pathlib import Path
import re
from unittest.mock import patch

from experiments import occ_balanced_eval as previous
from experiments import occ_joint_eval as prior
from experiments.occ_joint_recheck import BASE, ROOT, read, save
from experiments.occ_transfer2_eval import CASES, SEEDS

OUT = ROOT / "results/verified_memory/occ_deterministic_joint_20261215"
PANELS = ("main", "check", "fresh")
CHECK = (2, 4, 6, 7, 11, 14, 16, 17)
FRESH = (21, 31, 34, 35)
OFFSETS = {**SEEDS, "fresh": (121515000, 121516000)}


@lru_cache(maxsize=1)
def frozen_sha():
    """Load the archived control only when checking or running a paired trial."""
    scores = prior.OUT / "scores.json"
    if not scores.is_file():
        raise FileNotFoundError(
            f"Missing paired control scores at {scores}. See docs/post-training.md."
        )
    return read(scores)["weights"]["frozen"]


def validate_split():
    assert set(CHECK) <= set(CASES["confirmA"]) and not set(FRESH).intersection(CASES["confirmA"])
    tested = set(CASES["confirmA"]).union(FRESH)
    for row in read(prior.OUT / "registration/manifest.json")["records"]:
        if row["source"] != "libero_demo" and row["layout"] in tested:
            raise ValueError(f"Training donor in evaluation: {row['episode']}")


def groups(panels):
    if "main" in panels:
        yield from previous.groups()
    for panel, archive, layouts in (("check", "confirmB", CHECK), ("fresh", "fresh", FRESH)):
        if panel in panels:
            for task in prior.TASKS:
                yield panel, archive, task, layouts


def receipt(arm, panel, task, layout):
    if arm == "frozen" and panel != "fresh":
        if panel == "check":
            return prior.file(arm, "confirmB", task, layout)
        return previous.receipt(arm, panel, task, layout)
    return OUT / "eval" / arm / panel / task / f"i{layout}.json"


def check(arm, panel, archive, task, layout, sha):
    path = receipt(arm, panel, task, layout)
    row = read(path)
    ref = read(receipt("frozen", panel, task, layout))
    if ref["sha"] != frozen_sha() or row["sha"] != sha or row["arm"] != arm:
        raise ValueError(f"Weight or arm mismatch in {path}")
    for field in (*prior.PAIRS, "instruction"):
        if row.get(field) != ref.get(field):
            raise ValueError(f"Unpaired {field} in {path}")
    assert row["layout"] == layout and row["budget"] == 600 and 0 < row["steps"] <= 600, path
    assert isinstance(row["success"], bool) and (row["success"] or row["steps"] == 600), path
    assert row["condition"] == "none" and not row.get("semantic_inputs"), path
    assert (
        row["rgb_rendering"] == "queue_consumed_rgb_v1" and row.get("external_text_calls", 0) == 0
    ), path
    for field in ("observation.images.camera1", "observation.images.camera2", "observation.state"):
        assert len(row["observation"][field]["sha256"]) == 64, path
    assert len(row["initial"]) == len(row["action_sha256"]) == 64, path
    if archive in OFFSETS:
        assert row["setup_seed"] == 97000 + layout and row["environment_seed"] == layout, path
        assert (row["seed"], row["reseed_at_40"]) == tuple(x + layout for x in OFFSETS[archive]), (
            path
        )
        assert row["observations_per_chunk"] == 1 and row["action_chunk_executed"] == 10, path
        assert row["external_text_calls"] == 0 and row["panel"] == "replication", path
        # Same task and assets for every target panel, and identical layouts in A/B.
        anchor = read(prior.file("frozen", "confirmA", task, layout if panel == "check" else 2))
        fields = ["instruction", "task_name", "suite", "assets"]
        # check 只换策略种子，须与原面板的初态和双视角逐项匹配。fresh 用新布局，另与本组冻结策略配对。
        if panel == "check":
            fields.extend(["initial", "observation", "setup_seed", "environment_seed"])
        for key in fields:
            if row[key] != anchor[key]:
                raise ValueError(f"Inconsistent target {key} in {path}")
    else:
        assert row["seed"] == 142091 + layout, path
    return row


def evaluate(arm, panels):
    from experiments import occ_three_routes_eval as rollout
    from safetensors.torch import load_model

    catalog = read(ROOT / "results/verified_memory/full_env_breadth_20261119/manifest.json")[
        "tasks"
    ]
    base = Path(os.environ.get("SMOLVLA_CHECKPOINT", BASE)).expanduser().absolute()
    weights = base if arm == "frozen" else OUT / "training" / arm / "step_000256"
    model = weights / "model.safetensors"
    sha = rollout.fit.q.digest(model)
    if arm == "frozen" and sha != frozen_sha():
        raise ValueError("Frozen weights do not match the archived controls")
    proof = OUT / "eval" / arm / "checkpoint.json"
    if proof.exists() and read(proof)["sha"] != sha:
        raise ValueError(f"An earlier evaluation of {arm} used different weights")
    # An external checkpoint may live outside the repository. Avoid logging the host path.
    checkpoint = str(model.relative_to(ROOT)) if model.is_relative_to(ROOT) else model.name
    save(proof, {"sha": sha, "checkpoint": checkpoint})
    policy = rollout.fit.load_policy(weights, "cuda:0", read(rollout.fit.CONTRACT), True)
    load_model(policy.policy, model, strict=True, device="cpu")
    digest = prior.cached_digest(rollout.fit.q.digest, weights, sha)
    with (
        patch.object(rollout.fit, "load_policy", return_value=policy),
        patch.object(rollout, "load_model", return_value=None),
        patch.object(rollout.fit.q, "digest", side_effect=digest),
    ):
        for panel, archive, task, layouts in groups(panels):
            if arm != "frozen" or panel == "fresh":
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
                    arm=arm,
                    checkpoint=weights,
                    condition="none",
                    device="cuda:0",
                    panels=[env_panel],
                )
                rollout.run(
                    args,
                    cases={env_panel: layouts},
                    entry_factory=entry,
                    result_file=result,
                    policy_seed_offsets=OFFSETS.get(archive),
                    reuse_chunk=True,
                    record_runtime=True,
                    defer_unused_rgb=True,
                )
            rows = [check(arm, panel, archive, task, i, sha) for i in layouts]
            print(arm, panel, task, sum(r["success"] for r in rows), "/", len(rows), flush=True)


def score(students, panels):
    hashes = {"frozen": frozen_sha()}
    for arm in students:
        hashes[arm] = read(OUT / "eval" / arm / "checkpoint.json")["sha"]
    episodes = []
    subsets = defaultdict(list)
    for panel, archive, task, layouts in groups(panels):
        label = "drawer" if panel.startswith("drawer") else task
        domain = (
            "target"
            if archive == "confirmA"
            else panel
            if panel in ("check", "fresh")
            else "regression"
        )
        for layout in layouts:
            rows = {a: check(a, panel, archive, task, layout, sha) for a, sha in hashes.items()}
            ref = rows["frozen"]
            episode = dict(
                panel=panel,
                task=label,
                layout=layout,
                seed=ref["seed"],
                initial=ref["initial"],
                domain=domain,
                reseed_at_40=ref.get("reseed_at_40"),
                outcomes={},
            )
            for a, row in rows.items():
                episode["outcomes"][a] = dict(
                    success=row["success"],
                    steps=row["steps"],
                    receipt=str(receipt(a, panel, task, layout).relative_to(ROOT)),
                )
            episodes.append(episode)
            for key in {domain, f"{domain}_{label}", f"{panel}_{label}"}:
                subsets[key].append(episode)
    totals = {}
    contrasts = {}
    for key, rows in sorted(subsets.items()):
        totals[key] = dict(n=len(rows))
        for arm in hashes:
            totals[key][arm] = sum(r["outcomes"][arm]["success"] for r in rows)
        for arm in students:
            # 冻结基座衡量部署得失。同种子 C1b 对照衡量批次重排和梯度均衡的合并影响。
            control = "c1b_s" + arm.rsplit("_s", 1)[-1]
            bases = ["frozen"]
            if arm != control and control in hashes:
                bases.append(control)
            for base in bases:
                delta = {"gain": [], "loss": []}
                for r in rows:
                    outcomes = r["outcomes"]
                    if outcomes[arm]["success"] != outcomes[base]["success"]:
                        kind = "gain" if outcomes[arm]["success"] else "loss"
                        delta[kind].append(f"{r['panel']}/{r['task']}/i{r['layout']}")
                contrasts.setdefault(f"{arm}_vs_{base}", {})[key] = delta
    for name, size in (("target", 32), ("regression", 24), ("check", 16), ("fresh", 8)):
        if (name if name in ("check", "fresh") else "main") in panels:
            assert totals[name]["n"] == size
    return dict(
        weights=hashes, panels=list(panels), totals=totals, contrasts=contrasts, episodes=episodes
    )


def main():
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arm")
    mode.add_argument("--score", action="store_true")
    cli.add_argument("--arms", nargs="+", help="Student names for scoring, frozen is implicit")
    cli.add_argument("--panel", nargs="+", choices=PANELS, default=list(PANELS))
    cli.add_argument("--output", default="scores.json")
    args = cli.parse_args()
    validate_split()
    names = args.arms if args.score else [args.arm]
    if not names or len(set(names)) != len(names):
        cli.error("Select distinct student names with --arms for scoring")
    for name in names:
        if name == "frozen" and not args.score:
            continue
        if not re.fullmatch(r"[a-z0-9_]+_s[0-9]+", name):
            cli.error(f"Invalid student name {name}")
    if args.score:
        result = score(names, args.panel)
        save(OUT / args.output, result)
        for key, counts in result["totals"].items():
            print(key, counts)
    else:
        evaluate(args.arm, args.panel)


if __name__ == "__main__":
    main()
