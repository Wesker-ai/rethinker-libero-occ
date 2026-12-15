"""Validate a task-scoped memory release on placements separate from promotion data."""

import sys

import numpy as np
from experiments.occ_basket_transfer import fingerprint, read, write
from experiments.occ_demo_value_env import OUT
from experiments.occ_demo_value_panel import (
    batch,
    case,
    context,
    edge,
    family,
    grouped,
    recall,
    retain,
    run_one,
    save_freeze,
)
from experiments.occ_demo_value_update import NAMESPACE, ROUND2

from experience_memory.demonstration_value import exception_route, rank_sources

FINAL = (0, 1, 2, 3, 12, 14, 15, 17)
RELEASE = "demo-value-release-v3"


def run(task):
    p = OUT / task
    dest = p / "release"
    dest.mkdir(exist_ok=True)
    protocol = read(p / "protocol.json")
    assert not set(FINAL) & {
        *ROUND2,
        *protocol["test"],
        *protocol["cal"],
        *protocol["sources"],
    }
    results = read(p / "round2/analysis.json")["cases"]
    gains = [x["i"] for x in results if x["updated"] and not x["base"]]
    harms = [x["i"] for x in results if x["base"] and not x["updated"]]
    e = case(task, FINAL[0])
    with edge.scene(e) as (s, _):
        scope = family(e, s.assets)
    card = {
        "task": task,
        "next_version": bool(gains) and not harms,
        "paired_gains": gains,
        "paired_harms": harms,
        "old_sha": read(p / "demo-value-chunks-v1/receipt.json")["sha"],
        "update_sha": read(p / NAMESPACE / "receipt.json")["sha"],
        "validation": list(ROUND2),
        "final": list(FINAL),
    }
    retain(task, card, scope, RELEASE)
    save_freeze(dest / "promotion.json", card)
    decisions = []
    for i in FINAL:
        e = case(task, i)
        with edge.scene(e) as (s, _):
            scope = family(e, s.assets)
            ctx = context(task, s)
            initial = fingerprint(s)
            rel, _ = recall(task, scope, RELEASE)
            bank, receipt = recall(task, scope, NAMESPACE)
            assert receipt["sha"] == rel["update_sha"] and bank["parent_hash"] == rel["old_sha"]
        base = rank_sources(grouped(bank["calibration"], bank["survivors"]), ctx)[0]
        new, _ = exception_route(
            base,
            protocol["sources"],
            bank["calibration"] + bank["deployed"] + bank["challenges"],
            ctx,
        )
        decisions.append(
            {
                "i": i,
                "base": base,
                "update": new,
                "deployed": new if rel["next_version"] else base,
                "initial": initial,
            }
        )
    save_freeze(dest / "decisions.json", decisions)
    for d in decisions:
        run_one((task, d["i"], d["deployed"], "release_selected"))
    outcomes = batch(task, FINAL, protocol["sources"], "release_matrix")
    for d in decisions:
        branch = {r["donor"]: r for r in outcomes if r["layout"] == d["i"]}
        assert all(r["initial"] == d["initial"] for r in branch.values())
        subfolder = f"i{d['i']}/d{d['deployed']}"
        assert read(p / "release_selected" / subfolder / "result.json") == branch[d["deployed"]]
        with (
            np.load(p / "release_selected" / subfolder / "actions.npz") as chosen,
            np.load(p / "release_matrix" / subfolder / "actions.npz") as repeat,
        ):
            assert np.array_equal(chosen["actions"], repeat["actions"])
        d["outcomes"] = {k: branch[d[k]]["stable"] for k in ("base", "update", "deployed")}
    write(dest / "outcomes.json", decisions)


if __name__ == "__main__":
    run(sys.argv[1])
