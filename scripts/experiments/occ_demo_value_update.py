"""A second, disjoint deployment after bounded challenges to first-round experience."""

import argparse

import numpy as np
from experiments.occ_basket_transfer import fingerprint, read
from experiments.occ_demo_value_env import OUT, write
from experiments.occ_demo_value_panel import (
    batch,
    case,
    compact,
    context,
    edge,
    family,
    grouped,
    recall,
    retain,
    run_one,
    save_freeze,
)
from experiments.occ_demo_value_report import audit_native

from experience_memory.demonstration_value import exception_route, rank_sources

ROUND2 = (44, 45, 46, 47, 48, 49, 10, 11)
NAMESPACE = "demo-value-paired-update-v2"


def update(task):
    root = OUT / task
    dest = root / "round2"
    dest.mkdir(exist_ok=True)
    plans = read(root / "predictions.json")
    previous = read(root / "protocol.json")
    assert not (set(ROUND2) & set(previous["sources"] + previous["cal"] + previous["test"]))
    save_freeze(
        dest / "protocol.json",
        {
            "test": list(ROUND2),
            "radius_m": 0.055,
            "challenge_failures": 2,
            "max_returned_alternatives": 2,
            "max_positive_control_sites": 1,
            "source": "selected episodes only; replay other references on up to two failures and the nearest protected success",
        },
    )
    with edge.scene(case(task, ROUND2[0])) as (s, _):
        scope = family(case(task, ROUND2[0]), s.assets)
    old, _ = recall(task, scope)
    ids = [r["id"] for r in old["sources"]]
    deployed = [
        compact(read(root / "selected" / f"i{p['i']}" / f"d{p['conditional']}" / "result.json"))
        for p in plans
    ]
    failures = [r for r in deployed if not r["stable"]][:2]
    successful = [r for r in deployed if r["stable"]]
    challenge_sites = list(failures)
    if failures and successful:
        challenge_sites.append(
            min(
                successful,
                key=lambda row: np.linalg.norm(np.subtract(row["context"], failures[0]["context"])),
            )
        )
    added = []
    for r in challenge_sites:
        others = sorted(set(ids) - {r["donor"]})[:2]
        added.extend(
            compact(run_one((task, r["layout"], k, "counterexample_probes"))) for k in others
        )
    card = {
        "task": task,
        "parent_hash": read(root / "demo-value-chunks-v1" / "receipt.json")["sha"],
        "sources": old["sources"],
        "survivors": old["survivors"],
        "calibration": old["calibration"],
        "deployed": deployed,
        "challenges": added,
    }
    retain(task, card, scope, NAMESPACE)
    plans2 = []
    for i in ROUND2:
        e = case(task, i)
        with edge.scene(e) as (s, _):
            initial = fingerprint(s)
            ctx = context(task, s)
            mem, receipt = recall(task, family(e, s.assets), NAMESPACE)
        cal = mem["calibration"]
        base = rank_sources(grouped(cal, mem["survivors"]), ctx)[0]
        cal_only, _ = exception_route(base, ids, cal, ctx)
        updated, margins = exception_route(
            base, ids, cal + mem["deployed"] + mem["challenges"], ctx
        )
        plans2.append(
            {
                "i": i,
                "base": base,
                "cal_only": cal_only,
                "updated": updated,
                "initial": initial,
                "scores": margins,
                "receipt": receipt["sha"],
            }
        )
    # JSON keys are strings on disk; normalize before comparing the frozen records.
    for row in plans2:
        row["scores"] = {str(k): v for k, v in row["scores"].items()}
    save_freeze(dest / "decisions.json", plans2)
    for p in plans2:
        r = run_one((task, p["i"], p["updated"], "round2_selected"))
        assert r["initial"] == p["initial"]
    batch(task, ROUND2, ids, "round2_matrix")
    for p in plans2:
        sel = root / "round2_selected" / f"i{p['i']}" / f"d{p['updated']}"
        audit = root / "round2_matrix" / f"i{p['i']}" / f"d{p['updated']}"
        assert read(sel / "result.json") == read(audit / "result.json")
        with np.load(sel / "actions.npz") as a, np.load(audit / "actions.npz") as b:
            assert np.array_equal(a["actions"], b["actions"])
    write(
        dest / "validation.json",
        {
            "new_verified": len(added),
            "controls": sum(
                r["steps"] + min(10, 600 - r["steps"]) * int(r["official"]) for r in added
            ),
            "challenge_results": added,
            "test": len(plans2),
        },
    )


def report(task):
    p = OUT / task
    root = p / "round2"
    decisions = read(root / "decisions.json")
    extra = read(root / "validation.json")
    cases = []
    for x in decisions:
        i = x["i"]
        n = audit_native(task, i)
        outcome = {}
        for k in ("base", "cal_only", "updated"):
            r = read(p / "round2_matrix" / f"i{i}" / f"d{x[k]}" / "result.json")
            assert r["initial"] == n["initial"]
            outcome[k] = r["stable"]
        allrows = [read(f) for f in (p / "round2_matrix" / f"i{i}").glob("d*/result.json")]
        outcome["any"] = any(r["stable"] for r in allrows)
        cases.append(
            dict(
                i=i,
                choices={k: x[k] for k in ("base", "cal_only", "updated")},
                native=n["stable"],
                **outcome,
            )
        )
    write(
        root / "analysis.json",
        {
            "cases": cases,
            "additional_probes": extra["new_verified"],
            "additional_controls": extra["controls"],
        },
    )
    print(task, cases, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["update", "report"])
    p.add_argument("task", choices=["wine", "cheese"])
    a = p.parse_args()
    (report if a.mode == "report" else update)(a.task)
