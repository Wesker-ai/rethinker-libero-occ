"""Look for costly or harmful reference switches on the remaining official microwave layouts."""

import argparse

import numpy as np
from experiments.occ40_threshold import parallel, read
from experiments.occ_demo_value_panel import save_freeze
from experiments.occ_microwave_source_forks import ROOT as LAST
from experiments.occ_microwave_source_forks import trial

OUT = LAST.parent / "occ_microwave_counterexamples_20261201"
NS = "occ-microwave-counterexample-20261201"


def run(job):
    _section, _i, arm = job
    if arm == "updated":
        return trial(job, destination=OUT, memory_root=OUT / "hms", namespace=NS)
    return trial(job, destination=OUT)


def paired(section):
    prot = read(OUT / "protocol.json")
    arms = ["continue21", "hms"]
    if section == "holdout":
        arms.append("updated")
    cases = prot[section]
    rows = []
    for i in cases:
        d = OUT / section / f"i{i}"
        group = {a: read(d / a / "result.json") for a in arms}
        fixed, old = group["continue21"], group["hms"]
        t = old["decision"].get("step")
        for arm, r in group.items():
            assert (
                r["seed"] == fixed["seed"]
                and r["initial"] == fixed["initial"]
                and r["total"] <= prot["budget"]
            )
            for name in ("step", "fork", "prefix_sha", "features"):
                assert r["decision"].get(name) == fixed["decision"].get(name)
            with (
                np.load(d / arm / "actions.npz") as z,
                np.load(d / "continue21" / "actions.npz") as b,
            ):
                assert np.array_equal(z["actions"][:t], b["actions"][:t])
                if not r["decision"].get("switch"):
                    assert (
                        np.array_equal(z["actions"], b["actions"])
                        and r["end"] == fixed["end"]
                        and r["checks"] == fixed["checks"]
                    )
        rows.append(
            {
                "i": i,
                "trigger": t,
                "source13_action": (
                    old["resume_step"] + 1 if old["resume_step"] is not None else None
                ),
                "fork": old["decision"],
                "branches": {
                    a: {
                        k: r[k]
                        for k in (
                            "gate",
                            "receipt",
                            "stable",
                            "total",
                            "first_held",
                            "first_inside",
                            "final_goals",
                        )
                    }
                    for a, r in group.items()
                },
                "rescued": old["stable"] and not fixed["stable"],
                "harmed": fixed["stable"] and not old["stable"],
                "avoidable": t is not None
                and fixed["stable"]
                and old["stable"]
                and fixed["total"] < old["total"],
            }
        )
    save_freeze(OUT / (section + "_pairs.json"), rows)
    return rows


def main(section, workers):
    prot = read(OUT / "protocol.json")
    arms = ["continue21", "hms"]
    if section == "holdout":
        assert read(OUT / "round_decision.json")["receipt"]["sha"]
        arms.append("updated")
    parallel(run, [(section, i, a) for i in prot[section] for a in arms], workers)
    paired(section)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("section", choices=["discovery", "holdout"])
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    main(a.section, a.workers)
