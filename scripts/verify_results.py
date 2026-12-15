"""Recompute published counts from local evidence with the Python standard library.

The routing export has one row per task, so its paired deltas can be checked
arithmetically. The student export retains the outcome of each policy per scene,
so we independently count every gain and loss against the frozen policy.
"""

import json
import re
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
SUITES = ("Long", "Goal", "Object", "Spatial")
POLICIES = ("frozen", "c1b_s121105", "c3_s121105", "c1b_s121515", "c3_s121515")
# Layout IDs and random seed offsets belong to the protocol, not to the scores.
# Each offset becomes a policy seed by adding the current layout ID.
PANELS = {
    "target": (range(2, 18), 121203000, 121204000),
    "check": ((2, 4, 6, 7, 11, 14, 16, 17), 121205000, 121206000),
    "fresh": ((21, 31, 34, 35), 121515000, 121516000),
    "regression": ((4, 6, 8, 10, 12, 14, 16, 17), 142091, None),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_routes(data):
    protocol = data["protocol"]
    layouts = protocol["initial_layouts"]
    size = len(layouts)
    require(layouts == list(range(36, 44)), "Unexpected Occ40 layouts")
    require(protocol["layouts_per_task_per_panel"] == size, "Wrong routing panel size")
    require(protocol["control_budget"] == 600, "Wrong routing budget")
    require(protocol["policy_seeds_per_layout"] == 1, "Wrong routing seed count")
    rows = data["tasks"]
    expected = {(suite, i) for suite in SUITES for i in range(10)}
    fields = (
        "native_stable",
        "routed_official",
        "routed_stable",
        "rescues",
        "regressions",
    )
    for task in rows:
        key = (task["suite"], task["task_index"])
        require(key in expected, f"Unknown or duplicate task {key}")
        expected.remove(key)
        for name in (*fields, "follow_up_stable", "confirmation_stable"):
            if name in task:
                require(
                    type(task[name]) is int and 0 <= task[name] <= size,
                    f"{key}: {name}",
                )
        native, official, stable, gains, losses = (task[field] for field in fields)
        require(
            gains <= size - native and losses <= native, f"{key}: impossible deltas"
        )
        require(
            native + gains - losses == stable <= official, f"{key}: outcome mismatch"
        )
        require(
            ("follow_up_stable" in task) == (task["route_family"] != "native"),
            f"{key}: invalid follow-up assignment",
        )
        if "confirmation_stable" in task:
            require("follow_up_stable" in task, f"{key}: missing follow-up")
    require(not expected, f"Missing tasks: {expected}")

    print("LIBERO-Occ routing | Stable release after official success")
    print("Suite      Cases    Native  Official    Stable    Rescues    Regressions")
    for suite in (*SUITES, "Total"):
        group = rows if suite == "Total" else [r for r in rows if r["suite"] == suite]
        reported = data["main"] if suite == "Total" else data["main_by_suite"][suite]
        counts = {field: sum(r[field] for r in group) for field in fields}
        counts.update(tasks=len(group), episodes=len(group) * size)
        require(counts == reported, f"{suite}: recorded routing summary differs")
        print(
            f"{suite:<10}{counts['episodes']:>6}"
            + "".join(f"{counts[f]:>10}" for f in fields)
        )
    for panel in ("follow_up", "confirmation"):
        field = panel + "_stable"
        results = [r[field] for r in rows if field in r]
        counts = {
            "tasks": len(results),
            "episodes": len(results) * size,
            "routed_stable": sum(results),
        }
        require(counts == data[panel + "_after_revision"], f"Wrong {panel} counts")
        print(
            f"{panel.replace('_', ' ').capitalize()} after revision: "
            f"{sum(results)}/{counts['episodes']} stable on {len(results)} tasks"
        )


def verify_students(data):
    budget = data["protocol"]["control_budget"]
    require(budget == 600, "Wrong student budget")
    hashes = data["weights_sha256"]
    require(
        set(hashes) == set(POLICIES) and len(set(hashes.values())) == len(POLICIES),
        "Missing or repeated policy checkpoints",
    )
    require(
        all(re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes.values()),
        "Invalid SHA-256",
    )
    require(set(data["reported"]) == set(PANELS), "Unexpected student summary panels")
    by_panel = {panel: {} for panel in PANELS}
    for row in data["episodes"]:
        panel = row["panel"]
        key = (row["task"], row["layout"])
        label = f"{panel} {key}"
        require(
            panel in PANELS and key not in by_panel[panel],
            f"Duplicate or unknown {label}",
        )
        by_panel[panel][key] = row
        _, seed, reseed = PANELS[panel]
        layout = row["layout"]
        require(
            type(layout) is int and row["seed"] == seed + layout,
            f"{label}: policy seed",
        )
        expected_reseed = None if reseed is None else reseed + layout
        require(row["reseed_at_40"] == expected_reseed, f"{label}: step-40 seed")
        require(
            re.fullmatch(r"[0-9a-f]{64}", row["initial_sha256"]), f"{label}: state hash"
        )
        require(set(row["outcomes"]) == set(POLICIES), f"{label}: incomplete pairing")
        for name, result in row["outcomes"].items():
            success, steps = result["success"], result["steps"]
            require(
                type(success) is bool and type(steps) is int and 0 < steps <= budget,
                f"{label} {name}: invalid outcome",
            )
            require(success or steps == budget, f"{label} {name}: early failure")

    print("\nSmolVLA | Official task predicate, paired with frozen on each panel")
    print("Panel         Policy             Success     Rescues    Regressions")
    for panel, group in by_panel.items():
        tasks = (
            ("salad", "cheese", "drawer")
            if panel == "regression"
            else ("salad", "cheese")
        )
        expected = {(task, i) for task in tasks for i in PANELS[panel][0]}
        require(
            set(group) == expected, f"{panel}: incomplete or unexpected tasks/layouts"
        )
        if panel == "check":
            for key, row in group.items():
                require(
                    row["initial_sha256"] == by_panel["target"][key]["initial_sha256"],
                    f"Physical layout changed between policy seeds: {key}",
                )
        outcomes = [row["outcomes"] for row in group.values()]
        require(
            set(data["reported"][panel]) == set(POLICIES), f"{panel}: missing policy"
        )
        for name in POLICIES:
            pairs = [(o["frozen"]["success"], o[name]["success"]) for o in outcomes]
            totals = {"successes": sum(success for _, success in pairs)}
            if name != "frozen":
                totals["rescues"] = pairs.count((False, True))
                totals["regressions"] = pairs.count((True, False))
            require(
                totals == data["reported"][panel][name],
                f"{panel} {name}: totals differ",
            )
            print(
                f"{panel:<14}{name:<18}{totals['successes']:>4}/{len(pairs):<4}"
                f"{totals.get('rescues', '-'):>10}{totals.get('regressions', '-'):>13}"
            )


if __name__ == "__main__":
    try:
        verify_routes(json.loads((EVIDENCE / "occ40.json").read_text(encoding="utf-8")))
        verify_students(
            json.loads((EVIDENCE / "student.json").read_text(encoding="utf-8"))
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Evidence check failed: {exc}") from exc
