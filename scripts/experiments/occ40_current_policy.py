"""Run the published task router on a live LIBERO-Occ scene with the frozen SmolVLA checkpoint."""

import argparse
import re
from itertools import islice
from pathlib import Path

import numpy as np
from experiments.occ40_release import NS as FIRST
from experiments.occ40_release import needs_prefix, scope
from experiments.occ40_revision import NS as SECOND
from experiments.occ40_revision import microwave
from experiments.occ40_search import commands, order
from experiments.occ40_threshold import (
    LIMIT,
    OUT,
    edge,
    entry,
    fingerprint,
    read,
    settle,
    stable,
    write,
)
from experiments.occ_demo_value_panel import recall


def actions(s, contract, e, key, policy):
    family, *details = policy
    if family == "native" or needs_prefix(policy):
        from experiments.suite_expert_data import get_policy

        model = get_policy()
        model.reset()
        edge.q.seed_case(e["case_seed"], "cuda:0")
        for _ in range(LIMIT if family == "native" else 50):
            encoded, _ = edge.q.encode_observation(s.observe(), e["instruction"], contract)
            action, _ = model.select_action(encoded)
            sent, gate = edge.q.action_gate(np.clip(action, -1, 1), contract, s.action_spec)
            if not gate["allowed"]:
                raise RuntimeError(gate)
            yield sent
        if family == "native":
            return
    if family == "retry_microwave":
        yield from microwave(s, *details)
    elif family == "moka":
        from experiments.occ40_moka import Moka

        angle, part, axis, order_name = details[0]
        yield from Moka(s).solve(angle, part, axis, order_name == "rev")
    elif family == "wine":
        from experiments.occ40_wine import solve

        yield from solve(s, *details[0])
    else:
        route = [details[0], order(key, s)[0]] if family == "near" else policy
        # Any prefix was already executed online; the geometry reads the resulting scene.
        yield from commands(s, key, [], route)


def run_case(key, layout, seed, experiment):
    if key not in edge.archive()["tasks"] or not 0 <= layout < 50:
        raise ValueError((key, layout))
    e = entry(key, layout)
    if seed is not None:
        e = dict(e, case_seed=seed)
    revised = OUT / "revision/cards" / f"{key}.json"
    card = read(revised if revised.is_file() else OUT / "registry" / f"{key}.json")
    policy = card["policy"]
    receipt = None
    if policy[0] != "native":
        recalled, receipt = recall(
            key, scope(e), SECOND if revised.is_file() else FIRST, root=OUT / "hms"
        )
        # A valid card for a different task or release is unsafe to execute.
        if receipt != card["receipt"] or recalled["key"] != key:
            raise ValueError("HMS content does not match the pinned task card")
        policy = recalled["policy"]
    dest = OUT / "live" / experiment / key / f"i{layout}_s{e['case_seed']}"
    return execute(e, key, policy, receipt, dest)


def run_native(key, layout, seed, experiment):
    """Run the same executor and release test without any historical card or HMS."""
    catalog = read(Path(__file__).resolve().parents[2] / "configs/occ_tasks.json")
    if key not in catalog or not 0 <= layout < 50:
        raise ValueError((key, layout))
    if seed is None:
        raise ValueError("Specify --seed for an unregistered native rollout")
    e = dict(catalog[key], init_state_idx=layout, environment_seed=layout, case_seed=seed)
    dest = OUT / "native_live" / experiment / key / f"i{layout}_s{seed}"
    return execute(e, key, ["native"], None, dest)


def execute(e, key, policy, receipt, dest):
    """Use one physical state and charge the release check to the same budget."""
    layout = e["init_state_idx"]
    if (dest / "result.json").is_file():
        previous = read(dest / "result.json")
        if previous["route"] != policy or previous["receipt"] != receipt:
            raise ValueError("Route changed. Use a new experiment directory.")
        return previous
    tape = []
    with edge.scene(e) as (s, c):
        initial = fingerprint(s)
        for a in islice(actions(s, c, e, key, policy), LIMIT):
            if s.success():
                break
            a = np.asarray(a)
            assert a.shape == (7,) and np.isfinite(a).all() and np.max(np.abs(a)) <= 1.00001
            s.step(a, "task_route")
            tape.append(a.copy())
            if s.success():
                break
        official = bool(s.success())
        end = fingerprint(s)
        checks = settle(s, len(tape))
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest / "actions.npz", actions=tape)
    result = {
        "key": key,
        "i": layout,
        "seed": e["case_seed"],
        "route": policy,
        "receipt": receipt,
        "real_steps": len(tape) + len(checks),
        "steps": len(tape),
        "checks": checks,
        "stable": stable(checks),
        "official": official,
        "initial": initial,
        "end": end,
    }
    write(dest / "result.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key")
    p.add_argument("layout", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--native",
        action="store_true",
        help="Use the frozen policy with no archive or memory service",
    )
    p.add_argument("--experiment", default="manual")
    a = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", a.experiment):
        p.error("experiment must be a plain directory name")
    run = run_native if a.native else run_case
    r = run(a.key, a.layout, a.seed, a.experiment)
    print(r["key"], r["i"], r["stable"], r["real_steps"])
