"""Rank same-task demonstrations by verified transfer results on calibration scenes."""

import numpy as np


def evidence_score(trials, context=None, bandwidth=0.055):
    if not trials:
        raise ValueError("A transfer score requires physical calibration trials")
    outcomes = np.asarray([float(t["stable"]) for t in trials])
    # A single lucky placement should not outrank repeated verification by default.
    prior = (1 + outcomes.sum()) / (2 + len(trials))
    if context is None:
        return float(prior)
    distances = np.linalg.norm(np.asarray([t["context"] for t in trials]) - context, axis=1)
    # Distant layouts contribute little, so the estimate falls back to the source prior.
    support = np.exp(-0.5 * (distances / bandwidth) ** 2)
    return float((2 * prior + support @ outcomes) / (2 + support.sum()))


def rank_sources(trials, context=None):
    """Prefer evidenced terminal success; break ties by productive lift and cost."""

    def key(item):
        source, rows = item
        cost = np.mean([r["steps"] if r["stable"] else 600 for r in rows])
        return (
            -evidence_score(rows, context),
            -np.mean([r["lift"] is not None for r in rows]),
            cost,
            int(source),
        )

    return [int(source) for source, _ in sorted(trials.items(), key=key)]


def exception_route(default, source_ids, history, context, radius_m=0.055):
    """Switch only inside the radius of a verified paired rescue, before a nearer harm."""
    by_case = {}
    for r in history:
        # 同一布局换个策略种子也可能改变成败。把示范编号留在组内，才能比较两条路线。
        key = (
            r.get("task"),
            r["layout"],
            tuple(r.get("initial", ())),
            r.get("policy_seed"),
        )
        pair = by_case.setdefault(key, {})
        previous = pair.get(r["donor"])
        if previous is not None and previous["stable"] != r["stable"]:
            raise ValueError("Conflicting outcomes require separately identified paired trials")
        pair[r["donor"]] = r
    margins = {}
    for alternative in source_ids:
        if alternative == default:
            continue
        win = []
        loss = []
        for trials in by_case.values():
            if alternative not in trials or default not in trials:
                continue
            a, b = trials[alternative], trials[default]
            if a["stable"] == b["stable"]:
                continue
            distance = float(np.linalg.norm(np.asarray(context) - b["context"]))
            (win if a["stable"] else loss).append(distance)
        if win:
            # A closer counterexample narrows the region where switching is justified.
            # 等距时保留默认示范。这里量的是场景特征距离，不能当作夹爪的安全间隙。
            margin = min([radius_m, *loss]) - min(win)
            if margin > 0:
                margins[int(alternative)] = margin
    selected = min(margins, key=lambda k: (-margins[k], k)) if margins else default
    return selected, margins
