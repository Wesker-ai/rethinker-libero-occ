"""Calibrate an execution route from matched physical continuations."""

from math import isfinite

from experience_memory.demonstration_value import evidence_score

NATIVE = "native"


def _matches(conditions, features):
    return all(
        term["feature"] in features
        and (
            features[term["feature"]] >= term["value"]
            if term["op"] == "ge"
            else features[term["feature"]] <= term["value"]
        )
        for term in conditions
    )


def paired_effect(rows, baseline, alternative, conditions=()):
    """Evaluate only measurements available at the shared physical checkpoint."""
    report = {"rescue": [], "degrade": [], "tried": [], "stable_steps_saved": 0}
    for row in rows:
        if not _matches(conditions, row["features"]):
            continue
        controls = row["arms"]
        if baseline not in controls or alternative not in controls:
            continue
        a, b = controls[baseline], controls[alternative]
        # 回合初态相同仍可能在接管前走出不同轨迹，分叉时的物理现场也必须一致。
        if any(arm["checkpoint_sha256"] != row["checkpoint_sha256"] for arm in (a, b)):
            raise ValueError("continuations do not share a physical checkpoint")
        report["tried"].append(row["i"])
        if b["stable"] and not a["stable"]:
            report["rescue"].append(row["i"])
        elif a["stable"] and not b["stable"]:
            report["degrade"].append(row["i"])
        elif a["stable"] and b["stable"]:
            report["stable_steps_saved"] += a["steps"] - b["steps"]
    return report


def calibrate(rows, candidates):
    """Keep a supported default and an evaluable challenger for the same phase."""
    ranks = []
    for route in candidates:
        witnessed = [row["arms"][route] for row in rows if route in row["arms"]]
        if not witnessed or not any(arm["teacher"] for arm in witnessed):
            continue
        effect = paired_effect(rows, NATIVE, route)
        ranks.append(
            {
                "route": route,
                "effect": effect,
                "score": evidence_score(witnessed),
                "teacher_steps": sum(arm["teacher"] for arm in witnessed),
                "steps": sum(arm["steps"] for arm in witnessed),
            }
        )
    ranks.sort(
        key=lambda r: (
            len(r["effect"]["degrade"]),
            -len(r["effect"]["rescue"]),
            -r["score"],
            r["steps"],
            r["teacher_steps"],
            r["route"],
        )
    )
    eligible = [r for r in ranks if r["effect"]["rescue"] and not r["effect"]["degrade"]]
    default = eligible[0]["route"] if eligible else NATIVE
    backup = next((r["route"] for r in ranks if r["route"] != default), None)
    return {"default": default, "backup": backup, "ranks": ranks}


def compile_rules(rows, plan, proposals, features):
    """Publish at most one conditional route approved by paired outcomes."""
    choices = {NATIVE, plan["backup"]} - {plan["default"], None}
    reviews = []
    for rule in proposals[:3]:
        if not isinstance(rule, dict) or rule.get("route") not in choices:
            raise ValueError("rule refers to a route outside the calibrated menu")
        terms = rule.get("conditions")
        if not isinstance(terms, list) or not 1 <= len(terms) <= 2:
            raise ValueError("a route rule requires one or two measured conditions")
        if any(
            not isinstance(t, dict)
            or t.get("feature") not in features
            or t.get("op") not in {"ge", "le"}
            or type(t.get("value")) not in (float, int)
            or not isfinite(t["value"])
            for t in terms
        ):
            raise ValueError("unsupported physical predicate")
        # 默认路线可能已由教师执行。用它作对照，才能单独衡量例外规则带来的收益。
        effect = paired_effect(rows, plan["default"], rule["route"], terms)
        reviews.append({"rule": rule, "effect": effect})
    viable = [r for r in reviews if r["effect"]["rescue"] and not r["effect"]["degrade"]]
    selected = (
        min(
            viable,
            key=lambda r: (
                -len(r["effect"]["rescue"]),
                -r["effect"]["stable_steps_saved"],
                len(r["effect"]["tried"]),
                len(r["rule"]["conditions"]),
            ),
        )
        if viable
        else None
    )
    return {"selected": selected["rule"] if selected else None, "review": reviews}


def dispatch(plan, card, features):
    """Read an approved rule using only the current measurements."""
    rule = card["selected"] if card else None
    if rule and _matches(rule["conditions"], features):
        return rule["route"]
    return plan["default"]
