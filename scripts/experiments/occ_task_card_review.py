"""Rethinker authors bounded task-scoped predicates from paired, stage-matched evidence."""

import argparse
import json
import math

import numpy as np
from experiments.deepseek_vision import DeepSeekVision, parse_reflection, require_api_key
from experiments.occ40_release import scope
from experiments.occ_demo_value_env import OUT as PRIOR
from experiments.occ_demo_value_env import Geometry, entry, fast_scene
from experiments.occ_demo_value_panel import read, recall, retain, save_freeze, write
from experiments.occ_demo_value_release import RELEASE
from experiments.occ_demo_value_update import NAMESPACE as PREVIOUS
from experiments.occ_task_reference_gates import (
    FEATURES,
    INITIAL_FEATURES,
    NS,
    OUT,
    initial_features,
    matches,
)
from PIL import Image, ImageDraw

KEEP = {"when": "checkpoint", "mode": "keep", "conditions": []}


def historical(task, i, source):
    for group in ("calibration", "counterfactuals", "round2_matrix", "release_matrix"):
        p = PRIOR / task / group / f"i{i}" / f"d{source}" / "result.json"
        if p.exists():
            return read(p)
    raise KeyError((task, i, source))


def sheet(task, pair):
    a = pair["fixed"]
    b = pair["forced"]
    i = a["i"]
    fork = a["decision"]["t"]
    out = Image.new("RGB", (3 * 288, 2 * 170))
    draw = ImageDraw.Draw(out)
    for j, r in enumerate((a, b)):
        with (
            fast_scene(task, i) as s,
            np.load(OUT / task / "dev" / f"i{i}" / r["arm"] / "actions.npz") as z,
        ):
            tape = list(z["actions"]) + [[0, 0, 0, 0, 0, 0, -1]] * len(r["checks"])
            for t in range(len(tape) + 1):
                if t in (0, fork, len(tape)):
                    k = (0, fork, len(tape)).index(t)
                    pairimg = np.hstack(
                        [
                            s.env.sim.render(camera_name=c, width=144, height=144)[::-1, ::-1]
                            for c in ("agentview", "robot0_eye_in_hand")
                        ]
                    )
                    draw.text(
                        (k * 288 + 3, j * 170 + 3),
                        f"{r['arm']} i{i}, step {t}",
                        fill="white",
                    )
                    out.paste(Image.fromarray(pairimg), (k * 288, j * 170 + 23))
                if t < len(tape):
                    s.env.step(tape[t])
    return out


def paired_effect(base, alternative):
    if alternative == base:
        return "same_success" if base else "same_failure"
    return "rescue" if alternative else "harm"


def eligible_rule(r):
    assert r["when"] in ("initial", "checkpoint") and r["mode"] in (
        "keep",
        "switch",
        "if",
    )
    if r["mode"] == "switch" and r.get("conditions"):
        r["mode"] = "if"
    if r["mode"] == "if":
        assert 1 <= len(r["conditions"]) <= 2
        for q in r["conditions"]:
            assert q["feature"] in (INITIAL_FEATURES if r["when"] == "initial" else FEATURES)
            assert (
                q["op"] in ("le", "ge")
                and type(q["value"]) in (int, float)
                and math.isfinite(q["value"])
            )
    else:
        assert not r.get("conditions")


def evaluate(rule, rows):
    wins = []
    loss = []
    changes = []
    for r in rows:
        f = r[rule["when"] + "_features"]
        if f is None or not matches(rule, f):
            continue
        changes.append(r["i"])
        new = r[rule["when"] + "_alternate"]
        base = r["fixed"]
        if new and not base:
            wins.append(r["i"])
        if base and not new:
            loss.append(r["i"])
    return {"rule": rule, "wins": wins, "losses": loss, "changes": changes}


def review(task):
    ctx = scope(entry(task, 0))
    old, rec = recall(task, ctx, RELEASE)
    previous, prec = recall(task, ctx, PREVIOUS)
    assert prec["sha"] == old["update_sha"]
    spec = read(OUT / "protocol.json")[task]
    pairs = read(OUT / task / "dev_pairs.json")
    rows = []
    for p in pairs:
        a, b = p["fixed"], p["forced"]
        i = a["i"]
        full = historical(task, i, spec["alternate"])
        assert full["initial"] == a["initial"]
        with fast_scene(task, i) as s:
            f = initial_features(Geometry(s))
        rows.append(
            {
                "i": i,
                "fixed": a["stable"],
                "initial_features": f,
                "initial_alternate": full["stable"],
                "checkpoint_features": a["decision"]["features"] if a["decision"] else None,
                "checkpoint_step": a["decision"]["t"] if a["decision"] else None,
                "checkpoint_alternate": b["stable"],
                "fixed_steps": a["total"],
                "checkpoint_alternate_steps": b["total"],
                "full_alternate_steps": full["steps"] + len(full["checks"]),
            }
        )
    d = OUT / task / "rethinker"
    d.mkdir(exist_ok=True)
    pos = next((j for j, r in enumerate(rows) if r["initial_alternate"] and not r["fixed"]), 0)
    neg = next(
        (
            j
            for j, r in enumerate(rows)
            if r["fixed"] and (not r["checkpoint_alternate"] or not r["initial_alternate"])
        ),
        len(rows) - 1,
    )
    pics = []
    for j in dict.fromkeys([pos, neg]):
        f = d / f"i{rows[j]['i']}.jpg"
        if not f.exists():
            sheet(task, pairs[j]).save(f, quality=88)
        pics.append(Image.open(f).convert("RGB"))
    effects = {
        stage: [
            {
                "layout": r["i"],
                "paired_effect": paired_effect(r["fixed"], r[stage + "_alternate"]),
            }
            for r in rows
        ]
        for stage in ("initial", "checkpoint")
    }
    prompt = (
        "You are the post-episode Rethinker. Learn when to change the task-specific demonstration, using matched fork outcomes; scope only this task. "
        "Evidence distinguishes switching the entire reference before control zero versus splicing the alternate at a verified lift / failed-pick checkpoint. "
        "Never apply a step-zero gain as if it verified a late splice. Distinguish paired rescue, unnecessary, and harmful intervention. "
        "Offer up to 3 parsimonious physically interpretable executable candidate rules. Inspect the numeric values, seek a simple boundary separating observed wins from harms. "
        "If a stage lacks a paired rescue, say abstain for that stage. All predicates use only predecision measurements, no layout IDs. Photos show original vs forced late-switch, with front/wrist views, initial/fork/final. "
        "Return JSON {rules:[{when:initial|checkpoint,mode:if|keep|switch,conditions:[{feature:field,op:le|ge,value:number}]}],stage_assessment:string,limits:string}. "
        "if uses one or two AND predicates; keep/switch have no conditions. Only recommend switching at stages with an explicitly labelled rescue in paired_outcomes. All *_alternate and fixed booleans are terminal stable success, never action selectors. Step counts are not outcomes. Explain in Chinese. Input:\n"
        + json.dumps(
            {
                "task": task,
                "default": spec["fixed"],
                "backup": spec["alternate"],
                "definitions": {
                    "initial": "obj position in receiver frame, wrist deltas in same frame; yaw object about receiver vertical",
                    "checkpoint": "grasp and achieved lift, object relative to wrist, change in object orientation, distance to receiver",
                },
                "previous_release": old["next_version"],
                "old_challenge_outcomes": [
                    {k: x[k] for k in ("layout", "donor", "stable")} for x in previous["challenges"]
                ],
                "paired_outcomes": effects,
                "initial_fields": INITIAL_FEATURES,
                "checkpoint_fields": FEATURES,
                "paired": rows,
            },
            ensure_ascii=False,
        )
    )
    (d / "prompt.txt").write_text(prompt)
    if not (d / "proposal.json").exists():
        require_api_key()
        for attempt in range(3):
            answer = DeepSeekVision().content(
                [{"type": "text", "text": prompt}] + [{"type": "image", "image": p} for p in pics],
                budget=1800,
                temperature=0,
            )
            write(
                d / f"paired_call{attempt}.json",
                {"answer": answer.raw_response, "audit": answer.request_audit},
            )
            try:
                obj = parse_reflection(answer.raw_response)
                assert len(obj["rules"]) <= 3 and obj["stage_assessment"] and obj["limits"]
                for r in obj["rules"]:
                    eligible_rule(r)
            except (ValueError, KeyError, AssertionError):
                if attempt == 2:
                    raise
                continue
            write(d / "proposal.json", obj)
            break
    obj = read(d / "proposal.json")
    checks = [evaluate(r, rows) for r in obj["rules"]]
    # Do not publish the model proposal solely on the strength of its explanation.
    # A qualifying predicate must help at least one matched fork without a known loss.
    viable = [v for v in checks if v["wins"] and not v["losses"]]
    rule = (
        min(
            viable,
            key=lambda v: (
                -len(v["wins"]),
                len(v["changes"]),
                len(v["rule"].get("conditions", [])),
            ),
        )["rule"]
        if viable
        else KEEP
    )
    card = {
        "task": task,
        "default": spec["fixed"],
        "backup": spec["alternate"],
        "parent": rec,
        "old_evidence": prec,
        "reflection": obj,
        "paired_outcomes": effects,
        "development": rows,
        "proposal_checks": checks,
        "execution_rule": rule,
        "cost_limit": 600,
    }
    receipt = retain(task, card, ctx, NS, root=OUT / "hms")
    actual, check = recall(task, ctx, NS, root=OUT / "hms")
    assert receipt == check and actual == card
    save_freeze(OUT / task / "frozen.json", {"card": card, "receipt": receipt})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    review(p.parse_args().task)
