"""Calibrate with bounded paired transfers, publish evidence to HMS, then freeze predictions."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from hashlib import sha256
from multiprocessing import get_context

import numpy as np
import requests
from experiments.occ_basket_transfer import read
from experiments.occ_demo_value_env import CAL, OUT, TEST, Geometry, edge, entry, write
from experiments.occ_demo_value_transfer import evaluate as single_transfer
from experiments.occ_grasp_route_memory import family, scoped_memory, setup_bank
from experiments.occ_microwave_contact_panel import (
    SPECS,
)
from experiments.occ_microwave_contact_panel import (
    evaluate as microwave_transfer,
)
from experiments.occ_microwave_contact_panel import (
    scene as microwave_scene,
)
from experiments.occ_microwave_reference_transfer import BANK, load_source
from experiments.occ_microwave_stages import KEY, Measure

from experience_memory.demonstration_value import evidence_score, rank_sources

SEED_LAYOUTS = (4, 7)
REST = tuple(i for i in CAL if i not in SEED_LAYOUTS)


def targets(task):
    return tuple(range(40, 48)) if task == "microwave" else TEST


def case(task, i):
    if task == "microwave":
        return dict(
            edge.archive()["tasks"][KEY],
            init_state_idx=i,
            environment_seed=i,
            case_seed=11530 + i,
        )
    return entry(task, i)


def context(task, s):
    if task != "microwave":
        return Geometry(s).context().tolist()
    state = Measure(s).read()
    obj = np.asarray(state["cup"])
    return np.r_[obj, state["hand"] - obj].tolist()


def sources(task):
    if task != "microwave":
        return read(OUT / task / "bank" / "manifest.json")
    records = []
    for row in read(BANK / "manifest.json"):
        i = row["source"]
        _, p, _, _ = load_source(i)
        records.append(
            {
                "id": i,
                "sha": row["sha256"],
                "context": np.r_[p[0][1], p[0][0] - p[0][1]].tolist(),
            }
        )
    return records


def run_one(job):
    task, i, donor, section = job
    if task != "microwave":
        return single_transfer(task, i, donor, section)
    folder = OUT / task / section / f"i{i}" / f"d{donor}"
    if (folder / "result.json").exists():
        return read(folder / "result.json")
    with microwave_scene(i) as s:
        ctx = context(task, s)
        r, a = microwave_transfer(s, SPECS[f"l{donor}_2.0"])
    # For this existing controller only first contact is logged in its milestones.
    # Omit the optional lift tie breaker for all microwave routes.
    r.update(
        context=ctx,
        donor=donor,
        layout=i,
        task=task,
        lift=None,
        source_sha=next(v["sha"] for v in sources(task) if v["id"] == donor),
    )
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "actions.npz", actions=a)
    write(folder / "result.json", r)
    return read(folder / "result.json")


def batch(task, layouts, ids, section):
    jobs = [(task, i, k, section) for i in layouts for k in ids]
    with ProcessPoolExecutor(min(6, len(jobs)), mp_context=get_context("spawn")) as pool:
        return list(pool.map(run_one, jobs))


def grouped(rows, ids):
    return {str(k): [r for r in rows if r["donor"] == k] for k in ids}


def compact(r):
    return {
        k: r[k]
        for k in (
            "layout",
            "donor",
            "context",
            "stable",
            "official",
            "steps",
            "lift",
            "source_sha",
        )
    }


def retain(task, card, scope, namespace="demo-value-chunks-v1", root=OUT):
    bank = root / task / namespace
    bank.mkdir(parents=True, exist_ok=True)
    content = json.dumps(card, sort_keys=True, separators=(",", ":"))
    digest = sha256(content.encode()).hexdigest()
    doc = "transfer-value-" + digest
    if (bank / "receipt.json").exists():
        prior = read(bank / "receipt.json")
        if prior["sha"] != digest:
            raise ValueError("Calibration card changed after retention")
        return prior
    bank_id = setup_bank(bank, scope)
    url = (
        os.environ.get("HMS_API_URL", "http://127.0.0.1:18080")
        + f"/v1/default/banks/{bank_id}/config"
    )
    requests.patch(
        url,
        json={
            "updates": {
                "retain_extraction_mode": "chunks",
                "enable_observations": False,
            }
        },
        timeout=20,
    ).raise_for_status()
    mem = scoped_memory(bank, scope, "geometry", writable=True, provenance="oracle")
    try:
        mem.writer.retain(
            document_id=doc,
            content=content,
            timestamp=datetime.now(UTC).isoformat(),
            metadata={
                "task_split": "diagnostic",
                "observation_regime": "oracle_diagnostic",
                "fixture_id": scope.key,
                "record_kind": "transfer_calibration",
                "content_sha256": digest,
            },
        )
    finally:
        mem.close()
    receipt = {"sha": digest, "document_id": doc, "scope": scope.key}
    write(bank / "receipt.json", receipt)
    return receipt


def recall(task, scope, namespace="demo-value-chunks-v1", root=OUT):
    bank = root / task / namespace
    r = read(bank / "receipt.json")
    if scope.key != r["scope"]:
        raise ValueError("Receipt belongs to a different task scope")
    mem = scoped_memory(bank, scope, "geometry", writable=False, provenance="oracle")
    try:
        d = mem.reader.document_info(r["document_id"])
    finally:
        mem.close()
    content = d["original_text"]
    if not sha256(content.encode()).hexdigest() == r["sha"] == d["content_hash"]:
        raise ValueError("Retrieved card failed digest verification")
    required = {f"fixture:{scope.key}", "provenance:oracle", "corpus:geometry"}
    if not required.issubset(d["tags"]):
        raise ValueError("Unexpected geometry card scope or evidence source")
    return json.loads(content), r


def save_freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen record changed: {path}")
    else:
        write(path, value)


def execute(task):
    refs = sources(task)
    ids = [r["id"] for r in refs]
    test = targets(task)
    assert (
        len(ids) == len(set(ids))
        and not (set(ids) & (set(test) | set(CAL)))
        and not (set(CAL) & set(test))
    )
    root = OUT / task
    root.mkdir(exist_ok=True, parents=True)
    save_freeze(
        root / "protocol.json",
        {
            "sources": ids,
            "source_hashes": [r["sha"] for r in refs],
            "screen": list(SEED_LAYOUTS),
            "cal": list(CAL),
            "test": list(test),
            "keep": 2,
            "bandwidth_m": 0.055,
            "budget_steps": 600,
        },
    )
    first = batch(task, SEED_LAYOUTS, ids, "calibration")
    survivors = rank_sources(grouped(first, ids))[:2]
    second = batch(task, REST, survivors, "calibration")
    fast = [compact(r) for r in first + second]
    card = {"task": task, "sources": refs, "calibration": fast, "survivors": survivors}
    with edge.scene(case(task, CAL[0])) as (s, _):
        scope = family(case(task, CAL[0]), s.assets)
    receipt = retain(task, card, scope)
    # Read a fresh task-scoped receipt at every deployment initialization. No test outcomes here.
    plans = []
    for i in test:
        e = case(task, i)
        with edge.scene(e) as (s, _):
            live, receipt = recall(task, family(e, s.assets))
            ctx = context(task, s)
            from experiments.occ_basket_transfer import fingerprint

            initial = fingerprint(s)
        assert live["task"] == task and live["sources"] == refs
        eligible = grouped(live["calibration"], live["survivors"])
        candidates = rank_sources(eligible, ctx)
        fixed = rank_sources(eligible)[0]
        nearest = min(refs, key=lambda r: np.linalg.norm(np.subtract(r["context"][:3], ctx[:3])))[
            "id"
        ]
        plans.append(
            {
                "i": i,
                "context": ctx,
                "initial": initial,
                "hms_digest": receipt["sha"],
                "first": ids[0],
                "nearest": nearest,
                "fast_global": fixed,
                "conditional": candidates[0],
                "scores": {k: evidence_score(v, ctx) for k, v in eligible.items()},
            }
        )
    save_freeze(root / "predictions.json", plans)
    # Extra diagnostics can neither overwrite the fast bank nor change the frozen choices.
    rejected = [k for k in ids if k not in survivors]
    extra = batch(task, REST, rejected, "calibration") if rejected else []
    uniform = grouped(first + second + extra, ids)
    full = [
        {
            "i": p["i"],
            "global_id": rank_sources(uniform)[0],
            "conditional_id": rank_sources(uniform, p["context"])[0],
        }
        for p in plans
    ]
    save_freeze(root / "full_budget_predictions.json", full)
    for p in plans:
        r = run_one((task, p["i"], p["conditional"], "selected"))
        assert r["initial"] == p["initial"]
    matrix = batch(task, test, ids, "counterfactuals")
    for p in plans:
        folder = root / "selected" / f"i{p['i']}" / f"d{p['conditional']}"
        r = read(folder / "result.json")
        other = next(x for x in matrix if x["layout"] == p["i"] and x["donor"] == p["conditional"])
        assert r == other
        with (
            np.load(folder / "actions.npz") as a,
            np.load(
                root / "counterfactuals" / f"i{p['i']}" / f"d{p['conditional']}" / "actions.npz"
            ) as b,
        ):
            assert np.array_equal(a["actions"], b["actions"])
    write(
        root / "completed.json",
        {
            "holdout_cases": len(plans),
            "fast_calibration": len(fast),
            "uniform_calibration": len(first + second + extra),
            "receipt": receipt,
        },
    )
    print(
        task,
        "frozen selection",
        [(p["i"], p["conditional"]) for p in plans],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    args = p.parse_args()
    execute(args.task)
