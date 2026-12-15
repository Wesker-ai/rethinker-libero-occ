"""Shared LIBERO-Occ helpers from the suite_expert_data experiments."""

from collections import defaultdict
import os
from pathlib import Path

import re

from experiments.occ_artifacts import BREADTH, CONTRACT, OCC_ARCHIVE, ROOT, read, write

OUT = BREADTH.parent / "occ_four_suite_experts_20261120"

SUITES = (
    "libero_spatial_occluded",
    "libero_object_occluded",
    "libero_goal_occluded",
    "libero_10_occluded",
)

POLICY = Path(os.environ.get("SMOLVLA_CHECKPOINT", ROOT / "models/smolvla-libero-a24f1f380461"))


def first_subjects(bddl, sim):
    goal = bddl.read_text().split("(:goal", 1)[1].lower()
    subjects = set(re.findall(r"\(\s*(?!and\b|or\b|not\b)[\w-]+\s+([\w-]+)", goal))
    names = [sim.model.geom_id2name(j) or "" for j in range(sim.model.ngeom)]
    partners = {}
    for subject in subjects:
        # Geometries carry the native asset name. For a drawer region bind only
        # geometries matching both its fixture and the named drawer part.
        for j, g in enumerate(names):
            if g.startswith(subject + "_") or g == subject:
                partners[j] = subject
            elif "_region" in subject and g.startswith(subject.split("_1_")[0] + "_1_"):
                parts = [x for x in ("top", "middle", "bottom") if x in subject]
                if parts and all(x in g for x in parts):
                    partners[j] = subject
    fingers = {
        j: side
        for j, g in enumerate(names)
        if g.startswith("gripper")
        for side in ("finger1", "finger2")
        if side in g
    }
    if set(fingers.values()) != {"finger1", "finger2"}:
        raise ValueError("cannot bind both Panda fingers")
    return fingers, partners


def bilaterals(sim, fingers, partners):
    sides = defaultdict(set)
    geom = {}
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if a in fingers and b in partners:
                s = partners[b]
                sides[s].add(fingers[a])
                geom[s] = int(b)
    return {s: geom[s] for s in sides if len(sides[s]) == 2}


_cached_policy = None


def get_policy():
    global _cached_policy
    if _cached_policy is None:
        import torch
        from experiments import run_smolvla_executor_qualification as q

        torch.set_num_threads(1)
        _cached_policy = q.LocalPolicy(POLICY, read(CONTRACT), "cuda:0", 10)
        _cached_policy.load()
    return _cached_policy


SALAD_KEY = "occ_libero_object_02"


def salad_entry(i, seed):
    spec = read(OUT / "protocol.json")["tasks"][SALAD_KEY]
    return {
        **spec,
        "case_id": f"{spec['task_id']}/occ/init_{i}",
        "init_state_idx": i,
        "environment_seed": i,
        "case_seed": seed,
        "episode_id": f"{SALAD_KEY}_i{i}_s{seed}",
    }
