"""Stable paths and atomic JSON writes shared by calibration and rollout workers."""

import json

import os

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

BREADTH = ROOT / "results/verified_memory/full_env_breadth_20261119"

CONTRACT = ROOT / "configs/executor_contracts/smolvla_libero_a24_native.json"
OCC_ARCHIVE = ROOT / "results/verified_memory/occ_full_suite_20261104"


def read(p):
    return json.loads(p.read_text())


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(p)
