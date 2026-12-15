"""Shared LIBERO-Occ helpers from the occ_edge_distribution experiments."""

from contextlib import contextmanager

from functools import lru_cache

from pathlib import Path

from tempfile import TemporaryDirectory

from experiments.occ_artifacts import CONTRACT
from experiments.run_smolvla_continuation_probe import ContinuationSession

from experiments import run_smolvla_executor_qualification as q

from experiments.report_suite_experts import baseline

from experiments.suite_expert_data import (
    OUT as ARCHIVE,
    first_subjects,
    bilaterals,
    read,
    write,
    get_policy,
)

from experiments.suite_expert_panel import cases

OUT = ARCHIVE.parent / "occ_edge_distribution_20261127"

LIMIT = 600


@lru_cache(None)
def archive():
    return read(ARCHIVE / "protocol.json")


@lru_cache(None)
def panel():
    return {(key, entry["init_state_idx"]): (name, entry) for name, key, entry in cases()}


@contextmanager
def scene(entry):
    contract = read(CONTRACT)
    q.seed_case(entry["case_seed"], "cpu")
    with TemporaryDirectory(dir="/dev/shm" if Path("/dev/shm").is_dir() else None) as scratch:
        s = ContinuationSession(entry, contract, Path(scratch), LIMIT)
        try:
            s.initialize()
            for _ in range(10):
                s.step([0, 0, 0, 0, 0, 0, -1], "native_dummy")
            s.finish_setup()
            yield s, contract
        finally:
            s.close()
