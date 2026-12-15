#!/usr/bin/env python3
"""Native-wait SmolVLA continuation qualification; no agent, memory, or object oracle."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from experiments import run_smolvla_executor_qualification as q

ARMS = ("baseline", "pause_refresh", "prefix_inspect_restore")
SOURCE_PATHS = (
    "scripts/experiments/run_smolvla_continuation_probe.py",
    "scripts/experiments/run_smolvla_executor_qualification.py",
    "src/robot/active_observation.py",
    "src/robot/libero_backend.py",
    "src/robot/libero_env.py",
    "tests/unit/test_smolvla_continuation_probe.py",
    "docs/executor.md",
)


def native_languages(rows, suite_factory=None):
    """Match public names to original benchmark task metadata, never catalogue paraphrases."""
    if suite_factory is None:
        from libero.libero import benchmark

        registry = benchmark.get_benchmark_dict()
        suite_factory = lambda name: registry[name]()
    suites, result = {}, {}
    for row in rows:
        name = row["suite"].removesuffix("_occluded")
        if name not in suites:
            suite = suite_factory(name)
            suites[name] = [suite.get_task(i) for i in range(len(suite.tasks))]
        matches = [(i, t) for i, t in enumerate(suites[name]) if t.name == row["task_name"]]
        if (
            len(matches) != 1
            or not isinstance(matches[0][1].language, str)
            or not matches[0][1].language.strip()
        ):
            raise q.ContractError("unique native task name/language required: " + row["task_name"])
        index, task = matches[0]
        result[row["task_name"]] = {
            "instruction": task.language,
            "native_task_id": index,
            "native_language_suite": name,
        }
    return result


def make_schedule(
    catalogue, task_names, variants, indices, *, seed=1000, language_resolver=native_languages
):
    # Only these initial task/variant/index combinations have a B7 diagnostic history.
    if not set(task_names) <= {"milk", "soup"} or not set(indices) <= {0, 1}:
        raise q.ContractError("first continuation probe is limited to B7 milk/soup init0/1")
    base = q.make_schedule(catalogue, task_names, variants, indices)
    languages = language_resolver(base)
    rows = []
    for case_index, row in enumerate(base):
        for arm in ARMS:
            rows.append(
                {
                    **row,
                    **languages[row["task_name"]],
                    "case_id": row["episode_id"],
                    "episode_id": row["episode_id"] + "_" + arm,
                    "arm": arm,
                    "case_seed": seed + case_index,
                    "environment_seed": row["init_state_idx"],
                    "task_control_budget": 280,
                }
            )
    return rows


_settled_observer = ContextVar("settled_observer", default=None)


@contextmanager
def observe_settled_session(observer):
    """Attach a synchronous observer for a single caller's native rollout."""
    token = _settled_observer.set(observer)
    try:
        yield
    finally:
        _settled_observer.reset(token)


class TaskControlBudgetExhausted(q.ContractError):
    pass


class ContinuationSession(q.NativeSession):
    """One raw environment, shared physical budget, legal proprioceptive observer only."""

    def __init__(self, entry, contract, output, max_steps):
        super().__init__(entry, contract, output, max_steps)
        self.contract = contract
        self.task_budget = max_steps
        self.backend = self.observer = None
        self.task_steps = 0
        self.setup_complete = False
        original = self.env.step

        def bounded_step(action):
            if self.setup_complete and self.task_steps >= self.task_budget:
                raise TaskControlBudgetExhausted("shared task control budget exhausted")
            if self.setup_complete:
                self.task_steps += 1  # Failed execution attempts remain charged conservatively.
            result = original(action)
            if self.backend is not None and bool(result[2]):
                self.backend._terminated = True
            return result

        self.env.step = bounded_step

    def initialize(self):
        # q.NativeSession fixes native state explicitly; seed is recorded independently.
        # Its reset and state-restore tripwires remain active after this single setup.
        from robot.active_observation import BoundedObserver
        from robot.libero_backend import LiberoBackend

        obs = super().initialize()
        self.backend = LiberoBackend(env=self.env, object_mapping={})
        self.observer = BoundedObserver(self.backend)
        return obs

    def finish_setup(self):
        self.setup_complete = True
        observer = _settled_observer.get()
        if observer is not None:
            observer(self)

    def observe(self):
        return self.env.env._get_observations()

    def prefix(self):
        self.phase = "prefix_inspect_left"
        inspection = restoration = None
        snapshot_audit = snapshot_error = None
        try:
            inspection = self.observer.inspect("left")
            snapshot_audit = save_observation(
                self.output,
                "inspection_peak",
                self.observe(),
                self.entry["instruction"],
                self.contract,
            )
        except Exception as exc:
            snapshot_error = {"type": type(exc).__name__}
        finally:
            self.phase = "prefix_restore"
            restoration = self.observer.restore() if self.observer.restore_required else None
        inspection = inspection or {"success": False, "reason": "inspection_exception"}
        qualified = (
            inspection.get("success") is True
            and restoration is not None
            and restoration.get("success") is True
            and not self.observer.restore_required
            and snapshot_error is None
            and snapshot_audit is not None
        )
        return {
            "inspection": inspection,
            "restoration": restoration,
            "qualified": qualified,
            "inspection_snapshot_audit": snapshot_audit,
            "inspection_snapshot_error": snapshot_error,
            "selection": "fixed_protocol_left_not_agent_or_evaluator_selected",
            "initialization_domain_requalification": True,
        }


def queue_size(policy):
    inner = getattr(policy, "policy", None)
    queues = getattr(inner, "_queues", None)
    if isinstance(queues, dict) and "action" in queues:
        return len(queues["action"])
    return None


def save_observation(output, name, obs, instruction, contract):
    encoded, audit = q.encode_observation(obs, instruction, contract)
    path = output / "observation_snapshots" / name
    path.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(path / "input.npz", **{k: v for k, v in encoded.items() if k != "task"})
    q.write_json(path / "audit.json", audit)
    return audit


def run_episode(
    entry,
    output,
    *,
    policy,
    contract,
    pause_after=37,
    device="cpu",
    session_factory=ContinuationSession,
    seed_fn=q.seed_case,
):
    output.mkdir(parents=True, exist_ok=False)
    record = {
        **entry,
        "status": "started",
        "errors": [],
        "policy_steps": 0,
        "dummy_steps": 0,
        "policy_reset_calls": 0,
        "refresh_count": 0,
        "official_task_success": False,
        "environment_done": False,
        "clipped_dimensions_counts": [0] * 7,
    }
    session = None
    try:
        record["rng_before_environment"] = seed_fn(entry["case_seed"], device)
        session = session_factory(entry, contract, output, entry["task_control_budget"])
        obs = session.initialize()
        record["environment_seed"] = entry[
            "init_state_idx"
        ]  # Actual NativeSession behavior, not assumed seed.
        policy.reset()
        record["policy_reset_calls"] = 1
        record["initial_queue_size"] = queue_size(policy)
        if record["initial_queue_size"] != 0:
            raise q.ContractError(
                "loaded policy action queue must be inspectable and empty after reset"
            )
        dummy, gate = q.action_gate(
            np.array([0, 0, 0, 0, 0, 0, -1], np.float32), contract, session.action_spec
        )
        if not gate["allowed"]:
            raise q.ContractError("native dummy rejected")
        for _ in range(10):
            obs, transition = q.unpack_step(session.step(dummy, "native_dummy"))
            record["dummy_steps"] += 1
            if transition["done"]:
                record.update(status="done_during_dummy", environment_done=True)
                return record
        session.finish_setup()
        record["initial_input_audit"] = save_observation(
            output, "initial", obs, entry["instruction"], contract
        )
        record["initial_task_success"] = session.success()
        if record["initial_task_success"]:
            record["status"] = "already_successful_initial_state"
            return record
        if entry["arm"] == "prefix_inspect_restore":
            record["prefix"] = session.prefix()
            obs = session.observe()
            save_observation(output, "after_prefix", obs, entry["instruction"], contract)
            if not record["prefix"]["qualified"]:
                record["status"] = "prefix_not_qualified"
                return record
            before = queue_size(policy)
            policy.reset()
            record["policy_reset_calls"] += 1
            record["prefix_queue_refresh"] = {
                "before": before,
                "after": queue_size(policy),
                "environment_reset": False,
            }
            if before != 0 or queue_size(policy) != 0:
                raise q.ContractError("prefix inference queue clear could not be verified")
        record["rng_before_policy"] = seed_fn(entry["case_seed"], device)
        record["status"] = "budget_exhausted"
        while session.task_steps < entry["task_control_budget"]:
            if (
                entry["arm"] == "pause_refresh"
                and record["policy_steps"] == pause_after
                and not record["refresh_count"]
            ):
                previous_steps = session.steps
                before = queue_size(policy)
                audit_before = save_observation(
                    output, "pause_before", obs, entry["instruction"], contract
                )
                # 刷新对照只丢弃未执行的动作，让策略在同一现场重新推理。此处不重设随机种子。
                policy.reset()  # Inference cache only; never call environment.reset().
                record["policy_reset_calls"] += 1
                record["refresh_count"] += 1
                obs = session.observe()
                audit_after = save_observation(
                    output, "pause_after", obs, entry["instruction"], contract
                )
                refresh = {
                    "after_policy_steps": record["policy_steps"],
                    "queue_before": before,
                    "queue_after": queue_size(policy),
                    "physical_steps": session.steps - previous_steps,
                    "same_input": audit_before == audit_after,
                    "rng_reseeded": False,
                }
                record["refresh"] = refresh
                if refresh["physical_steps"] or not refresh["same_input"]:
                    raise q.ContractError("read-only pause changed physical observations")
                if before is None or before <= 0 or refresh["queue_after"] != 0:
                    raise q.ContractError("mid-chunk queue was not discarded")
            encoded, audit = q.encode_observation(obs, entry["instruction"], contract)
            event = {"policy_step": record["policy_steps"], "input_audit": audit, "executed": False}
            try:
                action, cost = policy.select_action(encoded)
                event.update(proposed_action=q.jsonable(action), cost=cost)
                action, gate = q.action_gate(action, contract, session.action_spec)
                event["action_gate"] = gate
                if not gate["allowed"]:
                    record["status"] = "action_rejected"
                    break
                obs, transition = q.unpack_step(session.step(action, "policy"))
                record["policy_steps"] += 1
                event.update(executed=True, **transition)
                for dim in gate["clipped_dimensions"]:
                    record["clipped_dimensions_counts"][dim] += 1
                success = session.success()
                event["official_task_success"] = success
                record.update(official_task_success=success, environment_done=transition["done"])
                if success:
                    record["status"] = "task_success"
                    break
                if transition["done"]:
                    record["status"] = "environment_done_without_success"
                    break
            except Exception as exc:
                event["error_type"] = type(exc).__name__
                raise
            finally:
                q.append_json(output / "policy_steps.jsonl", event)
        save_observation(output, "final", obs, entry["instruction"], contract)
    except Exception as exc:
        record.update(status="failed", errors=[{"type": type(exc).__name__, "message": str(exc)}])
    finally:
        if session is not None:
            record.update(
                native_reset_calls=session.reset_calls,
                state_restore_calls=session.state_restore_calls,
                total_control_steps=session.steps,
                task_control_steps=session.task_steps,
                controller_contract=getattr(session, "controller_audit", None),
            )
            record["continuity_qualified"] = (
                session.reset_calls == 1 and not session.state_restore_calls
            )
            if not record["continuity_qualified"]:
                record["errors"].append({"type": "ContinuityViolation"})
            if session.task_steps > entry["task_control_budget"]:
                record["errors"].append({"type": "SharedBudgetViolation"})
            try:
                q.write_json(output / "evaluator_only/assets.json", session.assets)
                record["changed_assets"] = [
                    k for k, v in session.assets.items() if q.digest(Path(v["path"])) != v["sha256"]
                ]
                if record["changed_assets"]:
                    record["errors"].append({"type": "AssetChanged"})
            except Exception as exc:
                record["errors"].append({"type": "AssetAuditError", "message": str(exc)})
            try:
                session.close()
            except Exception as exc:
                record["errors"].append({"type": "CloseError", "message": str(exc)})
        q.write_json(output / "episode.json", record)
    return record


def summarize(records):
    arms = {}
    for arm in ARMS:
        rows = [r for r in records if r["arm"] == arm]
        arms[arm] = {
            "planned": len(rows),
            "successes": sum(
                r.get("status") == "task_success" and not r.get("errors") for r in rows
            ),
            "statuses": dict(Counter(r["status"] for r in rows)),
            "policy_steps": sum(r.get("policy_steps", 0) for r in rows),
            "task_control_steps": sum(r.get("task_control_steps", 0) for r in rows),
        }
    pairs = []
    for case in dict.fromkeys(r["case_id"] for r in records):
        rows = [r for r in records if r["case_id"] == case]
        audits = [r.get("initial_input_audit") for r in rows]
        pairs.append(
            {
                "case_id": case,
                "all_initial_inputs_recorded": all(a is not None for a in audits),
                "initial_inputs_equal": all(a is not None for a in audits)
                and all(a == audits[0] for a in audits),
            }
        )
    return {
        "planned_episodes": len(records),
        "arms": arms,
        "initial_pairing": pairs,
        "memory_benefit_claim": False,
        "prompt_evolution_claim": False,
        "agent_selection_claim": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=ROOT / "configs/forge_tasks_libero_occ.yaml")
    parser.add_argument("--task-subset", default="milk,soup")
    parser.add_argument("--variants", default="normal,occ")
    parser.add_argument("--init-indices", default="0,1")
    parser.add_argument("--mode", choices=("preflight", "execute"), default="preflight")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--cuda-memory-fraction",
        type=float,
        default=0.125,
        help="Bound this process CUDA caching allocator; set before loading, after CPU preflight.",
    )
    parser.add_argument("--pause-after", type=int, default=37)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args(argv)
    if not 0 < args.pause_after < 280 or args.pause_after % 10 == 0:
        parser.error("pause-after must be mid-chunk and in 1..279")
    if not 0 < args.cuda_memory_fraction <= 1:
        parser.error("cuda-memory-fraction must be in (0,1]")
    for name in ("checkpoint", "contract", "out_dir", "tasks"):
        setattr(args, name, getattr(args, name).resolve())
    if (
        not args.checkpoint.is_dir()
        or args.checkpoint == args.out_dir
        or args.checkpoint in args.out_dir.parents
    ):
        parser.error("local checkpoint and separate output directory required")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import yaml

    contract = json.loads(args.contract.read_text())
    q.validate_contract(contract)
    rows = make_schedule(
        yaml.safe_load(args.tasks.read_text()),
        args.task_subset.split(","),
        args.variants.split(","),
        [int(v) for v in args.init_indices.split(",")],
        seed=args.seed,
    )
    args.out_dir.mkdir(parents=True, exist_ok=False)
    records = [{**r, "status": "planned", "errors": []} for r in rows]
    started = time.perf_counter()
    manifest = {
        "schema": "smolvla_continuation_probe/v1",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "schedule": rows,
        "mode": args.mode,
        "n_action_steps": 10,
        "pause_after": args.pause_after,
        "dummy_steps": 10,
        "dummy_action": [0, 0, 0, 0, 0, 0, -1],
        "cuda_caching_allocator_memory_fraction": args.cuda_memory_fraction,
        "budget": "280 total post-setup control attempts; prefix/restore and policy share budget",
        "native_protocol_alignment": "explicit native task language and initial state, 10 dummy; not native CLI reproduction",
        "contract": contract,
        "contract_sha256": q.digest(args.contract),
        "catalogue_sha256": q.digest(args.tasks),
        "checkpoint": str(args.checkpoint),
        "model_files": q.freeze_tree(args.checkpoint),
        "source_sha256": {p: q.digest(ROOT / p) for p in SOURCE_PATHS},
        "errors": [],
    }
    q.write_json(args.out_dir / "manifest.json", manifest)
    q.write_json(args.out_dir / "records.json", records)
    for name in SOURCE_PATHS:
        dest = args.out_dir / "source_snapshot" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / name).read_bytes())
    try:
        policy = q.LocalPolicy(args.checkpoint, contract, args.device, 10)
        manifest["checkpoint_contract"] = policy.metadata
        manifest["preflight"] = []
        for instruction in dict.fromkeys(r["instruction"] for r in rows):
            encoded, _ = q.encode_observation(
                q.synthetic_observation(contract), instruction, contract
            )
            result = policy.preflight(encoded)
            manifest["preflight"].append({"instruction": instruction, **result})
            if result["cuda_initialized"]:
                raise q.ContractError("CPU preflight initialized CUDA")
        if args.mode == "execute":
            if args.device.startswith("cuda"):
                cuda_index = policy.torch.device(args.device).index
                policy.torch.cuda.set_per_process_memory_fraction(
                    args.cuda_memory_fraction,
                    policy.torch.cuda.current_device() if cuda_index is None else cuda_index,
                )
            policy.load()
            manifest["loaded_policy_source"] = policy.loaded_source
            manifest["loaded_n_action_steps"] = policy.policy.config.n_action_steps
            manifest["loaded_chunk_size"] = policy.policy.config.chunk_size
            if manifest["loaded_n_action_steps"] != 10:
                raise q.ContractError(
                    "loaded inference action queue length differs from fixed NAS10"
                )
        for index, entry in enumerate(rows):
            records[index] = (
                {**entry, "status": "cpu_contract_passed_synthetic_only", "errors": []}
                if args.mode == "preflight"
                else run_episode(
                    entry,
                    args.out_dir / entry["episode_id"],
                    policy=policy,
                    contract=contract,
                    pause_after=args.pause_after,
                    device=args.device,
                )
            )
            q.write_json(args.out_dir / "records.json", records)
            q.write_json(args.out_dir / "summary.json", summarize(records))
    except Exception as exc:
        manifest["errors"].append({"type": type(exc).__name__, "message": str(exc)})
        for row in records:
            if row["status"] == "planned":
                row["status"] = "skipped_setup_failure"
    manifest["changed_model_files"] = [
        n
        for n, v in manifest["model_files"].items()
        if not (args.checkpoint / n).is_file()
        or (args.checkpoint / n).stat().st_size != v["size_bytes"]
        or (args.checkpoint / n).stat().st_mtime_ns != v["mtime_ns"]
    ]
    manifest["changed_sources"] = [
        n for n, h in manifest["source_sha256"].items() if q.digest(ROOT / n) != h
    ]
    manifest["contract_unchanged"] = q.digest(args.contract) == manifest["contract_sha256"]
    manifest["catalogue_unchanged"] = q.digest(args.tasks) == manifest["catalogue_sha256"]
    manifest["total_seconds"] = time.perf_counter() - started
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    q.write_json(args.out_dir / "manifest.json", manifest)
    q.write_json(args.out_dir / "records.json", records)
    q.write_json(args.out_dir / "summary.json", summarize(records))
    return (
        2
        if manifest["errors"]
        or manifest["changed_model_files"]
        or manifest["changed_sources"]
        or not manifest["contract_unchanged"]
        or not manifest["catalogue_unchanged"]
        or any(r.get("errors") for r in records)
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
