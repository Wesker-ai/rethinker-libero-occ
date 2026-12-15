#!/usr/bin/env python3
"""Prepare HMS contract fixtures from real Phase-0 executor logs, without API calls.

These privileged, repeated developer diagnostics are NOT training/test data for
memory effectiveness. Only a separately isolated diagnostic bank may ingest them.
The files are episode summaries; no missing action-level observations are invented.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from experience_memory.schema import ExperienceRecord, append_event


def convert_record(record: dict, manifest: dict, source_ref: str) -> ExperienceRecord:
    # Outcomes become available after the attempt, never at its start time.
    # Phase-0 did not save a separate end timestamp; reconstruct it explicitly.
    elapsed = float(record["elapsed_s"])
    if elapsed < 0:
        raise ValueError("elapsed_s cannot be negative")
    observed_at = datetime.fromisoformat(record["started_at"]) + timedelta(seconds=elapsed)
    actions = []
    if "grasp" in record:
        actions.append(f"grasp({record['pick_label']})")
    if record.get("place_attempted"):
        actions.append(f"place_at({record['place_label']})")
    error = "error_type" in record
    # The source is a whole-episode diagnostic; do not conflate carry/task flags
    # with a trustworthy primitive-completion predicate that it did not record.
    return ExperienceRecord(
        event_id=f"{manifest['run_id']}/episode/{record['episode']}",
        granularity="episode_summary",
        observed_at=observed_at,
        task_goal=manifest["task"]["instruction"],
        executor_version=manifest["source_sha256"]["src/robot/libero_backend.py"],
        observation_regime="oracle_diagnostic",
        task_split="diagnostic",
        fixture_id="phase0-20261027",
        executed_actions=tuple(actions),
        disposition="error" if error else "executed" if actions else "stopped",
        primitive_success=None,
        task_success=record.get("check_success"),
        carried=record.get("carried"),
        termination_reason=record["termination_reason"],
        failure_stage=record.get("failure_stage"),
        infrastructure_error=error and record.get("failure_stage") == "setup",
        evidence_refs=(source_ref,),
    )


def prepare_fixture(source: Path, output: Path) -> dict:
    inputs = sorted(source.glob("executor_*/episodes.jsonl"))
    if not inputs:
        raise ValueError("No executor diagnostic episodes found")
    output.mkdir(parents=True, exist_ok=False)
    events = []
    audits = []
    hashes = {}
    for path in inputs:
        manifest_path = path.with_name("manifest.json")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("schema") != "verified_memory.executor_diagnostic/v1":
            raise ValueError("Unsupported source schema")
        for file in (path, manifest_path):
            hashes[str(file.relative_to(source))] = hashlib.sha256(file.read_bytes()).hexdigest()
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            raw = json.loads(line)
            reference = f"{path.relative_to(source)}#L{line_number}"
            event = convert_record(raw, manifest, reference)
            append_event(output / "events.jsonl", event)
            events.append(event)
            # These fields never enter memory_content or the model query.
            audits.append(
                {
                    "event_id": event.event_id,
                    "task_id": raw["task_id"],
                    "seed": raw["seed"],
                    "init_mode": raw["init_mode"],
                    "initial_state_sha256": raw.get("initial_state_sha256"),
                    "source_ref": reference,
                }
            )
    eligible = [e for e in events if e.can_retain_as_experience]
    with (output / "retain_arguments.jsonl").open("w") as stream:
        for event in eligible:
            stream.write(json.dumps(event.retain_arguments(), ensure_ascii=False) + "\n")
    (output / "audit_only.json").write_text(json.dumps(audits, indent=2) + "\n")
    summary = {
        "schema": "verified_memory.hms_fixture/v1",
        "purpose": "HTTP/data contract replay only; not a memory-method evaluation",
        "hms_commit": "9ba0184d482f8bccf5ad5b97f85395fe6a292083",
        "required_scope_tags": ["split:diagnostic", "provenance:oracle", "fixture:phase0-20261027"],
        "episodes": len(events),
        "retain_candidates": len(eligible),
        "excluded_from_retain": len(events) - len(eligible),
        "independent_samples_claimed": False,
        "api_calls": 0,
        "source_sha256": hashes,
        "primitive_success_inferred": False,
        "observation_timestamp_basis": "source started_at + elapsed_s (reconstructed episode end)",
    }
    (output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = prepare_fixture(args.source, args.output)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ("episodes", "retain_candidates", "excluded_from_retain", "api_calls")
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
