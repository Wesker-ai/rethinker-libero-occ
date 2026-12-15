"""Bind an HMS client to a benchmark task and evidence source before reading a card."""

import os

import requests

from experience_memory.native_task_scope import NativeTaskMemoryScope
from experience_memory.robot_hms import HMSRobotMemory
from experience_memory.segment_experience import task_family


def family(e, assets):
    return task_family(NativeTaskMemoryScope.from_assets(e, assets))


def scoped_memory(out, scope, corpus, *, writable, max_requests=30, provenance="vision"):
    bank = scope.bank_id(out.name)
    return HMSRobotMemory(
        base_url=os.environ.get("HMS_API_URL", "http://127.0.0.1:18080"),
        read_bank=bank,
        write_bank=bank if writable else None,
        snapshot_id=bank,
        scope_tags=[
            "split:diagnostic",
            f"provenance:{provenance}",
            f"fixture:{scope.key}",
            f"corpus:{corpus}",
        ],
        receipt_dir=out / "hms_receipts",
        consistency="online" if writable else "frozen",
        max_requests=max_requests,
    )


def setup_bank(out, scope):
    bank = scope.bank_id(out.name)
    endpoint = os.environ.get("HMS_API_URL", "http://127.0.0.1:18080") + f"/v1/default/banks/{bank}"
    requests.put(endpoint, json={"name": bank}, timeout=20).raise_for_status()
    requests.patch(
        endpoint + "/config",
        json={
            "updates": {
                "retain_extraction_mode": "verbatim",
                "enable_observations": False,
                "retain_mission": "Preserve controller evidence and separately labelled visual reviews.",
            }
        },
        timeout=20,
    ).raise_for_status()
    return bank
