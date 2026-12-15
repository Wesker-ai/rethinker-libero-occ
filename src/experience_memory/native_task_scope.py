"""Stable HMS namespace for one native benchmark task environment."""

from dataclasses import dataclass
import hashlib
import json


@dataclass(frozen=True)
class NativeTaskMemoryScope:
    suite: str
    task_name: str
    variant: str
    init_index: int
    bddl_sha256: str
    native_init_sha256: str

    @classmethod
    def from_assets(cls, entry, assets):
        return cls(
            entry["suite"],
            entry["task_name"],
            entry["variant"],
            entry["init_state_idx"],
            assets["bddl"]["sha256"],
            assets["native_init"]["sha256"],
        )

    @property
    def key(self):
        identity = (
            self.suite,
            self.task_name,
            self.variant,
            self.init_index,
            self.bddl_sha256,
            self.native_init_sha256,
        )
        return "native-env-v1-" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()

    def bank_id(self, namespace):
        identity = json.dumps((namespace, self.key)).encode()
        return "native-v1-" + hashlib.sha256(identity).hexdigest()[:48]
