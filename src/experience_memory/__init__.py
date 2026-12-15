"""Explicit, evidence-backed records for cross-episode memory experiments.

This package does not enable memory in any production runner implicitly.
"""

from experience_memory.schema import ExperienceRecord, append_event
from experience_memory.hms_backend import HMSBackend, HMSBackendError

__all__ = ["ExperienceRecord", "append_event", "HMSBackend", "HMSBackendError"]
