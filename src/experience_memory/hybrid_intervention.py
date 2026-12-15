"""Episode-local bookkeeping for intervention and VLA handoff.

This is an opt-in interface, not a planner, detector, grasp controller, simulator
or physical verifier. Callers supply real adapter outcomes and condition evidence.
A supported condition means the ledger accepted declared evidence, not that this
module independently checked sensor accuracy. No method resets an environment.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Literal

from experience_memory.condition_evidence import ConditionEvidenceLedger
from experience_memory.transfer_schema import ConditionEvidence, ConditionKey, EvidenceInvalidation

Choice = Literal["observe", "intervene", "vla", "stop"]
Disposition = Literal["executed", "attempt_error", "not_executed"]


class HybridInterventionEpisode:
    """Gate a bounded choice, record attempted action, then require new evidence.

    A caller must supply all skill-specific preconditions, including qualified
    instance binding and placement, as condition keys. This module neither makes
    nor verifies that list: a benchmark adapter must document its contract. After
    any physical attempt (including exceptions), old evidence is invalidated with
    unknown scope and a fresh observation is required before another choice.

    Initial direct VLA execution is allowed with no added gate, preserving the
    original policy baseline. Any action, including observing, requires an
    explicitly evidenced readiness condition before subsequent VLA handoff; this
    is an interface gate, not proof that the VLA will succeed from that state.
    """

    def __init__(
        self,
        episode_id: str,
        *,
        regime: Literal["vision", "state", "oracle_diagnostic"],
        max_attempts: int,
        vla_version: str,
    ):
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be nonempty")
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        if not isinstance(vla_version, str) or not vla_version.strip():
            raise ValueError("vla_version must be nonempty")
        self.episode_id = episode_id
        self.ledger = ConditionEvidenceLedger(episode_id, regime=regime)
        self.max_attempts = max_attempts
        self.vla_version = vla_version
        self._seq = 0
        self._observation_ref: str | None = None
        self._observation_refs: set[str] = set()
        self._phase = "awaiting_initial_observation"
        self._attempts = 0
        self._last_attempt: dict | None = None
        self._needs_handoff_check = False
        self._events: list[dict] = []

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def seq(self) -> int:
        return self._seq

    def observe(self, observation_ref: str) -> None:
        if self._phase not in {"awaiting_initial_observation", "awaiting_observation"}:
            raise ValueError("Unexpected observation; finish or record the active attempt first")
        if not isinstance(observation_ref, str) or not observation_ref.strip():
            raise ValueError("observation_ref must be nonempty")
        if observation_ref in self._observation_refs:
            raise ValueError("A new observation needs a distinct reference")
        self._seq += 1
        self._observation_ref = observation_ref
        self._observation_refs.add(observation_ref)
        self._events.append({"kind": "observation", "seq": self._seq, "ref": observation_ref})
        self._phase = "ready" if self._last_attempt is None else "awaiting_verification"

    def add_evidence(self, evidence: ConditionEvidence) -> bool:
        if self._phase not in {"ready", "awaiting_verification"}:
            raise ValueError("Evidence requires a current observation")
        if (
            evidence.observed_at_seq != self._seq
            or self._observation_ref not in evidence.observation_refs
        ):
            raise ValueError("Evidence must cite the current observation and sequence")
        return self.ledger.add(evidence)

    def assess(self, key: ConditionKey):
        if self._phase not in {"ready", "awaiting_verification"}:
            raise ValueError("Cannot assess without a current observation")
        return self.ledger.assess(key, decision_seq=self._seq)

    def choose(
        self,
        kind: Choice,
        *,
        reason: str,
        target: str | None = None,
        preconditions: tuple[ConditionKey, ...] = (),
        handoff_condition: ConditionKey | None = None,
    ) -> bool:
        """Record a decision and return whether it may be dispatched.

        No candidate or rejection is counted as an execution. An intervention
        needs a bound target and at least one supplied precondition; the external
        skill contract must supply its complete, versioned prerequisite set.
        """
        if self._phase != "ready":
            raise ValueError("Finish verification before choosing another action")
        if kind not in {"observe", "intervene", "vla", "stop"}:
            raise ValueError("Unknown choice")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Decision needs a reason")
        if kind == "intervene" and (
            not isinstance(target, str) or not target.strip() or not preconditions
        ):
            raise ValueError("Intervention requires a target and explicit preconditions")
        if kind == "vla" and self._needs_handoff_check:
            if (
                handoff_condition is None
                or handoff_condition.predicate != "vla_handoff_ready"
                or handoff_condition.skill_version != self.vla_version
            ):
                raise ValueError("Continuation requires a versioned vla_handoff_ready condition")
            preconditions = (*preconditions, handoff_condition)
        assessments = [self.assess(key).model_dump(mode="json") for key in preconditions]
        blockers = [a for a in assessments if a["verdict"] != "supported"]
        budget_exhausted = kind != "stop" and self._attempts >= self.max_attempts
        accepted = not blockers and not budget_exhausted
        entry = {
            "kind": "decision",
            "seq": self._seq,
            "choice": kind,
            "reason": reason,
            "target": target,
            "assessments": assessments,
            "accepted": accepted,
            "budget_exhausted": budget_exhausted,
        }
        self._events.append(entry)
        if accepted and kind == "stop":
            self._phase = "stopped"
        elif accepted:
            self._phase = "awaiting_outcome"
            self._last_attempt = {"choice": kind, "target": target, "decision_seq": self._seq}
        return accepted

    def record_outcome(
        self, *, disposition: Disposition, control_success: bool | None = None, detail: str = ""
    ) -> None:
        """Record adapter feedback; errors may still have changed the scene."""
        if self._phase != "awaiting_outcome":
            raise ValueError("No selected action is awaiting an outcome")
        if disposition not in {"executed", "attempt_error", "not_executed"}:
            raise ValueError("Unknown disposition")
        if control_success is not None and type(control_success) is not bool:
            raise ValueError("control_success must be bool or None")
        if disposition != "executed" and control_success is not None:
            raise ValueError("Only completed adapter reports may report control_success")
        if not isinstance(detail, str):
            raise ValueError("detail must be a string")
        self._seq += 1
        outcome = {
            "kind": "attempt_outcome",
            "seq": self._seq,
            **self._last_attempt,
            "disposition": disposition,
            "control_success": control_success,
            "detail": detail,
            "physical_effect_verified": False,
            "failure_attribution": None,
        }
        self._events.append(outcome)
        self._last_attempt = outcome
        if disposition == "not_executed":
            self._last_attempt = None
            self._phase = "ready"
            return
        self._attempts += 1
        self._needs_handoff_check = True
        self.ledger.invalidate(
            EvidenceInvalidation(
                event_id=f"{self.episode_id}:attempt:{self._attempts}",
                episode_id=self.episode_id,
                at_seq=self._seq,
                affected_entities=None,
                reason="attempt_may_change_scene_and_robot_state",
            )
        )
        self._phase = "awaiting_observation"

    def verify(
        self,
        *,
        effect_condition: ConditionKey | None = None,
        task_success: bool | None = None,
        task_evidence_ref: str | None = None,
    ) -> dict:
        """Record reported effect and task result separately; no causal inference.

        Task success is an adapter report and requires an evidence reference; it
        is never inferred from primitive/control success or an effect condition.
        Even a failed attempt may have altered the scene and supplied evidence.
        """
        if self._phase != "awaiting_verification":
            raise ValueError("A post-attempt observation is required")
        if task_success is not None and type(task_success) is not bool:
            raise ValueError("task_success must be bool or None")
        if task_success is not None and (
            not isinstance(task_evidence_ref, str) or not task_evidence_ref.strip()
        ):
            raise ValueError("A task result requires its evidence reference")
        effect = self.assess(effect_condition).model_dump(mode="json") if effect_condition else None
        event = {
            "kind": "verification",
            "seq": self._seq,
            "attempt_seq": self._last_attempt["seq"],
            "effect": effect,
            "task_success": task_success,
            "task_evidence_ref": task_evidence_ref,
            "causal_failure_attribution": None,
        }
        self._events.append(event)
        self._last_attempt = None
        self._phase = "completed" if task_success is True else "ready"
        return deepcopy(event)

    def snapshot(self) -> dict:
        return deepcopy(
            {
                "schema_version": "hybrid_intervention_episode/v1",
                "episode_id": self.episode_id,
                "phase": self._phase,
                "seq": self._seq,
                "attempts": self._attempts,
                "max_attempts": self.max_attempts,
                "vla_version": self.vla_version,
                "observation_ref": self._observation_ref,
                "needs_handoff_check": self._needs_handoff_check,
                "events": self._events,
                "evidence_audit": self.ledger.audit_snapshot(),
                "physical_execution_implemented": False,
            }
        )
