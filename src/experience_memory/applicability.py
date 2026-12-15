"""Deterministic contract gate; not a learned verifier or active probe selector."""

from __future__ import annotations

from experience_memory.condition_evidence import ConditionEvidenceLedger
from experience_memory.transfer_schema import TransferContract, TransferDecision


def evaluate_contract(
    contract: TransferContract,
    *,
    bindings: dict[str, str],
    executor_version: str,
    ledger: ConditionEvidenceLedger,
    decision_seq: int,
) -> TransferDecision:
    contract = TransferContract.model_validate(contract.model_dump())
    common = dict(
        experience_id=contract.experience_id,
        contract_revision=contract.revision,
        counterexample_ids=contract.counterexample_ids,
    )
    if contract.executor_version != executor_version:
        return TransferDecision(**common, status="reject", reason="executor_mismatch")
    if set(bindings) != set(contract.required_roles) or any(
        not isinstance(v, str) or not v.strip() for v in bindings.values()
    ):
        return TransferDecision(**common, status="needs_evidence", reason="incomplete_role_binding")
    conditions = tuple(
        ledger.assess(condition.bind(bindings, executor_version), decision_seq=decision_seq)
        for condition in contract.conditions
    )
    unknown = tuple(c.key for c in conditions if c.verdict == "unknown")
    if any(c.verdict == "contradicted" for c in conditions):
        status, reason = "reject", "condition_contradicted"
    elif unknown:
        status, reason = "needs_evidence", "condition_unknown"
    else:
        status, reason = "accept", "all_conditions_supported"
    return TransferDecision(
        **common, status=status, reason=reason, conditions=conditions, unknown_conditions=unknown
    )
