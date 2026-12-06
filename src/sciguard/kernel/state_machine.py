"""Server-enforced Finite State Machine, DAG validator, lease/generation, and budget ledger."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any

from .audit_log import AuditLogger
from .schemas import (
    BudgetExceededError,
    BudgetLimits,
    BudgetUsage,
    DAGNode,
    InvalidStateTransitionError,
    Lease,
    LeaseInvalidError,
    Role,
    SopStep,
    TaskContract,
    TaskState,
)

ALLOWED_TRANSITIONS: dict[TaskState, set[TaskState]] = {
    TaskState.SUBMITTED: {
        TaskState.CLARIFYING,
        TaskState.READY,
        TaskState.BLOCKED,
        TaskState.CANCELLING,
        TaskState.FAILED,
    },
    TaskState.CLARIFYING: {
        TaskState.READY,
        TaskState.BLOCKED,
        TaskState.CANCELLING,
        TaskState.FAILED,
    },
    TaskState.READY: {
        TaskState.RUNNING,
        TaskState.BLOCKED,
        TaskState.CANCELLING,
        TaskState.FAILED,
    },
    TaskState.RUNNING: {
        TaskState.PENDING_APPROVAL,
        TaskState.IN_REVIEW,
        TaskState.BLOCKED,
        TaskState.CANCELLING,
        TaskState.FAILED,
    },
    TaskState.PENDING_APPROVAL: {
        TaskState.IN_REVIEW,
        TaskState.RUNNING,
        TaskState.COMPLETED,
        TaskState.BLOCKED,
        TaskState.CANCELLING,
        TaskState.FAILED,
    },
    TaskState.IN_REVIEW: {
        TaskState.COMPLETED,
        TaskState.REWORK,
        TaskState.PENDING_APPROVAL,
        TaskState.BLOCKED,
        TaskState.CANCELLING,
        TaskState.FAILED,
    },
    TaskState.REWORK: {
        TaskState.RUNNING,
        TaskState.BLOCKED,
        TaskState.CANCELLING,
        TaskState.FAILED,
    },
    TaskState.BLOCKED: {
        TaskState.READY,
        TaskState.RUNNING,
        TaskState.CANCELLING,
        TaskState.CANCELLED,
        TaskState.FAILED,
    },
    TaskState.CANCELLING: {
        TaskState.CANCELLED,
        TaskState.FAILED,
    },
    TaskState.CANCELLED: set(),
    TaskState.COMPLETED: set(),
    TaskState.FAILED: set(),
}


def validate_dag(nodes: list[DAGNode]) -> list[str]:
    """Validate acyclic DAG via Kahn's algorithm and return topological node_id order."""
    if not nodes:
        raise InvalidStateTransitionError("DAG must contain at least one node")

    by_id: dict[str, DAGNode] = {}
    for node in nodes:
        if node.node_id in by_id:
            raise InvalidStateTransitionError(f"Duplicate DAG node_id: {node.node_id}")
        by_id[node.node_id] = node

    in_degree: dict[str, int] = {nid: 0 for nid in by_id}
    children: dict[str, list[str]] = {nid: [] for nid in by_id}

    for node in nodes:
        for dep in node.depends_on:
            if dep not in by_id:
                raise InvalidStateTransitionError(
                    f"DAG node '{node.node_id}' depends on unknown node '{dep}'"
                )
            if dep == node.node_id:
                raise InvalidStateTransitionError(f"DAG node '{node.node_id}' has self-dependency")
            in_degree[node.node_id] += 1
            children[dep].append(node.node_id)

    queue: deque[str] = deque(nid for nid, deg in in_degree.items() if deg == 0)
    topo_order: list[str] = []
    while queue:
        current = queue.popleft()
        topo_order.append(current)
        for nxt in children[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(topo_order) != len(by_id):
        raise InvalidStateTransitionError("Cycle detected in task DAG")

    return topo_order


class TaskStateMachine:
    """Authoritative per-task governance kernel: FSM, leases, generations, budget, rework/retry caps."""

    def __init__(self, contract: TaskContract, audit_logger: AuditLogger) -> None:
        validate_dag(contract.dag)
        self.contract = contract
        self.audit = audit_logger
        self.state: TaskState = TaskState.SUBMITTED
        self.generation: int = contract.generation
        self.revision: int = contract.revision
        self.budget_limits: BudgetLimits = contract.budget_limits
        self.budget_used: BudgetUsage = BudgetUsage()
        self.rework_rounds: int = 0
        self.retry_counts: dict[str, int] = {}
        self._leases: dict[str, Lease] = {}
        self._warning_80_emitted: bool = False
        self.human_takeover_ticket: dict[str, Any] | None = None

    def transition(
        self,
        target: TaskState,
        sop_step: SopStep,
        role: Role,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> TaskState:
        """Perform a validated FSM transition and emit an SOP-bound audit event."""
        allowed = ALLOWED_TRANSITIONS.get(self.state, set())
        if target not in allowed:
            raise InvalidStateTransitionError(
                f"Illegal transition {self.state.value} -> {target.value} for task {self.contract.task_id}"
            )
        prev = self.state
        self.state = target
        self.audit.log(
            sop_step=sop_step,
            role=role,
            generation=self.generation,
            state_from=prev,
            state_to=target,
            event_type=event_type,
            budget_used=self.budget_used,
            payload=payload or {},
        )
        return target

    # ------------------------------------------------------------------
    # Lease & Generation enforcement
    # ------------------------------------------------------------------

    def issue_lease(self, role: Role, ttl_seconds: int = 120) -> Lease:
        """Issue a new Lease bound to the current generation."""
        now = datetime.now(timezone.utc)
        lease = Lease(
            task_id=self.contract.task_id,
            role=role,
            generation=self.generation,
            issued_at=now,
            expires_at=now + timedelta(seconds=ttl_seconds),
        )
        self._leases[lease.lease_id] = lease
        self.audit.log(
            sop_step=SopStep.SOP_01_INTAKE,
            role=Role.L1_ORCHESTRATOR,
            generation=self.generation,
            state_from=self.state,
            state_to=self.state,
            event_type="LEASE_ISSUED",
            budget_used=self.budget_used,
            payload={"lease_id": lease.lease_id, "target_role": role.value, "expires_at": lease.expires_at.isoformat()},
        )
        return lease

    def validate_lease(self, lease: Lease | None, expected_role: Role, now: datetime | None = None) -> None:
        """Validate lease existence, task binding, role, generation, revocation, and TTL."""
        if lease is None:
            raise LeaseInvalidError("Missing lease")
        stored = self._leases.get(lease.lease_id)
        if stored is None:
            raise LeaseInvalidError(f"Unknown lease_id: {lease.lease_id}")
        if stored.task_id != self.contract.task_id:
            raise LeaseInvalidError(f"Lease task_id mismatch: {stored.task_id}")
        if stored.role != expected_role:
            raise LeaseInvalidError(f"Lease role mismatch: expected {expected_role.value}, got {stored.role.value}")
        if stored.generation != self.generation:
            raise LeaseInvalidError(
                f"Stale lease generation {stored.generation}; current generation is {self.generation}"
            )
        if not stored.is_active(now=now):
            raise LeaseInvalidError(f"Lease {stored.lease_id} is revoked or expired")

    def advance_generation(self, reason: str, actor: Role = Role.L1_ORCHESTRATOR) -> int:
        """Invalidate all existing leases and increment execution generation."""
        for lease in self._leases.values():
            lease.revoked = True
        self.generation += 1
        self.audit.log(
            sop_step=SopStep.SOP_01_INTAKE,
            role=actor,
            generation=self.generation,
            state_from=self.state,
            state_to=self.state,
            event_type="GENERATION_ADVANCED",
            budget_used=self.budget_used,
            payload={"reason": reason, "new_generation": self.generation},
        )
        return self.generation

    def request_cancel(self, reason: str = "User requested cancellation") -> TaskState:
        """Transition through CANCELLING -> CANCELLED while advancing generation to fence in-flight writes."""
        self.advance_generation(reason=f"cancel: {reason}", actor=Role.L0_HUMAN)
        self.transition(
            target=TaskState.CANCELLING,
            sop_step=SopStep.SOP_07_CLOSE,
            role=Role.L0_HUMAN,
            event_type="CANCEL_REQUESTED",
            payload={"reason": reason},
        )
        return self.transition(
            target=TaskState.CANCELLED,
            sop_step=SopStep.SOP_07_CLOSE,
            role=Role.L1_ORCHESTRATOR,
            event_type="TASK_CANCELLED",
            payload={"reason": reason},
        )

    # ------------------------------------------------------------------
    # Hard Budget Ledger
    # ------------------------------------------------------------------

    def record_usage(
        self,
        sop_step: SopStep,
        role: Role,
        llm_calls: int = 0,
        tool_calls: int = 0,
        wall_time_sec: float = 0.0,
        tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> float:
        """Record resource consumption; emit warning at >=80% and trip to BLOCKED at >=100%."""
        self.budget_used.llm_calls += llm_calls
        self.budget_used.tool_calls += tool_calls
        self.budget_used.wall_time_sec += wall_time_sec
        self.budget_used.tokens += tokens
        self.budget_used.cost_usd += cost_usd

        ratio = self.budget_used.max_utilization_ratio(self.budget_limits)
        if ratio >= 0.80 and not self._warning_80_emitted:
            self._warning_80_emitted = True
            self.audit.log(
                sop_step=sop_step,
                role=Role.L1_ORCHESTRATOR,
                generation=self.generation,
                state_from=self.state,
                state_to=self.state,
                event_type="BUDGET_WARNING_80",
                budget_used=self.budget_used,
                payload={"utilization_ratio": round(ratio, 4)},
            )

        if ratio >= 1.0:
            self.human_takeover_ticket = {
                "reason": "BUDGET_EXCEEDED",
                "task_id": self.contract.task_id,
                "generation": self.generation,
                "utilization_ratio": round(ratio, 4),
                "budget_used": self.budget_used.model_dump(),
                "budget_limits": self.budget_limits.model_dump(),
            }
            if self.state not in {TaskState.BLOCKED, TaskState.CANCELLED, TaskState.COMPLETED, TaskState.FAILED}:
                self.transition(
                    target=TaskState.BLOCKED,
                    sop_step=sop_step,
                    role=Role.L1_ORCHESTRATOR,
                    event_type="BUDGET_CIRCUIT_BREAKER",
                    payload=self.human_takeover_ticket,
                )
            raise BudgetExceededError(
                f"Budget limit exceeded for task {self.contract.task_id} (ratio={ratio:.2f})"
            )
        return ratio

    # ------------------------------------------------------------------
    # Retry & Rework Caps
    # ------------------------------------------------------------------

    def register_retry(self, node_id: str, error_msg: str) -> int:
        """Increment retry counter for transient error; transition to BLOCKED if cap exceeded."""
        count = self.retry_counts.get(node_id, 0) + 1
        self.retry_counts[node_id] = count
        if count > self.contract.max_retries:
            self.human_takeover_ticket = {
                "reason": "MAX_RETRIES_EXCEEDED",
                "task_id": self.contract.task_id,
                "node_id": node_id,
                "retry_count": count,
                "last_error": error_msg,
            }
            if self.state != TaskState.BLOCKED:
                self.transition(
                    target=TaskState.BLOCKED,
                    sop_step=SopStep.SOP_03_DATA_COMPUTE,
                    role=Role.L1_ORCHESTRATOR,
                    event_type="RETRY_CAP_TRIPPED",
                    payload=self.human_takeover_ticket,
                )
            raise InvalidStateTransitionError(
                f"Node '{node_id}' exceeded max retries ({self.contract.max_retries})"
            )
        self.audit.log(
            sop_step=SopStep.SOP_03_DATA_COMPUTE,
            role=Role.L1_ORCHESTRATOR,
            generation=self.generation,
            state_from=self.state,
            state_to=self.state,
            event_type="TRANSIENT_RETRY_SCHEDULED",
            budget_used=self.budget_used,
            payload={"node_id": node_id, "attempt": count, "error": error_msg},
        )
        return count

    def register_rework(self, reason: str, failed_checks: list[str]) -> TaskState:
        """Track Auditor rework rounds; exceeding max_rework_rounds trips to BLOCKED with takeover ticket."""
        self.rework_rounds += 1
        if self.rework_rounds > self.contract.max_rework_rounds:
            self.human_takeover_ticket = {
                "reason": "MAX_REWORK_ROUNDS_EXCEEDED",
                "task_id": self.contract.task_id,
                "rework_rounds": self.rework_rounds,
                "max_rework_rounds": self.contract.max_rework_rounds,
                "failed_checks": failed_checks,
                "last_reason": reason,
            }
            return self.transition(
                target=TaskState.BLOCKED,
                sop_step=SopStep.SOP_05_AUDIT_VERIFY,
                role=Role.L2_AUDITOR,
                event_type="HUMAN_TAKEOVER_REQUIRED",
                payload=self.human_takeover_ticket,
            )

        self.revision += 1
        return self.transition(
            target=TaskState.REWORK,
            sop_step=SopStep.SOP_05_AUDIT_VERIFY,
            role=Role.L2_AUDITOR,
            event_type="REWORK_ORDERED",
            payload={
                "rework_round": self.rework_rounds,
                "new_revision": self.revision,
                "failed_checks": failed_checks,
                "reason": reason,
            },
        )
