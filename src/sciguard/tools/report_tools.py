"""Report drafting and approval-gated external publish tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..kernel.gateway import ToolGateway
from ..kernel.schemas import ApprovalToken, Lease, Role, SopStep
from ..kernel.state_machine import TaskStateMachine


def report_read_upstream(
    gateway: ToolGateway,
    file_path: str | Path,
    role: Role = Role.L3_REPORT,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
) -> str:
    """Read upstream verified output artifact via ToolGateway."""
    return gateway.read_text_file(
        role=role,
        tool_name="read_output_file",
        file_path=file_path,
        sop_step=SopStep.SOP_04_REPORT_DRAFT,
        state_machine=state_machine,
        lease=lease,
    )


def report_write_draft(
    gateway: ToolGateway,
    output_path: str | Path,
    markdown_content: str,
    role: Role = Role.L3_REPORT,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
) -> Path:
    """Write Markdown report draft to outputs/ via ToolGateway."""
    return gateway.write_text_file(
        role=role,
        tool_name="write_report_draft",
        file_path=output_path,
        content=markdown_content,
        sop_step=SopStep.SOP_04_REPORT_DRAFT,
        state_machine=state_machine,
        lease=lease,
    )


def report_publish_external(
    gateway: ToolGateway,
    approval_token: ApprovalToken | None,
    task_id: str,
    revision: int,
    payload: bytes | str | dict[str, Any],
    role: Role = Role.L3_REPORT,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
) -> dict[str, Any]:
    """Validate L0 ApprovalToken before permitting any external publication action."""
    return gateway.verify_and_consume_approval(
        role=role,
        approval_token=approval_token,
        task_id=task_id,
        revision=revision,
        payload=payload,
        action="external_publish",
        sop_step=SopStep.SOP_06_APPROVAL_GATE,
        state_machine=state_machine,
        lease=lease,
    )
