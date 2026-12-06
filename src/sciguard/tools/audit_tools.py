"""L2 Auditor independent read-only verification tools."""

from __future__ import annotations

from pathlib import Path

from ..kernel.gateway import ToolGateway
from ..kernel.schemas import Lease, Role, SandboxResult, SopStep
from ..kernel.state_machine import TaskStateMachine


def audit_read_output(
    gateway: ToolGateway,
    file_path: str | Path,
    role: Role = Role.L2_AUDITOR,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
) -> str:
    """Read task output artifact for independent audit."""
    return gateway.read_text_file(
        role=role,
        tool_name="read_output_file",
        file_path=file_path,
        sop_step=SopStep.SOP_05_AUDIT_VERIFY,
        state_machine=state_machine,
        lease=lease,
    )


def audit_verify_in_sandbox(
    gateway: ToolGateway,
    script_code: str,
    input_dir: Path,
    output_dir: Path,
    role: Role = Role.L2_AUDITOR,
    timeout_sec: int | None = None,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
) -> SandboxResult:
    """Run independent verification script in DockerSandbox with /workspace/out mounted read-only."""
    return gateway.run_in_sandbox(
        role=role,
        tool_name="run_sandbox_verify",
        script_code=script_code,
        input_dir=input_dir,
        output_dir=output_dir,
        sop_step=SopStep.SOP_05_AUDIT_VERIFY,
        timeout_sec=timeout_sec,
        read_only_output=True,
        state_machine=state_machine,
        lease=lease,
    )
