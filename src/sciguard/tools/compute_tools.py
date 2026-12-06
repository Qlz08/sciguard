"""Data reading and isolated Docker sandbox computation tools."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from ..kernel.gateway import ToolGateway
from ..kernel.schemas import Lease, Role, SandboxResult, SopStep
from ..kernel.state_machine import TaskStateMachine


def compute_read_dataset(
    gateway: ToolGateway,
    dataset_path: str | Path,
    role: Role = Role.L3_COMPUTE,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
) -> dict[str, Any]:
    """Read a CSV dataset safely via ToolGateway and return parsed headers, rows, and raw text."""
    raw_text = gateway.read_text_file(
        role=role,
        tool_name="read_dataset",
        file_path=dataset_path,
        sop_step=SopStep.SOP_03_DATA_COMPUTE,
        state_machine=state_machine,
        lease=lease,
    )
    reader = csv.DictReader(io.StringIO(raw_text))
    fieldnames = list(reader.fieldnames or [])
    rows = [dict(row) for row in reader]
    return {
        "dataset_path": str(dataset_path),
        "fieldnames": fieldnames,
        "row_count": len(rows),
        "rows": rows,
        "raw_text": raw_text,
    }


def compute_run_sandbox(
    gateway: ToolGateway,
    script_code: str,
    input_dir: Path,
    output_dir: Path,
    role: Role = Role.L3_COMPUTE,
    timeout_sec: int | None = None,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
) -> SandboxResult:
    """Execute Python computation code inside the real DockerSandbox."""
    return gateway.run_in_sandbox(
        role=role,
        tool_name="run_sandbox_compute",
        script_code=script_code,
        input_dir=input_dir,
        output_dir=output_dir,
        sop_step=SopStep.SOP_03_DATA_COMPUTE,
        timeout_sec=timeout_sec,
        read_only_output=False,
        state_machine=state_machine,
        lease=lease,
    )
