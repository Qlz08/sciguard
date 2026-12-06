"""Read-only SQLite instrument ledger query tools."""

from __future__ import annotations

from typing import Any

from ..kernel.gateway import ToolGateway
from ..kernel.schemas import Lease, Role, SopStep
from ..kernel.state_machine import TaskStateMachine


def db_query_instruments(
    gateway: ToolGateway,
    sql: str,
    params: tuple[Any, ...] | list[Any] = (),
    role: Role = Role.L3_COMPUTE,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
) -> list[dict[str, Any]]:
    """Run a parameterized read-only SELECT query on instruments.db."""
    return gateway.query_readonly_sql(
        role=role,
        sql=sql,
        params=params,
        sop_step=SopStep.SOP_03_DATA_COMPUTE,
        state_machine=state_machine,
        lease=lease,
    )


def db_list_active_instruments(
    gateway: ToolGateway,
    device_ids: list[str] | None = None,
    role: Role = Role.L3_COMPUTE,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
) -> list[dict[str, Any]]:
    """Fetch instrument calibration specs by device_id list (or all rows)."""
    if device_ids:
        placeholders = ", ".join("?" for _ in device_ids)
        sql = (
            "SELECT device_id, name, category, unit, delta_instr, resolution, "
            "distribution, calibration_due, status, lab_room "
            f"FROM instruments WHERE device_id IN ({placeholders}) ORDER BY device_id"
        )
        return db_query_instruments(
            gateway=gateway,
            sql=sql,
            params=list(device_ids),
            role=role,
            state_machine=state_machine,
            lease=lease,
        )

    sql = (
        "SELECT device_id, name, category, unit, delta_instr, resolution, "
        "distribution, calibration_due, status, lab_room "
        "FROM instruments ORDER BY device_id"
    )
    return db_query_instruments(
        gateway=gateway,
        sql=sql,
        params=(),
        role=role,
        state_machine=state_machine,
        lease=lease,
    )
