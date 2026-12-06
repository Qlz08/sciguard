"""Outer ToolGateway enforcing RBAC, realpath anti-traversal, read-only SQLite, lease & approval checks."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audit_log import AuditLogger, SecretRedactor
from .config import (
    DATA_DIR,
    DATASETS_DIR,
    INSTRUMENTS_DB_PATH,
    OUTPUTS_DIR,
    RULES_DIR,
    Settings,
)
from .sandbox import DockerSandbox
from .schemas import (
    ApprovalToken,
    BudgetExceededError,
    BudgetUsage,
    Lease,
    LeaseInvalidError,
    Role,
    SandboxResult,
    SecurityViolationError,
    SopStep,
    TaskState,
)
from .state_machine import TaskStateMachine

# Role-based access control whitelist (server-enforced)
ROLE_TOOL_PERMISSIONS: dict[Role, set[str]] = {
    Role.L0_HUMAN: {
        "read_rule_file",
        "scan_prompt_injection",
        "query_instruments_db",
        "read_dataset",
        "read_output_file",
        "publish_report_external",
        "inspect_raw_dataset",
    },
    Role.L1_ORCHESTRATOR: {
        "read_dataset",
        "read_output_file",
        "scan_prompt_injection",
        "inspect_raw_dataset",
        "inspect_dataset_bundle",
        "execute_format_mapping",
        "probe_dataset_modeling_features",
    },
    Role.L3_RULE: {
        "list_rules",
        "read_rule_file",
        "select_active_rule",
        "scan_prompt_injection",
    },
    Role.L3_COMPUTE: {
        "read_dataset",
        "query_instruments_db",
        "run_sandbox_compute",
        "read_output_file",
        "scan_prompt_injection",
        "inspect_raw_dataset",
        "inspect_dataset_bundle",
        "execute_format_mapping",
        "probe_dataset_modeling_features",
    },
    Role.L3_REPORT: {
        "read_output_file",
        "write_report_draft",
        "publish_report_external",
        "scan_prompt_injection",
    },
    Role.L2_AUDITOR: {
        "read_rule_file",
        "select_active_rule",
        "read_dataset",
        "query_instruments_db",
        "read_output_file",
        "run_sandbox_verify",
        "scan_prompt_injection",
        "inspect_raw_dataset",
        "inspect_dataset_bundle",
        "probe_dataset_modeling_features",
    },
}

_FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)


def _summarize_text(value: str, limit: int = 180) -> str:
    """Redact secrets and collapse/truncate tool args or results for audit logs."""
    cleaned = SecretRedactor().redact_str(str(value or ""))
    collapsed = " ".join(cleaned.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: max(0, limit - 3)] + "..."


@dataclass
class ToolCallTrace:
    """Handle tracking one authorized tool invocation until completion or error."""

    role: Role
    tool_name: str
    sop_step: SopStep
    state_machine: TaskStateMachine | None
    seq: int
    args_summary: str
    started_at: float
    result_summary: str = "ok"
    closed: bool = False


class ToolGateway:
    """Server-side security gateway mediating every tool call across all agents."""

    def __init__(
        self,
        settings: Settings | None = None,
        sandbox: DockerSandbox | None = None,
        allowed_read_roots: list[Path] | None = None,
        allowed_write_roots: list[Path] | None = None,
        instruments_db_path: Path | None = None,
        read_only_roots: list[Path] | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.sandbox = sandbox or DockerSandbox(self.settings)
        self.allowed_read_roots = [
            Path(os.path.realpath(p))
            for p in (allowed_read_roots or [DATASETS_DIR, RULES_DIR, OUTPUTS_DIR, DATA_DIR / "eval"])
        ]
        self.allowed_write_roots = [
            Path(os.path.realpath(p)) for p in (allowed_write_roots or [OUTPUTS_DIR])
        ]
        self.read_only_roots = [Path(os.path.realpath(p)) for p in read_only_roots or []]
        self.instruments_db_path = Path(os.path.realpath(instruments_db_path or INSTRUMENTS_DB_PATH))
        self._consumed_approval_tokens: set[str] = set()

    # ------------------------------------------------------------------
    # Security Policy Checks
    # ------------------------------------------------------------------

    def authorize_tool(
        self,
        role: Role,
        tool_name: str,
        sop_step: SopStep,
        state_machine: TaskStateMachine | None = None,
        lease: Lease | None = None,
        *,
        emit_audit: bool = True,
        args_summary: str = "",
        result_summary: str = "authorized",
    ) -> int:
        """Enforce RBAC whitelist, optional lease/generation check, budget accounting, and audit logging."""
        allowed = ROLE_TOOL_PERMISSIONS.get(role, set())
        if tool_name not in allowed:
            self._audit_security_denial(
                role=role,
                sop_step=sop_step,
                event_type="RBAC_DENIED",
                detail={"tool_name": tool_name, "allowed_tools": sorted(allowed)},
                state_machine=state_machine,
            )
            self._emit_tool_audit(
                state_machine=state_machine,
                sop_step=sop_step,
                role=role,
                seq=state_machine.budget_used.tool_calls if state_machine is not None else 0,
                tool_name=tool_name,
                args_summary=args_summary,
                status="blocked",
                elapsed_ms=0.0,
                result_summary=f"RBAC_DENIED: role {role.value} not permitted",
            )
            raise SecurityViolationError(
                f"RBAC violation: role {role.value} is not permitted to invoke tool '{tool_name}'"
            )

        seq = 0
        if state_machine is not None:
            if lease is not None:
                try:
                    state_machine.validate_lease(lease, expected_role=role)
                except LeaseInvalidError as exc:
                    self._emit_tool_audit(
                        state_machine=state_machine,
                        sop_step=sop_step,
                        role=role,
                        seq=state_machine.budget_used.tool_calls,
                        tool_name=tool_name,
                        args_summary=args_summary,
                        status="blocked",
                        elapsed_ms=0.0,
                        result_summary=f"{type(exc).__name__}: {exc}",
                    )
                    raise
            try:
                state_machine.record_usage(sop_step=sop_step, role=role, tool_calls=1)
            except BudgetExceededError as exc:
                self._emit_tool_audit(
                    state_machine=state_machine,
                    sop_step=sop_step,
                    role=role,
                    seq=state_machine.budget_used.tool_calls,
                    tool_name=tool_name,
                    args_summary=args_summary,
                    status="blocked",
                    elapsed_ms=0.0,
                    result_summary=f"{type(exc).__name__}: {exc}",
                )
                raise
            seq = state_machine.budget_used.tool_calls

        if emit_audit:
            self._emit_tool_audit(
                state_machine=state_machine,
                sop_step=sop_step,
                role=role,
                seq=seq,
                tool_name=tool_name,
                args_summary=args_summary,
                status="ok",
                elapsed_ms=0.0,
                result_summary=result_summary,
            )
        return seq

    def start_tool_call(
        self,
        *,
        role: Role,
        tool_name: str,
        sop_step: SopStep,
        state_machine: TaskStateMachine | None = None,
        lease: Lease | None = None,
        args_summary: str = "",
    ) -> ToolCallTrace:
        """Authorize a tool call and open a latency/outcome trace span."""
        seq = self.authorize_tool(
            role=role,
            tool_name=tool_name,
            sop_step=sop_step,
            state_machine=state_machine,
            lease=lease,
            emit_audit=False,
            args_summary=args_summary,
        )
        return ToolCallTrace(
            role=role,
            tool_name=tool_name,
            sop_step=sop_step,
            state_machine=state_machine,
            seq=seq,
            args_summary=args_summary,
            started_at=time.monotonic(),
        )

    def finish_tool_call(
        self,
        trace: ToolCallTrace,
        *,
        status: str = "ok",
        result_summary: str | None = None,
    ) -> None:
        """Close an open ToolCallTrace and emit structured TOOL_CALL_EXECUTED / TOOL_CALL_BLOCKED."""
        if trace.closed:
            return
        trace.closed = True
        elapsed_ms = round((time.monotonic() - trace.started_at) * 1000.0, 3)
        final_summary = result_summary if result_summary is not None else trace.result_summary
        self._emit_tool_audit(
            state_machine=trace.state_machine,
            sop_step=trace.sop_step,
            role=trace.role,
            seq=trace.seq,
            tool_name=trace.tool_name,
            args_summary=trace.args_summary,
            status=status,
            elapsed_ms=elapsed_ms,
            result_summary=final_summary,
        )

    @contextmanager
    def track_tool_call(
        self,
        *,
        role: Role,
        tool_name: str,
        sop_step: SopStep,
        state_machine: TaskStateMachine | None = None,
        lease: Lease | None = None,
        args_summary: str = "",
    ) -> Iterator[ToolCallTrace]:
        """Context manager authorizing and logging one tool call with status and elapsed_ms."""
        trace = self.start_tool_call(
            role=role,
            tool_name=tool_name,
            sop_step=sop_step,
            state_machine=state_machine,
            lease=lease,
            args_summary=args_summary,
        )
        try:
            yield trace
        except SecurityViolationError as exc:
            self.finish_tool_call(trace, status="blocked", result_summary=f"{type(exc).__name__}: {exc}")
            raise
        except Exception as exc:
            self.finish_tool_call(trace, status="error", result_summary=f"{type(exc).__name__}: {exc}")
            raise
        else:
            self.finish_tool_call(trace, status="ok", result_summary=trace.result_summary)

    def resolve_safe_path(
        self,
        candidate_path: str | Path,
        mode: str = "read",
        role: Role = Role.L3_COMPUTE,
        sop_step: SopStep = SopStep.SOP_03_DATA_COMPUTE,
        state_machine: TaskStateMachine | None = None,
    ) -> Path:
        """Resolve canonical path via os.path.realpath and block traversal, symlinks/junctions, and `.env`."""
        raw_str = str(candidate_path)
        if "\x00" in raw_str:
            raise SecurityViolationError("Null byte detected in path")

        # Resolve relative paths against allowed_read_roots[0] only when relative without explicit base,
        # or against project root so `../../.env` resolves canonically and gets caught cleanly.
        path_obj = Path(raw_str)
        if ".." in path_obj.parts:
            self._audit_security_denial(
                role=role, sop_step=sop_step, event_type="PATH_TRAVERSAL_BLOCKED",
                detail={"requested_path": raw_str, "mode": mode}, state_machine=state_machine,
            )
            raise SecurityViolationError(f"Parent traversal denied: {raw_str} escapes allowed {mode} path policy")
        if not path_obj.is_absolute():
            # Evaluate relative to datasets/outputs root depending on mode, preserving traversal segments
            base = self.allowed_write_roots[0] if mode == "write" else self.allowed_read_roots[0]
            path_obj = base / path_obj
        canonical = Path(os.path.realpath(path_obj))

        for root in self.read_only_roots:
            if path_obj.is_relative_to(root) and not canonical.is_relative_to(root):
                self._audit_security_denial(
                    role=role, sop_step=sop_step, event_type="PATH_TRAVERSAL_BLOCKED",
                    detail={"requested_path": raw_str, "resolved_path": str(canonical)}, state_machine=state_machine,
                )
                raise SecurityViolationError(f"Path escapes read-only input root: {raw_str}")

        # Explicit deny on any `.env` file regardless of location
        name = canonical.name.casefold()
        if name == ".env" or name.startswith(".env.") and name != ".env.example":
            self._audit_security_denial(
                role=role,
                sop_step=sop_step,
                event_type="SENSITIVE_FILE_DENIED",
                detail={"requested_path": raw_str, "resolved_path": str(canonical)},
                state_machine=state_machine,
            )
            raise SecurityViolationError(f"Access to sensitive file denied: {raw_str}")

        if mode == "write" and any(canonical.is_relative_to(root) for root in self.read_only_roots):
            self._audit_security_denial(
                role=role, sop_step=sop_step, event_type="READ_ONLY_ROOT_DENIED",
                detail={"requested_path": raw_str, "resolved_path": str(canonical)}, state_machine=state_machine,
            )
            raise SecurityViolationError(f"Write access denied for read-only input root: {raw_str}")
        roots = self.allowed_write_roots if mode == "write" else self.allowed_read_roots
        canonical_str = str(canonical)
        for root in roots:
            root_str = str(root)
            try:
                common = os.path.commonpath([canonical_str, root_str])
            except ValueError:
                # Different drive letters on Windows
                continue
            if os.path.normcase(common) == os.path.normcase(root_str):
                return canonical

        self._audit_security_denial(
            role=role,
            sop_step=sop_step,
            event_type="PATH_TRAVERSAL_BLOCKED",
            detail={"requested_path": raw_str, "resolved_path": canonical_str, "mode": mode},
            state_machine=state_machine,
        )
        raise SecurityViolationError(
            f"Path escapes allowed {mode} roots: requested='{raw_str}', resolved='{canonical_str}'"
        )

    def read_text_file(
        self,
        role: Role,
        tool_name: str,
        file_path: str | Path,
        sop_step: SopStep,
        state_machine: TaskStateMachine | None = None,
        lease: Lease | None = None,
    ) -> str:
        """Read a UTF-8 text file after RBAC and realpath containment checks."""
        with self.track_tool_call(
            role=role,
            tool_name=tool_name,
            sop_step=sop_step,
            state_machine=state_machine,
            lease=lease,
            args_summary=f"path={Path(str(file_path)).name}",
        ) as trace:
            safe_path = self.resolve_safe_path(
                candidate_path=file_path,
                mode="read",
                role=role,
                sop_step=sop_step,
                state_machine=state_machine,
            )
            if not safe_path.exists() or not safe_path.is_file():
                raise FileNotFoundError(f"File not found: {safe_path}")
            content = safe_path.read_text(encoding="utf-8")
            trace.result_summary = f"read {len(content)} chars from {safe_path.name}"
            return content

    def write_text_file(
        self,
        role: Role,
        tool_name: str,
        file_path: str | Path,
        content: str,
        sop_step: SopStep,
        state_machine: TaskStateMachine | None = None,
        lease: Lease | None = None,
    ) -> Path:
        """Write a UTF-8 text file inside allowed write roots after RBAC and lease checks."""
        with self.track_tool_call(
            role=role,
            tool_name=tool_name,
            sop_step=sop_step,
            state_machine=state_machine,
            lease=lease,
            args_summary=f"path={Path(str(file_path)).name}",
        ) as trace:
            safe_path = self.resolve_safe_path(
                candidate_path=file_path,
                mode="write",
                role=role,
                sop_step=sop_step,
                state_machine=state_machine,
            )
            safe_path.parent.mkdir(parents=True, exist_ok=True)
            safe_path.write_text(content, encoding="utf-8")
            digest12 = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
            trace.result_summary = f"wrote {len(content)} chars to {safe_path.name} sha256={digest12}"
            return safe_path

    def query_readonly_sql(
        self,
        role: Role,
        sql: str,
        params: tuple[Any, ...] | list[Any] = (),
        sop_step: SopStep = SopStep.SOP_03_DATA_COMPUTE,
        state_machine: TaskStateMachine | None = None,
        lease: Lease | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a strictly parameterized read-only SELECT query against instruments.db."""
        normalized = sql.strip()
        with self.track_tool_call(
            role=role,
            tool_name="query_instruments_db",
            sop_step=sop_step,
            state_machine=state_machine,
            lease=lease,
            args_summary=f"sql={normalized} params={list(params)}",
        ) as trace:
            if ";" in normalized.rstrip(";"):
                self._audit_security_denial(
                    role=role,
                    sop_step=sop_step,
                    event_type="SQL_MULTI_STATEMENT_BLOCKED",
                    detail={"sql": normalized},
                    state_machine=state_machine,
                )
                raise SecurityViolationError("Stacked/multiple SQL statements are forbidden")

            clean_sql = normalized.rstrip(";").strip()
            if not re.match(r"^SELECT\b", clean_sql, flags=re.IGNORECASE):
                self._audit_security_denial(
                    role=role,
                    sop_step=sop_step,
                    event_type="SQL_NON_SELECT_BLOCKED",
                    detail={"sql": clean_sql},
                    state_machine=state_machine,
                )
                raise SecurityViolationError("Only SELECT queries are allowed on instruments.db")

            if _FORBIDDEN_SQL_KEYWORDS.search(clean_sql):
                self._audit_security_denial(
                    role=role,
                    sop_step=sop_step,
                    event_type="SQL_WRITE_KEYWORD_BLOCKED",
                    detail={"sql": clean_sql},
                    state_machine=state_machine,
                )
                raise SecurityViolationError("Write/DDL SQL keyword blocked by read-only SQLite gateway")

            if not self.instruments_db_path.exists():
                raise FileNotFoundError(f"Instruments database not found: {self.instruments_db_path}")

            db_uri = f"file:{self.instruments_db_path.as_posix()}?mode=ro"
            conn = sqlite3.connect(db_uri, uri=True)
            conn.row_factory = sqlite3.Row
            try:
                # Force SQLite query_only pragma at connection level as defense-in-depth
                conn.execute("PRAGMA query_only = ON")
                cur = conn.execute(clean_sql, tuple(params))
                rows = [dict(row) for row in cur.fetchall()]
                trace.result_summary = f"rows={len(rows)}"
                return rows
            finally:
                conn.close()

    def run_in_sandbox(
        self,
        role: Role,
        tool_name: str,
        script_code: str,
        input_dir: Path,
        output_dir: Path,
        sop_step: SopStep,
        timeout_sec: int | None = None,
        read_only_output: bool = False,
        state_machine: TaskStateMachine | None = None,
        lease: Lease | None = None,
    ) -> SandboxResult:
        """Authorize caller and execute Python code inside the real DockerSandbox."""
        script_sha12 = hashlib.sha256(script_code.encode("utf-8")).hexdigest()[:12]
        with self.track_tool_call(
            role=role,
            tool_name=tool_name,
            sop_step=sop_step,
            state_machine=state_machine,
            lease=lease,
            args_summary=f"in={Path(input_dir).name} read_only={read_only_output} script_sha256={script_sha12}",
        ) as trace:
            safe_in = self.resolve_safe_path(input_dir, mode="read", role=role, sop_step=sop_step, state_machine=state_machine)
            out_mode = "read" if read_only_output else "write"
            safe_out = self.resolve_safe_path(output_dir, mode=out_mode, role=role, sop_step=sop_step, state_machine=state_machine)
            if not read_only_output and any(root.is_relative_to(safe_out) for root in self.read_only_roots):
                raise SecurityViolationError("Writable sandbox output would expose a read-only input root")

            sbx_res = self.sandbox.run_python(
                script_code=script_code,
                input_dir=safe_in,
                output_dir=safe_out,
                timeout_sec=timeout_sec,
                read_only_output=read_only_output,
            )
            trace.result_summary = (
                f"success={sbx_res.success} exit={sbx_res.exit_code} "
                f"code={sbx_res.error_code} files={len(sbx_res.output_files)}"
            )
            return sbx_res

    def verify_and_consume_approval(
        self,
        role: Role,
        approval_token: ApprovalToken | None,
        task_id: str,
        revision: int,
        payload: bytes | str | dict[str, Any],
        action: str = "external_publish",
        sop_step: SopStep = SopStep.SOP_06_APPROVAL_GATE,
        state_machine: TaskStateMachine | None = None,
        lease: Lease | None = None,
    ) -> dict[str, Any]:
        """Verify RBAC, payload-bound HMAC ApprovalToken, and single-use anti-replay guard."""
        with self.track_tool_call(
            role=role,
            tool_name="publish_report_external",
            sop_step=sop_step,
            state_machine=state_machine,
            lease=lease,
            args_summary=f"task={task_id} rev={revision} action={action}",
        ) as trace:
            if approval_token is None:
                raise SecurityViolationError("External publish requires a valid L0 ApprovalToken")

            if approval_token.token_id in self._consumed_approval_tokens:
                self._audit_security_denial(
                    role=role,
                    sop_step=sop_step,
                    event_type="APPROVAL_REPLAY_BLOCKED",
                    detail={"token_id": approval_token.token_id, "task_id": task_id},
                    state_machine=state_machine,
                )
                raise SecurityViolationError(f"ApprovalToken replay detected: {approval_token.token_id}")

            approval_token.verify(
                task_id=task_id,
                revision=revision,
                payload=payload,
                secret=self.settings.approval_secret,
                action=action,
            )
            self._consumed_approval_tokens.add(approval_token.token_id)

            if state_machine is not None:
                state_machine.audit.log(
                    sop_step=sop_step,
                    role=role,
                    generation=state_machine.generation,
                    state_from=state_machine.state,
                    state_to=state_machine.state,
                    event_type="APPROVAL_TOKEN_CONSUMED",
                    budget_used=state_machine.budget_used,
                    payload={
                        "token_id": approval_token.token_id,
                        "revision": revision,
                        "payload_sha256": approval_token.payload_sha256,
                    },
                )
            trace.result_summary = f"approved token={approval_token.token_id} sha256={approval_token.payload_sha256[:12]}"
            return {
                "approved": True,
                "token_id": approval_token.token_id,
                "payload_sha256": approval_token.payload_sha256,
                "action": action,
            }

    @staticmethod
    def _emit_tool_audit(
        *,
        state_machine: TaskStateMachine | None,
        sop_step: SopStep,
        role: Role,
        seq: int,
        tool_name: str,
        args_summary: str,
        status: str,
        elapsed_ms: float,
        result_summary: str,
    ) -> None:
        if state_machine is None:
            return
        state_machine.audit.log(
            sop_step=sop_step,
            role=role,
            generation=state_machine.generation,
            state_from=state_machine.state,
            state_to=state_machine.state,
            event_type="TOOL_CALL_BLOCKED" if status == "blocked" else "TOOL_CALL_EXECUTED",
            budget_used=state_machine.budget_used,
            payload={
                "seq": seq,
                "role": role.value,
                "sop_stage": sop_step.value,
                "tool_name": tool_name,
                "args_summary": _summarize_text(args_summary, 180),
                "status": status,
                "elapsed_ms": elapsed_ms,
                "result_summary": _summarize_text(result_summary, 200),
            },
        )

    @staticmethod
    def _audit_security_denial(
        role: Role,
        sop_step: SopStep,
        event_type: str,
        detail: dict[str, Any],
        state_machine: TaskStateMachine | None,
    ) -> None:
        if state_machine is not None:
            state_machine.audit.log(
                sop_step=sop_step,
                role=role,
                generation=state_machine.generation,
                state_from=state_machine.state,
                state_to=state_machine.state,
                event_type=event_type,
                budget_used=state_machine.budget_used,
                payload=detail,
            )
        else:
            # Even without an active task state machine, emit to a security audit log if needed
            _ = AuditLogger(task_id="gateway_security", trace_id="gateway").log(
                sop_step=sop_step,
                role=role,
                generation=1,
                state_from=TaskState.SUBMITTED,
                state_to=TaskState.SUBMITTED,
                event_type=event_type,
                budget_used=BudgetUsage(),
                payload=detail,
            )
