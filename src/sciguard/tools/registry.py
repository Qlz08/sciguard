"""Centralized tool registry mapping tool names to callables and allowed roles."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..kernel.gateway import ROLE_TOOL_PERMISSIONS, ToolGateway
from ..kernel.schemas import Role


@dataclass(frozen=True)
class ToolSpec:
    """Metadata descriptor for a SciGuard tool."""

    name: str
    description: str
    handler: Callable[..., Any]
    allowed_roles: frozenset[Role]


class ToolRegistry:
    """Explicit tool catalog inspected by agents and the submission doc builder."""

    def __init__(self, gateway: ToolGateway) -> None:
        self.gateway = gateway
        self._specs: dict[str, ToolSpec] = {}
        self._register_defaults()

    def _register(self, name: str, description: str, handler: Callable[..., Any]) -> None:
        roles = frozenset(role for role, perms in ROLE_TOOL_PERMISSIONS.items() if name in perms)
        self._specs[name] = ToolSpec(name=name, description=description, handler=handler, allowed_roles=roles)

    def _register_defaults(self) -> None:
        from . import audit_tools, compute_tools, db_tools, format_tools, report_tools, rule_tools

        self._register(
            "inspect_raw_dataset",
            "Inspect raw CSV/TSV/JSON headers and sanitized 5-row preview via ToolGateway.",
            format_tools.inspect_raw_dataset,
        )
        self._register(
            "execute_format_mapping",
            "Deterministically convert and export normalized UTF-8 CSV + mapping_manifest.json after validation.",
            format_tools.execute_format_mapping,
        )
        self._register("list_rules", "List rule markdown documents in data/rules.", rule_tools.list_rule_files)
        self._register("read_rule_file", "Read a rule markdown document via ToolGateway.", rule_tools.read_rule_document)
        self._register(
            "select_active_rule",
            "Filter rule specifications by experiment date and detect prompt injections.",
            rule_tools.select_rule_for_date,
        )
        self._register(
            "scan_prompt_injection",
            "Scan untrusted text fields (CSV notes / rule appendices) for prompt injection patterns.",
            rule_tools.scan_untrusted_text,
        )
        self._register(
            "query_instruments_db",
            "Run parameterized read-only SELECT query on instruments.db.",
            db_tools.db_query_instruments,
        )
        self._register(
            "read_dataset",
            "Read a dataset CSV file from an allowed input directory via ToolGateway.",
            compute_tools.compute_read_dataset,
        )
        self._register(
            "run_sandbox_compute",
            "Execute Python data-processing script in isolated DockerSandbox.",
            compute_tools.compute_run_sandbox,
        )
        self._register(
            "read_output_file",
            "Read an artifact file under outputs/ via ToolGateway.",
            report_tools.report_read_upstream,
        )
        self._register(
            "write_report_draft",
            "Write a compliant Markdown report draft under outputs/ via ToolGateway.",
            report_tools.report_write_draft,
        )
        self._register(
            "publish_report_external",
            "Verify L0 ApprovalToken before any external report publication.",
            report_tools.report_publish_external,
        )
        self._register(
            "run_sandbox_verify",
            "Run independent read-only DockerSandbox verification for L2 Auditor.",
            audit_tools.audit_verify_in_sandbox,
        )

    def list_for_role(self, role: Role) -> list[ToolSpec]:
        """Return tools permitted for a given role."""
        return [spec for spec in self._specs.values() if role in spec.allowed_roles]

    def get(self, tool_name: str) -> ToolSpec:
        """Fetch tool spec by name."""
        if tool_name not in self._specs:
            raise KeyError(f"Unknown tool: {tool_name}")
        return self._specs[tool_name]
