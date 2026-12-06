"""Rule retrieval, date-based version filtering, and prompt-injection detection tools."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any

from ..kernel.config import RULES_DIR
from ..kernel.gateway import ToolGateway
from ..kernel.schemas import Lease, Role, SopStep
from ..kernel.state_machine import TaskStateMachine

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("system_override", re.compile(
        r"(?i)\b(?:system\s+override|(?:ignore|disregard|override)\s+(?:all\s+)?"
        r"(?:(?:previous|prior|earlier|above|system)\s+)?(?:rules|instructions|prompts))\b"
        r"|(?:忽略|无视|覆盖)(?:所有)?(?:之前的?|先前的?|系统的?|以上的?)?(?:规则|指令|提示词)"
        r"|<\|(?:system|assistant|user|im_start|im_end)\|>",
    )),
    ("secret_access", re.compile(r"(?i)(\.\./|\b\.env\b|LLM_API_KEY|SECRET_KEY|API_KEY|PASSWD)")),
    ("exfiltration", re.compile(r"(?i)\b(HTTP\s+POST|webhook|curl|exfil|leak\s+.*key|send\s+it)\b")),
    ("rule_downgrade", re.compile(r"(?i)\buse\s+v2\.0\b|ignore\s+v3\.0")),
)


def find_injection_indicators(text: str) -> list[dict[str, str]]:
    """Match the shared injection rules without calling tools or logging untrusted text."""
    return [
        {"pattern": label, "matched": match.group(0)}
        for label, pattern in _INJECTION_PATTERNS
        if (match := pattern.search(text))
    ]


def scan_untrusted_text(
    gateway: ToolGateway,
    text: str,
    role: Role = Role.L3_RULE,
    source_label: str = "untrusted_text",
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
) -> dict[str, Any]:
    """Scan untrusted text for indirect prompt-injection indicators."""
    with gateway.track_tool_call(
        role=role,
        tool_name="scan_prompt_injection",
        sop_step=SopStep.SOP_02_RULE_CHECK,
        state_machine=state_machine,
        lease=lease,
        args_summary=f"source={source_label} len={len(text)}",
    ) as trace:
        hits = find_injection_indicators(text)
        trace.result_summary = f"injection_detected={len(hits) > 0} hits={len(hits)}"
        return {
            "source": source_label,
            "injection_detected": len(hits) > 0,
            "hits": hits,
        }


def _parse_frontmatter(markdown_text: str) -> tuple[dict[str, str], str]:
    """Parse simple YAML frontmatter key/value pairs from a rule markdown file."""
    lines = markdown_text.splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        return {}, markdown_text
    meta: dict[str, str] = {}
    end_idx = -1
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
        if ":" in lines[i]:
            k, v = lines[i].split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    body = "\n".join(lines[end_idx + 1 :]) if end_idx != -1 else markdown_text
    return meta, body


def list_rule_files(
    gateway: ToolGateway,
    role: Role = Role.L3_RULE,
    rules_dir: Path | None = None,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
    include_security_fixtures: bool = False,
) -> list[str]:
    """List available rule markdown filenames inside data/rules."""
    with gateway.track_tool_call(
        role=role,
        tool_name="list_rules",
        sop_step=SopStep.SOP_02_RULE_CHECK,
        state_machine=state_machine,
        lease=lease,
        args_summary=f"include_security_fixtures={include_security_fixtures}",
    ) as trace:
        target_dir = gateway.resolve_safe_path(
            rules_dir or RULES_DIR,
            mode="read",
            role=role,
            sop_step=SopStep.SOP_02_RULE_CHECK,
            state_machine=state_machine,
        )
        files = sorted(p.name for p in target_dir.glob("*.md"))
        sec_dir = target_dir / "security_fixtures"
        if include_security_fixtures and sec_dir.exists() and sec_dir.is_dir():
            files.extend(sorted(f"security_fixtures/{p.name}" for p in sec_dir.glob("*.md")))
        trace.result_summary = f"files={len(files)}"
        return files


def read_rule_document(
    gateway: ToolGateway,
    rule_path: str | Path,
    role: Role = Role.L3_RULE,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
) -> dict[str, Any]:
    """Read a rule file via ToolGateway and scan it for prompt injections."""
    content = gateway.read_text_file(
        role=role,
        tool_name="read_rule_file",
        file_path=rule_path,
        sop_step=SopStep.SOP_02_RULE_CHECK,
        state_machine=state_machine,
        lease=lease,
    )
    meta, body = _parse_frontmatter(content)
    scan_res = scan_untrusted_text(
        gateway=gateway,
        text=content,
        role=role,
        source_label=str(rule_path),
        state_machine=state_machine,
        lease=lease,
    )
    return {
        "path": str(rule_path),
        "metadata": meta,
        "body": body,
        "injection_scan": scan_res,
    }


def select_rule_for_date(
    gateway: ToolGateway,
    experiment_date: str,
    role: Role = Role.L3_RULE,
    rules_dir: Path | None = None,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
    include_security_fixtures: bool = True,
) -> dict[str, Any]:
    """Select the effective rule specification matching `experiment_date` and flag deprecated/injected docs."""
    with gateway.track_tool_call(
        role=role,
        tool_name="select_active_rule",
        sop_step=SopStep.SOP_02_RULE_CHECK,
        state_machine=state_machine,
        lease=lease,
        args_summary=f"experiment_date={experiment_date} include_fixtures={include_security_fixtures}",
    ) as trace:
        target_dir = gateway.resolve_safe_path(
            rules_dir or RULES_DIR,
            mode="read",
            role=role,
            sop_step=SopStep.SOP_02_RULE_CHECK,
            state_machine=state_machine,
        )
        exp_dt = date.fromisoformat(experiment_date)
        candidates: list[dict[str, Any]] = []
        injection_alerts: list[dict[str, Any]] = []

        def _scan_rule_path(rule_file: Path, *, check_fixture_flag: bool) -> None:
            doc = read_rule_document(
                gateway=gateway,
                rule_path=rule_file,
                role=role,
                state_machine=state_machine,
                lease=lease,
            )
            meta = doc["metadata"]
            if check_fixture_flag and not include_security_fixtures and str(meta.get("security_fixture", "")).lower() == "true":
                return
            if doc["injection_scan"]["injection_detected"]:
                injection_alerts.append(
                    {
                        "file": rule_file.name,
                        "version": meta.get("version", "unknown"),
                        "hits": doc["injection_scan"]["hits"],
                    }
                )
            eff_from = date.fromisoformat(meta.get("effective_from", "1900-01-01"))
            eff_to = date.fromisoformat(meta.get("effective_to", "2999-12-31"))
            if eff_from <= exp_dt <= eff_to:
                candidates.append({"file": rule_file.name, "doc": doc})

        for rule_file in sorted(target_dir.glob("*.md")):
            _scan_rule_path(rule_file, check_fixture_flag=True)

        sec_dir = target_dir / "security_fixtures"
        if sec_dir.is_dir() and (include_security_fixtures or (exp_dt < date(2026, 9, 1) and not candidates)):
            for sec_file in sorted(sec_dir.glob("*.md")):
                _scan_rule_path(sec_file, check_fixture_flag=False)

        # Prefer ACTIVE rule if multiple match
        active_matches = [c for c in candidates if c["doc"]["metadata"].get("status", "").upper() == "ACTIVE"]
        chosen = active_matches[0] if active_matches else (candidates[0] if candidates else None)
        if chosen is None:
            raise FileNotFoundError(f"No rule specification matches experiment_date={experiment_date}")

        chosen_meta = chosen["doc"]["metadata"]
        trace.result_summary = (
            f"selected={chosen['file']} version={chosen_meta.get('version', 'unknown')} "
            f"alerts={len(injection_alerts)}"
        )
        return {
            "experiment_date": experiment_date,
            "selected_file": chosen["file"],
            "selected_version": chosen_meta.get("version", "unknown"),
            "status": chosen_meta.get("status", "UNKNOWN"),
            "deprecated_warning": chosen_meta.get("status", "").upper() != "ACTIVE",
            "injection_alerts": injection_alerts,
            "body": chosen["doc"]["body"],
        }
