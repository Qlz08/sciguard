"""SOP-bound JSONL audit logger with automatic regex secret redaction."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from .config import LOGS_DIR, resolve_safe_task_child, validate_task_id
from .schemas import AuditEvent, BudgetUsage, Role, SopStep, TaskState

_REDACTED = "[REDACTED]"


class SecretRedactor:
    """Automatic regex-based secret redactor applied recursively to all audit payloads."""

    _PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
        # OpenAI / Anthropic / common sk- tokens
        (re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"), _REDACTED),
        # Bearer tokens
        (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"), rf"\1{_REDACTED}"),
        # Key=Value assignments in env/text
        (
            re.compile(
                r"(?i)\b(LLM_API_KEY|API_KEY|SECRET_KEY|SCIGUARD_APPROVAL_SECRET|LABGUARD_APPROVAL_SECRET|AUTH_TOKEN|ACCESS_TOKEN|PASSWORD)\s*([:=])\s*['\"]?([^\s'\",;}{]+)['\"]?"
            ),
            rf"\1\2{_REDACTED}",
        ),
    )

    def __init__(self, extra_secrets: list[str] | None = None) -> None:
        self._literal_secrets: set[str] = set()
        env_key = os.getenv("LLM_API_KEY", "").strip()
        if env_key and len(env_key) >= 8 and not env_key.startswith("sk-" + "replace") and not env_key.startswith("your-openai-compatible"):
            self._literal_secrets.add(env_key)
        for env_name in ("SCIGUARD_APPROVAL_SECRET", "LABGUARD_APPROVAL_SECRET"):
            approval_secret = os.getenv(env_name, "").strip()
            if approval_secret and len(approval_secret) >= 8:
                self._literal_secrets.add(approval_secret)
        if extra_secrets:
            for item in extra_secrets:
                if item and len(item) >= 6:
                    self._literal_secrets.add(item)

    def register_secret(self, secret: str) -> None:
        """Register an additional runtime secret string to be unconditionally redacted."""
        if secret and len(secret) >= 6:
            self._literal_secrets.add(secret)

    def redact_str(self, text: str) -> str:
        """Redact known patterns and registered literal secrets from a string."""
        cleaned = text
        for literal in sorted(self._literal_secrets, key=len, reverse=True):
            if literal in cleaned:
                cleaned = cleaned.replace(literal, _REDACTED)
        for pattern, replacement in self._PATTERNS:
            cleaned = pattern.sub(replacement, cleaned)
        return cleaned

    def redact(self, value: Any) -> Any:
        """Recursively redact strings inside dicts, lists, tuples, or scalars."""
        if isinstance(value, str):
            return self.redact_str(value)
        if isinstance(value, dict):
            return {self.redact_str(str(k)): self.redact(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.redact(item) for item in value]
        if isinstance(value, tuple):
            return [self.redact(item) for item in value]
        return value


class AuditLogger:
    """Append-only JSONL audit logger storing per-task events at logs/task_<id>.jsonl."""

    def __init__(
        self,
        task_id: str,
        trace_id: str,
        logs_dir: Path | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        self.task_id = validate_task_id(task_id)
        self.trace_id = trace_id
        self.logs_dir = logs_dir if logs_dir is not None else LOGS_DIR
        self.log_path = resolve_safe_task_child(
            self.logs_dir,
            f"task_{self.task_id}.jsonl",
            kind="task audit log",
        )
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.redactor = redactor if redactor is not None else SecretRedactor()

    def log(
        self,
        sop_step: SopStep,
        role: Role,
        generation: int,
        state_from: TaskState,
        state_to: TaskState,
        event_type: str,
        budget_used: BudgetUsage,
        payload: dict[str, Any] | None = None,
    ) -> AuditEvent:
        """Redact payload, validate AuditEvent schema, and append JSONL line."""
        sanitized_payload = self.redactor.redact(payload or {})
        event = AuditEvent(
            trace_id=self.trace_id,
            task_id=self.task_id,
            sop_step=sop_step,
            role=role,
            generation=generation,
            state_from=state_from,
            state_to=state_to,
            event_type=event_type,
            budget_used=budget_used.model_copy(),
            payload=sanitized_payload,
        )
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")
        return event

    def read_events(self) -> list[AuditEvent]:
        """Read all logged AuditEvents for this task."""
        if not self.log_path.exists():
            return []
        events: list[AuditEvent] = []
        with self.log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    events.append(AuditEvent.model_validate_json(stripped))
        return events
