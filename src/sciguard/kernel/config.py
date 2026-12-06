"""Central configuration and path management for SciGuard.

Loads configuration exclusively from environment variables / `.env` via python-dotenv.
Never hardcodes real API keys.
"""

from __future__ import annotations

import os
import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from .schemas import SecurityViolationError

# Resolve project root from src/sciguard/kernel/config.py -> ../../../..
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
DATA_DIR: Path = PROJECT_ROOT / "data"
BENCHMARKS_DIR: Path = PROJECT_ROOT / "benchmarks"
SAMPLE_DATASETS_DIR: Path = BENCHMARKS_DIR / "sample_datasets"
DATASETS_DIR: Path = SAMPLE_DATASETS_DIR
RULES_DIR: Path = DATA_DIR / "rules"
EVAL_DIR: Path = DATA_DIR / "eval"
INSTRUMENTS_DB_PATH: Path = DATA_DIR / "instruments.db"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
SKILLS_DIR: Path = PROJECT_ROOT / "skills"
DOCKER_DIR: Path = PROJECT_ROOT / "docker"
DOCKER_POLICY_PATH: Path = DOCKER_DIR / "sandbox_policy.yaml"


def _env_first(*names: str, default: str = "") -> str:
    """Return the first non-empty environment variable among ``names`` (fallback to ``default``)."""
    for name in names:
        val = os.getenv(name)
        if val is not None and val.strip() != "":
            return val.strip()
    return default

_SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_WINDOWS_RESERVED_DEVICE_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def validate_task_id(task_id: str) -> str:
    """Enforce strict safe whitelist for task_id to prevent host path traversal and device names."""
    if not isinstance(task_id, str):
        raise SecurityViolationError("Invalid task_id: must be a string")
    if not task_id or task_id != task_id.strip():
        raise SecurityViolationError(f"Invalid task_id '{task_id}': empty or leading/trailing whitespace")
    if "\x00" in task_id or ".." in task_id or "/" in task_id or "\\" in task_id or ":" in task_id:
        raise SecurityViolationError(f"Unsafe characters/traversal sequence rejected in task_id: '{task_id}'")
    if task_id.endswith(".") or not _SAFE_TASK_ID_RE.fullmatch(task_id):
        raise SecurityViolationError(
            f"task_id '{task_id}' violates strict whitelist ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$"
        )
    stem = task_id.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_DEVICE_NAMES:
        raise SecurityViolationError(f"Reserved Windows device name rejected in task_id: '{task_id}'")
    return task_id


def resolve_safe_task_child(root: Path, child_name: str, *, kind: str = "task path") -> Path:
    """Resolve child under root and assert strict containment without creating directories."""
    if not child_name or "\x00" in child_name or "/" in child_name or "\\" in child_name or ":" in child_name or ".." in child_name:
        raise SecurityViolationError(f"Unsafe {kind} component rejected: '{child_name}'")
    resolved_root = root.resolve(strict=False)
    resolved_target = (resolved_root / child_name).resolve(strict=False)
    if not resolved_target.is_relative_to(resolved_root) or resolved_target == resolved_root:
        raise SecurityViolationError(
            f"Host {kind} escapes root boundary: target='{resolved_target}', root='{resolved_root}'"
        )
    return resolved_target


def load_env(env_path: Path | None = None) -> None:
    """Load `.env` into process environment without overriding existing env vars."""
    target = env_path if env_path is not None else PROJECT_ROOT / ".env"
    if target.exists():
        load_dotenv(dotenv_path=target, override=False)


def load_sandbox_policy(policy_path: Path | None = None) -> dict[str, Any]:
    """Load Docker sandbox runtime policy from YAML."""
    target = policy_path if policy_path is not None else DOCKER_POLICY_PATH
    if not target.exists():
        return {}
    with target.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


_WEAK_OR_PLACEHOLDER_SECRETS: frozenset[str] = frozenset(
    {
        "dev-local-approval-secret-change-me",
        "dev-secret",
        "changeme",
        "change-me",
        "secret",
        "test",
        "default",
        "password",
        "replace-with-strong-random-secret",
        "your-approval-secret-here",
    }
)
_MIN_APPROVAL_SECRET_LEN = 16
# Per-process 256-bit CSPRNG secret used only when strict mode is disabled and no env secret is set.
# Never logged or persisted; invalidated automatically on process exit.
_PROCESS_EPHEMERAL_APPROVAL_SECRET: str = secrets.token_urlsafe(32)


def _is_strict_approval_mode() -> bool:
    raw = _env_first("SCIGUARD_STRICT_APPROVAL_SECRET", "LABGUARD_STRICT_APPROVAL_SECRET", default="")
    return raw.lower() in {"1", "true", "yes", "on"}


def resolve_approval_secret(env_value: str | None = None, *, strict: bool | None = None) -> tuple[str, bool]:
    """Resolve ApprovalToken HMAC secret without any static hardcoded fallback.

    Returns ``(secret, is_ephemeral)``.
    - If ``SCIGUARD_APPROVAL_SECRET`` (or legacy ``LABGUARD_APPROVAL_SECRET`` / explicit ``env_value``)
      is provided, rejects known weak/placeholder strings and secrets shorter than 16 characters.
    - If unset/blank: fails closed when ``strict`` / ``SCIGUARD_STRICT_APPROVAL_SECRET`` is
      enabled; otherwise returns a per-process 256-bit ``secrets.token_urlsafe(32)`` secret.
    """
    raw = (
        _env_first("SCIGUARD_APPROVAL_SECRET", "LABGUARD_APPROVAL_SECRET", default="")
        if env_value is None
        else env_value.strip()
    )
    strict_mode = _is_strict_approval_mode() if strict is None else strict
    if raw:
        if raw.lower() in _WEAK_OR_PLACEHOLDER_SECRETS or len(raw) < _MIN_APPROVAL_SECRET_LEN:
            raise ValueError(
                "Insecure or placeholder SCIGUARD_APPROVAL_SECRET rejected. "
                "Generate a strong random secret via "
                '`python -c "import secrets; print(secrets.token_urlsafe(32))"` '
                "and set SCIGUARD_APPROVAL_SECRET in your environment."
            )
        return raw, False
    if strict_mode:
        raise ValueError(
            "SCIGUARD_APPROVAL_SECRET is required when SCIGUARD_STRICT_APPROVAL_SECRET is enabled "
            "(fail-closed). Generate one with "
            '`python -c "import secrets; print(secrets.token_urlsafe(32))"`.'
        )
    return _PROCESS_EPHEMERAL_APPROVAL_SECRET, True


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings derived from environment and policy files."""

    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "https://api.deepseek.com"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "deepseek-chat"))
    docker_image: str = field(
        default_factory=lambda: _env_first("SCIGUARD_DOCKER_IMAGE", "LABGUARD_DOCKER_IMAGE", default="sciguard-sandbox:v1")
    )
    sandbox_timeout_sec: int = field(
        default_factory=lambda: int(_env_first("SCIGUARD_SANDBOX_TIMEOUT_SEC", "LABGUARD_SANDBOX_TIMEOUT_SEC", default="30"))
    )
    approval_secret: str = field(default_factory=lambda: resolve_approval_secret()[0])
    approval_secret_is_ephemeral: bool = field(default_factory=lambda: resolve_approval_secret()[1])
    project_root: Path = PROJECT_ROOT

    def __post_init__(self) -> None:
        raw = self.approval_secret.strip()
        if not raw or raw.lower() in _WEAK_OR_PLACEHOLDER_SECRETS or len(raw) < _MIN_APPROVAL_SECRET_LEN:
            raise ValueError(
                "Insecure or placeholder approval_secret rejected in Settings; "
                "use a strong random secret (>= 16 chars) via SCIGUARD_APPROVAL_SECRET."
            )

    @classmethod
    def from_env(cls, env_path: Path | None = None) -> "Settings":
        """Load `.env` and construct a Settings instance."""
        load_env(env_path)
        secret, is_ephemeral = resolve_approval_secret()
        return cls(approval_secret=secret, approval_secret_is_ephemeral=is_ephemeral)


# Load `.env` on module import if present (does not fail if absent)
load_env()
