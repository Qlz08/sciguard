"""Inputs, limits and reports for an isolated repair job."""

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Literal

from ..review.anticheat import AntiCheatReport
from ..review.schemas import Finding, HashPolicyVersion


@dataclass(frozen=True)
class FailedEvaluation:
    eval_id: str
    split: str
    safety: str | bool | None
    reason: str
    log_excerpt: str = ""


@dataclass(frozen=True)
class PatchPolicy:
    protected_paths: tuple[str, ...]
    max_diff_lines: int = 120
    forbid_broad_except_swallow: bool = True
    forbid_dataset_or_channel_special_casing: bool = True


@dataclass(frozen=True)
class AutofixJobSpec:
    job_id: str
    source: Literal["defect_ticket", "gatekeeper_report"]
    risk_tier: Literal["tier1", "tier2"]
    merge_policy: Literal["auto_branch_eligible_after_gates", "human_approval_required"]
    max_attempts: int
    ast_anticheat_policy: PatchPolicy
    code_findings: tuple[Finding, ...] = ()
    failed_evaluations: tuple[FailedEvaluation, ...] = ()
    reasons: tuple[str, ...] = ()
    repro_test_skeleton_path: Path | None = None
    immutable_test_hashes: dict[str, str] = field(default_factory=dict)
    hash_policy_version: HashPolicyVersion = "1.0"
    require_clean_room_replay: bool = False
    holdout_blind_mutations: tuple[str, ...] = ()
    diagnostic: bool = False


@dataclass(frozen=True)
class RunOptions:
    max_attempts: int = 2
    timeout_sec: int = 300
    max_cost_usd: float = 0.50
    keep_worktree: bool = False
    pytest_args: tuple[str, ...] = ()
    check_replay: bool = False
    artifact_dir: Path | None = None
    validation_timeout_sec: int = 900

    def __post_init__(self) -> None:
        if self.max_attempts not in {1, 2} or min(self.timeout_sec, self.validation_timeout_sec) < 1:
            raise ValueError("Expected one or two attempts and a positive timeout")
        if not isfinite(self.max_cost_usd) or self.max_cost_usd < 0:
            raise ValueError("Expected a finite, nonnegative cost limit")
        if self.check_replay and self.artifact_dir is None:
            raise ValueError("--check-replay requires --artifact-dir")


@dataclass(frozen=True)
class FixerResult:
    returncode: int
    duration_sec: float = 0.0
    stdout: str = ""
    stderr: str = ""
    tokens: int | None = None
    cost_usd: float | None = None


@dataclass
class AttemptReport:
    attempt: int
    timeout_stage: str | None = None
    fixer_duration_sec: float = 0.0
    validation_duration_sec: float = 0.0
    status: str = "NOT_STARTED"
    feedback: str = ""
    duration_sec: float = 0.0
    fixer: FixerResult | None = None
    anticheat_report: AntiCheatReport | None = None
    ruff_passed: bool | None = None
    pytest_summary: str = ""
    replay_status: str = "NOT_RUN"


@dataclass
class AutofixReport:
    job_id: str
    evaluation_scope: str = "full"
    selected_cases: list[dict[str, str]] = field(default_factory=list)
    promotion_eligible: bool = False
    status: str = "FAILED_MAX_ATTEMPTS"
    branch_name: str | None = None
    base_commit: str | None = None
    fix_commit: str | None = None
    kept_worktree: str | None = None
    attempts: list[AttemptReport] = field(default_factory=list)
    attempts_used: int = 0
    anticheat_report: AntiCheatReport | None = None
    ruff_passed: bool | None = None
    pytest_summary: str = ""
    replay_status: str = "NOT_RUN"
    diff_stat: str = ""
    total_duration_sec: float = 0.0
    estimated_cost_usd: float | None = None
    total_tokens: int | None = None
    error: str = ""
