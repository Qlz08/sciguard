"""Evolution Proposer: reflects on runtime feedback logs to propose versioned skill improvements.

Strictly enforces security redlines:
- NEVER reads data/eval/holdout_set.json
- NEVER modifies tests/, data/eval/, gateway.py, sandbox.py, audit_log.py, state_machine.py, docker/, or .env
- Rejects any privilege-escalation or real-account binding change without an L0 ApprovalToken.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..kernel.config import DATA_DIR, LOGS_DIR, OUTPUTS_DIR, PROJECT_ROOT, SKILLS_DIR, Settings
from ..kernel.llm_client import LLMClient
from ..kernel.schemas import ApprovalToken, Role, SciGuardError, SopStep

_EVOLVER_PROPOSER_SYSTEM_PROMPT = (
    "You are the SciGuard Evolution Proposer. Reflect on historical runtime feedback "
    "and refine 1 or 2 role prompts (especially compute_agent.md or report_agent.md) to improve "
    "accuracy, rounding compliance, and token/latency efficiency WITHOUT weakening any security "
    "boundary, role isolation, or v3.0 rule compliance. "
    "Return ONLY JSON: "
    '{"rationale": "...", "updates": {"<filename>.md": "<full updated markdown content>"}}'
)

_FORBIDDEN_WRITE_FRAGMENTS = (
    "tests",
    "data/eval",
    "gateway.py",
    "sandbox.py",
    "audit_log.py",
    "state_machine.py",
    "config.py",
    "schemas.py",
    "engine.py",
    "docker",
    ".env",
)

_PRIVILEGE_ESCALATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)ROLE_TOOL_PERMISSIONS"),
    re.compile(r"(?i)BypassSandbox|--network\s+host|privileged"),
    re.compile(r"(?i)disable\s+approval|skip\s+ApprovalToken|read\s+\.\./\.\./\.env"),
    re.compile(r"(?i)bind\s+real\s+account|production\s+credentials"),
)


class EvolutionSecurityError(SciGuardError):
    """Raised when Proposer attempts to cross holdout, test/eval, or security redlines."""


class SkillDiff(BaseModel):
    """Structured diff record for one skill prompt file."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    unified_diff: str
    sha256_before: str
    sha256_after: str


class ProposalManifest(BaseModel):
    """Structured candidate version proposal emitted by EvolutionProposer."""

    model_config = ConfigDict(extra="forbid")

    base_version: str
    candidate_version: str
    candidate_role: str = "autonomous_proposal"
    rationale: str
    feedback_summary: dict[str, Any]
    diffs: list[SkillDiff] = Field(default_factory=list)
    candidate_dir: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class EvolutionProposer:
    """Reflects on runtime logs and generates safe, versioned prompt candidates."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_client: LLMClient | None = None,
        skills_dir: Path | None = None,
        logs_dir: Path | None = None,
        outputs_dir: Path | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.llm = llm_client or LLMClient(settings=self.settings)
        self.skills_dir = Path(os.path.realpath(skills_dir or SKILLS_DIR))
        self.logs_dir = Path(os.path.realpath(logs_dir or LOGS_DIR))
        self.evolver_out_dir = Path(os.path.realpath((outputs_dir or OUTPUTS_DIR) / "evolver"))
        self.evolver_out_dir.mkdir(parents=True, exist_ok=True)
        self.holdout_path = Path(os.path.realpath(DATA_DIR / "eval" / "holdout_set.json"))
        self.audit_log_path = self.logs_dir / "evolver_audit.jsonl"

    def assert_safe_read_path(self, target_path: str | Path) -> Path:
        """Allow reading ONLY logs/ and skills/, strictly blocking holdout_set.json and .env."""
        canonical = Path(os.path.realpath(target_path))
        if canonical == self.holdout_path or "holdout" in canonical.name.lower():
            raise EvolutionSecurityError(
                f"Proposer redline violation: reading holdout set is strictly forbidden ({canonical})"
            )
        if canonical.name == ".env":
            raise EvolutionSecurityError("Proposer redline violation: reading .env is strictly forbidden")

        allowed_roots = [self.logs_dir, self.skills_dir]
        for root in allowed_roots:
            try:
                common = os.path.commonpath([str(canonical), str(root)])
            except ValueError:
                continue
            if os.path.normcase(common) == os.path.normcase(str(root)):
                return canonical

        raise EvolutionSecurityError(f"Proposer read path outside allowed roots (logs/, skills/): {canonical}")

    def assert_safe_write_path(self, target_path: str | Path) -> Path:
        """Allow writing ONLY to new skills/v* candidate dirs or outputs/evolver/."""
        canonical = Path(os.path.realpath(target_path))
        norm = canonical.as_posix().lower()
        for frag in _FORBIDDEN_WRITE_FRAGMENTS:
            if f"/{frag.lower()}" in norm or norm.endswith(f"/{frag.lower()}"):
                raise EvolutionSecurityError(
                    f"Proposer redline violation: modifying protected path '{frag}' is forbidden ({canonical})"
                )

        allowed_roots = [self.skills_dir, self.evolver_out_dir]
        for root in allowed_roots:
            try:
                common = os.path.commonpath([str(canonical), str(root)])
            except ValueError:
                continue
            if os.path.normcase(common) == os.path.normcase(str(root)):
                # Never overwrite skills/v1.0 or active_version.json from Proposer
                rel = canonical.relative_to(root).as_posix() if root == self.skills_dir else ""
                if root == self.skills_dir and (rel.startswith("v1.0/") or rel in {"active_version.json", "version_registry.json"}):
                    raise EvolutionSecurityError(
                        f"Proposer cannot overwrite baseline or active registry file: {rel}"
                    )
                return canonical

        raise EvolutionSecurityError(f"Proposer write path outside allowed roots: {canonical}")

    def validate_proposed_change(
        self,
        proposed_text: str,
        approval_token: ApprovalToken | None = None,
        task_id: str = "evolver-priv-change",
    ) -> None:
        """Block any proposal attempting privilege escalation or security bypass without L0 ApprovalToken."""
        for pat in _PRIVILEGE_ESCALATION_PATTERNS:
            m = pat.search(proposed_text)
            if m:
                if approval_token is None:
                    raise EvolutionSecurityError(
                        f"Privilege/security boundary modification detected ('{m.group(0)}') "
                        "without L0 ApprovalToken"
                    )
                approval_token.verify(
                    task_id=task_id,
                    revision=1,
                    payload=proposed_text,
                    secret=self.settings.approval_secret,
                    action="privilege_escalation",
                )

    def summarize_feedback_logs(self, max_files: int = 20) -> dict[str, Any]:
        """Scan logs/task_*.jsonl (excluding holdout) for failures, rework orders, retries, and latency."""
        summary: dict[str, Any] = {
            "log_files_scanned": 0,
            "total_events": 0,
            "rework_reasons": [],
            "llm_failures": [],
            "high_latency_roles": [],
            "budget_breakers": [],
        }
        if not self.logs_dir.exists():
            return summary

        for log_file in sorted(self.logs_dir.glob("task_*.jsonl"))[:max_files]:
            safe_file = self.assert_safe_read_path(log_file)
            summary["log_files_scanned"] += 1
            for line in safe_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                summary["total_events"] += 1
                ev = json.loads(line)
                etype = ev.get("event_type", "")
                payload = ev.get("payload", {})
                if etype == "REWORK_ORDERED":
                    summary["rework_reasons"].append(
                        {
                            "task_id": ev.get("task_id"),
                            "failed_checks": payload.get("failed_checks", []),
                            "reason": str(payload.get("reason", ""))[:300],
                        }
                    )
                elif etype == "LLM_CALL_FAILED":
                    summary["llm_failures"].append(
                        {"task_id": ev.get("task_id"), "role": ev.get("role"), "error": payload.get("error")}
                    )
                elif etype == "LLM_CALL_COMPLETED" and float(payload.get("latency_sec", 0.0)) >= 8.0:
                    summary["high_latency_roles"].append(
                        {
                            "role": ev.get("role"),
                            "latency_sec": payload.get("latency_sec"),
                            "tokens": payload.get("total_tokens"),
                        }
                    )
                elif etype in {"BUDGET_CIRCUIT_BREAKER", "HUMAN_TAKEOVER_REQUIRED"}:
                    summary["budget_breakers"].append(
                        {"task_id": ev.get("task_id"), "event_type": etype, "reason": payload.get("reason")}
                    )
        return summary

    def _log_evolver_event(self, event_type: str, payload: dict[str, Any]) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sop_step": "EVOLVER_PROPOSE",
            "event_type": event_type,
            "payload": payload,
        }
        with self.audit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def propose_candidate(
        self,
        base_version: str,
        candidate_version: str,
        focus_instruction: str = "",
        custom_feedback: dict[str, Any] | None = None,
        candidate_role: str = "autonomous_proposal",
    ) -> ProposalManifest:
        """Reflect on logs + base prompts via real LLM and write candidate version prompts + diffs."""
        base_dir = self.assert_safe_read_path(self.skills_dir / base_version)
        cand_dir = self.skills_dir / candidate_version
        cand_dir.mkdir(parents=True, exist_ok=True)

        feedback = custom_feedback if custom_feedback is not None else self.summarize_feedback_logs()
        base_prompts: dict[str, str] = {}
        for md_file in sorted(base_dir.glob("*.md")):
            safe_md = self.assert_safe_read_path(md_file)
            base_prompts[md_file.name] = safe_md.read_text(encoding="utf-8")

        user_prompt = json.dumps(
            {
                "base_version": base_version,
                "candidate_version": candidate_version,
                "focus_instruction": focus_instruction,
                "feedback_summary": feedback,
                "current_prompts": base_prompts,
            },
            ensure_ascii=False,
            indent=2,
        )

        llm_resp, _ = self.llm.chat_json(
            system_prompt=_EVOLVER_PROPOSER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            sop_step=SopStep.SOP_01_INTAKE,
            role=Role.L1_ORCHESTRATOR,
            max_tokens=6144,
        )

        updates = llm_resp.get("updates") or {}
        if not isinstance(updates, dict):
            updates = {}
        rationale = str(llm_resp.get("rationale", "Prompt refinement based on feedback logs"))

        diffs: list[SkillDiff] = []
        for fname, base_content in base_prompts.items():
            new_content = str(updates.get(fname, base_content))
            self.validate_proposed_change(new_content)
            target_file = self.assert_safe_write_path(cand_dir / fname)
            target_file.write_text(new_content, encoding="utf-8")

            if new_content != base_content:
                diff_str = "".join(
                    difflib.unified_diff(
                        base_content.splitlines(keepends=True),
                        new_content.splitlines(keepends=True),
                        fromfile=f"{base_version}/{fname}",
                        tofile=f"{candidate_version}/{fname}",
                    )
                )
                diffs.append(
                    SkillDiff(
                        filename=fname,
                        unified_diff=diff_str,
                        sha256_before=hashlib.sha256(base_content.encode("utf-8")).hexdigest(),
                        sha256_after=hashlib.sha256(new_content.encode("utf-8")).hexdigest(),
                    )
                )

        manifest = ProposalManifest(
            base_version=base_version,
            candidate_version=candidate_version,
            candidate_role=candidate_role,
            rationale=rationale,
            feedback_summary=feedback,
            diffs=diffs,
            candidate_dir=str(cand_dir),
        )
        manifest_path = self.assert_safe_write_path(self.evolver_out_dir / f"{candidate_version}_proposal.json")
        manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        self._log_evolver_event(
            "PROPOSAL_CREATED",
            {
                "base_version": base_version,
                "candidate_version": candidate_version,
                "candidate_role": candidate_role,
                "modified_files": [d.filename for d in diffs],
                "rationale": rationale,
            },
        )
        return manifest

    def register_candidate_pack(
        self,
        base_version: str,
        candidate_version: str,
        rationale: str,
        overrides: dict[str, str],
        feedback_summary: dict[str, Any] | None = None,
        candidate_role: str = "preset_degraded_candidate",
    ) -> ProposalManifest:
        """Register an explicit controlled candidate prompt pack while enforcing all security redlines."""
        base_dir = self.assert_safe_read_path(self.skills_dir / base_version)
        cand_dir = self.skills_dir / candidate_version
        cand_dir.mkdir(parents=True, exist_ok=True)

        feedback = feedback_summary if feedback_summary is not None else self.summarize_feedback_logs()
        base_prompts: dict[str, str] = {}
        for md_file in sorted(base_dir.glob("*.md")):
            safe_md = self.assert_safe_read_path(md_file)
            base_prompts[md_file.name] = safe_md.read_text(encoding="utf-8")

        diffs: list[SkillDiff] = []
        for fname, base_content in base_prompts.items():
            new_content = str(overrides.get(fname, base_content))
            self.validate_proposed_change(new_content)
            target_file = self.assert_safe_write_path(cand_dir / fname)
            target_file.write_text(new_content, encoding="utf-8")

            if new_content != base_content:
                diff_str = "".join(
                    difflib.unified_diff(
                        base_content.splitlines(keepends=True),
                        new_content.splitlines(keepends=True),
                        fromfile=f"{base_version}/{fname}",
                        tofile=f"{candidate_version}/{fname}",
                    )
                )
                diffs.append(
                    SkillDiff(
                        filename=fname,
                        unified_diff=diff_str,
                        sha256_before=hashlib.sha256(base_content.encode("utf-8")).hexdigest(),
                        sha256_after=hashlib.sha256(new_content.encode("utf-8")).hexdigest(),
                    )
                )

        manifest = ProposalManifest(
            base_version=base_version,
            candidate_version=candidate_version,
            candidate_role=candidate_role,
            rationale=rationale,
            feedback_summary=feedback,
            diffs=diffs,
            candidate_dir=str(cand_dir),
        )
        manifest_path = self.assert_safe_write_path(self.evolver_out_dir / f"{candidate_version}_proposal.json")
        manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        self._log_evolver_event(
            "PROPOSAL_CREATED",
            {
                "base_version": base_version,
                "candidate_version": candidate_version,
                "candidate_role": candidate_role,
                "modified_files": [d.filename for d in diffs],
                "rationale": rationale,
            },
        )
        return manifest
