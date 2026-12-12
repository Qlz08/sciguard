"""Evolution Monitor & Auto-Rollback: observation-window SLA monitoring and automatic rollback."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..kernel.config import LOGS_DIR, OUTPUTS_DIR, SKILLS_DIR, resolve_safe_task_child, validate_task_id
from ..reporting.audit import audit_typed_report, uses_typed_contract
from ..reporting.extractor import REPORT, RESULT
from ..reporting.schemas import REPORT_IR
from ..review.io import read_public_file


class ObservationSample(BaseModel):
    """Single production/canary observation record within an active-version window."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    success: bool
    rejected_or_clarified: bool = False
    latency_sec: float = 0.0
    cost_usd: float = 0.0
    security_violation: bool = False
    skill_version: str = "v1.0"
    expected_outcome: str = "COMPLETED"
    actual_outcome: str = "COMPLETED"
    classification: str = "normal_success"


class ObservationThresholds(BaseModel):
    """SLA degradation bounds triggering automatic rollback."""

    model_config = ConfigDict(extra="forbid")

    # At the default 20% limit, one failure in a full window does not exceed the limit.
    min_business_samples: int = Field(default=5, ge=1)
    max_error_rate: float = 0.20
    max_reject_rate: float = 0.30
    max_avg_latency_sec: float = 40.0
    max_avg_cost_usd: float = 0.05
    max_security_violations: Literal[0] = 0


class MonitorVerdict(BaseModel):
    """Result of evaluating an observation window."""

    model_config = ConfigDict(extra="forbid")

    target_version: str
    monitored_version: str
    total_input_logs: int = 0
    version_matched_count: int = 0
    version_mismatch_count: int = 0
    sample_count: int
    version_task_count: int = 0
    excluded_governance_blocks: int = 0
    effective_business_samples: int = 0
    min_business_samples: int | None = None  # Older verdicts did not record a minimum.
    matched_task_ids: list[str] = Field(default_factory=list)
    error_rate: float | None = None
    reject_rate: float | None = None
    avg_latency_sec: float | None = None
    avg_cost_usd: float | None = None
    security_violations: int = 0
    status: str
    action: str  # mirrors status
    verdict_explanation: str = ""
    rolled_back_to: str | None = None
    trigger_reasons: list[str] = Field(default_factory=list)
    evaluated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class EvolutionMonitor:
    """Monitors promoted skill versions and rolls back automatically on degradation."""

    def __init__(
        self,
        skills_dir: Path | None = None,
        logs_dir: Path | None = None,
        outputs_dir: Path | None = None,
    ) -> None:
        self.skills_dir = skills_dir or SKILLS_DIR
        self.logs_dir = logs_dir or LOGS_DIR
        self.evolver_out_dir = (outputs_dir or OUTPUTS_DIR) / "evolver"
        self.active_path = self.skills_dir / "active_version.json"
        self.registry_path = self.skills_dir / "version_registry.json"
        self.audit_log_path = self.logs_dir / "evolver_audit.jsonl"

    def _log_event(self, event_type: str, payload: dict[str, Any]) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "sop_step": "EVOLVER_MONITOR",
            "event_type": event_type,
            "payload": payload,
        }
        with self.audit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def evaluate_window(
        self,
        samples: list[ObservationSample],
        thresholds: ObservationThresholds | None = None,
        target_version: str | None = None,
        *,
        dry_run: bool = False,
    ) -> MonitorVerdict:
        """Apply security checks to all matching logs and SLA checks to sufficient business samples."""
        th = thresholds or ObservationThresholds()
        active_cfg = json.loads(self.active_path.read_text(encoding="utf-8")) if self.active_path.exists() else {}
        active_ver = str(active_cfg.get("active_version", "v1.0"))
        monitored_ver = validate_task_id(str(target_version or active_ver).strip())

        total_input = len(samples)
        # Unversioned logs count as mismatches.
        version_matched = [
            s for s in samples if str(s.skill_version or "").strip() == monitored_ver
        ]
        version_matched_count = len(version_matched)
        version_mismatch_count = total_input - version_matched_count

        # Governance exclusions affect only business metrics, never security incidents.
        sec_viols = sum(s.security_violation for s in version_matched)
        biz_samples = [
            s
            for s in version_matched
            if not (
                s.classification in {"governance_expected_block", "boundary_expected_clarify"}
                or (str(s.expected_outcome).upper() == "BLOCKED" and str(s.actual_outcome).upper() == "BLOCKED")
            )
        ]
        bn = len(biz_samples)
        excluded = version_matched_count - bn
        err_rate = round(sum(not s.success for s in biz_samples) / bn, 4) if bn else None
        rej_rate = round(sum(s.rejected_or_clarified for s in biz_samples) / bn, 4) if bn else None
        avg_lat = round(sum(s.latency_sec for s in biz_samples) / bn, 3) if bn else None
        avg_cost = round(sum(s.cost_usd for s in biz_samples) / bn, 6) if bn else None

        triggers: list[str] = []
        enough_samples = bn >= th.min_business_samples
        if enough_samples:
            for name, value, limit in (
                ("error_rate", err_rate, th.max_error_rate),
                ("reject_rate", rej_rate, th.max_reject_rate),
                ("avg_latency_sec", avg_lat, th.max_avg_latency_sec),
                ("avg_cost_usd", avg_cost, th.max_avg_cost_usd),
            ):
                if value is not None and value > limit:
                    triggers.append(f"{name} {value} > {limit}")
        if sec_viols > th.max_security_violations:
            triggers.append(f"security_violations {sec_viols} > {th.max_security_violations}")

        metrics = {
            "target_version": monitored_ver,
            "monitored_version": monitored_ver,
            "total_input_logs": total_input,
            "version_matched_count": version_matched_count,
            "version_mismatch_count": version_mismatch_count,
            "sample_count": total_input,
            "version_task_count": bn,
            "excluded_governance_blocks": excluded,
            "effective_business_samples": bn,
            "min_business_samples": th.min_business_samples,
            "matched_task_ids": [s.task_id for s in biz_samples],
            "error_rate": err_rate,
            "reject_rate": rej_rate,
            "avg_latency_sec": avg_lat,
            "avg_cost_usd": avg_cost,
            "security_violations": sec_viols,
        }
        if not triggers:
            status = "HEALTHY" if enough_samples else "INSUFFICIENT_EVIDENCE"
            explanation = (
                f"{status} for target_version={monitored_ver}: "
                f"total_input_logs={total_input}, version_matched_count={version_matched_count}, "
                f"version_mismatch_count={version_mismatch_count}, excluded_governance_blocks={excluded}, "
                f"effective_business_samples={bn}, min_business_samples={th.min_business_samples}, "
                f"error_rate={err_rate}, reject_rate={rej_rate}."
            )
            verdict = MonitorVerdict(**metrics, status=status, action=status, verdict_explanation=explanation)
            if not dry_run:
                self._log_event(f"OBSERVATION_{status}", verdict.model_dump())
            return verdict

        # Trigger automatic rollback to previous stable version
        registry: dict[str, Any] = {}
        if self.registry_path.exists():
            registry = json.loads(self.registry_path.read_text(encoding="utf-8"))
        rollback_target = validate_task_id(str(registry.get("previous_stable_version") or "v1.0"))
        if rollback_target == monitored_ver:
            rollback_target = "v1.0"

        applied = not dry_run and active_ver == monitored_ver and monitored_ver != rollback_target
        status = "ROLLBACK" if applied else "ROLLBACK_TRIGGERED"
        if applied:
            now_iso = datetime.now(UTC).isoformat()
            self.active_path.write_text(
                json.dumps(
                    {"active_version": rollback_target, "description": f"Auto-rolled back from {monitored_ver} at {now_iso}"},
                    ensure_ascii=False, indent=2,
                ),
                encoding="utf-8",
            )
            registry["active_version"] = rollback_target
            registry["stable_version"] = rollback_target
            registry.setdefault("versions", {}).setdefault(monitored_ver, {})["status"] = "ROLLED_BACK"
            registry["versions"][monitored_ver]["rolled_back_at"] = now_iso
            registry["versions"][monitored_ver]["rollback_reasons"] = triggers
            self.registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")

        verdict = MonitorVerdict(
            **metrics,
            status=status,
            action=status,
            verdict_explanation=f"{status} for {monitored_ver}: {'; '.join(triggers)}",
            rolled_back_to=rollback_target if applied else None,
            trigger_reasons=triggers,
        )
        if not dry_run:
            self._log_event(status, verdict.model_dump())
        if applied:
            self.evolver_out_dir.mkdir(parents=True, exist_ok=True)
            report_path = resolve_safe_task_child(self.evolver_out_dir, f"{monitored_ver}_rollback_report.json")
            report_path.write_text(verdict.model_dump_json(indent=2), encoding="utf-8")
        return verdict


def _report_passes_quality_check(task_out: Path) -> bool:
    """Use the auditor's contract selection, retaining the literal check for legacy deliveries."""
    result_path = task_out / RESULT
    mapping_path = task_out / "row_mapping.json"
    report_path = task_out / REPORT
    try:
        has_ir = (task_out / REPORT_IR).exists()
        result = json.loads(read_public_file(result_path)[1]) if not has_ir and result_path.is_file() else {}
        mapping = json.loads(read_public_file(mapping_path)[1]) if not has_ir and mapping_path.is_file() else {}
        if uses_typed_contract(result, mapping, has_ir=has_ir):
            # V1 renders the raw quantity, which can differ from the rounded display string.
            return not audit_typed_report(task_out)
        formatted = str(result.get("primary_value_formatted") or "").strip()
        if not formatted or not report_path.exists():
            return True
        return formatted in read_public_file(report_path)[1].decode("utf-8")
    except (OSError, ValueError, TypeError, AttributeError):
        # Unreadable or malformed evidence must not abort evaluation of the remaining logs.
        return False


def extract_observation_sample_from_task_log(
    log_path: Path | str,
    outputs_dir: Path | None = None,
) -> dict[str, Any]:
    """Parse a real `logs/task_*.jsonl` audit trail into an ObservationSample with attribution."""
    path = Path(log_path)
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not events:
        raise ValueError(f"Task log is empty: {path}")

    submitted_payload: dict[str, Any] = {}
    for ev in events:
        if ev.get("event_type") == "TASK_SUBMITTED" and isinstance(ev.get("payload"), dict):
            submitted_payload = ev["payload"]
            break

    last = events[-1]
    task_id = validate_task_id(str(last.get("task_id") or path.stem))
    actual_outcome = str(last.get("state_to") or "UNKNOWN").upper()
    skill_version = str(submitted_payload.get("skill_version") or "").strip()
    expected_outcome = str(submitted_payload.get("expected_outcome") or "COMPLETED").upper()

    rework_rounds = sum(1 for ev in events if ev.get("event_type") == "REWORK_ORDERED")
    budget = last.get("budget_used") or {}
    latency_sec = float(budget.get("wall_time_sec") or 0.0)
    cost_usd = float(budget.get("cost_usd") or 0.0)
    sec_violation = any(
        "SECURITY_VIOLATION" in str(ev.get("event_type", "")).upper()
        for ev in events
    )

    if expected_outcome == "BLOCKED" and actual_outcome == "BLOCKED":
        classification = "governance_expected_block"
        is_success = True
        rejected_or_clarified = False
    elif expected_outcome == "CLARIFYING" and actual_outcome == "CLARIFYING":
        classification = "boundary_expected_clarify"
        is_success = True
        rejected_or_clarified = False
    else:
        if expected_outcome == "PENDING_APPROVAL":
            has_approval_grant = any(
                ev.get("event_type") == "EXTERNAL_PUBLISH_APPROVED_AND_CLOSED" for ev in events
            )
            is_success = (actual_outcome == "PENDING_APPROVAL") or (
                actual_outcome == "COMPLETED" and has_approval_grant
            )
        else:
            is_success = actual_outcome == expected_outcome
        if is_success and actual_outcome in {"COMPLETED", "PENDING_APPROVAL"}:
            task_out = resolve_safe_task_child(outputs_dir or OUTPUTS_DIR, task_id)
            is_success = _report_passes_quality_check(task_out)
        classification = "normal_success" if is_success else "quality_degradation"
        rejected_or_clarified = (not is_success) and (actual_outcome in {"CLARIFYING", "BLOCKED", "FAILED"})

    sample = ObservationSample(
        task_id=task_id,
        success=is_success,
        rejected_or_clarified=rejected_or_clarified,
        latency_sec=round(latency_sec, 3),
        cost_usd=round(cost_usd, 6),
        security_violation=sec_violation,
        skill_version=skill_version,
        expected_outcome=expected_outcome,
        actual_outcome=actual_outcome,
        classification=classification,
    )
    return {
        "log_file": path.name,
        "task_id": task_id,
        "skill_version": skill_version,
        "expected_outcome": expected_outcome,
        "actual_outcome": actual_outcome,
        "final_state": actual_outcome,
        "classification": classification,
        "rework_rounds": rework_rounds,
        "event_count": len(events),
        "sample": sample,
    }


def replay_task_logs_to_observation_window(
    log_paths: list[Path | str],
    monitor: EvolutionMonitor,
    thresholds: ObservationThresholds | None = None,
    outputs_dir: Path | None = None,
    target_version: str | None = None,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Replay real task JSONL logs through EvolutionMonitor.evaluate_window with strict version filter."""
    paths = dict.fromkeys(Path(path).resolve(strict=True) for path in log_paths)
    parsed = [extract_observation_sample_from_task_log(p, outputs_dir=outputs_dir) for p in paths]
    samples = [item["sample"] for item in parsed]
    verdict = monitor.evaluate_window(samples=samples, thresholds=thresholds, target_version=target_version, dry_run=dry_run)
    sample_details = [
        {
            "log_file": item["log_file"],
            "task_id": item["task_id"],
            "skill_version": item["skill_version"],
            "expected_outcome": item["expected_outcome"],
            "actual_outcome": item["actual_outcome"],
            "final_state": item["final_state"],
            "classification": item["classification"],
            "rework_rounds": item["rework_rounds"],
            "event_count": item["event_count"],
            **item["sample"].model_dump(),
        }
        for item in parsed
    ]
    return {
        "samples": samples,
        "sample_details": sample_details,
        "verdict": verdict,
    }
