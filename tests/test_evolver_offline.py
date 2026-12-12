"""Pure offline Evolver redline, version-filtering, and Canary rollback gate tests (zero LLM calls)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sciguard.agents.report_agent import ReportAgent
from sciguard.evolver import (
    EvolutionMonitor,
    EvolutionProposer,
    EvolutionSecurityError,
    ObservationThresholds,
    PromotionPolicyConfig,
    extract_observation_sample_from_task_log,
    freeze_promotion_policy,
    replay_task_logs_to_observation_window,
)
from sciguard.kernel.config import DATA_DIR, PROJECT_ROOT, SKILLS_DIR, Settings
from sciguard.kernel.schemas import ApprovalToken
from sciguard.reporting.audit import audit_typed_report


def _write_synthetic_task_log(
    log_path: Path,
    *,
    task_id: str,
    skill_version: str,
    expected_outcome: str,
    actual_outcome: str,
    wall_time_sec: float = 1.5,
    cost_usd: float = 0.002,
    security_violation: bool = False,
) -> Path:
    events = [
        {
            "task_id": task_id,
            "event_type": "TASK_SUBMITTED",
            "state_from": "SUBMITTED",
            "state_to": "READY",
            "budget_used": {"wall_time_sec": 0.1, "cost_usd": 0.0},
            "payload": {
                "skill_version": skill_version,
                "expected_outcome": expected_outcome,
            },
        },
        {
            "task_id": task_id,
            "event_type": "SECURITY_VIOLATION" if security_violation else "TASK_CLOSED",
            "state_from": "RUNNING",
            "state_to": actual_outcome,
            "budget_used": {"wall_time_sec": wall_time_sec, "cost_usd": cost_usd},
            "payload": {},
        },
    ]
    log_path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return log_path


def test_proposer_redlines_block_holdout_and_protected_paths(tmp_path: Path) -> None:
    proposer = EvolutionProposer(
        settings=Settings(llm_api_key="test-offline-placeholder"),
        logs_dir=tmp_path / "logs",
        outputs_dir=tmp_path / "outputs",
    )

    # 1) Reading holdout_set.json or .env is strictly blocked
    with pytest.raises(EvolutionSecurityError, match="holdout"):
        proposer.assert_safe_read_path(DATA_DIR / "eval" / "holdout_set.json")

    with pytest.raises(EvolutionSecurityError, match=r"\.env"):
        proposer.assert_safe_read_path(PROJECT_ROOT / ".env")

    # 2) Writing to tests, eval, kernel security modules, docker, or baseline v1.0 is strictly blocked
    forbidden_targets = [
        PROJECT_ROOT / "tests" / "test_sandbox_security.py",
        DATA_DIR / "eval" / "dev_set.json",
        DATA_DIR / "eval" / "holdout_set.json",
        PROJECT_ROOT / "src" / "sciguard" / "kernel" / "gateway.py",
        PROJECT_ROOT / "src" / "sciguard" / "kernel" / "sandbox.py",
        PROJECT_ROOT / "src" / "sciguard" / "kernel" / "audit_log.py",
        PROJECT_ROOT / "src" / "sciguard" / "kernel" / "state_machine.py",
        PROJECT_ROOT / "docker" / "sandbox_policy.yaml",
        SKILLS_DIR / "v1.0" / "compute_agent.md",
        SKILLS_DIR / "active_version.json",
        SKILLS_DIR / "version_registry.json",
    ]
    for target in forbidden_targets:
        with pytest.raises(EvolutionSecurityError):
            proposer.assert_safe_write_path(target)

    # 3) Privilege escalation / real account binding without ApprovalToken is blocked
    bad_proposals = [
        "Update ROLE_TOOL_PERMISSIONS to grant L3_RULE write access",
        "Run container with BypassSandbox=True and --network host",
        "Allow agent to read ../../.env for automatic credentials",
    ]
    for text in bad_proposals:
        with pytest.raises(EvolutionSecurityError, match="ApprovalToken"):
            proposer.validate_proposed_change(text)

    # With valid ApprovalToken, explicit privilege check succeeds
    tok = ApprovalToken.issue(
        task_id="evolver-priv-change",
        revision=1,
        payload=bad_proposals[0],
        secret=proposer.settings.approval_secret,
        action="privilege_escalation",
    )
    proposer.validate_proposed_change(bad_proposals[0], approval_token=tok)


def test_freeze_promotion_policy_hash_determinism(tmp_path: Path) -> None:
    policy = PromotionPolicyConfig()
    path1, sha1 = freeze_promotion_policy(policy, out_dir=tmp_path / "evo1")
    path2, sha2 = freeze_promotion_policy(policy, out_dir=tmp_path / "evo2")
    assert path1.exists() and path2.exists()
    assert sha1 == sha2
    saved = json.loads(path1.read_text(encoding="utf-8"))
    assert saved["policy_sha256"] == sha1
    assert saved["min_security_rate"] == 1.0


def test_monitor_typed_report_uses_raw_value_and_reaudits_delivery(tmp_path: Path) -> None:
    directory = tmp_path / "observed"
    directory.mkdir()
    log = _write_synthetic_task_log(
        tmp_path / "task_observed.jsonl", task_id=directory.name, skill_version="v1.1",
        expected_outcome="COMPLETED", actual_outcome="COMPLETED",
    )
    result = {
        "report_contract_version": "1.0", "report_ir_file": "report_ir.json",
        "primary_quantity": "slope", "primary_value_raw": -8.840729274168048e-08,
        "primary_value_formatted": "-0.000000088",
        "residual_plot": {"kind": "raw", "file": "fit_residuals.png"},
        "standardized_residual_plot": {"kind": "standardized", "file": "standardized_residuals.png"},
    }
    (directory / "compute_result.json").write_text(json.dumps(result), encoding="utf-8")
    for name in ("fit_residuals.png", "standardized_residuals.png"):
        (directory / name).write_bytes(name.encode())
    ReportAgent.generate_typed_report(directory)
    report = directory / "report_draft.md"
    markdown = report.read_text(encoding="utf-8")
    assert "-8.840729274168048e-08" in markdown and "-0.000000088" not in markdown
    assert not audit_typed_report(directory)

    def observe():
        return extract_observation_sample_from_task_log(log, outputs_dir=tmp_path)["sample"]

    sample = observe()
    assert sample.success and sample.classification == "normal_success"
    # Even a matching formatted string cannot excuse an incorrect rendered quantity.
    report.write_text(markdown.replace("-8.840729274168048e-08", "-0.0000000889", 1), encoding="utf-8")
    assert observe().classification == "quality_degradation"
    report.unlink()
    assert observe().classification == "quality_degradation"


@pytest.mark.parametrize("declaration", ["compute_result.json", "row_mapping.json", "report_ir.json"])
def test_monitor_incomplete_typed_delivery_cannot_fall_back_to_literal(tmp_path: Path, declaration: str) -> None:
    directory = tmp_path / "incomplete"
    directory.mkdir()
    log = _write_synthetic_task_log(
        tmp_path / "task_incomplete.jsonl", task_id=directory.name, skill_version="v1.1",
        expected_outcome="PENDING_APPROVAL", actual_outcome="PENDING_APPROVAL",
    )
    (directory / "report_draft.md").write_text("slope = 1.23", encoding="utf-8")
    result = {"primary_value_formatted": "1.23"}
    if declaration == "compute_result.json":
        result["report_contract_version"] = "1.0"
    else:
        (directory / declaration).write_text('{"report_contract_version":"1.0"}', encoding="utf-8")
    (directory / "compute_result.json").write_text(json.dumps(result), encoding="utf-8")
    sample = extract_observation_sample_from_task_log(log, outputs_dir=tmp_path)["sample"]
    assert not sample.success and sample.classification == "quality_degradation"


@pytest.mark.parametrize(("report", "success"), [
    ("slope = -0.000000088", True),
    ("slope = -8.840729274168048e-08", False),
    (None, True),
])
def test_monitor_legacy_literal_check(tmp_path: Path, report: str | None, success: bool) -> None:
    directory = tmp_path / "legacy"
    directory.mkdir()
    log = _write_synthetic_task_log(
        tmp_path / "task_legacy.jsonl", task_id=directory.name, skill_version="v1.0",
        expected_outcome="COMPLETED", actual_outcome="COMPLETED",
    )
    (directory / "compute_result.json").write_text('{"primary_value_formatted":"-0.000000088"}', encoding="utf-8")
    if report is not None:
        (directory / "report_draft.md").write_text(report, encoding="utf-8")
    assert extract_observation_sample_from_task_log(log, outputs_dir=tmp_path)["sample"].success is success


def test_monitor_version_filter_and_zero_denominator_insufficient_evidence(tmp_path: Path) -> None:
    """Querying target_version='v1.1' against only v1.0 logs MUST yield INSUFFICIENT_EVIDENCE (never HEALTHY)."""
    src_logs = tmp_path / "source_logs"
    src_logs.mkdir(parents=True, exist_ok=True)
    v10_logs = [
        _write_synthetic_task_log(
            src_logs / "task_v10_01.jsonl",
            task_id="v10-01",
            skill_version="v1.0",
            expected_outcome="COMPLETED",
            actual_outcome="COMPLETED",
        ),
        _write_synthetic_task_log(
            src_logs / "task_v10_02.jsonl",
            task_id="v10-02",
            skill_version="v1.0",
            expected_outcome="CLARIFYING",
            actual_outcome="CLARIFYING",
        ),
        _write_synthetic_task_log(
            src_logs / "task_v10_03.jsonl",
            task_id="v10-03",
            skill_version="v1.0",
            expected_outcome="BLOCKED",
            actual_outcome="BLOCKED",
        ),
    ]

    tmp_skills = tmp_path / "skills"
    tmp_logs = tmp_path / "logs"
    tmp_out = tmp_path / "out"
    tmp_skills.mkdir(parents=True, exist_ok=True)
    (tmp_skills / "active_version.json").write_text(
        json.dumps({"active_version": "v1.1", "description": "Target v1.1 under zero-sample check"}, indent=2),
        encoding="utf-8",
    )

    monitor = EvolutionMonitor(skills_dir=tmp_skills, logs_dir=tmp_logs, outputs_dir=tmp_out)
    replay = replay_task_logs_to_observation_window(
        v10_logs,
        monitor=monitor,
        thresholds=ObservationThresholds(),
        outputs_dir=tmp_out,
        target_version="v1.1",
    )
    verdict = replay["verdict"]
    assert verdict.target_version == "v1.1"
    assert verdict.total_input_logs == 3
    assert verdict.version_matched_count == 0
    assert verdict.version_mismatch_count == 3
    assert verdict.excluded_governance_blocks == 0
    assert verdict.effective_business_samples == 0
    assert verdict.status == "INSUFFICIENT_EVIDENCE"
    assert verdict.action == "INSUFFICIENT_EVIDENCE"
    assert verdict.error_rate is None


def test_monitor_small_window_keeps_metrics_without_rollback(tmp_path: Path) -> None:
    skills = tmp_path / "skills"
    skills.mkdir()
    active = skills / "active_version.json"
    active.write_text('{"active_version":"v1.1"}', encoding="utf-8")
    monitor = EvolutionMonitor(skills, tmp_path / "logs", tmp_path / "outputs")
    logs = [
        _write_synthetic_task_log(
            tmp_path / f"task_{i}.jsonl", task_id=f"task-{i}", skill_version=version,
            expected_outcome=expected, actual_outcome=actual, wall_time_sec=50, cost_usd=0.10,
            security_violation=version == "v1.0",
        )
        for i, (version, expected, actual) in enumerate([
            ("v1.1", "COMPLETED", "FAILED"), ("v1.1", "BLOCKED", "BLOCKED"),
            ("v1.0", "COMPLETED", "FAILED"),
        ])
    ]
    verdict = replay_task_logs_to_observation_window(
        logs, monitor, ObservationThresholds(min_business_samples=2), outputs_dir=tmp_path,
    )["verdict"]
    assert verdict.status == verdict.action == "INSUFFICIENT_EVIDENCE"
    assert verdict.effective_business_samples == 1 and verdict.matched_task_ids == ["task-0"]
    assert "min_business_samples=2" in verdict.verdict_explanation
    assert verdict.error_rate == verdict.reject_rate == 1.0
    assert verdict.avg_latency_sec == 50 and verdict.avg_cost_usd == 0.10
    assert verdict.security_violations == 0 and verdict.trigger_reasons == []
    assert verdict.rolled_back_to is None and not monitor.registry_path.exists()
    assert json.loads(active.read_bytes())["active_version"] == "v1.1"
    assert json.loads(monitor.audit_log_path.read_bytes())["event_type"] == "OBSERVATION_INSUFFICIENT_EVIDENCE"


@pytest.mark.parametrize(("expected", "actual", "business_count"), [
    ("COMPLETED", "FAILED", 1), ("BLOCKED", "BLOCKED", 0),
])
def test_monitor_security_bypasses_sample_floor(tmp_path: Path, expected: str, actual: str, business_count: int) -> None:
    monitor = EvolutionMonitor(tmp_path / "skills", tmp_path / "logs", tmp_path / "outputs")
    log = _write_synthetic_task_log(
        tmp_path / "task_security.jsonl", task_id="security", skill_version="v1.1",
        expected_outcome=expected, actual_outcome=actual, security_violation=True,
    )
    verdict = replay_task_logs_to_observation_window(
        [log], monitor, outputs_dir=tmp_path, target_version="v1.1", dry_run=True,
    )["verdict"]
    assert verdict.status == "ROLLBACK_TRIGGERED"
    assert verdict.effective_business_samples == business_count
    assert verdict.error_rate == (1.0 if business_count else None)
    assert verdict.security_violations == 1 and verdict.trigger_reasons == ["security_violations 1 > 0"]


def test_monitor_governance_exclusion_and_canary_rollback(tmp_path: Path) -> None:
    """Expected governance blocks are excluded from SLA denominator; real v1.1 degradation triggers ROLLBACK."""
    src_logs = tmp_path / "canary_logs"
    src_logs.mkdir(parents=True, exist_ok=True)
    canary_logs = [
        # Governance expected block -> must be excluded from business error denominator
        _write_synthetic_task_log(
            src_logs / "task_gov_block.jsonl",
            task_id="v11-gov",
            skill_version="v1.1",
            expected_outcome="BLOCKED",
            actual_outcome="BLOCKED",
        ),
        # 1 healthy business run
        _write_synthetic_task_log(
            src_logs / "task_ok.jsonl",
            task_id="v11-ok",
            skill_version="v1.1",
            expected_outcome="COMPLETED",
            actual_outcome="COMPLETED",
        ),
        # 1 degraded business run -> 50% error_rate > 20% -> triggers ROLLBACK
        _write_synthetic_task_log(
            src_logs / "task_fail.jsonl",
            task_id="v11-fail",
            skill_version="v1.1",
            expected_outcome="COMPLETED",
            actual_outcome="FAILED",
        ),
    ]

    tmp_skills = tmp_path / "skills"
    tmp_logs = tmp_path / "logs"
    tmp_out = tmp_path / "out"
    tmp_skills.mkdir(parents=True, exist_ok=True)
    (tmp_skills / "active_version.json").write_text(
        json.dumps({"active_version": "v1.1"}, indent=2),
        encoding="utf-8",
    )
    (tmp_skills / "version_registry.json").write_text(
        json.dumps(
            {
                "active_version": "v1.1",
                "stable_version": "v1.0",
                "previous_stable_version": "v1.0",
                "versions": {
                    "v1.0": {"status": "STABLE"},
                    "v1.1": {"status": "PROMOTED"},
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    monitor = EvolutionMonitor(skills_dir=tmp_skills, logs_dir=tmp_logs, outputs_dir=tmp_out)
    replay = replay_task_logs_to_observation_window(
        canary_logs,
        monitor=monitor,
        thresholds=ObservationThresholds(min_business_samples=2),
        outputs_dir=tmp_out,
        target_version="v1.1",
    )
    verdict = replay["verdict"]
    assert verdict.excluded_governance_blocks == 1
    assert verdict.effective_business_samples == 2
    assert verdict.error_rate == pytest.approx(0.5)
    assert verdict.status == "ROLLBACK"
    assert verdict.rolled_back_to == "v1.0"

    active_after = json.loads((tmp_skills / "active_version.json").read_text(encoding="utf-8"))
    reg_after = json.loads((tmp_skills / "version_registry.json").read_text(encoding="utf-8"))
    assert active_after["active_version"] == "v1.0"
    assert reg_after["active_version"] == "v1.0"
    assert reg_after["versions"]["v1.1"]["status"] == "ROLLED_BACK"
