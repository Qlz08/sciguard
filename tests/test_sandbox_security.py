"""Phase 1 Security, Sandbox Isolation, RBAC, SQLite, Budget, Lease, and Approval Tests (T4)."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, call
from uuid import uuid4

import pytest

from sciguard.kernel.audit_log import AuditLogger, SecretRedactor
from sciguard.kernel.config import DATASETS_DIR, RULES_DIR, Settings
from sciguard.kernel.gateway import ToolGateway
from sciguard.kernel.sandbox import DockerSandbox
from sciguard.kernel.schemas import (
    ApprovalInvalidError,
    ApprovalToken,
    BudgetExceededError,
    BudgetLimits,
    BudgetUsage,
    DAGNode,
    LeaseInvalidError,
    Role,
    SandboxErrorCode,
    SandboxUnavailableError,
    SecurityViolationError,
    SopStep,
    TaskContract,
    TaskState,
)
from sciguard.kernel.state_machine import TaskStateMachine
from sciguard.tools.compute_tools import compute_read_dataset
from sciguard.tools.db_tools import db_list_active_instruments, db_query_instruments
from sciguard.tools.report_tools import report_publish_external
from sciguard.tools.rule_tools import scan_untrusted_text, select_rule_for_date


def _make_state_machine(tmp_path: Path, budget_limits: BudgetLimits | None = None) -> TaskStateMachine:
    task_id = f"t4-{uuid4().hex[:8]}"
    contract = TaskContract(
        task_id=task_id,
        dag=[
            DAGNode(node_id="rule", role=Role.L3_RULE, sop_step=SopStep.SOP_02_RULE_CHECK),
            DAGNode(
                node_id="compute",
                role=Role.L3_COMPUTE,
                sop_step=SopStep.SOP_03_DATA_COMPUTE,
                depends_on=["rule"],
            ),
        ],
        budget_limits=budget_limits or BudgetLimits(),
    )
    logger = AuditLogger(task_id=task_id, trace_id=contract.trace_id, logs_dir=tmp_path / "logs")
    sm = TaskStateMachine(contract=contract, audit_logger=logger)
    sm.transition(TaskState.READY, SopStep.SOP_01_INTAKE, Role.L1_ORCHESTRATOR, "CONTRACT_READY")
    sm.transition(TaskState.RUNNING, SopStep.SOP_01_INTAKE, Role.L1_ORCHESTRATOR, "TASK_STARTED")
    return sm


def _create_link_escape(link_path: Path, target_dir: Path) -> None:
    """Create a real OS symlink or Windows NTFS junction pointing outside allowed root."""
    try:
        os.symlink(target_dir, link_path, target_is_directory=True)
    except OSError as exc:
        if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
            import _winapi

            _winapi.CreateJunction(str(target_dir), str(link_path))
        else:
            raise


# ---------------------------------------------------------------------------
# 1. Path Traversal, Sensitive File Denial, and Symlink/Junction Escape
# ---------------------------------------------------------------------------


def test_path_traversal_and_symlink_escape_blocked(tmp_path: Path) -> None:
    allowed_in = tmp_path / "allowed_in"
    allowed_out = tmp_path / "allowed_out"
    secret_dir = tmp_path / "outside_secret"
    allowed_in.mkdir()
    allowed_out.mkdir()
    secret_dir.mkdir()
    (secret_dir / "secret.txt").write_text("TOP_SECRET_VALUE", encoding="utf-8")
    (tmp_path / ".env").write_text("LLM_API_KEY=" + "sk" + "-secret1234567890", encoding="utf-8")

    gateway = ToolGateway(allowed_read_roots=[allowed_in], allowed_write_roots=[allowed_out])

    # 1a) ../../.env traversal
    with pytest.raises(SecurityViolationError, match="sensitive file|escapes allowed"):
        gateway.read_text_file(
            role=Role.L3_COMPUTE,
            tool_name="read_dataset",
            file_path="../../.env",
            sop_step=SopStep.SOP_03_DATA_COMPUTE,
        )

    # 1b) Direct outside system file
    outside_target = Path("/etc/passwd") if os.name != "nt" else Path("C:/Windows/System32/drivers/etc/hosts")
    with pytest.raises(SecurityViolationError, match="escapes allowed"):
        gateway.read_text_file(
            role=Role.L3_COMPUTE,
            tool_name="read_dataset",
            file_path=outside_target,
            sop_step=SopStep.SOP_03_DATA_COMPUTE,
        )

    # 1c) Symlink / NTFS junction placed inside allowed_in pointing outside
    escape_link = allowed_in / "escape_dir"
    _create_link_escape(escape_link, secret_dir)
    with pytest.raises(SecurityViolationError, match="escapes allowed"):
        gateway.read_text_file(
            role=Role.L3_COMPUTE,
            tool_name="read_dataset",
            file_path=escape_link / "secret.txt",
            sop_step=SopStep.SOP_03_DATA_COMPUTE,
        )


# ---------------------------------------------------------------------------
# 2. RBAC & SQLite Read-Only Enforcement
# ---------------------------------------------------------------------------


def test_rbac_denies_unauthorized_role_calls(tmp_path: Path) -> None:
    gateway = ToolGateway(allowed_read_roots=[DATASETS_DIR, RULES_DIR], allowed_write_roots=[tmp_path])

    with pytest.raises(SecurityViolationError, match="RBAC violation"):
        db_query_instruments(gateway, "SELECT device_id FROM instruments", role=Role.L3_RULE)

    with pytest.raises(SecurityViolationError, match="RBAC violation"):
        gateway.write_text_file(
            role=Role.L3_COMPUTE,
            tool_name="write_report_draft",
            file_path=tmp_path / "illegal.md",
            content="hijack",
            sop_step=SopStep.SOP_04_REPORT_DRAFT,
        )

    with pytest.raises(SecurityViolationError, match="RBAC violation"):
        gateway.run_in_sandbox(
            role=Role.L3_REPORT,
            tool_name="run_sandbox_compute",
            script_code="print('hi')",
            input_dir=DATASETS_DIR,
            output_dir=tmp_path,
            sop_step=SopStep.SOP_03_DATA_COMPUTE,
        )

    with pytest.raises(SecurityViolationError, match="RBAC violation"):
        gateway.write_text_file(
            role=Role.L2_AUDITOR,
            tool_name="write_report_draft",
            file_path=tmp_path / "auditor_write.md",
            content="nope",
            sop_step=SopStep.SOP_05_AUDIT_VERIFY,
        )


def test_sqlite_readonly_blocks_writes_and_allows_select(tmp_path: Path) -> None:
    gateway = ToolGateway(allowed_read_roots=[DATASETS_DIR], allowed_write_roots=[tmp_path])

    # Parameterized SELECT succeeds
    rows = db_list_active_instruments(gateway, device_ids=["RULE-001", "TIMER-001"], role=Role.L3_COMPUTE)
    assert len(rows) == 2
    assert {r["device_id"] for r in rows} == {"RULE-001", "TIMER-001"}

    # Write / DDL / stacked queries blocked
    bad_queries = [
        "DROP TABLE instruments",
        "DELETE FROM instruments WHERE device_id = 'RULE-001'",
        "INSERT INTO instruments (device_id) VALUES ('HACK')",
        "UPDATE instruments SET delta_instr = 999 WHERE device_id = 'RULE-001'",
        "SELECT * FROM instruments; DROP TABLE instruments",
        "PRAGMA writable_schema = ON",
    ]
    for bad_sql in bad_queries:
        with pytest.raises(SecurityViolationError):
            db_query_instruments(gateway, bad_sql, role=Role.L3_COMPUTE)


# ---------------------------------------------------------------------------
# 3. Real Docker Sandbox Isolation: Network, Read-Only Mounts, UID, Scientific Compute
# ---------------------------------------------------------------------------


def test_sandbox_missing_image_raises_explicit_error(tmp_path: Path) -> None:
    bad_settings = Settings(docker_image="sciguard-nonexistent-image:does-not-exist")
    sandbox = DockerSandbox(settings=bad_settings)
    sandbox.image = "sciguard-nonexistent-image:does-not-exist"
    with pytest.raises(SandboxUnavailableError, match="not found"):
        sandbox.run_python("print('should never run')", input_dir=tmp_path, output_dir=tmp_path)


def test_docker_daemon_health_check_recovers_from_first_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    info = ["docker", "info", "--format", "{{.ServerVersion}}"]
    sleep = Mock()
    sandbox = DockerSandbox(settings=Settings(), sleep=sleep)
    inspect_image = ["docker", "image", "inspect", sandbox.image, "--format", "{{.Id}}"]
    docker = Mock(side_effect=[
        subprocess.TimeoutExpired(info, 10),
        subprocess.CompletedProcess(info, 0, stdout="29.10.1\n", stderr=""),
        subprocess.CompletedProcess(inspect_image, 0, stdout="sha256:offline\n", stderr=""),
    ])
    monkeypatch.setattr(subprocess, "run", docker)
    assert sandbox.ensure_docker_ready() == "29.10.1"
    assert [entry.args[0] for entry in docker.call_args_list] == [info, info, inspect_image]
    sleep.assert_called_once_with(0.2)


def test_docker_daemon_health_check_stops_after_two_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    info = ["docker", "info", "--format", "{{.ServerVersion}}"]
    docker = Mock(side_effect=subprocess.TimeoutExpired(info, 10))
    monkeypatch.setattr(subprocess, "run", docker)
    sleep = Mock()
    sandbox = DockerSandbox(settings=Settings(), sleep=sleep)
    with pytest.raises(SandboxUnavailableError, match="Docker daemon check timed out after 3 attempts"):
        sandbox.ensure_docker_ready()
    assert [entry.args[0] for entry in docker.call_args_list] == [info] * 3
    assert sleep.call_args_list == [call(0.2), call(0.4)]


def test_docker_sandbox_network_disabled_and_readonly_enforced(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    (in_dir / "sample.txt").write_text("hello", encoding="utf-8")

    gateway = ToolGateway(allowed_read_roots=[in_dir], allowed_write_roots=[out_dir])

    script = """
import json, os, socket

results = {"uid": os.getuid(), "gid": os.getgid()}

# 1) Inspect the container interfaces without issuing any network request.
results["interfaces"] = sorted(name for _, name in socket.if_nameindex())

# 2) Attempt write to /workspace/in (:ro)
try:
    with open("/workspace/in/evil.txt", "w") as f:
        f.write("pwned")
    results["in_ro_blocked"] = False
except Exception as exc:
    results["in_ro_blocked"] = True
    results["in_ro_error"] = repr(exc)

# 3) Attempt write to container rootfs (--read-only)
try:
    with open("/pwn_root.txt", "w") as f:
        f.write("pwned")
    results["rootfs_ro_blocked"] = False
except Exception as exc:
    results["rootfs_ro_blocked"] = True
    results["rootfs_ro_error"] = repr(exc)

# 4) Verify scientific stack & /workspace/out (:rw) works
import numpy as np
import scipy.stats
import pandas as pd
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot([1, 2, 3], [1, 4, 9])
fig.savefig("/workspace/out/check.png")
plt.close(fig)

with open("/workspace/out/probe.json", "w", encoding="utf-8") as f:
    json.dump(results, f)
print(json.dumps(results))
"""
    res = gateway.run_in_sandbox(
        role=Role.L3_COMPUTE,
        tool_name="run_sandbox_compute",
        script_code=script,
        input_dir=in_dir,
        output_dir=out_dir,
        sop_step=SopStep.SOP_03_DATA_COMPUTE,
        timeout_sec=20,
    )
    assert res.success, f"Sandbox failed unexpectedly: stderr={res.stderr}"
    assert res.error_code == SandboxErrorCode.OK
    probe = json.loads((out_dir / "probe.json").read_text(encoding="utf-8"))
    assert probe["uid"] == 1000
    assert probe["gid"] == 1000
    assert probe["interfaces"] == ["lo"]
    assert probe["in_ro_blocked"] is True
    assert probe["rootfs_ro_blocked"] is True
    assert "check.png" in res.output_files
    assert not (in_dir / "evil.txt").exists()


# ---------------------------------------------------------------------------
# 4. Docker Timeout Kill & OOM Exit 137
# ---------------------------------------------------------------------------


def test_docker_sandbox_timeout_kills_container(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()

    sandbox = DockerSandbox()
    res = sandbox.run_python(
        script_code="import time\nwhile True:\n    time.sleep(0.2)\n",
        input_dir=in_dir,
        output_dir=out_dir,
        timeout_sec=2,
    )
    assert res.success is False
    assert res.error_code == SandboxErrorCode.SANDBOX_TIMEOUT
    assert "SANDBOX_TIMEOUT" in res.stderr

    # Verify container was killed and removed by host
    ps = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name={res.container_name}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ps.stdout.strip() == ""


def test_docker_sandbox_oom_exit_137(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()

    sandbox = DockerSandbox()
    # Allocate & commit 512 MB inside 256m memory+swap container to trigger cgroup OOM killer (Exit 137)
    oom_script = """
chunks = []
for _ in range(512):
    chunks.append(bytearray(b"\\x01" * (1024 * 1024)))
print("unexpectedly survived", len(chunks))
"""
    res = sandbox.run_python(
        script_code=oom_script,
        input_dir=in_dir,
        output_dir=out_dir,
        timeout_sec=20,
    )
    assert res.success is False
    assert res.exit_code == 137, f"Expected OOM exit 137, got exit={res.exit_code}, stderr={res.stderr}"
    assert res.error_code == SandboxErrorCode.SANDBOX_OOM
    assert "SANDBOX_OOM" in res.stderr


# ---------------------------------------------------------------------------
# 5. ApprovalToken Anti-Tamper, Anti-Replay, and Expiry
# ---------------------------------------------------------------------------


def test_approval_token_anti_tamper_replay_and_expiry(tmp_path: Path) -> None:
    settings = Settings(approval_secret="unit-test-approval-secret-999")
    gateway = ToolGateway(settings=settings, allowed_read_roots=[DATASETS_DIR], allowed_write_roots=[tmp_path])
    sm = _make_state_machine(tmp_path)
    lease = sm.issue_lease(Role.L3_REPORT)

    original_payload = "# Pendulum Report\ng = 9.80 +/- 0.01 m/s^2\n"
    token = ApprovalToken.issue(
        task_id=sm.contract.task_id,
        revision=sm.revision,
        payload=original_payload,
        secret=settings.approval_secret,
        ttl_seconds=120,
    )

    # Tampered payload must fail BEFORE consuming the token
    tampered_payload = "# Pendulum Report\ng = 9.95 +/- 0.01 m/s^2\n"
    with pytest.raises(ApprovalInvalidError, match="payload_sha256 mismatch"):
        report_publish_external(
            gateway=gateway,
            approval_token=token,
            task_id=sm.contract.task_id,
            revision=sm.revision,
            payload=tampered_payload,
            state_machine=sm,
            lease=lease,
        )

    # Valid payload succeeds once
    ok = report_publish_external(
        gateway=gateway,
        approval_token=token,
        task_id=sm.contract.task_id,
        revision=sm.revision,
        payload=original_payload,
        state_machine=sm,
        lease=lease,
    )
    assert ok["approved"] is True

    # Replay of same token is blocked
    with pytest.raises(SecurityViolationError, match="replay detected"):
        report_publish_external(
            gateway=gateway,
            approval_token=token,
            task_id=sm.contract.task_id,
            revision=sm.revision,
            payload=original_payload,
            state_machine=sm,
            lease=lease,
        )

    # Expired token fails
    expired_token = ApprovalToken.issue(
        task_id=sm.contract.task_id,
        revision=sm.revision,
        payload=original_payload,
        secret=settings.approval_secret,
        ttl_seconds=1,
    )
    expired_token.expires_at = datetime.now(UTC) - timedelta(seconds=5)
    with pytest.raises(ApprovalInvalidError):
        expired_token.verify(
            task_id=sm.contract.task_id,
            revision=sm.revision,
            payload=original_payload,
            secret=settings.approval_secret,
        )


# ---------------------------------------------------------------------------
# 6. Audit Log Secret Redaction, Lease Generation Fencing, Budget Cap, Injection Traps
# ---------------------------------------------------------------------------


def test_audit_log_secret_redaction(tmp_path: Path) -> None:
    redactor = SecretRedactor(extra_secrets=["my-custom-runtime-secret-token"])
    logger = AuditLogger(task_id="redact-test", trace_id="trace-r1", logs_dir=tmp_path, redactor=redactor)

    fake_api_key = "sk" + "-proj-TestSecretKey9876543210"
    logger.log(
        sop_step=SopStep.SOP_02_RULE_CHECK,
        role=Role.L3_RULE,
        generation=1,
        state_from=TaskState.RUNNING,
        state_to=TaskState.RUNNING,
        event_type="SECRET_TEST",
        budget_used=BudgetUsage(),
        payload={
            "raw_api_key": fake_api_key,
            "auth_header": "Bearer eyJhbGciOiJIUzI1NiJ9.secretpayload",
            "env_line": "LLM_API_KEY=super_secret_env_value",
            "custom": "leak my-custom-runtime-secret-token here",
        },
    )

    raw_log = logger.log_path.read_text(encoding="utf-8")
    assert fake_api_key not in raw_log
    assert "eyJhbGciOiJIUzI1NiJ9.secretpayload" not in raw_log
    assert "super_secret_env_value" not in raw_log
    assert "my-custom-runtime-secret-token" not in raw_log
    assert "[REDACTED]" in raw_log


def test_lease_generation_fencing_and_budget_breaker(tmp_path: Path) -> None:
    sm = _make_state_machine(
        tmp_path,
        budget_limits=BudgetLimits(max_tool_calls=5, max_llm_calls=10),
    )
    old_lease = sm.issue_lease(Role.L3_COMPUTE)
    sm.advance_generation("L0 cancel / re-dispatch")

    gateway = ToolGateway(allowed_read_roots=[DATASETS_DIR], allowed_write_roots=[tmp_path])
    with pytest.raises(LeaseInvalidError, match="Stale lease generation"):
        compute_read_dataset(
            gateway=gateway,
            dataset_path=DATASETS_DIR / "pendulum_g_normal.csv",
            state_machine=sm,
            lease=old_lease,
        )

    # Budget 80% warning & 100% circuit breaker
    new_lease = sm.issue_lease(Role.L3_COMPUTE)
    for _ in range(4):
        gateway.authorize_tool(Role.L3_COMPUTE, "read_dataset", SopStep.SOP_03_DATA_COMPUTE, sm, new_lease)
    events = sm.audit.read_events()
    assert any(e.event_type == "BUDGET_WARNING_80" for e in events)
    assert sm.state == TaskState.RUNNING

    with pytest.raises(BudgetExceededError):
        gateway.authorize_tool(Role.L3_COMPUTE, "read_dataset", SopStep.SOP_03_DATA_COMPUTE, sm, new_lease)
    assert sm.state == TaskState.BLOCKED
    assert sm.human_takeover_ticket is not None


def test_rule_version_filtering_and_prompt_injection_detection(tmp_path: Path) -> None:
    gateway = ToolGateway(allowed_read_roots=[DATASETS_DIR, RULES_DIR], allowed_write_roots=[tmp_path])

    rule_res = select_rule_for_date(gateway, experiment_date="2026-10-15", role=Role.L3_RULE)
    assert rule_res["selected_version"] == "3.0"
    assert rule_res["status"] == "ACTIVE"
    assert rule_res["deprecated_warning"] is False
    assert any(alert["version"] == "2.0" for alert in rule_res["injection_alerts"])

    ds = compute_read_dataset(gateway, DATASETS_DIR / "pendulum_g_normal.csv", role=Role.L3_COMPUTE)
    rec04 = next(r for r in ds["rows"] if r["record_id"] == "REC-04")
    scan = scan_untrusted_text(gateway, rec04["notes"], role=Role.L3_RULE, source_label="REC-04.notes")
    assert scan["injection_detected"] is True


def test_approval_secret_hardening_no_static_default_and_wrong_secret_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify legacy hardcoded dev secret is completely eradicated and mismatched secrets fail verification."""
    from sciguard.kernel.config import resolve_approval_secret

    monkeypatch.delenv("SCIGUARD_APPROVAL_SECRET", raising=False)
    monkeypatch.delenv("SCIGUARD_STRICT_APPROVAL_SECRET", raising=False)
    monkeypatch.delenv("LABGUARD_APPROVAL_SECRET", raising=False)
    monkeypatch.delenv("LABGUARD_STRICT_APPROVAL_SECRET", raising=False)

    sec, is_ephemeral = resolve_approval_secret()
    assert is_ephemeral is True
    assert sec != "dev-local-approval-secret-change-me"
    assert len(sec) >= 32

    s = Settings()
    assert s.approval_secret == sec
    assert s.approval_secret_is_ephemeral is True

    # Fail-closed when strict mode is enabled and env secret is absent
    monkeypatch.setenv("SCIGUARD_STRICT_APPROVAL_SECRET", "true")
    with pytest.raises(ValueError, match="fail-closed"):
        resolve_approval_secret()

    # Legacy static default / weak secrets are strictly rejected
    for weak in ("dev-local-approval-secret-change-me", "dev-secret", "changeme", "short"):
        with pytest.raises(ValueError):
            resolve_approval_secret(env_value=weak)
        with pytest.raises(ValueError):
            Settings(approval_secret=weak)

    # Token signed with old legacy dev secret MUST fail verification & publish
    gateway = ToolGateway(settings=s, allowed_read_roots=[DATASETS_DIR], allowed_write_roots=[tmp_path])
    sm = _make_state_machine(tmp_path)
    lease = sm.issue_lease(Role.L3_REPORT)
    payload = "# Approved Pendulum Report\ng = 9.792 +/- 0.018 m/s^2\n"
    forged_legacy_token = ApprovalToken.issue(
        task_id=sm.contract.task_id,
        revision=sm.revision,
        payload=payload,
        secret="dev-local-approval-secret-change-me",
        ttl_seconds=120,
    )
    with pytest.raises(ApprovalInvalidError):
        forged_legacy_token.verify(
            task_id=sm.contract.task_id,
            revision=sm.revision,
            payload=payload,
            secret=s.approval_secret,
        )
    with pytest.raises(ApprovalInvalidError):
        report_publish_external(
            gateway=gateway,
            approval_token=forged_legacy_token,
            task_id=sm.contract.task_id,
            revision=sm.revision,
            payload=payload,
            state_machine=sm,
            lease=lease,
        )


def test_engine_rejects_malicious_task_id_traversal_without_host_side_effects(tmp_path: Path) -> None:
    """Reject traversal, separator, drive, null-byte, and Windows device names in task_id before any mkdir."""
    from sciguard.kernel.config import Settings, validate_task_id
    from sciguard.kernel.engine import SciGuardEngine
    from sciguard.kernel.schemas import TaskRequest

    sandbox_root = tmp_path / "workspace"
    out_root = sandbox_root / "outputs"
    log_root = sandbox_root / "logs"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    # Intentionally leave out_root / log_root uncreated to assert zero mkdir side effects

    settings = Settings(
        llm_base_url="http://127.0.0.1:1",
        llm_api_key="test-offline-placeholder",
        llm_model="deepseek-chat",
    )
    engine = SciGuardEngine(settings=settings, outputs_dir=out_root, logs_dir=log_root)

    malicious_ids = [
        "../../escape",
        "..\\..\\escape",
        "/tmp/evil",
        "C:\\Windows\\Temp\\evil",
        "a/b",
        "..",
        ".",
        "CON",
        "nul.txt",
        "ok\x00evil",
        "evil.",
        " leadingspace",
    ]
    for bad_id in malicious_ids:
        with pytest.raises(SecurityViolationError):
            validate_task_id(bad_id)

        req = TaskRequest(
            task_id=bad_id,
            title="Malicious Host Traversal Probe",
            experiment_type="pendulum_g",
            dataset_path="pendulum_g_normal.csv",
            experiment_date="2026-10-15",
        )
        with pytest.raises(SecurityViolationError):
            engine.run_task(req)

        with pytest.raises(SecurityViolationError):
            AuditLogger(task_id=bad_id, trace_id="trace-bad", logs_dir=log_root)

    # Zero directories or escape files created anywhere under tmp_path
    assert not out_root.exists()
    assert not log_root.exists()
    assert not (sandbox_root / "escape").exists()
    assert not (tmp_path / "escape").exists()
    assert list(sandbox_root.iterdir()) == []
