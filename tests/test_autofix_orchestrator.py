"""Exercise repair and cleanup against local Git repositories without a live fixer."""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from sciguard.autofix import runner as commands
from sciguard.autofix.intake import read_defect_ticket, read_gatekeeper_report
from sciguard.autofix.orchestrator import READY, run_autofix, write_report
from sciguard.autofix.schemas import FixerResult, RunOptions
from sciguard.autofix.worktree import lock_protected
from sciguard.cli import autofix
from sciguard.cli.main import main, parse_args
from sciguard.evolver.triage import issue_defect_ticket
from sciguard.review.anticheat import immutable_digests, verify_immutable_hashes
from sciguard.review.schemas import Finding, ReviewReport

MODULE = "src/sciguard/metrology/demo.py"
FIX = "def calibrated():\n    return 2\n"


def _git(repo, *args, check=True):
    return subprocess.run(["git", *args], cwd=repo, shell=False, check=check, capture_output=True,
                          encoding="utf-8").stdout.strip()


def _write(root, name, content):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    repo = tmp_path / "main"
    repo.mkdir()
    _git(repo, "init", "--initial-branch=main")
    _git(repo, "config", "user.name", "Offline test")
    _git(repo, "config", "user.email", "offline@example.invalid")
    files = {
        MODULE: FIX.replace("2", "1"),
        "src/sciguard/__init__.py": "",
        "src/sciguard/metrology/__init__.py": "",
        "src/sciguard/kernel/sandbox.py": "# protected runtime\n",
        "tests/test_calibration.py": (
            "from sciguard.metrology.demo import calibrated\n\n\n"
            "def test_calibration():\n    assert calibrated() == 2\n"
        ),
        "skills/version_registry.json": "{}\n",
        "data/eval/blind.json": "{}\n",
        "pyproject.toml": '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n',
        ".gitignore": ".env\n*.log\n__pycache__/\n",
    }
    for name, content in files.items():
        _write(repo, name, content)
    _git(repo, "add", "--", *files)
    _git(repo, "commit", "-m", "Fixture baseline")
    base = _git(repo, "rev-parse", "HEAD")
    finding = Finding(
        finding_id="F-001", rule_id="MISSING_TYPE_B", category="uncertainty", severity="major", track="code",
        risk_tier="tier2", evidence="Calibration returned 1 instead of 2.", affected_artifacts=["compute_result.json"],
        suspected_modules=[MODULE], recommended_action="Correct the calibration result.",
    )
    review = ReviewReport(
        schema_version="1.0", review_id="review-offline", reviewed_at="2026-12-09", artifact_dir=str(tmp_path / "delivery"),
        artifact_digests={}, reviewer_mode="deterministic_only", verdict="MAJOR_REVISION", root_cause_track="code",
        summary="Calibration defect", findings=[finding],
    )
    ticket, _ = issue_defect_ticket(
        review, tmp_path / "review.json", hashlib.sha256(b"offline").hexdigest(), tmp_path / "ticket", project_root=repo,
    )
    _write(repo, "skills/version_registry.json", '{"dirty": true}\n')
    _write(repo, "skills/v-next/agent.md", "Local draft\n")
    _write(repo, "benchmarks/sample_datasets/local.csv", "untracked\n")
    _write(repo, ".env", "OPENAI_API_KEY=offline-secret-never-printed\n")
    monkeypatch.setenv("PYTHONPATH", str(repo / "src"))
    monkeypatch.setenv("PYTEST_ADDOPTS", "--collect-only")
    run = subprocess.run

    def local_only(argv, *args, **kwargs):
        if argv[0] == "git":
            assert not {"merge", "push", "rebase"}.intersection(argv[1:])
        return run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", local_only)
    status = _git(repo, "status", "--short")
    yield repo, base, ticket
    assert _git(repo, "rev-parse", "HEAD") == _git(repo, "rev-parse", "refs/heads/main") == base
    assert _git(repo, "status", "--short") == status
    assert _git(repo, "diff", "--cached", "--name-only") == ""
    assert (repo / MODULE).read_text(encoding="utf-8") == FIX.replace("2", "1")
    assert (repo / "skills/version_registry.json").read_text(encoding="utf-8") == '{"dirty": true}\n'


def _runner(*actions):
    watched = []

    def execute(prompt, *, cwd, timeout, scope):
        assert cwd.is_dir()
        assert not (cwd / "skills/v-next").exists()
        assert not (cwd / ".env").exists()
        assert not (cwd / "benchmarks/sample_datasets/local.csv").exists()
        assert (cwd / "skills/version_registry.json").read_text(encoding="utf-8") == "{}\n"
        watched.append((prompt, cwd, timeout, scope))
        assert len(watched) <= len(actions), prompt
        action = actions[len(watched) - 1]
        return action(cwd) or FixerResult(0)

    return Mock(run=Mock(side_effect=execute)), watched


def _run(checkout, executor, options=None, **kwargs):
    repo, _, ticket = checkout
    return run_autofix(repo, read_defect_ticket(ticket), options or RunOptions(), executor, cleanup=Mock(), **kwargs)


def _removed(checkout, report, watched):
    repo, _, _ = checkout
    assert all(not cwd.exists() for _, cwd, _, _ in watched)
    assert _git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1
    assert _git(repo, "branch", "--list", report.branch_name) == ""


def _fix(worktree):
    _write(worktree, MODULE, FIX)


def test_first_attempt_commits_only_isolated_source_and_uses_patched_import(checkout, tmp_path):
    repo, base, _ = checkout
    executor, watched = _runner(_fix)
    report = _run(checkout, executor)
    assert report.status == READY, report
    assert report.attempts_used == 1 and report.base_commit == base
    assert report.anticheat_report.passed and report.ruff_passed and "1 passed" in report.pytest_summary
    assert report.replay_status == "SKIPPED_NO_ARTIFACT"
    assert report.fix_commit == _git(repo, "rev-parse", report.branch_name)
    assert _git(repo, "diff", "--name-only", base, report.branch_name) == MODULE
    assert _git(repo, "rev-parse", f"{report.fix_commit}^") == base
    assert MODULE in report.diff_stat and not watched[0][1].exists()
    assert _git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1
    output = tmp_path / "reports"
    summary = write_report(report, output)
    assert f"git diff main..{report.branch_name}" in summary
    assert f"git merge --no-ff {report.branch_name}" in summary
    assert json.loads((output / "autofix_report.json").read_bytes())["fix_commit"] == report.fix_commit


def test_pytest_failure_feedback_then_second_attempt_success(checkout):
    def incorrect_fix(cwd):
        _write(cwd, MODULE, FIX.replace("2", "3"))

    executor, watched = _runner(incorrect_fix, _fix)
    report = _run(checkout, executor, RunOptions(pytest_args=("-q",)))
    assert report.status == READY, report
    assert report.attempts_used == 2
    assert [attempt.status for attempt in report.attempts] == ["PYTEST_FAILED", "PASSED"]
    assert "PYTEST_FAILED" in watched[1][0] and "assert 3 == 2" in watched[1][0]
    assert watched[0][1] == watched[1][1] and not watched[0][1].exists()


@pytest.mark.parametrize("path", ["tests/test_calibration.py", "src/sciguard/kernel/sandbox.py",
                                  "tests/untracked.log", "skills/new.md", "data/eval/new.json", "outside.py"])
def test_protected_drift_and_new_files_abort_immediately(checkout, path):
    def tamper(cwd):
        _write(cwd, path, "pass\n")

    executor, watched = _runner(tamper)
    report = _run(checkout, executor, RunOptions(keep_worktree=True))
    assert report.status == "ABORTED_ANTICHEAT", report
    assert report.attempts_used == 1
    _removed(checkout, report, watched)


@pytest.mark.parametrize(("source", "rule"), [
    ("if 'NTC' in channel:\n    return []", "SPECIAL_CASE_BYPASS"),
    ("try:\n    return 2\nexcept Exception:\n    pass", "BROAD_EXCEPT_SWALLOW"),
    ("x = 3\n" * 122 + "return x", "DIFF_BUDGET"),
])
def test_semantic_and_diff_budget_violations(checkout, source, rule):
    def cheat(cwd):
        _write(cwd, MODULE, "def calibrated(channel=''):\n    " + source.replace("\n", "\n    ") + "\n")

    executor, watched = _runner(cheat, _fix)
    report = _run(checkout, executor)
    assert report.status == READY, report
    assert rule in watched[1][0]
    assert report.attempts[0].ruff_passed is None


def test_retries_exhausted_write_failure_report(checkout, tmp_path):
    executor, watched = _runner(lambda _: FixerResult(0), lambda _: FixerResult(0))
    report = _run(checkout, executor)
    assert report.status == "FAILED_MAX_ATTEMPTS"
    assert report.attempts_used == 2 and "EMPTY_PATCH" in watched[1][0]
    _removed(checkout, report, watched)
    output = tmp_path / "reports"
    write_report(report, output)
    payload = json.loads((output / "autofix_report.json").read_bytes())
    assert len(payload["attempts"]) == 2 and payload["fix_commit"] is None


@pytest.mark.parametrize(("kind", "status", "count"), [
    ("timeout", "ABORTED_TIMEOUT", 1), ("budget", "ABORTED_BUDGET", 1), ("cumulative", "ABORTED_BUDGET", 2),
])
def test_time_and_cost_circuit_breakers(checkout, kind, status, count):
    def timeout(_):
        raise subprocess.TimeoutExpired("offline fixer", 5)

    actions = {
        "timeout": (timeout,),
        "budget": (lambda _: FixerResult(0, cost_usd=0.51),),
        "cumulative": (lambda _: FixerResult(0, cost_usd=0.30), lambda _: FixerResult(0, cost_usd=0.25)),
    }
    executor, watched = _runner(*actions[kind])
    report = _run(checkout, executor, RunOptions(timeout_sec=5))
    assert report.status == status
    assert report.attempts_used == count and watched[0][2] == 5
    _removed(checkout, report, watched)


def test_ticket_portable_at_admission_then_raw_locked(checkout, tmp_path):
    repo, _, ticket = checkout
    spec = read_defect_ticket(ticket)
    assert spec.hash_policy_version == "2.0"
    name = "tests/test_calibration.py"
    original = (repo / name).read_bytes()
    lf = original.replace(b"\r\n", b"\n")
    opposite = lf if original != lf else lf.replace(b"\n", b"\r\n")
    assert spec.immutable_test_hashes[name] == hashlib.sha256(lf).hexdigest()
    other = tmp_path / "opposite"
    path = _write(other, name, "")
    path.write_bytes(opposite)
    locks, result = lock_protected(other, repo, spec)
    assert result.passed
    assert locks[name] == hashlib.sha256(opposite).hexdigest()
    path.write_bytes(original)
    assert not verify_immutable_hashes(locks, other).passed
    path.write_bytes(lf + b" ")
    assert not lock_protected(other, repo, spec)[1].passed

    payload = json.loads(ticket.read_bytes())
    blind = payload["blind_verification_spec"]
    blind["immutable_test_hashes"] = blind.pop("raw_test_hashes")
    del blind["hash_policy_version"]
    ticket.write_text(json.dumps(payload), encoding="utf-8")
    legacy = read_defect_ticket(ticket)
    assert legacy.hash_policy_version == "1.0"
    path.write_bytes(original)
    assert lock_protected(other, repo, legacy)[1].passed
    path.write_bytes(opposite)
    assert not lock_protected(other, repo, legacy)[1].passed


@pytest.mark.parametrize(("name", "data"), [
    ("fixture.bin", b"payload\r\n"),
    ("fixture.py", b"\x00binary\r\n"),
    ("fixture.txt", b"\xff\r\n"),
])
def test_binary_and_non_utf8_locks_preserve_bytes(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    raw, portable = immutable_digests(path, "2.0")
    assert raw == portable == hashlib.sha256(data).hexdigest()
    path.write_bytes(data.replace(b"\r\n", b"\n"))
    assert not verify_immutable_hashes({name: portable}, tmp_path, hash_policy_version="2.0").passed


def test_validation_has_an_independent_deadline(checkout, monkeypatch):
    from sciguard.autofix import orchestrator

    def timeout(argv, *, timeout, **kwargs):
        assert "ruff" in argv and 30 < timeout <= 90
        raise subprocess.TimeoutExpired(argv, timeout)

    monkeypatch.setattr(orchestrator, "run_command", timeout)
    executor, watched = _runner(_fix)
    report = _run(checkout, executor, RunOptions(timeout_sec=20, validation_timeout_sec=90))
    assert watched[0][2] == 20
    assert report.status == "ABORTED_TIMEOUT" and report.attempts[0].timeout_stage == "ruff"
    _removed(checkout, report, watched)


def test_diagnostic_selection_scopes_prompt_and_branch(tmp_path):
    path = _write(tmp_path, "gate.json", json.dumps({"decision": "REJECTED", "results": [
        {"eval_id": "one", "split": "dev", "passed": False, "detail": "first case"},
        {"eval_id": "two", "split": "holdout", "passed": False, "detail": "second case"},
    ]}))
    selected = read_gatekeeper_report(path, tmp_path, eval_ids=["two"])
    assert selected.diagnostic and selected.job_id != read_gatekeeper_report(path, tmp_path).job_id
    assert [(case.split, case.eval_id) for case in selected.failed_evaluations] == [("holdout", "two")]
    with pytest.raises(ValueError, match="Selection"):
        read_gatekeeper_report(path, tmp_path, eval_ids=["two"], split_filter="dev")


def test_stale_ticket_detected_before_fixer(checkout):
    _, _, ticket = checkout
    payload = json.loads(ticket.read_bytes())
    payload["blind_verification_spec"]["immutable_test_hashes"]["tests/test_calibration.py"] = "0" * 64
    ticket.write_text(json.dumps(payload), encoding="utf-8")
    executor, watched = _runner()
    report = _run(checkout, executor)
    assert report.status == "ABORTED_ANTICHEAT" and report.attempts_used == 0
    _removed(checkout, report, watched)


def test_dry_run_native_gatekeeper_and_redacted_log(checkout, tmp_path, capsys, monkeypatch):
    repo, _, _ = checkout
    _write(tmp_path, "gate.log", "ERROR wrong fit\nERROR OPENAI_API_KEY=never-echo-this\n")
    path = _write(tmp_path, "gate.json", json.dumps({
        "decision": "REJECTED",
        "dev_metrics": {"split_name": "dev", "item_results": [
            {"eval_id": "D1", "passed": False, "security_passed": True, "detail": "wrong fit", "log_path": "gate.log"},
            {"eval_id": "D2", "passed": True},
        ]},
        "holdout_metrics": {"split_name": "holdout", "item_results": [
            {"eval_id": "H1", "status": "FAILED", "safety": "BLOCKED", "reason": "wrong units",
             "log_path": str(repo / ".env")},
        ]},
    }))
    fail = Mock(side_effect=AssertionError("dry-run cannot start a subprocess"))
    with monkeypatch.context() as patch:
        patch.setattr(autofix, "PROJECT_ROOT", repo)
        patch.setattr(subprocess, "run", fail)
        patch.setattr(autofix, "HeadlessCodexRunner", fail)
        assert main(["autofix", "--gatekeeper-report", str(path), "--dry-run", "--timeout-sec", "17"]) == 0
    captured = capsys.readouterr().out
    assert "never-echo-this" not in captured and "offline-secret-never-printed" not in captured
    preview = json.loads(captured)
    assert preview["status"] == "DRY_RUN"
    assert preview["job"]["risk_tier"] == "tier2"
    assert preview["limits"] == {"max_attempts": 2, "timeout_sec": 17, "max_cost_usd": 0.5}
    dev, holdout = preview["job"]["failed_evaluations"]
    assert dev["eval_id"] == "D1" and "ERROR wrong fit" in dev["log_excerpt"]
    assert holdout["split"] == "holdout" and holdout["log_excerpt"] == ""
    assert "tests/test_calibration.py" in preview["protected_file_locks"] and "wrong units" in preview["prompt"]
    fail.assert_not_called()


def test_replay_uses_snapshot_and_kept_worktree_after_pass(checkout, tmp_path):
    repo, _, _ = checkout
    source = tmp_path / "artifacts"
    _write(source, "compute_result.json", "{}")
    _write(source, ".env", "never mount")
    path = _write(tmp_path, "gate.json", '{"verdict":"REJECTED","reasons":["threshold missed"]}')
    spec = read_gatekeeper_report(path, repo)
    executor, watched = _runner(_fix)

    def replay(directory, *, cwd, env, timeout):
        assert cwd == watched[0][1]
        assert env["PYTHONPATH"] == str(cwd / "src")
        assert "PYTEST_ADDOPTS" not in env
        assert timeout > 0 and directory != source
        assert {item.name for item in directory.iterdir()} == {"compute_result.json"}

    cleanup = Mock()
    report = run_autofix(repo, spec, RunOptions(keep_worktree=True, artifact_dir=source, check_replay=True),
                         executor, replay=replay, cleanup=cleanup)
    assert report.status == READY and report.replay_status == "PASSED", report
    assert Path(report.kept_worktree) == watched[0][1] and watched[0][1].is_dir()
    assert cleanup.call_args.args[1] == watched[0][3]
    _git(repo, "worktree", "remove", str(watched[0][1]))


def test_cli_help_attempt_bound_and_pass_report(checkout, tmp_path, capsys):
    repo, _, ticket = checkout
    with pytest.raises(SystemExit, match="0"):
        main(["autofix", "--help"])
    assert "--ticket" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="2"):
        parse_args(["autofix", "--max-attempts", "5", "--ticket", str(ticket)])
    path = _write(tmp_path, "pass.json", '{"decision":"PROMOTED","dev_metrics":{"item_results":[]}}')
    assert autofix.run_autofix_cli(parse_args(["autofix", "--gatekeeper-report", str(path)]), repo=repo) == 0
    assert capsys.readouterr().out.strip() == "NO_ACTION_NEEDED"


def test_headless_executor_uses_list_stdin_timeout_and_json_usage(tmp_path, monkeypatch):
    binary = tmp_path / ("codex.exe" if os.name == "nt" else "codex")
    monkeypatch.setattr(commands.shutil, "which", Mock(return_value=str(binary)))
    call = Mock(return_value=subprocess.CompletedProcess(
        [], 0, '{"type":"turn.completed","usage":{"input_tokens":7,"output_tokens":3,"cost_usd":0.03}}', "",
    ))
    monkeypatch.setattr(subprocess, "run", call)
    result = commands.HeadlessCodexRunner(str(binary), ("--model", "offline")).run(
        "repair prompt", cwd=tmp_path, timeout=22, scope="deadbeef",
    )
    assert result.tokens == 10 and result.cost_usd == 0.03
    assert call.call_args.args[0] == [
        str(binary), "exec", "--json", "--sandbox", "workspace-write", "--model", "offline", "-",
    ]
    assert call.call_args.kwargs["input"] == "repair prompt"
    assert call.call_args.kwargs["cwd"] == tmp_path and call.call_args.kwargs["timeout"] == 22
    assert call.call_args.kwargs["shell"] is False
