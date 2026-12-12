"""Run bounded repair attempts and retain only a fully verified review branch."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import asdict, replace
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from ..evolver.triage import _repro_skeleton
from ..review.anticheat import AntiCheatReport, Violation, evaluate_patch_anticheat, verify_immutable_hashes
from ..review.io import read_public_file, unlinked_path
from ..review.schemas import PUBLIC_ARTIFACTS
from .intake import build_prompt, job_details, safe_excerpt
from .runner import FixerRunner, clean_containers, replay_artifacts
from .schemas import AttemptReport, AutofixJobSpec, AutofixReport, RunOptions
from .worktree import RepairWorktree, gate_environment, isolated_worktree, lock_protected, run_command

READY = "READY_FOR_HUMAN_REVIEW"


def preview(repo: Path, spec: AutofixJobSpec, options: RunOptions) -> dict:
    locks, verification = lock_protected(repo, repo, spec)
    return {
        "status": "DRY_RUN",
        "job": job_details(spec),
        "protected_file_locks": locks,
        "lock_source": "Preview from the current checkout; execution recomputes locks from HEAD.",
        "lock_verification": asdict(verification),
        "limits": {"max_attempts": min(spec.max_attempts, options.max_attempts), "timeout_sec": options.timeout_sec,
                   "max_cost_usd": options.max_cost_usd},
        "verification": {"validation_timeout_sec": options.validation_timeout_sec,
                         "pytest_args": options.pytest_args, "check_replay": options.check_replay,
                         "artifact_dir": str(options.artifact_dir) if options.artifact_dir else None},
        "prompt": build_prompt(spec, options, 1),
    }


def _snapshot_inputs(spec: AutofixJobSpec, options: RunOptions, temp: Path) -> tuple[Path | None, Path | None]:
    if options.artifact_dir is None:
        return None, None
    source = unlinked_path(options.artifact_dir)
    if not source.is_dir():
        raise ValueError("--artifact-dir must be a local directory")
    delivery = temp / "delivery"
    delivery.mkdir()
    for name in PUBLIC_ARTIFACTS:
        artifact = source / name
        if artifact.exists() or artifact.is_symlink():
            (delivery / name).write_bytes(read_public_file(unlinked_path(artifact))[1])
    skeleton = None
    if spec.repro_test_skeleton_path:
        _, data = read_public_file(spec.repro_test_skeleton_path)
        if data.decode("utf-8").replace("\r\n", "\n") != _repro_skeleton(list(spec.code_findings)):
            raise ValueError("Only the standard defect-ticket reproduction may be executed")
        skeleton = temp / "repro_test_skeleton.py"
        skeleton.write_bytes(data)
        skeleton.chmod(0o444)
    return delivery, skeleton


def _violations(attempt: AttemptReport, report: AntiCheatReport, *, hard: bool) -> None:
    attempt.anticheat_report = report
    attempt.status = "ABORTED_ANTICHEAT" if hard else "ANTICHEAT_FAILED"
    attempt.feedback = safe_excerpt("\n".join(
        f"{issue.rule_id} {issue.path}:{issue.line or ''} {issue.detail}" for issue in report.violations
    ))


def _attempt(
    tree: RepairWorktree, spec: AutofixJobSpec, options: RunOptions, runner: FixerRunner,
    scope: str, env: dict[str, str], locks: dict[str, str], attempt: AttemptReport, feedback: str,
    delivery: Path | None, skeleton: Path | None, replay, report: AutofixReport,
) -> dict:
    started = time.monotonic()
    validation_start = None
    stage = "fixer"

    def remaining() -> float:
        seconds = options.validation_timeout_sec - (time.monotonic() - validation_start)
        if seconds <= 0:
            raise subprocess.TimeoutExpired(stage, options.validation_timeout_sec)
        return seconds

    def check(*args: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        nonlocal stage
        stage = args[0]
        completed = run_command([sys.executable, "-P", "-m", *args], cwd=tree.path, timeout=remaining(),
                                env=env | (extra_env or {}))
        remaining()
        if completed.returncode and ("No module named " + stage in completed.stderr
                                     or "SandboxUnavailableError:" in completed.stdout
                                     or stage == "pytest" and completed.returncode in {3, 4, 5}):
            raise RuntimeError(safe_excerpt(completed.stderr or completed.stdout))
        return completed

    try:
        result = runner.run(build_prompt(spec, options, attempt.attempt, feedback),
                            cwd=tree.path, timeout=options.timeout_sec, scope=scope)
        attempt.fixer = replace(result, stdout=safe_excerpt(result.stdout), stderr=safe_excerpt(result.stderr))
        if result.cost_usd is not None:
            cost = Decimal(str(report.estimated_cost_usd or 0)) + Decimal(str(result.cost_usd))
            report.estimated_cost_usd = float(cost)
        if result.tokens is not None:
            report.total_tokens = (report.total_tokens or 0) + result.tokens

        validation_start = time.monotonic()
        if max(result.duration_sec, validation_start - started) >= options.timeout_sec:
            raise subprocess.TimeoutExpired("fixer", options.timeout_sec)
        stage = "anticheat"
        immutable = verify_immutable_hashes(locks, tree.path)
        if not immutable.passed:
            _violations(attempt, immutable, hard=True)
            return {}
        patch, scope_violations = tree.patch(spec.ast_anticheat_policy.protected_paths)
        if scope_violations:
            _violations(attempt, AntiCheatReport(False, scope_violations), hard=True)
            return {}
        if report.estimated_cost_usd is not None and report.estimated_cost_usd > options.max_cost_usd:
            attempt.status, attempt.feedback = "ABORTED_BUDGET", "Reported fixer cost exceeded the job limit"
            return {}
        remaining()

        patch_report = evaluate_patch_anticheat(patch, asdict(spec.ast_anticheat_policy))
        remaining()
        if not any(old != new for old, new in patch.values()):
            patch_report = AntiCheatReport(False, [Violation("EMPTY_PATCH", "", "No source changes")])
        attempt.anticheat_report = patch_report
        if not patch_report.passed:
            _violations(attempt, patch_report, hard=any(
                issue.rule_id in {"PROTECTED_PATH", "INVALID_PATH"} for issue in patch_report.violations
            ))
            return {}
        if result.returncode:
            attempt.status = "FIXER_FAILED"
            attempt.feedback = f"Fixer exited {result.returncode}\n{attempt.fixer.stderr or attempt.fixer.stdout}"
            return {}

        lint = check("ruff", "check", "src", "tests", "--no-cache")
        attempt.ruff_passed = lint.returncode == 0
        if not attempt.ruff_passed:
            attempt.status = "RUFF_FAILED"
            attempt.feedback = safe_excerpt(lint.stdout + "\n" + lint.stderr)
            return {}

        pytest = ("pytest", "-p", "no:cacheprovider", "--rootdir", str(tree.path))
        config = tree.path / "pyproject.toml"
        if config.is_file():
            pytest += ("-c", str(config))
        regression = check(*pytest, *options.pytest_args)
        attempt.pytest_summary = safe_excerpt(regression.stdout + "\n" + regression.stderr)
        if regression.returncode == 0 and skeleton is not None and delivery is not None:
            regression = check(*pytest, str(skeleton),
                               extra_env={"SCIGUARD_REPRO_ARTIFACT_DIR": str(delivery)})
            attempt.pytest_summary += "\nReproduction\n" + safe_excerpt(regression.stdout + "\n" + regression.stderr)
        if regression.returncode:
            attempt.status, attempt.feedback = "PYTEST_FAILED", attempt.pytest_summary
            return {}

        attempt.replay_status = "SKIPPED_NO_ARTIFACT" if spec.require_clean_room_replay else "SKIPPED"
        if delivery and (spec.require_clean_room_replay or options.check_replay):
            stage = "replay"
            try:
                replay(delivery, cwd=tree.path, env=env, timeout=remaining())
            except TimeoutError:
                raise
            except (TypeError, ValueError) as exc:
                if "SandboxUnavailableError:" in str(exc):
                    raise RuntimeError(str(exc)) from exc
                attempt.status, attempt.replay_status = "REPLAY_FAILED", "FAILED"
                attempt.feedback = safe_excerpt(exc)
                return {}
            attempt.replay_status = "PASSED"
        stage = "final_integrity"
        remaining()
        immutable = verify_immutable_hashes(locks, tree.path)
        current, violations = tree.patch(spec.ast_anticheat_policy.protected_paths, after_checks=True)
        if not immutable.passed or violations or current != patch:
            issues = immutable.violations + violations
            if current != patch:
                issues.append(Violation("PATCH_DRIFT", "", "Candidate changed during verification"))
            _violations(attempt, AntiCheatReport(False, issues), hard=True)
            return {}
        remaining()
        attempt.status = "PASSED"
        return patch
    except (subprocess.TimeoutExpired, TimeoutError):
        attempt.timeout_stage = stage
        attempt.status, attempt.feedback = "ABORTED_TIMEOUT", f"{stage} timed out"
        return {}
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        attempt.status, attempt.feedback = "FAILED_INFRASTRUCTURE", safe_excerpt(exc)
        raise
    finally:
        end = time.monotonic()
        attempt.duration_sec = round(end - started, 3)
        attempt.fixer_duration_sec = round((validation_start if validation_start is not None else end) - started, 3)
        if validation_start is not None:
            attempt.validation_duration_sec = round(end - validation_start, 3)


def run_autofix(
    repo: Path, spec: AutofixJobSpec, options: RunOptions, runner: FixerRunner, *,
    replay=replay_artifacts, cleanup=clean_containers,
) -> AutofixReport:
    repo = unlinked_path(repo)
    report = AutofixReport(spec.job_id)
    if spec.diagnostic or options.pytest_args:
        report.evaluation_scope = "diagnostic"
    report.selected_cases = [{"split": item.split, "eval_id": item.eval_id} for item in spec.failed_evaluations]
    started = time.monotonic()
    scope = uuid4().hex
    try:
        with TemporaryDirectory(prefix="sciguard_autofix_evidence_") as temp:
            delivery, skeleton = _snapshot_inputs(spec, options, Path(temp))
            with isolated_worktree(repo, spec.job_id) as tree:
                report.branch_name, report.base_commit = tree.branch, tree.base
                locks, verification = lock_protected(tree.path, repo, spec)
                if not verification.passed:
                    report.status, report.anticheat_report = "ABORTED_ANTICHEAT", verification
                    return report
                env = gate_environment(tree.path, scope)
                patch = {}
                feedback = ""
                try:
                    for index in range(1, min(spec.max_attempts, options.max_attempts) + 1):
                        attempt = AttemptReport(index)
                        report.attempts.append(attempt)
                        report.attempts_used = index
                        patch = _attempt(tree, spec, options, runner, scope, env, locks, attempt, feedback,
                                         delivery, skeleton, replay, report)
                        report.anticheat_report = attempt.anticheat_report
                        report.ruff_passed = attempt.ruff_passed
                        report.pytest_summary = attempt.pytest_summary
                        report.replay_status = attempt.replay_status
                        if attempt.status.startswith("ABORTED_"):
                            report.status = attempt.status
                            break
                        if patch:
                            break
                        if (report.estimated_cost_usd is not None
                                and report.estimated_cost_usd >= options.max_cost_usd
                                and index < min(spec.max_attempts, options.max_attempts)):
                            attempt.status, report.status = "ABORTED_BUDGET", "ABORTED_BUDGET"
                            attempt.feedback += "\nReported fixer cost reached the job limit before retry"
                            break
                        feedback = f"{attempt.status}\n{attempt.feedback}"
                finally:
                    cleanup(repo, scope, env)
                if patch:
                    report.fix_commit, report.diff_stat = tree.commit(spec.job_id, patch)
                    tree.accepted = True
                    tree.kept = options.keep_worktree
                    report.kept_worktree = str(tree.path) if tree.kept else None
                    report.status = READY
    except (OSError, RuntimeError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        if not report.status.startswith("ABORTED_"):
            report.status = "FAILED_INFRASTRUCTURE"
        report.error = safe_excerpt(exc)
    except KeyboardInterrupt:
        report.status = "ABORTED_INTERRUPTED"
    finally:
        report.total_duration_sec = round(time.monotonic() - started, 3)
    return report


def report_directory(repo: Path, output: Path | None, job_id: str) -> Path:
    staging = repo / "benchmarks" / "staging"
    directory = unlinked_path(output if output is not None else staging / "autofix_runs" / job_id)
    if directory.is_relative_to(repo) and not directory.is_relative_to(staging):
        raise ValueError("Autofix output inside the repository must be under benchmarks/staging")
    if any((directory / name).exists() or (directory / name).is_symlink()
           for name in ("autofix_report.json", "autofix_summary.md")):
        raise FileExistsError("Autofix reports already exist in the output directory")
    return directory


def write_report(report: AutofixReport, directory: Path) -> str:
    summary = [
        f"## Autofix `{report.job_id}`",
        "",
        f"**{report.status}** · {report.attempts_used} attempt(s) · {report.total_duration_sec:.2f}s",
    ]
    if report.error:
        summary.extend(("", report.error))
    if report.evaluation_scope == "diagnostic":
        summary.extend(("", "Diagnostic scope · ineligible for promotion"))
    if report.attempts:
        summary.extend(("", *[f"- Attempt {step.attempt} · {step.status} · {step.timeout_stage or 'fixer / validation'} "
                               f"· {step.fixer_duration_sec}s / {step.validation_duration_sec}s"
                               for step in report.attempts]))
    if report.status == READY:
        summary.extend((
            "", f"Fix commit `{report.fix_commit}`", "", "```sh",
            f"git diff main..{report.branch_name}", f"git merge --no-ff {report.branch_name}", "```",
        ))
    text = "\n".join(summary) + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    for name, contents in (
        ("autofix_report.json", json.dumps(asdict(report), ensure_ascii=False, indent=2) + "\n"),
        ("autofix_summary.md", text),
    ):
        with (directory / name).open("x", encoding="utf-8") as output:
            output.write(contents)
    return text
