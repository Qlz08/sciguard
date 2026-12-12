"""Command-line entry point for isolated code repair."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from ..autofix.intake import read_defect_ticket, read_gatekeeper_report, safe_excerpt
from ..autofix.orchestrator import READY, preview, report_directory, run_autofix, write_report
from ..autofix.runner import FixerRunner, HeadlessCodexRunner
from ..autofix.schemas import RunOptions
from ..kernel.config import PROJECT_ROOT
from ..kernel.schemas import SciGuardError


def add_autofix_arguments(parser: argparse.ArgumentParser) -> None:
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--ticket", type=Path, help="Standard defect ticket JSON")
    inputs.add_argument("--gatekeeper-report", type=Path, help="Gatekeeper evaluation report JSON")
    parser.add_argument("--output-dir", type=Path, help="Directory for the JSON report and Markdown summary")
    parser.add_argument("--max-attempts", type=int, choices=(1, 2), default=2, help="Repair attempts (default: 2)")
    parser.add_argument("--timeout-sec", "--codex-timeout-sec", type=int, default=300,
                        help="Fixer time limit per attempt in seconds (default: 300)")
    parser.add_argument("--validation-timeout-sec", "--gate-timeout-sec", type=int, default=900,
                        help="Separate time limit for verification per attempt (default: 900)")
    parser.add_argument("--eval-id", action="append", default=[], help="Select a failed case, repeat for a subset")
    parser.add_argument("--split", choices=["dev", "holdout"], help="Restrict failed cases to one split")
    parser.add_argument("--max-cost-usd", type=float, default=0.50, help="Reported cost limit in USD (default: 0.50)")
    parser.add_argument("--check-replay", action="store_true", help="Verify the supplied artifact directory in Docker")
    parser.add_argument("--artifact-dir", type=Path, help="Public delivery artifacts for verification")
    parser.add_argument("--codex-bin", default="codex", help="Path to the native Codex CLI")
    parser.add_argument("--codex-extra-args", action="append", default=[], metavar="ARG",
                        help="Additional Codex exec argument, repeat as --codex-extra-args=ARG")
    parser.add_argument("--pytest-args", action="append", default=[], metavar="ARGS",
                        help="Additional pytest arguments, e.g. --pytest-args='-k review'")
    parser.add_argument("--keep-worktree", action="store_true", help="Keep the checkout after successful verification")
    parser.add_argument("--dry-run", action="store_true", help="Show the job and prompt without starting any subprocess")


def run_autofix_cli(args: argparse.Namespace, *, repo: Path | None = None, runner: FixerRunner | None = None) -> int:
    root = (repo or PROJECT_ROOT).resolve()
    try:
        options = RunOptions(
            max_attempts=args.max_attempts, timeout_sec=args.timeout_sec, max_cost_usd=args.max_cost_usd,
            keep_worktree=args.keep_worktree, pytest_args=tuple(arg for group in args.pytest_args
                                                              for arg in shlex.split(group)),
            check_replay=args.check_replay, artifact_dir=args.artifact_dir,
            validation_timeout_sec=args.validation_timeout_sec,
        )
        if args.ticket and (args.eval_id or args.split):
            raise ValueError("Case selection requires --gatekeeper-report")
        spec = read_defect_ticket(args.ticket) if args.ticket else read_gatekeeper_report(
            args.gatekeeper_report, root, eval_ids=args.eval_id, split_filter=args.split,
        )
        if spec is None:
            print("NO_ACTION_NEEDED")
            return 0
        if args.dry_run:
            print(json.dumps(preview(root, spec, options), ensure_ascii=False, indent=2))
            return 0
        directory = report_directory(root, args.output_dir, spec.job_id)
        executor = runner if runner is not None else HeadlessCodexRunner(args.codex_bin, tuple(args.codex_extra_args))
        report = run_autofix(root, spec, options, executor)
        print(write_report(report, directory))
        return 0 if report.status == READY else 1
    except (OSError, SciGuardError, TypeError, ValueError, RecursionError) as exc:
        print(f"Autofix failed: {safe_excerpt(exc)}", file=sys.stderr)
        return 1
