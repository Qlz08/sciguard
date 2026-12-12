"""Command-line entry point for read-only external review."""

import argparse
import json
import sys
from pathlib import Path

from ..kernel.secrets import redact_secret_patterns
from ..review.reviewer import ReviewClient, review_artifacts, write_review_report


def add_review_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("artifact_dir", type=Path, help="Directory of public delivery artifacts")
    parser.add_argument("--output", type=Path, help="New JSON report path (default: ARTIFACT_DIR/review_report.json)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--deterministic-only", action="store_true", help="Skip any injected supplemental reviewer")
    mode.add_argument("--scientific-review", action="store_true",
                      help="Send a redacted report excerpt and physical summary to the configured REVIEW_LLM endpoint")
    parser.add_argument("--check-replay", action="store_true", help="Replay an allowlisted snapshot in local Docker")


def run_review(args: argparse.Namespace, *, client: ReviewClient | None = None) -> int:
    try:
        if getattr(args, "scientific_review", False) and client is None:
            from ..review.scientific import ScientificReviewer

            client = ScientificReviewer.from_env()
        report = review_artifacts(
            args.artifact_dir, deterministic_only=args.deterministic_only, check_replay=args.check_replay, client=client,
        )
        path = write_review_report(report, args.output)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        print(redact_secret_patterns(f"Review failed: {exc}"), file=sys.stderr)
        return 1
    print(json.dumps({
        "verdict": report.verdict, "root_cause_track": report.root_cause_track, "review_report": str(path),
        **({"narrative_warning": report.narrative_warning} if report.narrative_warning else {}),
    }, ensure_ascii=False, indent=2))
    if getattr(args, "scientific_review", False) and report.reviewer_mode != "hybrid":
        print("Scientific review unavailable. Only deterministic findings were recorded.", file=sys.stderr)
        return 1
    return int(any(finding.category == "typed_report" and finding.severity == "critical"
                   for finding in report.findings))
