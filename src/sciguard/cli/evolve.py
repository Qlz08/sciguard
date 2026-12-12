"""Command-line entry points for proposing, evaluating and monitoring skill versions."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from sciguard.evolver import (
    EvolutionGatekeeper,
    EvolutionMonitor,
    EvolutionProposer,
    PromotionPolicyConfig,
    freeze_promotion_policy,
    replay_task_logs_to_observation_window,
)
from sciguard.evolver.triage import classify_code_risk, issue_defect_ticket, read_review_report, skill_focus
from sciguard.kernel.config import (
    EVAL_DIR,
    LOGS_DIR,
    OUTPUTS_DIR,
    SKILLS_DIR,
    load_env,
    resolve_safe_task_child,
    validate_task_id,
)
from sciguard.kernel.schemas import SciGuardError
from sciguard.kernel.secrets import redact_secret_patterns


def add_evolve_arguments(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="evolve_action", required=True)
    propose = actions.add_parser("propose", help="Summarize feedback and propose a new skill version")
    propose.add_argument("--base-version")
    propose.add_argument("--candidate-version")
    propose.add_argument("--log", action="append", type=Path, metavar="TASK_LOG")
    propose.add_argument("--focus", default="")
    propose.add_argument("--review-report", type=Path, help="Route a completed adversarial review before proposing a skill")
    propose.add_argument("--defect-output-dir", type=Path, help="Directory for a code defect ticket and its reproduction")
    propose.add_argument("--dry-run", action="store_true", help="Inspect feedback and paths without writing a proposal")

    gate = actions.add_parser("gate", help="Evaluate a candidate against a frozen promotion policy")
    gate.add_argument("--base-version")
    gate.add_argument("--candidate-version")
    gate.add_argument("--dev-set", type=Path, default=EVAL_DIR / "dev_set.json")
    gate.add_argument("--holdout-set", type=Path, default=EVAL_DIR / "holdout_set.json")
    gate.add_argument("--freeze-only", action="store_true", help="Freeze policy thresholds without evaluating")
    gate.add_argument("--eval-id", action="append", default=[], help="Run only selected IDs as diagnostics")
    gate.add_argument("--split", choices=("dev", "holdout"), help="Run a single split as diagnostics")

    monitor = actions.add_parser("monitor", help="Evaluate version-scoped logs and roll back on degradation")
    monitor.add_argument("--target-version", required=True)
    monitor.add_argument("--log", action="append", type=Path, metavar="TASK_LOG")
    monitor.add_argument("--log-dir", type=Path, default=LOGS_DIR, help="Directory to scan when --log is omitted")
    monitor.add_argument("--dry-run", action="store_true", help="Report the verdict without recording or applying it")


def _active_version(path: Path) -> str:
    return json.loads(path.read_text(encoding="utf-8"))["active_version"] if path.exists() else "v1.0"


def _propose(args: argparse.Namespace) -> int:
    triage_metadata = {}
    focus = args.focus
    if args.review_report is not None:
        source, digest, review = read_review_report(args.review_report)
        triage_metadata = {"triage_track": review.root_cause_track, "source_review_sha256": digest}
        if review.root_cause_track == "none":
            print(json.dumps({"status": "NO_ACTION_NEEDED", **triage_metadata}, indent=2))
            return 0
        if review.root_cause_track in {"code", "mixed"}:
            status = {"status": "BLOCKED_FOR_CODE_DEFECT", **triage_metadata}
            if args.dry_run:
                status["risk_tier"] = classify_code_risk([item for item in review.findings if item.track == "code"])
            else:
                directory = args.defect_output_dir or OUTPUTS_DIR / "evolver" / "defects" / digest[:20]
                ticket_path, ticket = issue_defect_ticket(
                    review, source, digest, directory, extra_protected=(SKILLS_DIR.resolve(), EVAL_DIR.resolve()),
                )
                status.update(defect_ticket_path=str(ticket_path), risk_tier=ticket.risk_tier,
                              repro_test_skeleton_path=ticket.repro_test_skeleton_path)
            print(json.dumps(status, indent=2))
            return 0
        focus = "\n\n".join(value for value in (focus, skill_focus(review)) if value)
        load_env()
    if args.candidate_version is None:
        raise ValueError("--candidate-version is required to propose a skill")
    proposer = EvolutionProposer(skills_dir=SKILLS_DIR, logs_dir=LOGS_DIR, outputs_dir=OUTPUTS_DIR)
    base_version = args.base_version or _active_version(proposer.assert_safe_read_path(SKILLS_DIR / "active_version.json"))
    base, candidate, manifest = proposer.check_proposal_paths(base_version, args.candidate_version)
    feedback = proposer.summarize_feedback_logs(log_paths=args.log)
    if args.dry_run:
        print(json.dumps({
            "base_dir": str(base), "candidate_dir": str(candidate), "manifest_path": str(manifest),
            "focus": redact_secret_patterns(focus), "feedback": feedback, **triage_metadata,
        }, ensure_ascii=False, indent=2))
    else:
        review_kwargs = {"source_review_sha256": triage_metadata["source_review_sha256"]} if triage_metadata else {}
        proposal = proposer.propose_candidate(
            base_version, args.candidate_version, focus, custom_feedback=feedback, **review_kwargs,
        )
        print(json.dumps({
            "candidate_version": proposal.candidate_version, "manifest_path": str(manifest),
            "modified_files": [diff.filename for diff in proposal.diffs], **triage_metadata,
        }, ensure_ascii=False, indent=2))
    return 0


def _frozen_policy() -> tuple[PromotionPolicyConfig, Path, str]:
    out = OUTPUTS_DIR / "evolver"
    policy_file = resolve_safe_task_child(out, "frozen_promotion_policy.json")
    if policy_file.exists():
        payload = json.loads(policy_file.read_text(encoding="utf-8"))
        saved_sha = payload.pop("policy_sha256")
        policy = PromotionPolicyConfig.model_validate(payload)
        if hashlib.sha256(policy.model_dump_json(indent=2).encode("utf-8")).hexdigest() != saved_sha:
            raise ValueError("Frozen promotion policy SHA-256 mismatch")
        return policy, policy_file, saved_sha
    policy = PromotionPolicyConfig()
    path, sha = freeze_promotion_policy(policy, out)
    return policy, path, sha


def _gate(args: argparse.Namespace) -> int:
    if args.eval_id or args.split:
        if args.freeze_only or not args.candidate_version:
            raise ValueError("Diagnostics require --candidate-version and cannot freeze policy")
        candidate = validate_task_id(args.candidate_version)
        if not resolve_safe_task_child(SKILLS_DIR, candidate, kind="skill version").is_dir():
            raise ValueError(f"Skill version {candidate!r} does not exist")
        gate = EvolutionGatekeeper(skills_dir=SKILLS_DIR, logs_dir=LOGS_DIR, outputs_dir=OUTPUTS_DIR)
        splits = {"dev": args.dev_set, "holdout": args.holdout_set}
        if args.split:
            splits = {args.split: splits[args.split]}
        diagnostic = gate.diagnose(candidate, splits, args.eval_id)
        print(json.dumps(diagnostic, indent=2))
        return 0 if diagnostic["decision"] == "DIAGNOSTIC_PASSED" else 1
    if not args.freeze_only:
        if not args.candidate_version:
            raise ValueError("--candidate-version is required when evaluating a candidate")
        candidate = validate_task_id(args.candidate_version)
        active = _active_version(SKILLS_DIR / "active_version.json")
        base = validate_task_id(args.base_version or active)
        if candidate.casefold() in {base.casefold(), active.casefold(), "v1.0"}:
            raise ValueError("Candidate must be distinct from the base and active skill versions")
        for version in (base, candidate):
            if not resolve_safe_task_child(SKILLS_DIR, version, kind="skill version").is_dir():
                raise ValueError(f"Skill version {version!r} does not exist")
        if args.dev_set.resolve(strict=True) == args.holdout_set.resolve(strict=True):
            raise ValueError("Development and holdout datasets must use separate split files")
    policy, path, sha = _frozen_policy()
    if args.freeze_only:
        print(json.dumps({"policy_path": str(path), "policy_sha256": sha}, indent=2))
        return 0
    gate = EvolutionGatekeeper(skills_dir=SKILLS_DIR, logs_dir=LOGS_DIR, outputs_dir=OUTPUTS_DIR)
    base_dev = gate.evaluate_split(base, "dev", args.dev_set)
    base_holdout = gate.evaluate_split(base, "holdout", args.holdout_set)
    if _active_version(SKILLS_DIR / "active_version.json") != active:
        raise ValueError("Active skill version changed during baseline evaluation")
    result = gate.evaluate_and_gate(
        candidate, thresholds=policy, policy_sha256=sha,
        baseline_dev_rate=base_dev.pass_rate, baseline_holdout_rate=base_holdout.pass_rate,
        dev_set=args.dev_set, holdout_set=args.holdout_set,
    )
    print(json.dumps({"decision": result.decision, "policy_sha256": sha, "reasons": result.reasons}, indent=2))
    return 0 if result.decision == "PROMOTED" else 1


def _monitor(args: argparse.Namespace) -> int:
    paths = args.log or sorted(args.log_dir.glob("task_*.jsonl"))
    if any(path.suffix.casefold() != ".jsonl" for path in paths):
        raise ValueError("Monitor logs must be JSONL files")
    monitor = EvolutionMonitor(skills_dir=SKILLS_DIR, logs_dir=LOGS_DIR, outputs_dir=OUTPUTS_DIR)
    result = replay_task_logs_to_observation_window(
        paths, monitor, outputs_dir=OUTPUTS_DIR, target_version=args.target_version, dry_run=args.dry_run,
    )
    print(result["verdict"].model_dump_json(indent=2))
    return 0


def run_evolve(args: argparse.Namespace) -> int:
    try:
        if args.evolve_action != "propose" or args.review_report is None:
            load_env()
        return {"propose": _propose, "gate": _gate, "monitor": _monitor}[args.evolve_action](args)
    except (OSError, ValueError, TypeError, KeyError, SciGuardError) as exc:
        print(redact_secret_patterns(f"Evolve {args.evolve_action} failed: {exc}"), file=sys.stderr)
        return 1
