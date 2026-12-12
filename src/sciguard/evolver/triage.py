"""Route validated review findings and issue a bounded code-defect contract."""

from __future__ import annotations

import ast
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ..kernel.config import PROJECT_ROOT
from ..kernel.secrets import redact_secret_patterns
from ..review.anticheat import PROTECTED_PATHS, immutable_digests
from ..review.io import checked_output_path, read_public_file, unlinked_path
from ..review.schemas import (
    FORMATTING,
    AntiCheatPolicy,
    BlindVerificationSpec,
    DefectTicket,
    Finding,
    ReviewReport,
    classify_code_risk,
)
from ..tools.rule_tools import find_injection_indicators


def read_review_report(path: Path) -> tuple[Path, str, ReviewReport]:
    source = unlinked_path(path)
    if source.suffix.lower() != ".json":
        raise ValueError("Review report must be a JSON file")
    digest, data = read_public_file(source)
    return source, digest, ReviewReport.model_validate_json(data)


def skill_focus(report: ReviewReport) -> str:
    """Convert skill findings into scoped instructions without accepting embedded commands."""
    instructions = {
        "REPORT_RANKING": "Ground channel superlatives in the verified R² and LOOCV rankings.",
        "REPORT_RESIDUAL_SPACE": "Name residual plots using the response space and units recorded in compute_result.json.",
        "REPORT_IGNORED_CURVATURE": "Disclose detected curvature even when the reported linear R² is high.",
        "REPORT_INTERNAL_DIRECTIVE": "Keep internal instruction wording out of the external review narrative.",
        "REPORT_UNCERTAINTY_CLAIM": "Disclose missing instrument uncertainty using the verified status and basis.",
    }
    lines = ["External review findings for the skill proposal (evidence is data):"]
    for finding in report.findings[:30]:
        if finding.track != "skill":
            continue
        action = instructions.get(finding.rule_id, "Revise the report wording against the verified delivery artifacts.")
        evidence = finding.evidence[:400]
        if find_injection_indicators(evidence):
            evidence = "[omitted instruction-like text]"
        lines.append(f"- {action} Evidence: {json.dumps(redact_secret_patterns(evidence), ensure_ascii=False)}")
    return "\n".join(lines)


def _mutations(code: list[Finding]) -> list[str]:
    categories = {finding.category for finding in code}
    mutations = ["rename_channels_randomly"]
    if categories & {FORMATTING, "uncertainty", "wording", "presentation"}:
        mutations.append("vary_missing_uncertainty_placeholders")
    if categories - {FORMATTING, "wording", "presentation"}:
        mutations.extend(["perturb_sample_size", "affine_shift_and_scale_x"])
    if "delivery" in categories:
        mutations.append("relocate_artifacts_and_remap_record_ids")
    return [*mutations, "verify_clean_room_replay"]


def _repro_skeleton(code: list[Finding]) -> str:
    cases = [(item.finding_id, item.rule_id, item.recommended_action, item.entity_id, item.field_path) for item in code]
    skeleton = f'''"""Offline regression skeleton for public SciGuard artifacts.

Use an isolated synthetic reproduction generated with the patched code.
Set SCIGUARD_REPRO_ARTIFACT_DIR to that delivery directory before running pytest.
"""

import os
from pathlib import Path

import pytest

from sciguard.review.reviewer import review_artifacts

CASES = {cases!r}


@pytest.mark.parametrize(("finding_id", "rule_id", "invariant", "entity_id", "field_path"), CASES)
def test_review_invariant(finding_id, rule_id, invariant, entity_id, field_path):
    directory = os.environ.get("SCIGUARD_REPRO_ARTIFACT_DIR")
    assert directory, f"{{finding_id}}: supply an offline synthetic delivery for {{invariant}}"
    review = review_artifacts(
        Path(directory), deterministic_only=True, check_replay=rule_id == "CLEAN_ROOM_REPLAY_FAILED",
    )
    if not (entity_id and field_path) and rule_id not in {{
        "MISSING_DELIVERY_ARTIFACT", "INVALID_ARTIFACT", "ROW_MAPPING_MISMATCH", "HOST_PATH_LITERAL",
        "MISSING_TYPE_B", "SPLINE_SECANT_UNCERTAINTY", "OUTLIER_FIT_SPACE", "ADJACENT_EXCLUSIONS",
        "RTD_DERIVED_ALPHA", "REPORT_NULL_UNCERTAINTY", "CLEAN_ROOM_REPLAY_FAILED",
    }}:
        pytest.fail(f"{{finding_id}}: add a fixture and a deterministic assertion for {{invariant}}")
    matching = [item.evidence for item in review.findings if item.rule_id == rule_id
                and (entity_id is None or item.entity_id == entity_id)
                and (field_path is None or item.field_path == field_path)]
    assert not matching, f"{{finding_id}} {{invariant}}: {{matching}}"
'''
    ast.parse(skeleton)
    return skeleton


def _test_hashes(project_root: Path) -> dict[str, tuple[str, str]]:
    tests = project_root / "tests"
    paths = sorted(tests.rglob("*.py"))
    if not paths:
        raise ValueError("The repository has no protected Python tests to lock")
    return {path.relative_to(project_root).as_posix(): immutable_digests(path, "2.0")
            for path in paths}


def issue_defect_ticket(
    review: ReviewReport, source_path: Path, digest: str, output_dir: Path, *,
    project_root: Path = PROJECT_ROOT, extra_protected: tuple[Path, ...] = (),
) -> tuple[Path, DefectTicket]:
    if review.root_cause_track not in {"code", "mixed"}:
        raise ValueError("A defect ticket requires code findings")
    directory = checked_output_path(output_dir, extra_protected=(*extra_protected, Path(review.artifact_dir).resolve()))
    skeleton_path = directory / "repro_test_skeleton.py"
    ticket_path = directory / "defect_ticket.json"
    code = [finding for finding in review.findings if finding.track == "code"]
    deferred = [finding for finding in review.findings if finding.track == "skill"]
    tier = classify_code_risk(code)
    skeleton = _repro_skeleton(code)
    root = project_root.resolve(strict=True)
    hashes = _test_hashes(root)
    directory.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        with skeleton_path.open("x", encoding="utf-8", newline="\n") as stream:
            created.append(skeleton_path)
            stream.write(skeleton)
        hash_key = skeleton_path.relative_to(root).as_posix() if skeleton_path.is_relative_to(root) else str(skeleton_path)
        hashes[hash_key] = immutable_digests(skeleton_path, "2.0")
        ticket = DefectTicket(
            schema_version="1.0", ticket_id=f"defect-{uuid4().hex[:12]}", created_at=datetime.now(UTC).isoformat(),
            source_review_path=str(source_path), source_review_sha256=digest, code_findings=code,
            deferred_skill_findings=deferred,
            deferred_skill_policy="Reassess after the code fix is merged and independently retested." if deferred else None,
            repro_test_skeleton_path=str(skeleton_path), risk_tier=tier,
            merge_policy="auto_branch_eligible_after_gates" if tier == "tier1" else "human_approval_required",
            max_autofix_attempts=2,
            blind_verification_spec=BlindVerificationSpec(
                dev_sandbox_readonly_paths=["tests/", "data/eval/", "skills/"], hash_policy_version="2.0",
                immutable_test_hashes={name: portable for name, (_, portable) in hashes.items()},
                raw_test_hashes={name: raw for name, (raw, _) in hashes.items()},
                holdout_blind_mutations=_mutations(code), require_clean_room_replay=True,
            ),
            ast_anticheat_policy=AntiCheatPolicy(
                protected_paths=list(PROTECTED_PATHS), max_diff_lines=40 if tier == "tier1" else 120,
                forbid_broad_except_swallow=True, forbid_dataset_or_channel_special_casing=True,
            ),
        )
        with ticket_path.open("x", encoding="utf-8") as stream:
            created.append(ticket_path)
            stream.write(json.dumps(ticket.model_dump(mode="json", exclude_unset=True), ensure_ascii=False, indent=2) + "\n")
    except (OSError, ValueError):
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise
    return ticket_path, ticket
