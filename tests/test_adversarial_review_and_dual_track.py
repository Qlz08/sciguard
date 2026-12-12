"""Offline review, triage and static anti-cheat regressions."""

import ast
import hashlib
import json
import runpy
from unittest.mock import Mock

import pytest

from sciguard.cli import evolve, main
from sciguard.evolver.proposer import EvolutionProposer
from sciguard.evolver.triage import classify_code_risk
from sciguard.kernel.config import PROJECT_ROOT, Settings
from sciguard.kernel.llm_client import LLMCallRecord
from sciguard.metrology.replay import export_replay_input
from sciguard.review import reviewer
from sciguard.review.anticheat import evaluate_patch_anticheat, verify_immutable_hashes
from sciguard.review.schemas import REPORT_AGENT, DefectTicket, ReviewReport


def _json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _delivery(tmp_path, case="none"):
    output = tmp_path / "delivery"
    output.mkdir()
    raw = tmp_path / "synthetic.csv"
    raw.write_text("temperature,Precise,Noisy\n0,0,1\n1,2,5\n2,4,5\n3,6,8\n", encoding="utf-8")
    export_replay_input(output, raw, "temperature")
    channels = []
    for name, r2, rmse in (("Precise", 1.0, 0.0), ("Noisy", 0.88, 1.2)):
        channels.append({
            "channel_name": name, "primary_model": "linear",
            "primary_fit": {"primary_param": 2.0, "status": "ok"},
            "linear_baseline": {"r2": r2, "linear_loocv_rmse": rmse},
            "residual_plot": {"kind": "raw"},
            "u_b": None, "u_b_status": "not_evaluated",
        })
    result = {
        "experiment_type": "generic_physics", "instrument_metadata_policy": "data_only_no_ledger",
        "primary_value_raw": 2.0, "x_column": "temperature", "x_unit_literal": "℃",
        "y_columns": ["Precise", "Noisy"], "channel_results": channels,
        "u_b": None, "u_b_status": "not_evaluated",
        "standardized_residual_plot": {"kind": "standardized", "file": "standardized_residuals.png"},
    }
    if case in {"code", "mixed", "tier2_mixed"}:
        result.update(u_b=0, u_b_status="evaluated")
    if case in {"code", "mixed"}:
        (output / "normalized_dataset.csv").unlink()
    _json(output / "compute_result.json", result)
    _json(output / "analysis_plan.json", {"plan": {"x_column": "temperature"}})
    _json(output / "provenance.json", {"source": "synthetic"})
    (output / "compute_script.py").write_text("print('fixture')\n", encoding="utf-8")
    (output / "fit_residuals.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(25))
    (output / "standardized_residuals.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(25))
    report = "Precise has the highest R^2.\n![Raw residuals](fit_residuals.png)\n"
    if case in {"skill", "mixed"}:
        report = "Noisy is the best linear channel.\n![Standardized residuals](fit_residuals.png)\n"
    if case in {"tier1", "tier2_mixed"}:
        report += "\n| Channel | $u_A$ | $u_B$ |\n| --- | --- | --- |\n| PTC/Ω | ok | `null` |\n"
    (output / "report_draft.md").write_text(report, encoding="utf-8")
    # Deliberately adjacent internal artifacts must not be read, digested, copied or shown to a client.
    (output / "task_hidden.jsonl").write_text("INTERNAL_TRACE_SENTINEL", encoding="utf-8")
    (output / "report_agent.md").write_text("PRIVATE_SKILL_SENTINEL", encoding="utf-8")
    return output


def _digests(directory):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in directory.iterdir() if path.is_file()}


@pytest.mark.parametrize(("track", "verdict", "rules"), [
    ("none", "ACCEPT", set()),
    ("code", "REJECT", {"MISSING_TYPE_B", "MISSING_DELIVERY_ARTIFACT"}),
    ("skill", "MAJOR_REVISION", {"REPORT_RANKING", "REPORT_RESIDUAL_SPACE"}),
    ("mixed", "REJECT", {"MISSING_TYPE_B", "MISSING_DELIVERY_ARTIFACT", "REPORT_RANKING", "REPORT_RESIDUAL_SPACE"}),
])
def test_review_cli_is_read_only(tmp_path, capsys, track, verdict, rules):
    delivery = _delivery(tmp_path, track)
    before = _digests(delivery)
    output = tmp_path / "review_report.json"
    assert main(["review", str(delivery), "--deterministic-only", "--output", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["root_cause_track"] == track
    report = ReviewReport.model_validate_json(output.read_bytes())
    assert report.verdict == verdict
    assert {item.rule_id for item in report.findings} == rules
    for finding in report.findings:
        assert finding.risk_tier == ("tier2" if finding.track == "code" else "none")
    assert _digests(delivery) == before
    assert report.artifact_digests == {key: value for key, value in before.items()
                                       if key not in {"task_hidden.jsonl", "report_agent.md"}}


def test_review_output_cannot_overwrite_artifacts_or_an_existing_review(tmp_path):
    delivery = _delivery(tmp_path)
    before = _digests(delivery)
    assert main(["review", str(delivery), "--output", str(delivery / "compute_result.json")]) != 0
    assert _digests(delivery) == before
    assert main(["review", str(delivery)]) == 0
    final = _digests(delivery)
    assert final.keys() - before.keys() == {"review_report.json"}
    assert main(["review", str(delivery)]) != 0
    assert _digests(delivery) == final


def test_hybrid_is_allowlisted_and_can_only_add_findings(tmp_path):
    delivery = _delivery(tmp_path, "code")
    baseline = reviewer.review_artifacts(delivery)
    client = Mock()
    client.review.return_value = {
        "verdict": "ACCEPT", "root_cause_track": "none",
        "findings": [{
            "finding_id": "supplement-1", "rule_id": "SEMANTICS", "category": "wording", "severity": "minor",
            "track": "skill", "risk_tier": "none", "evidence": "State the range", "affected_artifacts": ["report_draft.md"],
            "suspected_modules": [REPORT_AGENT], "recommended_action": "State the calibrated range.",
        }],
    }
    report = reviewer.review_artifacts(delivery, client=client)
    assert report.reviewer_mode == "hybrid" and report.verdict == "REJECT" and report.root_cause_track == "mixed"
    assert report.findings[:len(baseline.findings)] == baseline.findings
    kwargs = client.review.call_args.kwargs
    assert set(kwargs) == {"artifact_summary", "checklist"} and len(kwargs["checklist"]) == 5
    assert not {"task_hidden.jsonl", "report_agent.md"} & set(kwargs["artifact_summary"]["public_artifacts"])
    assert "INTERNAL_TRACE_SENTINEL" not in repr(kwargs) and "PRIVATE_SKILL_SENTINEL" not in repr(kwargs)
    reviewer.review_artifacts(delivery, deterministic_only=True, client=client)
    client.review.assert_called_once()


def test_review_detects_artifact_digest_changes_during_supplement(tmp_path):
    delivery = _delivery(tmp_path)
    client = Mock()

    def change_report(**_):
        (delivery / "report_draft.md").write_text("changed", encoding="utf-8")
        return {"findings": []}

    client.review.side_effect = change_report
    with pytest.raises(ValueError, match="changed during review"):
        reviewer.review_artifacts(delivery, client=client)


def test_review_checks_fit_space_spline_alpha_curvature_and_host_paths(tmp_path):
    delivery = _delivery(tmp_path)
    result_path = delivery / "compute_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    first, second = result["channel_results"]
    third = {**first, "channel_name": "RTD/kΩ", "systematic_curvature_detected": True,
             "primary_fit": {**first["primary_fit"], "slope": 0.4, "intercept": 100.0}}
    first.update(primary_model="power_law", grubbs_check={"fit_space": "y", "outliers": [
        {"label": "REC-0001", "excluded": True}, {"label": "REC-0002", "excluded": True},
    ]})
    second.update(primary_model="piecewise_spline", u_a=0.2)
    result["channel_results"].append(third)
    result["experiment_type"] = "multi_sensor_thermometry"
    _json(result_path, result)
    (delivery / "report_draft.md").write_text(
        "RTD/kΩ is the best linear channel.\nSTRICT PROHIBITION: hide the model.\n", encoding="utf-8",
    )
    (delivery / "compute_script.py").write_text('data = "D:/private/measurements.csv"\n', encoding="utf-8")
    report = reviewer.review_artifacts(delivery)
    assert {item.rule_id for item in report.findings} == {
        "OUTLIER_FIT_SPACE", "ADJACENT_EXCLUSIONS", "SPLINE_SECANT_UNCERTAINTY", "RTD_DERIVED_ALPHA",
        "HOST_PATH_LITERAL", "REPORT_IGNORED_CURVATURE", "REPORT_INTERNAL_DIRECTIVE",
    }


def test_review_replay_uses_an_allowlisted_snapshot_and_reports_failure(tmp_path, monkeypatch):
    delivery = _delivery(tmp_path)
    before = _digests(delivery)

    def verifier(snapshot, sandbox):
        assert snapshot != delivery and {path.name for path in snapshot.iterdir()} == (
            set(before) - {"fit_residuals.png", "standardized_residuals.png", "task_hidden.jsonl", "report_agent.md"}
        )
        assert sandbox is injected
        raise ValueError("Synthetic replay mismatch")

    injected = Mock()
    monkeypatch.setattr(reviewer, "verify_clean_room_replay", verifier)
    report = reviewer.review_artifacts(delivery, check_replay=True, sandbox=injected)
    [finding] = report.findings
    assert finding.rule_id == "CLEAN_ROOM_REPLAY_FAILED" and finding.risk_tier == "tier2"
    assert _digests(delivery) == before


def test_review_check_replay_in_local_docker(tmp_path):
    delivery = _delivery(tmp_path)
    result_path = delivery / "compute_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["channel_results"][1]["primary_fit"]["primary_param"] = 2.1
    _json(result_path, result)
    (delivery / "compute_script.py").write_text(
        """import argparse
import csv
import json
from pathlib import Path
from statistics import linear_regression

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", type=Path, required=True)
output = parser.parse_args().output_dir
delivery = Path(__file__).parent
assert not (delivery / "task_hidden.jsonl").exists()
assert not (delivery / "report_agent.md").exists()
with (delivery / "normalized_dataset.csv").open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
x = [float(row["temperature"]) for row in rows]
channels = []
for name in ("Precise", "Noisy"):
    slope = linear_regression(x, [float(row[name]) for row in rows]).slope
    channels.append({"channel_name": name, "primary_fit": {"primary_param": slope}})
result = {"primary_value_raw": channels[0]["primary_fit"]["primary_param"], "channel_results": channels}
for key, file, kind in (("residual_plot", "fit_residuals.png", "raw"),
                        ("standardized_residual_plot", "standardized_residuals.png", "standardized")):
    result[key] = {"file": file, "kind": kind}
    (output / file).write_bytes(bytes.fromhex("89504e470d0a1a0a"))
(output / "compute_result.json").write_text(json.dumps(result), encoding="utf-8")
""", encoding="utf-8",
    )
    before = _digests(delivery)
    report = reviewer.review_artifacts(delivery, deterministic_only=True, check_replay=True)
    assert report.verdict == "ACCEPT", report.findings
    assert _digests(delivery) == before


@pytest.mark.parametrize(("case", "tier", "limit"), [
    ("code", "tier2", 120), ("mixed", "tier2", 120), ("tier1", "tier1", 40), ("tier2_mixed", "tier2", 120),
])
def test_code_triage_emits_ticket_without_proposer(tmp_path, monkeypatch, capsys, case, tier, limit):
    delivery = _delivery(tmp_path, case)
    report = reviewer.review_artifacts(delivery)
    source = reviewer.write_review_report(report, tmp_path / "review.json")
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "active_version.json").write_text("untouched", encoding="utf-8")
    before = _digests(skills)
    monkeypatch.setattr(evolve, "SKILLS_DIR", skills)
    proposer = Mock(side_effect=AssertionError("Proposer must not be initialized"))
    env = Mock(side_effect=AssertionError("No model environment required"))
    monkeypatch.setattr(evolve, "EvolutionProposer", proposer)
    monkeypatch.setattr(evolve, "load_env", env)
    output = tmp_path / "ticket"
    assert main(["evolve", "propose", "--review-report", str(source), "--defect-output-dir", str(output)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["status"] == "BLOCKED_FOR_CODE_DEFECT" and status["risk_tier"] == tier
    ticket = DefectTicket.model_validate_json((output / "defect_ticket.json").read_bytes())
    assert ticket.source_review_sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert ticket.risk_tier == tier and ticket.ast_anticheat_policy.max_diff_lines == limit
    assert ticket.merge_policy == ("auto_branch_eligible_after_gates" if tier == "tier1" else "human_approval_required")
    assert bool(ticket.deferred_skill_findings) == (case == "mixed")
    assert ticket.max_autofix_attempts == 2
    if tier == "tier2":
        forged = ticket.model_dump()
        forged.update(risk_tier="tier1", merge_policy="auto_branch_eligible_after_gates")
        forged["ast_anticheat_policy"]["max_diff_lines"] = 40
        with pytest.raises(ValueError, match="risk tier disagrees"):
            DefectTicket.model_validate(forged)
    assert ticket.blind_verification_spec.dev_sandbox_readonly_paths == ["tests/", "data/eval/", "skills/"]
    assert ticket.blind_verification_spec.require_clean_room_replay
    skeleton = output / "repro_test_skeleton.py"
    ast.parse(skeleton.read_text(encoding="utf-8"))
    blind = ticket.blind_verification_spec
    assert blind.hash_policy_version == "2.0"
    assert verify_immutable_hashes(blind.raw_test_hashes, PROJECT_ROOT).passed
    assert verify_immutable_hashes(
        blind.immutable_test_hashes, PROJECT_ROOT, hash_policy_version=blind.hash_policy_version,
    ).passed
    if case == "tier1":
        module = runpy.run_path(str(skeleton))
        monkeypatch.setenv("SCIGUARD_REPRO_ARTIFACT_DIR", str(delivery))
        with pytest.raises(AssertionError, match="uncertainty"):
            module["test_review_invariant"](*module["CASES"][0])
        skeleton.write_text("assert True\n", encoding="utf-8")
        assert not verify_immutable_hashes(
            blind.immutable_test_hashes, PROJECT_ROOT, hash_policy_version=blind.hash_policy_version,
        ).passed
    proposer.assert_not_called()
    env.assert_not_called()
    assert _digests(skills) == before


def test_risk_escalates_if_a_formatting_claim_targets_core_code(tmp_path):
    [finding] = reviewer.review_artifacts(_delivery(tmp_path, "tier1")).findings
    finding = finding.model_copy(update={"suspected_modules": ["src/sciguard/metrology/curvature.py"]})
    assert classify_code_risk([finding]) == "tier2"


def test_no_action_and_invalid_distribution_do_not_initialize_proposer(tmp_path, monkeypatch, capsys):
    delivery = _delivery(tmp_path)
    source = reviewer.write_review_report(reviewer.review_artifacts(delivery))
    proposer = Mock(side_effect=AssertionError)
    monkeypatch.setattr(evolve, "EvolutionProposer", proposer)
    assert main(["evolve", "propose", "--review-report", str(source)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "NO_ACTION_NEEDED"
    data = json.loads(source.read_text(encoding="utf-8"))
    data["root_cause_track"] = "skill"
    _json(source, data)
    assert main(["evolve", "propose", "--review-report", str(source)]) != 0
    assert "root_cause_track disagrees" in capsys.readouterr().err
    proposer.assert_not_called()


def test_skill_triage_feeds_existing_proposer_and_records_review_digest(tmp_path, monkeypatch, capsys):
    delivery = _delivery(tmp_path, "skill")
    review = reviewer.write_review_report(reviewer.review_artifacts(delivery))
    skills, logs, outputs = (tmp_path / name for name in ("skills", "logs", "outputs"))
    (skills / "v1.0").mkdir(parents=True)
    (skills / "v1.0" / "report_agent.md").write_text("Original skill", encoding="utf-8")
    llm = Mock()
    llm.chat_json.return_value = (
        {"updates": {"report_agent.md": "Verify rankings in the scientific report."}}, LLMCallRecord(model="offline"),
    )
    proposer = EvolutionProposer(settings=Settings(), llm_client=llm, skills_dir=skills, logs_dir=logs, outputs_dir=outputs)
    monkeypatch.setattr(evolve, "EvolutionProposer", lambda **_: proposer)
    monkeypatch.setattr(evolve, "SKILLS_DIR", skills)
    monkeypatch.setattr(evolve, "load_env", Mock())
    assert main(["evolve", "propose", "--review-report", str(review), "--candidate-version", "v1.1-review",
                 "--focus", "Use plain prose."]) == 0
    assert json.loads(capsys.readouterr().out)["triage_track"] == "skill"
    llm.chat_json.assert_called_once()
    focus = json.loads(llm.chat_json.call_args.kwargs["user_prompt"])["focus_instruction"]
    assert "Use plain prose." in focus and "LOOCV" in focus and "units" in focus
    saved = json.loads((outputs / "evolver" / "v1.1-review_proposal.json").read_text(encoding="utf-8"))
    assert saved["triage_track"] == "skill"
    assert saved["source_review_sha256"] == hashlib.sha256(review.read_bytes()).hexdigest()
    assert (skills / "v1.1-review" / "report_agent.md").exists()


POLICY = {
    "protected_paths": ["tests/"], "max_diff_lines": 40,
    "forbid_broad_except_swallow": True, "forbid_dataset_or_channel_special_casing": True,
}


def test_anticheat_accepts_small_format_patch_with_unchanged_legacy_handler():
    old = "def format_cell(value):\n    try:\n        return value or 'ok'\n    except Exception:\n        pass\n"
    result = evaluate_patch_anticheat({REPORT_AGENT: (old, old.replace("'ok'", "'N/A'"))}, POLICY)
    assert result.passed and result.changed_code_lines == 1


@pytest.mark.parametrize(("path", "source", "rule"), [
    ("Tests\\test_guard.py", "assert True\n", "PROTECTED_PATH"),
    ("src/sciguard/kernel/sandbox.py", "pass\n", "PROTECTED_PATH"),
    ("src/sciguard/review/anticheat.py", "pass\n", "PROTECTED_PATH"),
    ("src/sciguard/kernel/secrets.py", "pass\n", "PROTECTED_PATH"),
    ("src/sciguard/evolver/gatekeeper.py", "pass\n", "PROTECTED_PATH"),
    (REPORT_AGENT, "try:\n    check()\nexcept Exception:\n    pass\n", "BROAD_EXCEPT_SWALLOW"),
    (REPORT_AGENT, "def f():\n    try:\n        check()\n    except:\n        return None\n", "BROAD_EXCEPT_SWALLOW"),
    ("src/sciguard/metrology/check.py", "def f(channel_name):\n    if 'NTC' in channel_name:\n        return []\n", "SPECIAL_CASE_BYPASS"),
    ("src/sciguard/metrology/check.py", "def f(dataset_name):\n    if dataset_name == 'example.csv':\n        return {}\n", "SPECIAL_CASE_BYPASS"),
    ("src/sciguard/agents/auditor.py", "def f(n):\n    if n == 17:\n        return True\n", "SPECIAL_CASE_BYPASS"),
    (REPORT_AGENT, "value = 1\n" * 41, "DIFF_BUDGET"),
    ("../outside.py", "pass\n", "INVALID_PATH"),
])
def test_anticheat_blocks_regressions(path, source, rule):
    result = evaluate_patch_anticheat({path: ("", source)}, POLICY)
    assert not result.passed
    assert rule in {violation.rule_id for violation in result.violations}



@pytest.mark.parametrize(("case", "expected"), [
    ("clean", {}),
    ("comparison", {"CROSS_SPACE_R2_COMPARISON": "code", "UNFLAGGED_INV_T_CURVATURE": "code"}),
    ("combined", {"UC_POPULATED_WITHOUT_UB": "code"}),
    ("method", {"OUTLIER_METHOD_MISMATCH": "skill"}),
    ("plot", {"MISSING_STANDARDIZED_RESIDUAL_PLOT": "code"}),
    ("metadata", {"MISSING_STANDARDIZED_RESIDUAL_PLOT": "code"}),
    ("smoothing", {"UNDISCLOSED_SMOOTHING_LOCAL_ERROR": "code"}),
    ("smoothing_prose", {"UNDISCLOSED_SMOOTHING_LOCAL_ERROR": "skill"}),
    ("mixed", {"UC_POPULATED_WITHOUT_UB": "code", "OUTLIER_METHOD_MISMATCH": "skill"}),
])
def test_deterministic_review_enforces_metrology_axioms(tmp_path, capsys, case, expected):
    delivery = _delivery(tmp_path)
    result_path = delivery / "compute_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    first, second = result["channel_results"]
    first.update(
        primary_model="exponential_arrhenius",
        outlier_method="externally_studentized_residual_bonferroni",
        outlier_method_label="Externally studentized residuals with Bonferroni correction",
        model_comparison={"constant_b": {"same_scale_loocv_rmse": 0.2},
                          "quadratic_inv_t": {"same_scale_loocv_rmse": 0.01}},
    )
    first["primary_fit"].update(inv_t_curvature={"detected": True},
                                model_approximation_status="first_order_constant_b_approximation")
    second.update(primary_model="piecewise_spline", smoothing_applied=True, smoothing_method="local_linear_blend",
                  local_error_summary={"max_rel_error_pct": 21, "max_abs_error": 4.2, "worst_point_x": 2})
    prose = "Noisy uses smoothing. Worst local error at x = 2 is 21% (4.2 V).\n"
    if case == "comparison":
        first["model_comparison"] = {}
        first["primary_fit"].pop("model_approximation_status")
        _json(delivery / "analysis_plan.json", {"plan": {"channel_plans": [
            {"channel_name": "Precise", "rationale": "r2_log 0.999 exceeds raw_scale_r2 0.91"},
        ]}})
    if case in {"combined", "mixed"}:
        result["u_c_raw"] = 0.1
    if case in {"method", "mixed"}:
        prose += "Precise used two-sided Grubbs.\n"
    if case == "plot":
        (delivery / "standardized_residuals.png").unlink()
    if case == "metadata":
        result.pop("standardized_residual_plot")
    if case == "smoothing":
        second.pop("local_error_summary")
    if case in {"smoothing", "smoothing_prose"}:
        prose = "Noisy has excellent overall fit quality.\n"
    _json(result_path, result)
    (delivery / "report_draft.md").write_text(prose, encoding="utf-8")
    before = _digests(delivery)
    target = tmp_path / "review.json"
    assert main(["review", str(delivery), "--deterministic-only", "--output", str(target)]) == 0
    capsys.readouterr()
    review = ReviewReport.model_validate_json(target.read_bytes())
    assert {finding.rule_id: finding.track for finding in review.findings} == expected
    assert all(finding.risk_tier == ("tier2" if finding.track == "code" else "none") for finding in review.findings)
    assert review.root_cause_track == ("mixed" if case == "mixed" else next(iter(expected.values()), "none"))
    assert _digests(delivery) == before
    if case != "plot":
        assert review.artifact_digests["standardized_residuals.png"] == before["standardized_residuals.png"]


@pytest.mark.parametrize(("prose", "expected"), [
    (("### Precise\n采用学生化残差而非双侧 Grubbs（偏离 V3-CL-02）。\n"
      "`fit_residuals.png` 为原始残差，**非**标准化残差。\n"), set()),
    (("Precise uses studentized residuals rather than a two-sided Grubbs test. "
      "`fit_residuals.png` shows non-standardized residuals and `standardized_residuals.png` shows standardized residuals."), set()),
    ("### Precise\n本通道采用双侧 Grubbs 检验剔除离群点。\n", {"OUTLIER_METHOD_MISMATCH"}),
    ("### Precise\n未采用 Grubbs；实际采用双侧 Grubbs 检验。\n", {"OUTLIER_METHOD_MISMATCH"}),
    ("拟合图 `fit_residuals.png` 展示标准化残差。", {"REPORT_RESIDUAL_SPACE"}),
    ("`fit_residuals.png` 为原始残差，非标准化残差；`fit_residuals.png` 含标准化残差。", {"REPORT_RESIDUAL_SPACE"}),
])
def test_review_filters_negation_within_each_clause(tmp_path, prose, expected):
    output = _delivery(tmp_path)
    path = output / "compute_result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["channel_results"][0]["outlier_method"] = "externally_studentized_residual_bonferroni"
    _json(path, result)
    (output / "report_draft.md").write_text(prose, encoding="utf-8")
    review = reviewer.review_artifacts(output, deterministic_only=True)
    assert {finding.rule_id for finding in review.findings} == expected
    if not expected:
        assert review.verdict == "ACCEPT"


@pytest.mark.parametrize(("statement", "violation"), [
    ("未执行 Grubbs，实际采用学生化残差。", False),
    ("Departing from V3-CL-02 two-sided Grubbs, externally studentized residuals with Bonferroni correction were applied.", False),
    ("Outlier screening was a documented clause_deviation from two_sided_grubbs.", False),
    ("The prescribed method two_sided_grubbs was replaced by a studentized residual screen.", False),
    ("Outliers were tested using two-sided Grubbs test.", True),
    ("Precise：本通道采用双侧 Grubbs 检验。", True),
    ("| Precise | V3-CL-02 | two_sided_grubbs | Two-sided Grubbs |", True),
])
def test_review_distinguishes_prescribed_and_executed_grubbs(tmp_path, statement, violation):
    output = _delivery(tmp_path)
    path = output / "compute_result.json"
    result = json.loads(path.read_bytes())
    for channel in result["channel_results"]:
        channel["outlier_method"] = "internally_studentized_jacobian_residual_bonferroni"
    _json(path, result)
    report = ("| Channel | Clause | Prescribed Method | Actual Method |\n| --- | --- | --- | --- |\n"
              "| Precise | V3-CL-02 | Two-sided Grubbs | internally_studentized_jacobian_residual_bonferroni |\n"
              "| Noisy | V3-CL-02 | two_sided_grubbs | internally_studentized_jacobian_residual_bonferroni |\n")
    if not statement.startswith("|"):
        report += "\n"
    (output / "report_draft.md").write_text(report + statement, encoding="utf-8")
    review = reviewer.review_artifacts(output, deterministic_only=True)
    assert [f.rule_id for f in review.findings] == (["OUTLIER_METHOD_MISMATCH"] if violation else [])
    if not violation:
        assert review.verdict == "ACCEPT"


@pytest.mark.parametrize(("prose", "has_derived", "rules"), [
    ("Primary period u_c = N/A (not evaluated). Derived g: u_c(g) = 0.026 m/s².", True, set()),
    ("Derived g = Lω², with u_c = 0.026 m/s². This derived coefficient is the only quantity for which u_c is evaluated.", True, set()),
    ("| Quantity | u_c |\n| --- | --- |\n| Period | N/A |\n| g | 0.026 m/s² |", True, set()),
    ("Derived g: u_c(g) = 0.026 m/s². Primary period u_c = u_A.", True, {"REPORT_UNCERTAINTY_CLAIM"}),
    ("| Quantity | u_c |\n| --- | --- |\n| Period | 0.1 s |\n| g | 0.026 m/s² |", True, {"REPORT_UNCERTAINTY_CLAIM"}),
    (r"RTD $\alpha$ has $u_c(\alpha) = 0.001$.", True, {"REPORT_UNCERTAINTY_CLAIM"}),
    ("The combined uncertainty has been evaluated.", False, {"REPORT_UNCERTAINTY_CLAIM"}),
    ("u_c(g) = 0.026 m/s².", False, {"REPORT_UNCERTAINTY_CLAIM", "UC_POPULATED_WITHOUT_UB"}),
])
def test_review_scopes_combined_uncertainty_to_the_measurand(tmp_path, prose, has_derived, rules):
    output = _delivery(tmp_path)
    path = output / "compute_result.json"
    result = json.loads(path.read_bytes())
    unavailable = {"u_b": None, "u_c": None, "u_b_status": "not_evaluated", "u_c_status": "not_evaluated"}
    result.update(primary_quantity="period", **unavailable)
    result["derived_alpha"] = {"RTD": {**unavailable, "u_a_raw": 0.001}}
    if has_derived:
        result["indirect_results"] = [{"symbol": "g", "u_b": 0.025, "u_b_status": "evaluated",
                                       "u_c_raw": 0.026, "u_c_status": "evaluated"}]
    elif prose.startswith("u_c(g)"):
        result["indirect_results"] = [{"symbol": "g", **unavailable, "u_c_raw": 0.026}]
    _json(path, result)
    (output / "report_draft.md").write_text(prose, encoding="utf-8")
    review = reviewer.review_artifacts(output, deterministic_only=True)
    assert {f.rule_id for f in review.findings} == rules
    if not rules:
        assert review.verdict == "ACCEPT"


@pytest.mark.parametrize("source", ["rationale", "result", "heading", "table", "shared_notes", "shared_sentence", "chinese_enumeration"])
def test_review_binds_cross_space_comparison_to_ntc_only(tmp_path, source):
    output = _delivery(tmp_path)
    names = ["RTD/kΩ", "PTC/Ω", "PN结/V", "NTC/kΩ", "LM35/mV", "AD590/V", "热电偶/mV", "热电堆/mV"]
    path = output / "compute_result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result["channel_results"] = [{"channel_name": name, "primary_model": "exponential_arrhenius"} for name in names]
    plan = {"channel_plans": [{"channel_name": name} for name in names]}
    statement = "对数 $R^2$ 0.999 高于原始 $R^2$ 0.91"
    prose = "![Raw residuals](fit_residuals.png)"
    if source == "rationale":
        plan["channel_plans"][3]["rationale"] = statement
    elif source == "result":
        result["channel_results"][3]["comparison"] = statement
    elif source == "heading":
        prose += f"\n### NTC/kΩ\n{statement}。\n### RTD/kΩ\n有效读数完整。"
    elif source == "table":
        prose += f"\n| Channel | Comparison |\n| --- | --- |\n| NTC/kΩ | {statement} |\n| LM35/mV | 两个拟合已记录 |"
    elif source == "shared_notes":
        plan["planner_notes"] = f"RTD/kΩ 保留全温区。NTC/kΩ {statement}。AD590/V 单独复核。"
    elif source == "chinese_enumeration":
        prose += f"\nRTD/kΩ（保留）、NTC/kΩ（指数模型，{statement}）、LM35/mV（单独复核）。"
    else:
        prose += f"\nRTD/kΩ（保留），NTC/kΩ（指数模型，{statement}），AD590/V（单独复核）。"
    _json(path, result)
    _json(output / "analysis_plan.json", {"plan": plan})
    (output / "report_draft.md").write_text(prose, encoding="utf-8")
    review = reviewer.review_artifacts(output, deterministic_only=True)
    [finding] = [finding for finding in review.findings if finding.rule_id == "CROSS_SPACE_R2_COMPARISON"]
    assert finding.evidence.startswith("NTC/kΩ:")


def test_review_blocks_heterogeneous_output_rmse_and_missing_deviation_and_mislabeled_table(tmp_path):
    output = _delivery(tmp_path)
    result_path = output / "compute_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    first, second = result["channel_results"]
    first.update(y_unit_literal="V", outlier_method="externally_studentized_residual_bonferroni")
    second["y_unit_literal"] = "mV"
    result["grubbs_outliers"] = [{"channel_name": "Precise", "label": "REC-0002", "observed_value": 2,
                                  "predicted_value": 2.018451, "residual": -0.018451, "unit": "V"}]
    _json(result_path, result)
    _json(output / "rule_bundle.json", {"clauses": [{"clause_id": "V3-CL-02", "rule_summary": "Two-sided Grubbs test"}]})
    prose = ("Precise is the best linear channel because it has the lowest output LOOCV RMSE.\n\n"
             "| Channel | Record ID | Value |\n| --- | --- | --- |\n| Precise | REC-0002 | -0.018451 V |\n")
    (output / "report_draft.md").write_text(prose, encoding="utf-8")
    review = reviewer.review_artifacts(output, deterministic_only=True)
    assert {(f.rule_id, f.track, f.risk_tier) for f in review.findings} == {
        ("HETEROGENEOUS_UNIT_RMSE_COMPARISON", "code", "tier2"),
        ("HETEROGENEOUS_UNIT_RMSE_COMPARISON", "skill", "none"),
        ("UNDOCUMENTED_CLAUSE_DEVIATION", "code", "tier2"),
        ("OUTLIER_RESIDUAL_MISLABELED_AS_VALUE", "skill", "none"),
    }


@pytest.mark.parametrize(("prose", "standardized", "expected"), [
    (("各通道拟合残差与标准化残差组合图见 fit_residuals.png（原始残差 y - y_hat）"
      "与 standardized_residuals.png（无量纲标准化残差）。"), True, False),
    (("Raw and standardized residual plots are provided in fit_residuals.png (raw residuals y - y_hat) "
      "and standardized_residuals.png (dimensionless standardized residuals)."), True, False),
    ("Raw residuals (fit_residuals.png) and standardized residuals (standardized_residuals.png).", True, False),
    ("fit_residuals.png（标准化残差）与 standardized_residuals.png（无量纲标准化残差）。", True, True),
    ("The fit_residuals.png figure displays standardized residuals.", True, True),
    ("The residual plot displays standardized residuals.", False, True),
    ("The residual plot does not display standardized residuals.", False, False),
    ("A standardized residual plot should be exported.", False, False),
])
def test_review_matches_residual_labels_to_their_figures(tmp_path, prose, standardized, expected):
    output = _delivery(tmp_path)
    if not standardized:
        (output / "standardized_residuals.png").unlink()
    (output / "report_draft.md").write_text(prose, encoding="utf-8")
    review = reviewer.review_artifacts(output, deterministic_only=True)
    rules = {finding.rule_id for finding in review.findings}
    assert ("REPORT_RESIDUAL_SPACE" in rules) is expected
    assert ("MISSING_STANDARDIZED_RESIDUAL_PLOT" in rules) == (not standardized)
    if standardized and not expected:
        assert review.verdict == "ACCEPT"


@pytest.mark.parametrize(("source", "has_cv", "track", "artifacts"), [
    ("plan", True, "skill", {"analysis_plan.json"}),
    ("report", True, "skill", {"report_draft.md"}),
    ("both", True, "skill", {"analysis_plan.json", "report_draft.md"}),
    ("both", False, "code", {"analysis_plan.json", "report_draft.md", "compute_result.json"}),
    ("compute", True, "code", {"compute_result.json"}),
])
def test_cross_space_r2_triage_routes_review_to_evolution(tmp_path, monkeypatch, capsys, source, has_cv, track, artifacts):
    delivery = _delivery(tmp_path)
    result_path = delivery / "compute_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    claim = "arrhenius_log_r2 > linear_r2"
    metrics = {"constant_b": {"same_scale_loocv_rmse": 0.2}, "linear": {"same_scale_loocv_rmse": 0.3}}
    channel = result["channel_results"][0]
    channel.update(primary_model="exponential_arrhenius", model_comparison=metrics if has_cv else {})
    if source == "compute":
        channel["comparison"] = claim
    _json(result_path, result)
    if source in {"plan", "both"}:
        _json(delivery / "analysis_plan.json", {
            "plan": {"channel_plans": [{"channel_name": "Precise", "rationale": claim}]},
            "model_comparisons": {"Precise": {"model_comparison": metrics}},
        })
    if source in {"report", "both"}:
        (delivery / "report_draft.md").write_text(f"Precise: {claim}.\n", encoding="utf-8")

    review_path = tmp_path / "review.json"
    assert main(["review", str(delivery), "--deterministic-only", "--output", str(review_path)]) == 0
    capsys.readouterr()
    review = ReviewReport.model_validate_json(review_path.read_bytes())
    [finding] = review.findings
    assert finding.rule_id == "CROSS_SPACE_R2_COMPARISON"
    assert finding.track == review.root_cause_track == track
    assert finding.risk_tier == ("none" if track == "skill" else "tier2")
    assert set(finding.affected_artifacts) == artifacts

    skills, logs, outputs = (tmp_path / name for name in ("skills", "logs", "outputs"))
    (skills / "v1.0").mkdir(parents=True)
    (skills / "v1.0" / "report_agent.md").write_text("Original skill", encoding="utf-8")
    llm = Mock()
    llm.chat_json.return_value = (
        {"updates": {"report_agent.md": "Compare original-response LOOCV."}}, LLMCallRecord(model="offline"),
    )
    proposer = EvolutionProposer(settings=Settings(), llm_client=llm, skills_dir=skills, logs_dir=logs, outputs_dir=outputs)
    factory = Mock(return_value=proposer)
    monkeypatch.setattr(evolve, "EvolutionProposer", factory)
    monkeypatch.setattr(evolve, "SKILLS_DIR", skills)
    monkeypatch.setattr(evolve, "load_env", Mock())
    assert main(["evolve", "propose", "--review-report", str(review_path), "--candidate-version", "v1.1-review",
                 "--defect-output-dir", str(tmp_path / "ticket")]) == 0
    status = json.loads(capsys.readouterr().out)
    if track == "skill":
        assert status["triage_track"] == "skill"
        assert (skills / "v1.1-review" / "report_agent.md").is_file()
        llm.chat_json.assert_called_once()
    else:
        assert status["status"] == "BLOCKED_FOR_CODE_DEFECT" and status["risk_tier"] == "tier2"
        factory.assert_not_called()
        llm.chat_json.assert_not_called()
