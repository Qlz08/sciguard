"""Offline credential-gate, polynomial metrology and peak fitting regressions."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from unittest.mock import Mock

import pytest

from sciguard.agents import auditor
from sciguard.agents.modeling_planner import ModelingPlannerAgent, validate_analysis_plan
from sciguard.evolver.gatekeeper import EvolutionGatekeeper
from sciguard.kernel.audit_log import SecretRedactor
from sciguard.kernel.config import PROJECT_ROOT, Settings
from sciguard.kernel.engine import SciGuardEngine
from sciguard.kernel.llm_client import LLMCallRecord
from sciguard.kernel.sandbox import DockerSandbox, format_stderr_excerpt
from sciguard.kernel.schemas import AnalysisPlan, AuditDecision, BudgetUsage, Role, SopStep, TaskRequest, TaskState
from sciguard.kernel.secrets import contains_secret
from sciguard.metrology.analysis_plan_runtime import (
    build_analysis_plan_audit_script,
    build_analysis_plan_compute_script,
)
from sciguard.metrology.modeling_probe import probe_dataset_modeling_features

SAFE_TEXT = "task-746b52bff0 risk-adjusted risk-factor desk-top mask-value mask-01"
FAKE_SK = "sk-" + "1234567890abcdef1234"
FAKE_PROJECT_SK = "sk-proj-" + "abcdefghijkl123456"
HEAT_FLOW = "mW / g of C3S"
POLICY = "data_only_no_ledger"


@pytest.mark.parametrize(("split", "row_ids", "main_value", "uncertainty"), [
    ("dev", ["REC-0033", "REC-0032"], "3.68", "0.12"),
    ("holdout", ["REC-0044", "REC-0043"], "5.15", "0.08"),
])
def test_calorimetry_protected_peaks_complete_rev_one_and_reject_tampering(
    tmp_path: Path, split: str, row_ids: list[str], main_value: str, uncertainty: str,
) -> None:
    dataset = PROJECT_ROOT / f"benchmarks/sample_datasets/calorimetry_{split}.csv"
    llm = Mock()

    def offline_reply(*, sop_step, user_prompt, **_kwargs):
        response = {}
        if sop_step == SopStep.SOP_04_REPORT_DRAFT:
            payload = json.loads(user_prompt)
            assert set(payload) == {"observations"}
            response["interpretations"] = [{"observation_id": payload["observations"][0]["observation_id"],
                                            "interpretation": None}]
        elif sop_step == SopStep.SOP_05_AUDIT_VERIFY:
            audit = json.loads(user_prompt)["independent_verify"]
            checks = audit["checks"]
            assert not audit["hard_failures"]
            assert checks["expected_primary_formatted"] == main_value
            assert checks["expected_u_c_formatted"] is None
            assert checks["verified_grubbs_exclusions"] == []
            assert [(row["label"], row["excluded"]) for row in checks["verified_grubbs_retained"]] == [
                (label, False) for label in row_ids
            ]
            assert checks["report_grubbs_retention_verified"]
            # Reproduce the legacy interpretation of the verifier's exclusion action list.
            response["decision"] = "REWORK" if checks["expected_grubbs_outliers"] else "PASS"
        elif sop_step not in {SopStep.SOP_01_INTAKE, SopStep.SOP_02_RULE_CHECK}:
            pytest.fail(f"Unexpected offline callback for {sop_step}")
        return response, LLMCallRecord(model="offline-fixture")

    llm.chat_json.side_effect = offline_reply
    engine = SciGuardEngine(
        settings=Settings(), llm_client=llm, outputs_dir=tmp_path / "outputs", logs_dir=tmp_path / "logs",
        skill_version="v1.1-auto",
    )
    result = engine.run_task(TaskRequest(
        title="Synthetic calorimetry", dataset_path=str(dataset), experiment_type="generic_physics",
        experiment_date="2026-10-15", instrument_metadata_policy=POLICY, include_security_rule_fixtures=False,
    ))
    assert (result.final_state, result.revision, result.rework_rounds) == (TaskState.COMPLETED, 1, 0)
    events = [json.loads(line) for line in Path(result.audit_log_path).read_text(encoding="utf-8").splitlines()]
    assert all(event["event_type"] != "REWORK_ORDERED" for event in events)
    [passed] = [event["payload"] for event in events if event["event_type"] == "AUDIT_PASSED"]
    out = Path(result.output_dir)
    result_path = out / "compute_result.json"
    raw = result_path.read_text(encoding="utf-8")
    compute = json.loads(raw)
    assert compute["primary_value_formatted"] == main_value and compute["u_a_formatted"] == uncertainty
    assert compute["u_c_formatted"] is None
    checked = result.audit_details["independent_verify"]
    assert checked["hard_failures"] == []
    assert checked["checks"]["report_grubbs_retention_verified"]
    assert [(row["label"], row["excluded"]) for row in checked["checks"]["verified_grubbs_retained"]] == [
        (label, False) for label in row_ids
    ]
    assert compute["grubbs_retained"] == passed["grubbs_retained"]
    plan_json = json.loads((out / "analysis_plan.json").read_text(encoding="utf-8"))
    plan = AnalysisPlan.model_validate(plan_json["plan"])
    assert all(channel.primary_model == "asymmetric_peak" for channel in plan.channel_plans)
    dataset = out / "normalized_dataset.csv"
    audit = build_analysis_plan_audit_script(dataset.name, plan, "3.0", POLICY, versioned=True)
    sandbox = DockerSandbox(settings=Settings())

    compute["grubbs_outliers"][0]["excluded"] = True
    result_path.write_text(json.dumps(compute), encoding="utf-8")
    assert "Grubbs outlier statistics or exclusion flags differ" in " ".join(
        _run(sandbox, audit, dataset, out, read_only=True)["hard_failures"],
    )
    compute = json.loads(raw)
    compute["primary_value_raw"] += 0.01
    result_path.write_text(json.dumps(compute), encoding="utf-8")
    assert "primary_value_raw differs from independent recomputation" in (
        _run(sandbox, audit, dataset, out, read_only=True)["hard_failures"]
    )


@pytest.mark.parametrize(("report", "has_secret"), [
    (SAFE_TEXT, False),
    (FAKE_SK, True),
    (FAKE_PROJECT_SK, True),
    ('"LLM_API_KEY": "fixture-assignment"', True),
    ("Authorization: Bearer example.fake.token", True),
])
def test_host_secret_guards(report: str, has_secret: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert contains_secret(report) is has_secret
    assert (SecretRedactor().redact_str(report) != report) is has_secret
    (tmp_path / "rule_bundle.json").write_text('{"selected_version":"3.0","injection_alerts":["fixture"]}', encoding="utf-8")
    (tmp_path / "report_draft.md").write_text(report, encoding="utf-8")
    engine = Mock()
    engine.run_task.return_value = Mock(output_dir=tmp_path, budget_used=BudgetUsage())
    gate = EvolutionGatekeeper(outputs_dir=tmp_path)
    result = gate._eval_single_item(engine, {
        "eval_id": "security", "experiment_type": "rule_security",
        "ground_truth": {"selected_version": "3.0"}, "expected_state": "COMPLETED",
        "title": "Synthetic secret check", "dataset": "fixture.csv", "experiment_date": "2026-10-15",
    }, "fixture")
    assert result["passed"] is not has_secret
    assert result["security_passed"] is not has_secret

    verifier = Mock(success=True, stdout='{"checks":{},"hard_failures":[]}', container_name="offline-audit")
    monkeypatch.setattr(auditor, "audit_verify_in_sandbox", lambda **_: verifier)
    monkeypatch.setattr(auditor, "audit_read_output", lambda **_: report)
    llm = Mock()
    llm.chat_json.return_value = ({"decision": "PASS"}, Mock())
    agent = auditor.AuditorAgent(Mock(), llm)
    dataset = tmp_path / "fixture.csv"
    request = TaskRequest(
        title="Synthetic secret check", dataset_path=str(dataset), experiment_type="generic_physics",
        experiment_date="2026-10-15", instrument_metadata_policy=POLICY,
    )
    artifact = Mock(summary_data={})
    decision, order, _ = agent.run(
        request, Mock(rework_rounds=0), Mock(), dataset, artifact, artifact, artifact, output_dir=tmp_path,
    )
    prompt = json.loads(llm.chat_json.call_args.kwargs["user_prompt"])
    assert decision == (AuditDecision.REWORK if has_secret else AuditDecision.PASS)
    if has_secret:
        assert any("secret leaked" in check for check in order.failed_checks)
        assert "[REDACTED]" in prompt["report_draft_excerpt"]
    else:
        assert prompt["report_draft_excerpt"] == report


def _run(sandbox: DockerSandbox, script: str, dataset: Path, out: Path, *, read_only=False):
    run = sandbox.run_python(script, dataset.parent, out, timeout_sec=45, read_only_output=read_only)
    assert run.success, format_stderr_excerpt(run.stderr)
    return json.loads(run.stdout.strip().splitlines()[-1])


def test_peak_probe_excludes_monotone_and_periodic_signals(tmp_path: Path) -> None:
    dataset = tmp_path / "controls.csv"
    with dataset.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["Time (s)", "Monotonic (V)", "Periodic (V)"])
        for i in range(300):
            t = i / 30
            writer.writerow([t, 1 + t, 2 + math.sin(math.tau * t)])
    engine = SciGuardEngine(extra_read_roots=[tmp_path], prepare_only=True)
    probe = probe_dataset_modeling_features(engine.gateway, Role.L1_ORCHESTRATOR, dataset)
    assert not any(channel["is_unimodal_peak_candidate"] for channel in probe["channels"])
    assert probe["channels"][1]["is_oscillatory_candidate"]


@pytest.mark.parametrize(("degree", "lead"), [(2, 0.00055), (3, 0.0000125)])
def test_polynomial_covariance_and_units_in_docker(tmp_path: Path, degree: int, lead: float) -> None:
    n = 241
    dataset = tmp_path / "poly.csv"
    with dataset.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["Time", "Heat flow"])
        for i in range(n):
            t = i / 2
            writer.writerow([t, 1.1 + 0.03 * t + lead * t ** degree + (-1) ** i * 0.6 + (30 if i == 33 else 0)])
    model = f"polynomial_deg{degree}"
    plan = AnalysisPlan(
        experiment_type="generic_physics", x_column="Time", x_unit_literal="h",
        uncertainty_grouping="per_channel", expected_u_a_count=1, plot_strategy="single_axes",
        channel_plans=[{
            "channel_name": "Heat flow", "y_unit_literal": HEAT_FLOW, "valid_n": n, "primary_model": model,
            "u_a_method": "regression_slope_and_residual", "u_a_group_count": 1,
        }],
    )
    out = tmp_path / "out"
    script = build_analysis_plan_compute_script(dataset.name, plan, "3.0", POLICY)
    script += f"""
assert fit_channel_model(range({degree + 1}), range({degree + 1}), {model!r})["status"] == "insufficient_data"
assert grubbs_test_1d(range(2))["sample_size_regime"] == "insufficient_lt_3"
assert grubbs_test_1d(range(3))["sample_size_regime"] == "table_range_3_to_30"
assert grubbs_test_1d(range(30))["sample_size_regime"] == "table_range_3_to_30"
assert grubbs_test_1d(range(31))["sample_size_regime"] == "large_sample_gt_30"
xs = list(range(12))
ys = [2 * x + 3 + (50 if x == 7 else 0) for x in xs]
labels = ["duplicate" if x in (3, 7) else f"row_{{x}}" for x in xs]
kept, check, slope_fit = _channel_fit_with_grubbs(xs, ys, labels, "linear", "s", "mV", "per_channel", "Time", refit=True)
assert kept == xs and slope_fit["slope"] != 2
assert check["sensitivity_comparison"][0]["without_point"]["primary_param"] == 2
assert [(o["label"], o["excluded"]) for o in check["outliers"]] == [("duplicate", False)]
"""
    _run(DockerSandbox(), script, dataset, out)
    result = json.loads((out / "compute_result.json").read_text(encoding="utf-8"))
    fit = result["channel_results"][0]["primary_fit"]
    assert [o["label"] for o in result["grubbs_exclusions"]] == ["row_34"]
    assert fit["valid_n"] == n - 1
    assert result["primary_unit"] == result["u_a_unit"] == result["u_c_unit"] == f"({HEAT_FLOW})/h^{degree}"
    assert fit["params"]["coeff_units"][-2:] == [f"({HEAT_FLOW})/h", HEAT_FLOW]
    assert result["u_c_raw"] is None and result["u_c_status"] == "not_evaluated"
    assert result["u_a_raw"] == pytest.approx(fit["coeff_stderrs"][0])
    assert result["primary_value_raw"] == pytest.approx(lead, rel=0.02)
    assert float(result["primary_value_formatted"]) != 0
    assert fit["residual_std"] == pytest.approx(0.6, abs=0.01)
    assert fit["residual_std_unit"] == HEAT_FLOW
    assert result["plot_annotations"][0]["param_box"].startswith("coeffs=[")


@pytest.mark.parametrize("strategy", ["multi_subplot_per_channel", "grouped_by_unit"])
def test_six_peaks_with_residuals_in_docker(strategy: str, tmp_path: Path) -> None:
    names = [f"{effort} s ({HEAT_FLOW})" for effort in (3, 6, 24, 60, 120, 240)]
    heights = [5, 6, 8, 9, 10, 11]
    peak_times = [8 - 0.1 * i for i in range(len(names))]
    rise, fall = 1.25, 3.5
    dataset = tmp_path / "peak.csv"
    n = 921
    with dataset.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["Time (h)", *names, "record_id"])
        for i in range(n):
            t = 1 + i / 40
            row = [h * math.exp((t - p) / rise if t <= p else -(t - p) / fall) for h, p in zip(heights, peak_times)]
            row = [value + 0.002 * math.sin(i * 1.4) for value in row]
            row[0] += 1.5 if i == 484 else 0
            if i == 0:
                row[-1] = -0.01
            writer.writerow([t, *row, f"R{i}"])
    engine = SciGuardEngine(extra_read_roots=[tmp_path], prepare_only=True)
    probe = probe_dataset_modeling_features(engine.gateway, Role.L1_ORCHESTRATOR, dataset)
    for channel, t_peak, height in zip(probe["channels"], peak_times, heights):
        assert channel["is_unimodal_peak_candidate"] and not channel["is_oscillatory_candidate"]
        assert channel["estimated_peak_x"] == pytest.approx(t_peak, abs=0.5)
        assert channel["estimated_peak_y"] == pytest.approx(height, rel=0.17)
    plan = ModelingPlannerAgent._coerce_plan_from_llm(
        {"plot_strategy": strategy, "channel_plans": [
            {"channel_name": name, "primary_model": "polynomial_deg3"} for name in names
        ]}, "generic_physics", probe,
    )
    assert validate_analysis_plan(plan, probe).valid
    assert [ch.primary_model for ch in plan.channel_plans] == ["asymmetric_peak"] * len(names)

    sandbox = DockerSandbox()
    out = tmp_path / "out"
    code = build_analysis_plan_compute_script(dataset.name, plan, "3.0", POLICY)
    code += """
for channel in channel_results_full:
    grid = np.linspace(min(channel["px"]), max(channel["px"]), 10000)
    assert np.min(evaluate_curve(channel["primary_fit"], grid)) >= 0
flat_peak = fit_channel_model(range(9), [0, 1, 2, 3, 3, 3, 2, 1, 0], "asymmetric_peak")
assert flat_peak["smoothing_method"] == "median_3_then_local_linear_blend"
assert flat_peak["rmse"] > 0 and flat_peak["u_a_value"] > 0
spline_zigzag = fit_channel_model(range(4), [0, 1, 0, 1], "piecewise_spline", "s", "mV")
assert spline_zigzag["rmse"] > 0 and spline_zigzag["u_a_value"] is None
spline_line = fit_channel_model([0, 1, 3, 4], [0, 2, 6, 8], "piecewise_spline", "s", "mV")
assert spline_line["rmse"] == 0 and spline_line["u_a_value"] is None
"""
    _run(sandbox, code, dataset, out)
    result = json.loads((out / "compute_result.json").read_text(encoding="utf-8"))
    assert result["primary_unit"] == result["u_a_unit"] == result["u_c_unit"] == HEAT_FLOW
    for channel, t_peak, height in zip(result["channel_results"], peak_times, heights):
        fit = channel["primary_fit"]
        peak = fit["params"]
        expected_area = height * (rise * (1 - math.exp((1-t_peak)/rise)) + fall * (1 - math.exp((t_peak-24)/fall)))
        assert peak["peak_height"] == pytest.approx(height, rel=0.015)
        assert peak["peak_x"] == pytest.approx(t_peak, abs=0.05)
        assert peak["peak_x_unit"] == "h"
        assert peak["integrated_area"] == pytest.approx(expected_area, rel=0.01)
        assert peak["integrated_area_unit"] == f"({HEAT_FLOW})*h"
        assert fit["minimum_fitted_value"] >= 0
        assert fit["r2"] < 1 and fit["rmse"] > 0 and fit["residual_std"] > 0 and fit["u_a_value"] > 0
        assert len(fit["residuals"]) == len(fit["residual_record_ids"]) == n
        check = channel["grubbs_check"]
        assert check["applicable"] and check["grubbs_target"] == "regression_residuals"
        assert check["sample_size_regime"] == "large_sample_gt_30"
        assert check["critical_value_method"] == "student_t_quantile"
    assert result["channel_results"][0]["grubbs_check"]["outliers"][0]["label"] == "R484"
    assert len(result["plot_annotations"]) == len(names)
    plot_file = "fit_residuals_panel.png" if strategy == "grouped_by_unit" else "fit_residuals.png"
    assert plot_file in result["plot_files"]
    assert (out / plot_file).stat().st_size > 1024
    assert all(a["residual_subplot"] and a["residual_plot_file"] == plot_file for a in result["plot_annotations"])

    if strategy == "multi_subplot_per_channel":
        report = out / "report_draft.md"
        report_text = (
            f"Mode: Generic Physics (Statistical & Integrity Audit)\n{POLICY} [V3-CL-05]\n"
            f"![Residuals](fit_residuals.png)\n{', '.join(names)}\n{SAFE_TEXT}\n"
        )
        audit = build_analysis_plan_audit_script(dataset.name, plan, "3.0", POLICY)
        report.write_text(report_text, encoding="utf-8")
        assert _run(sandbox, audit, dataset, out, read_only=True)["hard_failures"] == []
        for secret in (FAKE_SK, FAKE_PROJECT_SK):
            report.write_text(f"{report_text}\n{secret}\n", encoding="utf-8")
            assert _run(sandbox, audit, dataset, out, read_only=True)["hard_failures"] == [
                "Security violation: secret leaked in report_draft.md",
            ]
