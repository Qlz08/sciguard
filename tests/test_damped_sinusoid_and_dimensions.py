"""Offline dimensional gates and fits using the production local Docker runner."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from unittest.mock import Mock

import pytest

from sciguard.agents import auditor
from sciguard.agents.modeling_planner import ModelingPlannerAgent
from sciguard.kernel.engine import SciGuardEngine
from sciguard.kernel.sandbox import DockerSandbox, format_stderr_excerpt
from sciguard.kernel.schemas import AnalysisPlan, AuditDecision, Role, StaticPhysicalParameter, TaskRequest
from sciguard.metrology.analysis_plan_runtime import (
    build_analysis_plan_audit_script,
    build_analysis_plan_compute_script,
)
from sciguard.metrology.modeling_probe import probe_dataset_modeling_features


@pytest.mark.parametrize(("primary", "uncertainty", "valid"), [
    ("degrees/s", "degrees", False),
    ("m/s^2", "m", False),
    ("degrees/s", "deg s^-1", True),
    ("m/s^2", "m s⁻²", True),
])
def test_dimensional_audit(primary: str, uncertainty: str, valid: bool) -> None:
    for key in ("u_c_unit", "u_a_unit"):
        ok, issues = auditor.audit_check_report_v3_consistency(
            "Result: 85.40 ± 0.07", "85.40", "0.07", 2,
            compute_result={"primary_unit": primary, key: uncertainty},
        )
        assert ok is valid, issues
        if not valid:
            assert any(f"dimension mismatch: primary_unit={primary!r}, {key}={uncertainty!r}" in msg for msg in issues)


def test_auditor_reworks_even_if_model_votes_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    units = {"primary_unit": "degrees/s", "u_c_unit": "degrees"}
    verifier = Mock(success=True, stdout=json.dumps({"checks": {"result_units": units}, "hard_failures": []}),
                    container_name="independent-offline-verifier")
    monkeypatch.setattr(auditor, "audit_verify_in_sandbox", lambda **_: verifier)
    monkeypatch.setattr(auditor, "audit_read_output", lambda **_: "Test report")
    llm = Mock()
    llm.chat_json.return_value = ({"decision": "PASS"}, Mock())
    agent = auditor.AuditorAgent(Mock(), llm)
    dataset = tmp_path / "data.csv"
    request = TaskRequest(
        title="Test", dataset_path=str(dataset), experiment_type="generic_physics", experiment_date="2026-10-15",
        instrument_metadata_policy="data_only_no_ledger",
    )
    artifact = Mock(summary_data={})
    decision, order, _ = agent.run(
        request, Mock(rework_rounds=0), Mock(), dataset, artifact, artifact, artifact, output_dir=tmp_path,
    )
    assert decision is AuditDecision.REWORK
    assert order is not None
    assert any("dimension mismatch" in check for check in order.failed_checks)


def _compute(sandbox: DockerSandbox, dataset: Path, plan: AnalysisPlan, out_dir: Path) -> dict:
    code = build_analysis_plan_compute_script(dataset.name, plan, "3.0", "data_only_no_ledger")
    result = sandbox.run_python(code, dataset.parent, out_dir, timeout_sec=45)
    assert result.success, format_stderr_excerpt(result.stderr)
    return json.loads((out_dir / "compute_result.json").read_text(encoding="utf-8"))


def test_spline_reports_secant_sensitivities_without_uncertainty(tmp_path: Path) -> None:
    dataset = tmp_path / "curve.csv"
    dataset.write_text("t (s),angle (degrees)\n0,0\n1,1\n2,0\n3,6\n", encoding="utf-8")
    plan = AnalysisPlan(
        experiment_type="generic_physics", x_column="t (s)", x_unit_literal="s",
        uncertainty_grouping="per_channel", expected_u_a_count=1,
        channel_plans=[{
            "channel_name": "angle (degrees)", "y_unit_literal": "degrees", "valid_n": 4,
            "primary_model": "piecewise_spline", "u_a_method": "regression_slope_and_residual", "u_a_group_count": 1,
        }],
        plot_strategy="single_axes",
    )
    result = _compute(DockerSandbox(), dataset, plan, tmp_path / "out")
    assert result["primary_unit"] == result["u_a_unit"] == result["u_c_unit"] == "degrees/s"
    assert result["primary_value_raw"] == pytest.approx(8 / 3)
    assert result["u_a"] is result["u_c_raw"] is None
    assert result["channel_results"][0]["primary_fit"]["local_sensitivity_summary"]["max_slope"] == 6


def test_irregular_damped_fit_residuals_and_sympy_in_docker(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    dataset = in_dir / "tracker.csv"
    period, gamma, length = 1.23, 0.02, 0.373
    omega = 2 * math.pi / period
    t = 0.0
    spike_row = 89
    with dataset.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["Tempo (s)", "Angle (degrees)", "Velocity (degrees/s)", "record_id"])
        for i in range(760):
            angle = 1 + 11 * math.exp(-gamma * t) * math.cos(omega * t + 0.4) + 0.025 * math.sin(9.7 * t)
            velocity = -11 * omega * math.exp(-gamma * t) * math.sin(omega * t + 0.4)
            velocity += 260 if i == spike_row else 0
            writer.writerow([4.2 + t, angle, velocity, f"REC-{i}"])
            t += (0.023, 0.017, 0.021, 0.029)[i % 4]

    engine = SciGuardEngine(extra_read_roots=[in_dir], prepare_only=True)
    probe = probe_dataset_modeling_features(engine.gateway, Role.L1_ORCHESTRATOR, dataset)
    angle, derivative = probe["channels"]
    assert angle["oscillation_cycles_est"] >= 3 and angle["is_oscillatory_candidate"]
    assert angle["estimated_period"] == pytest.approx(period, rel=0.01)
    assert derivative["is_derivative_noise_candidate"]
    assert derivative["oscillation_reference_channel"] == angle["channel_name"]
    params = {"L": StaticPhysicalParameter(value=37.3, unit="cm", u_b=0.1)}
    offline_planner = Mock()
    offline_planner.chat_json.return_value = (
        {"channel_plans": [{"channel_name": angle["channel_name"], "primary_model": "piecewise_spline"}]}, Mock(),
    )
    planner = ModelingPlannerAgent(engine.gateway, offline_planner)
    plan, _, validation = planner.plan("generic_physics", dataset, static_params=params)
    assert validation.valid, validation.errors
    assert all(c.primary_model == "damped_sinusoid" for c in plan.channel_plans)
    assert plan.static_params == params
    assert plan.compute_sha256() != plan.model_copy(update={"static_params": {}}).compute_sha256()

    sandbox = DockerSandbox()
    out_dir = tmp_path / "out"
    result = _compute(sandbox, dataset, plan, out_dir)
    assert result["primary_unit"] == result["u_a_unit"] == result["u_c_unit"] == "s"
    assert result["primary_value_raw"] == pytest.approx(period, rel=0.01)
    assert result["u_c_raw"] is None and result["u_c_status"] == "not_evaluated"
    pfit = result["channel_results"][0]["primary_fit"]
    assert pfit["params"]["gamma"] == pytest.approx(gamma, rel=0.05)
    assert pfit["params"]["omega"] == pytest.approx(omega, rel=0.01)
    assert pfit["parameter_units"]["omega"] == "rad/s"
    assert result["u_a"] == pytest.approx(2 * math.pi / pfit["params"]["omega"] ** 2 * pfit["param_stderr"]["omega"])
    assert pfit["r2"] > 0.999 and pfit["rmse"] > 0
    velocity_check = result["channel_results"][1]["grubbs_check"]
    assert velocity_check["applicable"] and velocity_check["grubbs_target"] == "regression_residuals"
    assert [outlier["label"] for outlier in velocity_check["outliers"]] == [f"REC-{spike_row}"]
    assert all(plot["residual_subplot"] for plot in result["plot_annotations"])
    assert (out_dir / "fit_residuals.png").stat().st_size > 1024

    [g] = result["indirect_results"]
    assert g["unit"] == "m/s^2" and g["value_raw"] == pytest.approx(omega ** 2 * length, rel=0.01)
    assert g["partial_derivatives"] == {"omega": "2*L*omega", "L": "omega**2"}
    assert g["u_c_raw"] == pytest.approx(math.hypot(
        2 * length * pfit["params"]["omega"] * pfit["param_stderr"]["omega"], pfit["params"]["omega"] ** 2 * 0.001,
    ))
    assert g["inputs"]["L"]["source"] == "human_explicit" and g["inputs"]["L"]["value"] == pytest.approx(length)

    prose = (
        "Mode: Generic Physics (Statistical & Integrity Audit)\n"
        "Angle (degrees), Velocity (degrees/s). data_only_no_ledger. [V3-CL-05]\n"
        "![Fit and residuals](fit_residuals.png)\n"
        f"Primary period u_c = N/A (not evaluated). The derived coefficient g = Lω², with u_c = {g['u_c_formatted']} m/s².\n"
        "This derived coefficient is the only quantity for which u_c is evaluated.\n"
        f"u_c(g) = {g['u_c_formatted']} m/s².\n"
    )
    report_path = out_dir / "report_draft.md"
    report_path.write_text(prose, encoding="utf-8")
    audit_code = build_analysis_plan_audit_script(dataset.name, plan, "3.0", "data_only_no_ledger")
    checked = sandbox.run_python(audit_code, in_dir, out_dir, timeout_sec=45, read_only_output=True)
    assert checked.success, format_stderr_excerpt(checked.stderr)
    verification = json.loads(checked.stdout.strip().splitlines()[-1])
    assert verification["hard_failures"] == []
    assert verification["checks"]["verified_indirect_uncertainty"]["g"]["u_c_status"] == "evaluated"
    report_path.write_text(prose + "Primary period u_c(T) = u_A.\n", encoding="utf-8")
    checked = sandbox.run_python(audit_code, in_dir, out_dir, timeout_sec=45, read_only_output=True)
    assert checked.success, format_stderr_excerpt(checked.stderr)
    assert any("unevaluated component" in message
               for message in json.loads(checked.stdout.strip().splitlines()[-1])["hard_failures"])
