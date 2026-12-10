"""Offline synthetic traps for fit diagnostics and the delivery gate."""

import csv
import json
import math
from pathlib import Path
from statistics import linear_regression
from unittest.mock import Mock

import pytest

from sciguard.agents.report_agent import ReportAgent
from sciguard.discovery import DiscoveryPipeline, DiscoveryQuery, LocalDirectorySource
from sciguard.kernel.engine import SciGuardEngine
from sciguard.kernel.llm_client import LLMCallRecord
from sciguard.kernel.sandbox import DockerSandbox
from sciguard.kernel.schemas import (
    AnalysisPlan,
    FormatMappingPlan,
    FormatValidationResult,
    Role,
    SopStep,
    TaskRequest,
    TaskState,
)
from sciguard.metrology.analysis_plan_runtime import (
    build_analysis_plan_audit_script,
    build_analysis_plan_compute_script,
)
from sciguard.metrology.curvature import input_referred_loocv_fields
from sciguard.metrology.modeling_probe import probe_dataset_modeling_features
from sciguard.metrology.replay import export_replay_input, verify_clean_room_replay
from sciguard.reporting.audit import audit_typed_report
from sciguard.tools.format_tools import execute_format_mapping

POLICY = "data_only_no_ledger"


def _csv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)
    return path


def _plan(x, unit, descriptions):
    return AnalysisPlan(
        experiment_type="generic_physics", x_column=x, x_unit_literal=unit,
        uncertainty_grouping="per_channel", expected_u_a_count=len(descriptions),
        channel_plans=[
            {"channel_name": name, "y_unit_literal": y_unit, "valid_n": n,
             "primary_model": model, "u_a_method": "regression_slope_and_residual", "u_a_group_count": 1}
            for name, y_unit, n, model in descriptions
        ],
        plot_strategy="single_axes" if len(descriptions) == 1 else "multi_subplot_per_channel",
    )


def _run(sandbox, dataset, output, code, *, audit=False):
    run = sandbox.run_python(code, dataset.parent, output, timeout_sec=45, read_only_output=audit)
    assert run.success, run.stderr
    if audit:
        return json.loads(run.stdout.strip().splitlines()[-1])
    return json.loads((output / "compute_result.json").read_text(encoding="utf-8"))


def test_arrhenius_keeps_the_full_temperature_range(tmp_path):
    temperatures = list(range(-10, 71, 5))
    rows = []
    for i, t in enumerate(temperatures):
        delta = 1 / (t + 273.15) - 1 / 298.15
        resistance = 10 * math.exp(5400 * delta + 9500 * delta ** 2 + 0.002 * math.sin(i))
        rows.append((t, resistance))
    dataset = _csv(tmp_path / "ntc.csv", ["temperature", "NTC"], rows)
    plan = _plan("temperature", "℃", [("NTC", "kΩ", 17, "exponential_arrhenius")])
    result = _run(DockerSandbox(), dataset, tmp_path / "out",
                  build_analysis_plan_compute_script(dataset.name, plan, "3.0", POLICY))
    [channel] = result["channel_results"]
    assert channel["grubbs_check"]["fit_space"] == "ln(y)"
    assert channel["fit_n"] == 17 and channel["fit_x_range"] == [-10, 70]
    assert result["grubbs_exclusions"] == result["retained_suspect_outliers"] == []
    assert channel["primary_fit"]["B"] == pytest.approx(5400, rel=0.002)


def test_probe_warns_about_curvature_even_above_r2_9998(tmp_path):
    dataset = _csv(tmp_path / "voltage.csv", ["t/℃", "LM35/mV"],
                   [(i, 10 * i + 0.025 * (i - 7) ** 2) for i in range(15)])
    engine = SciGuardEngine(extra_read_roots=[tmp_path], prepare_only=True)
    [channel] = probe_dataset_modeling_features(engine.gateway, Role.L1_ORCHESTRATOR, dataset)["channels"]
    assert channel["linear_r2"] > 0.9998
    assert channel["systematic_curvature_detected"]
    assert channel["quadratic_loocv_rmse"] < 0.01 * channel["linear_loocv_rmse"]
    assert channel["quadratic_loocv_gain_ratio"] > 0.99
    assert "masks systematic curvature" in channel["curvature_warning"]


def test_spline_secants_are_local_sensitivities(tmp_path):
    rows = [(x, 1 + x + max(0, x - 5) ** 3) for x in range(12)]
    dataset = _csv(tmp_path / "ptc.csv", ["temperature", "PTC"], rows)
    plan = _plan("temperature", "℃", [("PTC", "Ω", 12, "piecewise_spline")])
    result = _run(DockerSandbox(), dataset, tmp_path / "out",
                  build_analysis_plan_compute_script(dataset.name, plan, "3.0", POLICY))
    summary = result["channel_results"][0]["primary_fit"]["local_sensitivity_summary"]
    assert summary["min_slope"] == 1 and summary["max_slope"] == 92
    assert summary["max_intervals"] == [[10, 11]]
    assert result["u_a"] is result["u_c_raw"] is None
    assert result["u_a_entries"][0]["u_a_value"] is None
    assert result["uncertainty_basis"] == "not_applicable_local_slope_variation"


def test_missing_cell_and_missing_ledger_keep_uncertainty_honest(tmp_path):
    rows = [(x, "" if x == 3 else 0.23 * x + 1 + 0.005 * math.sin(x)) for x in range(15)]
    dataset = _csv(tmp_path / "rtd.csv", ["temperature", "RTD"], rows)
    plan = _plan("temperature", "℃", [("RTD", "kΩ", 14, "linear")])
    result = _run(DockerSandbox(), dataset, tmp_path / "out",
                  build_analysis_plan_compute_script(dataset.name, plan, "3.0", POLICY))
    [channel] = result["channel_results"]
    assert channel["missing_count"] == 1 and channel["fit_n"] == 14
    assert result["u_b"] is None and result["u_b_status"] == "not_evaluated"
    assert channel["u_b"] is None and channel["u_b_status"] == "not_evaluated"
    assert result["uncertainty_basis"] == "regression_standard_error"
    for record in (result, channel):
        assert record["u_c"] is record["u_c_raw"] is record["u_c_formatted"] is None
        assert record["u_c_status"] == "not_evaluated"
        assert record["u_a_raw"] == channel["primary_fit"]["slope_stderr"]
        assert record["u_a_basis"] == "regression_standard_error"
    assert result["primary_quantity"] == "slope" and result["primary_unit"] == "kΩ/℃"


def test_single_flyer_is_retained_and_adjacent_candidates_are_guarded(tmp_path):
    rows = [(i, 3 * i + 200 * (i == 4), 10 * i + 0.025 * (i - 7) ** 2, f"REC-{i:04d}")
            for i in range(15)]
    dataset = _csv(tmp_path / "flyer.csv", ["x", "flyer", "curvature", "record_id"], rows)
    plan = _plan("x", "s", [("flyer", "V", 15, "linear"), ("curvature", "V", 15, "linear")])
    code = build_analysis_plan_compute_script(dataset.name, plan, "3.0", POLICY)
    code += """
x = list(range(250))
y = [2 * i + (100 if i in {18, 19, 140} else 0) for i in x]
kept, diagnostic, _ = _channel_fit_with_grubbs(x, y, list(map(str, x)), "linear", "s", "V",
                                                "per_channel", "x", refit=True)
removed = sorted(set(x) - set(kept))
assert len(removed) == 2 and removed[1] - removed[0] > 1
assert any("adjacent exclusions" in item["reason"] for item in diagnostic["retained_diagnostics"])
"""
    result = _run(DockerSandbox(), dataset, tmp_path / "out", code)
    flyer, curvature = result["channel_results"]
    assert flyer["fit_n"] == curvature["fit_n"] == 15 and result["grubbs_exclusions"] == []
    assert flyer["fit_x_range"] == [0, 14]
    [retained] = flyer["retained_suspect_outliers"]
    [sensitivity] = flyer["sensitivity_comparison"]
    assert retained["label"] == sensitivity["record_id"] == "REC-0004"
    assert sensitivity["with_point"]["u_a"] > sensitivity["without_point"]["u_a"]
    assert sensitivity["without_point"]["primary_param"] == pytest.approx(3)
    assert curvature["retained_suspect_outliers"] == []


def test_builtin_rtd_distinguishes_alpha_from_the_fitted_slope(tmp_path):
    rows = [(i * 5, "℃", 100 + 0.39 * i * 5 + 0.01 * math.sin(i)) for i in range(12)]
    dataset = _csv(tmp_path / "resistance.csv", ["temperature", "temp_unit", "resistance_ohm"], rows)
    plan = _plan("temperature", "℃", [("resistance_ohm", "Ω", 12, "linear")]).model_copy(
        update={"experiment_type": "metal_resistance", "builtin_fast_path": True},
    )
    result = _run(DockerSandbox(), dataset, tmp_path / "out",
                  build_analysis_plan_compute_script(dataset.name, plan, "3.0", POLICY))
    fit = result["channel_results"][0]["primary_fit"]
    coefficient = result["derived_primary"]
    assert fit["slope"] == pytest.approx(0.39, rel=0.001)
    assert coefficient["value"] == fit["slope"] / fit["intercept"]
    assert coefficient["symbol"] == "alpha" and coefficient["unit"] == "℃^-1"
    assert result["primary_unit"] == "℃^-1" and result["u_b"] is None


@pytest.mark.parametrize(("temperature_header", "zero"), [("t/℃", 0.0), ("t/K", 273.15)])
def test_multichannel_rtd_alpha_audit_replay_and_report(tmp_path, temperature_header, zero):
    source = tmp_path / "source"
    source.mkdir()
    names = ["RTD/kΩ", "PTC/Ω", "NTC/kΩ", "Pt1000"]
    temperatures = list(range(-10, 61, 5))
    _csv(source / "thermometry.csv", [temperature_header, *names], [
        (t + zero, 0.1 + 0.00039 * t + 0.000001 * (1, -2, 1)[index % 3],
         3 + t / 10 + max(0, t - 25) ** 2, 10 * math.exp(-0.035 * t), 0.35 * t - 1)
        for index, t in enumerate(temperatures)
    ])
    pipeline = DiscoveryPipeline(tmp_path / "staging", tmp_path / "catalog.json")
    [manifest] = pipeline.run(LocalDirectorySource(source, license="MIT"), DiscoveryQuery(keywords=[]))
    assert manifest.recommended_experiment_type == "multi_sensor_thermometry"
    task = pipeline.to_task_request(manifest, "2026-10-15", input_root=tmp_path / "prepared", auto_format=True)
    llm = Mock()

    def offline_reply(*, sop_step, user_prompt, **_kwargs):
        reply = {}
        if sop_step == SopStep.SOP_01_INTAKE and "probe_summary" in json.loads(user_prompt):
            reply["channel_plans"] = [
                {"channel_name": name, "primary_model": model}
                for name, model in zip(names, ("linear", "piecewise_spline", "exponential_arrhenius", "linear"))
            ]
        elif sop_step == SopStep.SOP_04_REPORT_DRAFT:
            reply["markdown_report"] = (
                "# Thermometry\n\n[V3-CL-05] " + POLICY + "\n\n"
                "| 通道 | $u_A$ | u_b_formatted | 合成 $u_c$ |\n"
                "| --- | --- | --- | --- |\n"
                "| PTC/Ω | `null` | ok | |\n"
                "| RTD/kΩ | 0.00014 | None | 0.00014 |\n\n"
                "来源 | $u_B$\n--- | ---\n仪器台账 | not evaluated (missing instrument ledger)\n"
            )
        elif sop_step == SopStep.SOP_05_AUDIT_VERIFY:
            reply["decision"] = "PASS"
        return reply, LLMCallRecord(model="offline-fixture")

    llm.chat_json.side_effect = offline_reply
    engine = SciGuardEngine(
        llm_client=llm, extra_read_roots=[Path(task.manifest_path).parent], logs_dir=tmp_path / "logs",
        outputs_dir=tmp_path / "out",
    )
    run = engine.run_task(task.model_copy(update={"include_security_rule_fixtures": False}))
    assert run.final_state == TaskState.COMPLETED, run.audit_details
    out = Path(run.output_dir)
    compute = json.loads((out / "compute_result.json").read_text(encoding="utf-8"))
    by_channel = {entry["channel_name"]: entry for entry in compute["channel_results"]}
    rtd = by_channel["RTD/kΩ"]
    alpha = rtd["derived_alpha"]
    assert compute["derived_alpha"] == {"RTD/kΩ": alpha}
    assert "nonpositive or near zero" in by_channel["Pt1000"]["derived_alpha_warning"]
    assert "derived_alpha" not in by_channel["PTC/Ω"]
    assert "derived_alpha" not in by_channel["NTC/kΩ"]
    assert alpha["value_raw"] == pytest.approx(0.003900, abs=1e-8)
    assert alpha["u_c"] is None and alpha["u_c_status"] == "not_evaluated"
    assert alpha["unit"] == "℃^-1" and alpha["formula"] == "m / R_0" and alpha["symbol"] == "alpha"
    fit = rtd["primary_fit"]
    m = fit["slope"]
    r0 = m * zero + fit["intercept"]
    covariance = -(sum(temperatures) / len(temperatures)) * fit["slope_stderr"] ** 2
    assert alpha["r0_value"] == pytest.approx(r0)
    assert alpha["slope_r0_covariance"] == pytest.approx(covariance, rel=1e-9, abs=0)
    variance = (alpha["slope_stderr"] / m) ** 2 + (alpha["r0_stderr"] / r0) ** 2 - 2 * covariance / (m * r0)
    assert alpha["u_a_raw"] == pytest.approx(abs(alpha["value_raw"]) * math.sqrt(variance), rel=1e-9, abs=0)
    assert run.audit_details["independent_verify"]["checks"]["verified_derived_alpha"] == {"RTD/kΩ": alpha}
    replayed = run.audit_details["clean_room_replay"]["primary_values"]
    assert replayed["alpha:RTD/kΩ"] == alpha["value_raw"]
    assert replayed["alpha_u_a:RTD/kΩ"] == alpha["u_a_raw"]

    report = (out / "report_draft.md").read_text(encoding="utf-8")
    assert f"{alpha['formatted']} ℃^-1" in report
    assert "| PTC/Ω | N/A | N/A | N/A |" in report
    assert f"| RTD/kΩ | {rtd['u_a_formatted']} | N/A | N/A |" in report
    assert "| RTD/kΩ | 0.00014 |" not in report
    assert "仪器台账 | N/A" in report
    assert "![Raw Fit Residuals](fit_residuals.png)" in report
    assert "![Standardized Residuals](standardized_residuals.png)" in report
    assert "曲线经过平滑预处理" in report and "最大局部相对误差" in report
    assert "Local smoothing deviation screen" in report
    assert "| N/A | N/A | N/A | not_applicable_local_slope_variation；not evaluated (missing instrument ledger)" in report
    ptc_details = next(line for line in report.splitlines() if "`PTC/Ω` | `all_points`" in line)
    assert "| `N/A` |" in ptc_details and "not_applicable_local_slope_variation" in ptc_details
    assert "| ok |" not in report and "| `ok` |" not in report and "| `null` |" not in report

    if zero == 0:
        plan = AnalysisPlan.model_validate(json.loads((out / "analysis_plan.json").read_text(encoding="utf-8"))["plan"])
        dataset = out / "normalized_dataset.csv"
        audit = build_analysis_plan_audit_script(dataset.name, plan, "3.0", POLICY, versioned=True)
        draft = out / "report_draft.md"
        draft.write_text(report + "\nRTD u_c(α) = 0.001 ℃⁻¹.\n", encoding="utf-8")
        assert any("RTD u_c(α) = 0.001" in item.actual and item.fault_layer == "rendering"
                   for item in audit_typed_report(out))
        draft.write_text(report, encoding="utf-8")
        # Preserve the top/channel agreement while tampering with the derived value.
        alpha["value_raw"] *= 2
        compute["derived_alpha"]["RTD/kΩ"] = alpha
        (out / "compute_result.json").write_text(json.dumps(compute), encoding="utf-8")
        hard = _run(engine.gateway.sandbox, dataset, out, audit, audit=True)["hard_failures"]
        assert "Channel 'RTD/kΩ' derived_alpha differs from independent recomputation" in hard
        assert "Top-level derived_alpha differs from independent recomputation" in hard
        with pytest.raises(ValueError, match="primary values differ.*alpha:RTD"):
            verify_clean_room_replay(out, engine.gateway.sandbox)


def test_delivery_replays_offline_and_fails_closed_without_provenance(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    engine = SciGuardEngine(
        llm_client=Mock(), extra_read_roots=[inputs], logs_dir=tmp_path / "logs",
        outputs_dir=tmp_path / "outputs",
    )
    raw = inputs / "multilingual.csv"
    raw.write_text("t/℃,LM35/mV\n0,1\n\n1,3\n2,5.01\n3,7\n4,9\n5,11\n6,13\n", encoding="utf-8")
    mapping = FormatMappingPlan(
        source_path=str(raw), target_schema="generic_physics", instrument_metadata_policy=POLICY,
        column_mapping={"t/℃": "temperature", "LM35/mV": "LM35/mV"},
        derived_columns={"record_id": {"source": "sequence", "width": 4}},
    )
    exported = execute_format_mapping(
        engine.gateway, mapping, FormatValidationResult(plan_sha256=mapping.compute_sha256(), decision="APPROVED"),
        tmp_path / "outputs" / "format",
    )

    def offline_reply(*, sop_step, **_kwargs):
        reply = {}
        if sop_step == SopStep.SOP_04_REPORT_DRAFT:
            reply = {"markdown_report": "# Synthetic sensor\n\n[V3-CL-05] LM35/mV\n\n" + POLICY}
        elif sop_step == SopStep.SOP_05_AUDIT_VERIFY:
            reply = {"decision": "PASS"}
        return reply, LLMCallRecord(model="offline-fixture")

    engine.llm.chat_json.side_effect = offline_reply
    run = engine.run_task(TaskRequest(
        title="Synthetic sensor", experiment_type="generic_physics", experiment_date="2026-10-15",
        dataset_path=exported.exported_csv_path, instrument_metadata_policy=POLICY, manifest_path=exported.manifest_path,
        include_security_rule_fixtures=False,
    ))
    assert run.final_state == TaskState.COMPLETED, run.audit_details
    delivery = Path(run.output_dir)
    assert run.audit_details["clean_room_replay"]["exit_code"] == 0
    provenance = delivery / "row_mapping.json"
    raw_mapping = provenance.read_text(encoding="utf-8")
    data = json.loads(raw_mapping)
    assert data["source_to_target"]["t/℃"] == "temperature"
    assert data["records"][1] == {
        "record_id": "REC-0002", "source_row_number": 4, "original_x_value": "1", "normalized_x_value": "1",
    }
    data["records"].pop()
    provenance.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="row mapping is incomplete"):
        verify_clean_room_replay(delivery, engine.gateway.sandbox)
    provenance.write_text(raw_mapping, encoding="utf-8")
    script = delivery / "compute_script.py"
    raw_script = script.read_text(encoding="utf-8")
    script.write_text(raw_script + '\ninput_path = "Z:/host_only/source.csv"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="hard-coded host path"):
        verify_clean_room_replay(delivery, engine.gateway.sandbox)
    script.write_text(raw_script, encoding="utf-8")
    data = json.loads(raw_mapping)
    data["source_to_target"]["t/℃"] = "broken_header"
    provenance.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="column mapping differ"):
        verify_clean_room_replay(delivery, engine.gateway.sandbox)
    provenance.write_text(raw_mapping, encoding="utf-8")
    (delivery / "normalized_dataset.csv").unlink()
    with pytest.raises(ValueError, match="normalized_dataset.csv"):
        verify_clean_room_replay(delivery, engine.gateway.sandbox)


def test_independent_audit_rejects_wrong_residual_label_and_ranking(tmp_path):
    rows = [(i, 2 * i + 0.1 * math.sin(i), 2 * i + 0.5 * math.sin(i)) for i in range(18)]
    dataset = _csv(tmp_path / "rank.csv", ["x", "Precise", "Noisy"], rows)
    plan = _plan("x", "s", [("Precise", "V", 18, "linear"), ("Noisy", "V", 18, "linear")])
    sandbox = DockerSandbox()
    output = tmp_path / "out"
    args = dataset.name, plan, "3.0", POLICY
    result = _run(sandbox, dataset, output, build_analysis_plan_compute_script(*args))
    assert result["plot_annotations"][0]["residual_plot"]["ylabel"] == "Raw Residuals (y - y_hat) [V]"
    audit = build_analysis_plan_audit_script(*args)
    prefix = f"Mode: Generic Physics (Statistical & Integrity Audit)\n{POLICY} [V3-CL-05]\nPrecise, Noisy.\n"
    report = output / "report_draft.md"
    report.write_text(prefix + "![Standardized Residuals](fit_residuals.png)\n"
                      "Noisy is the best linear channel and has the lowest linear LOOCV RMSE.", encoding="utf-8")
    hard = _run(sandbox, dataset, output, audit, audit=True)["hard_failures"]
    assert any("standardized residuals" in message for message in hard)
    assert any("R² ranking mismatch" in message and "'Noisy' ranks #2" in message for message in hard)
    assert any("LOOCV RMSE ranking mismatch" in message for message in hard)
    report.write_text(prefix + "![Raw Residuals (y - y_hat)](fit_residuals.png)\n"
                      "Precise has the highest R^2 and the lowest linear LOOCV RMSE.", encoding="utf-8")
    assert _run(sandbox, dataset, output, audit, audit=True)["hard_failures"] == []
    report.write_text(prefix + "各通道拟合残差与标准化残差组合图见 fit_residuals.png（原始残差 y - y_hat）"
                      "与 standardized_residuals.png（无量纲标准化残差）。", encoding="utf-8")
    assert _run(sandbox, dataset, output, audit, audit=True)["hard_failures"] == []
    report.write_text(prefix + "fit_residuals.png（标准化残差）与 standardized_residuals.png（无量纲标准化残差）。",
                      encoding="utf-8")
    assert any("raw residual plot" in failure for failure in _run(sandbox, dataset, output, audit, audit=True)["hard_failures"])
    (output / "standardized_residuals.png").unlink()
    report.write_text(prefix + "![Residuals](fit_residuals.png)\nThe residual plot displays standardized residuals.",
                      encoding="utf-8")
    assert any("raw residual plot" in failure for failure in _run(sandbox, dataset, output, audit, audit=True)["hard_failures"])



def test_inverse_temperature_curvature_uses_original_response_loocv(tmp_path):
    from statistics import linear_regression

    rows = [(t, math.exp(2 + 4200 * inv_t + 9e6 * inv_t**2))
            for t in range(-10, 71, 5) for inv_t in [1 / (t + 273.15) - 1 / 298.15]]
    dataset = _csv(tmp_path / "inverse_temperature.csv", ["t/℃", "Resistance/Ω"], rows)
    engine = SciGuardEngine(extra_read_roots=[tmp_path], prepare_only=True)
    [probe] = probe_dataset_modeling_features(engine.gateway, Role.L1_ORCHESTRATOR, dataset)["channels"]
    x = [1 / (t + 273.15) for t, _ in rows]
    y = [value for _, value in rows]
    z = list(map(math.log, y))
    errors = []
    for i, value in enumerate(y):
        m, b = linear_regression(x[:i] + x[i + 1:], z[:i] + z[i + 1:])
        errors.append(value - math.exp(m * x[i] + b))
    expected = math.hypot(*errors) / math.sqrt(len(y))
    plan = _plan("t/℃", "℃", [("Resistance/Ω", "Ω", len(rows), "exponential_arrhenius")])
    code = build_analysis_plan_compute_script(dataset.name, plan, "3.0", POLICY)
    [channel] = _run(DockerSandbox(), dataset, tmp_path / "out", code)["channel_results"]
    for evidence in (probe, channel["primary_fit"]):
        assert evidence["comparison_metric"] == "same_scale_loocv_rmse"
        assert evidence["constant_b_same_scale_loocv_rmse"] == pytest.approx(expected, rel=1e-11)
        assert evidence["quadratic_inv_t_same_scale_loocv_rmse"] < 1e-9
        assert evidence["model_approximation_status"] == "first_order_constant_b_approximation"
        assert evidence["inv_t_curvature"]["detected"]
        scores = evidence["model_comparison"]["constant_b"]
        assert scores["raw_scale_r2"] != scores["fit_space_r2"]


def test_strict_instrument_ledger_produces_combined_uncertainty(tmp_path):
    rows = [(i, "℃", 100 + 0.39 * i + 0.01 * math.sin(i), "RTD-reference", f"R{i}") for i in range(12)]
    dataset = _csv(tmp_path / "ledger.csv",
                   ["temperature", "temp_unit", "resistance_ohm", "device_id", "record_id"], rows)
    plan = _plan("temperature", "℃", [("resistance_ohm", "Ω", 12, "linear")]).model_copy(
        update={"experiment_type": "metal_resistance", "builtin_fast_path": True},
    )
    instruments = {"RTD-reference": {"delta_instr": 0.08}}
    args = dataset.name, plan, "3.0", "strict_ledger"
    result = _run(DockerSandbox(), dataset, tmp_path / "out",
                  build_analysis_plan_compute_script(*args, instruments=instruments))
    assert result["u_b"] > 0 and result["u_b_status"] == "evaluated"
    assert result["u_c"] == pytest.approx(math.hypot(result["u_a"], result["u_b"]))
    assert result["u_c_status"] == "evaluated" and result["u_c_formatted"]


def test_smoothing_errors_and_dual_residual_figures_survive_replay(tmp_path):
    rows = [(t, r) for t, r in enumerate((0, 2, 4, 6, 50, 100, 170))]
    dataset = _csv(tmp_path / "breakpoint.csv", ["x", "PTC"], rows)
    plan = _plan("x", "s", [("PTC", "Ω", len(rows), "piecewise_spline")])
    output = tmp_path / "delivery"
    output.mkdir()
    export_replay_input(output, dataset, "x")
    args = "normalized_dataset.csv", plan, "3.0", POLICY
    sandbox = DockerSandbox()
    code = build_analysis_plan_compute_script(*args)
    (output / "compute_script.py").write_text(code, encoding="utf-8")
    result = _run(sandbox, output / args[0], output, code)
    [channel] = result["channel_results"]
    assert channel["outlier_method"] == "local_smoothing_screen"
    assert channel["smoothing_applied"] is True
    summary = channel["local_error_summary"]
    assert summary["worst_point_x"] == 3
    assert summary["worst_point_record_id"] == "REC-0004"
    assert summary["worst_point_observed_y"] == 6
    assert summary["worst_point_predicted_y"] == 16.5
    assert summary["max_rel_error_pct"] == summary["signed_rel_error_pct"] == 175.0
    assert summary["max_abs_error"] == 10.5 and summary["zero_observed_count"] == 1
    for plot in ("fit_residuals.png", "standardized_residuals.png"):
        assert (output / plot).stat().st_size > 1024
    assert verify_clean_room_replay(output, sandbox)["status"] == "passed"
    report = output / "report_draft.md"
    report.write_text(f"Mode: Generic Physics (Statistical & Integrity Audit)\n{POLICY} [V3-CL-05]\n"
                      "PTC used two-sided Grubbs.\n![Raw Fit Residuals](fit_residuals.png)", encoding="utf-8")
    audit = build_analysis_plan_audit_script(*args)
    hard = _run(sandbox, output / args[0], output, audit, audit=True)["hard_failures"]
    assert any("PTC: report claims Grubbs" in issue and "Local smoothing" in issue for issue in hard)
    summary["max_rel_error_pct"] -= 1
    (output / "compute_result.json").write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="local error summaries differ"):
        verify_clean_room_replay(output, sandbox)


def _explicit_inverse_cv(pairs):
    errors = []
    for index, (x, y) in enumerate(pairs):
        slope, intercept = linear_regression(*zip(*(pairs[:index] + pairs[index + 1:])))
        errors.append(((y - intercept) / slope - x) ** 2)
    return math.sqrt(math.fsum(errors) / len(errors))


def test_cross_unit_inverse_loocv_matches_host_probe_and_clean_room(tmp_path):
    names = ["RTD/kΩ", "热电偶/mV", "AD590/V", "LM35/mV"]
    rows = [(x, 1 + 0.004 * x + 0.0002 * math.sin(x), 4 * x + math.sin(x),
             2.7 + 0.01 * x + 0.004 * math.sin(x), "" if i in {3, 9} else 10 * x + math.cos(x))
            for i, x in enumerate(range(10, 91, 5))]
    dataset = _csv(tmp_path / "temperature.csv", ["T/℃", *names], rows)
    plan = _plan("T/℃", "℃", [(name, name.partition("/")[2], size, "linear")
                               for name, size in zip(names, (17, 17, 17, 15))])
    output = tmp_path / "delivery"
    output.mkdir()
    export_replay_input(output, dataset, "T/℃")
    args = "normalized_dataset.csv", plan, "3.0", POLICY
    code = build_analysis_plan_compute_script(*args)
    (output / "compute_script.py").write_text(code, encoding="utf-8")
    sandbox = DockerSandbox()
    result = _run(sandbox, output / args[0], output, code)
    rank = result["cross_channel_linear_ranking"]
    assert rank["output_units_homogeneous"] is False
    assert rank["ranking_metric"] == "input_referred_loocv_rmse"
    assert rank["input_unit"] == "℃" and rank["common_domain_count"] == 17
    assert rank["common_domain_range"] == [10, 90]
    assert [(row["channel"], row["observed_input_count"]) for row in rank["excluded_incomplete_channels"]] == [(names[3], 15)]
    assert [row["channel"] for row in rank["ranked_channels"]] == names[:3]

    engine = SciGuardEngine(extra_read_roots=[tmp_path], prepare_only=True)
    probe = probe_dataset_modeling_features(engine.gateway, Role.L1_ORCHESTRATOR, dataset)["channels"]
    expected = {name: _explicit_inverse_cv([(row[0], row[i]) for row in rows if row[i] != ""])
                for i, name in enumerate(names, 1)}
    for runtime, host in zip(result["channel_results"], probe):
        name = runtime["channel_name"]
        assert runtime["input_unit"] == host["input_unit"] == "℃"
        assert runtime["input_referred_loocv_rmse"] == host["input_referred_loocv_rmse"] == pytest.approx(expected[name], abs=1e-12)
    for record in rank["ranked_channels"]:
        assert record["common_domain_input_referred_loocv_rmse"] == pytest.approx(expected[record["channel"]], abs=1e-12)
    replay = verify_clean_room_replay(output, sandbox)
    for channel in result["channel_results"]:
        assert replay["primary_values"][f"input_referred_loocv_rmse:{channel['channel_name']}"] == channel["input_referred_loocv_rmse"]

    prefix = f"Mode: Generic Physics (Statistical & Integrity Audit)\n{POLICY} [V3-CL-05]\n![Raw](fit_residuals.png)\n"
    draft = output / "report_draft.md"
    ranking_text = ReportAgent._render_linear_ranking(rank)
    assert "17 个输入点" in ranking_text and "10–90 ℃" in ranking_text
    draft.write_text(prefix + ranking_text, encoding="utf-8")
    audit = build_analysis_plan_audit_script(*args)
    assert _run(sandbox, output / args[0], output, audit, audit=True)["hard_failures"] == []
    draft.write_text(prefix + ranking_text + "\n热电偶/mV 为最佳线性通道（输出 LOOCV RMSE 最低）。", encoding="utf-8")
    hard = _run(sandbox, output / args[0], output, audit, audit=True)["hard_failures"]
    assert any("heterogeneous output units" in failure for failure in hard)
    assert any("input-referred LOOCV RMSE ranking mismatch" in failure for failure in hard)
    rank["ranked_channels"][0]["common_domain_input_referred_loocv_rmse"] += 1
    (output / "compute_result.json").write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="cross_channel_linear_ranking differs"):
        verify_clean_room_replay(output, sandbox)


def test_inverse_loocv_guards_a_zero_fold_slope_and_is_invariant_under_rescaling():
    invalid = input_referred_loocv_fields([0, 1, 2, 3], [2, 2, 2, 6], "℃")
    assert invalid["input_referred_loocv_rmse"] is None and "slope" in invalid["input_referred_loocv_warning"]
    x = [0, 1, 3, 8, 9]
    y = [0.149, 0.137, 0.115, 0.067, 0.061]
    original = input_referred_loocv_fields(x, y, "℃")["input_referred_loocv_rmse"]
    scaled = input_referred_loocv_fields(x, [1000 * v for v in y], "℃")["input_referred_loocv_rmse"]
    assert original == pytest.approx(scaled, abs=1e-12)
    assert original == pytest.approx(_explicit_inverse_cv(list(zip(x, y))), abs=1e-12)


def test_outlier_clause_deviation_and_observed_residual_fields(tmp_path):
    names = ["AD590/V", "PTC/Ω", "NTC/kΩ"]
    rows = [(x, 2.613 if x == 0 else 2.638 + 0.009 * x + 0.0001 * math.sin(x),
             1 + x + max(0, x - 5) ** 3, math.exp(0.04 * x) * (0.2 if x == 0 else 1), f"REC-{x + 1:02d}")
            for x in range(17)]
    dataset = _csv(tmp_path / "outlier.csv", ["T", *names, "record_id"], rows)
    plan = _plan("T", "℃", list(zip(names, ("V", "Ω", "kΩ"), (17, 17, 17),
                                         ("linear", "piecewise_spline", "exponential_decay_growth"))))
    rule = {"clauses": [{"clause_id": "V3-CL-02", "rule_summary": "必须使用双侧格拉布斯检验"}]}
    args = dataset.name, plan, "3.0", POLICY
    sandbox = DockerSandbox()
    output = tmp_path / "out"
    result = _run(sandbox, dataset, output, build_analysis_plan_compute_script(*args, rule_bundle=rule))
    (output / "rule_bundle.json").write_text(json.dumps(rule), encoding="utf-8")
    ad590, ptc, ntc = result["channel_results"]
    for channel, method in ((ad590, "externally_studentized_residual_bonferroni"), (ptc, "local_smoothing_screen"),
                            (ntc, "externally_studentized_residual_bonferroni")):
        [record] = channel["clause_deviation"]
        assert {"channel_name": channel["channel_name"], **record} in result["clause_deviation"]
        assert record["clause_id"] == "V3-CL-02" and record["prescribed_method"] == "two_sided_grubbs"
        assert record["actual_method"] == method and record["deviation_status"] == "documented_deviation" and record["rationale"]
    [observed] = ad590["grubbs_check"]["outliers"]
    [retained] = ad590["retained_suspect_outliers"]
    [sensitivity] = ad590["sensitivity_comparison"]
    for record in (observed, retained, sensitivity):
        assert record["unit"] == "V" and record["observed_value"] == 2.613 and "value" not in record
        assert record["residual"] < 0
        assert record["residual"] == pytest.approx(2.613 - record["predicted_value"])
    [transformed] = ntc["grubbs_check"]["outliers"]
    assert transformed["fit_space"] == "ln(y)" and transformed["fit_space_residual"] < 0
    assert transformed["fit_space_residual"] != transformed["residual"]
    appendix = ReportAgent._render_outlier_details(result)
    assert "| Prescribed Method | Actual Method | Rationale |" in appendix
    assert "| Observed Value | Predicted Value | Residual | Unit |" in appendix
    assert f"| `AD590/V` | `REC-01` | 2.613 | {observed['predicted_value']:.9g} | {observed['residual']:+.9g} | V |" in appendix
    prefix = f"Mode: Generic Physics (Statistical & Integrity Audit)\n{POLICY} [V3-CL-05]\n![Raw](fit_residuals.png)\n"
    (output / "report_draft.md").write_text(prefix + appendix, encoding="utf-8")
    audit = build_analysis_plan_audit_script(*args)
    assert _run(sandbox, dataset, output, audit, audit=True)["hard_failures"] == []
    disclosed = (prefix + appendix + "\n\n未执行 Grubbs，实际采用学生化残差。\n"
                 "Departing from V3-CL-02 two-sided Grubbs, externally studentized residuals with Bonferroni correction were applied.\n"
                 "| Channel | Clause | Prescribed | Actual |\n| --- | --- | --- | --- |\n"
                 "| PTC/Ω | V3-CL-02 | Two-sided Grubbs | local_smoothing_screen |\n")
    (output / "report_draft.md").write_text(disclosed, encoding="utf-8")
    assert _run(sandbox, dataset, output, audit, audit=True)["hard_failures"] == []
    (output / "report_draft.md").write_text(disclosed + "\nOutliers were tested using two-sided Grubbs test.\n", encoding="utf-8")
    assert any("claims Grubbs without specifying the channels" in issue
               for issue in _run(sandbox, dataset, output, audit, audit=True)["hard_failures"])
