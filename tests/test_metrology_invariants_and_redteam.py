"""Offline synthetic traps for fit diagnostics and the delivery gate."""

import csv
import json
import math
from pathlib import Path
from unittest.mock import Mock

import pytest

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
from sciguard.metrology.modeling_probe import probe_dataset_modeling_features
from sciguard.metrology.replay import verify_clean_room_replay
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
    assert result["u_c_raw"] == channel["primary_fit"]["slope_stderr"]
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
