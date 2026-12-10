"""Offline verification of spectral routing, metrology and the Docker audit."""

from __future__ import annotations

import csv
import json
import math
import random
from collections.abc import Iterable
from pathlib import Path
from unittest.mock import Mock

import pytest

from sciguard.agents.modeling_planner import ModelingPlannerAgent, validate_analysis_plan
from sciguard.agents.report_agent import ReportAgent
from sciguard.kernel.config import PROJECT_ROOT, Settings
from sciguard.kernel.engine import SciGuardEngine
from sciguard.kernel.llm_client import LLMCallRecord
from sciguard.kernel.sandbox import DockerSandbox, format_stderr_excerpt
from sciguard.kernel.schemas import Role, SopStep, TaskRequest, TaskState
from sciguard.metrology.analysis_plan_runtime import (
    build_analysis_plan_audit_script,
    build_analysis_plan_compute_script,
)
from sciguard.metrology.metrology import derive_parameter_unit, primary_uncertainty_dimension_failures
from sciguard.metrology.modeling_probe import probe_dataset_modeling_features

PEAKS = [(720, 9, 7), (788, 6, 11), (867, 4, 15)]  # (center, height, FWHM)
POLICY = "data_only_no_ledger"


def _write_rows(path: Path, header: list[str], rows: Iterable[Iterable[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _lorentzian_mix(x: float) -> float:
    return sum(height / (1 + (2 * (x - center) / width) ** 2) for center, height, width in PEAKS)


def test_probe_routes_oscillation_kinetics_and_spectrum_separately(tmp_path: Path) -> None:
    engine = SciGuardEngine(prepare_only=True, extra_read_roots=[tmp_path])
    cases = [
        ("pendulum", "Time (s)", "Angle (degrees)", range(601),
         lambda i: (i / 50, 8 * math.exp(-i / 1500) * math.cos(math.tau * i / 61.5))),
        ("calorimetry", "Time (h)", "Heat flow (mW/g)", range(601),
         lambda i: (i / 25, 8 * math.exp((i / 25 - 8) / (1.5 if i / 25 < 8 else -4)))),
        ("spectrum", "Raman shift (cm-1)", "Centre (mV)", range(600, -1, -1),
         lambda i: (675 + i * 0.4, 1 + 0.004 * i + _lorentzian_mix(675 + i * 0.4))),
    ]
    flags = ["is_oscillatory_candidate", "is_unimodal_peak_candidate", "is_multi_peak_spectrum_candidate"]
    for selected, (name, x_label, y_label, indices, row) in enumerate(cases):
        path = tmp_path / f"{name}.csv"
        _write_rows(path, [x_label, y_label], (row(i) for i in indices))
        probe = probe_dataset_modeling_features(engine.gateway, Role.L1_ORCHESTRATOR, path)
        [features] = probe["channels"]
        assert [features[flag] for flag in flags] == [index == selected for index in range(3)]
        if name == "spectrum":
            assert features["detected_peak_count"] == 3
            assert math.isfinite(features["baseline_estimate"])
            assert [peak["x"] for peak in features["top_peaks_preview"]] == pytest.approx(
                [peak[0] for peak in PEAKS], abs=0.5,
            )
            assert all(peak["prominence"] > 0 for peak in features["top_peaks_preview"])
    assert derive_parameter_unit("multi_peak_spectrum", "", "mV") == ("dimensionless", [])
    path = tmp_path / "oscillation_without_units.csv"
    _write_rows(path, ["Sample", "Signal"], ((i, math.cos(math.tau * i / 60)) for i in range(601)))
    probe = probe_dataset_modeling_features(engine.gateway, Role.L1_ORCHESTRATOR, path)
    assert probe["channels"][0]["has_regular_zero_crossings"]
    assert not probe["channels"][0]["is_multi_peak_spectrum_candidate"]


def test_multichannel_lorentzian_fit_and_independent_audit_in_docker(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    dataset = tmp_path / "synthetic_raman.csv"
    names = ["Centre (mV)", "Edge (mV)"]
    n = 601
    rows = []
    for i in range(n):
        x = 675 + i * 0.4 + 0.07 * math.sin(i * 1.2)
        signal = _lorentzian_mix(x)
        baseline = 1 + 0.004 * (x - 675)
        noise = 0.018 * math.cos(i * 1.8)
        weak_peak = 0.47 * math.exp(-((x - 825) / 0.7) ** 2)
        spike = 9.0 if i == 501 else 0.0
        rows.append([x, baseline + signal + noise + spike + weak_peak,
                     2 * baseline + 0.8 * signal - noise, f"R{i}"])
    random.Random(13).shuffle(rows)
    _write_rows(dataset, ["Raman shift (cm-1)", *names, "record_id"], rows)
    engine = SciGuardEngine(prepare_only=True, extra_read_roots=[tmp_path])
    probe = probe_dataset_modeling_features(engine.gateway, Role.L1_ORCHESTRATOR, dataset)
    plan = ModelingPlannerAgent._coerce_plan_from_llm({
        "plot_strategy": "grouped_by_unit",
        "channel_plans": [{"channel_name": name, "primary_model": "polynomial_deg3"} for name in names],
    }, "generic_physics", probe)
    assert validate_analysis_plan(plan, probe).valid
    assert [ch.primary_model for ch in plan.channel_plans] == ["multi_peak_spectrum"] * 2
    assert plan.plot_strategy == "multi_subplot_per_channel"
    wrong_model = plan.channel_plans[0].model_copy(update={"primary_model": "polynomial_deg3"})
    invalid = validate_analysis_plan(plan.model_copy(update={"channel_plans": [wrong_model, plan.channel_plans[1]]}), probe)
    assert not invalid.valid and any("requires multi_peak_spectrum" in error for error in invalid.errors)

    out = tmp_path / "out"
    sandbox = DockerSandbox()
    args = (dataset.name, plan, "3.0", POLICY)
    compute = build_analysis_plan_compute_script(*args)
    compute += """
# Force the joint optimizer to fail so the local-window path runs inside Docker as well.
from unittest.mock import patch

curve_fit = optimize.curve_fit
def fail_joint(func, *args, **kwargs):
    if func is _lorentzian_sum:
        raise RuntimeError("simulated non-convergence")
    return curve_fit(func, *args, **kwargs)

with patch.object(optimize, "curve_fit", side_effect=fail_joint):
    ch = channel_results_full[0]
    fallback_fit = fit_channel_model(ch["px"], ch["py"], "multi_peak_spectrum")
    assert fallback_fit["status"] == "ok" and fallback_fit["fit_method"] == "local_windows"
    assert abs(fallback_fit["dominant_peak_position"] - 720) < 0.5
    assert fallback_fit["primary_unit"] == fallback_fit["u_a_unit"] == fallback_fit["u_c_unit"] == "dimensionless"
"""
    run = sandbox.run_python(compute, dataset.parent, out, timeout_sec=60)
    assert run.success, format_stderr_excerpt(run.stderr)
    result_path = out / "compute_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert primary_uncertainty_dimension_failures(result) == []
    assert result["primary_unit"] == result["u_a_unit"] == result["u_c_unit"] == "cm-1"
    assert result["primary_value_raw"] == pytest.approx(720, abs=0.06)
    assert result["u_a_raw"] > 0
    assert result["u_c_raw"] is None and result["u_c_status"] == "not_evaluated"
    for channel, scale in zip(result["channel_results"], (1, 0.8)):
        fit = channel["primary_fit"]
        assert fit["fit_method"] == "joint"
        assert fit["r2"] > 0.94 and fit["rmse"] > 0
        assert len(fit["residuals"]) == n
        assert fit["residual_record_ids"] == [row[-1] for row in rows]
        assert fit["u_a_value"] == fit["peaks"][0]["peak_position_stderr"] > 0
        assert len(fit["peaks"]) == 3
        dominant = fit["peaks"][0]
        for field in ("peak_position", "peak_height", "peak_area", "fwhm"):
            assert fit[f"dominant_{field if field.startswith('peak_') else 'peak_fwhm'}"] == dominant[field]
        assert channel["dominant_peak_fwhm"] == dominant["fwhm"] and channel["fwhm_unit"] == "cm-1"
        assert channel["dominant_peak_position"] == dominant["peak_position"]
        assert channel["dominant_peak_height"] == dominant["peak_height"]
        assert channel["dominant_peak_area"] == dominant["peak_area"]
        for observed, (center, height, width) in zip(fit["peaks"], PEAKS):
            assert observed["peak_position"] == pytest.approx(center, abs=0.06)
            assert observed["peak_position_unit"] == observed["fwhm_unit"] == "cm-1"
            assert observed["peak_height"] == pytest.approx(height * scale, rel=0.01)
            assert observed["peak_height_unit"] == "mV"
            assert observed["fwhm"] == pytest.approx(width, rel=0.01)
            assert observed["fwhm_stderr"] > 0
            assert observed["peak_area"] == pytest.approx(math.pi * height * scale * width / 2, rel=0.01)
            assert observed["peak_area_unit"] == "mV*cm-1"
        check = channel["grubbs_check"]
        assert check["applicable"] and check["grubbs_target"] == "regression_residuals"
        assert check["sample_size_regime"] == "large_sample_gt_30"
        with capsys.disabled():
            print(channel["channel_name"], [(p["peak_position"], p["fwhm"]) for p in fit["peaks"]], fit["r2"])
    check = result["channel_results"][0]["grubbs_check"]
    assert [outlier["label"] for outlier in check["outliers"]] == ["R501"]
    assert [outlier["n"] for outlier in check["outliers"]] == [n]
    assert all(outlier["G"] > outlier["G_crit"] and outlier["excluded"] for outlier in check["outliers"])
    assert check["final_test"]["n"] == n - 1
    remaining = check["final_test"]["outliers"][0]
    assert remaining["G"] > remaining["G_crit"]
    assert min(abs(row[0] - 825) for row in rows if row[-1] == remaining["label"]) < 1
    summary = result["grubbs_summary"]["Centre (mV)"]
    assert summary["removal_capped"] and summary["removal_cap_limit"] == 1
    assert "secondary peaks" in summary["remaining_residual_warning"]
    assert [c["fit_n"] for c in result["channel_results"]] == [n - 1, n]
    assert [c["primary_fit"]["valid_n"] for c in result["channel_results"]] == [n - 1, n]
    assert result["grubbs_exclusions"] == check["outliers"]
    assert len(result["plot_annotations"]) == 2
    assert all(a["residual_subplot"] and a["residual_plot_file"] == "fit_residuals.png"
               and "FWHM=" in a["param_box"] for a in result["plot_annotations"])
    assert (out / "fit_residuals.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    (out / "report_draft.md").write_text(
        f"Mode: Generic Physics (Statistical & Integrity Audit)\n{POLICY} [V3-CL-05]\n"
        f"![Residuals](fit_residuals.png)\n{', '.join(names)}\n", encoding="utf-8",
    )
    audit = build_analysis_plan_audit_script(*args)

    def audit_result():
        run = sandbox.run_python(audit, dataset.parent, out, timeout_sec=60, read_only_output=True)
        assert run.success, format_stderr_excerpt(run.stderr)
        return json.loads(run.stdout.strip().splitlines()[-1])

    verified = audit_result()
    assert verified["hard_failures"] == []
    assert verified["checks"]["expected_primary_formatted"] == result["primary_value_formatted"]
    assert verified["checks"]["verified_grubbs_exclusions"] == result["grubbs_exclusions"]
    result["channel_results"][0]["primary_fit"]["peaks"][0]["fwhm_unit"] = "mV"
    result["channel_results"][0]["dominant_peak_fwhm"] = 999
    summary["removal_capped"] = False
    result["grubbs_exclusions"] = []
    result_path.write_text(json.dumps(result), encoding="utf-8")
    failures = audit_result()["hard_failures"]
    assert any("multi_peak_spectrum peaks differs" in failure for failure in failures)
    assert any("spectral summary dominant_peak_fwhm" in failure for failure in failures)
    assert any("Grubbs cap summary" in failure for failure in failures)
    assert "Grubbs exclusions differ from independent recomputation" in failures


def test_rev_one_spectrum_engine_audits_exclusions_without_rework(tmp_path: Path) -> None:
    in_dir = tmp_path / "input"
    in_dir.mkdir()
    dataset = in_dir / "spectrum.csv"
    fixture = PROJECT_ROOT / "benchmarks/sample_datasets/spectrum_dev.csv"
    with fixture.open(encoding="utf-8", newline="") as stream:
        header, *rows = csv.reader(stream)
    row = rows[160]
    outlier_id = row[0]
    row[3] = str(float(row[3]) + 9.0)
    _write_rows(dataset, header, rows)

    llm = Mock()

    def offline_reply(**kwargs):
        step = kwargs["sop_step"]
        response = {}
        if step == SopStep.SOP_04_REPORT_DRAFT:
            payload = json.loads(kwargs["user_prompt"])
            assert set(payload) == {"observations"}
            assert {"Dominant peak position", "FWHM"} <= {item["metric"] for item in payload["observations"]}
            response["interpretations"] = [{"observation_id": payload["observations"][0]["observation_id"],
                                            "interpretation": None}]
        elif step == SopStep.SOP_05_AUDIT_VERIFY:
            payload = json.loads(kwargs["user_prompt"])
            independent = payload["independent_verify"]
            assert independent["hard_failures"] == []
            assert independent["checks"]["verified_grubbs_exclusions"][0]["label"] == outlier_id
            assert independent["checks"]["report_grubbs_disclosure_verified"]
            assert "verified_grubbs_exclusions" in payload["grubbs_evidence_policy"]
            response = {"decision": "PASS"}
        elif step not in {SopStep.SOP_01_INTAKE, SopStep.SOP_02_RULE_CHECK}:
            pytest.fail(f"Unexpected offline callback for {step}")
        return response, LLMCallRecord(model="offline-fixture")

    llm.chat_json.side_effect = offline_reply
    engine = SciGuardEngine(
        settings=Settings(), llm_client=llm, outputs_dir=tmp_path / "outputs", logs_dir=tmp_path / "logs",
        extra_read_roots=[in_dir], skill_version="v1.1-auto",
    )
    result = engine.run_task(TaskRequest(
        title="Raman spectrum", experiment_type="generic_physics", dataset_path=str(dataset),
        experiment_date="2026-10-15", instrument_metadata_policy=POLICY, include_security_rule_fixtures=False,
    ))
    assert result.final_state == TaskState.COMPLETED and result.revision == 1 and result.rework_rounds == 0
    compute = json.loads((Path(result.output_dir) / "compute_result.json").read_text(encoding="utf-8"))
    for channel in compute["channel_results"]:
        assert {"dominant_peak_position", "dominant_peak_fwhm", "dominant_peak_height",
                "dominant_peak_area", "fwhm_unit"} <= channel.keys()
    verified = result.audit_details["independent_verify"]["checks"]
    assert verified["verified_grubbs_exclusions"][0]["label"] == outlier_id
    assert verified["report_grubbs_disclosure_verified"]
    events = [json.loads(line) for line in Path(result.audit_log_path).read_text(encoding="utf-8").splitlines()]
    assert all(event["event_type"] != "REWORK_ORDERED" for event in events)
    [passed] = [event["payload"] for event in events if event["event_type"] == "AUDIT_PASSED"]
    exclusions = passed["grubbs_exclusions"]
    assert [item["label"] for item in exclusions] == [outlier_id]
    [exclusion] = exclusions
    report = (Path(result.output_dir) / "report_draft.md").read_text(encoding="utf-8")
    assert f"{outlier_id} | {exclusion['n']} | {exclusion['G']} | {exclusion['G_crit']} | V3-CL-02" in report


def test_report_prompt_compacts_grubbs_evidence_without_rewriting_artifact(tmp_path: Path) -> None:
    exclusions = [
        {"channel_name": f"Channel {i % 2}", "label": f"REC-{i:03}", "G": 5 + i,
         "G_crit": 4.1, "n": 1000 - i, "excluded": True, "reason": "V3-CL-02: G > G_crit"}
        for i in range(60)
    ]
    compute = {
        "grubbs_outliers": exclusions, "grubbs_exclusions": exclusions,
        "grubbs_summary": {"Channel 0": {"removal_capped": True, "removal_cap_limit": 5}},
        "channel_results": [{"grubbs_check": {"outliers": exclusions, "final_test": {"outliers": exclusions}},
                             "primary_fit": {"residuals": [0.123] * 1000}}],
    }
    artifact = tmp_path / "compute_result.json"
    raw = json.dumps(compute).encode()
    artifact.write_bytes(raw)
    gateway = Mock()
    gateway.read_text_file.side_effect = ["{}", artifact.read_text(encoding="utf-8")]

    def write_report(*, file_path, content, **_kwargs):
        file_path.write_text(content, encoding="utf-8")
        return file_path

    gateway.write_text_file.side_effect = write_report
    llm = Mock()
    llm.chat_json.return_value = ({"markdown_report": "# Fixture"}, LLMCallRecord(model="offline"))
    request = TaskRequest(title="Fixture", experiment_type="generic_physics", dataset_path="fixture.csv",
                          experiment_date="2026-10-15", instrument_metadata_policy=POLICY)
    report = ReportAgent(gateway, llm).run(
        request, Mock(generation=1, revision=1), Mock(), Mock(artifact_path="rule.json"),
        Mock(artifact_path=artifact, sha256="a" * 64, known_limitations=[]), output_dir=tmp_path,
    )
    prompt = llm.chat_json.call_args.kwargs["user_prompt"]
    evidence = json.loads(prompt)["compute_result"]["grubbs_evidence"]
    assert evidence["total_outliers"] == 60
    assert evidence["channels"]["Channel 0"]["excluded_count"] == 30
    assert evidence["channels"]["Channel 0"]["removal_capped"]
    assert [entry["label"] for entry in evidence["top_by_absolute_G"]] == [f"REC-{i:03}" for i in range(59, 54, -1)]
    assert "REC-000" not in prompt and "residuals\"" not in prompt
    assert "compute_result.json" in Path(report.artifact_path).read_text(encoding="utf-8")
    assert artifact.read_bytes() == raw
