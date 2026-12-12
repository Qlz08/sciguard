"""Offline engine cutover tests with deterministic fixtures at the container boundary."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from sciguard.cli.main import main
from sciguard.evolver.gatekeeper import _has_spectral_comparison
from sciguard.kernel.config import Settings
from sciguard.kernel.engine import SciGuardEngine
from sciguard.kernel.llm_client import LLMCallRecord
from sciguard.kernel.schemas import AnalysisPlan, SandboxErrorCode, SandboxResult, SopStep, TaskRequest, TaskState
from sciguard.metrology.identity import match_spectral_peaks
from sciguard.metrology.replay import verify_clean_room_replay
from sciguard.reporting.audit import audit_typed_report
from sciguard.reporting.extractor import extract_observations, extract_typed_facts
from sciguard.reporting.renderer import render_report_from_ir
from sciguard.reporting.schemas import ObservationInterpretation, ReportIR
from sciguard.review.reviewer import review_artifacts

POLICY = "data_only_no_ledger"
PLOTS = {"residual_plot": "fit_residuals.png", "standardized_residual_plot": "standardized_residuals.png"}
NONE = {"u_b_status": "not_evaluated", "u_b": None, "u_c_status": "not_evaluated", "u_c": None}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _sandbox_functions(script: str):
    """Run the stdlib-only functions from the generated compute program."""
    names = {
        "identity_digest", "load_runtime_identity", "validate_entity_mapping", "primary_entity_key",
        "match_spectral_peaks", "comparable_linear_groups", "cross_channel_linear_ranking",
    }
    nodes = [node for node in ast.parse(script).body if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = {"hashlib": hashlib, "json": json, "math": math,
             "output_units_homogeneous": lambda channels: len({item["y_unit_literal"] for item in channels}) <= 1}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<offline-runtime-functions>", "exec"), scope)  # noqa: S102
    assert {"load_runtime_identity", "primary_entity_key", "cross_channel_linear_ranking"} <= scope.keys()
    return scope


class FixtureRuntime:
    """Fit fixtures are injected. Ingestion, identity/ranking functions, reporting and replay are real."""

    def __init__(self, directory, monkeypatch, names, model, *, incomplete=None, mapped=None):
        self.directory, self.names, self.model = directory, names, model
        self.incomplete = incomplete
        self.plan = AnalysisPlan(
            experiment_type="generic_physics", x_column="X", x_unit_literal="nm" if model == "multi_peak_spectrum" else "s",
            uncertainty_grouping="per_channel", expected_u_a_count=len(names), plot_strategy="single_axes",
            channel_plans=[{
                "channel_name": name, "y_unit_literal": "V" if name.endswith("V") else "mV",
                "valid_n": 15 if name == incomplete else 17, "primary_model": model,
                "u_a_method": "regression_slope_and_residual", "u_a_group_count": 1,
            } for name in names],
        )
        source = directory / "source"
        source.mkdir(parents=True)
        self.dataset = source / "measurements.csv"
        with self.dataset.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["X", *names])
            writer.writerows([i, *(None if name == incomplete and i in (4, 7) else i ** 2 for name in names)]
                             for i in range(17))
        # The mock expects the observations-only prompt regardless of local skill promotions.
        self.engine = SciGuardEngine(
            settings=Settings(), llm_client=Mock(), extra_read_roots=[source], outputs_dir=directory / "out",
            logs_dir=directory / "logs", skill_version="v1.2-auto",
        )
        self.engine.llm.chat_json.side_effect = self.reply
        self.interpret = None
        self.corrupt_replay = False
        self.replay_mappings = []
        self.mapped = mapped
        monkeypatch.setattr(self.engine.modeling_planner, "plan", lambda **_: (self.plan, {}, _PlanAccepted()))
        monkeypatch.setattr(self.engine.gateway.sandbox, "run_python", self.run_container)

    def reply(self, *, sop_step, user_prompt, **_):
        content = {}
        if sop_step == SopStep.SOP_04_REPORT_DRAFT:
            observations = json.loads(user_prompt)
            assert observations.keys() == {"observations"}
            if self.interpret is not None:
                content = {"interpretations": self.interpret(observations["observations"])}
            else:
                content = {"interpretations": [{"observation_id": observations["observations"][0]["observation_id"],
                                                "interpretation": None}]}
        assert sop_step in {SopStep.SOP_01_INTAKE, SopStep.SOP_02_RULE_CHECK, SopStep.SOP_04_REPORT_DRAFT}
        return content, LLMCallRecord(model="offline-narrow")

    def run(self, **options):
        return self.engine.run_task(TaskRequest(
            title="Offline measurement", dataset_path=str(self.dataset), experiment_type="generic_physics",
            experiment_date="2026-10-15", instrument_metadata_policy=POLICY, include_security_rule_fixtures=False,
            static_params={"L": {"value": 0.4, "unit": "m", "u_b": 0.001}} if self.model == "damped_sinusoid" else {},
            metadata={"entity_mapping": self.mapped} if self.mapped is not None else {}, **options,
        ))

    def run_container(self, script_code, input_dir, output_dir, *, timeout_sec, read_only_output=False, delivered=False):
        if read_only_output:
            assert "expected_channels_full" in script_code
            result = read(output_dir / "compute_result.json")
            summary = {"hard_failures": [], "checks": {"result_units": {"primary_unit": result["primary_unit"]}}}
            return SandboxResult(success=True, exit_code=0, stdout=json.dumps(summary), container_name="offline-audit",
                                 error_code=SandboxErrorCode.OK)
        functions = _sandbox_functions(script_code)
        assert "VERSIONED_REPORT = True" in script_code
        mapping = functions["load_runtime_identity"](input_dir / "row_mapping.json", self.plan.model_dump())
        with (input_dir / "normalized_dataset.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        keys = mapping["entity_mapping"]
        if delivered:
            self.replay_mappings.append(keys)
        items, channels, captions = [], [], []
        for name in self.names:
            key = keys[name]
            xs = [float(row["X"]) for row in rows if row[name] != ""]
            unit = "V" if name.endswith("/V") else "mV"
            fit = {"primary_param": 1.23, "u_a_unit": self.plan.x_unit_literal}
            item = {"channel_name": name, "entity_key": key, "primary_model": self.model, "y_unit_literal": unit,
                    "primary_fit": fit, **NONE}
            if self.model == "multi_peak_spectrum":
                left = 417 if name.startswith("Edge") else 526
                width = 6 if left == 417 else 14
                fit.update(dominant_peak_position=left, dominant_peak_fwhm=width, fwhm_unit="nm")
                fit["peaks"] = functions["match_spectral_peaks"](key, [
                    {"peak_position": left, "peak_position_unit": "nm", "fwhm": width, "fwhm_unit": "nm"},
                    {"peak_position": left + 18, "peak_position_unit": "nm", "fwhm": 8, "fwhm_unit": "nm"},
                ])
            if self.model == "asymmetric_peak":
                fit["params"] = {"peak_x": 8.5, "peak_height": 3.68, "integrated_area": 17.2,
                                 "integrated_area_unit": "mJ", "integration_bounds": [0, 16]}
            if self.model == "linear":
                item.update(input_referred_loocv_rmse=len(xs) / 100, input_unit="s")
                if len(xs) == 15:
                    item.update(
                        smoothing_applied=True, smoothing_method="PCHIP",
                        local_error_summary={"max_abs_error": 0.91, "max_rel_error_pct": 3.1,
                                             "worst_point_x": 12, "unit": unit},
                    )
            items.append({**item, "observed_x": set(xs), "px": xs,
                          "fit_record_ids": [row["record_id"] for row in rows if row[name] != ""]})
            channels.append(item)
            captions.append({"channel_name": name, "entity_key": key, "title": f"Fit of entity {key}"})
        primary = "period" if self.model == "damped_sinusoid" else "peak_height"
        result = {
            "report_contract_version": mapping["report_contract_version"], "report_ir_file": "report_ir.json",
            "identity_provenance": mapping["identity_provenance"], "experiment_semantics": mapping["experiment_semantics"],
            "primary_quantity": primary, "entity_key": functions["primary_entity_key"](primary), "primary_value_raw": 1.23,
            "primary_unit": self.plan.x_unit_literal, "primary_channel_entity_key": mapping["primary_channel_entity_key"], **NONE,
            "channel_results": channels, "plot_annotations": captions, "x_column": "X", "y_columns": self.names,
            "x_unit_literal": self.plan.x_unit_literal, "instrument_metadata_policy": POLICY,
            "clause_trace": ["V3-CL-05"], "mode": "Generic Physics (Statistical & Integrity Audit)",
        }
        if self.model == "damped_sinusoid":
            result["indirect_results"] = [{"symbol": "g", "entity_key": "derived:g",
                                           "channel_name": channels[0]["channel_name"], "channel_entity_key": channels[0]["entity_key"],
                                           "depends_on": ["primary:period_T", "input:length_L"],
                                           "value_raw": 9.81, "unit": "m/s^2", "u_a": 0.01, "u_b": 0.024, "u_c": 0.026,
                                           "u_b_status": "evaluated", "u_c_status": "evaluated"}]
        if len(items) >= 2:
            result["cross_channel_linear_ranking"] = functions["cross_channel_linear_ranking"](
                items, self.plan.x_unit_literal, mapping, "X",
            )
        if delivered and self.corrupt_replay:
            channels[0]["entity_key"] = "drift"
        for declaration, filename in PLOTS.items():
            kind = "standardized" if declaration.startswith("standardized") else "raw"
            result[declaration] = {"kind": kind, "file": filename}
            (output_dir / filename).write_bytes(b"\x89PNG\r\n\x1a\n" + kind.encode())
        write(output_dir / "compute_result.json", result)
        return SandboxResult(success=True, exit_code=0, container_name="offline-fit", error_code=SandboxErrorCode.OK)


class _PlanAccepted:
    valid = True

    def model_dump(self, mode):
        return {"valid": self.valid, "errors": []}


def _draft(directory):
    return (directory / "report_draft.md").read_text(encoding="utf-8")


def _rewrite(directory, ir):
    body, payload = render_report_from_ir(ir)
    (directory / "report_draft.md").write_text(body, encoding="utf-8")
    write(directory / "report_ir.json", payload)


def _ticket(directory, output, capsys):
    assert main(["review", str(directory), "--deterministic-only"]) == 1
    response = json.loads(capsys.readouterr().out)
    assert response["verdict"] == "REJECT"
    assert main(["evolve", "propose", "--review-report", response["review_report"], "--defect-output-dir", str(output)]) == 0
    ticket = read(Path(json.loads(capsys.readouterr().out)["defect_ticket_path"]))
    return ticket["code_findings"]


def test_oscillation_runtime_separates_period_and_derived_gravity(tmp_path, monkeypatch, capsys):
    scenario = FixtureRuntime(tmp_path, monkeypatch, ["Tracker/mV"], "damped_sinusoid")
    result = scenario.run()
    directory = Path(result.output_dir)
    assert result.final_state == TaskState.COMPLETED, result.audit_details
    assert {"report_draft", "report_ir"} <= result.artifacts.keys()
    body = _draft(directory)
    assert "u_c(Period T) = N/A." in body and "u_c(g) = 0.026 m/s^2." in body
    facts = extract_typed_facts(directory / "compute_result.json", directory)
    quantities = read(directory / "report_ir.json")["facts"]["quantities"]
    assert next(item for item in quantities if item["entity_key"] == "derived:g")["depends_on"] == [
        "primary:period_T", "input:length_L",
    ]
    facts = replace(facts, quantities=tuple(reversed(facts.quantities)))
    _rewrite(directory, ReportIR(facts, extract_observations(facts)))
    assert _draft(directory).index("u_c(g)") < _draft(directory).index("u_c(Period T)")
    assert not audit_typed_report(directory)
    body = _draft(directory).replace("u_c(g) = 0.026 m/s^2.", "u_c(g) = N/A.").replace(
        "u_c(Period T) = N/A.", "u_c(Period T) = 0.026 m/s^2.",
    )
    (directory / "report_draft.md").write_text(body, encoding="utf-8")
    findings = _ticket(directory, tmp_path / "ticket", capsys)
    assert {item["entity_id"] for item in findings if item["rule_id"] == "REPORT_UNCERTAINTY_MISMATCH"} == {
        "primary:period_T", "derived:g",
    }


def test_spectrum_visible_comparisons_and_peak_matching(tmp_path, monkeypatch):
    names = ["Edge intensity/mV", "Centre intensity/mV"]
    scenario = FixtureRuntime(tmp_path, monkeypatch, names, "multi_peak_spectrum")
    scenario.interpret = lambda observations: [
        {"observation_id": item["observation_id"], "interpretation": "This local feature may reflect sample structure."}
        for item in observations if item["entity_id"].startswith("peak:") and item["value_text"] == "417"
    ]
    result = scenario.run(experiment_context="The controlled variable was sampling location.")
    directory = Path(result.output_dir)
    assert result.final_state == TaskState.COMPLETED, result.audit_details
    body = _draft(directory)
    assert "## Multi-channel Trend Summary" in body.splitlines() and "sampling location." in body
    assert _has_spectral_comparison(body, names)
    assert "Dominant peak position = 417 nm" in body and "FWHM is narrower than" in body
    sidecar = read(directory / "report_ir.json")
    facts = extract_typed_facts(directory / "compute_result.json", directory)
    facts = replace(facts, channels=tuple(replace(channel, peaks=tuple(reversed(channel.peaks))) for channel in facts.channels))
    items = tuple(ObservationInterpretation(**entry) for entry in sidecar["interpretations"])
    _rewrite(directory, ReportIR(facts, extract_observations(facts), items))
    assert not audit_typed_report(directory)
    assert "Peak position = 417 nm. This local feature may reflect sample structure." in _draft(directory)

    def peak(value):
        return {"peak_position": value, "peak_position_unit": "nm"}
    reference = [{**peak(value), "entity_key": key} for value, key in ((417, "old-a"), (426, "old-b"))]
    unique = match_spectral_peaks("edge", [peak(426.2), peak(417.1)], reference, 0.5)
    assert [(item["entity_key"], item["identity_status"]) for item in unique] == [("old-b", "matched"), ("old-a", "matched")]
    ambiguous = match_spectral_peaks("edge", [peak(420), peak(422)], reference, 6)
    assert all(item["identity_status"] == "undetermined" and not item["entity_key"].startswith("old-") for item in ambiguous)


def test_calorimetry_reports_only_the_fitted_model(tmp_path, monkeypatch):
    scenario = FixtureRuntime(tmp_path, monkeypatch, ["Heat flow/mV"], "asymmetric_peak")
    result = scenario.run()
    directory = Path(result.output_dir)
    assert result.final_state == TaskState.COMPLETED, result.audit_details
    body = _draft(directory)
    assert "Primary model = asymmetric_peak." in body
    assert "Peak position = 8.5 s." in body and "Key interval 0 to 16 s" in body and "Integrated area = 17.2 mJ" in body
    assert "polynomial" not in body and "damped_sinusoid" not in body
    assert read(directory / "report_ir.json")["facts"]["channels"][0]["primary_model"] == "asymmetric_peak"
    assert not audit_typed_report(directory)


def test_mapping_groups_coverage_and_replay_rejects_entity_drift(tmp_path, monkeypatch, capsys):
    first = FixtureRuntime(tmp_path / "first", monkeypatch, ["RTD/mV", "AD590/V", "PTC/mV"], "linear", incomplete="PTC/mV")
    first_result = first.run()
    assert first_result.final_state == TaskState.COMPLETED, first_result.audit_details
    initial_keys = read(Path(first_result.output_dir) / "row_mapping.json")["entity_mapping"]
    names = ["Renamed PTC/mV", "Renamed AD590/V", "Renamed RTD/mV"]
    mapped = {f"Renamed {label}": key for label, key in initial_keys.items()}
    second = FixtureRuntime(tmp_path / "second", monkeypatch, names, "linear", incomplete=names[0], mapped=mapped)
    result = second.run()
    directory = Path(result.output_dir)
    assert result.final_state == TaskState.COMPLETED, result.audit_details
    assert second.replay_mappings == [mapped]
    compute = read(directory / "compute_result.json")
    assert compute["identity_provenance"] == "mapped"
    assert compute["primary_channel_entity_key"] == initial_keys["RTD/mV"]
    assert {item["channel_name"]: item["entity_key"] for item in compute["channel_results"]} == mapped
    ranking = compute["cross_channel_linear_ranking"]
    assert ranking["ranking_mode"] == "grouped_rankings" and ranking["ranked_channels"] == []
    assert ranking["comparability_preconditions"] == {
        "same_measurand": True, "unified_input_unit": True, "comparable_validation_domain": False, "consistent_cv_split": False,
    }
    assert [group["validation_count"] for group in ranking["groups"]] == [17, 15]
    body = _draft(directory)
    assert "17 validation points" in body and "15 validation points" in body and "comparable_validation_domain = no" in body
    assert "Renamed PTC/mV · Worst local absolute error = 0.91 mV." in body
    assert f"Renamed PTC/mV · Figure caption — Fit of entity {mapped[names[0]]}" in body
    second.corrupt_replay = True
    with pytest.raises(ValueError, match="entity_key"):
        verify_clean_room_replay(directory, second.engine.gateway.sandbox)

    independent = FixtureRuntime(tmp_path / "unmapped", monkeypatch, names, "linear", incomplete=names[0])
    result = independent.run()
    fresh = read(Path(result.output_dir) / "row_mapping.json")
    assert fresh["identity_provenance"] == "independent_unmapped"
    assert not set(fresh["entity_mapping"].values()) & set(initial_keys.values())
    (directory / "report_draft.md").write_text(
        body.replace("fit_residuals.png", "TMP").replace("standardized_residuals.png", "fit_residuals.png")
        .replace("TMP", "standardized_residuals.png"), encoding="utf-8",
    )
    findings = _ticket(directory, tmp_path / "ticket", capsys)
    item = next(finding for finding in findings if finding["entity_id"] == "plot:standardized_residuals")
    assert (item["rule_id"], item["field_path"], item["expected"], item["actual"], item["fault_layer"]) == (
        "RESIDUAL_PLOT_BINDING_MISMATCH", "standardized_residual_plot.file",
        "standardized_residuals.png", "fit_residuals.png", "rendering",
    )


@pytest.mark.parametrize("failure", ["timeout", "unknown", "invalid_json"])
def test_interpretation_degrades_with_no_free_markdown(tmp_path, monkeypatch, failure):
    scenario = FixtureRuntime(tmp_path, monkeypatch, ["Tracker/mV"], "damped_sinusoid")

    def unavailable(_):
        if failure == "timeout":
            raise TimeoutError
        if failure == "invalid_json":
            raise json.JSONDecodeError("offline invalid response", "", 0)
        return [{"observation_id": "unknown", "interpretation": "Unverified explanation."}]

    scenario.interpret = unavailable
    result = scenario.run()
    directory = Path(result.output_dir)
    assert result.final_state == TaskState.COMPLETED, result.audit_details
    assert "u_c(g) = 0.026 m/s^2." in _draft(directory)
    sidecar = read(directory / "report_ir.json")
    assert sidecar["report_contract_version"] == "1.0" and sidecar["narrative_status"] == "degraded_missing"
    assert sidecar["narrative_warning"] == result.audit_details["narrative_warning"]
    assert not audit_typed_report(directory)
    review = review_artifacts(directory, deterministic_only=True)
    assert review.verdict == "ACCEPT", review.findings
    assert review.narrative_warning == sidecar["narrative_warning"]


@pytest.mark.parametrize(("damage", "rule"), [
    ("missing_ir", "REPORT_IR_MISSING"),
    ("unsupported_version", "REPORT_CONTRACT_VERSION_MISMATCH"),
    ("conflicting_version", "REPORT_CONTRACT_VERSION_MISMATCH"),
    ("missing_draft", "REPORT_DRAFT_MISSING"),
    ("stale_identity", "ENTITY_KEY_MISMATCH"),
])
def test_broken_versioned_deliveries_issue_located_tickets(tmp_path, monkeypatch, capsys, damage, rule):
    scenario = FixtureRuntime(tmp_path, monkeypatch, ["Tracker/mV"], "damped_sinusoid")
    result = scenario.run()
    assert result.final_state == TaskState.COMPLETED, result.audit_details
    directory = Path(result.output_dir)
    if damage == "missing_ir":
        (directory / "report_ir.json").unlink()
    elif damage == "missing_draft":
        (directory / "report_draft.md").unlink()
    else:
        path = directory / ("report_ir.json" if damage == "conflicting_version" else "compute_result.json")
        data = read(path)
        if damage == "stale_identity":
            data["channel_results"][0]["entity_key"] = "drift"
        else:
            data["report_contract_version"] = "9.9"
        write(path, data)
    assert any(item.rule_id == rule for item in audit_typed_report(directory))
    findings = _ticket(directory, tmp_path / "ticket", capsys)
    item = next(item for item in findings if item["rule_id"] == rule)
    assert all(item[field] for field in ("entity_id", "field_path", "expected", "actual", "fault_layer"))


def test_invalid_facts_stop_runtime_before_narrow_interpretation(tmp_path, monkeypatch):
    scenario = FixtureRuntime(tmp_path, monkeypatch, ["Tracker/mV"], "damped_sinusoid")
    original = scenario.run_container

    def invalid(*args, **kwargs):
        response = original(*args, **kwargs)
        path = kwargs["output_dir"] / "compute_result.json"
        data = read(path)
        data["indirect_results"][0]["u_c"] = None
        write(path, data)
        return response

    monkeypatch.setattr(scenario.engine.gateway.sandbox, "run_python", invalid)
    result = scenario.run()
    assert result.final_state == TaskState.BLOCKED
    issue = next(item for item in result.audit_details["typed_findings"] if item["rule_id"] == "EVALUATED_VALUE_MISSING")
    assert (issue["entity_id"], issue["field_path"]) == ("derived:g", "indirect_results[0].u_c")
    assert not (Path(result.output_dir) / "report_draft.md").exists()
    assert all(call.kwargs["sop_step"] != SopStep.SOP_04_REPORT_DRAFT for call in scenario.engine.llm.chat_json.call_args_list)


def test_no_version_no_ir_uses_legacy_audit(tmp_path, monkeypatch):
    scenario = FixtureRuntime(tmp_path, monkeypatch, ["Tracker/mV"], "damped_sinusoid")
    result = scenario.run()
    directory = Path(result.output_dir)
    (directory / "report_ir.json").unlink()
    compute = read(directory / "compute_result.json")
    del compute["report_contract_version"]
    for entity in compute.get("indirect_results", []):
        entity.pop("entity_key")
    write(directory / "compute_result.json", compute)
    mapping = read(directory / "row_mapping.json")
    del mapping["report_contract_version"]
    write(directory / "row_mapping.json", mapping)
    (directory / "report_draft.md").write_text(
        "# Legacy report\n\nPeriod T u_c(T) = N/A.\n\n"
        "![Raw Fit Residuals](fit_residuals.png)\n![Standardized Residuals](standardized_residuals.png)\n",
        encoding="utf-8",
    )
    assert review_artifacts(directory, deterministic_only=True).verdict == "ACCEPT"
