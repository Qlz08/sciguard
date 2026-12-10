"""Offline V1 delivery, paired transformations and B-track triage."""

from __future__ import annotations

import json
import struct
import zlib
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest

from sciguard.agents.report_agent import ReportAgent
from sciguard.cli.main import main
from sciguard.reporting.audit import audit_typed_report
from sciguard.reporting.extractor import extract_observations, extract_typed_facts
from sciguard.reporting.renderer import render_report_from_ir
from sciguard.reporting.schemas import (
    ObservationInterpretation,
    ReportContractError,
    ReportIR,
    validate_interpretations,
)


def _json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _png(pixel: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes((0, pixel)))) + chunk(b"IEND", b""))


@pytest.fixture
def delivery(tmp_path):
    directory = tmp_path / "delivery"
    directory.mkdir()
    method = "internally_studentized_jacobian_residual_bonferroni"
    result = {
        "report_contract_version": "1.0", "report_ir_file": "report_ir.json",
        "primary_quantity": "period", "primary_value_raw": 1.23, "primary_unit": "s",
        "u_a": 0.003, "u_b": None, "u_b_status": "not_evaluated", "u_c_status": "not_evaluated", "u_c": None,
        "derived_quantities": {"g": {"value_raw": 9.81, "unit": "m/s^2", "u_a": 0.01,
                                     "u_b_status": "evaluated", "u_b": 0.024, "u_c_status": "evaluated", "u_c": 0.026}},
        "residual_plot": {"kind": "raw", "file": "fit_residuals.png"},
        "standardized_residual_plot": {"kind": "standardized", "file": "standardized_residuals.png"},
        "outlier_method": method,
        "clause_deviation": [{"clause_id": "V3-CL-02", "prescribed_method": "two_sided_grubbs",
                              "actual_method": method, "rationale": "The nonlinear fit changes residual leverage."}],
    }
    _json(directory / "compute_result.json", result)
    for name, pixel in (("fit_residuals.png", 24), ("standardized_residuals.png", 182)):
        (directory / name).write_bytes(_png(pixel))
    dataset = b"record_id,t (s),angle (deg)\nREC-1,0,1\nREC-2,1,0\n"
    (directory / "normalized_dataset.csv").write_bytes(dataset)
    _json(directory / "row_mapping.json", {
        "dataset_sha256": sha256(dataset).hexdigest(), "records": [{"record_id": f"REC-{i}"} for i in (1, 2)],
    })
    _json(directory / "analysis_plan.json", {})
    (directory / "compute_script.py").write_text("from pathlib import Path\nPath('normalized_dataset.csv')\n",
                                                encoding="utf-8")
    return directory, result


def _render(directory, interpret=None):
    return ReportAgent.generate_typed_report(directory, interpret=interpret)


def test_v1_vertical_slice(delivery, capsys):
    directory, _ = delivery
    facts = extract_typed_facts(directory / "compute_result.json", directory)
    assert not facts.violations
    assert [fact.uncertainty_state for fact in facts.quantities] == ["not_evaluated", "evaluated"]
    assert {fact.entity_id for fact in facts.quantities} == {"primary:period_T", "derived:g"}
    for plot in facts.plots:
        assert plot.file_exists and plot.file_nonempty
        assert plot.sha256 == sha256((directory / plot.filename).read_bytes()).hexdigest()
    observations = extract_observations(facts)
    interpreter = Mock(return_value=(
        ObservationInterpretation(observations[0].observation_id, None),
        ObservationInterpretation(observations[-1].observation_id, ""),
    ))
    ir = _render(directory, interpreter)
    interpreter.assert_called_once_with(observations)
    markdown, sidecar = render_report_from_ir(ir)
    assert markdown == (directory / "report_draft.md").read_text(encoding="utf-8")
    assert sidecar == _read(directory / "report_ir.json")
    assert "u_c(Period T) = N/A." in markdown and "u_c(g) = 0.026 m/s^2." in markdown
    assert "V3-CL-02 | two_sided_grubbs | internally_studentized_jacobian_residual_bonferroni" in markdown
    assert not audit_typed_report(directory)
    assert main(["review", str(directory), "--deterministic-only"]) == 0
    cli = json.loads(capsys.readouterr().out)
    review = _read(Path(cli["review_report"]))
    assert cli["verdict"] == "ACCEPT" and review["findings"] == []
    assert review["artifact_digests"]["report_ir.json"] == sha256((directory / "report_ir.json").read_bytes()).hexdigest()


def test_perturb_derived_uncertainty_at_one_source(delivery):
    directory, result = delivery
    _render(directory)
    report = directory / "report_draft.md"
    before = report.read_text(encoding="utf-8")
    assert before.count("0.026") == 3
    result["derived_quantities"]["g"]["u_c"] = 0.031
    _json(directory / "compute_result.json", result)
    ir = _render(directory)
    after = report.read_text(encoding="utf-8")
    assert after == before.replace("0.026", "0.031")
    assert [line for line in before.splitlines() if "N/A" in line] == [
        line for line in after.splitlines() if "N/A" in line
    ]
    sidecar = _read(directory / "report_ir.json")
    assert sidecar["facts"]["quantities"][1]["u_c"] == 0.031
    assert any(item.entity_id == "derived:g" and item.value_text == "0.031" for item in ir.observations)
    assert "0.026" not in json.dumps(sidecar)
    assert not audit_typed_report(directory)


def test_channel_reorder_and_rename_preserves_entity_bindings(delivery):
    directory, result = delivery
    result.update(x_unit_literal="nm", channel_results=[
        {"entity_key": key, "channel_name": name, "primary_fit": {"dominant_peak_position": peak,
                                                                 "dominant_peak_fwhm": width, "fwhm_unit": "nm"},
         "local_error_summary": {"max_abs_error": error, "unit": "V", "worst_point_x": peak}}
        for key, name, peak, width, error in (
            ("optic-a", "North", 417, 6, 0.58), ("optic-b", "South", 526, 14, 0.91),
        )
    ])
    result["plot_annotations"] = [
        {"entity_key": "optic-a", "channel_name": "North", "title": "Narrow-band figure"},
        {"entity_key": "optic-b", "channel_name": "South", "title": "Broad-band figure"},
    ]
    source = directory / "compute_result.json"
    _json(source, result)
    explanations = {"channel:optic-a": "A narrow response is plausible.", "channel:optic-b": "A broad response is plausible."}
    before = _render(directory)
    interpretations = tuple(ObservationInterpretation(item.observation_id, explanations[item.entity_id])
                            for item in before.observations if item.metric == "Peak position")
    interpret = Mock(return_value=interpretations)
    _render(directory, interpret)
    assert not audit_typed_report(directory)

    transformed = deepcopy(result)
    transformed["channel_results"].reverse()
    transformed["channel_results"][0]["channel_name"] = "Amber"
    transformed["channel_results"][1]["channel_name"] = "Indigo"
    _json(source, transformed)
    after = _render(directory, interpret)
    assert not audit_typed_report(directory)
    body = (directory / "report_draft.md").read_text(encoding="utf-8")
    assert "## Multi-channel Trend Summary" in body and "North" not in body and "South" not in body
    assert [channel.entity_id for channel in after.facts.channels] == ["channel:optic-b", "channel:optic-a"]
    for key, label, peak, width, max_error, caption in (
        ("optic-b", "Amber", 526, 14, 0.91, "Broad-band figure"),
        ("optic-a", "Indigo", 417, 6, 0.58, "Narrow-band figure"),
    ):
        entity = f"channel:{key}"
        previous = next(item for item in before.observations if item.entity_id == entity and item.metric == "Peak position")
        current = next(item for item in after.observations if item.observation_id == previous.observation_id)
        assert current.entity_label == label and current.value_text == str(peak)
        assert previous.evidence_path != current.evidence_path
        assert f"- {label} · Peak position = {peak} nm." in body
        assert f"- {label} · FWHM = {width} nm." in body
        assert f"- {label} · Worst local absolute error = {max_error} V." in body
        assert f"- {label} · Figure caption — {caption}" in body
        assert (f'<a id="{current.observation_id}"></a> {label} · Peak position = {peak} nm. '
                f"{explanations[entity]}") in body


@pytest.mark.parametrize("swap", ["references", "labels"])
def test_swapped_residual_binding_issues_locatable_ticket(delivery, tmp_path, capsys, swap):
    directory, _ = delivery
    _render(directory)
    original = {name: (directory / name).read_bytes() for name in (
        "compute_result.json", "report_ir.json", "fit_residuals.png", "standardized_residuals.png",
    )}
    report = directory / "report_draft.md"
    raw, standardized = (("fit_residuals.png", "standardized_residuals.png") if swap == "references"
                         else ("Raw Fit Residuals", "Standardized Residuals"))
    report.write_text(report.read_text(encoding="utf-8").replace(raw, "PLACEHOLDER")
                      .replace(standardized, raw).replace("PLACEHOLDER", standardized), encoding="utf-8")
    assert all((directory / name).read_bytes() == data for name, data in original.items())
    direct = [item for item in audit_typed_report(directory) if item.entity_id == "plot:standardized_residuals"]
    assert len(direct) == 1
    issue = direct[0]
    assert issue.rule_id == "RESIDUAL_PLOT_BINDING_MISMATCH"
    assert issue.expected == "standardized_residuals.png" and issue.actual == "fit_residuals.png"
    assert issue.field_path == "standardized_residual_plot.file" and issue.fault_layer == "rendering"

    # The marker triggers the typed audit even after removal of the optional sidecar.
    if swap == "labels":
        (directory / "report_ir.json").unlink()
    assert main(["review", str(directory), "--deterministic-only"]) == 1
    cli = json.loads(capsys.readouterr().out)
    assert cli["verdict"] == "REJECT"
    arguments = ["evolve", "propose", "--review-report", cli["review_report"],
                 "--defect-output-dir", str(tmp_path / "ticket")]
    assert main(arguments) == 0
    ticket_path = json.loads(capsys.readouterr().out)["defect_ticket_path"]
    ticket = _read(Path(ticket_path))
    assert main(["autofix", "--ticket", ticket_path, "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["status"] == "DRY_RUN" and preview["lock_verification"]["passed"]
    prompt_fields = json.loads(preview["prompt"].split("\n", 1)[1])["job"]["code_findings"]
    for entries in (ticket["code_findings"], prompt_fields):
        found = next(entry for entry in entries if entry["entity_id"] == issue.entity_id)
        assert {key: found[key] for key in asdict(issue)} == asdict(issue)


@pytest.mark.parametrize("value", [None, "", float("inf"), float("nan"), True, "0.026"])
def test_evaluated_missing_or_invalid_fails_closed(delivery, value):
    directory, result = delivery
    _render(directory)
    quantity = result["derived_quantities"]["g"]
    quantity.update(u_c=value, u_c_raw=0.026)  # Explicit invalid canonical value takes precedence.
    _json(directory / "compute_result.json", result)
    original = (directory / "report_draft.md").read_bytes()
    interpret = Mock()
    with pytest.raises(ReportContractError, match="EVALUATED_VALUE_MISSING"):
        _render(directory, interpret)
    interpret.assert_not_called()
    assert (directory / "report_draft.md").read_bytes() == original
    issue = next(item for item in audit_typed_report(directory) if item.rule_id == "EVALUATED_VALUE_MISSING")
    assert (issue.entity_id, issue.field_path, issue.fault_layer) == ("derived:g", "derived_quantities.g.u_c", "computation")


@pytest.mark.parametrize("empty", [False, True])
def test_declared_missing_or_empty_plot_fails_closed(delivery, empty):
    directory, _ = delivery
    _render(directory)
    image = directory / "standardized_residuals.png"
    if empty:
        image.write_bytes(b"")
    else:
        image.unlink()
    rule = "REQUIRED_PLOT_EMPTY" if empty else "REQUIRED_PLOT_MISSING"
    with pytest.raises(ReportContractError, match=rule):
        _render(directory)
    assert any(item.rule_id == rule and item.entity_id == "plot:standardized_residuals"
               for item in audit_typed_report(directory))


def test_legacy_status_and_production_aliases(delivery):
    directory, result = delivery
    result.pop("u_c_status")
    g = result.pop("derived_quantities")["g"]
    g["u_c_raw"] = g.pop("u_c")
    result["indirect_results"] = [{"symbol": "g", **g}]
    _json(directory / "compute_result.json", result)
    ir = _render(directory)
    assert not ir.facts.violations
    primary, derived = ir.facts.quantities
    assert primary.uncertainty_state == "legacy_unspecified"
    assert derived.uncertainty_path == "indirect_results[0].u_c_raw"
    assert "u_c(Period T) = Legacy unspecified." in (directory / "report_draft.md").read_text(encoding="utf-8")
    assert not audit_typed_report(directory)


def test_narrow_interpretation_contract(delivery):
    directory, result = delivery
    facts = extract_typed_facts(result, directory)
    observations = extract_observations(facts)
    target = next(item for item in observations if item.entity_id == "derived:g" and item.metric == "u_c")
    for prose in (None, "", "   "):
        item = ObservationInterpretation(target.observation_id, prose)
        assert not validate_interpretations(observations, (item,))
        clean, _ = render_report_from_ir(ReportIR(facts, observations))
        with_blank, _ = render_report_from_ir(ReportIR(facts, observations, (item,)))
        assert clean == with_blank
    for identifier, prose, rule in (
        ("obs-unknown", "A reason.", "UNKNOWN_OBSERVATION_ID"),
        (target.observation_id, "The observed uncertainty is 0.031.", "INTERPRETATION_FACT_CONFLICT"),
        (target.observation_id, "The measured uncertainty is zero.", "INTERPRETATION_FACT_CONFLICT"),
        (target.observation_id, "The measured uncertainty is not 0.026.", "INTERPRETATION_FACT_CONFLICT"),
    ):
        with pytest.raises(ReportContractError, match=rule):
            render_report_from_ir(ReportIR(facts, observations, (ObservationInterpretation(identifier, prose),)))


@pytest.mark.parametrize(("original", "tampered", "rule"), [
    ("u_c(g) = 0.026", "u_c(g) = 0.031", "REPORT_UNCERTAINTY_MISMATCH"),
    ("u_c(Period T) = N/A", "u_c(Period T) = 0.031 s", "REPORT_UNCERTAINTY_MISMATCH"),
    ("· u_c = 0.026", "· u_c = 0.031", "REPORT_OBSERVATION_FACT_MISMATCH"),
    ("| internally_studentized_jacobian_residual_bonferroni |", "| two_sided_grubbs |",
     "REPORT_METHOD_DEVIATION_MISMATCH"),
])
def test_audit_reads_final_markdown_even_with_correct_sidecar(delivery, original, tampered, rule):
    directory, _ = delivery
    _render(directory)
    report = directory / "report_draft.md"
    report.write_text(report.read_text(encoding="utf-8").replace(original, tampered), encoding="utf-8")
    assert any(item.rule_id == rule and item.fault_layer == "rendering" for item in audit_typed_report(directory))


def test_audit_cross_checks_sidecar_against_compute_result(delivery):
    directory, _ = delivery
    _render(directory)
    path = directory / "report_ir.json"
    sidecar = _read(path)
    sidecar["facts"]["quantities"][1]["u_c"] = 0.031
    sidecar["observations"][-1]["evidence_path"] = "u_c"
    _json(path, sidecar)
    findings = audit_typed_report(directory)
    assert {(issue.entity_id, issue.fault_layer) for issue in findings} == {("derived:g", "fact_mapping")}
    assert any(issue.field_path.endswith(".evidence_path") for issue in findings)
