"""Render the V1 Markdown grammar and its machine-readable sidecar."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from html import escape

from .extractor import extract_observations
from .schemas import (
    REPORT_MARKER,
    ContractViolation,
    ObservationItem,
    QuantityFact,
    ReportContractError,
    ReportIR,
    finite_number,
    validate_interpretations,
)

TITLE = "# Scientific Report"
SUMMARY = "## Results Summary"
UNCERTAINTY = "## Uncertainty"
PLOTS = "## Residual Plots"
METHODS = "## Method Deviations"
CHANNELS = "## Multi-channel Trend Summary"
OBSERVATIONS = "## Evidence Observations"
UNCERTAINTY_COLUMNS = ("Quantity", "Value", "Unit", "u_A", "u_B", "u_c", "Uncertainty status")
METHOD_COLUMNS = ("Entity", "Clause", "Prescribed Method", "Actual Method", "Rationale")


def plain(text: str) -> str:
    """Keep evidence and interpretation text inside their Markdown slot."""
    return re.sub(r"[\\|`*\[\]~]", lambda match: f"&#{ord(match[0])};", escape(" ".join(text.split())))


def cell(value: object) -> str:
    return plain(str(value)) if value is not None else "—"


def with_unit(value: str, unit: str) -> str:
    return f"{value} {plain(unit)}" if unit else value


def uncertainty_text(fact: QuantityFact) -> str:
    if fact.uncertainty_state == "not_evaluated":
        return "N/A"
    if fact.u_c is None:
        return "Legacy unspecified"
    return str(fact.u_c)


def observation_claim(item: ObservationItem) -> str:
    target = f" compared with {plain(item.comparison_target)}" if item.comparison_target else ""
    value = with_unit(plain(item.value_text), item.unit)
    return f"{plain(item.entity_label)} · {plain(item.metric)} = {value}{target}."


def _table_row(values: tuple) -> str:
    return "| " + " | ".join(values) + " |"


def _write_table(lines: list[str], columns: tuple[str, ...], rows) -> None:
    lines.extend((_table_row(columns), _table_row(("---",) * len(columns))))
    lines.extend(_table_row(row) for row in rows)


def _validate(ir: ReportIR) -> None:
    if ir.facts.violations:
        raise ReportContractError(ir.facts.violations)
    violations = [
        ContractViolation("EVALUATED_VALUE_MISSING", fact.entity_id, fact.uncertainty_path,
                          "finite real number", repr(fact.u_c), "fact_mapping")
        for fact in ir.facts.quantities if fact.uncertainty_state == "evaluated" and finite_number(fact.u_c) is None
    ]
    violations.extend(
        ContractViolation("REQUIRED_PLOT_MISSING" if not plot.file_exists else "REQUIRED_PLOT_EMPTY",
                          plot.entity_id, plot.field_path, plot.filename,
                          "empty file" if plot.file_exists else "missing", "fact_mapping")
        for plot in ir.facts.plots if not plot.file_exists or not plot.file_nonempty
    )
    if ir.observations != extract_observations(ir.facts):
        violations.append(ContractViolation("OBSERVATION_FACT_MISMATCH", "report", "observations",
                                            "observations derived from facts", "mismatched observations", "fact_mapping"))
    violations.extend(validate_interpretations(ir.observations, ir.interpretations))
    if violations:
        raise ReportContractError(tuple(violations))


def ir_payload(ir: ReportIR) -> dict:
    return json.loads(json.dumps({"schema_version": "1.0", **asdict(ir)}, allow_nan=False))


def render_report_from_ir(ir: ReportIR) -> tuple[str, dict]:
    """Return deterministic Markdown and a JSON-ready V1 document."""
    _validate(ir)
    facts = ir.facts
    lines = [REPORT_MARKER, "", TITLE]
    if facts.quantities:
        lines.extend(("", SUMMARY, ""))
        for quantity in facts.quantities:
            value = with_unit(cell(quantity.value), quantity.unit)
            uc = uncertainty_text(quantity)
            if quantity.u_c is not None:
                uc = with_unit(uc, quantity.unit)
            label = plain(quantity.label)
            lines.append(f"- {label} = {value}. u_c({label}) = {uc}.")
        lines.extend(("", UNCERTAINTY, ""))
        _write_table(lines, UNCERTAINTY_COLUMNS, (
            (plain(fact.label), cell(fact.value), plain(fact.unit), cell(fact.u_a),
             "N/A" if fact.u_b_status == "not_evaluated" else cell(fact.u_b),
             uncertainty_text(fact), fact.uncertainty_state)
            for fact in facts.quantities
        ))
    if facts.plots:
        lines.extend(("", PLOTS))
        for plot in facts.plots:
            lines.extend(("", f"![{plot.expected_label}]({plot.filename})"))
    if facts.deviations:
        lines.extend(("", METHODS, ""))
        _write_table(lines, METHOD_COLUMNS, (
            (plain(item.entity_id), plain(item.clause_id), plain(item.prescribed_method),
             plain(item.actual_method), plain(item.rationale)) for item in facts.deviations
        ))
    if facts.channels:
        lines.extend(("", CHANNELS))
        for channel in facts.channels:
            name = plain(channel.channel_name)
            lines.extend(("", f"### {name}"))
            for metric in channel.metrics:
                lines.append(f"- {name} · {metric.metric} = {with_unit(str(metric.value), metric.unit)}.")
            if channel.figure_caption:
                lines.append(f"- {name} · Figure caption — {plain(channel.figure_caption)}")
            if channel.smoothing_method:
                lines.append(f"- {name} · Smoothing — {plain(channel.smoothing_method)}")
    if ir.observations:
        lines.extend(("", OBSERVATIONS))
        interpretations = {item.observation_id: plain(item.interpretation or "") for item in ir.interpretations}
        for item in ir.observations:
            anchor = f'<a id="{item.observation_id}"></a>'
            prose = interpretations.get(item.observation_id, "")
            lines.extend(("", f"{anchor} {observation_claim(item)}{f' {prose}' if prose else ''}"))
    return "\n".join(lines) + "\n", ir_payload(ir)
