"""Render the V1 Markdown grammar and its machine-readable sidecar."""

from __future__ import annotations

import json
from dataclasses import asdict
from itertools import combinations

from .extractor import extract_observations
from .runtime_facts import CROSS_CHANNEL, RANKING, plain
from .schemas import (
    REPORT_IR,
    REPORT_MARKER,
    ContractViolation,
    ObservationItem,
    QuantityFact,
    ReportContractError,
    ReportIR,
    decode_skill_prompt_provenance,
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
    expected = {item.observation_id: item for item in extract_observations(ir.facts)}
    if len(ir.observations) != len(expected) or {item.observation_id: item for item in ir.observations} != expected:
        violations.append(ContractViolation("OBSERVATION_FACT_MISMATCH", "report", "observations",
                                            "observations derived from facts", "mismatched observations", "fact_mapping"))
    violations.extend(validate_interpretations(ir.observations, ir.interpretations))
    if violations:
        raise ReportContractError(tuple(violations))


def ir_payload(ir: ReportIR) -> dict:
    data = {"schema_version": "1.0", **asdict(ir)}
    provenance = data.pop("provenance")
    if any(value is not None for value in provenance.values()):
        decode_skill_prompt_provenance(provenance)
        data.update(provenance)
    if ir.facts.version is not None:
        data.update(report_contract_version=ir.facts.version, report_ir_file=REPORT_IR)
    return json.loads(json.dumps(data, allow_nan=False))


def channel_lines(channel) -> list[str]:
    name = plain(channel.channel_name)
    lines = [f"- {name} · Primary model = {plain(channel.primary_model)}."] if channel.primary_model else []
    lines.extend(f"- {name} · {metric.metric} = {with_unit(str(metric.value), metric.unit)}." for metric in channel.metrics)
    if channel.figure_caption:
        lines.append(f"- {name} · Figure caption — {plain(channel.figure_caption)}")
    if channel.smoothing_method:
        lines.append(f"- {name} · Smoothing — {plain(channel.smoothing_method)}")
        if channel.primary_model:
            lines.append(f"- {name} 的曲线经过平滑预处理。最大局部相对误差见上列通道指标。")
    lines.extend(f"- {name} · {plain(note)}" for note in channel.notes)
    for peak in channel.peaks:
        metrics = ", ".join(f"{metric.metric} = {with_unit(str(metric.value), metric.unit)}" for metric in peak.metrics)
        lines.append(f"- {name} · {plain(peak.entity_key)} ({peak.identity_status}) · {metrics}.")
    return lines


def trend_lines(channels) -> list[str]:
    lines = []
    for left, right in combinations(channels, 2):
        right_metrics = {(metric.metric, metric.unit): metric.value for metric in right.metrics}
        for metric in left.metrics:
            if metric.metric not in {"Dominant peak position", "FWHM", "Fitted value", "Peak position", "Integrated area"}:
                continue
            other = right_metrics.get((metric.metric, metric.unit))
            if other is not None:
                phrasing = ("wider than" if metric.metric == "FWHM" else "higher than") if metric.value > other else (
                    ("narrower than" if metric.metric == "FWHM" else "lower than") if metric.value < other else "similar to"
                )
                lines.append(f"{plain(left.channel_name)} {metric.metric} is {phrasing} {plain(right.channel_name)}.")
    return lines


def ranking_lines(ranking) -> list[str]:
    lines = [f"Ranking mode — {ranking.mode}.",
             "Comparability — " + ", ".join(f"{key} = {'yes' if value else 'no'}" for key, value in ranking.preconditions) + "."]
    for group in ranking.groups:
        unit = plain(group.input_unit)
        domain = " to ".join(map(str, group.validation_range))
        lines.append(f"- {group.validation_count} validation points ({domain} {unit}). "
                     f"Measurand — {plain(group.measurand)}. CV split — {plain(group.cv_split)}.")
        if group.reasons:
            lines.append("- Separate group — " + ", ".join(plain(reason) for reason in group.reasons) + ".")
        entries = {entry.entity_key: entry for entry in group.channels}
        for rank, key in enumerate(group.ranked_keys, 1):
            entry = entries[key]
            lines.append(f"  {rank}. {plain(entry.channel_name)} · input-referred LOOCV RMSE = {entry.rmse} {unit}.")
        for entry in group.channels:
            if entry.entity_key not in group.ranked_keys:
                lines.append(f"- {plain(entry.channel_name)} · No rank within this group.")
    return lines


def render_report_from_ir(ir: ReportIR) -> tuple[str, dict]:
    """Return deterministic Markdown and a JSON-ready V1 document."""
    _validate(ir)
    facts = ir.facts
    lines = [REPORT_MARKER, "", TITLE]
    for section in facts.sections:
        lines.extend(("", section.heading, "", *section.lines))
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
        channels = sorted(facts.channels, key=lambda item: item.entity_id) if facts.version else facts.channels
        for channel in channels:
            name = plain(channel.channel_name)
            lines.extend(("", f"### {name}"))
            lines.extend(channel_lines(channel))
        if facts.version and (comparisons := trend_lines(channels)):
            lines.extend(("", CROSS_CHANNEL, "", *comparisons))
    if facts.ranking:
        lines.extend(("", RANKING, "", *ranking_lines(facts.ranking)))
    if ir.observations:
        lines.extend(("", OBSERVATIONS))
        interpretations = {item.observation_id: plain(item.interpretation or "") for item in ir.interpretations}
        for item in ir.observations:
            anchor = f'<a id="{item.observation_id}"></a>'
            prose = interpretations.get(item.observation_id, "")
            lines.extend(("", f"{anchor} {observation_claim(item)}{f' {prose}' if prose else ''}"))
    return "\n".join(lines) + "\n", ir_payload(ir)
