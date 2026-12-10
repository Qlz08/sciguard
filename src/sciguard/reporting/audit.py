"""Inspect delivered Markdown and optional IR against compute evidence and file bytes."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from html import unescape
from pathlib import Path

from ..review.io import read_public_file, unlinked_path
from .extractor import PLOT_FILES, REPORT, RESULT, extract_observations, map_typed_facts
from .renderer import (
    CHANNELS,
    METHODS,
    OBSERVATIONS,
    PLOTS,
    SUMMARY,
    TITLE,
    UNCERTAINTY,
    cell,
    plain,
    with_unit,
)
from .schemas import (
    REPORT_IR,
    REPORT_MARKER,
    ContractViolation,
    FaultLayer,
    ObservationInterpretation,
    validate_interpretations,
)

_IMAGE = re.compile(r"!\[([^\]\n]*)\]\(([^)\n]*)\)")
_ANCHOR = re.compile(r'<a id="([^"]+)"></a> (.*)')
_SECTIONS = (SUMMARY, UNCERTAINTY, PLOTS, METHODS, CHANNELS, OBSERVATIONS)


class _Audit:
    def __init__(self, violations: list[ContractViolation]):
        self.violations = violations

    def compare(self, rule: str, entity: str, path: str, expected: object, actual: object,
                layer: FaultLayer = "rendering") -> None:
        if expected != actual:
            self.violations.append(ContractViolation(rule, entity, path, str(expected), str(actual), layer))

    def sections(self, report: str) -> dict[str, list[str]]:
        sections: dict[str, list[str]] = {"": []}
        heading = ""
        for line in report.splitlines():
            line = line.strip()
            if line.startswith("## "):
                heading = line
                if heading in sections or heading not in _SECTIONS:
                    self.compare("REPORT_STRUCTURE_MISMATCH", "report", REPORT, "unique V1 section", heading)
                sections.setdefault(heading, [])
            elif line:
                sections[heading].append(line)
        self.compare("REPORT_STRUCTURE_MISMATCH", "report", REPORT, [REPORT_MARKER, TITLE], sections.pop(""))
        return sections

    def quantities(self, summary: list[str], table: list[str], quantities) -> None:
        headers = ("Quantity", "Value", "Unit", "u_A", "u_B", "u_c", "Uncertainty status")
        rows = self.table(table, headers, len(quantities), UNCERTAINTY)
        self.compare("REPORT_STRUCTURE_MISMATCH", "report", SUMMARY, len(quantities), len(summary))
        for index, fact in enumerate(quantities):
            label = plain(fact.label)
            uc = ("N/A" if fact.uncertainty_state == "not_evaluated" else
                  "Legacy unspecified" if fact.u_c is None else str(fact.u_c))
            expected_value = with_unit(cell(fact.value), fact.unit)
            expected_uc = with_unit(uc, fact.unit) if fact.u_c is not None else uc
            if index < len(summary):
                prefix = f"- {label} = "
                separator = f". u_c({label}) = "
                line = summary[index]
                if line.startswith(prefix) and separator in line and line.endswith("."):
                    actual_value, actual_uc = line[len(prefix):-1].split(separator, 1)
                    self.compare("REPORT_QUANTITY_MISMATCH", fact.entity_id, fact.value_path, expected_value, actual_value)
                    self.compare("REPORT_UNCERTAINTY_MISMATCH", fact.entity_id, fact.uncertainty_path, expected_uc, actual_uc)
                else:
                    self.compare("REPORT_QUANTITY_MISMATCH", fact.entity_id, fact.value_path,
                                 f"{label} = {expected_value}", line)
            if index < len(rows):
                expected = (label, cell(fact.value), plain(fact.unit), cell(fact.u_a),
                            "N/A" if fact.u_b_status == "not_evaluated" else cell(fact.u_b), uc, fact.uncertainty_state)
                keys = (fact.value_path, fact.value_path, fact.value_path, fact.uncertainty_path,
                        fact.uncertainty_path, fact.uncertainty_path, fact.uncertainty_path)
                for column, (wanted, actual, path) in enumerate(zip(expected, rows[index], keys)):
                    rule = "REPORT_UNCERTAINTY_MISMATCH" if column >= 3 else "REPORT_QUANTITY_MISMATCH"
                    self.compare(rule, fact.entity_id, path, wanted, actual)

    def table(self, lines: list[str], headers: tuple[str, ...], count: int, section: str) -> list[list[str]]:
        def cells(line: str) -> list[str]:
            return [entry.strip() for entry in line[1:-1].split("|")] if line.startswith("|") and line.endswith("|") else []

        if count == 0 and not lines:
            return []
        header = tuple(cells(lines[0])) if lines else ()
        self.compare("REPORT_STRUCTURE_MISMATCH", "report", section, headers, header)
        separator = cells(lines[1]) if len(lines) > 1 else []
        self.compare("REPORT_STRUCTURE_MISMATCH", "report", section, ["---"] * len(headers), separator)
        rows = [cells(line) for line in lines[2:]]
        self.compare("REPORT_STRUCTURE_MISMATCH", "report", section, count, len(rows))
        for row in rows:
            self.compare("REPORT_STRUCTURE_MISMATCH", "report", section, len(headers), len(row))
        return rows

    def plots(self, lines: list[str], plots) -> None:
        images = []
        for line in lines:
            if match := _IMAGE.fullmatch(line):
                images.append(match.groups())
            else:
                self.compare("REPORT_STRUCTURE_MISMATCH", "report", PLOTS, "Markdown image", line)
        for plot in plots:
            if not plot.file_nonempty:
                continue
            refs = [filename for label, filename in images if label == plot.expected_label]
            if refs:
                actual = refs[0] if len(refs) == 1 else ", ".join(refs)
                self.compare("RESIDUAL_PLOT_BINDING_MISMATCH", plot.entity_id, plot.field_path, plot.filename, actual)
            else:
                labels = [label for label, filename in images if filename == plot.filename]
                self.compare("RESIDUAL_PLOT_LABEL_MISMATCH", plot.entity_id, plot.field_path,
                             plot.expected_label, ", ".join(labels) if labels else "missing")
        self.compare("REPORT_STRUCTURE_MISMATCH", "report", PLOTS, len(plots), len(images))

    def methods(self, lines: list[str], deviations) -> None:
        columns = ("Entity", "Clause", "Prescribed Method", "Actual Method", "Rationale")
        rows = self.table(lines, columns, len(deviations), METHODS)
        for item, row in zip(deviations, rows):
            self.compare("REPORT_METHOD_DEVIATION_MISMATCH", item.entity_id, item.field_path, plain(item.entity_id),
                         row[0] if row else "missing")
            for key, actual in zip(("clause_id", "prescribed_method", "actual_method", "rationale"), row[1:]):
                self.compare("REPORT_METHOD_DEVIATION_MISMATCH", item.entity_id, f"{item.field_path}.{key}",
                             plain(getattr(item, key)), actual)

    def channels(self, lines: list[str], channels) -> None:
        groups: list[tuple[str, list[str]]] = []
        for line in lines:
            if line.startswith("### "):
                groups.append((line[4:], []))
            elif groups:
                groups[-1][1].append(line)
            else:
                self.compare("REPORT_STRUCTURE_MISMATCH", "report", CHANNELS, "channel heading", line)
        self.compare("REPORT_STRUCTURE_MISMATCH", "report", CHANNELS, len(channels), len(groups))
        for fact, (label, entries) in zip(channels, groups):
            name = plain(fact.channel_name)
            self.compare("REPORT_CHANNEL_MISMATCH", fact.entity_id, "channel_name", name, label)
            expected = [(f"{name} · {metric.metric} = {with_unit(str(metric.value), metric.unit)}.",
                         metric.evidence_path) for metric in fact.metrics]
            if fact.figure_caption:
                expected.append((f"{name} · Figure caption — {plain(fact.figure_caption)}", "figure_caption"))
            if fact.smoothing_method:
                expected.append((f"{name} · Smoothing — {plain(fact.smoothing_method)}", "smoothing_method"))
            self.compare("REPORT_CHANNEL_MISMATCH", fact.entity_id, CHANNELS, len(expected), len(entries))
            for (wanted, path), actual in zip(expected, entries):
                self.compare("REPORT_CHANNEL_MISMATCH", fact.entity_id, path, f"- {wanted}", actual)

    def observations(self, lines: list[str], observations, interpretations) -> None:
        by_id = {item.observation_id: item for item in observations}
        seen = set()
        delivered = []
        for line in lines:
            anchor = _ANCHOR.fullmatch(line)
            identifier, claim = anchor.groups() if anchor else ("", line)
            observation = by_id.get(identifier)
            if not observation or identifier in seen:
                self.compare("REPORT_OBSERVATION_POINTER_MISMATCH", identifier or "report", OBSERVATIONS,
                             "unique registered observation anchor", line)
                continue
            seen.add(identifier)
            expected = (f"{plain(observation.entity_label)} · {plain(observation.metric)} = "
                        f"{with_unit(plain(observation.value_text), observation.unit)}")
            if observation.comparison_target:
                expected += f" compared with {plain(observation.comparison_target)}"
            expected += "."
            if claim != expected and not claim.startswith(expected + " "):
                self.compare("REPORT_OBSERVATION_FACT_MISMATCH", observation.entity_id, observation.evidence_path,
                             expected, claim)
                continue
            prose = claim[len(expected):].strip()
            decoded = unescape(prose)
            self.compare("REPORT_INTERPRETATION_MISMATCH", observation.entity_id, f"interpretations[{identifier}]",
                         plain(decoded), prose, "interpretation")
            delivered.append(ObservationInterpretation(identifier, decoded))
            if interpretations is not None:
                self.compare("REPORT_INTERPRETATION_MISMATCH", observation.entity_id,
                             f"interpretations[{identifier}]", plain(interpretations.get(identifier) or ""), prose,
                             "interpretation")
        for fact in observations:
            if fact.observation_id not in seen:
                self.compare("REPORT_OBSERVATION_POINTER_MISMATCH", fact.entity_id, fact.evidence_path,
                             fact.observation_id, "missing")
        self.violations.extend(validate_interpretations(observations, tuple(delivered)))

    def sidecar(self, data: bytes, facts, observations) -> dict[str, str | None] | None:
        try:
            sidecar = _load_object(data)
        except (ValueError, TypeError) as exc:
            self.compare("INVALID_REPORT_IR", "report", REPORT_IR, "V1 JSON object", str(exc), "fact_mapping")
            return None
        self.compare("INVALID_REPORT_IR", "report", "schema_version", "1.0",
                     sidecar.get("schema_version"), "fact_mapping")
        expected = json.loads(json.dumps(asdict(facts)))
        actual = sidecar.get("facts")
        if isinstance(actual, dict):
            for key in ("quantities", "plots", "deviations", "channels"):
                self.ir_records(f"facts.{key}", expected[key], actual.get(key), "entity_id")
            self.compare("REPORT_IR_FACT_MISMATCH", "report", "facts.violations", expected["violations"],
                         actual.get("violations"), "fact_mapping")
        else:
            self.compare("REPORT_IR_FACT_MISMATCH", "report", "facts", "fact object", actual, "fact_mapping")
        self.ir_records("observations", [asdict(item) for item in observations],
                        sidecar.get("observations"), "observation_id")

        raw = sidecar.get("interpretations")
        if not isinstance(raw, list) or any(
            not isinstance(item, dict) or set(item) != {"observation_id", "interpretation"}
            or not isinstance(item["observation_id"], str) for item in raw
        ):
            self.compare("INVALID_REPORT_IR", "report", "interpretations", "narrow interpretation list", raw,
                         "interpretation")
            return None
        interpretations = tuple(ObservationInterpretation(**item) for item in raw)
        failures = validate_interpretations(observations, interpretations)
        self.violations.extend(failures)
        return None if failures else {item.observation_id: item.interpretation for item in interpretations}

    def ir_records(self, path: str, expected: list[dict], actual: object, identity: str) -> None:
        rule = "REPORT_IR_FACT_MISMATCH"
        if not isinstance(actual, list) or len(expected) != len(actual):
            self.compare(rule, "report", path, expected, actual, "fact_mapping")
            return
        for wanted, delivered in zip(expected, actual):
            entity = wanted["entity_id"]
            prefix = f"{path}[{wanted[identity]}]"
            if not isinstance(delivered, dict) or delivered.keys() != wanted.keys():
                self.compare(rule, entity, prefix, wanted, delivered, "fact_mapping")
                continue
            for key, value in wanted.items():
                self.compare(rule, entity, f"{prefix}.{key}", value, delivered[key], "fact_mapping")


def _load_object(data: bytes) -> dict:
    value = json.loads(data)
    if not isinstance(value, dict):
        raise TypeError("Expected a JSON object")
    return value


def audit_typed_snapshot(payloads: dict[str, bytes], digests: dict[str, str]) -> tuple[ContractViolation, ...]:
    """Audit the same immutable snapshot used by deterministic review."""
    try:
        result = _load_object(payloads.get(RESULT, b""))
    except (ValueError, TypeError) as exc:
        return (ContractViolation("INVALID_TYPED_COMPUTE_RESULT", "report", RESULT, "JSON object", str(exc),
                                  "computation"),)
    facts = map_typed_facts(result, lambda filename: (digests.get(filename), bool(payloads.get(filename))))
    observations = extract_observations(facts)
    audit = _Audit(list(facts.violations))
    interpretations = audit.sidecar(payloads[REPORT_IR], facts, observations) if REPORT_IR in payloads else None
    try:
        sections = audit.sections(payloads.get(REPORT, b"").decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        audit.compare("REPORT_STRUCTURE_MISMATCH", "report", REPORT, "UTF-8 Markdown", exc)
        return tuple(audit.violations)
    required = [heading for heading, content in zip(
        _SECTIONS, (facts.quantities, facts.quantities, facts.plots, facts.deviations, facts.channels, observations),
    ) if content]
    audit.compare("REPORT_STRUCTURE_MISMATCH", "report", REPORT, required, list(sections))
    audit.quantities(sections.get(SUMMARY, []), sections.get(UNCERTAINTY, []), facts.quantities)
    audit.plots(sections.get(PLOTS, []), facts.plots)
    audit.methods(sections.get(METHODS, []), facts.deviations)
    audit.channels(sections.get(CHANNELS, []), facts.channels)
    audit.observations(sections.get(OBSERVATIONS, []), observations, interpretations)
    return tuple(audit.violations)


def audit_typed_report(artifact_dir: Path) -> tuple[ContractViolation, ...]:
    """Read the delivered artifacts afresh. An empty tuple means the report passed."""
    directory = unlinked_path(Path(artifact_dir))
    payloads = {}
    digests = {}
    for name in (RESULT, REPORT, REPORT_IR, *PLOT_FILES):
        try:
            digests[name], payloads[name] = read_public_file(directory / name, retain=name not in PLOT_FILES)
        except FileNotFoundError:
            continue
    return audit_typed_snapshot(payloads, digests)
