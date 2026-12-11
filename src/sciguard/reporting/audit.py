"""Inspect delivered Markdown and optional IR against compute evidence and file bytes."""

from __future__ import annotations

import json
import re
from collections import Counter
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
    channel_lines,
    ranking_lines,
    trend_lines,
    with_unit,
)
from .runtime_facts import CROSS_CHANNEL, RANKING, plain
from .schemas import (
    NARRATIVE_WARNINGS,
    REPORT_CONTRACT_VERSION,
    REPORT_IR,
    REPORT_MARKER,
    ContractViolation,
    FaultLayer,
    ObservationInterpretation,
    ReportContractError,
    decode_skill_prompt_provenance,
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
                if heading in sections:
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
        for fact in quantities:
            label = plain(fact.label)
            uc = ("N/A" if fact.uncertainty_state == "not_evaluated" else
                  "Legacy unspecified" if fact.u_c is None else str(fact.u_c))
            expected_value = with_unit(cell(fact.value), fact.unit)
            expected_uc = with_unit(uc, fact.unit) if fact.u_c is not None else uc
            prefix = f"- {label} = "
            summaries = [line for line in summary if line.startswith(prefix)]
            self.compare("REPORT_QUANTITY_MISMATCH", fact.entity_id, fact.value_path, 1, len(summaries))
            if len(summaries) == 1:
                separator = f". u_c({label}) = "
                line = summaries[0]
                if line.startswith(prefix) and separator in line and line.endswith("."):
                    actual_value, actual_uc = line[len(prefix):-1].split(separator, 1)
                    self.compare("REPORT_QUANTITY_MISMATCH", fact.entity_id, fact.value_path, expected_value, actual_value)
                    self.compare("REPORT_UNCERTAINTY_MISMATCH", fact.entity_id, fact.uncertainty_path, expected_uc, actual_uc)
                else:
                    self.compare("REPORT_QUANTITY_MISMATCH", fact.entity_id, fact.value_path,
                                 f"{label} = {expected_value}", line)
            selected = [row for row in rows if row and row[0] == label]
            self.compare("REPORT_QUANTITY_MISMATCH", fact.entity_id, fact.value_path, 1, len(selected))
            if len(selected) == 1:
                expected = (label, cell(fact.value), plain(fact.unit), cell(fact.u_a),
                            "N/A" if fact.u_b_status == "not_evaluated" else cell(fact.u_b), uc, fact.uncertainty_state)
                keys = (fact.value_path, fact.value_path, fact.value_path, fact.uncertainty_path,
                        fact.uncertainty_path, fact.uncertainty_path, fact.uncertainty_path)
                for column, (wanted, actual, path) in enumerate(zip(expected, selected[0], keys)):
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

    def channels(self, lines: list[str], channels, versioned: bool) -> None:
        comparisons = []
        if CROSS_CHANNEL in lines:
            index = lines.index(CROSS_CHANNEL)
            lines, comparisons = lines[:index], lines[index + 1:]
        ordered = sorted(channels, key=lambda channel: channel.entity_id) if versioned else channels
        self.compare("REPORT_CHANNEL_MISMATCH", "report", CHANNELS, trend_lines(ordered) if versioned else [], comparisons)
        groups: list[tuple[str, list[str]]] = []
        for line in lines:
            if line.startswith("### "):
                groups.append((line[4:], []))
            elif groups:
                groups[-1][1].append(line)
            else:
                self.compare("REPORT_STRUCTURE_MISMATCH", "report", CHANNELS, "channel heading", line)
        self.compare("REPORT_STRUCTURE_MISMATCH", "report", CHANNELS, len(channels), len(groups))
        for fact, (label, entries) in zip(ordered, groups):
            name = plain(fact.channel_name)
            self.compare("REPORT_CHANNEL_MISMATCH", fact.entity_id, "channel_name", name, label)
            expected = channel_lines(fact)
            if Counter(expected) != Counter(entries):
                self.compare("REPORT_CHANNEL_MISMATCH", fact.entity_id, CHANNELS,
                             sorted((Counter(expected) - Counter(entries)).elements()),
                             sorted((Counter(entries) - Counter(expected)).elements()))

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

    def sidecar(self, sidecar: dict, facts, observations) -> dict[str, str | None] | None:
        try:
            decode_skill_prompt_provenance(sidecar)
        except ReportContractError as exc:
            self.violations.extend(exc.violations)
        self.compare("INVALID_REPORT_IR", "report", "schema_version", "1.0",
                     sidecar.get("schema_version"), "fact_mapping")
        expected = json.loads(json.dumps(asdict(facts)))
        actual = sidecar.get("facts")
        if isinstance(actual, dict):
            for key in ("quantities", "plots", "deviations", "channels"):
                self.ir_records(f"facts.{key}", expected[key], actual.get(key), "entity_id")
            self.compare("REPORT_IR_FACT_MISMATCH", "report", "facts.violations", expected["violations"],
                         actual.get("violations"), "fact_mapping")
            for key in ("version", "sections", "ranking"):
                self.compare("REPORT_IR_FACT_MISMATCH", "report", f"facts.{key}", expected[key],
                             actual.get(key), "fact_mapping")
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
        if all(isinstance(item, dict) and isinstance(item.get(identity), str) for item in actual):
            by_id = {item[identity]: item for item in actual}
        else:
            by_id = {}
        for wanted in expected:
            entity = wanted["entity_id"]
            prefix = f"{path}[{wanted[identity]}]"
            delivered = by_id.get(wanted[identity])
            if not isinstance(delivered, dict) or delivered.keys() != wanted.keys():
                self.compare(rule, entity, prefix, wanted, delivered, "fact_mapping")
                continue
            for key, value in wanted.items():
                if key == "peaks":
                    actual_peaks = delivered[key]
                    if (isinstance(actual_peaks, list) and all(
                        isinstance(peak, dict) and isinstance(peak.get("entity_key"), str) for peak in actual_peaks
                    )):
                        delivered_peaks = {peak["entity_key"]: peak for peak in actual_peaks}
                        for peak in value:
                            peak_key = peak["entity_key"]
                            self.compare(rule, peak_key, f"{prefix}.peaks[{peak_key}]", peak,
                                         delivered_peaks.get(peak_key), "fact_mapping")
                        self.compare(rule, entity, f"{prefix}.peaks", len(value), len(actual_peaks), "fact_mapping")
                        continue
                self.compare(rule, entity, f"{prefix}.{key}", value, delivered[key], "fact_mapping")


def _load_object(data: bytes) -> dict:
    value = json.loads(data)
    if not isinstance(value, dict):
        raise TypeError("Expected a JSON object")
    return value


def uses_typed_contract(result: dict, mapping: dict, *, has_ir: bool) -> bool:
    return has_ir or "report_contract_version" in result or "report_contract_version" in mapping


def narrative_warning(sidecar: dict) -> dict[str, str] | None:
    warning = sidecar.get("narrative_warning")
    if sidecar.get("narrative_status") != "degraded_missing" or not isinstance(warning, dict):
        return None
    code = warning.get("code")
    if not isinstance(code, str) or code not in NARRATIVE_WARNINGS:
        return None
    expected = {"code": code, "message": NARRATIVE_WARNINGS[code]}
    return expected if warning == expected else None


def audit_typed_snapshot(payloads: dict[str, bytes], digests: dict[str, str]) -> tuple[ContractViolation, ...]:
    """Audit the same immutable snapshot used by deterministic review."""
    try:
        result = _load_object(payloads.get(RESULT, b""))
    except (ValueError, TypeError) as exc:
        return (ContractViolation("INVALID_TYPED_COMPUTE_RESULT", "report", RESULT, "JSON object", str(exc),
                                  "computation"),)
    mapping = {}
    if "row_mapping.json" in payloads:
        try:
            mapping = _load_object(payloads["row_mapping.json"])
        except (ValueError, TypeError):
            pass  # Runtime identities below are required to match the persisted mapping.
    if not uses_typed_contract(result, mapping, has_ir=REPORT_IR in payloads):
        return ()
    audit = _Audit([])
    version = result.get("report_contract_version")
    audit.compare("REPORT_CONTRACT_VERSION_MISMATCH", "report", "compute_result.json.report_contract_version",
                  REPORT_CONTRACT_VERSION, version, "computation")
    if "report_contract_version" in mapping:
        audit.compare("REPORT_CONTRACT_VERSION_MISMATCH", "report", "row_mapping.json.report_contract_version",
                      version, mapping["report_contract_version"], "computation")
    if version != REPORT_CONTRACT_VERSION:
        return tuple(audit.violations)
    audit.compare("REPORT_IR_DECLARATION_MISMATCH", "report", "report_ir_file", REPORT_IR,
                  result.get("report_ir_file"), "computation")
    sidecar = {}
    if REPORT_IR not in payloads:
        audit.compare("REPORT_IR_MISSING", "report", "report_ir_file", REPORT_IR, "missing", "rendering")
    else:
        try:
            sidecar = _load_object(payloads[REPORT_IR])
        except (ValueError, TypeError) as exc:
            audit.compare("INVALID_REPORT_IR", "report", REPORT_IR, "V1 JSON object", str(exc), "fact_mapping")
        if sidecar:
            audit.compare("REPORT_CONTRACT_VERSION_MISMATCH", "report", "report_ir.json.report_contract_version",
                          version, sidecar.get("report_contract_version"), "fact_mapping")
            audit.compare("REPORT_IR_DECLARATION_MISMATCH", "report", "report_ir.json.report_ir_file", REPORT_IR,
                          sidecar.get("report_ir_file"), "fact_mapping")
            status = sidecar.get("narrative_status")
            valid_narrative = (status == "complete" and sidecar.get("narrative_warning") is None
                               or narrative_warning(sidecar) is not None and sidecar.get("interpretations") == [])
            if not valid_narrative:
                audit.compare("INVALID_NARRATIVE_STATUS", "report", "report_ir.json.narrative_status",
                              "complete or degraded_missing with structured warning", status, "interpretation")
        elif not audit.violations:
            audit.compare("INVALID_REPORT_IR", "report", REPORT_IR, "nonempty V1 JSON object", "{}",
                          "fact_mapping")
    if REPORT not in payloads:
        audit.compare("REPORT_DRAFT_MISSING", "report", REPORT, "present", "missing")
    facts = map_typed_facts(result, lambda filename: (digests.get(filename), bool(payloads.get(filename))), mapping)
    observations = extract_observations(facts)
    audit.violations.extend(facts.violations)
    interpretations = audit.sidecar(sidecar, facts, observations) if sidecar else None
    if REPORT not in payloads:
        return tuple(audit.violations)
    try:
        sections = audit.sections(payloads.get(REPORT, b"").decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        audit.compare("REPORT_STRUCTURE_MISMATCH", "report", REPORT, "UTF-8 Markdown", exc)
        return tuple(audit.violations)
    required = [section.heading for section in facts.sections]
    required.extend(heading for heading, content in zip(
        _SECTIONS, (facts.quantities, facts.quantities, facts.plots, facts.deviations, facts.channels, observations),
    ) if content)
    if facts.ranking:
        required.insert(required.index(OBSERVATIONS) if OBSERVATIONS in required else len(required), RANKING)
        audit.compare("REPORT_RANKING_MISMATCH", "report", "cross_channel_linear_ranking",
                      [line.strip() for line in ranking_lines(facts.ranking)], sections.get(RANKING, []))
    audit.compare("REPORT_STRUCTURE_MISMATCH", "report", REPORT, required, list(sections))
    for section in facts.sections:
        audit.compare("REPORT_DISCLOSURE_MISMATCH", "report", section.heading,
                      [line.strip() for line in section.lines if line.strip()], sections.get(section.heading, []))
    audit.quantities(sections.get(SUMMARY, []), sections.get(UNCERTAINTY, []), facts.quantities)
    audit.plots(sections.get(PLOTS, []), facts.plots)
    audit.methods(sections.get(METHODS, []), facts.deviations)
    audit.channels(sections.get(CHANNELS, []), facts.channels, bool(facts.version))
    audit.observations(sections.get(OBSERVATIONS, []), observations, interpretations)
    return tuple(audit.violations)


def audit_typed_report(artifact_dir: Path) -> tuple[ContractViolation, ...]:
    """Read the delivered artifacts afresh. An empty tuple means the report passed."""
    directory = unlinked_path(Path(artifact_dir))
    payloads = {}
    digests = {}
    for name in (RESULT, REPORT, REPORT_IR, "row_mapping.json", *PLOT_FILES):
        try:
            digests[name], payloads[name] = read_public_file(directory / name, retain=name not in PLOT_FILES)
        except FileNotFoundError:
            continue
    return audit_typed_snapshot(payloads, digests)
