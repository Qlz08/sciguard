"""Inspect staged tabular bytes as data without executing payloads."""

from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from itertools import chain, islice
from pathlib import Path

from ..experiments.detector import _heuristic_scores
from ..kernel.schemas import FormatValidationError
from ..metrology.bundle_tools import VALID_MISSING_PLACEHOLDERS, detect_hysteresis_pairs, validate_numeric_column_values
from ..metrology.metrology import normalize_unit_to_si
from ..metrology.modeling_probe import (
    _METADATA_COLUMNS,
    _TEMP_COL_RE,
    _decode_bytes,
    _detect_delimiter,
    _extract_unit_literal,
    _parse_float,
    _tabular_rows,
    count_measurements_by_x,
)
from ..tools.rule_tools import find_injection_indicators
from ._files import check_extension, read_dataset
from .schemas import DiscoveryQuery, TabularSuitabilityReport

MIN_VALID_ROWS = 3
MIN_NUMERIC_COLUMN_RATIO = 1 / 3
_MANIFEST_FILENAME = re.compile(
    r"(?<![a-z0-9])(?:manifests?|checksums?|sha-?256|md5|file[-_ ]?list)(?![a-z0-9])", re.IGNORECASE,
)
_MANIFEST_COLUMNS = {
    "path", "relativepath", "filepath", "file", "filename", "bytes", "size", "filesize", "sizebytes",
    "sha256", "sha1", "md5", "checksum", "hash",
}
_UNIT_TOKEN = re.compile(r"[A-Za-zµμΩΩ°℃]+(?:\^-?[0-9]{1,2})?(?:[/*·][A-Za-zµμΩΩ°℃]+(?:\^-?[0-9]{1,2})?)*")
_DOMAIN_PROFILES = {
    "mechanics": {"pendulum_g", "mechanics_linear_fit", "youngs_modulus_optical_lever"},
    "optics": {"youngs_modulus_optical_lever"},
    "thermodynamics": {"multi_sensor_thermometry", "metal_resistance"},
    "electromagnetism": {"iv_characteristic", "metal_resistance"},
}


@dataclass(frozen=True)
class _Inspection:
    path: Path
    sha256: str
    report: TabularSuitabilityReport
    experiment_type: str


def _detect_unit_row(headers: list[str], preview: list[list[str]]) -> dict[str, str]:
    """Recognize a positional unit-only row followed by three numeric records."""
    if len(preview) < MIN_VALID_ROWS + 1 or len(preview[0]) > len(headers):
        return {}
    units: dict[str, str] = {}
    positions: list[int] = []
    for index, value in enumerate(preview[0]):
        unit = value.strip()
        if unit in VALID_MISSING_PLACEHOLDERS and _parse_float(unit, set()) is None:
            continue
        header = headers[index]
        if not header or len(unit) > 32 or not _UNIT_TOKEN.fullmatch(unit):
            return {}
        try:
            _, normalized, _ = normalize_unit_to_si(unit)
        except ValueError:
            return {}
        if not normalized:
            return {}
        units[header] = unit
        positions.append(index)
    for row in preview[1:]:
        if len(row) != len(headers) or not any(
            _parse_float(row[pos], VALID_MISSING_PLACEHOLDERS) is not None for pos in positions
        ):
            return {}
    return units


def _inspect_staged(
    file_path: Path, staging_dir: Path, query: DiscoveryQuery, *, original_name: str | None = None,
) -> _Inspection:
    root = staging_dir.absolute()
    check_extension(file_path, query.allowed_extensions)
    path, payload = read_dataset(root, file_path, query.max_file_size_bytes)
    text, encoding = _decode_bytes(payload)
    reasons: list[str] = []
    alerts: set[str] = set()

    if encoding == "utf-8-replace" or "\x00" in text:
        reasons.append("Payload is not a supported text encoding")
    suffix = path.suffix.lower()
    delimiter = _detect_delimiter(text, preferred="\t" if suffix == ".tsv" else ",", whitespace=suffix == ".txt")
    reader = (
        row for row in _tabular_rows(io.StringIO(text, newline=""), delimiter) if any(cell.strip() for cell in row)
    )
    if delimiter == " ":
        # A directive in whitespace-delimited text can span several tokenized cells.
        alerts.update(f"cell:{hit['pattern']}" for hit in find_injection_indicators(text))
    headers: list[str] = []
    rows: list[dict[str, str]] = []
    unit_literals: dict[str, str] = {}
    header_ok = False
    malformed = False
    unnamed_data = False
    try:
        raw_headers = [cell.strip() for cell in next(reader, [])]
        named_columns = [i for i, header in enumerate(raw_headers) if header]
        unnamed_columns = [i for i, header in enumerate(raw_headers) if not header]
        headers = [raw_headers[i] for i in named_columns]
        alerts.update(f"header:{hit['pattern']}" for cell in headers for hit in find_injection_indicators(cell))
        header_ok = bool(headers) and len({h.casefold() for h in headers}) == len(headers)
        preview = list(islice(reader, MIN_VALID_ROWS + 1))
        if header_ok:
            unit_literals = _detect_unit_row(raw_headers, preview)
        for index, row in enumerate(chain(preview, reader)):
            alerts.update(f"cell:{hit['pattern']}" for cell in row for hit in find_injection_indicators(cell))
            if index == 0 and unit_literals:
                continue
            if len(row) != len(raw_headers):
                malformed = True
            elif header_ok:
                for position in unnamed_columns:
                    value = row[position].strip()
                    if value and (position != 0 or not re.fullmatch(r"[0-9]+", value)):
                        unnamed_data = True
                rows.append({raw_headers[i]: row[i] for i in named_columns})
    except csv.Error:
        reasons.append("Malformed delimited text")
        alerts.update(f"content:{hit['pattern']}" for hit in find_injection_indicators(text))
    if not header_ok:
        reasons.append("Missing header or duplicate column names")
    if malformed:
        reasons.append("Data rows must match the header width")
    if unnamed_data:
        reasons.append("Unexpected data in an unnamed column")

    numeric: dict[str, list[float | None]] = {}
    units = {unit for header in headers if (unit := _extract_unit_literal(header))}
    units.update(unit_literals.values())
    for header in headers if header_ok else []:
        normalized = header.casefold()
        if normalized in {"unit", "units", "单位"} or normalized.endswith(("_unit", "_units")):
            units.update(
                value for row in rows
                if (value := row[header].strip()) not in VALID_MISSING_PLACEHOLDERS
                and len(value) <= 64 and not find_injection_indicators(value)
            )
        if normalized in _METADATA_COLUMNS or normalized.endswith(("_unit", "_units")):
            continue
        try:
            values = validate_numeric_column_values(rows, header)
        except FormatValidationError:
            if any(_parse_float(row[header], VALID_MISSING_PLACEHOLDERS) is not None for row in rows):
                reasons.append("A measurement column mixes numeric and invalid values")
            continue
        if any(value is not None for value in values):
            numeric[header] = values

    if _MANIFEST_FILENAME.search(Path(original_name or path.name).stem) or (
        headers and not units and all(re.sub(r"[\s_-]+", "", h.casefold()) in _MANIFEST_COLUMNS for h in headers)
    ):
        reasons.append("Non-scientific file manifest or checksum table.")
    numeric_ratio = len(numeric) / len(headers) if headers else 0.0
    valid_rows = sum(any(value is not None for value in row) for row in zip(*numeric.values()))
    if valid_rows < MIN_VALID_ROWS:
        reasons.append(f"At least {MIN_VALID_ROWS} data rows with numeric measurements are required")
    if numeric_ratio < MIN_NUMERIC_COLUMN_RATIO:
        reasons.append(f"Numeric measurement column ratio is below {MIN_NUMERIC_COLUMN_RATIO:.1%}")

    x_column = next((h for h in numeric if _TEMP_COL_RE.search(h)), next(iter(numeric), ""))
    repeat_counts = count_measurements_by_x(numeric.get(x_column, []))
    pairs = detect_hysteresis_pairs(headers) if header_ok else []
    has_hysteresis = any(
        any(load is not None and unload is not None for load, unload in zip(
            numeric.get(pair.load_col, []), numeric.get(pair.unload_col, []),
        ))
        for pair in pairs
    )
    report = TabularSuitabilityReport(
        row_count=len(rows),
        col_count=len(headers),
        numeric_column_ratio=numeric_ratio,
        detected_units=sorted(units),
        has_repeat_groups=any(count >= 2 for count in repeat_counts.values()),
        has_hysteresis_pairs=has_hysteresis,
        injection_alerts=sorted(alerts),
        is_suitable=not reasons and not alerts,
        rejection_reasons=list(dict.fromkeys(reasons)),
    )
    experiment_type = "generic_physics"
    if report.is_suitable:
        domain_profiles = _DOMAIN_PROFILES.get(query.domain, set())
        recommendation = max(
            _heuristic_scores(headers, rows[:5]),
            key=lambda result: (result["score"], result["experiment_type"] in domain_profiles),
        )
        experiment_type = recommendation["experiment_type"]
    return _Inspection(path, hashlib.sha256(payload).hexdigest(), report, experiment_type)


def inspect_tabular_file(file_path: Path | str, staging_dir: Path | str, query: DiscoveryQuery) -> TabularSuitabilityReport:
    """Return suitability for a bounded, regular file inside the staging directory."""
    return _inspect_staged(Path(file_path), Path(staging_dir), query).report
