"""Inspect staged tabular bytes as data without executing payloads."""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

from ..experiments.detector import _heuristic_scores
from ..kernel.schemas import FormatValidationError
from ..metrology.bundle_tools import VALID_MISSING_PLACEHOLDERS, detect_hysteresis_pairs, validate_numeric_column_values
from ..metrology.modeling_probe import (
    _METADATA_COLUMNS,
    _TEMP_COL_RE,
    _decode_bytes,
    _detect_delimiter,
    _extract_unit_literal,
    _parse_float,
    count_measurements_by_x,
)
from ..tools.rule_tools import find_injection_indicators
from ._files import check_extension, read_dataset
from .schemas import DiscoveryQuery, TabularSuitabilityReport

MIN_VALID_ROWS = 3
MIN_NUMERIC_COLUMN_RATIO = 1 / 3


@dataclass(frozen=True)
class _Inspection:
    path: Path
    sha256: str
    report: TabularSuitabilityReport
    experiment_type: str


def _inspect_staged(file_path: Path, staging_dir: Path, query: DiscoveryQuery) -> _Inspection:
    root = staging_dir.absolute()
    check_extension(file_path, query.allowed_extensions)
    path, payload = read_dataset(root, file_path, query.max_file_size_bytes)
    text, encoding = _decode_bytes(payload)
    reasons: list[str] = []
    alerts: set[str] = set()

    if encoding == "utf-8-replace" or "\x00" in text:
        reasons.append("Payload is not a supported text encoding")
    delimiter = {".csv": ",", ".tsv": "\t"}.get(path.suffix.lower()) or _detect_delimiter(text)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    headers: list[str] = []
    rows: list[dict[str, str]] = []
    header_ok = False
    malformed = False
    try:
        headers = [cell.strip() for cell in next((row for row in reader if any(c.strip() for c in row)), [])]
        alerts.update(f"header:{hit['pattern']}" for cell in headers for hit in find_injection_indicators(cell))
        header_ok = bool(headers) and all(headers) and len({h.casefold() for h in headers}) == len(headers)
        for row in reader:
            alerts.update(f"cell:{hit['pattern']}" for cell in row for hit in find_injection_indicators(cell))
            if not any(cell.strip() for cell in row):
                continue
            if len(row) != len(headers):
                malformed = True
            elif header_ok:
                rows.append(dict(zip(headers, row, strict=True)))
    except csv.Error:
        reasons.append("Malformed delimited text")
        alerts.update(f"content:{hit['pattern']}" for hit in find_injection_indicators(text))
    if not header_ok:
        reasons.append("Missing header or blank or duplicate column names")
    if malformed:
        reasons.append("Data rows must match the header width")

    numeric: dict[str, list[float | None]] = {}
    units = {unit for header in headers if (unit := _extract_unit_literal(header))}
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
    experiment_type = _heuristic_scores(headers, rows[:5])[0]["experiment_type"] if report.is_suitable else "generic_physics"
    return _Inspection(path, hashlib.sha256(payload).hexdigest(), report, experiment_type)


def inspect_tabular_file(file_path: Path | str, staging_dir: Path | str, query: DiscoveryQuery) -> TabularSuitabilityReport:
    """Return suitability for a bounded, regular file inside the staging directory."""
    return _inspect_staged(Path(file_path), Path(staging_dir), query).report
