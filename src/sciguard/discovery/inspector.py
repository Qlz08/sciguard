"""Inspect staged tabular bytes as data without executing payloads."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from ..experiments.detector import _heuristic_scores
from ..metrology.bundle_tools import VALID_MISSING_PLACEHOLDERS, detect_hysteresis_pairs
from ..metrology.modeling_probe import (
    _TEMP_COL_RE,
    MeasurementTable,
    count_measurements_by_x,
    numeric_measurement_columns,
    parse_measurement_table,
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


def parse_discovery_table(payload: bytes, suffix: str) -> tuple[MeasurementTable, list[str]]:
    """Inspect source cells for injection before any structural normalization."""
    alerts: set[str] = set()

    def scan(location: str, text: str) -> None:
        alerts.update(f"{location}:{hit['pattern']}" for hit in find_injection_indicators(text))

    table = parse_measurement_table(payload, ".txt" if suffix == ".dat" else suffix, scan=scan)
    return table, sorted(alerts)


def _inspect_staged(
    file_path: Path, staging_dir: Path, query: DiscoveryQuery, *, original_name: str | None = None,
) -> _Inspection:
    root = staging_dir.absolute()
    check_extension(file_path, query.allowed_extensions)
    path, payload = read_dataset(root, file_path, query.max_file_size_bytes)
    table, alerts = parse_discovery_table(payload, path.suffix.lower())
    headers, rows = table.headers, table.rows
    reasons = list(table.issues)
    numeric, dirty = numeric_measurement_columns(table)
    if dirty:
        reasons.append("A measurement column mixes numeric and invalid values")
    units = set(table.profile.column_units.values())
    for header in headers:
        normalized = header.casefold()
        if normalized in {"unit", "units", "单位"} or normalized.endswith(("_unit", "_units")):
            units.update(
                value for row in rows
                if (value := row[header].strip()) not in VALID_MISSING_PLACEHOLDERS
                and len(value) <= 64 and not find_injection_indicators(value)
            )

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
    pairs = detect_hysteresis_pairs(headers)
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
        injection_alerts=alerts,
        is_suitable=not reasons and not alerts,
        rejection_reasons=list(dict.fromkeys(reasons)),
        format_profile=table.profile,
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
