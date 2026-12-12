"""Pure-Python deterministic data morphology & nonlinearity probe tool via ToolGateway."""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import chain, islice, pairwise
from pathlib import Path
from statistics import median
from typing import Any

from ..kernel.gateway import ToolGateway
from ..kernel.schemas import FormatValidationError, Lease, Role, SopStep, TabularFormatProfile
from ..kernel.state_machine import TaskStateMachine
from .bundle_tools import (
    VALID_MISSING_PLACEHOLDERS,
    detect_hysteresis_pairs,
    header_unit_evidence,
    validate_numeric_column_values,
)
from .bundle_tools import _extract_unit_from_header as _extract_unit_literal
from .candidates import build_ledger
from .curvature import arrhenius_comparison, curvature_features, input_referred_loocv_fields
from .metrology import convert_unit_scale, normalize_unit_to_si, temperature_scale
from .raw_coordinates import conjugates, fit_thin_lens
from .selection import SelectionBlocked

DEFAULT_MISSING_TOKENS: set[str] = {
    "",
    "未记录",
    "缺失",
    "无",
    "N/A",
    "NA",
    "n/a",
    "null",
    "NULL",
    "None",
    "NaN",
    "nan",
    "--",
    "-",
}

_METADATA_COLUMNS: set[str] = {
    "record_id",
    "id",
    "index",
    "idx",
    "trial",
    "次数",
    "序号",
    "experiment_date",
    "date",
    "日期",
    "device_id",
    "timer_id",
    "therm_id",
    "operator",
    "实验者",
    "notes",
    "remark",
    "备注",
    "length_unit",
    "temp_unit",
    "voltage_unit",
    "current_unit",
    "x_unit",
    "y_unit",
    "unit",
    "units",
    "instrument_id",
    "delta_inst",
    "delta_instr",
    "max_error",
    "tolerance",
    "uncertainty_b",
    "accuracy",
    "delta_unit",
    "distribution",
    "k_factor",
}

_TEMP_COL_RE = re.compile(r"(?:^|[^a-z])(temp|temperature|t_c|t/℃|t/c|t/k)(?:$|[^a-z])|温度|℃", re.IGNORECASE)
_DECIMAL_COMMA = re.compile(r"[+-]?\d+,\d+(?:[eE][+-]?\d+)?", re.ASCII)
_AMBIGUOUS_GROUPING = re.compile(r"[+-]?[1-9]\d{0,2},\d{3}", re.ASCII)
_UNIT_TOKEN = re.compile(r"[A-Za-zµμΩΩ°℃]+(?:\^-?[0-9]{1,2})?(?:[/*·][A-Za-zµμΩΩ°℃]+(?:\^-?[0-9]{1,2})?)*")
_UNIT_ROW_ALIASES = {"graus": "degrees", "graus/s": "degrees/s"}
_WESTERN_SCIENCE_BYTES = re.compile(
    rb"(?<![\x80-\xff])(?:"
    rb"\xb5(?=(?:mol|Pa|Hz|[mgsAVFLNHJWK])(?![A-Za-z]))|"
    rb"\xb0(?=(?:[CFK](?![A-Za-z])|[)\],;\s]|$))|"
    rb"[\xb1\xd7](?=[ \t]*(?:[+\-]?(?:[0-9]|\.[0-9])|[A-Za-z](?![A-Za-z])))"
    rb")"
)


def _decode_bytes(raw_bytes: bytes) -> tuple[str, str]:
    try:
        return raw_bytes.decode("utf-8-sig"), "utf-8-sig"
    except UnicodeDecodeError:
        # GB18030 can consume the ASCII unit letter as part of an unrelated ideograph.
        if _WESTERN_SCIENCE_BYTES.sub(b"", raw_bytes).isascii():
            return raw_bytes.decode("cp1252"), "cp1252"
    try:
        return raw_bytes.decode("gb18030"), "gb18030"
    except UnicodeDecodeError:
        return raw_bytes.decode("utf-8", errors="replace"), "utf-8-replace"


def _tabular_rows(lines: Iterable[str], delimiter: str) -> Iterator[list[str]]:
    if delimiter == " ":
        yield from (line.split() for line in lines)
    else:
        yield from csv.reader(lines, delimiter=delimiter, strict=True)


def _prepare_tabular_row(row: list[str], width: int, delimiter: str) -> list[str]:
    """Pad trailing cells and normalize decimal commas in the in-memory table."""
    padded = row + [""] * (width - len(row))
    if delimiter == ",":
        return padded
    for index, cell in enumerate(padded):
        token = cell.strip()
        # A token such as 1,234 is also a valid thousands grouping.
        if _DECIMAL_COMMA.fullmatch(token) and not _AMBIGUOUS_GROUPING.fullmatch(token):
            padded[index] = token.replace(",", ".")
    return padded


def _detect_delimiter(sample_text: str, *, preferred: str = ",", whitespace: bool = False) -> str:
    """Rank candidate separators by agreement with the header across logical records."""
    candidates = ("\t", ";", ",", "|", " ") if whitespace else ("\t", ";", ",", "|")
    best: tuple[int, int, bool, int] | None = None
    delimiter = preferred
    stream = io.StringIO(sample_text, newline="")
    for candidate in candidates:
        stream.seek(0)
        rows = (row for row in _tabular_rows(stream, candidate) if any(cell.strip() for cell in row))
        widths: list[int] = []
        try:
            for row in islice(rows, 8):
                widths.append(len(row))
        except csv.Error:
            pass  # The full parser still validates the chosen dialect.
        if not widths or widths[0] < 2:
            continue
        matching = widths.count(widths[0])
        score = (matching, matching - len(widths), candidate == preferred, widths[0])
        if best is None or score > best:
            best = score
            delimiter = candidate
    return delimiter


def _same_unit(left: str, right: str) -> bool:
    def canonical(unit: str) -> str:
        return temperature_scale(unit) or _UNIT_ROW_ALIASES.get(unit.casefold(), unit)

    return canonical(left) == canonical(right)


def _parse_float(raw: Any, missing_set: set[str]) -> float | None:
    s = str(raw if raw is not None else "").strip()
    if s in missing_set:
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _detect_unit_row(headers: list[str], preview: list[list[str]]) -> dict[str, str]:
    """Recognize a positional unit-only row followed by three numeric records."""
    if len(preview) < 4 or len(preview[0]) > len(headers):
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
            _, normalized, _ = normalize_unit_to_si(_UNIT_ROW_ALIASES.get(unit.casefold(), unit))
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


@dataclass(frozen=True)
class MeasurementTable:
    headers: list[str]
    rows: list[dict[str, str]]
    profile: TabularFormatProfile
    issues: list[str]
    row_origins: list[tuple[int, dict[str, str]]]
    unit_sources: dict[str, str]


def parse_measurement_table(
    payload: bytes,
    suffix: str,
    *,
    scan: Callable[[str, str], None] | None = None,
    line_range: tuple[int, int] | None = None,
    delimiter_hint: str | None = None,
) -> MeasurementTable:
    """Decode one table and retain its observable dialect without altering the source."""
    text, encoding = _decode_bytes(payload)
    if line_range is not None:
        start, end = line_range
        text = "\n".join(text.splitlines()[start - 1:end])
    delimiter = delimiter_hint or _detect_delimiter(text, preferred="\t" if suffix == ".tsv" else ",", whitespace=suffix == ".txt")
    if scan is not None and delimiter == " ":
        scan("cell", text)
    stream = io.StringIO(text, newline="")

    def numbered_rows():
        offset = line_range[0] - 1 if line_range else 0
        if delimiter == " ":
            yield from enumerate(_tabular_rows(stream, delimiter), start=offset + 1)
        else:
            csv_rows = csv.reader(stream, delimiter=delimiter, strict=True)
            start = offset + 1
            for row in csv_rows:
                yield start, row
                start = offset + csv_rows.line_num + 1

    reader = ((line, row) for line, row in numbered_rows() if any(c.strip() for c in row))
    headers: list[str] = []
    rows: list[dict[str, str]] = []
    row_origins: list[tuple[int, dict[str, str]]] = []
    unit_row: dict[str, str] = {}
    issues: list[str] = []
    decimal_mark = "."
    if encoding == "utf-8-replace" or "\x00" in text:
        issues.append("Payload is not a supported text encoding")
    try:
        raw_headers = [cell.strip() for cell in next(reader, (0, []))[1]]
        named = [(index, header) for index, header in enumerate(raw_headers) if header]
        unnamed = [index for index, header in enumerate(raw_headers) if not header]
        headers = [header for _, header in named]
        header_ok = bool(headers) and len({header.casefold() for header in headers}) == len(headers)
        if not header_ok:
            issues.append("Missing header or duplicate column names")
        if scan is not None:
            for header in headers:
                scan("header", header)
        width = len(raw_headers)
        preview = list(islice(reader, 4))
        if header_ok:
            unit_row = _detect_unit_row(raw_headers, [_prepare_tabular_row(row, width, delimiter) for _, row in preview])
        wide = unnamed_data = False
        for index, (line_number, row) in enumerate(chain(preview, reader)):
            if scan is not None:
                for cell in row:
                    scan("cell", cell)
            if index == 0 and unit_row:
                continue
            if len(row) > width:
                wide = True
                continue
            if header_ok:
                prepared = _prepare_tabular_row(row, width, delimiter)
                for position, header in named:
                    if position < len(row) and (
                        header.casefold() in _METADATA_COLUMNS or header.casefold().endswith(("_unit", "_units"))
                    ):
                        prepared[position] = row[position]
                for position in unnamed:
                    value = prepared[position].strip()
                    if value and (position != 0 or not re.fullmatch(r"[0-9]+", value)):
                        unnamed_data = True
                original_cells = {header: row[position] for position, header in named
                                  if position < len(row) and prepared[position] != row[position]}
                if delimiter != "," and original_cells:
                    decimal_mark = ","
                rows.append({header: prepared[position] for position, header in named})
                row_origins.append((line_number, original_cells))
        if wide:
            issues.append("Data rows must match the header width")
        if unnamed_data:
            issues.append("Unexpected data in an unnamed column")
    except csv.Error:
        issues.append("Malformed delimited text")
        if scan is not None:
            scan("content", text)
    units, sources = {}, {}
    for header in headers:
        candidate, source = header_unit_evidence(header)
        literal = _extract_unit_literal(header)
        if header in unit_row:
            if literal and not _same_unit(literal, unit_row[header]):
                issues.append(f"Conflicting units for {header}: {candidate} vs {unit_row[header]}")
                sources[header] = "conflict"
                continue
            literal, source = unit_row[header], "unit_row"
        sources[header] = source
        if literal:
            units[header] = literal
    profile = TabularFormatProfile(
        delimiter=delimiter,
        decimal_mark=decimal_mark,
        encoding=encoding,
        has_unit_row=bool(unit_row),
        column_units=units,
        empty_columns=[h for h in headers if rows and all(not row[h].strip() for row in rows)],
    )
    return MeasurementTable(headers, rows, profile, issues, row_origins, sources)


def numeric_measurement_columns(table: MeasurementTable) -> tuple[dict[str, list[float | None]], bool]:
    """Return finite measurement columns and whether any mix numbers with invalid values."""
    numeric: dict[str, list[float | None]] = {}
    dirty = False
    for header in table.headers:
        normalized = header.casefold()
        if normalized in _METADATA_COLUMNS or normalized.endswith(("_unit", "_units")):
            continue
        if not any(_parse_float(row[header], VALID_MISSING_PLACEHOLDERS) is not None for row in table.rows):
            continue
        try:
            numeric[header] = validate_numeric_column_values(table.rows, header)
        except FormatValidationError:
            dirty = True
    return numeric, dirty


def count_measurements_by_x(values: Iterable[float | None]) -> dict[float, int]:
    """Count repeat measurements using the modeling probe's numeric tolerance."""
    return dict(Counter(round(value, 9) for value in values if value is not None))


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Solve square linear system Ax = b via Gaussian elimination with partial pivoting."""
    n = len(b)
    mat = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot_row][col]) < 1e-18:
            return None
        if pivot_row != col:
            mat[col], mat[pivot_row] = mat[pivot_row], mat[col]
        pivot = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= pivot
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


def _polyfit_r2(xs: list[float], ys: list[float], degree: int) -> float | None:
    """Fit polynomial of given degree in standardized coordinates and return clipped R^2."""
    n = len(xs)
    if n != len(ys) or n < degree + 1:
        return None
    y_mean = sum(ys) / n
    ss_tot = sum((y - y_mean) ** 2 for y in ys)
    if ss_tot <= 1e-30:
        return None
    x_mean = sum(xs) / n
    x_var = sum((x - x_mean) ** 2 for x in xs) / n
    x_std = math.sqrt(x_var)
    if x_std <= 1e-30:
        return None
    us = [(x - x_mean) / x_std for x in xs]

    m = degree + 1
    pows = [[u ** k for k in range(2 * m)] for u in us]
    a = [[sum(pows[idx][i + j] for idx in range(n)) for j in range(m)] for i in range(m)]
    b = [sum(pows[idx][i] * ys[idx] for idx in range(n)) for i in range(m)]
    coeffs = _solve_linear_system(a, b)
    if coeffs is None:
        return None

    ss_res = 0.0
    for idx in range(n):
        pred = sum(coeffs[k] * pows[idx][k] for k in range(m))
        diff = ys[idx] - pred
        ss_res += diff * diff
    r2 = 1.0 - (ss_res / ss_tot)
    if not math.isfinite(r2):
        return None
    return round(max(0.0, min(1.0, r2)), 6)


def _compute_monotonicity(xs: list[float], ys: list[float]) -> str:
    """Assess monotonicity across unique x values (averaging repeated x replicates)."""
    by_x: dict[float, list[float]] = {}
    for x, y in zip(xs, ys):
        by_x.setdefault(round(x, 9), []).append(y)
    ordered_x = sorted(by_x.keys())
    if len(ordered_x) < 2:
        return "non_monotonic"
    agg_y = [sum(by_x[k]) / len(by_x[k]) for k in ordered_x]
    inc = False
    dec = False
    for i in range(len(agg_y) - 1):
        delta = agg_y[i + 1] - agg_y[i]
        if delta > 1e-12:
            inc = True
        elif delta < -1e-12:
            dec = True
        if inc and dec:
            return "non_monotonic"
    if inc:
        return "increasing"
    if dec:
        return "decreasing"
    return "non_monotonic"


def _oscillation_features(
    xs: list[float], ys: list[float], linear_r2: float | None, is_time_axis: bool,
) -> dict[str, Any]:
    scale = max(abs(v) for v in ys) or 1.0
    scaled = [v / scale for v in ys]
    mean = math.fsum(scaled) / len(scaled)
    centered = [v - mean for v in scaled]
    rms = math.sqrt(math.fsum(v * v for v in centered) / len(centered))
    crest = max(abs(v) for v in centered) / rms if rms else 0.0
    crossings: dict[bool, list[float]] = {True: [], False: []}
    last_x, last_y = 0.0, 0.0
    for x, y in sorted(zip(xs, centered), key=lambda pair: pair[0]):
        if not y:
            continue
        if last_y and x > last_x and (last_y > 0) != (y > 0):
            crossing = last_x + (x - last_x) * abs(last_y) / (abs(last_y) + abs(y))
            crossings[y > 0].append(crossing)
        last_x, last_y = x, y
    periods = [
        b - a for points in crossings.values() for a, b in pairwise(points) if b > a
    ]
    cycles = max(0, *(len(points) - 1 for points in crossings.values()))
    period = median(periods) if periods else None
    regular = period is not None and sum(abs(p / period - 1) <= 0.25 for p in periods) >= 0.75 * len(periods)
    return {
        "zero_crossing_count": sum(map(len, crossings.values())),
        "oscillation_cycles_est": cycles,
        "estimated_period": period,
        "crest_factor": crest,
        "has_regular_zero_crossings": cycles >= 3 and regular,
        "is_oscillatory_candidate": bool(
            is_time_axis and len(set(xs)) >= 12 and cycles >= 3 and regular
            and linear_r2 is not None and linear_r2 < 0.2
        ),
    }


def _compatible_units(unit: str, reference: str) -> bool:
    if not unit or not reference:
        return False
    try:
        convert_unit_scale(1, unit, reference)
    except (ValueError, ArithmeticError):
        return False
    return True


def _peak_features(
    xs: list[float], ys: list[float], linear_r2: float | None, is_oscillatory: bool,
) -> dict[str, Any]:
    absent = {"is_unimodal_peak_candidate": False, "estimated_peak_x": None, "estimated_peak_y": None}
    if is_oscillatory or linear_r2 is None or linear_r2 >= 0.5 or sum(y >= 0 for y in ys) < 0.9 * len(ys):
        return absent

    by_x: dict[float, list[float]] = {}
    for x, y in zip(xs, ys):
        by_x.setdefault(x, []).append(y)
    if len(by_x) < 9:
        return absent
    ordered = sorted(by_x)
    bins = min(25, len(ordered))
    bin_x, bin_y = [], []
    for i in range(bins):
        window = ordered[i * len(ordered) // bins:(i + 1) * len(ordered) // bins]
        bin_x.append(median(window))
        bin_y.append(median(median(by_x[x]) for x in window))
    top = max(range(bins), key=bin_y.__getitem__)
    peak = bin_y[top]
    rise, fall = peak - bin_y[0], peak - bin_y[-1]
    total_change = sum(abs(b - a) for a, b in pairwise(bin_y))
    # A single dominant crest has little extra variation beyond its ascent and descent.
    if not 2 <= top < bins - 2 or peak <= 0 or min(rise, fall) < 0.25 * peak:
        return absent
    if total_change > 1.3 * (rise + fall):
        return absent
    return {"is_unimodal_peak_candidate": True, "estimated_peak_x": bin_x[top], "estimated_peak_y": peak}


def _spectrum_features(
    xs: list[float], ys: list[float], *, eligible: bool, regular_crossings: bool,
) -> dict[str, Any]:
    by_x: dict[float, list[float]] = {}
    for x, y in zip(xs, ys):
        by_x.setdefault(x, []).append(y)
    ordered = sorted(by_x)
    levels = [median(by_x[x]) for x in ordered]
    n = len(levels)
    ranked = sorted(levels)
    baseline = median(ranked[:max(1, n // 5)])
    peaks: list[dict[str, float]] = []
    lo, mid, hi = ranked[n // 20], median(ranked), ranked[n - 1 - n // 20]
    symmetric_oscillation = regular_crossings and min(mid - lo, hi - mid) >= 0.55 * max(mid - lo, hi - mid)
    if eligible and n >= 15 and not symmetric_oscillation:
        filtered = [median(levels[max(0, i - 1):i + 2]) for i in range(n)]
        smooth = [filtered[0], *(sum(filtered[i - 1:i + 2]) / 3 for i in range(1, n - 1)), filtered[-1]]
        noise = median(abs(value - local) for value, local in zip(levels, smooth))
        threshold = max(0.07 * (max(smooth) - baseline), 5 * noise)
        xmin, xmax = ordered[0], ordered[-1]
        span = xmax - xmin
        lookaround = max(6, min(n // 5, 160))
        candidates = []
        for i in range(2, n - 2):
            height = smooth[i]
            if not smooth[i - 1] < height >= smooth[i + 1]:
                continue
            valleys = []
            for step in (-1, 1):
                low = height
                for j in range(i + step, i + step * (lookaround + 1), step):
                    if not 0 <= j < n or smooth[j] > height:
                        break
                    low = min(low, smooth[j])
                valleys.append(low)
            prominence = height - max(valleys)
            if prominence <= threshold:
                continue
            shoulder = height - prominence * 0.5
            left = i - 1
            right = i + 1
            while left > 0 and smooth[left] > shoulder:
                left -= 1
            while right < n - 1 and smooth[right] > shoulder:
                right += 1
            # The shoulders only distinguish narrow structures from broad humps on the host.
            width = ordered[right] - ordered[left]
            if right - left >= 3 and width <= 0.17 * span:
                candidates.append((i, prominence, width))
        for i, prominence, width in sorted(candidates, key=lambda peak: -peak[1]):
            x = ordered[i]
            if all(abs(x - peak["x"]) >= max(0.025 * span, 0.75 * width) for peak in peaks):
                peaks.append({"x": x, "y": smooth[i], "prominence": prominence})
    return {
        "is_multi_peak_spectrum_candidate": len(peaks) >= 2,
        "detected_peak_count": len(peaks),
        "baseline_estimate": baseline,
        "top_peaks_preview": peaks[:6],
    }


def probe_dataset_modeling_features(
    gateway: ToolGateway,
    role: Role,
    dataset_path: str | Path,
    x_column: str | None = None,
    missing_tokens: set[str] | list[str] | None = None,
    line_range: tuple[int, int] | None = None,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
    operator: str | None = None,
) -> dict[str, Any]:
    """Compute pure-Python sanitized data morphology & nonlinearity features via ToolGateway."""
    with gateway.track_tool_call(
        role=role,
        tool_name="probe_dataset_modeling_features",
        sop_step=SopStep.SOP_01_INTAKE,
        state_machine=state_machine,
        lease=lease,
        args_summary=f"dataset={Path(str(dataset_path)).name} x={x_column or 'auto'} line_range={line_range}",
    ) as trace:
        res = _probe_dataset_modeling_features_impl(
            operator=operator,
            gateway=gateway,
            role=role,
            dataset_path=dataset_path,
            x_column=x_column,
            missing_tokens=missing_tokens,
            line_range=line_range,
            state_machine=state_machine,
        )
        trace.result_summary = (
            f"rows={res['total_rows']} channels={len(res['channels'])} "
            f"repeat_groups={res['repeat_group_count']}"
        )
        return res


def _probe_dataset_modeling_features_impl(
    gateway: ToolGateway,
    role: Role,
    dataset_path: str | Path,
    x_column: str | None = None,
    missing_tokens: set[str] | list[str] | None = None,
    line_range: tuple[int, int] | None = None,
    state_machine: TaskStateMachine | None = None,
    operator: str | None = None,
) -> dict[str, Any]:
    safe_path = gateway.resolve_safe_path(
        candidate_path=dataset_path,
        mode="read",
        role=role,
        sop_step=SopStep.SOP_01_INTAKE,
        state_machine=state_machine,
    )
    if not safe_path.exists() or not safe_path.is_file():
        raise FileNotFoundError(f"Dataset not found for probe: {safe_path}")

    table = parse_measurement_table(safe_path.read_bytes(), safe_path.suffix.lower(), line_range=line_range)
    if table.issues:
        raise FormatValidationError("; ".join(table.issues))
    headers, rows, profile = table.headers, table.rows, table.profile
    coordinate_data = None
    if operator == "real_conjugates":
        try:
            readings = conjugates(rows)
            fit_thin_lens(readings)
            coordinate_data = [vars(row) for row in readings]
        except (ArithmeticError, ValueError) as exc:
            raise SelectionBlocked({"errors": [str(exc)]}) from exc
        headers = ["object_distance_m", "image_distance_m"]
        x_column = headers[0]
        profile.column_units.update(dict.fromkeys(headers, "m"))
        table.unit_sources.update(dict.fromkeys(headers, "derived_from_coordinates"))
    miss_set = set(missing_tokens) if missing_tokens is not None else set(DEFAULT_MISSING_TOKENS)

    # Detect hysteresis load/unload pairs before finalizing channels
    hysteresis_pairs = detect_hysteresis_pairs(headers, rows)
    hyst_unit_by_mean = {hp.mean_col: hp.unit_literal for hp in hysteresis_pairs}
    excluded_single_pass = {c for hp in hysteresis_pairs for c in (hp.load_col, hp.unload_col)}

    # Identify numeric columns (excluding metadata/unit/remark/ledger columns)
    numeric_cols: list[str] = []
    parsed_col_vals: dict[str, list[float | None]] = {}
    for h in headers:
        if h.strip().lower() in _METADATA_COLUMNS:
            continue
        vals = [_parse_float(r.get(h), miss_set) for r in rows]
        has_num = sum(1 for v in vals if v is not None) >= 1
        if has_num or (x_column and h == x_column):
            # Strict guard: raise NON_NUMERIC_ROW_LOSS_BLOCKED if column mixes dirty text
            strict_vals = validate_numeric_column_values(rows, h, allow_all_missing=True)
            parsed_col_vals[h] = strict_vals
            if has_num:
                numeric_cols.append(h)

    # Ensure derived hysteresis mean columns exist in numeric_cols & parsed_col_vals
    for hp in hysteresis_pairs:
        if hp.mean_col not in parsed_col_vals:
            l_vals = validate_numeric_column_values(rows, hp.load_col, allow_all_missing=True)
            u_vals = validate_numeric_column_values(rows, hp.unload_col, allow_all_missing=True)
            parsed_col_vals[hp.mean_col] = [
                ((lv + uv) / 2.0) if (lv is not None and uv is not None) else None
                for lv, uv in zip(l_vals, u_vals)
            ]
        if hp.mean_col not in numeric_cols:
            numeric_cols.append(hp.mean_col)

    if not numeric_cols:
        raise ValueError(f"No numeric measurement columns found in {safe_path.name}")

    # Pick x_column: explicit -> temperature-like header -> first non-hysteresis numeric column
    if x_column and x_column in parsed_col_vals:
        chosen_x = x_column
    else:
        non_hyst_numeric = [h for h in numeric_cols if h not in excluded_single_pass and h not in hyst_unit_by_mean]
        chosen_x = next(
            (h for h in (non_hyst_numeric or numeric_cols) if _TEMP_COL_RE.search(h)),
            (non_hyst_numeric or numeric_cols)[0],
        )

    x_unit_literal = profile.column_units.get(chosen_x, "")
    if "temp_unit" in headers and _TEMP_COL_RE.search(chosen_x):
        tu_vals = [str(r.get("temp_unit", "")).strip() for r in rows if str(r.get("temp_unit", "")).strip()]
        if tu_vals:
            if any(not _same_unit(x_unit_literal or tu_vals[0], value) for value in tu_vals):
                raise FormatValidationError(f"Conflicting temperature units for {chosen_x}")
            if not x_unit_literal:
                x_unit_literal = tu_vals[0]
                table.unit_sources[chosen_x] = "metadata"
    x_is_temp = bool(_TEMP_COL_RE.search(chosen_x)) or temperature_scale(x_unit_literal) is not None
    x_is_time = _compatible_units(x_unit_literal, "s")
    x_vals = parsed_col_vals[chosen_x]

    # Analyze repeat groups along x_column
    x_groups = count_measurements_by_x(x_vals)
    unique_x_count = len(x_groups)
    repeat_group_sizes = [x_groups[k] for k in sorted(x_groups)]
    has_repeat_groups = operator != "real_conjugates" and any(sz >= 2 for sz in repeat_group_sizes)
    repeat_group_count = unique_x_count if has_repeat_groups else 0

    # Analyze dependent numeric channels (single-pass load/unload excluded; mean column retained)
    y_cols = [h for h in numeric_cols if h != chosen_x and h not in excluded_single_pass]
    channels: list[dict[str, Any]] = []
    paired = {}
    for ch in y_cols:
        y_vals = parsed_col_vals[ch]
        paired_x: list[float] = []
        paired_y: list[float] = []
        missing_count = 0
        for xv, yv in zip(x_vals, y_vals):
            if xv is None or yv is None:
                missing_count += 1
            else:
                paired_x.append(xv)
                paired_y.append(yv)

        valid_n = len(paired_y)
        if valid_n == 0:
            continue
        paired[ch] = (paired_x, paired_y)

        min_v = min(paired_y)
        max_v = max(paired_y)
        dyn_ratio = round(max_v / min_v, 4) if min_v > 0.0 else None
        mono = _compute_monotonicity(paired_x, paired_y)
        lin_r2 = _polyfit_r2(paired_x, paired_y, 1) if valid_n >= 3 else None
        poly2_r2 = _polyfit_r2(paired_x, paired_y, 2) if valid_n >= 4 else None
        poly3_r2 = _polyfit_r2(paired_x, paired_y, 3) if valid_n >= 5 else None

        pos_pairs = [(xv, yv) for xv, yv in zip(paired_x, paired_y) if yv > 0.0]
        exp_log_r2 = (
            _polyfit_r2([p[0] for p in pos_pairs], [math.log(p[1]) for p in pos_pairs], 1)
            if len(pos_pairs) >= 4
            else None
        )

        inv_t = (
            arrhenius_comparison(paired_x, paired_y, celsius=temperature_scale(x_unit_literal) != "K")
            if x_is_temp else {}
        )
        arrhenius_r2 = inv_t.get("model_comparison", {}).get("constant_b", {}).get("fit_space_r2")

        poly_candidates = [v for v in (poly2_r2, poly3_r2) if v is not None]
        curv_gain_poly2 = (
            round(poly2_r2 - lin_r2, 6)
            if (poly2_r2 is not None and lin_r2 is not None)
            else None
        )
        curv_gain_max = (
            round(max(poly_candidates) - lin_r2, 6)
            if (poly_candidates and lin_r2 is not None)
            else None
        )
        best_poly_degree = (
            3
            if (poly3_r2 is not None and (poly2_r2 is None or poly3_r2 > poly2_r2))
            else (2 if poly2_r2 is not None else None)
        )

        oscillation = _oscillation_features(
            paired_x, paired_y, lin_r2, x_is_time,
        )
        spectrum = _spectrum_features(
            paired_x, paired_y, eligible=not (x_is_time or x_is_temp),
            regular_crossings=oscillation["has_regular_zero_crossings"],
        )
        channels.append(
            {
                "channel_name": ch,
                "y_unit_literal": profile.column_units.get(ch) or hyst_unit_by_mean.get(ch, ""),
                "valid_n": valid_n,
                "unique_x_count": len(set(paired_x)),
                "missing_count": missing_count,
                "min_val": round(min_v, 6),
                "max_val": round(max_v, 6),
                "dynamic_range_ratio": dyn_ratio,
                "monotonicity": mono,
                "linear_r2": lin_r2,
                **curvature_features(paired_x, paired_y, lin_r2),
                **input_referred_loocv_fields(paired_x, paired_y, x_unit_literal),
                "poly2_r2": poly2_r2,
                "poly3_r2": poly3_r2,
                "arrhenius_log_r2": arrhenius_r2,
                **inv_t,
                "exp_log_r2": exp_log_r2,
                "curvature_gain_poly2": curv_gain_poly2,
                "curvature_gain_max": curv_gain_max,
                "best_poly_degree": best_poly_degree,
                "curvature_gain": curv_gain_max,
                **oscillation,
                **spectrum,
                **_peak_features(
                    paired_x, paired_y, lin_r2,
                    oscillation["is_oscillatory_candidate"] or spectrum["is_multi_peak_spectrum_candidate"],
                ),
            }
        )

    for idx, channel in enumerate(channels):
        channel["is_derivative_noise_candidate"] = False
        if not x_is_time:
            continue
        for near in channels[max(0, idx - 1):idx] + channels[idx + 1:idx + 2]:
            unit = str(near["y_unit_literal"])
            noisy_crossings = (
                near["is_oscillatory_candidate"] and not channel["is_oscillatory_candidate"]
                and channel["zero_crossing_count"] > 2 * near["zero_crossing_count"]
            )
            if not (channel["crest_factor"] >= 4 or noisy_crossings):
                continue
            if not unit or not _compatible_units(channel["y_unit_literal"], f"({unit})/({x_unit_literal})"):
                continue
            channel["is_derivative_noise_candidate"] = True
            if near["is_oscillatory_candidate"] and channel["valid_n"] >= 12:
                channel["oscillation_reference_channel"] = near["channel_name"]
                break

    return {
        "dataset_path": str(safe_path),
        "candidate_ledgers": {
            c["channel_name"]: build_ledger(
                c, *paired[c["channel_name"]], x_unit_literal, time_series=x_is_time,
                physical_model="thin_lens" if coordinate_data else None, coordinate_data=coordinate_data,
            ).model_dump(mode="json") for c in channels
        },
        "dataset_filename": safe_path.name,
        "detected_encoding": profile.encoding,
        "detected_delimiter": profile.delimiter,
        "total_rows": len(rows),
        "x_column": chosen_x,
        "x_unit_literal": x_unit_literal,
        "unit_sources": table.unit_sources,
        "x_is_temperature": x_is_temp,
        "unique_x_count": unique_x_count,
        "has_repeat_groups": has_repeat_groups,
        "repeat_group_count": repeat_group_count,
        "repeat_group_sizes": repeat_group_sizes,
        "hysteresis_pairs": [hp.model_dump(mode="json") for hp in hysteresis_pairs],
        "channels": channels,
    }
