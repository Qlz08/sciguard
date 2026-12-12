"""Multi-table dataset bundle ingestion, 4-role classifier, heterogeneous concat guard,
non-numeric row-loss interception, hysteresis pair enforcement, and sandbox staging.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path
from typing import Any

from ..kernel.audit_log import SecretRedactor
from ..kernel.config import resolve_safe_task_child
from ..kernel.gateway import ToolGateway
from ..kernel.schemas import (
    DatasetTableSpec,
    ExperimentDatasetBundle,
    FormatValidationError,
    HysteresisPairSpec,
    Lease,
    Role,
    SopStep,
    TableRole,
)
from ..kernel.state_machine import TaskStateMachine

VALID_MISSING_PLACEHOLDERS: set[str] = {
    "",
    "未记录",
    "缺失",
    "无",
    "NA",
    "N/A",
    "n/a",
    "null",
    "NULL",
    "None",
    "NaN",
    "nan",
    "-",
    "--",
}

_PARAM_NAME_COL_ALIASES: set[str] = {
    "parameter",
    "param",
    "param_name",
    "quantity",
    "name",
    "var",
    "variable",
    "symbol",
    "参数",
    "参数名",
    "物理量",
}
_VALUE_COL_ALIASES: set[str] = {
    "value",
    "val",
    "measured_value",
    "reading",
    "数值",
    "测量值",
    "实测值",
}
_UNIT_COL_ALIASES: set[str] = {
    "unit",
    "units",
    "delta_unit",
    "单位",
    "length_unit",
    "temp_unit",
    "voltage_unit",
    "current_unit",
    "x_unit",
    "y_unit",
}
_INSTRUMENT_ID_ALIASES: set[str] = {
    "instrument_id",
    "device_id",
    "meter_id",
    "tool_id",
    "timer_id",
    "therm_id",
    "仪器编号",
    "设备编号",
}
_LEDGER_TARGET_ALIASES: set[str] = {
    "applies_to",
    "target_column",
    "target_param",
    "parameter",
    "param",
    "column_name",
}
_DELTA_INST_ALIASES: set[str] = {
    "delta_inst",
    "delta_instr",
    "max_error",
    "tolerance",
    "uncertainty_b",
    "accuracy",
    "mpe",
    "允许误差",
    "仪器误差",
    "示值误差",
}
_LEDGER_AUX_ALIASES: set[str] = {
    "instrument_name",
    "name_cn",
    "delta_unit",
    "distribution",
    "k_factor",
}
_TEXT_META_COLS: set[str] = {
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
    "operator",
    "实验者",
    "notes",
    "remark",
    "备注",
} | _PARAM_NAME_COL_ALIASES | _UNIT_COL_ALIASES | _INSTRUMENT_ID_ALIASES | _LEDGER_TARGET_ALIASES | _LEDGER_AUX_ALIASES

_PAIR_TOKEN_GROUPS: tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    (("loading", "load"), ("unloading", "unload"), ("avg", "mean", "average")),
    (("heating", "heat"), ("cooling", "cool"), ("avg", "mean", "average")),
    (("increasing", "inc"), ("decreasing", "dec"), ("avg", "mean", "average")),
    (("up",), ("down",), ("avg", "mean", "average")),
    (("forward",), ("reverse",), ("avg", "mean", "average")),
    (("加载",), ("卸载",), ("均值", "平均")),
    (("升温",), ("降温",), ("均值", "平均")),
    (("增载",), ("减载",), ("均值", "平均")),
    (("正程",), ("回程",), ("均值", "平均")),
    (("上升",), ("下降",), ("均值", "平均")),
)


def _decode_bytes(raw_bytes: bytes) -> tuple[str, str]:
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw_bytes.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace"), "utf-8-replace"


def _detect_delimiter(sample_text: str) -> str:
    first_lines = [ln for ln in sample_text.splitlines() if ln.strip()][:5]
    for delim in ("\t", ";", "|", ","):
        counts = [ln.count(delim) for ln in first_lines]
        if counts and min(counts) >= 1:
            return delim
    return ","


def _parse_tabular_lines(
    raw_lines: list[str],
    delim: str | None = None,
) -> tuple[list[str], list[dict[str, str]], str]:
    block_text = "\n".join(raw_lines)
    eff_delim = delim or _detect_delimiter(block_text)
    reader = csv.reader(io.StringIO(block_text), delimiter=eff_delim)
    all_rows = list(reader)
    if not all_rows:
        return [], [], eff_delim
    headers = [h.strip() for h in all_rows[0]]
    rows: list[dict[str, str]] = []
    for raw_row in all_rows[1:]:
        if not raw_row or all(not str(c).strip() for c in raw_row):
            continue
        padded = list(raw_row) + [""] * max(0, len(headers) - len(raw_row))
        rows.append({headers[i]: str(padded[i]) for i in range(len(headers))})
    return headers, rows, eff_delim


def split_multi_section_tabular_text(raw_text: str) -> list[dict[str, Any]]:
    """Split blank-line-separated heterogeneous sections inside one CSV/TSV without altering rows."""
    lines = raw_text.splitlines()
    blocks: list[tuple[int, int, list[str]]] = []
    cur_lines: list[str] = []
    cur_start: int | None = None

    def _is_sep(ln: str) -> bool:
        stripped = ln.strip()
        if not stripped:
            return True
        if stripped.startswith("#"):
            return True
        return stripped.strip(",;\t| ") == ""

    for line_no, ln in enumerate(lines, start=1):
        if _is_sep(ln):
            if cur_lines and cur_start is not None:
                blocks.append((cur_start, line_no - 1, cur_lines))
                cur_lines = []
                cur_start = None
            continue
        if cur_start is None:
            cur_start = line_no
        cur_lines.append(ln)

    if cur_lines and cur_start is not None:
        blocks.append((cur_start, len(lines), cur_lines))

    if len(blocks) < 2:
        return []

    parsed_blocks: list[dict[str, Any]] = []
    for sec_idx, (s_start, s_end, b_lines) in enumerate(blocks, start=1):
        headers, rows, delim = _parse_tabular_lines(b_lines)
        if not headers or not rows:
            continue
        raw_section_text = "\n".join(b_lines) + "\n"
        sec_sha = hashlib.sha256(raw_section_text.encode("utf-8")).hexdigest()
        parsed_blocks.append(
            {
                "section_index": sec_idx,
                "source_line_start": s_start,
                "source_line_end": s_end,
                "headers": headers,
                "rows": rows,
                "delimiter": delim,
                "raw_section_text": raw_section_text,
                "section_sha256": sec_sha,
            }
        )

    if len(parsed_blocks) < 2:
        return []

    distinct_headers = {tuple(b["headers"]) for b in parsed_blocks}
    if len(distinct_headers) < 2:
        return []
    return parsed_blocks


def _clean_path_str(value: str | Path) -> str:
    """Strip surrounding whitespace and matching outer single/double quotes from path inputs."""
    s = str(value or "").strip()
    while len(s) >= 2 and s[0] == s[-1] and s[0] in {'"', "'"} and s[0] not in s[1:-1]:
        s = s[1:-1].strip()
    return s


def is_multi_section_file(file_path: Path | str) -> bool:
    """Return True when a single tabular file holds 2+ blank-line-separated heterogeneous sections."""
    cleaned = _clean_path_str(file_path)
    if not cleaned:
        return False
    p = Path(cleaned)
    if not p.is_file():
        return False
    raw_bytes = p.read_bytes()
    raw_text, _ = _decode_bytes(raw_bytes)
    return len(split_multi_section_tabular_text(raw_text)) > 1


def _read_tabular_file(file_path: Path | str) -> tuple[list[str], list[dict[str, str]], str, str, str]:
    p = Path(_clean_path_str(file_path))
    raw_bytes = p.read_bytes()
    table_sha = hashlib.sha256(raw_bytes).hexdigest()
    raw_text, enc = _decode_bytes(raw_bytes)
    delim = _detect_delimiter(raw_text)
    headers, rows, delim = _parse_tabular_lines(raw_text.splitlines(), delim=delim)
    return headers, rows, enc, delim, table_sha


_UNIT_STEMS = {
    "A": {"current", "currents", "i", "电流"},
    "V": {"voltage", "voltages", "u", "v", "电压"},
    "K": {"temperature", "temp", "t", "温度"},
    "C": {"temperature", "temp", "t", "温度"},
    "N": {"force", "load", "weight", "f", "力"},
}


def header_unit_evidence(header: str) -> tuple[str, str]:
    """Return a literal (or ambiguous candidate) and its source without guessing from a channel ID."""
    h = header.strip()
    closing = h[-1:]
    opening = {")": "(", "]": "["}.get(closing)
    if opening:
        depth = 1
        for index in range(len(h) - 2, -1, -1):
            if h[index] == closing:
                depth += 1
            elif h[index] == opening:
                depth -= 1
                if depth == 0:
                    unit = h[index + 1:-1].strip()
                    if unit:
                        return unit, "brackets"
                    break
    if "/" in h:
        return h.split("/", 1)[1].strip(), "slash"
    m_under = re.search(
        r"_(cm|mm|um|nm|m|C|K|mV|uV|V|mA|uA|A|kΩ|Ω|ohm|THz|Hz|(?-i:N)|kg|g|ms|s)$",
        h,
        re.IGNORECASE,
    )
    if m_under:
        unit = m_under.group(1)
        stems = _UNIT_STEMS.get(unit.upper())
        stem = h[:m_under.start()].casefold().split("_")[-1]
        if stems and stem not in stems:
            return unit, "ambiguous_suffix"
        return unit, "field_suffix"
    return "", "missing"


def _extract_unit_from_header(header: str) -> str:
    unit, source = header_unit_evidence(header)
    return "" if source == "ambiguous_suffix" else unit


def validate_numeric_column_values(
    rows: list[dict[str, Any]],
    column: str,
    *,
    allow_all_missing: bool = True,
) -> list[float | None]:
    """Parse numeric column strictly, distinguishing missing placeholders from dirty non-numeric text.

    Raises `FormatValidationError` with `error_code="NON_NUMERIC_ROW_LOSS_BLOCKED"` on any
    unexpected non-numeric string outside `VALID_MISSING_PLACEHOLDERS`.
    """
    redactor = SecretRedactor()
    parsed: list[float | None] = []
    violations: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        raw_val = row.get(column)
        s = str(raw_val if raw_val is not None else "").strip()
        if s in VALID_MISSING_PLACEHOLDERS:
            parsed.append(None)
            continue
        try:
            num = float(s)
        except ValueError:
            violations.append(
                {
                    "column": column,
                    "row_number": idx + 2,
                    "raw_sample": redactor.redact_str(s[:60]),
                }
            )
            continue
        if not math.isfinite(num):
            violations.append(
                {
                    "column": column,
                    "row_number": idx + 2,
                    "raw_sample": redactor.redact_str(s[:60]),
                }
            )
            continue
        parsed.append(num)

    if violations:
        sample = violations[0]
        raise FormatValidationError(
            f"NON_NUMERIC_ROW_LOSS_BLOCKED: column '{column}' contains non-numeric dirty value "
            f"'{sample['raw_sample']}' at row {sample['row_number']} (total={len(violations)}).",
            error_code="NON_NUMERIC_ROW_LOSS_BLOCKED",
            details={"column": column, "violations": violations},
        )
    if not allow_all_missing and rows and all(v is None for v in parsed):
        raise FormatValidationError(
            f"NON_NUMERIC_ROW_LOSS_BLOCKED: required numeric column '{column}' has no valid numeric entries.",
            error_code="NON_NUMERIC_ROW_LOSS_BLOCKED",
            details={"column": column, "violations": []},
        )
    return parsed


def _canonical_pair_stem(header: str, tokens: tuple[str, ...]) -> tuple[str, str] | None:
    """Replace matched pair token inside header with `{PAIR}` stem if bounded cleanly."""
    h = header.strip()
    is_ascii = all(ord(ch) < 128 for ch in "".join(tokens))
    for tok in sorted(tokens, key=len, reverse=True):
        if is_ascii:
            pat = re.compile(rf"(^|[_\s/\(\)\[\]\-])({re.escape(tok)})(?=$|[_\s/\(\)\[\]\-])", re.IGNORECASE)
            m = pat.search(h)
            if m:
                stem = (h[: m.start(2)] + "{PAIR}" + h[m.end(2) :]).lower()
                return stem, m.group(2)
        else:
            idx = h.find(tok)
            if idx != -1:
                stem = (h[:idx] + "{PAIR}" + h[idx + len(tok) :]).lower()
                return stem, tok
    return None


def _build_derived_mean_name(load_header: str, matched_tok: str) -> str:
    rep = "均值" if any(ord(c) >= 128 for c in matched_tok) else "avg"
    if all(ord(c) < 128 for c in matched_tok):
        pat = re.compile(rf"(^|[_\s/\(\)\[\]\-])({re.escape(matched_tok)})(?=$|[_\s/\(\)\[\]\-])", re.IGNORECASE)
        m = pat.search(load_header)
        if m:
            return load_header[: m.start(2)] + rep + load_header[m.end(2) :]
    idx = load_header.find(matched_tok)
    if idx != -1:
        return load_header[:idx] + rep + load_header[idx + len(matched_tok) :]
    return f"{load_header}_{rep}"


def detect_hysteresis_pairs(
    headers: list[str],
    rows: list[dict[str, Any]] | None = None,
    mean_tol: float = 1e-5,
) -> list[HysteresisPairSpec]:
    """Identify paired loading/unloading columns and verify or specify derived mean column."""
    pairs: list[HysteresisPairSpec] = []
    used_headers: set[str] = set()

    for load_toks, unload_toks, mean_toks in _PAIR_TOKEN_GROUPS:
        load_by_stem: dict[str, tuple[str, str]] = {}
        unload_by_stem: dict[str, str] = {}
        mean_by_stem: dict[str, str] = {}

        for h in headers:
            if h in used_headers:
                continue
            lm = _canonical_pair_stem(h, load_toks)
            if lm is not None:
                load_by_stem.setdefault(lm[0], (h, lm[1]))
                continue
            um = _canonical_pair_stem(h, unload_toks)
            if um is not None:
                unload_by_stem.setdefault(um[0], h)
                continue
            mm = _canonical_pair_stem(h, mean_toks)
            if mm is not None:
                mean_by_stem.setdefault(mm[0], h)

        for stem, (load_col, matched_tok) in load_by_stem.items():
            unload_col = unload_by_stem.get(stem)
            if not unload_col:
                continue
            existing_mean = mean_by_stem.get(stem)
            mean_col = existing_mean or _build_derived_mean_name(load_col, matched_tok)
            mean_source = "existing_verified" if existing_mean else "derived_mean"
            unit_lit = _extract_unit_from_header(mean_col) or _extract_unit_from_header(load_col)

            max_backlash: float | None = None
            mean_backlash: float | None = None
            max_disc: float | None = None
            if rows is not None:
                l_vals = validate_numeric_column_values(rows, load_col)
                u_vals = validate_numeric_column_values(rows, unload_col)
                diffs: list[float] = []
                abs_diffs: list[float] = []
                m_vals = validate_numeric_column_values(rows, existing_mean) if existing_mean else []
                discs: list[float] = []
                for idx, (lv, uv) in enumerate(zip(l_vals, u_vals)):
                    if lv is None or uv is None:
                        continue
                    diffs.append(lv - uv)
                    abs_diffs.append(abs(lv - uv))
                    if existing_mean and idx < len(m_vals) and m_vals[idx] is not None:
                        discs.append(abs(float(m_vals[idx]) - (lv + uv) / 2.0))
                if abs_diffs:
                    max_backlash = round(max(abs_diffs), 8)
                    mean_backlash = round(sum(diffs) / len(diffs), 8)
                if discs:
                    max_disc = round(max(discs), 9)
                if existing_mean and max_disc is not None and max_disc > mean_tol:
                    # Keep recorded discrepancy so downstream validation / auditor rejects explicitly
                    pass

            pairs.append(
                HysteresisPairSpec(
                    load_col=load_col,
                    unload_col=unload_col,
                    mean_col=mean_col,
                    mean_source=mean_source,  # type: ignore[arg-type]
                    unit_literal=unit_lit,
                    max_backlash=max_backlash,
                    mean_backlash=mean_backlash,
                    max_mean_discrepancy=max_disc,
                )
            )
            used_headers.add(load_col)
            used_headers.add(unload_col)
            if existing_mean:
                used_headers.add(existing_mean)

    return pairs


def _find_header_by_aliases(headers: list[str], aliases: set[str]) -> str | None:
    for h in headers:
        if h.strip().lower() in aliases:
            return h
    return None


def classify_table_role(headers: list[str], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministically classify table role and partition long-table static/repeat parameters."""
    param_col = _find_header_by_aliases(headers, _PARAM_NAME_COL_ALIASES)
    val_col = _find_header_by_aliases(headers, _VALUE_COL_ALIASES)
    inst_col = _find_header_by_aliases(headers, _INSTRUMENT_ID_ALIASES)
    delta_col = _find_header_by_aliases(headers, _DELTA_INST_ALIASES)
    target_col = _find_header_by_aliases(headers, _LEDGER_TARGET_ALIASES - _PARAM_NAME_COL_ALIASES)

    inline_ledger_cols: list[str] = []
    if delta_col:
        for cand in (inst_col, delta_col, _find_header_by_aliases(headers, {"delta_unit"}), _find_header_by_aliases(headers, {"distribution"}), _find_header_by_aliases(headers, {"k_factor"})):
            if cand and cand not in inline_ledger_cols:
                inline_ledger_cols.append(cand)

    # 1) Long-form parameter / repeat table (has parameter name col + value col)
    if param_col and val_col:
        validate_numeric_column_values(rows, val_col, allow_all_missing=False)
        if delta_col:
            validate_numeric_column_values(rows, delta_col, allow_all_missing=True)

        counts: dict[str, int] = {}
        order: list[str] = []
        for idx, r in enumerate(rows):
            pname = str(r.get(param_col, "")).strip()
            if not pname:
                raise FormatValidationError(
                    f"NON_NUMERIC_ROW_LOSS_BLOCKED: blank parameter name in long table at row {idx + 2}.",
                    error_code="NON_NUMERIC_ROW_LOSS_BLOCKED",
                    details={"column": param_col, "row_number": idx + 2},
                )
            if pname not in counts:
                counts[pname] = 0
                order.append(pname)
            counts[pname] += 1

        static_names = [p for p in order if counts[p] == 1]
        repeat_names = [p for p in order if counts[p] >= 2]
        if static_names and repeat_names:
            role: TableRole = "mixed_long_params"
        elif repeat_names:
            role = "repeat_measurements"
        else:
            role = "static_params"

        return {
            "role": role,
            "static_param_names": static_names,
            "repeat_group_names": repeat_names,
            "inline_ledger_columns": inline_ledger_cols,
            "hysteresis_pairs": [],
        }

    # 2) Dedicated external instrument ledger table
    if delta_col and (inst_col or target_col):
        non_meta_series = [
            h
            for h in headers
            if h.strip().lower() not in (_TEXT_META_COLS | _DELTA_INST_ALIASES | _LEDGER_AUX_ALIASES)
        ]
        if len(non_meta_series) < 2:
            validate_numeric_column_values(rows, delta_col, allow_all_missing=False)
            return {
                "role": "instrument_ledger",
                "static_param_names": [],
                "repeat_group_names": [],
                "inline_ledger_columns": [],
                "hysteresis_pairs": [],
            }

    # 3) Wide measurement series table (x-y / multi-channel / hysteresis)
    hyst_pairs = detect_hysteresis_pairs(headers, rows)
    hyst_cols = {c for hp in hyst_pairs for c in (hp.load_col, hp.unload_col)}
    hyst_cols |= {hp.mean_col for hp in hyst_pairs if hp.mean_source == "existing_verified"}

    for h in headers:
        hl = h.strip().lower()
        if hl in _TEXT_META_COLS or hl in _DELTA_INST_ALIASES:
            continue
        if h in hyst_cols:
            # Already strictly validated by detect_hysteresis_pairs
            continue
        # Check if this column has any numeric entry; if so, enforce strict numeric validation (zero dirty text)
        has_any_num = False
        for r in rows:
            s = str(r.get(h, "") or "").strip()
            if s in VALID_MISSING_PLACEHOLDERS:
                continue
            try:
                if math.isfinite(float(s)):
                    has_any_num = True
                    break
            except ValueError:
                continue
        if has_any_num:
            validate_numeric_column_values(rows, h, allow_all_missing=True)

    if delta_col:
        validate_numeric_column_values(rows, delta_col, allow_all_missing=True)

    return {
        "role": "series_measurements",
        "static_param_names": [],
        "repeat_group_names": [],
        "inline_ledger_columns": inline_ledger_cols,
        "hysteresis_pairs": hyst_pairs,
    }


def validate_no_heterogeneous_concat(table_specs: list[DatasetTableSpec | dict[str, Any]]) -> None:
    """Block attempts to vertically concatenate heterogeneous long-param and wide-series/ledger tables."""
    long_roles = {"static_params", "repeat_measurements", "mixed_long_params"}
    wide_roles = {"series_measurements", "instrument_ledger"}

    long_ids: list[str] = []
    wide_ids: list[str] = []
    for idx, item in enumerate(table_specs):
        if isinstance(item, DatasetTableSpec):
            tid = item.table_id
            role = item.role
            headers = item.headers
        else:
            tid = str(item.get("table_id") or item.get("source_path") or f"table_{idx}")
            role = str(item.get("role") or "").strip()
            headers = [str(h) for h in (item.get("headers") or [])]

        if not role and headers:
            is_long = bool(_find_header_by_aliases(headers, _PARAM_NAME_COL_ALIASES) and _find_header_by_aliases(headers, _VALUE_COL_ALIASES))
            role = "mixed_long_params" if is_long else "series_measurements"

        if role in long_roles:
            long_ids.append(tid)
        elif role in wide_roles:
            wide_ids.append(tid)

    if long_ids and wide_ids:
        raise FormatValidationError(
            "HETEROGENEOUS_TABLE_MERGE_FORBIDDEN: 禁止将异构长表（静态标量/重复测量参数表 "
            f"{long_ids}）与宽表（测量序列/台账表 {wide_ids}）纵向拼接为单一 CSV；"
            "必须保持多表分离并以 ExperimentDatasetBundle 接入。",
            error_code="HETEROGENEOUS_TABLE_MERGE_FORBIDDEN",
            details={"long_tables": long_ids, "wide_tables": wide_ids},
        )


def _expand_bundle_source_paths(
    gateway: ToolGateway,
    source_inputs: str | Path | list[str | Path],
    role: Role,
    state_machine: TaskStateMachine | None = None,
) -> tuple[Path, list[Path]]:
    if isinstance(source_inputs, (str, Path)):
        raw_s = _clean_path_str(source_inputs)
        if any(sep in raw_s for sep in (",", ";")) and not Path(raw_s).exists():
            candidates = [
                Path(_clean_path_str(seg))
                for seg in re.split(r"[,;]", raw_s)
                if _clean_path_str(seg)
            ]
        elif raw_s:
            candidates = [Path(raw_s)]
        else:
            candidates = []
    else:
        candidates = [Path(_clean_path_str(p)) for p in source_inputs if _clean_path_str(p)]

    if not candidates:
        raise FileNotFoundError("No dataset paths supplied for ExperimentDatasetBundle.")

    resolved_files: list[Path] = []
    root_dir: Path | None = None
    for cand in candidates:
        safe = gateway.resolve_safe_path(
            candidate_path=cand,
            mode="read",
            role=role,
            sop_step=SopStep.SOP_01_INTAKE,
            state_machine=state_machine,
        )
        if not safe.exists():
            raise FileNotFoundError(f"Bundle path not found: {safe}")
        if safe.is_dir():
            if root_dir is None:
                root_dir = safe
            dir_files = sorted(
                p for p in safe.iterdir()
                if p.is_file() and p.suffix.lower() in {".csv", ".tsv"}
            )
            if not dir_files:
                raise FileNotFoundError(f"No .csv/.tsv files found in bundle directory: {safe}")
            for df in dir_files:
                resolved_files.append(
                    gateway.resolve_safe_path(
                        candidate_path=df,
                        mode="read",
                        role=role,
                        sop_step=SopStep.SOP_01_INTAKE,
                        state_machine=state_machine,
                    )
                )
        else:
            if root_dir is None:
                root_dir = safe.parent
            resolved_files.append(safe)

    # Deduplicate preserving order
    unique_files: list[Path] = []
    seen_paths: set[str] = set()
    for p in resolved_files:
        key = str(p)
        if key not in seen_paths:
            seen_paths.add(key)
            unique_files.append(p)
    assert root_dir is not None
    return root_dir, unique_files


def inspect_dataset_bundle(
    gateway: ToolGateway,
    source_inputs: str | Path | list[str | Path],
    role: Role = Role.L1_ORCHESTRATOR,
    bundle_id: str | None = None,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
) -> ExperimentDatasetBundle:
    """Safely inspect a multi-table directory/file list via ToolGateway and build ExperimentDatasetBundle."""
    src_desc = (
        f"list[{len(source_inputs)}]"
        if isinstance(source_inputs, list)
        else Path(_clean_path_str(source_inputs)).name
    )
    with gateway.track_tool_call(
        role=role,
        tool_name="inspect_dataset_bundle",
        sop_step=SopStep.SOP_01_INTAKE,
        state_machine=state_machine,
        lease=lease,
        args_summary=f"source={src_desc} bundle_id={bundle_id or 'auto'}",
    ) as trace:
        bundle = _inspect_dataset_bundle_impl(
            gateway=gateway,
            source_inputs=source_inputs,
            role=role,
            bundle_id=bundle_id,
            state_machine=state_machine,
        )
        trace.result_summary = (
            f"bundle={bundle.bundle_id} tables={len(bundle.tables)} ledger={bundle.ledger_source}"
        )
        return bundle


def _inspect_dataset_bundle_impl(
    gateway: ToolGateway,
    source_inputs: str | Path | list[str | Path],
    role: Role = Role.L1_ORCHESTRATOR,
    bundle_id: str | None = None,
    state_machine: TaskStateMachine | None = None,
) -> ExperimentDatasetBundle:
    root_dir, file_paths = _expand_bundle_source_paths(
        gateway=gateway,
        source_inputs=source_inputs,
        role=role,
        state_machine=state_machine,
    )

    specs: list[DatasetTableSpec] = []
    static_all: list[str] = []
    repeat_all: list[str] = []
    series_ids: list[str] = []
    used_ids: set[str] = set()
    used_staged: set[str] = set()
    has_dedicated_ledger = False
    has_inline_ledger = False

    for idx, fpath in enumerate(file_paths, start=1):
        raw_bytes = fpath.read_bytes()
        raw_text, enc = _decode_bytes(raw_bytes)
        sections = split_multi_section_tabular_text(raw_text)

        if len(sections) > 1:
            base_stem = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff]+", "_", fpath.stem).strip("_") or f"table_{idx}"
            for sec in sections:
                sec_no = int(sec["section_index"])
                headers = sec["headers"]
                rows = sec["rows"]
                delim = sec["delimiter"]
                tsha = sec["section_sha256"]
                cls = classify_table_role(headers, rows)

                tid = f"{base_stem}_sec{sec_no}"
                if tid in used_ids:
                    tid = f"{base_stem}_{idx}_sec{sec_no}"
                used_ids.add(tid)

                staged_name = f"{tid}{fpath.suffix}"
                if staged_name in used_staged:
                    staged_name = f"{tid}_{idx}{fpath.suffix}"
                used_staged.add(staged_name)

                trole: TableRole = cls["role"]
                if trole == "instrument_ledger":
                    has_dedicated_ledger = True
                if cls["inline_ledger_columns"]:
                    has_inline_ledger = True
                if trole == "series_measurements":
                    series_ids.append(tid)

                for p in cls["static_param_names"]:
                    if p not in static_all:
                        static_all.append(p)
                for p in cls["repeat_group_names"]:
                    if p not in repeat_all:
                        repeat_all.append(p)

                specs.append(
                    DatasetTableSpec(
                        table_id=tid,
                        source_path=str(fpath),
                        staged_filename=staged_name,
                        role=trole,
                        headers=headers,
                        row_count=len(rows),
                        detected_encoding=enc,
                        detected_delimiter=delim,
                        inline_ledger_columns=cls["inline_ledger_columns"],
                        hysteresis_pairs=cls["hysteresis_pairs"],
                        section_index=sec_no,
                        source_line_start=int(sec["source_line_start"]),
                        source_line_end=int(sec["source_line_end"]),
                        table_sha256=tsha,
                    )
                )
            continue

        headers, rows, enc, delim, tsha = _read_tabular_file(fpath)
        cls = classify_table_role(headers, rows)

        base_tid = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff]+", "_", fpath.stem).strip("_") or f"table_{idx}"
        tid = base_tid
        if tid in used_ids:
            tid = f"{base_tid}_{idx}"
        used_ids.add(tid)

        staged_name = fpath.name
        if staged_name in used_staged:
            staged_name = f"{tid}{fpath.suffix}"
        used_staged.add(staged_name)

        trole: TableRole = cls["role"]
        if trole == "instrument_ledger":
            has_dedicated_ledger = True
        if cls["inline_ledger_columns"]:
            has_inline_ledger = True
        if trole == "series_measurements":
            series_ids.append(tid)

        for p in cls["static_param_names"]:
            if p not in static_all:
                static_all.append(p)
        for p in cls["repeat_group_names"]:
            if p not in repeat_all:
                repeat_all.append(p)

        specs.append(
            DatasetTableSpec(
                table_id=tid,
                source_path=str(fpath),
                staged_filename=staged_name,
                role=trole,
                headers=headers,
                row_count=len(rows),
                detected_encoding=enc,
                detected_delimiter=delim,
                inline_ledger_columns=cls["inline_ledger_columns"],
                hysteresis_pairs=cls["hysteresis_pairs"],
                table_sha256=tsha,
            )
        )

    if has_dedicated_ledger and has_inline_ledger:
        ledger_src = "both"
    elif has_dedicated_ledger:
        ledger_src = "dedicated_table"
    elif has_inline_ledger:
        ledger_src = "inline_columns"
    else:
        ledger_src = "none"

    bid = bundle_id or (root_dir.name if len(file_paths) > 1 else file_paths[0].stem)
    bundle = ExperimentDatasetBundle(
        bundle_id=bid,
        root_dir=str(root_dir),
        tables=specs,
        static_param_names=static_all,
        repeat_group_names=repeat_all,
        series_table_ids=series_ids,
        ledger_source=ledger_src,  # type: ignore[arg-type]
        bundle_sha256="",
    )
    return bundle.model_copy(update={"bundle_sha256": bundle.compute_sha256()})


def stage_dataset_bundle_inputs(
    gateway: ToolGateway,
    bundle: ExperimentDatasetBundle,
    task_out_dir: Path | str,
    role: Role = Role.L1_ORCHESTRATOR,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
) -> Path:
    """Copy validated bundle tables into `task_out_dir / inputs_staged` for read-only Docker mount."""
    out_dir_path = Path(_clean_path_str(task_out_dir))
    _ = resolve_safe_task_child(out_dir_path, "inputs_staged", kind="staged bundle dir")
    staged_dir = gateway.resolve_safe_path(
        candidate_path=out_dir_path / "inputs_staged",
        mode="write",
        role=role,
        sop_step=SopStep.SOP_01_INTAKE,
        state_machine=state_machine,
    )
    staged_dir.mkdir(parents=True, exist_ok=True)

    manifest_tables: list[dict[str, Any]] = []
    for tbl in bundle.tables:
        src = gateway.resolve_safe_path(
            candidate_path=tbl.source_path,
            mode="read",
            role=role,
            sop_step=SopStep.SOP_01_INTAKE,
            state_machine=state_machine,
        )
        raw_bytes = src.read_bytes()
        if (
            tbl.section_index is not None
            and tbl.source_line_start is not None
            and tbl.source_line_end is not None
        ):
            raw_text, _ = _decode_bytes(raw_bytes)
            all_lines = raw_text.splitlines()
            slice_lines = all_lines[tbl.source_line_start - 1 : tbl.source_line_end]
            out_bytes = ("\n".join(slice_lines) + "\n").encode("utf-8")
        else:
            out_bytes = raw_bytes

        actual_sha = hashlib.sha256(out_bytes).hexdigest()
        if actual_sha != tbl.table_sha256:
            raise FormatValidationError(
                f"Table SHA-256 changed before staging for '{tbl.table_id}'",
                error_code="BUNDLE_SHA256_MISMATCH",
            )
        fname = tbl.staged_filename or Path(tbl.source_path).name
        dst = gateway.resolve_safe_path(
            candidate_path=staged_dir / fname,
            mode="write",
            role=role,
            sop_step=SopStep.SOP_01_INTAKE,
            state_machine=state_machine,
        )
        dst.write_bytes(out_bytes)
        manifest_tables.append(
            {
                "table_id": tbl.table_id,
                "staged_filename": fname,
                "role": tbl.role,
                "row_count": tbl.row_count,
                "section_index": tbl.section_index,
                "source_line_start": tbl.source_line_start,
                "source_line_end": tbl.source_line_end,
                "table_sha256": actual_sha,
            }
        )

    manifest_path = gateway.resolve_safe_path(
        candidate_path=staged_dir / "bundle_manifest.json",
        mode="write",
        role=role,
        sop_step=SopStep.SOP_01_INTAKE,
        state_machine=state_machine,
    )
    manifest_path.write_text(
        json.dumps(
            {
                "bundle_id": bundle.bundle_id,
                "bundle_sha256": bundle.bundle_sha256,
                "ledger_source": bundle.ledger_source,
                "static_param_names": bundle.static_param_names,
                "repeat_group_names": bundle.repeat_group_names,
                "series_table_ids": bundle.series_table_ids,
                "tables": manifest_tables,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return staged_dir
