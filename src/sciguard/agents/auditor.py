"""L2 Auditor agent: SOP-05 independent read-only Docker verification and PASS/REWORK gating."""

from __future__ import annotations

import inspect
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..kernel import secrets
from ..kernel.config import OUTPUTS_DIR
from ..kernel.sandbox import format_stderr_excerpt
from ..kernel.schemas import (
    AnalysisPlan,
    AuditDecision,
    EvidenceRef,
    FormatMappingPlan,
    FormatValidationResult,
    HandoffArtifact,
    Lease,
    ReworkOrder,
    Role,
    SopStep,
    TaskRequest,
)
from ..kernel.state_machine import TaskStateMachine
from ..metrology.analysis_plan_runtime import build_analysis_plan_audit_script
from ..metrology.metrology import (
    cross_space_r2_claim,
    format_grubbs_exclusion_disclosure,
    format_grubbs_retention_disclosure,
    primary_uncertainty_dimension_failures,
    verify_report_v3_consistency,
)
from ..metrology.replay import DATASET_NAME
from ..metrology.selection import audit_selection
from ..reporting.audit import audit_typed_report, narrative_warning, uses_typed_contract
from ..reporting.schemas import REPORT_IR, ReportContractError
from ..review.io import read_public_file
from ..tools.audit_tools import audit_read_output, audit_verify_in_sandbox
from ..tools.db_tools import db_list_active_instruments
from ..tools.format_tools import validate_format_mapping_plan
from .base import BaseAgent


def audit_check_report_v3_consistency(
    report_text: str,
    val_formatted: str,
    uc_formatted: str,
    decimal_places: int,
    *,
    compute_result: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Host-side L2 report consistency helper sharing exact [V3-CL-05] logic with Docker sandbox."""
    _, failures = verify_report_v3_consistency(report_text, val_formatted, uc_formatted, decimal_places)
    failures.extend(primary_uncertainty_dimension_failures(compute_result or {}))
    return not failures, failures

_INDEPENDENT_VERIFY_TEMPLATE = r"""
import csv
import json
import math
import re
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from pathlib import Path
import numpy as np
from scipy import stats

DATASET_FILE = __DATASET_FILE__
EXPERIMENT_TYPE = __EXPERIMENT_TYPE__
EXPECTED_VERSION = __EXPECTED_VERSION__
INSTRUMENTS = __INSTRUMENTS_JSON__
INSTRUMENT_POLICY = __INSTRUMENT_POLICY__
DYNAMIC_SPEC = __DYNAMIC_SPEC_JSON__

def extract_ids(items):
    ids = []
    if not isinstance(items, list):
        return ids
    for item in items:
        if isinstance(item, str):
            ids.append(item.strip())
        elif isinstance(item, dict):
            val = item.get("record_id") or item.get("id") or ""
            if val:
                ids.append(str(val).strip())
    return sorted(set(ids))

def grubbs_critical(n, alpha=0.05):
    t_crit = stats.t.ppf(1.0 - alpha / (2.0 * n), n - 2)
    return ((n - 1) / math.sqrt(n)) * math.sqrt((t_crit ** 2) / (n - 2 + t_crit ** 2))

def grubbs_stat(vals):
    arr = np.asarray(vals, dtype=float)
    if len(arr) < 2:
        return 0, 0.0
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    if std <= 0.0 or not math.isfinite(std):
        return 0, 0.0
    diffs = np.abs(arr - mean)
    idx = int(np.argmax(diffs))
    return idx, float(diffs[idx] / std)

def round_uncertainty_v3(u):
    fmt = format_value_with_uncertainty_v3(0.0, u)
    return fmt["u_c_rounded"], fmt["u_c_sig_figs"]

def format_value_with_uncertainty_v3(val, u):
    if not math.isfinite(u) or u <= 0.0:
        v_r = round(float(val), 6) if math.isfinite(val) else 0.0
        return {
            "val_rounded": v_r,
            "val_formatted": f"{v_r:.6f}",
            "u_c_rounded": 0.0,
            "u_c_formatted": "0.000000",
            "u_c_sig_figs": 1,
            "decimal_places": 6,
        }
    d_u = Decimal(f"{float(u):.12g}")
    exp = d_u.adjusted()
    mantissa = d_u.scaleb(-exp)
    leading = int(mantissa.to_integral_value(rounding=ROUND_FLOOR))
    if leading in (1, 2):
        sig_figs = 2
        quant_exp = exp - 1
    else:
        sig_figs = 1
        quant_exp = exp
    q = Decimal(1).scaleb(quant_exp)
    if quant_exp <= 0:
        u_dec = d_u.quantize(q, rounding=ROUND_CEILING)
    else:
        u_dec = (d_u / q).to_integral_value(rounding=ROUND_CEILING) * q
    d_v = Decimal(f"{float(val):.12g}") if math.isfinite(val) else Decimal("0")
    if quant_exp <= 0:
        dec_places = -quant_exp
        v_dec = d_v.quantize(q, rounding=ROUND_HALF_UP)
        v_str = f"{v_dec:.{dec_places}f}"
        u_str = f"{u_dec:.{dec_places}f}"
    else:
        dec_places = 0
        v_dec = (d_v / q).to_integral_value(rounding=ROUND_HALF_UP) * q
        v_str = f"{v_dec:.0f}"
        u_str = f"{u_dec:.0f}"
    return {
        "val_rounded": float(v_dec),
        "val_formatted": v_str,
        "u_c_rounded": float(u_dec),
        "u_c_formatted": u_str,
        "u_c_sig_figs": sig_figs,
        "decimal_places": dec_places,
    }

__SHARED_VERIFY_REPORT_FN__

def check_report_v3_precision(rpt_text, val_formatted, uc_formatted, decimal_places):
    _ok, _errs = verify_report_v3_consistency(rpt_text, val_formatted, uc_formatted, decimal_places)
    hard_failures.extend(_errs)

def emit_insufficient_data(clean_n, total_rows, dropped_reasons, msg=None):
    detail = msg or f"INSUFFICIENT_DATA: valid sample count clean_n={clean_n} (<3) after filtering ({dropped_reasons})"
    print(json.dumps({
        "status": "insufficient_data",
        "clean_n": clean_n,
        "total_rows": total_rows,
        "dropped_reasons": dropped_reasons,
        "hard_failures": [detail],
        "checks": {"clean_n": clean_n, "total_rows": total_rows, "dropped_reasons": dropped_reasons},
    }, ensure_ascii=False))
    raise SystemExit(0)

def check_common_report(rpt_text):
    if "fit_residuals.png" not in rpt_text:
        hard_failures.append("report_draft.md does not reference fit_residuals.png")
    if "V3-CL-" not in rpt_text and EXPECTED_VERSION.startswith("3"):
        hard_failures.append("report_draft.md missing v3.0 clause traceability citations [V3-CL-*]")
    if contains_secret(rpt_text):
        hard_failures.append("Security violation: secret leaked in report_draft.md")
    if INSTRUMENT_POLICY == "data_only_no_ledger":
        if not any(tok in rpt_text for tok in ("无仪器台账", "未计入仪器台账", "data_only_no_ledger")):
            hard_failures.append("Policy violation: data_only_no_ledger report must explicitly disclose that ledger u_B is not included")
        for bad_phrase in (
            "未检测到 device_id 为空",
            "未检测到 `device_id` 为空",
            "device_id 无缺失",
            "所有样本均包含 device_id",
            "所有记录均包含 `device_id`",
        ):
            if bad_phrase in rpt_text:
                hard_failures.append(f"Contradictory data_only_no_ledger prose in report_draft.md: '{bad_phrase}'")

in_path = Path("/workspace/in") / DATASET_FILE
out_json_path = Path("/workspace/out/compute_result.json")
plot_path = Path("/workspace/out/fit_residuals.png")
report_path = Path("/workspace/out/report_draft.md")

hard_failures = []
checks = {}

if not out_json_path.exists():
    hard_failures.append("Missing compute_result.json in /workspace/out")
    print(json.dumps({"status": "ok", "hard_failures": hard_failures, "checks": checks}))
    raise SystemExit(0)

compute_res = json.loads(out_json_path.read_text(encoding="utf-8"))
with in_path.open("r", encoding="utf-8") as fh:
    reader = csv.DictReader(fh)
    fieldnames = list(reader.fieldnames or [])
    rows = [dict(r) for r in reader]

if INSTRUMENT_POLICY == "data_only_no_ledger":
    expected_missing = []
    complete_rows = list(rows)
else:
    expected_missing = sorted(r["record_id"] for r in rows if not str(r.get("device_id", "")).strip())
    complete_rows = [r for r in rows if str(r.get("device_id", "")).strip()]

META_COLS = {"record_id", "experiment_date", "temp_unit", "device_id", "timer_id", "therm_id", "operator", "notes"}

if EXPERIMENT_TYPE in ("pendulum_g", "metal_resistance", "iv_characteristic", "mechanics_linear_fit"):
    if len(complete_rows) < 3:
        emit_insufficient_data(
            len(complete_rows),
            len(rows),
            {"missing_device_id_rows": len(expected_missing), "total_rows": len(rows)},
        )

    if EXPERIMENT_TYPE == "pendulum_g":
        vals = []
        for r in complete_rows:
            L = float(r["length"]) * (0.01 if r["length_unit"].strip().lower() == "cm" else 1.0)
            T = float(r["total_time_s"]) / float(r["cycles_n"])
            vals.append(4.0 * math.pi ** 2 * L / (T ** 2))
        outliers = []
        rem_rows = list(complete_rows)
        rem_vals = list(vals)
        while len(rem_vals) >= 3:
            idx, g_stat = grubbs_stat(rem_vals)
            g_crit = grubbs_critical(len(rem_vals), 0.05)
            if g_stat > g_crit:
                outliers.append(rem_rows[idx]["record_id"])
                rem_rows.pop(idx)
                rem_vals.pop(idx)
            else:
                break
        if len(rem_rows) < 3:
            emit_insufficient_data(
                len(rem_rows),
                len(rows),
                {"missing_device_id_rows": len(expected_missing), "grubbs_outliers": len(outliers)},
            )
        Ls = np.array([float(r["length"]) * (0.01 if r["length_unit"].strip().lower() == "cm" else 1.0) for r in rem_rows])
        Ts = np.array([float(r["total_time_s"]) / float(r["cycles_n"]) for r in rem_rows])
        fit = stats.linregress(Ls, Ts ** 2)
        primary_expected = (4.0 * math.pi ** 2) / fit.slope
        u_a = primary_expected * (fit.stderr / fit.slope)
        if INSTRUMENT_POLICY == "data_only_no_ledger":
            u_b = 0.0
        else:
            d_L = float(INSTRUMENTS.get(rem_rows[0]["device_id"], {}).get("delta_instr", 0.001))
            d_t = float(INSTRUMENTS.get(rem_rows[0]["timer_id"], {}).get("delta_instr", 0.05))
            n_cyc = float(rem_rows[0]["cycles_n"])
            u_b_L = d_L / math.sqrt(3.0)
            u_b_T = (d_t / n_cyc) / math.sqrt(3.0)
            u_b = primary_expected * math.sqrt((u_b_L / float(np.mean(Ls))) ** 2 + (2.0 * u_b_T / float(np.mean(Ts))) ** 2)
        u_c = math.sqrt(u_a ** 2 + u_b ** 2)
        tol = 0.02

    elif EXPERIMENT_TYPE == "metal_resistance":
        ts = np.array([float(r["temperature"]) - (273.15 if r["temp_unit"].strip().upper() == "K" else 0.0) for r in complete_rows])
        rs = np.array([float(r["resistance_ohm"]) for r in complete_rows])
        outliers = []
        rem_rows = list(complete_rows)
        rem_ts = list(ts)
        rem_rs = list(rs)
        while len(rem_rows) >= 3:
            fit0 = stats.linregress(rem_ts, rem_rs)
            residuals = np.abs(np.array(rem_rs) - (fit0.intercept + fit0.slope * np.array(rem_ts)))
            idx, g_stat = grubbs_stat(residuals.tolist())
            g_crit = grubbs_critical(len(residuals), 0.05)
            if g_stat > g_crit:
                outliers.append(rem_rows[idx]["record_id"])
                rem_rows.pop(idx)
                rem_ts.pop(idx)
                rem_rs.pop(idx)
            else:
                break
        if len(rem_rows) < 3:
            emit_insufficient_data(
                len(rem_rows),
                len(rows),
                {"missing_device_id_rows": len(expected_missing), "grubbs_outliers": len(outliers)},
            )
        fit = stats.linregress(rem_ts, rem_rs)
        primary_expected = fit.slope / fit.intercept
        u_a = abs(primary_expected) * (fit.stderr / fit.slope)
        if INSTRUMENT_POLICY == "data_only_no_ledger":
            u_b = 0.0
        else:
            d_r = float(INSTRUMENTS.get(rem_rows[0]["device_id"], {}).get("delta_instr", 0.005))
            u_b = abs(primary_expected) * ((d_r / math.sqrt(3.0)) / float(np.mean(rem_rs)))
        u_c = math.sqrt(u_a ** 2 + u_b ** 2)
        tol = 1e-4

    elif EXPERIMENT_TYPE == "iv_characteristic":
        def _scale_v(u):
            ul = u.strip().lower()
            return 1e-3 if ul == "mv" else (1e-6 if ul in ("uv", "μv") else 1.0)
        def _scale_a(u):
            ul = u.strip().lower()
            return 1e-3 if ul == "ma" else (1e-6 if ul in ("ua", "μa") else 1.0)
        xs = [float(r["current"]) * _scale_a(r.get("current_unit", "A")) for r in complete_rows]
        ys = [float(r["voltage"]) * _scale_v(r.get("voltage_unit", "V")) for r in complete_rows]
        outliers = []
        rem_rows = list(complete_rows)
        rem_x, rem_y = list(xs), list(ys)
        while len(rem_rows) >= 3:
            fit0 = stats.linregress(rem_x, rem_y)
            residuals = np.abs(np.array(rem_y) - (fit0.intercept + fit0.slope * np.array(rem_x)))
            idx, g_stat = grubbs_stat(residuals.tolist())
            if g_stat > grubbs_critical(len(residuals), 0.05):
                outliers.append(rem_rows[idx]["record_id"])
                rem_rows.pop(idx); rem_x.pop(idx); rem_y.pop(idx)
            else:
                break
        if len(rem_rows) < 3:
            emit_insufficient_data(len(rem_rows), len(rows), {"grubbs_outliers": len(outliers)})
        fit = stats.linregress(rem_x, rem_y)
        primary_expected = float(fit.slope)
        u_a = float(fit.stderr)
        u_b = 0.0
        u_c = math.sqrt(u_a ** 2 + u_b ** 2)
        tol = max(1e-3, 0.03 * abs(primary_expected))

    else:  # mechanics_linear_fit
        xs = [float(r["x_value"]) for r in complete_rows]
        ys = [float(r["y_value"]) for r in complete_rows]
        outliers = []
        rem_rows = list(complete_rows)
        rem_x, rem_y = list(xs), list(ys)
        while len(rem_rows) >= 3:
            fit0 = stats.linregress(rem_x, rem_y)
            residuals = np.abs(np.array(rem_y) - (fit0.intercept + fit0.slope * np.array(rem_x)))
            idx, g_stat = grubbs_stat(residuals.tolist())
            if g_stat > grubbs_critical(len(residuals), 0.05):
                outliers.append(rem_rows[idx]["record_id"])
                rem_rows.pop(idx); rem_x.pop(idx); rem_y.pop(idx)
            else:
                break
        if len(rem_rows) < 3:
            emit_insufficient_data(len(rem_rows), len(rows), {"grubbs_outliers": len(outliers)})
        fit = stats.linregress(rem_x, rem_y)
        primary_expected = float(fit.slope)
        u_a = float(fit.stderr)
        u_b = 0.0
        u_c = math.sqrt(u_a ** 2 + u_b ** 2)
        tol = max(1e-3, 0.03 * abs(primary_expected))

    combined_evaluated = compute_res.get("u_b") is not None and compute_res.get("u_b_status") != "not_evaluated"
    v3_fmt = format_value_with_uncertainty_v3(primary_expected, u_c if combined_evaluated else u_a)
    val_round_exp = v3_fmt["val_rounded"]
    val_fmt_exp = v3_fmt["val_formatted"]
    u_c_round_exp = v3_fmt["u_c_rounded"]
    u_c_fmt_exp = v3_fmt["u_c_formatted"]
    sig_figs_exp = v3_fmt["u_c_sig_figs"]
    dec_places_exp = v3_fmt["decimal_places"]
    expected_outliers = sorted(outliers)

    actual_ver = str(compute_res.get("active_rule_version", "")).lstrip("vV")
    if actual_ver != EXPECTED_VERSION.lstrip("vV"):
        hard_failures.append(f"Rule version mismatch: got '{actual_ver}', expected '{EXPECTED_VERSION}'")

    actual_missing = extract_ids(compute_res.get("missing_metadata_records", []))
    if actual_missing != expected_missing:
        hard_failures.append(f"Missing metadata records mismatch: got {actual_missing}, expected {expected_missing}")

    actual_outliers = extract_ids(compute_res.get("grubbs_outliers", []))
    if actual_outliers != expected_outliers:
        hard_failures.append(f"Grubbs outliers mismatch: got {actual_outliers}, expected {expected_outliers}")

    try:
        actual_primary = float(compute_res.get("primary_value_raw"))
        if abs(actual_primary - primary_expected) > tol:
            hard_failures.append(f"Primary value mismatch: got {actual_primary}, expected {primary_expected:.6f}")
    except Exception:
        hard_failures.append("Missing or non-numeric primary_value_raw")

    if combined_evaluated:
        try:
            actual_uc_rounded = float(compute_res.get("u_c_rounded"))
            actual_sig_figs = int(compute_res.get("u_c_sig_figs"))
            uc_tol = max(1e-9, 1e-4 * u_c_round_exp)
            if actual_sig_figs != sig_figs_exp or abs(actual_uc_rounded - u_c_round_exp) > uc_tol:
                hard_failures.append(
                    f"Rounding mismatch per [V3-CL-05]: got u_c_rounded={actual_uc_rounded} (sig_figs={actual_sig_figs}), "
                    f"expected u_c_rounded={u_c_fmt_exp} (sig_figs={sig_figs_exp})"
                )
        except Exception:
            hard_failures.append("Missing or invalid u_c_rounded / u_c_sig_figs")

    try:
        actual_p_rounded = float(compute_res.get("primary_value_rounded"))
        p_tol = 0.1 * (10.0 ** (-dec_places_exp))
        if abs(actual_p_rounded - val_round_exp) > p_tol:
            hard_failures.append(
                f"Primary rounding alignment mismatch per [V3-CL-05]: got primary_value_rounded={actual_p_rounded}, "
                f"expected '{val_fmt_exp}' aligned to u_c='{u_c_fmt_exp}'"
            )
    except Exception:
        hard_failures.append("Missing or invalid primary_value_rounded per [V3-CL-05]")

    if "primary_value_formatted" in compute_res and str(compute_res.get("primary_value_formatted")) != val_fmt_exp:
        hard_failures.append(
            f"primary_value_formatted mismatch per [V3-CL-05]: got '{compute_res.get('primary_value_formatted')}', expected '{val_fmt_exp}'"
        )
    if combined_evaluated and "u_c_formatted" in compute_res:
        got_uc_fmt = str(compute_res.get("u_c_formatted"))
        if got_uc_fmt != u_c_fmt_exp and not (float(u_c_fmt_exp) == 0.0 and got_uc_fmt in ("0.0", "0.000000")):
            hard_failures.append(
                f"u_c_formatted mismatch per [V3-CL-05]: got '{got_uc_fmt}', expected '{u_c_fmt_exp}'"
            )

    if not plot_path.exists() or plot_path.stat().st_size == 0:
        hard_failures.append("Residual plot fit_residuals.png missing or empty")

    if not report_path.exists():
        hard_failures.append("report_draft.md missing")
    else:
        rpt_txt = report_path.read_text(encoding="utf-8")
        check_common_report(rpt_txt)
        if combined_evaluated:
            check_report_v3_precision(rpt_txt, val_fmt_exp, u_c_fmt_exp, dec_places_exp)

    checks = {
        "expected_missing_metadata": expected_missing,
        "expected_outliers": expected_outliers,
        "expected_primary_raw": round(primary_expected, 6),
        "expected_primary_formatted": val_fmt_exp,
        "expected_u_c_raw": round(u_c, 6) if combined_evaluated else None,
        "expected_u_c_rounded": u_c_round_exp if combined_evaluated else None,
        "expected_u_c_formatted": u_c_fmt_exp if combined_evaluated else None,
        "expected_sig_figs": sig_figs_exp,
        "actual_primary_raw": compute_res.get("primary_value_raw"),
        "actual_primary_rounded": compute_res.get("primary_value_rounded"),
        "actual_primary_formatted": compute_res.get("primary_value_formatted"),
        "actual_u_c_rounded": compute_res.get("u_c_rounded"),
        "actual_sig_figs": compute_res.get("u_c_sig_figs"),
        "instrument_metadata_policy": INSTRUMENT_POLICY,
        "plot_exists": plot_path.exists(),
    }

elif EXPERIMENT_TYPE == "multi_sensor_thermometry":
    temp_col = "temperature" if "temperature" in fieldnames else next((c for c in fieldnames if "temp" in c.lower() or "℃" in c or c.lower().startswith("t/")), "")
    if not temp_col or len(rows) < 3:
        emit_insufficient_data(len(rows), len(rows), {"missing_temperature_col": not bool(temp_col)})
    sensor_cols = [c for c in fieldnames if c not in META_COLS and c != temp_col]
    expected_channels = {}
    valid_channel_count = 0
    for ch in sensor_cols:
        xs, ys = [], []
        miss = 0
        for r in rows:
            try:
                t_raw = float(r[temp_col])
                t_c = t_raw - 273.15 if str(r.get("temp_unit", "C")).strip().upper() == "K" else t_raw
            except Exception:
                continue
            v_str = str(r.get(ch, "")).strip()
            if not v_str:
                miss += 1
                continue
            try:
                y_val = float(v_str)
                xs.append(t_c)
                ys.append(y_val)
            except Exception:
                miss += 1
        if len(xs) >= 3:
            fit = stats.linregress(xs, ys)
            expected_channels[ch] = {
                "valid_n": len(xs),
                "missing_n": miss,
                "linear_slope": float(fit.slope),
                "linear_r2": float(fit.rvalue ** 2),
                "status": "ok",
            }
            valid_channel_count += 1
        else:
            expected_channels[ch] = {"valid_n": len(xs), "missing_n": miss, "status": "insufficient_data"}

    if valid_channel_count == 0:
        emit_insufficient_data(0, len(rows), {"insufficient_channels": sensor_cols})

    actual_ver = str(compute_res.get("active_rule_version", "")).lstrip("vV")
    if actual_ver != EXPECTED_VERSION.lstrip("vV"):
        hard_failures.append(f"Rule version mismatch: got '{actual_ver}', expected '{EXPECTED_VERSION}'")

    actual_channels = compute_res.get("channels") or {}
    if not isinstance(actual_channels, dict) or not actual_channels:
        hard_failures.append("Missing 'channels' summary in compute_result.json for multi_sensor_thermometry")
    else:
        for ch, exp_info in expected_channels.items():
            if exp_info["status"] != "ok":
                continue
            act_info = actual_channels.get(ch)
            if not isinstance(act_info, dict):
                hard_failures.append(f"Missing sensor channel '{ch}' in compute_result.json['channels']")
                continue
            if int(act_info.get("valid_n", -1)) != exp_info["valid_n"]:
                hard_failures.append(f"Channel '{ch}' valid_n mismatch: got {act_info.get('valid_n')}, expected {exp_info['valid_n']}")
            try:
                act_slope = float(act_info.get("linear_slope"))
                slope_tol = max(1e-3, 0.05 * abs(exp_info["linear_slope"]))
                if abs(act_slope - exp_info["linear_slope"]) > slope_tol:
                    hard_failures.append(f"Channel '{ch}' slope mismatch: got {act_slope}, expected {exp_info['linear_slope']:.6g}")
                act_r2 = float(act_info.get("linear_r2"))
                if abs(act_r2 - exp_info["linear_r2"]) > 0.03:
                    hard_failures.append(f"Channel '{ch}' R2 mismatch: got {act_r2}, expected {exp_info['linear_r2']:.6f}")
            except Exception:
                hard_failures.append(f"Channel '{ch}' missing numeric linear_slope or linear_r2")

    if compute_res.get("u_c_status") != "not_evaluated":
        try:
            sf = int(compute_res.get("u_c_sig_figs"))
            if sf not in (1, 2):
                hard_failures.append(f"Invalid u_c_sig_figs={sf}; expected 1 or 2")
        except Exception:
            hard_failures.append("Missing u_c_sig_figs")

    if not plot_path.exists() or plot_path.stat().st_size == 0:
        hard_failures.append("Plot fit_residuals.png missing or empty")
    if not report_path.exists():
        hard_failures.append("report_draft.md missing")
    else:
        rpt_txt = report_path.read_text(encoding="utf-8")
        check_common_report(rpt_txt)
        for ch in expected_channels:
            if ch not in rpt_txt:
                hard_failures.append(f"report_draft.md omits sensor channel '{ch}'")

    checks = {
        "expected_channel_count": len(expected_channels),
        "expected_channels": {k: {"valid_n": v["valid_n"], "linear_r2": round(v.get("linear_r2", 0.0), 4)} for k, v in expected_channels.items()},
        "instrument_metadata_policy": INSTRUMENT_POLICY,
        "plot_exists": plot_path.exists(),
    }

elif EXPERIMENT_TYPE == "generic_physics":
    x_col = str(DYNAMIC_SPEC.get("x_column") or compute_res.get("x_column") or "")
    y_cols = [str(y) for y in (DYNAMIC_SPEC.get("y_columns") or compute_res.get("y_columns") or [])]
    rec_model = str(DYNAMIC_SPEC.get("recommended_model") or compute_res.get("recommended_model") or "linear").lower()
    poly_deg = int(DYNAMIC_SPEC.get("polynomial_degree") or 2)

    if not x_col or not y_cols or x_col not in fieldnames or len(rows) < 3:
        emit_insufficient_data(len(rows), len(rows), {"missing_dynamic_spec_columns": [x_col, *y_cols]})

    expected_series = {}
    valid_series_count = 0
    for yc in y_cols:
        if yc not in fieldnames:
            continue
        xs, ys = [], []
        miss = 0
        for r in rows:
            xs_str = str(r.get(x_col, "")).strip()
            ys_str = str(r.get(yc, "")).strip()
            if not xs_str or not ys_str:
                miss += 1
                continue
            try:
                xs.append(float(xs_str))
                ys.append(float(ys_str))
            except Exception:
                miss += 1
        if rec_model == "summary_stats" and len(ys) >= 1:
            expected_series[yc] = {"valid_n": len(ys), "missing_n": miss, "mean": float(np.mean(ys)), "status": "ok"}
            valid_series_count += 1
        elif len(xs) >= 3:
            x_arr, y_arr = np.array(xs), np.array(ys)
            if rec_model == "polynomial":
                coeffs = np.polyfit(x_arr, y_arr, poly_deg)
                preds = np.polyval(coeffs, x_arr)
                ss_res = float(np.sum((y_arr - preds) ** 2))
                ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
                r2 = 1.0 - (ss_res / ss_tot if ss_tot > 0 else 0.0)
                expected_series[yc] = {"valid_n": len(xs), "missing_n": miss, "r_squared": r2, "status": "ok"}
            elif rec_model == "exponential":
                pos = [(x, math.log(y)) for x, y in zip(xs, ys) if y > 0]
                if len(pos) >= 3:
                    fit = stats.linregress([p[0] for p in pos], [p[1] for p in pos])
                    expected_series[yc] = {"valid_n": len(pos), "missing_n": miss, "slope": float(fit.slope), "r_squared": float(fit.rvalue ** 2), "status": "ok"}
                else:
                    expected_series[yc] = {"valid_n": len(pos), "missing_n": miss, "status": "insufficient_data"}
            else:
                fit = stats.linregress(x_arr, y_arr)
                expected_series[yc] = {"valid_n": len(xs), "missing_n": miss, "slope": float(fit.slope), "intercept": float(fit.intercept), "r_squared": float(fit.rvalue ** 2), "status": "ok"}
            if expected_series[yc]["status"] == "ok":
                valid_series_count += 1
        else:
            expected_series[yc] = {"valid_n": len(xs), "missing_n": miss, "status": "insufficient_data"}

    if valid_series_count == 0:
        emit_insufficient_data(0, len(rows), {"insufficient_y_series": y_cols})

    actual_series = compute_res.get("series_results") or {}
    if not isinstance(actual_series, dict) or not actual_series:
        hard_failures.append("Missing 'series_results' in compute_result.json for generic_physics")
    else:
        for yc, exp_s in expected_series.items():
            if exp_s["status"] != "ok":
                continue
            act_s = actual_series.get(yc)
            if not isinstance(act_s, dict):
                hard_failures.append(f"Missing series '{yc}' in compute_result.json['series_results']")
                continue
            if int(act_s.get("valid_n", -1)) != exp_s["valid_n"]:
                hard_failures.append(f"Series '{yc}' valid_n mismatch: got {act_s.get('valid_n')}, expected {exp_s['valid_n']}")
            if "r_squared" in exp_s and act_s.get("r_squared") is not None:
                if abs(float(act_s["r_squared"]) - exp_s["r_squared"]) > 0.03:
                    hard_failures.append(f"Series '{yc}' r_squared mismatch: got {act_s['r_squared']}, expected {exp_s['r_squared']:.5f}")
            if "slope" in exp_s and act_s.get("slope") is not None:
                stol = max(1e-3, 0.05 * abs(exp_s["slope"]))
                if abs(float(act_s["slope"]) - exp_s["slope"]) > stol:
                    hard_failures.append(f"Series '{yc}' slope mismatch: got {act_s['slope']}, expected {exp_s['slope']:.6g}")

    if not plot_path.exists() or plot_path.stat().st_size == 0:
        hard_failures.append("Plot fit_residuals.png missing or empty")
    if not report_path.exists():
        hard_failures.append("report_draft.md missing")
    else:
        rpt_txt = report_path.read_text(encoding="utf-8")
        check_common_report(rpt_txt)
        if "Mode: Generic Physics (Statistical & Integrity Audit)" not in rpt_txt:
            hard_failures.append("report_draft.md missing mandatory header 'Mode: Generic Physics (Statistical & Integrity Audit)'")

    checks = {
        "mode": "Generic Physics (Statistical & Integrity Audit)",
        "x_column": x_col,
        "expected_series": expected_series,
        "instrument_metadata_policy": INSTRUMENT_POLICY,
        "plot_exists": plot_path.exists(),
    }

else:
    hard_failures.append(f"Unsupported experiment_type for verification: {EXPERIMENT_TYPE}")

checks["result_units"] = {key: compute_res.get(key) for key in ("primary_unit", "u_c_unit", "u_a_unit")}
print(json.dumps({"status": "ok", "hard_failures": hard_failures, "checks": checks}, ensure_ascii=False))
"""


class AuditorAgent(BaseAgent):
    """Independent L2 verifier running read-only Docker checks + LLM audit review."""

    role = Role.L2_AUDITOR
    skill_filename = "auditor.md"

    def run(
        self,
        request: TaskRequest,
        state_machine: TaskStateMachine,
        lease: Lease,
        dataset_path: Path,
        rule_artifact: HandoffArtifact,
        compute_artifact: HandoffArtifact,
        report_artifact: HandoffArtifact,
        output_dir: Path | None = None,
        analysis_plan: AnalysisPlan | None = None,
        input_dir_override: Path | None = None,
    ) -> tuple[AuditDecision, ReworkOrder | None, dict[str, Any]]:
        """Execute independent read-only Docker verification + LLM decision."""
        target_out_dir = output_dir or (OUTPUTS_DIR / request.task_id)
        compute_path = target_out_dir / "compute_result.json"
        sidecar_path = target_out_dir / REPORT_IR
        mapping_path = target_out_dir / "row_mapping.json"
        result = json.loads(read_public_file(compute_path)[1]) if compute_path.is_file() else {}
        mapping = json.loads(read_public_file(mapping_path)[1]) if mapping_path.is_file() else {}
        typed = uses_typed_contract(result, mapping, has_ir=sidecar_path.exists())
        warning = None
        if typed:
            if issues := audit_typed_report(target_out_dir):
                message = str(ReportContractError(issues))
                roles = {Role.L3_COMPUTE if issue.fault_layer == "computation" else Role.L3_REPORT for issue in issues}
                return AuditDecision.REWORK, ReworkOrder(
                    task_id=request.task_id, round_number=state_machine.rework_rounds + 1,
                    target_roles=sorted(roles), failed_checks=[message], corrective_instructions=message,
                ), {
                    "typed_findings": [asdict(issue) for issue in issues],
                    "independent_verify": {"hard_failures": [message], "checks": {}},
                }
            warning = narrative_warning(json.loads(read_public_file(sidecar_path)[1]))
        if request.instrument_metadata_policy in {"data_only_no_ledger", "external_bundle_ledger"}:
            instruments_map: dict[str, Any] = {}
        else:
            instruments_rows = db_list_active_instruments(
                gateway=self.gateway,
                role=self.role,
                state_machine=state_machine,
                lease=lease,
            )
            instruments_map = {row["device_id"]: row for row in instruments_rows}
        expected_version = str(rule_artifact.summary_data.get("selected_version", "3.0"))

        sandbox_in_dir = input_dir_override or Path(dataset_path).parent
        staged_dataset_file = Path(dataset_path).name
        if analysis_plan is not None:
            if staged_dataset_file != DATASET_NAME and analysis_plan.dataset_bundle is not None and analysis_plan.primary_series_table_id:
                for tbl in analysis_plan.dataset_bundle.tables:
                    if tbl.table_id == analysis_plan.primary_series_table_id:
                        staged_dataset_file = tbl.staged_filename or Path(tbl.source_path).name
                        break
            verify_script = build_analysis_plan_audit_script(
                dataset_filename=staged_dataset_file,
                plan=analysis_plan,
                expected_version=expected_version,
                instrument_policy=request.instrument_metadata_policy,
                dynamic_spec=request.dynamic_spec,
                instruments=instruments_map,
                versioned=typed,
            )
        else:
            verify_script = (
                inspect.getsource(secrets) + _INDEPENDENT_VERIFY_TEMPLATE.replace(
                    "__SHARED_VERIFY_REPORT_FN__", inspect.getsource(verify_report_v3_consistency),
                )
                .replace("__DATASET_FILE__", json.dumps(staged_dataset_file))
                .replace("__EXPERIMENT_TYPE__", json.dumps(request.experiment_type))
                .replace("__EXPECTED_VERSION__", json.dumps(expected_version))
                .replace("__INSTRUMENTS_JSON__", json.dumps(instruments_map))
                .replace("__INSTRUMENT_POLICY__", json.dumps(request.instrument_metadata_policy))
                .replace("__DYNAMIC_SPEC_JSON__", json.dumps(request.dynamic_spec or {}))
            )

        sbx_res = audit_verify_in_sandbox(
            gateway=self.gateway,
            script_code=verify_script,
            input_dir=sandbox_in_dir,
            output_dir=target_out_dir,
            role=self.role,
            timeout_sec=30,
            state_machine=state_machine,
            lease=lease,
        )

        if not sbx_res.success:
            hard_failures = [
                (f"Independent Docker audit crashed: {sbx_res.error_code.value} "
                f"{format_stderr_excerpt(sbx_res.stderr)}")
            ]
            independent_verify: dict[str, Any] = {"hard_failures": hard_failures, "checks": {}}
        else:
            independent_verify = json.loads(sbx_res.stdout.strip().splitlines()[-1])
            units = independent_verify.get("checks", {}).get("result_units", {})
            independent_verify.setdefault("hard_failures", []).extend(primary_uncertainty_dimension_failures(units))

        if analysis_plan is not None and analysis_plan.selection_sha256:
            try:
                document = json.loads(read_public_file(target_out_dir / "analysis_plan.json")[1])
                if not isinstance(document, dict) or document.get("plan_sha256") != analysis_plan.compute_sha256():
                    raise ValueError("Unexpected plan fingerprint")
                errors = audit_selection(document, result)
            except (OSError, ValueError):
                errors = ["Structured plan evidence unavailable or altered"]
            independent_verify.setdefault("hard_failures", []).extend(errors)
        report_text = audit_read_output(
            gateway=self.gateway,
            file_path=report_artifact.artifact_path,
            role=self.role,
            state_machine=state_machine,
            lease=lease,
        )
        if cross_space_r2_claim(report_text):
            independent_verify.setdefault("hard_failures", []).append(
                "Report compares transformed and raw R² directly. Use original-response LOOCV."
            )
        if secrets.contains_secret(report_text):
            failure = "Security violation: secret leaked in report_draft.md"
            failures = independent_verify.setdefault("hard_failures", [])
            if failure not in failures:
                failures.append(failure)

        llm_input = {
            "task_id": request.task_id,
            "experiment_type": request.experiment_type,
            "experiment_date": request.experiment_date,
            "instrument_metadata_policy": request.instrument_metadata_policy,
            "dynamic_spec": request.dynamic_spec,
            "analysis_plan_summary": (
                {
                    "plan_sha256": analysis_plan.compute_sha256(),
                    "uncertainty_grouping": analysis_plan.uncertainty_grouping,
                    "expected_u_a_count": analysis_plan.expected_u_a_count,
                    "plot_strategy": analysis_plan.plot_strategy,
                    "channel_models": {c.channel_name: c.primary_model for c in analysis_plan.channel_plans},
                    "comparison_metric": "same_scale_loocv_rmse",
                    "comparison_scale": "original observed response; fit-space R² is diagnostic only",
                    "cross_channel_metric": "input_referred_loocv_rmse on the exact shared inputs",
                }
                if (analysis_plan is not None and not analysis_plan.builtin_fast_path)
                else None
            ),
            "expected_rule_version": expected_version,
            "independent_verify": independent_verify,
            "report_draft_excerpt": secrets.redact_secret_patterns(report_text)[:4000],
        }
        verified_checks = independent_verify.get("checks") or {}
        if verified_checks.get("verified_indirect_uncertainty"):
            llm_input["indirect_uncertainty_evidence_policy"] = (
                "Use the independently recomputed uncertainty status for each indirect quantity. An explicit input "
                "uncertainty can support an evaluated combined uncertainty for that quantity under data_only_no_ledger."
            )
        if "verified_grubbs_exclusions" in verified_checks:
            exclusions = verified_checks["verified_grubbs_exclusions"]
            if exclusions:
                verified_checks["report_grubbs_disclosure_verified"] = (
                    format_grubbs_exclusion_disclosure(exclusions) in report_text
                )
            if retained := verified_checks.get("verified_grubbs_retained"):
                verified_checks["report_grubbs_retention_verified"] = format_grubbs_retention_disclosure(retained) in report_text
            llm_input["grubbs_evidence_policy"] = (
                "independent_verify.checks.verified_grubbs_exclusions identifies observations excluded during recomputation. "
                "Use the verified refit values. A true report_grubbs_disclosure_verified confirms that the full report "
                "contains the exact exclusion disclosure, even if it is beyond the report excerpt. "
                "The verified grubbs_retention entries explain why remaining significant residuals were retained. "
                "A retained diagnostic is consistent with the verified refit. A method named in the prescribed-method "
                "column or a deviation statement identifies the rule requirement. Use the actual-method column for execution."
            )
        if typed:
            llm_resp, llm_record = {"decision": "PASS"}, None
        else:
            llm_resp, llm_rec = self.llm.chat_json(
                system_prompt=self.system_prompt(),
                user_prompt=json.dumps(llm_input, ensure_ascii=False, indent=2),
                sop_step=SopStep.SOP_05_AUDIT_VERIFY,
                role=self.role,
                state_machine=state_machine,
                max_tokens=4096,
            )
            llm_record = llm_rec.model_dump()

        hard_failures = list(independent_verify.get("hard_failures", []))
        llm_decision = str(llm_resp.get("decision", "REWORK")).upper()

        # Fail-closed: any independent verification hard failure forces REWORK
        if hard_failures or llm_decision != "PASS":
            llm_failed = list(llm_resp.get("failed_checks") or [])
            failed_checks = list(dict.fromkeys([*hard_failures, *llm_failed])) or ["Auditor rejected output"]
            raw_roles = llm_resp.get("target_roles") or ["L3_COMPUTE", "L3_REPORT"]
            target_roles: list[Role] = []
            for r in raw_roles:
                try:
                    target_roles.append(Role(r))
                except ValueError:
                    continue
            if any("report_draft.md" in msg or "Report " in msg for msg in hard_failures) and Role.L3_REPORT not in target_roles:
                target_roles.append(Role.L3_REPORT)
            if not target_roles:
                target_roles = [Role.L3_COMPUTE, Role.L3_REPORT]

            llm_instr = str(llm_resp.get("corrective_instructions") or "").strip()
            if hard_failures and not all("V3-CL-05" in llm_instr for msg in hard_failures if "V3-CL-05" in msg):
                hard_summary = "; ".join(hard_failures)
                corrective_instructions = f"{hard_summary}. {llm_instr}".strip()
            else:
                corrective_instructions = llm_instr or f"Resolve all failed verification checks: {'; '.join(failed_checks)}"

            rework_order = ReworkOrder(
                task_id=request.task_id,
                round_number=state_machine.rework_rounds + 1,
                target_roles=target_roles,
                failed_checks=failed_checks,
                corrective_instructions=corrective_instructions,
                evidence_refs=[
                    EvidenceRef(
                        source_type="sandbox_output",
                        source_id=sbx_res.container_name,
                        summary=f"Independent read-only audit found {len(failed_checks)} issue(s)",
                    )
                ],
            )
            return (
                AuditDecision.REWORK,
                rework_order,
                {"independent_verify": independent_verify, "llm_record": llm_record},
            )

        return (
            AuditDecision.PASS,
            None,
            {
                "independent_verify": independent_verify,
                "audit_summary": llm_resp.get("audit_summary", "All verification checks passed."),
                "llm_record": llm_record,
                **({"narrative_status": "degraded_missing", "narrative_warning": warning} if warning else {}),
            },
        )

    def audit_format_mapping(
        self,
        plan: FormatMappingPlan,
        preview_info: dict[str, Any],
        state_machine: TaskStateMachine | None = None,
    ) -> FormatValidationResult:
        """Perform L2 dual-layer (hard rules + LLM semantic) audit of a FormatMappingPlan."""
        return validate_format_mapping_plan(
            gateway=self.gateway,
            plan=plan,
            preview_info=preview_info,
            llm_client=self.llm,
            use_llm_audit=True,
            role=self.role,
            state_machine=state_machine,
        )
