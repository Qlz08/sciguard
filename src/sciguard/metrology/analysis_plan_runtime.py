"""Deterministic Docker sandbox runtime builders driven by a validated AnalysisPlan.

ComputeAgent and AuditorAgent embed the exact same pure-NumPy/SciPy + Decimal math helpers so
multi-channel multi-model fitting, multi-table dataset bundle parsing, hysteresis mean enforcement,
external instrument ledger Type B uncertainty (u_B) propagation, unit scaling, V3 Decimal rounding,
and residual/repeat-group Grubbs testing match identically between execution and independent verification.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import tokenize
from io import StringIO
from typing import Any

from ..kernel import secrets
from ..kernel.schemas import AnalysisPlan
from . import curvature, identity, raw_coordinates
from ._spectrum_runtime import SPECTRUM_RUNTIME
from .metrology import (
    _divide_units,
    _group_unit,
    affirmative_mentions,
    channel_mentions,
    combined_uncertainty_fields,
    combined_uncertainty_records,
    comparable_linear_groups,
    derive_parameter_unit,
    derive_rtd_alpha,
    heterogeneous_rmse_claims,
    local_prediction_errors,
    markdown_report_rows,
    outlier_clause_deviations,
    outlier_prescriptions,
    output_units_homogeneous,
    raw_residual_plot_mislabeled,
    report_combined_uncertainty_conflicts,
    report_outlier_method_conflicts,
    report_sentences,
    scoped_report_sentences,
    temperature_scale,
    verify_residual_and_ranking_claims,
)
from .raw_coordinates import conjugates, fit_thin_lens

_SHARED_MATH_HELPERS = r"""
import csv
import json
import math
import os
import re
import warnings
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from pathlib import Path

# The sandbox runs with a half-CPU quota. Extra BLAS threads slow down repeated refits.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy import interpolate, ndimage, optimize, signal, stats

MISSING_TOKENS = {
    "", "未记录", "缺失", "无", "N/A", "NA", "n/a", "null", "NULL", "None", "NaN", "nan", "--", "-",
}
_DOMINANT_PEAK_FIELDS = (
    "dominant_peak_position", "dominant_peak_fwhm", "dominant_peak_height", "dominant_peak_area", "fwhm_unit",
)

_UNIT_ATOM_SPECS = {
    "km": (Decimal("1e3"), {"m": 1}, {"m": 1}),
    "m": (Decimal("1"), {"m": 1}, {"m": 1}),
    "dm": (Decimal("1e-1"), {"m": 1}, {"m": 1}),
    "cm": (Decimal("1e-2"), {"m": 1}, {"m": 1}),
    "mm": (Decimal("1e-3"), {"m": 1}, {"m": 1}),
    "um": (Decimal("1e-6"), {"m": 1}, {"m": 1}),
    "nm": (Decimal("1e-9"), {"m": 1}, {"m": 1}),
    "L": (Decimal("1e-3"), {"m": 3}, {"m": 3}),
    "mL": (Decimal("1e-6"), {"m": 3}, {"m": 3}),
    "uL": (Decimal("1e-9"), {"m": 3}, {"m": 3}),
    "kg": (Decimal("1"), {"kg": 1}, {"kg": 1}),
    "g": (Decimal("1e-3"), {"kg": 1}, {"kg": 1}),
    "mg": (Decimal("1e-6"), {"kg": 1}, {"kg": 1}),
    "ug": (Decimal("1e-9"), {"kg": 1}, {"kg": 1}),
    "s": (Decimal("1"), {"s": 1}, {"s": 1}),
    "ms": (Decimal("1e-3"), {"s": 1}, {"s": 1}),
    "us": (Decimal("1e-6"), {"s": 1}, {"s": 1}),
    "ns": (Decimal("1e-9"), {"s": 1}, {"s": 1}),
    "min": (Decimal("60"), {"s": 1}, {"s": 1}),
    "h": (Decimal("3600"), {"s": 1}, {"s": 1}),
    "A": (Decimal("1"), {"A": 1}, {"A": 1}),
    "mA": (Decimal("1e-3"), {"A": 1}, {"A": 1}),
    "uA": (Decimal("1e-6"), {"A": 1}, {"A": 1}),
    "K": (Decimal("1"), {"K": 1}, {"K": 1}),
    "C": (Decimal("1"), {"K": 1}, {"K": 1}),
    "kV": (Decimal("1e3"), {"V": 1}, {"kg": 1, "m": 2, "s": -3, "A": -1}),
    "V": (Decimal("1"), {"V": 1}, {"kg": 1, "m": 2, "s": -3, "A": -1}),
    "mV": (Decimal("1e-3"), {"V": 1}, {"kg": 1, "m": 2, "s": -3, "A": -1}),
    "uV": (Decimal("1e-6"), {"V": 1}, {"kg": 1, "m": 2, "s": -3, "A": -1}),
    "MOhm": (Decimal("1e6"), {"Ohm": 1}, {"kg": 1, "m": 2, "s": -3, "A": -2}),
    "kOhm": (Decimal("1e3"), {"Ohm": 1}, {"kg": 1, "m": 2, "s": -3, "A": -2}),
    "Ohm": (Decimal("1"), {"Ohm": 1}, {"kg": 1, "m": 2, "s": -3, "A": -2}),
    "mOhm": (Decimal("1e-3"), {"Ohm": 1}, {"kg": 1, "m": 2, "s": -3, "A": -2}),
    "F": (Decimal("1"), {"F": 1}, {"kg": -1, "m": -2, "s": 4, "A": 2}),
    "mF": (Decimal("1e-3"), {"F": 1}, {"kg": -1, "m": -2, "s": 4, "A": 2}),
    "uF": (Decimal("1e-6"), {"F": 1}, {"kg": -1, "m": -2, "s": 4, "A": 2}),
    "nF": (Decimal("1e-9"), {"F": 1}, {"kg": -1, "m": -2, "s": 4, "A": 2}),
    "pF": (Decimal("1e-12"), {"F": 1}, {"kg": -1, "m": -2, "s": 4, "A": 2}),
    "T": (Decimal("1"), {"T": 1}, {"kg": 1, "s": -2, "A": -1}),
    "mT": (Decimal("1e-3"), {"T": 1}, {"kg": 1, "s": -2, "A": -1}),
    "uT": (Decimal("1e-6"), {"T": 1}, {"kg": 1, "s": -2, "A": -1}),
    "THz": (Decimal("1e12"), {"Hz": 1}, {"s": -1}),
    "GHz": (Decimal("1e9"), {"Hz": 1}, {"s": -1}),
    "MHz": (Decimal("1e6"), {"Hz": 1}, {"s": -1}),
    "kHz": (Decimal("1e3"), {"Hz": 1}, {"s": -1}),
    "Hz": (Decimal("1"), {"Hz": 1}, {"s": -1}),
    "kN": (Decimal("1e3"), {"N": 1}, {"kg": 1, "m": 1, "s": -2}),
    "N": (Decimal("1"), {"N": 1}, {"kg": 1, "m": 1, "s": -2}),
    "mN": (Decimal("1e-3"), {"N": 1}, {"kg": 1, "m": 1, "s": -2}),
    "GPa": (Decimal("1e9"), {"Pa": 1}, {"kg": 1, "m": -1, "s": -2}),
    "MPa": (Decimal("1e6"), {"Pa": 1}, {"kg": 1, "m": -1, "s": -2}),
    "kPa": (Decimal("1e3"), {"Pa": 1}, {"kg": 1, "m": -1, "s": -2}),
    "Pa": (Decimal("1"), {"Pa": 1}, {"kg": 1, "m": -1, "s": -2}),
    "mPa": (Decimal("1e-3"), {"Pa": 1}, {"kg": 1, "m": -1, "s": -2}),
    "kJ": (Decimal("1e3"), {"J": 1}, {"kg": 1, "m": 2, "s": -2}),
    "J": (Decimal("1"), {"J": 1}, {"kg": 1, "m": 2, "s": -2}),
    "mJ": (Decimal("1e-3"), {"J": 1}, {"kg": 1, "m": 2, "s": -2}),
    "kW": (Decimal("1e3"), {"W": 1}, {"kg": 1, "m": 2, "s": -3}),
    "W": (Decimal("1"), {"W": 1}, {"kg": 1, "m": 2, "s": -3}),
    "mW": (Decimal("1e-3"), {"W": 1}, {"kg": 1, "m": 2, "s": -3}),
    "rad": (Decimal("1"), {"rad": 1}, {"rad": 1}),
    "deg": (Decimal("0.01745329251994329576923690768"), {"rad": 1}, {"rad": 1}),
}

_SUPERSCRIPT_TRANS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")

def _strip_outer_balanced_parens(expr):
    s = str(expr or "").strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        matched_end = False
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    matched_end = i == (len(s) - 1)
                    break
        if matched_end:
            s = s[1:-1].strip()
        else:
            break
    return s

def _clean_unit(raw):
    cleaned = str(raw or "").strip()
    if cleaned.lower() == "unit":
        return ""
    return cleaned

def canonicalize_unit_symbol(unit_str):
    u = _strip_outer_balanced_parens(_clean_unit(unit_str))
    if not u:
        return ""
    if u in ("℃", "°C", "°c") or u.lower() in ("c", "degc", "celsius"):
        return "C"
    if u.lower() in ("k", "kelvin"):
        return "K"
    if u in ("°", "deg") or u.lower() in ("deg", "degree", "degrees"):
        return "deg"
    if u in ("Ω", "Ω") or u.lower() in ("ohm", "ohms"):
        return "Ohm"
    if u in ("kΩ", "kΩ", "KΩ", "KΩ") or u.lower() in ("kohm", "kohms"):
        return "kOhm"
    if u in ("MΩ", "MΩ") or u.lower() in ("mohm_mega",) or u == "MOhm":
        return "MOhm"
    if u in ("mΩ", "mΩ", "mOhm") or u.lower() == "mohm":
        return "mOhm"
    if u in ("μm", "µm", "um"):
        return "um"
    if u in ("μg", "µg", "ug"):
        return "ug"
    if u in ("μV", "µV", "uV"):
        return "uV"
    if u in ("μA", "µA", "uA"):
        return "uA"
    if u in ("μs", "µs", "us"):
        return "us"
    if u in ("μF", "µF", "uF"):
        return "uF"
    if u in ("μT", "µT", "uT"):
        return "uT"
    if u in ("mL", "ml"):
        return "mL"
    if u in ("μL", "µL", "μl", "µl", "uL", "ul"):
        return "uL"
    if u in ("L", "l"):
        return "L"
    if u.lower() in ("m", "dm", "cm", "mm", "nm", "km", "kg", "g", "mg", "s", "ms", "ns", "min", "h", "rad"):
        return u.lower()
    return u

def _preprocess_unit_expr(unit_str):
    s = _strip_outer_balanced_parens(str(unit_str or ""))
    s = s.replace("℃", "C").replace("°C", "C").replace("°c", "C")
    s = s.replace("°", "deg")
    s = s.replace("μ", "u").replace("µ", "u").replace("Ω", "Ohm").replace("Ω", "Ohm")
    s = re.sub(r"[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "^" + m.group(0).translate(_SUPERSCRIPT_TRANS), s)
    s = re.sub(r"\^+", "^", s)
    s = s.replace("·", "*").replace("⋅", "*").replace("•", "*").replace("×", "*")
    s = re.sub(r"(?<=[A-Za-z0-9_)])\s+(?=[A-Za-z_(])", "*", s)
    return _strip_outer_balanced_parens(re.sub(r"\s+", "", s))

def _tokenize_unit_expr(expr):
    tokens = re.findall(r"\*\*|\^|\*|/|\(|\)|-?\d+|[A-Za-z_]+", expr)
    if "".join(tokens) != expr:
        raise ValueError(f"UNIT_SYNTAX_INVALID: '{expr}'")
    return tokens

def _parse_unit_to_si_components(unit_str):
    cleaned = _preprocess_unit_expr(unit_str)
    if not cleaned or cleaned.lower() in ("dimensionless", "1", "无量纲", "unit"):
        return Decimal("1"), {}, {}
    tokens = _tokenize_unit_expr(cleaned)
    state = {"pos": 0}

    def _merge_pow(target, src, power):
        for k, v in src.items():
            nv = target.get(k, 0) + v * power
            if nv == 0:
                target.pop(k, None)
            else:
                target[k] = nv

    def _parse_expr():
        scale, dims, syms = _parse_factor()
        while state["pos"] < len(tokens) and tokens[state["pos"]] in ("*", "/"):
            op = tokens[state["pos"]]
            state["pos"] += 1
            r_scale, r_dims, r_syms = _parse_factor()
            if op == "*":
                scale = scale * r_scale
                _merge_pow(dims, r_dims, 1)
                _merge_pow(syms, r_syms, 1)
            else:
                scale = scale / r_scale
                _merge_pow(dims, r_dims, -1)
                _merge_pow(syms, r_syms, -1)
        return scale, dims, syms

    def _parse_factor():
        pos = state["pos"]
        if pos >= len(tokens):
            raise ValueError(f"UNIT_SYNTAX_INVALID: unexpected end of '{unit_str}'")
        tok = tokens[pos]
        if tok == "(":
            state["pos"] += 1
            scale, dims, syms = _parse_expr()
            if state["pos"] >= len(tokens) or tokens[state["pos"]] != ")":
                raise ValueError(f"UNIT_SYNTAX_INVALID: unmatched '(' in '{unit_str}'")
            state["pos"] += 1
        elif tok == "1":
            state["pos"] += 1
            scale, dims, syms = Decimal("1"), {}, {}
        else:
            state["pos"] += 1
            atom = canonicalize_unit_symbol(tok)
            if atom not in _UNIT_ATOM_SPECS:
                raise ValueError(f"UNIT_UNRECOGNIZED: '{tok}' in '{unit_str}'")
            a_scale, a_si_syms, a_dims = _UNIT_ATOM_SPECS[atom]
            scale = a_scale
            dims = dict(a_dims)
            syms = dict(a_si_syms)

        exp_val = 1
        if state["pos"] < len(tokens) and tokens[state["pos"]] in ("^", "**"):
            state["pos"] += 1
            if state["pos"] >= len(tokens):
                raise ValueError(f"UNIT_SYNTAX_INVALID: missing exponent in '{unit_str}'")
            try:
                exp_val = int(tokens[state["pos"]])
            except ValueError as exc:
                raise ValueError(f"UNIT_SYNTAX_INVALID: non-integer exponent '{tokens[state['pos']]}'") from exc
            state["pos"] += 1

        if exp_val != 1:
            if exp_val >= 0:
                scale = scale ** exp_val
            else:
                scale = Decimal("1") / (scale ** (-exp_val))
            dims = {k: v * exp_val for k, v in dims.items() if v * exp_val != 0}
            syms = {k: v * exp_val for k, v in syms.items() if v * exp_val != 0}
        return scale, dims, syms

    out_scale, out_dims, out_syms = _parse_expr()
    if state["pos"] != len(tokens):
        raise ValueError(f"UNIT_SYNTAX_INVALID: trailing tokens in '{unit_str}'")
    return out_scale, out_dims, out_syms

def _format_si_symbol_map(syms):
    if not syms:
        return "dimensionless"
    num = [(k, v) for k, v in syms.items() if v > 0]
    den = [(k, -v) for k, v in syms.items() if v < 0]
    def _fmt(items):
        return "*".join(f"{k}^{p}" if p != 1 else k for k, p in items)
    num_str = _fmt(num) if num else "1"
    if not den:
        return num_str
    den_str = _fmt(den)
    if len(den) > 1:
        return f"{num_str}/({den_str})"
    return f"{num_str}/{den_str}"

def normalize_unit_to_si(unit_str):
    raw = str(unit_str or "").strip()
    if not raw or raw.lower() == "unit":
        return 1.0, "", None
    scale_dec, _, syms = _parse_unit_to_si_components(raw)
    si_unit = _format_si_symbol_map(syms)
    factor = float(scale_dec)
    if canonicalize_unit_symbol(_preprocess_unit_expr(raw)) == si_unit and factor == 1.0:
        return 1.0, si_unit, None
    return factor, si_unit, f"Normalized unit '{raw}' -> SI '{si_unit}' (factor={factor:g})"

def convert_unit_scale(value, from_unit, to_unit):
    fu = _clean_unit(from_unit)
    tu = _clean_unit(to_unit)
    if not fu or not tu:
        return float(value), 1.0, None
    fu_canon = canonicalize_unit_symbol(_preprocess_unit_expr(fu))
    tu_canon = canonicalize_unit_symbol(_preprocess_unit_expr(tu))
    if fu_canon == tu_canon:
        return float(value), 1.0, "identity_same_unit"
    f_scale, f_dims, _ = _parse_unit_to_si_components(fu)
    t_scale, t_dims, _ = _parse_unit_to_si_components(tu)
    if f_dims != t_dims:
        raise ValueError(f"UNIT_DIMENSION_INCOMPATIBLE: '{from_unit}' -> '{to_unit}'")
    ratio = f_scale / t_scale
    factor = float(ratio)
    if ratio == Decimal("1") and fu_canon == tu_canon:
        return float(value), 1.0, "identity_same_unit"
    return float(value) * factor, factor, f"Converted unit '{from_unit}' -> '{to_unit}' (factor={factor:g})"

def compute_type_b_uncertainty(delta_inst, distribution="uniform", k_factor=None):
    delta = abs(float(delta_inst))
    dist = str(distribution or "uniform").strip().lower()
    if k_factor is not None and math.isfinite(float(k_factor)) and float(k_factor) > 0.0:
        kf = float(k_factor)
        return delta / kf, f"{delta:g}/{kf:g} ({dist or 'custom_k'})"
    if dist in ("normal", "gaussian"):
        return delta / 2.0, f"{delta:g}/2 (normal k=2)"
    if dist in ("normal_k3", "3sigma"):
        return delta / 3.0, f"{delta:g}/3 (normal k=3)"
    if dist in ("triangular", "tri"):
        return delta / math.sqrt(6.0), f"{delta:g}/sqrt(6) (triangular)"
    return delta / math.sqrt(3.0), f"{delta:g}/sqrt(3) (uniform)"

def compute_ols_slope_u_b(xs, u_b_y, is_hysteresis_mean=False):
    if u_b_y <= 0.0 or not math.isfinite(u_b_y) or len(xs) < 2:
        return 0.0, "zero_sxx_or_ub"
    mean_x = sum(xs) / len(xs)
    s_xx = sum((float(x) - mean_x) ** 2 for x in xs)
    if s_xx <= 1e-30:
        return 0.0, "zero_sxx_or_ub"
    u_b_slope = float(u_b_y) / math.sqrt(s_xx)
    if is_hysteresis_mean:
        basis = f"u_B(y)/sqrt(S_xx) with correlated-instrument conservative mean policy (u_B(y)={u_b_y:.6g}, S_xx={s_xx:.6g})"
    else:
        basis = f"u_B(y)/sqrt(S_xx) (u_B(y)={u_b_y:.6g}, S_xx={s_xx:.6g})"
    return u_b_slope, basis

""" + "\n".join(inspect.getsource(fn) for fn in (_group_unit, _divide_units, derive_parameter_unit)) + r"""

def format_value_with_uncertainty(value, uncertainty, *, preserve_zero=False):
    if preserve_zero and uncertainty == 0.0:
        v = Decimal(f"{value:.12g}")
        places = max(0, -v.as_tuple().exponent)
        return {
            "value_raw": value, "value_rounded": float(v), "value_formatted": f"{v:.{places}f}",
            "uncertainty_raw": 0.0, "uncertainty_rounded": 0.0, "uncertainty_formatted": f"{0:.{places}f}",
            "sig_figs": 1, "decimal_places": places,
        }
    u_is_valid = math.isfinite(uncertainty) and uncertainty > 0.0
    u_raw = float(uncertainty) if u_is_valid else 1e-6
    d_u = Decimal(f"{u_raw:.12g}")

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

    v_raw = float(value) if math.isfinite(value) else 0.0
    d_v = Decimal(f"{v_raw:.12g}")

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
        "value_raw": v_raw,
        "value_rounded": float(v_dec),
        "value_formatted": v_str,
        "uncertainty_raw": u_raw,
        "uncertainty_rounded": float(u_dec),
        "uncertainty_formatted": u_str,
        "sig_figs": sig_figs,
        "decimal_places": dec_places,
        "formatted_pair": f"{v_str} ± {u_str}",
    }

def round_uncertainty_v3(u):
    res = format_value_with_uncertainty(0.0, u)
    return res["uncertainty_rounded"], res["sig_figs"]

def format_scientific_with_uncertainty(value, uncertainty, unit=""):
    u_is_valid = math.isfinite(uncertainty) and uncertainty > 0.0
    v_raw = float(value) if math.isfinite(value) else 0.0
    d_v = Decimal(f"{v_raw:.12g}")
    if not u_is_valid:
        exp = d_v.adjusted() if d_v != 0 else 0
        m_v = d_v.scaleb(-exp)
        v_str = f"{m_v:.3f}"
        unit_clean = _clean_unit(unit)
        unit_sfx = f" {unit_clean}" if unit_clean else ""
        if abs(exp) >= 3:
            formatted = f"({v_str} ± 0.000) × 10^{exp}{unit_sfx}"
        else:
            formatted = f"{d_v:.4f} ± 0.0000{unit_sfx}"
        return {
            "value_raw": v_raw,
            "uncertainty_raw": 0.0,
            "value_rounded": float(d_v),
            "uncertainty_rounded": 0.0,
            "mantissa_value": v_str,
            "mantissa_uncertainty": "0.000",
            "exponent": exp,
            "sig_figs": 0,
            "unit": unit_clean,
            "formatted_scientific": formatted,
        }
    u_raw = float(uncertainty)
    d_u = Decimal(f"{u_raw:.12g}")
    u_exp = d_u.adjusted()
    mantissa_u = d_u.scaleb(-u_exp)
    leading = int(mantissa_u.to_integral_value(rounding=ROUND_FLOOR))
    if leading in (1, 2):
        sig_figs = 2
        quant_exp = u_exp - 1
    else:
        sig_figs = 1
        quant_exp = u_exp
    q = Decimal(1).scaleb(quant_exp)
    if quant_exp <= 0:
        u_dec = d_u.quantize(q, rounding=ROUND_CEILING)
        v_dec = d_v.quantize(q, rounding=ROUND_HALF_UP)
    else:
        u_dec = (d_u / q).to_integral_value(rounding=ROUND_CEILING) * q
        v_dec = (d_v / q).to_integral_value(rounding=ROUND_HALF_UP) * q
    common_exp = v_dec.adjusted() if v_dec != 0 else u_dec.adjusted()
    m_dec_places = max(0, common_exp - quant_exp)
    m_v = v_dec.scaleb(-common_exp)
    m_u = u_dec.scaleb(-common_exp)
    mv_str = f"{m_v:.{m_dec_places}f}"
    mu_str = f"{m_u:.{m_dec_places}f}"
    unit_clean = _clean_unit(unit)
    unit_sfx = f" {unit_clean}" if unit_clean else ""
    if abs(common_exp) >= 3:
        formatted = f"({mv_str} ± {mu_str}) × 10^{common_exp}{unit_sfx}"
    else:
        if quant_exp <= 0:
            dp = -quant_exp
            vf = f"{v_dec:.{dp}f}"
            uf = f"{u_dec:.{dp}f}"
        else:
            vf = f"{v_dec:.0f}"
            uf = f"{u_dec:.0f}"
        formatted = f"{vf} ± {uf}{unit_sfx}"
    return {
        "value_raw": v_raw,
        "uncertainty_raw": u_raw,
        "value_rounded": float(v_dec),
        "uncertainty_rounded": float(u_dec),
        "mantissa_value": mv_str,
        "mantissa_uncertainty": mu_str,
        "exponent": common_exp,
        "sig_figs": sig_figs,
        "unit": unit_clean,
        "formatted_scientific": formatted,
    }

def _read_rows_with_delim(file_path, delimiter_hint=None):
    raw_text = file_path.read_text(encoding="utf-8-sig")
    if delimiter_hint:
        delim = delimiter_hint
    else:
        first_lines = [ln for ln in raw_text.splitlines() if ln.strip()][:5]
        delim = ","
        for d in ("\t", ";", "|", ","):
            counts = [ln.count(d) for ln in first_lines]
            if counts and min(counts) >= 1:
                delim = d
                break
    return [dict(r) for r in csv.DictReader(raw_text.splitlines(keepends=True), delimiter=delim)]

def _parse_num(val):
    s = str(val if val is not None else "").strip()
    if s in MISSING_TOKENS:
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except Exception:
        return None

def _parse_num_strict(val, col_name, row_idx):
    s = str(val if val is not None else "").strip()
    if s in MISSING_TOKENS:
        return None
    try:
        f = float(s)
        if not math.isfinite(f):
            raise ValueError("non-finite")
        return f
    except Exception:
        raise ValueError(f"NON_NUMERIC_ROW_LOSS_BLOCKED: column '{col_name}' non-numeric value '{s[:40]}' at row {row_idx + 2}")

def _is_celsius(x_unit, xs):
    ul = str(x_unit or "").strip().lower()
    if any(tok in ul for tok in ("c", "℃", "degc")):
        return True
    if "k" in ul:
        return False
    return float(np.min(xs)) < 150.0

def _r2_and_res_std(y_true, y_pred, n_params):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-30 else 1.0
    r2 = max(0.0, min(1.0, float(r2)))
    dof = max(1, len(y_true) - int(n_params))
    res_std = math.sqrt(max(0.0, ss_res) / dof)
    return r2, res_std

def grubbs_test_1d(values, alpha=0.05, labels=None, unit=""):
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    lbls = list(labels) if labels is not None else [f"idx_{i}" for i in range(n)]
    if n < 3:
        return {
            "applicable": False,
            "sample_size_regime": "insufficient_lt_3",
            "n": n,
            "alpha": alpha,
            "G": None,
            "G_crit": None,
            "outliers": [],
            "note": f"有效样本量 n={n} < 3，不满足 Grubbs 检验最低样本量要求",
        }
    regime = "table_range_3_to_30" if n <= 30 else "large_sample_gt_30"
    t_val = float(stats.t.ppf(1.0 - alpha / (2.0 * n), df=n - 2))
    g_crit = float(((n - 1.0) / math.sqrt(n)) * math.sqrt((t_val ** 2) / (n - 2.0 + t_val ** 2)))
    std_v = float(np.std(arr, ddof=1))
    if not math.isfinite(std_v) or std_v <= 1e-15:
        return {
            "applicable": True,
            "sample_size_regime": regime,
            "critical_value_method": "student_t_quantile",
            "n": n,
            "alpha": alpha,
            "G": 0.0,
            "G_crit": round(g_crit, 6),
            "outliers": [],
            "note": "样本方差近零（std≈0），无统计离群点",
        }
    mean_v = float(np.mean(arr))
    abs_devs = np.abs(arr - mean_v)
    max_idx = int(np.argmax(abs_devs))
    g_stat = float(abs_devs[max_idx] / std_v)
    outliers = []
    if g_stat > g_crit:
        outliers.append({
            "label": str(lbls[max_idx]),
            "observed_value": float(arr[max_idx]),
            "predicted_value": mean_v,
            "residual": float(arr[max_idx] - mean_v),
            "unit": unit or "dimensionless",
            "G": round(g_stat, 6),
            "G_crit": round(g_crit, 6),
        })
    return {
        "applicable": True,
        "sample_size_regime": regime,
        "critical_value_method": "student_t_quantile",
        "n": n,
        "alpha": alpha,
        "G": round(g_stat, 6),
        "G_crit": round(g_crit, 6),
        "outliers": outliers,
        "note": "存在显著离群点 (G > G_crit)" if outliers else "未检出显著离群点 (G <= G_crit)",
    }

def prepare_hysteresis_rows(rows, plan):
    pairs = plan.get("hysteresis_pairs") or []
    if not pairs:
        return rows, []
    enriched = [dict(r) for r in rows]
    diagnostics = []
    for hp in pairs:
        lcol = hp["load_col"]
        ucol = hp["unload_col"]
        mcol = hp["mean_col"]
        msrc = hp.get("mean_source", "derived_mean")
        has_existing = bool(enriched and mcol in enriched[0])
        diffs = []
        abs_diffs = []
        discs = []
        observations = []
        for row_idx, r in enumerate(enriched):
            lv = _parse_num_strict(r.get(lcol), lcol, row_idx)
            uv = _parse_num_strict(r.get(ucol), ucol, row_idx)
            if lv is None or uv is None:
                r[mcol] = ""
                continue
            x = _parse_num_strict(r.get(plan["x_column"]), plan["x_column"], row_idx)
            if x is not None:
                observations.append((x, lv, uv))
            diffs.append(lv - uv)
            abs_diffs.append(abs(lv - uv))
            computed_m = (lv + uv) / 2.0
            if has_existing and msrc == "existing_verified":
                mv = _parse_num_strict(r.get(mcol), mcol, row_idx)
                if mv is not None:
                    discs.append(abs(mv - computed_m))
            else:
                r[mcol] = repr(computed_m)
        max_disc = max(discs) if discs else 0.0
        slopes = {}
        if plan.get("template_sha256"):
            if len(observations) != len(rows):
                raise ValueError("Incomplete load pair")
            observations.sort()
            xs, up, down = zip(*observations)
            half = len(xs) // 2
            steps = np.diff(xs)
            delta = None
            if len(xs) % 2 == 0 and np.allclose(steps, steps[0], atol=0, rtol=1e-8):
                means = (np.array(up) + down) / 2
                delta = float(np.mean(means[half:] - means[:half]) / (xs[half] - xs[0]))
            slopes = {"load_slope": float(stats.linregress(xs, up).slope),
                      "unload_slope": float(stats.linregress(xs, down).slope),
                      "successive_difference_slope": delta}
        diagnostics.append({
            **slopes,
            "load_col": lcol,
            "unload_col": ucol,
            "mean_col": mcol,
            "mean_source": "existing_verified" if has_existing else "derived_mean",
            "unit_literal": _clean_unit(hp.get("unit_literal", "")),
            "max_backlash": max(abs_diffs) if abs_diffs else None,
            "mean_backlash": (sum(diffs) / len(diffs)) if diffs else None,
            "max_mean_discrepancy": max_disc,
            "verified_ok": bool(diffs) and (max_disc <= 1e-5),
            "pair_count": len(diffs),
        })
    return enriched, diagnostics

def _damped_curve(t, theta_0, amplitude, gamma, omega, phi):
    return theta_0 + amplitude * np.exp(-gamma * t) * np.cos(omega * t + phi)


def _fit_damped_sinusoid(x, y, x_unit, y_unit):
    model = "damped_sinusoid"
    n = len(x)
    elapsed = x - np.min(x)
    times = np.unique(elapsed)
    if len(times) < 12 or not x_unit or np.ptp(y) <= 0:
        return {"model": model, "status": "insufficient_data", "valid_n": n, "unit_warnings": []}
    convert_unit_scale(1, x_unit, "s")

    # Normalize elapsed time by the observation span to condition the fit. Only the
    # spectral initializer trims spikes; all observations enter curve_fit and Grubbs.
    span = float(times[-1])
    t = elapsed / span
    order = np.argsort(t, kind="stable")
    seed_idx = order[np.linspace(0, n - 1, min(n, 4096), dtype=int)]
    seed_t = t[seed_idx]
    low, high = np.percentile(y, [2, 98])
    seed_y = np.clip(y[seed_idx], low, high)
    centered = seed_y - np.mean(seed_y)
    if np.ptp(centered) <= 0:
        return {"model": model, "status": "insufficient_data", "valid_n": n, "unit_warnings": []}

    omega_low = 2 * math.pi
    omega_high = min(math.pi * span / float(np.median(np.diff(times))), 2 * math.pi * 1000)
    grid = np.linspace(omega_low, omega_high, 4096)
    # Bound the sample-by-frequency arrays allocated by SciPy under the sandbox memory cap.
    power = np.concatenate([signal.lombscargle(seed_t, centered, chunk) for chunk in np.array_split(grid, 64)])
    seeds = [float(grid[np.argmax(power)])]
    crossings = np.flatnonzero(np.diff(np.signbit(centered)))
    if len(crossings) >= 3:
        t_cross = seed_t[crossings] - centered[crossings] * (
            (seed_t[crossings + 1] - seed_t[crossings]) / (centered[crossings + 1] - centered[crossings])
        )
        periods = t_cross[2:] - t_cross[:-2]
        if np.any(periods > 0):
            frequency = float(2 * math.pi / np.median(periods[periods > 0]))
            if omega_low <= frequency <= omega_high and abs(frequency - seeds[0]) > 0.1:
                seeds.append(frequency)

    early = np.abs(centered[seed_t <= 0.25])
    late = np.abs(centered[seed_t >= 0.75])
    early_amp = float(np.percentile(early, 90))
    late_amp = float(np.percentile(late, 90))
    gamma_seed = min(5.0, max(0.0, math.log(early_amp / late_amp) / 0.75)) if early_amp > 0 and late_amp > 0 else 0.0
    names = ("theta_0", "A", "gamma", "omega", "phi")
    best = None
    for omega_seed in seeds:
        envelope = np.exp(-gamma_seed * seed_t)
        features = np.column_stack((np.ones(len(seed_t)), envelope * np.cos(omega_seed * seed_t),
                                   envelope * np.sin(omega_seed * seed_t)))
        offset, in_phase, quadrature = np.linalg.lstsq(features, seed_y, rcond=None)[0]
        p0 = (offset, max(math.hypot(in_phase, quadrature), np.finfo(float).eps), gamma_seed,
              omega_seed, math.atan2(-quadrature, in_phase))
        try:
            fitted, covariance = optimize.curve_fit(
                _damped_curve, t, y, p0=p0,
                bounds=([-np.inf, np.finfo(float).tiny, 0.0, omega_low, -np.inf],
                        [np.inf, np.inf, np.inf, omega_high, np.inf]),
                x_scale="jac", max_nfev=1200,
            )
        except (RuntimeError, ValueError):
            continue
        if not np.all(np.isfinite(fitted)) or not np.all(np.isfinite(covariance)) or np.any(np.diag(covariance) < 0):
            continue
        y_hat = _damped_curve(t, *fitted)
        ss_res = float(np.sum((y - y_hat) ** 2))
        if math.isfinite(ss_res) and (best is None or ss_res < best[0]):
            best = ss_res, fitted, covariance

    if best is None:
        return {"model": model, "status": "fit_failed", "valid_n": n, "unit_warnings": []}

    ss_res, fitted, covariance = best
    time_scale = np.array([1.0, 1.0, 1 / span, 1 / span, 1.0])
    fitted = fitted * time_scale
    fitted[4] = (fitted[4] + math.pi) % (2 * math.pi) - math.pi
    covariance = covariance * np.outer(time_scale, time_scale)
    params = dict(zip(names, fitted.tolist()))
    stderr = dict(zip(names, np.sqrt(np.diag(covariance)).tolist()))
    omega = params["omega"]
    period = 2 * math.pi / omega
    period_stderr = period * stderr["omega"] / omega
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    fmt = format_value_with_uncertainty(period, period_stderr, preserve_zero=True)
    return {
        "model": model, "status": "ok", "valid_n": n,
        "params": params, "param_stderr": stderr,
        "parameter_order": list(names), "covariance": covariance.tolist(),
        "parameter_units": {"theta_0": y_unit, "A": y_unit, "gamma": _divide_units("1", x_unit),
                            "omega": _divide_units("rad", x_unit), "phi": "rad"},
        "time_origin": float(np.min(x)), "period": period, "period_stderr": period_stderr,
        "period_unit": x_unit, "r2": 1 - ss_res / ss_tot, "rmse": math.sqrt(ss_res / n),
        "residual_std": math.sqrt(ss_res / (n - len(names))),
        "primary_param": period, "primary_param_formatted": fmt["value_formatted"],
        "u_a_value": period_stderr, "u_a_formatted": fmt["uncertainty_formatted"],
        "u_a_sig_figs": fmt["sig_figs"], "u_a_unit": x_unit, "unit_warnings": [],
        "u_a_basis": "Period standard error (2*pi/omega**2)*u_A(omega) from fit covariance",
    }


def _smooth_local_knots(knots, levels):
    # Blend each interior level with the line through its neighbors. This preserves
    # affine data, including on irregular grids, while giving curvature a residual.
    weight = (knots[1:-1] - knots[:-2]) / (knots[2:] - knots[:-2])
    neighbor_level = (1 - weight) * levels[:-2] + weight * levels[2:]
    smooth = levels.copy()
    smooth[1:-1] = 0.5 * (levels[1:-1] + neighbor_level)
    return smooth


def _sampling_precision(values):
    return 64 * math.ulp(float(np.max(np.abs(values))))


def _fit_asymmetric_peak(x, y, x_unit, y_unit):
    model = "asymmetric_peak"
    knots, group = np.unique(x, return_inverse=True)
    if len(knots) < 9:
        return {"model": model, "status": "insufficient_data", "valid_n": len(x)}
    levels = np.bincount(group, weights=y) / np.bincount(group)
    heights = np.maximum(0, ndimage.median_filter(levels, size=3, mode="nearest"))
    smoothing_method = "median_3"
    if np.max(np.abs(y - heights[group])) <= _sampling_precision(y):
        heights = np.maximum(0, _smooth_local_knots(knots, heights))
        smoothing_method = "median_3_then_local_linear_blend"
        if np.max(np.abs(y - heights[group])) <= _sampling_precision(y):
            return {"model": model, "status": "degenerate_smoothed_peak", "valid_n": len(x)}
    top = int(np.argmax(heights))
    if top in (0, len(knots) - 1) or heights[top] <= 0 or heights[top] <= max(heights[0], heights[-1]):
        return {"model": model, "status": "no_internal_peak", "valid_n": len(x)}
    peak_height = float(heights[top])
    # Use the midpoint when smoothing leaves two equally high neighboring knots.
    plateau_end = top
    while plateau_end + 1 < len(heights) and heights[plateau_end + 1] == peak_height:
        plateau_end += 1
    peak_x = float((knots[top] + knots[plateau_end]) / 2)
    curve = interpolate.PchipInterpolator(knots, heights, extrapolate=False)
    residuals = y - curve(x)
    distance = np.abs(x - peak_x)
    local_radius = max(0.05 * float(np.ptp(knots)), float(np.partition(distance, 4)[4]))
    local = residuals[distance <= local_radius]
    peak_u_a = float(np.sqrt(np.mean(local ** 2)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    u_a_basis = f"Local residual RMSE within {local_radius:.6g} of the peak (n={len(local)})"
    if np.max(np.abs(local)) <= _sampling_precision(y):
        peak_u_a = rmse
        u_a_basis = "Full residual RMSE because local residuals are below numerical resolution"
    fmt = format_value_with_uncertainty(peak_height, peak_u_a, preserve_zero=True)
    peak_unit, unit_warnings = derive_parameter_unit(model, x_unit, y_unit)
    first_x, last_x = float(knots[0]), float(knots[-1])
    area = float(curve.integrate(first_x, last_x))
    area_unit = "*".join(_group_unit(unit) for unit in (y_unit, x_unit) if unit) or "dimensionless"
    if not x_unit:
        unit_warnings.append("Missing x_unit for asymmetric_peak integration.")
    r2, residual_std = _r2_and_res_std(y, y - residuals, 1)
    return {
        "model": model, "status": "ok", "valid_n": len(x), "r2": r2,
        "residual_std": residual_std, "residual_std_unit": peak_unit,
        "rmse": rmse, "smoothing_applied": True, "smoothing_method": smoothing_method,
        "x_knots": knots.tolist(), "y_knots": heights.tolist(),
        "minimum_fitted_value": float(np.min(heights)),
        "primary_param": peak_height, "primary_param_formatted": fmt["value_formatted"],
        "u_a_value": peak_u_a, "u_a_formatted": fmt["uncertainty_formatted"],
        "u_a_sig_figs": fmt["sig_figs"], "u_a_unit": peak_unit, "unit_warnings": unit_warnings,
        "u_a_basis": u_a_basis,
        "params": {
            "peak_height": peak_height, "peak_height_unit": peak_unit,
            "peak_x": peak_x, "peak_x_unit": x_unit,
            "integrated_area": area, "integrated_area_unit": area_unit,
            "integration_bounds": [first_x, last_x],
        },
    }


def fit_channel_model(xs, ys, model_name, x_unit="", y_unit=""):
    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float)
    n = len(x_arr)
    min_n = 1 if model_name == "summary_stats" else (4 if model_name == "polynomial_deg3" else 3)
    if n < min_n:
        return {"model": model_name, "status": "insufficient_data", "valid_n": n, "unit_warnings": []}

    if model_name == "damped_sinusoid":
        return _fit_damped_sinusoid(x_arr, y_arr, x_unit, y_unit)
    if model_name == "asymmetric_peak":
        return _fit_asymmetric_peak(x_arr, y_arr, x_unit, y_unit)
    if model_name == "multi_peak_spectrum":
        return _fit_multi_peak_spectrum(x_arr, y_arr, x_unit, y_unit)

    if model_name == "linear":
        if np.ptp(x_arr) <= 1e-30:
            return {"model": model_name, "status": "insufficient_data", "valid_n": n, "unit_warnings": []}
        fit = stats.linregress(x_arr, y_arr)
        preds = fit.intercept + fit.slope * x_arr
        r2, res_std = _r2_and_res_std(y_arr, preds, 2)
        u_unit, u_warns = derive_parameter_unit("linear", x_unit, y_unit)
        fmt = format_value_with_uncertainty(float(fit.slope), float(fit.stderr))
        return {
            "model": "linear",
            "status": "ok",
            "valid_n": n,
            "slope": float(fit.slope),
            "intercept": float(fit.intercept),
            "slope_stderr": float(fit.stderr),
            "r2": r2,
            "residual_std": res_std,
            "primary_param": float(fit.slope),
            "primary_param_formatted": fmt["value_formatted"],
            "u_a_value": float(fit.stderr),
            "u_a_formatted": fmt["uncertainty_formatted"],
            "u_a_sig_figs": fmt["sig_figs"],
            "u_a_unit": u_unit,
            "unit_warnings": u_warns,
            "u_a_basis": "OLS slope stderr (scipy.stats.linregress)",
            "params": {"slope": float(fit.slope), "intercept": float(fit.intercept), "slope_stderr": float(fit.stderr)},
        }

    if model_name in ("polynomial_deg2", "polynomial_deg3"):
        deg = 2 if model_name == "polynomial_deg2" else 3
        if n <= deg + 1 or len(np.unique(x_arr)) < deg + 1:
            return {"model": model_name, "status": "insufficient_data", "valid_n": n, "unit_warnings": []}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", np.exceptions.RankWarning)
                coeffs, cov = np.polyfit(x_arr, y_arr, deg, cov=True)
        except (np.exceptions.RankWarning, np.linalg.LinAlgError):
            return {"model": model_name, "status": "fit_failed", "valid_n": n, "unit_warnings": []}
        variances = np.diag(cov)
        if not np.all(np.isfinite(coeffs)) or not np.all(np.isfinite(variances)) or np.any(variances < 0):
            return {"model": model_name, "status": "fit_failed", "valid_n": n, "unit_warnings": []}
        coeff_stderrs = np.sqrt(variances).tolist()
        preds = np.polyval(coeffs, x_arr)
        r2, res_std = _r2_and_res_std(y_arr, preds, deg + 1)
        coeffs_list = [float(c) for c in coeffs]
        u_unit, u_warns = derive_parameter_unit(model_name, x_unit, y_unit)
        lead_stderr = coeff_stderrs[0]
        coeff_units = [
            _divide_units(y_unit or "1", x_unit or "(x_unit_unknown)", power) for power in range(deg, 0, -1)
        ] + [y_unit or "dimensionless"]
        fmt = format_value_with_uncertainty(coeffs_list[0], lead_stderr, preserve_zero=True)
        return {
            "model": model_name,
            "status": "ok",
            "valid_n": n,
            "coeffs": coeffs_list,
            "coeff_stderrs": coeff_stderrs,
            "r2": r2,
            "residual_std": res_std,
            "residual_std_unit": y_unit or "dimensionless",
            "primary_param": float(coeffs_list[0]),
            "primary_param_formatted": fmt["value_formatted"],
            "u_a_value": lead_stderr,
            "u_a_formatted": fmt["uncertainty_formatted"],
            "u_a_sig_figs": fmt["sig_figs"],
            "u_a_unit": u_unit,
            "unit_warnings": u_warns,
            "u_a_basis": f"Degree-{deg} leading coefficient covariance standard error (dof={n - deg - 1})",
            "params": {"coeffs": coeffs_list, "coeff_stderrs": coeff_stderrs, "coeff_units": coeff_units},
        }

    if model_name == "exponential_arrhenius":
        use_c = _is_celsius(x_unit, x_arr)
        tk = x_arr + 273.15 if use_c else x_arr
        mask = (y_arr > 0.0) & (tk > 0.0)
        if int(np.sum(mask)) < 3:
            return {"model": model_name, "status": "insufficient_data", "valid_n": int(np.sum(mask)), "unit_warnings": []}
        tk_v = tk[mask]
        y_v = y_arr[mask]
        inv_tk = 1.0 / tk_v
        if np.ptp(inv_tk) <= 1e-30:
            return {"model": model_name, "status": "insufficient_data", "valid_n": len(y_v), "unit_warnings": []}
        fit = stats.linregress(inv_tk, np.log(y_v))
        B = float(fit.slope)
        a = float(fit.intercept)
        B_stderr = float(fit.stderr)
        r2_log = float(fit.rvalue ** 2)
        y_pred = np.exp(a + B * inv_tk)
        r2_raw, res_std = _r2_and_res_std(y_v, y_pred, 2)
        u_unit, u_warns = derive_parameter_unit("exponential_arrhenius", x_unit, y_unit)
        fmt = format_value_with_uncertainty(B, B_stderr)
        return {
            "model": "exponential_arrhenius",
            "status": "ok",
            "valid_n": len(y_v),
            "B": B,
            "a": a,
            "B_stderr": B_stderr,
            "use_celsius_offset": use_c,
            "r2_log": r2_log,
            "r2": r2_raw,
            **arrhenius_comparison(x_arr, y_arr, celsius=use_c),
            "residual_std": res_std,
            "primary_param": B,
            "primary_param_formatted": fmt["value_formatted"],
            "u_a_value": B_stderr,
            "u_a_formatted": fmt["uncertainty_formatted"],
            "u_a_sig_figs": fmt["sig_figs"],
            "u_a_unit": u_unit,
            "unit_warnings": u_warns,
            "u_a_basis": "Arrhenius B parameter stderr from ln(y)=a+B/T_K OLS",
            "params": {"B": B, "a": a, "B_stderr": B_stderr, "r2_log": r2_log, "use_celsius_offset": use_c},
        }

    if model_name == "exponential_decay_growth":
        mask = y_arr > 0.0
        if int(np.sum(mask)) < 3:
            return {"model": model_name, "status": "insufficient_data", "valid_n": int(np.sum(mask)), "unit_warnings": []}
        x_v, y_v = x_arr[mask], y_arr[mask]
        fit = stats.linregress(x_v, np.log(y_v))
        b = float(fit.slope)
        a = float(fit.intercept)
        b_stderr = float(fit.stderr)
        r2_log = float(fit.rvalue ** 2)
        y_pred = np.exp(a + b * x_v)
        r2_raw, res_std = _r2_and_res_std(y_v, y_pred, 2)
        u_unit, u_warns = derive_parameter_unit("exponential_decay_growth", x_unit, y_unit)
        fmt = format_value_with_uncertainty(b, b_stderr)
        return {
            "model": "exponential_decay_growth",
            "status": "ok",
            "valid_n": len(y_v),
            "b": b,
            "a": a,
            "b_stderr": b_stderr,
            "r2_log": r2_log,
            "r2": r2_raw,
            "residual_std": res_std,
            "primary_param": b,
            "primary_param_formatted": fmt["value_formatted"],
            "u_a_value": b_stderr,
            "u_a_formatted": fmt["uncertainty_formatted"],
            "u_a_sig_figs": fmt["sig_figs"],
            "u_a_unit": u_unit,
            "unit_warnings": u_warns,
            "u_a_basis": "Log-linear exponential slope stderr from ln(y)=a+bx",
            "params": {"b": b, "a": a, "b_stderr": b_stderr, "r2_log": r2_log},
        }

    if model_name == "power_law":
        mask = (x_arr > 0.0) & (y_arr > 0.0)
        if int(np.sum(mask)) < 3:
            return {"model": model_name, "status": "insufficient_data", "valid_n": int(np.sum(mask)), "unit_warnings": []}
        x_v, y_v = x_arr[mask], y_arr[mask]
        fit = stats.linregress(np.log(x_v), np.log(y_v))
        b = float(fit.slope)
        a = float(fit.intercept)
        b_stderr = float(fit.stderr)
        r2_log = float(fit.rvalue ** 2)
        y_pred = np.exp(a) * (x_v ** b)
        r2_raw, res_std = _r2_and_res_std(y_v, y_pred, 2)
        u_unit, u_warns = derive_parameter_unit("power_law", x_unit, y_unit)
        fmt = format_value_with_uncertainty(b, b_stderr)
        return {
            "model": "power_law",
            "status": "ok",
            "valid_n": len(y_v),
            "b": b,
            "a": a,
            "b_stderr": b_stderr,
            "r2_log": r2_log,
            "r2": r2_raw,
            "residual_std": res_std,
            "primary_param": b,
            "primary_param_formatted": fmt["value_formatted"],
            "u_a_value": b_stderr,
            "u_a_formatted": fmt["uncertainty_formatted"],
            "u_a_sig_figs": fmt["sig_figs"],
            "u_a_unit": u_unit,
            "unit_warnings": u_warns,
            "u_a_basis": "Power-law exponent stderr from ln(y)=a+b*ln(x)",
            "params": {"b": b, "a": a, "b_stderr": b_stderr, "r2_log": r2_log},
        }

    if model_name == "piecewise_spline":
        by_x = {}
        for xv, yv in zip(x_arr.tolist(), y_arr.tolist()):
            by_x.setdefault(round(xv, 9), []).append(yv)
        x_s = np.array(sorted(by_x.keys()), dtype=float)
        y_s = np.array([float(np.mean(by_x[k])) for k in x_s], dtype=float)
        if len(x_s) < 3:
            return {"model": model_name, "status": "insufficient_data", "valid_n": len(x_s), "unit_warnings": []}
        smooth = _smooth_local_knots(x_s, y_s)
        pchip = interpolate.PchipInterpolator(x_s, smooth)
        y_pred = pchip(x_arr)
        residuals = y_arr - y_pred
        r2, res_std = _r2_and_res_std(y_arr, y_pred, 2)
        grid = np.linspace(float(x_s[0]), float(x_s[-1]), 200)
        dy_dx = np.abs(pchip.derivative()(grid))
        min_sens = float(np.min(dy_dx))
        max_sens = float(np.max(dy_dx))
        min_idx = int(np.argmin(y_s))
        max_idx = int(np.argmax(y_s))
        secant_magnitudes = np.abs(np.diff(y_s) / np.diff(x_s))
        mean_sensitivity = float(np.mean(secant_magnitudes))
        secants = np.diff(y_s) / np.diff(x_s)
        sens_unit, sens_warns = derive_parameter_unit("piecewise_spline", x_unit, y_unit, role="sensitivity")
        intervals = np.argsort(secants, kind="stable")
        local_summary = {"unit": sens_unit, "basis": "Signed adjacent observed secants"}
        for name, positions in (
            ("min", intervals[:1]), ("max", intervals[-1:]),
            ("median", intervals[(len(secants) - 1) // 2:len(secants) // 2 + 1]),
        ):
            local_summary[f"{name}_slope"] = float(np.mean(secants[positions]))
            local_summary[f"{name}_intervals"] = [[float(x_s[i]), float(x_s[i + 1])] for i in positions]
        return {
            "model": "piecewise_spline",
            "status": "ok",
            "valid_n": n,
            "knot_count": len(x_s),
            "r2": r2,
            "residual_std": res_std,
            "rmse": float(np.sqrt(np.mean(residuals ** 2))),
            "smoothing_applied": True,
            "smoothing_method": "local_linear_blend",
            "min_abs_sensitivity": min_sens,
            "max_abs_sensitivity": max_sens,
            "sensitivity_unit": sens_unit,
            "min_y_x": float(x_s[min_idx]),
            "max_y_x": float(x_s[max_idx]),
            "x_knots": [float(v) for v in x_s],
            "y_knots": smooth.tolist(),
            "primary_param": mean_sensitivity,
            "primary_param_formatted": format(mean_sensitivity, ".12g"),
            "local_sensitivity_summary": local_summary,
            "u_a_value": None,
            "u_a_formatted": None,
            "u_a_sig_figs": None,
            "u_a_unit": sens_unit,
            "unit_warnings": sens_warns,
            "u_a_basis": "not_applicable_local_slope_variation",
            "params": {
                "knot_count": len(x_s),
                "min_abs_sensitivity": min_sens,
                "max_abs_sensitivity": max_sens,
                "sensitivity_unit": sens_unit,
                "min_y_x": float(x_s[min_idx]),
                "max_y_x": float(x_s[max_idx]),
            },
        }

    # summary_stats
    mean_v = float(np.mean(y_arr))
    std_v = float(np.std(y_arr, ddof=1)) if n >= 2 else 0.0
    sem_v = std_v / math.sqrt(n) if n >= 1 else 0.0
    u_unit, u_warns = derive_parameter_unit("summary_stats", x_unit, y_unit)
    fmt = format_value_with_uncertainty(mean_v, sem_v)
    return {
        "model": "summary_stats",
        "status": "ok",
        "valid_n": n,
        "mean": mean_v,
        "std": std_v,
        "r2": None,
        "residual_std": std_v,
        "primary_param": mean_v,
        "primary_param_formatted": fmt["value_formatted"],
        "u_a_value": sem_v,
        "u_a_formatted": fmt["uncertainty_formatted"],
        "u_a_sig_figs": fmt["sig_figs"],
        "u_a_unit": u_unit,
        "unit_warnings": u_warns,
        "u_a_basis": "Sample SEM s/sqrt(n)",
        "params": {"mean": mean_v, "std": std_v},
    }

def evaluate_curve(fit_info, grid_x):
    m = fit_info.get("model")
    if fit_info.get("status") != "ok":
        return None
    gx = np.asarray(grid_x, dtype=float)
    if m == "thin_lens":
        f = fit_info["primary_param"]
        if np.any(gx <= f):
            raise ValueError("Object distances must remain above the fitted focal length")
        return f*gx/(gx-f)
    if m == "linear":
        return fit_info["intercept"] + fit_info["slope"] * gx
    if m in ("polynomial_deg2", "polynomial_deg3"):
        return np.polyval(fit_info["coeffs"], gx)
    if m == "exponential_arrhenius":
        tk = gx + 273.15 if fit_info.get("use_celsius_offset", True) else gx
        valid = np.where(tk > 0.0, tk, np.nan)
        return np.exp(fit_info["a"] + fit_info["B"] / valid)
    if m == "exponential_decay_growth":
        return np.exp(fit_info["a"] + fit_info["b"] * gx)
    if m == "power_law":
        valid = np.where(gx > 0.0, gx, np.nan)
        return np.exp(fit_info["a"]) * (valid ** fit_info["b"])
    if m == "damped_sinusoid":
        p = fit_info["params"]
        return _damped_curve(gx - fit_info["time_origin"], p["theta_0"], p["A"], p["gamma"], p["omega"], p["phi"])
    if m == "piecewise_spline":
        pchip = interpolate.PchipInterpolator(np.array(fit_info["x_knots"]), np.array(fit_info["y_knots"]))
        return pchip(gx)
    if m == "asymmetric_peak":
        pchip = interpolate.PchipInterpolator(fit_info["x_knots"], fit_info["y_knots"], extrapolate=False)
        return np.maximum(0, pchip(gx))
    if m == "multi_peak_spectrum":
        return _evaluate_multi_peak_spectrum(fit_info, gx)
    if m == "summary_stats":
        return np.full_like(gx, fit_info["mean"], dtype=float)
    return None

_GRUBBS_CAP_FIELDS = ("removal_capped", "removal_cap_limit", "remaining_residual_warning")


def _regression_removal_limit(model, count):
    if count <= 30:
        return 0
    maximum = 1 if model in {"multi_peak_spectrum", "asymmetric_peak"} else 5
    return min(maximum, max(1, count // 100))


def _regression_diagnostic(fit, x, y, labels, *, include_scores=False, unit=""):
    model = fit["model"]
    transformed = model in {"exponential_arrhenius", "exponential_decay_growth", "power_law"}
    check = {
        "applicable": False, "n": len(x), "outliers": [], "G": None, "G_crit": None,
        "grubbs_target": "regression_residuals",
        "sample_size_regime": "large_sample_gt_30" if len(x) > 30 else "small_sample_le_30",
        "critical_value_method": "student_t_quantile",
        "diagnostic_method": "externally_studentized_residual_bonferroni",
        "fit_space": "ln(y)" if transformed else "y",
    }
    if fit["status"] != "ok":
        return check, []
    x, y = np.asarray(x), np.asarray(y)
    mask = np.ones(len(x), dtype=bool)
    if transformed:
        mask = y > 0
        if model == "exponential_arrhenius":
            tk = x + 273.15 if fit["use_celsius_offset"] else x
            mask &= tk > 0
            z = 1 / tk[mask]
        elif model == "power_law":
            mask &= x > 0
            z = np.log(x[mask])
        else:
            z = x[mask]
        observed = np.log(y[mask])
        slope = fit["B"] if model == "exponential_arrhenius" else fit["b"]
        residual = observed - (fit["a"] + slope * z)
    else:
        z = x
        observed = y
        residual = y - evaluate_curve(fit, x)

    n = len(z)
    if model in {"piecewise_spline", "asymmetric_peak"}:
        if model == "piecewise_spline":
            # At observed knots the local-linear blend assigns half the weight to
            # the current knot, and endpoints use the group mean directly.
            _, group, counts = np.unique(np.round(x, 9), return_inverse=True, return_counts=True)
            weights = np.where((group == 0) | (group == len(counts) - 1), 1.0, 0.5)
            leverage = weights / counts[group]
            effective_rank = float(np.sum(leverage))
            check["diagnostic_method"] = "local_smoother_leverage_screen"
        else:
            # Median smoothing is nonlinear. Use the local median's active
            # observation as its diagonal influence, with the blend if active.
            knots, group, counts = np.unique(x, return_inverse=True, return_counts=True)
            levels = np.bincount(group, weights=y) / counts
            med = ndimage.median_filter(levels, size=3, mode="nearest")
            weights = (levels == med).astype(float)
            if fit["smoothing_method"] != "median_3":
                weights[1:-1] *= 0.5
            leverage = weights[group] / counts[group]
            # The peak screen uses a conservative global scale over all observations.
            effective_rank = 1
            check["diagnostic_method"] = "median_smoother_leverage_screen"
    else:
        if model == "damped_sinusoid":
            p = fit["params"]
            t = z - fit["time_origin"]
            envelope = np.exp(-p["gamma"] * t)
            phase = p["omega"] * t + p["phi"]
            cos = envelope * np.cos(phase)
            sin = -p["A"] * envelope * np.sin(phase)
            design = np.column_stack((np.ones(n), cos, -p["A"] * t * cos, t * sin, sin))
        elif model == "multi_peak_spectrum":
            t = z - fit["params"]["baseline_x_origin"]
            columns = [np.ones(n), t]
            for peak in fit["peaks"]:
                offset = z - peak["peak_position"]
                width = peak["fwhm"] / 2
                q = offset / width
                base = 1 / (1 + q ** 2)
                columns.extend((base, peak["peak_height"] * 2 * q * base ** 2 / width,
                                peak["peak_height"] * 2 * q ** 2 * base ** 2 / width))
            design = np.column_stack(columns)
        else:
            degree = {"polynomial_deg2": 2, "polynomial_deg3": 3}.get(model, 1)
            span = np.ptp(z)
            if span == 0:
                return check, []
            design = np.polynomial.polynomial.polyvander((z - np.mean(z)) / span, degree)
        norms = np.linalg.norm(design, axis=0)
        u, singular, _ = np.linalg.svd(design / np.where(norms > 0, norms, 1), full_matrices=False)
        effective_rank = int(np.sum(singular > singular[0] * 1e-12))
        leverage = np.sum(u[:, :effective_rank] ** 2, axis=1)
    dof = n - effective_rank - 1
    check["n"] = n
    if dof <= 0:
        return check, []

    threshold = float(stats.t.isf(0.05 / (2 * n), dof))
    check.update(applicable=True, G_crit=threshold, G=0.0)
    sse = float(residual @ residual)
    complement = np.maximum(1 - leverage, 0)
    eligible = complement > 1e-10
    scaled = np.divide(residual, np.sqrt(complement), out=np.zeros(n), where=eligible)
    if model in {"piecewise_spline", "asymmetric_peak", "multi_peak_spectrum", "damped_sinusoid"}:
        statistic = np.abs(scaled) / math.sqrt(sse / (dof + 1)) if sse else np.zeros(n)
        if check["diagnostic_method"] == "externally_studentized_residual_bonferroni":
            check["diagnostic_method"] = "internally_studentized_jacobian_residual_bonferroni"
    else:
        # Floor the deleted variance at measurement-scale floating-point resolution.
        deleted_sse = np.maximum(sse - scaled ** 2, max(np.finfo(float).tiny, _sampling_precision(observed) ** 2))
        statistic = np.abs(scaled) / np.sqrt(deleted_sse / dof)
    if np.max(np.abs(residual)) <= _sampling_precision(observed):
        statistic = np.zeros(n)
    if include_scores:
        check["standardized_scores"] = (x[mask][eligible], np.copysign(statistic, residual)[eligible])
    positions = np.flatnonzero(mask)
    ranked = sorted(np.flatnonzero(statistic > threshold), key=lambda j: (-statistic[j], int(positions[j])))
    check["G"] = float(np.max(statistic))
    if ranked:
        predicted = evaluate_curve(fit, x[mask])
        for j in ranked:
            i = positions[j]
            check["outliers"].append({
                "label": labels[i], "observed_value": float(y[i]), "predicted_value": float(predicted[j]),
                "residual": float(y[i] - predicted[j]), "unit": unit or "dimensionless",
                **({"fit_space_residual": float(residual[j]), "fit_space": "ln(y)"} if transformed else {}),
                "G": float(statistic[j]), "G_crit": threshold, "leverage": float(leverage[j]),
                "studentized_residual": float(math.copysign(statistic[j], residual[j])),
                "group_label": "all_points", "n": n,
            })
    return check, [int(positions[j]) for j in ranked]


def _grubbs_selection(indices, labels, sample, *, refit, removal_limit=None, remaining_warning=None, can_remove=None, unit=""):
    # Return kept row indices, first/last statistics, and the fitted result from the last pass.
    kept = list(indices)
    exclusions = []
    first_test = None
    protected_peak = False
    while True:
        values, fit = sample(kept)
        finite = [(i, value) for i, value in zip(kept, values) if math.isfinite(value)]
        tested, values = zip(*finite) if finite else ([], [])
        test = grubbs_test_1d(values, labels=[labels[i] for i in tested], unit=unit)
        if first_test is None:
            first_test = test
        if not test["outliers"]:
            break
        if not refit:
            return kept, test, fit
        if removal_limit is not None and len(exclusions) >= removal_limit:
            break
        # Use the observation index rather than dropping every row sharing a record ID.
        outlier = test["outliers"][0]
        position = int(np.argmax(np.abs(np.asarray(values) - np.mean(values))))
        if can_remove is not None and not can_remove(kept, tested[position]):
            protected_peak = True
            break
        kept.remove(tested[position])
        exclusions.append({
            **outlier, "n": test["n"], "excluded": True, "reason": "V3-CL-02: G > G_crit",
        })

    if exclusions:
        first_test = {
            **first_test, "outliers": exclusions, "final_test": test,
            "note": "V3-CL-02: excluded significant outliers and retested retained observations",
        }
    if removal_limit is not None and refit:
        capped = bool(test["outliers"]) and len(exclusions) >= removal_limit
        warning = remaining_warning if capped else None
        if protected_peak:
            warning = "A significant residual remains at a locally supported peak. Retained to preserve the measured peak shape."
            if not exclusions:
                first_test["outliers"] = [{**outlier, "excluded": False} for outlier in first_test["outliers"]]
        first_test.update(removal_capped=capped, removal_cap_limit=removal_limit, remaining_residual_warning=warning)
    return kept, first_test, fit


def _isolated_peak_deviation(xs, ys, indices, index):
    ordered = sorted(indices, key=xs.__getitem__)
    center = ordered.index(index)
    if not 2 <= center < len(ordered) - 2:
        return True
    far_left, left, current, right, far_right = [ys[i] for i in ordered[center - 2:center + 3]]
    neighbor_steps = max(abs(left - far_left), abs(far_right - right))
    return abs(current - np.median([left, current, right])) > 4 * neighbor_steps


def _grubbs_retained_records(channel, check):
    reason = check.get("remaining_residual_warning")
    if not reason:
        return []
    return [{**record, "channel_name": channel}
            for record in check.get("retained_diagnostics", check["outliers"]) if not record.get("excluded")]


def _channel_fit_with_grubbs(xs, ys, labels, model, x_unit, y_unit, grouping, x_col, *, refit):
    all_indices = list(range(len(xs)))

    def fit_on(indices):
        fit = fit_channel_model([xs[i] for i in indices], [ys[i] for i in indices], model, x_unit, y_unit)
        if fit["status"] != "ok" and (len(indices) < len(xs) or model in {
            "damped_sinusoid", "asymmetric_peak", "multi_peak_spectrum", "polynomial_deg2", "polynomial_deg3",
        }):
            raise ValueError(f"{model.upper()}_FIT_FAILED: {fit['status']}")
        return fit

    def levels(indices):
        return [ys[i] for i in indices], None

    if model != "summary_stats":
        kept = all_indices.copy()
        fit = fit_on(kept)
        initial, positions = _regression_diagnostic(fit, xs, ys, labels, unit=y_unit)
        limit = _regression_removal_limit(model, initial["n"])
        if model == "piecewise_spline" or not refit:
            limit = 0
        ordered = {i: rank for rank, i in enumerate(sorted(all_indices, key=xs.__getitem__))}
        removed_ranks = set()
        exclusions, retained, sensitivity = [], [], []
        # Candidate selection uses a single Bonferroni family on the original fit.
        retained_indices = set()
        for record, i in zip(initial["outliers"], positions):
            rank = ordered[i]
            protected = model == "asymmetric_peak" and not _isolated_peak_deviation(xs, ys, kept, i)
            reason = None
            if protected:
                reason = "Locally supported peak retained to preserve the measured peak shape."
            elif {rank - 1, rank + 1} & removed_ranks:
                reason = "Retained to prevent adjacent exclusions along the independent variable."
            elif len(exclusions) >= limit:
                reason = "Retained for review under the channel removal limit."
            if reason is None:
                trial = [j for j in kept if j != i]
                try:
                    trial_fit = fit_on(trial)
                except ValueError:
                    reason = "Retained because exclusion would make the fit invalid."
                else:
                    kept, fit = trial, trial_fit
                    exclusions.append({**record, "excluded": True,
                                       "reason": "V3-CL-02: Exceeded the Bonferroni fit-space residual threshold."})
                    removed_ranks.add(rank)
            if reason is not None:
                retained_indices.add(i)
                retained.append({**record, "excluded": False, "reason": reason})
                if initial["n"] <= 30:
                    try:
                        alternate = fit_on([j for j in all_indices if j != i])
                    except ValueError:
                        alternate = {}
                    sensitivity.append({
                        "record_id": labels[i], "x_value": xs[i], "unit": record["unit"],
                        "primary_param_unit": fit.get("u_a_unit"),
                        **{key: record[key] for key in ("observed_value", "predicted_value", "residual",
                                                       "fit_space_residual", "fit_space") if key in record},
                        "with_point": {"primary_param": fit.get("primary_param"), "u_a": fit.get("u_a_value")},
                        "without_point": {"primary_param": alternate.get("primary_param"), "u_a": alternate.get("u_a_value")},
                        "uncertainty_basis": fit_uncertainty_basis(fit),
                    })
        if exclusions:
            final, final_positions = _regression_diagnostic(
                fit, [xs[i] for i in kept], [ys[i] for i in kept], [labels[i] for i in kept], unit=y_unit,
            )
            initial["final_test"] = final
            if len(exclusions) >= limit:
                retained.extend(
                    {**record, "excluded": False, "reason": "Retained after reaching the channel removal limit."}
                    for record, i in zip(final["outliers"], final_positions) if kept[i] not in retained_indices
                )
        warning = None
        if retained:
            warning = ("Significant residuals remain; possible unresolved secondary peaks or peak broadening (e.g. Voigt wings)."
                       if model == "multi_peak_spectrum" else retained[0]["reason"])
        initial.update(outliers=exclusions or retained, retained_diagnostics=retained, removal_cap_limit=limit,
                       removal_capped=bool(retained) and len(exclusions) >= limit,
                       remaining_residual_warning=warning, sensitivity_comparison=sensitivity)
        return kept, initial, fit

    if grouping != "per_channel":
        groups = {}
        for i, x in enumerate(xs):
            groups.setdefault(round(x, 9), []).append(i)
        kept, checks, outliers = [], [], []
        for gx, indices in sorted(groups.items()):
            group_kept, check, _ = _grubbs_selection(indices, labels, levels, refit=refit, unit=y_unit)
            label = f"{x_col}={gx}"
            kept.extend(group_kept)
            checks.append({"group_label": label, **check})
            outliers.extend({"group_label": label, **o} for o in check["outliers"])
        largest = max((c for c in checks if c["G"] is not None), key=lambda c: c["G"], default={})
        check = {
            "grubbs_target": "repeat_group_values", "sample_size_regime": "per_repeat_group",
            "applicable": any(c["applicable"] for c in checks), "n": len(xs),
            "G": largest.get("G"), "G_crit": largest.get("G_crit"),
            "outliers": outliers, "group_checks": checks, "note": "Two-sided Grubbs within each repeat group",
        }
        kept.sort()
        return kept, check, fit_on(kept)

    kept, check, _ = _grubbs_selection(all_indices, labels, levels, refit=refit, unit=y_unit)
    check["grubbs_target"] = "repeat_group_values"
    return kept, check, fit_on(kept)


def rtd_alpha_fields(plan, channel, fit, xs):
    if not (
        fit["model"] == "linear" and fit["status"] == "ok"
        and (plan["experiment_type"] == "metal_resistance" and plan.get("builtin_fast_path")
             or plan["experiment_type"] == "multi_sensor_thermometry"
             and re.search(r"(?:^|[\W_])(?:rtd|pt1000?)(?=$|[\W_])", channel, re.IGNORECASE))
    ):
        return {}
    if warning := plan.get("rtd_alpha_axis_warning"):
        return {"derived_alpha_warning": warning}
    derived, warning = derive_rtd_alpha(fit, xs, plan.get("x_unit_literal"))
    if warning:
        return {"derived_alpha_warning": warning}
    formatted = format_value_with_uncertainty(derived["value_raw"], derived["u_a_raw"], preserve_zero=True)
    return {"derived_alpha": {**derived, "formatted": formatted["formatted_pair"],
                              "u_a_basis": "regression_standard_error", "u_b": None,
                              "u_b_status": "not_evaluated",
                              **combined_uncertainty_fields(derived["u_a_raw"], None, format_value_with_uncertainty,
                                                            derived["value_raw"])}}


def channel_alphas(channels):
    return {ch["channel_name"]: ch["derived_alpha"] for ch in channels if "derived_alpha" in ch}


def channel_model_comparison(xs, ys, primary, comparison, x_unit, y_unit):
    fits = [fit for fit in (primary, comparison) if fit and fit["status"] == "ok"]
    if not fits:
        return {"comparison_metric": "same_scale_loocv_rmse", "model_comparison": {}, "comparison_n": 0}
    pairs = [(x, y) for x, y in zip(xs, ys) if all(
        (y > 0 or fit["model"] not in {"exponential_arrhenius", "exponential_decay_growth", "power_law"})
        and (x > 0 or fit["model"] != "power_law")
        and (fit["model"] != "exponential_arrhenius" or x + (273.15 if fit["use_celsius_offset"] else 0) > 0)
        for fit in fits
    )]
    x, y = map(list, zip(*pairs)) if pairs else ([], [])
    metrics = {}
    for fit in fits:
        model = fit["model"]
        matched_fit = fit if len(x) == len(xs) else fit_channel_model(x, y, model, x_unit, y_unit)
        fit_r2 = matched_fit.get("r2_log", matched_fit.get("r2"))
        predicted = evaluate_curve(matched_fit, x)
        raw_r2 = response_r2(y, list(map(float, predicted))) if predicted is not None and len(y) else None
        press = None
        if model in {"linear", "polynomial_deg2", "polynomial_deg3", "exponential_decay_growth", "power_law"}:
            log = model in {"exponential_decay_growth", "power_law"}
            predictor = [math.log(v) for v in x] if model == "power_law" else x
            press = polynomial_press(predictor, y, {"polynomial_deg2": 2, "polynomial_deg3": 3}.get(model, 1),
                                     log_response=log)[0]
        elif model == "exponential_arrhenius":
            press = matched_fit.get("constant_b_same_scale_loocv_rmse")
        metrics[model] = {
            "fit_space_r2": fit_r2, "raw_scale_r2": raw_r2, "same_scale_loocv_rmse": press,
        }
    if "exponential_arrhenius" in metrics:
        arrhenius = next(fit for fit in fits if fit["model"] == "exponential_arrhenius")
        if quadratic := arrhenius.get("model_comparison", {}).get("quadratic_inv_t"):
            metrics["quadratic_inv_t"] = quadratic
    return {"comparison_metric": "same_scale_loocv_rmse", "comparison_n": len(x), "model_comparison": metrics}


def outlier_method_fields(check):
    if check.get("diagnostic_method") == "coordinate_residuals":
        return {"outlier_method": "coordinate_residuals", "outlier_method_label": "Coordinate residuals (no deletion)"}
    implementation = check.get("diagnostic_method", "two_sided_grubbs")
    method = ("local_smoothing_screen" if implementation in {
        "local_smoother_leverage_screen", "median_smoother_leverage_screen",
    } else implementation) if check.get("applicable") else "not_applicable"
    labels = {
        "externally_studentized_residual_bonferroni": "Externally studentized residuals with Bonferroni correction",
        "internally_studentized_jacobian_residual_bonferroni": "Jacobian-based internally studentized residual screen",
        "local_smoothing_screen": "Local smoothing deviation screen",
        "two_sided_grubbs": "Two-sided Grubbs",
        "not_applicable": "N/A (insufficient data for outlier diagnosis)",
    }
    return {"outlier_method": method, "outlier_method_label": labels[method]}


def cross_channel_linear_ranking(channels, input_unit, identity_map=None, x_column=None):
    linear = [ch for ch in channels if ch["primary_model"] == "linear"]
    if identity_map is not None:
        checks, groups = comparable_linear_groups(
            linear, x_column, input_unit, identity_map.get("linear_comparability", {}),
        ) if linear else ({}, [])
        global_ranking = bool(groups and all(checks.values()) and groups[0]["ranked_channels"]
                              and len(groups[0]["ranked_channels"]) == len(linear))
        return {
            "ranking_metric": "input_referred_loocv_rmse",
            "output_units_homogeneous": output_units_homogeneous(linear),
            "input_unit": input_unit, "ranking_mode": "global_ranking" if global_ranking else "grouped_rankings",
            "comparability_preconditions": checks, "groups": groups,
            "ranked_channels": groups[0]["ranked_channels"] if global_ranking else [],
        }
    # Use pre-screening coverage to detect missing inputs independently of fit exclusions.
    coverage = set().union(*(ch["observed_x"] for ch in linear))
    complete = [ch for ch in linear if ch["observed_x"] == coverage and ch["linear_baseline"]]
    common = set.intersection(*(set(ch["px"]) for ch in complete)) if len(complete) >= 2 else set()
    ranked, excluded = [], []
    for ch in channels:
        name, unit = ch["channel_name"], ch["y_unit_literal"]
        if ch["primary_model"] != "linear":
            reason = "primary_model_is_not_linear"
        elif ch["observed_x"] != coverage:
            reason = "incomplete_input_coverage"
        elif not ch["linear_baseline"]:
            reason = "invalid_linear_fit"
        else:
            pairs = [(x, y) for x, y in zip(ch["px"], ch["py"]) if x in common]
            xs, ys = zip(*pairs) if pairs else ([], [])
            metric = input_referred_loocv_fields(xs, ys, input_unit)
            rmse = metric["input_referred_loocv_rmse"]
            if rmse is not None:
                ranked.append({
                    "channel": name, "output_unit": unit, "common_domain_input_referred_loocv_rmse": rmse,
                    "own_domain_input_referred_loocv_rmse": ch["input_referred_loocv_rmse"],
                    "linear_r2": ch["linear_baseline"]["r2"],
                })
                continue
            reason = metric["input_referred_loocv_warning"]
        excluded.append({"channel": name, "output_unit": unit, "reason": reason,
                         "observed_input_count": len(ch["observed_x"])})
    return {
        "ranking_metric": "input_referred_loocv_rmse",
        "output_units_homogeneous": output_units_homogeneous(linear),
        "input_unit": input_unit,
        "common_domain_count": len(common),
        "common_domain_range": [min(common), max(common)] if common else None,
        "excluded_incomplete_channels": excluded,
        "ranked_channels": sorted(ranked, key=lambda ch: (ch["common_domain_input_referred_loocv_rmse"], ch["channel"])),
    }


def compute_u_a_entries_and_channels(rows, plan, rule_version, prescriptions=None, identity_map=None):
    x_col = plan["x_column"]
    x_unit = _clean_unit(plan.get("x_unit_literal", ""))
    grouping = plan.get("uncertainty_grouping", "per_channel")
    channel_results = []
    u_a_entries = []

    for spec in plan["channel_plans"]:
        ch = spec["channel_name"]
        entity = identity_map["entity_mapping"][ch] if identity_map is not None else None
        y_unit = _clean_unit(spec.get("y_unit_literal", ""))
        px, py, p_labels = [], [], []
        miss_cnt = 0
        for row_idx, r in enumerate(rows):
            rec_lbl = str(r.get("record_id") or "").strip() or f"row_{row_idx + 1}"
            xv = _parse_num_strict(r.get(x_col), x_col, row_idx)
            yv = _parse_num_strict(r.get(ch), ch, row_idx)
            if xv is None or yv is None:
                miss_cnt += 1
            else:
                px.append(xv)
                py.append(yv)
                p_labels.append(rec_lbl)

        model = spec["primary_model"]
        observed_n = len(px)
        observed_x = set(px)
        if model == "thin_lens":
            kept = list(range(observed_n))
            primary_fit, grubbs_check = fit_coordinate_model(rows, p_labels, format_value_with_uncertainty)
        else:
            kept, grubbs_check, primary_fit = _channel_fit_with_grubbs(
                px, py, p_labels, model, x_unit, y_unit, grouping, x_col, refit=rule_version == "3.0",
            )
        if entity is not None and primary_fit.get("peaks"):
            references = identity_map.get("reference_peaks", {}).get(entity, [])
            tolerance = identity_map.get("peak_position_tolerance", 0.0)
            primary_fit["peaks"] = match_spectral_peaks(entity, primary_fit["peaks"], references, tolerance)
        grubbs_check["outliers"] = [{"channel_name": ch, **o} for o in grubbs_check["outliers"]]
        if model in {"asymmetric_peak", "multi_peak_spectrum"}:
            residuals = np.asarray(py) - evaluate_curve(primary_fit, px)
            primary_fit["residuals"] = [float(r) if math.isfinite(r) else None for r in residuals]
            primary_fit["residual_record_ids"] = p_labels
        kept_set = set(kept)
        excluded = [(x, y) for i, (x, y) in enumerate(zip(px, py)) if i not in kept_set]
        px, py = [px[i] for i in kept], [py[i] for i in kept]
        comp_model = spec.get("comparison_model")
        comp_fit = fit_channel_model(px, py, comp_model, x_unit, y_unit) if comp_model else None
        lin_fit = None if model == "thin_lens" else primary_fit if model == "linear" else (
            comp_fit if comp_model == "linear" else fit_channel_model(px, py, "linear", x_unit, y_unit)
        )

        for fit in (primary_fit, comp_fit):
            if fit and fit.get("smoothing_applied"):
                fit["local_error_summary"] = local_prediction_errors(
                    px, py, evaluate_curve(fit, px), [p_labels[i] for i in kept], y_unit,
                )
        comparison = channel_model_comparison(px, py, primary_fit, comp_fit, x_unit, y_unit)
        method = outlier_method_fields(grubbs_check)
        deviation = outlier_clause_deviations(prescriptions or {}, method["outlier_method"], grubbs_check.get("fit_space"))
        rep_u_unit, _ = derive_parameter_unit("repeat_group_sample_sem", x_unit, y_unit)

        if grouping == "per_channel":
            fallback_unit, _ = derive_parameter_unit(spec["primary_model"], x_unit, y_unit)
            u_a_entries.append({
                "channel_name": ch,
                "group_label": "all_points",
                "x_value": None,
                "primary_model": spec["primary_model"],
                "valid_n": primary_fit.get("valid_n", len(px)),
                "u_a_value": primary_fit.get("u_a_value"),
                "u_a_formatted": primary_fit.get("u_a_formatted"),
                "u_a_sig_figs": primary_fit.get("u_a_sig_figs"),
                "u_a_unit": primary_fit.get("u_a_unit") or fallback_unit,
                "u_a_basis": primary_fit.get("u_a_basis", spec["u_a_method"]),
                "status": primary_fit.get("status", "ok"),
            })
        else:
            groups = {}
            for xv, yv in zip(px, py):
                groups.setdefault(round(xv, 9), []).append(yv)
            for gx in sorted(groups.keys()):
                ys_g = np.asarray(groups[gx], dtype=float)
                ng = len(ys_g)
                mean_g = float(np.mean(ys_g))
                if ng >= 2:
                    std_g = float(np.std(ys_g, ddof=1))
                    ua_g = std_g / math.sqrt(ng)
                    g_fmt = format_value_with_uncertainty(mean_g, ua_g)
                    mean_g_fmt = g_fmt["value_formatted"]
                    ua_g_fmt = g_fmt["uncertainty_formatted"]
                    ua_g_sf = g_fmt["sig_figs"]
                    st_g = "ok"
                else:
                    std_g = None
                    ua_g = None
                    mean_g_fmt = None
                    ua_g_fmt = None
                    ua_g_sf = None
                    st_g = "insufficient_repeats"
                u_a_entries.append({
                    "channel_name": ch,
                    "group_label": f"{x_col}={gx}",
                    "x_value": gx,
                    "primary_model": spec["primary_model"],
                    "valid_n": ng,
                    "group_mean": mean_g,
                    "group_mean_formatted": mean_g_fmt,
                    "group_std": std_g,
                    "u_a_value": ua_g,
                    "u_a_formatted": ua_g_fmt,
                    "u_a_sig_figs": ua_g_sf,
                    "u_a_unit": rep_u_unit,
                    "u_a_basis": f"Repeat-group SEM s_g/sqrt(n_g) at {x_col}={gx} (n_g={ng})",
                    "status": st_g,
                })

        channel_results.append({
            "channel_name": ch,
            **({"entity_key": entity} if entity is not None else {}),
            "y_unit_literal": y_unit,
            "valid_n": observed_n,
            "fit_n": len(px),
            "missing_count": miss_cnt,
            "primary_model": spec["primary_model"],
            "comparison_model": spec.get("comparison_model"),
            "primary_fit": primary_fit,
            "comparison_fit": comp_fit,
            "grubbs_check": grubbs_check,
            **method,
            "clause_deviation": deviation,
            **comparison,
            **(input_referred_loocv_fields(px, py, x_unit) if model == "linear" else {}),
            **{key: primary_fit[key] for key in (
                "inv_t_curvature", "model_approximation_status", "model_approximation_warning",
                "constant_b_same_scale_loocv_rmse", "quadratic_inv_t_same_scale_loocv_rmse",
                "inv_t_quadratic_loocv_gain_ratio",
            ) if key in primary_fit},
            **{key: primary_fit[key] for key in ("smoothing_applied", "smoothing_method", "local_error_summary")
               if key in primary_fit},
            "linear_baseline": {
                "slope": lin_fit.get("slope"),
                "intercept": lin_fit.get("intercept"),
                "r2": lin_fit.get("r2"),
                "slope_stderr": lin_fit.get("slope_stderr"),
                "linear_loocv_rmse": polynomial_press(px, py, 1)[0],
            } if lin_fit and lin_fit.get("status") == "ok" else None,
            "px": px,
            "py": py,
            "observed_x": observed_x,
            "excluded_points": excluded,
            "fit_x_range": [min(px), max(px)] if px else None,
            "fit_record_ids": [p_labels[i] for i in kept],
            **rtd_alpha_fields(plan, ch, primary_fit, px),
            "retained_suspect_outliers": _grubbs_retained_records(ch, grubbs_check),
            "sensitivity_comparison": grubbs_check.get("sensitivity_comparison", []),
        })

    return channel_results, u_a_entries


def fit_uncertainty_basis(fit):
    model = fit["model"]
    if model == "piecewise_spline":
        return "not_applicable_local_slope_variation"
    if model in {"summary_stats", "asymmetric_peak"}:
        return "type_a_only"
    return "regression_standard_error"


def primary_quantity(fit):
    return {
        "thin_lens": "focal_length",
        "linear": "slope", "polynomial_deg2": "quadratic_coefficient", "polynomial_deg3": "cubic_coefficient",
        "exponential_arrhenius": "Arrhenius_B", "exponential_decay_growth": "exponential_rate",
        "power_law": "power_law_exponent", "piecewise_spline": "mean_absolute_secant_sensitivity",
        "summary_stats": "sample_mean", "asymmetric_peak": "peak_height", "damped_sinusoid": "period",
        "multi_peak_spectrum": "dominant_peak_position",
    }[fit["model"]]


def prepare_thermometry_rows(rows, plan):
    x_col = plan["x_column"]
    declared = {str(row.get("temp_unit") or "").strip() for row in rows
                if _parse_num(row.get(x_col)) is not None}
    if not declared - {""}:
        return rows, plan
    scales = {temperature_scale(unit) for unit in declared if unit}
    if None in scales or (len(scales) > 1 and "" in declared):
        return rows, {**plan, "rtd_alpha_axis_warning": "RTD alpha requires unambiguous Celsius or Kelvin readings."}
    if len(scales) == 1:
        scale, = scales
        if scale != temperature_scale(plan.get("x_unit_literal")):
            plan = {**plan, "x_unit_literal": "℃" if scale == "C" else "K"}
        return rows, plan
    converted = []
    for i, row in enumerate(rows):
        if temperature_scale(row.get("temp_unit")) == "K":
            value = _parse_num_strict(row.get(x_col), x_col, i)
            row = {**row, x_col: value - 273.15 if value is not None else None, "temp_unit": "C"}
        converted.append(row)
    return converted, {**plan, "x_unit_literal": "℃"}


def prepare_calibration_rows(rows, plan, policy):
    if plan["experiment_type"] == "multi_sensor_thermometry":
        rows, plan = prepare_thermometry_rows(rows, plan)
        return rows, plan, []
    if not plan.get("builtin_fast_path"):
        return rows, plan, []
    pendulum = plan["experiment_type"] == "pendulum_g"
    plan = {**plan, "x_unit_literal": "m" if pendulum else "℃"}
    spec = {**plan["channel_plans"][0], "y_unit_literal": "s^2" if pendulum else "Ω"}
    plan["channel_plans"] = [spec]
    x_col, y_col = plan["x_column"], spec["channel_name"]
    clean, missing = [], []
    for i, row in enumerate(rows):
        required = ("device_id", "timer_id") if pendulum else ("device_id",)
        if policy == "strict_ledger" and any(not str(row.get(key) or "").strip() for key in required):
            missing.append(row.get("record_id") or f"row_{i + 1}")
            continue
        if pendulum:
            x = _parse_num_strict(row.get("length"), "length", i)
            time = _parse_num_strict(row.get("total_time_s"), "total_time_s", i)
            cycles = _parse_num_strict(row.get("cycles_n"), "cycles_n", i)
            if x is not None:
                x *= convert_unit_scale(1, row.get("length_unit"), "m")[1]
            y = (time / cycles) ** 2 if time is not None and cycles else None
        else:
            x = _parse_num_strict(row.get("temperature"), "temperature", i)
            if x is not None and str(row.get("temp_unit")).strip().upper() == "K":
                x -= 273.15
            y = _parse_num_strict(row.get("resistance_ohm"), "resistance_ohm", i)
        clean.append({**row, x_col: x, y_col: y})
    return clean, plan, sorted(missing)


def calibration_summary(plan, row_data, channel, instruments):
    if not plan.get("builtin_fast_path"):
        return None
    fit = channel["primary_fit"]
    if fit.get("status") != "ok":
        return None
    slope = fit["slope"]
    pendulum = plan["experiment_type"] == "pendulum_g"
    if pendulum:
        if slope == 0:
            raise ValueError("Calibration denominator is zero")
        value = 4 * math.pi ** 2 / slope
        quantity, symbol, unit, formula = "gravitational_acceleration", "g", "m/s^2", "4*pi^2 / slope"
        u_a = abs(value / slope) * fit["slope_stderr"]
    else:
        derived = channel.get("derived_alpha")
        if derived is None:
            return None
        quantity, symbol, unit, formula = "resistance_temperature_coefficient", "alpha", derived["unit"], "slope / R0"
        value, u_a = derived["value_raw"], derived["u_a_raw"]
    fmt = format_value_with_uncertainty(value, u_a, preserve_zero=True)
    derived_fit = {
        **fit, "primary_param": value, "primary_param_formatted": fmt["value_formatted"], "u_a_value": u_a,
    }

    fitted_row = next((row for row in row_data if row.get("record_id") in channel["fit_record_ids"]), {})
    instrument = instruments.get(str(fitted_row.get("device_id", "")), {})
    timer = instruments.get(str(fitted_row.get("timer_id", "")), {})
    delta, delta_t = instrument.get("delta_instr"), timer.get("delta_instr")
    u_b = None
    if pendulum and delta is not None and delta_t is not None:
        length_error = float(delta) / math.sqrt(3)
        time_error = float(delta_t) / (math.sqrt(3) * float(fitted_row["cycles_n"]))
        mean_time = float(np.mean(np.sqrt(channel["py"])))
        u_b = abs(value) * math.hypot(length_error / np.mean(channel["px"]), 2 * time_error / mean_time)
    elif not pendulum and delta is not None and np.mean(channel["py"]) != 0:
        u_b = abs(value) * abs(float(delta) / (math.sqrt(3) * np.mean(channel["py"])))
    external = {"u_b_value": u_b, "u_b_basis": "Instrument ledger maximum permissible error, uniform distribution"}
    summary = primary_uncertainty(derived_fit, external)
    summary["primary_quantity"] = quantity
    summary["derived_primary"] = {"symbol": symbol, "quantity": quantity, "unit": unit, "basis": formula,
                                  "value": value, "u_a": u_a}
    return unit, summary


def primary_uncertainty(fit, external=None):
    primary = fit.get("primary_param")
    u_a = fit.get("u_a_value")
    u_b = external.get("u_b_value") if external and external.get("u_b_status") != "not_evaluated" else None
    if u_b is not None and (not math.isfinite(u_b) or u_b < 0):
        raise ValueError("Invalid instrument standard uncertainty")
    def formatter(value, error):
        return format_value_with_uncertainty(value, error, preserve_zero=True)
    combined = combined_uncertainty_fields(u_a, u_b, formatter, primary)
    ua = formatter(primary, u_a) if u_a is not None else {}
    value = fit.get("primary_param_formatted")
    fmt = (formatter(primary, combined["u_c"]) if combined["u_c"] is not None else ua
           or {"value_rounded": float(value) if value is not None else None, "value_formatted": value})
    ua_fmt = ua.get("uncertainty_formatted")
    return {
        "primary_quantity": primary_quantity(fit), "primary_value_raw": primary,
        "primary_value_rounded": fmt["value_rounded"], "primary_value_formatted": fmt["value_formatted"],
        "u_a": u_a, "u_a_value": u_a, "u_a_raw": u_a, "u_a_formatted": ua_fmt,
        "u_a_basis": fit_uncertainty_basis(fit),
        "u_b": u_b, "u_b_status": "evaluated" if u_b is not None else "not_evaluated",
        "u_b_formatted": format_value_with_uncertainty(primary, u_b, preserve_zero=True)["uncertainty_formatted"]
        if u_b is not None and primary is not None else None,
        "u_b_basis": external["u_b_basis"] if u_b is not None else "not evaluated (missing instrument ledger)",
        "uncertainty_basis": "type_a_and_type_b" if combined["u_c"] is not None else fit_uncertainty_basis(fit),
        "formatted_pair": fmt.get("formatted_pair"),
        **combined,
    }


def residual_plot_metadata(channel):
    title = "Raw Residuals (y - y_hat)"
    unit = channel["y_unit_literal"] or "dimensionless"
    return {"kind": "raw", "title": title, "ylabel": f"{title} [{unit}]", "unit": unit}

"""

_BUNDLE_RUNTIME = r"""
def _pick_col(headers, aliases):
    for h in headers:
        if h.strip().lower() in aliases:
            return h
    return None

def load_bundle_external_ledger(in_dir, bundle):
    by_id = {}
    by_target = {}
    for tbl in (bundle.get("tables") or []):
        if tbl.get("role") != "instrument_ledger":
            continue
        fname = tbl.get("staged_filename") or Path(tbl["source_path"]).name
        fpath = in_dir / fname
        if not fpath.exists():
            continue
        rows = _read_rows_with_delim(fpath, delimiter_hint=tbl.get("detected_delimiter"))
        headers = tbl.get("headers") or (list(rows[0].keys()) if rows else [])
        inst_col = _pick_col(headers, {"instrument_id", "device_id", "meter_id", "tool_id", "仪器编号", "设备编号"})
        delta_col = _pick_col(headers, {"delta_inst", "delta_instr", "max_error", "tolerance", "uncertainty_b", "accuracy", "mpe", "允许误差", "仪器误差", "示值误差"})
        du_col = _pick_col(headers, {"delta_unit", "unit", "units", "单位"})
        dist_col = _pick_col(headers, {"distribution"})
        k_col = _pick_col(headers, {"k_factor"})
        target_col = _pick_col(headers, {"applies_to", "target_column", "target_param", "parameter", "param", "column_name"})
        name_col = _pick_col(headers, {"instrument_name", "name_cn", "name"})
        if not delta_col:
            continue
        for ridx, r in enumerate(rows):
            d_val = _parse_num_strict(r.get(delta_col), delta_col, ridx)
            if d_val is None:
                continue
            inst_id = str(r.get(inst_col, "")).strip() if inst_col else ""
            d_unit = _clean_unit(r.get(du_col, "")) if du_col else ""
            dist = str(r.get(dist_col, "uniform")).strip() if dist_col else "uniform"
            k_val = _parse_num(r.get(k_col)) if k_col else None
            inst_name = str(r.get(name_col, "")).strip() if name_col else ""
            entry = {
                "instrument_id": inst_id,
                "instrument_name": inst_name,
                "delta_inst": float(d_val),
                "delta_unit": d_unit,
                "distribution": dist or "uniform",
                "k_factor": k_val,
                "source_table": tbl.get("table_id") or fname,
            }
            if inst_id:
                by_id[inst_id] = entry
            if target_col:
                raw_tgts = str(r.get(target_col, "")).strip()
                for t in re.split(r"[,;/|\s]+", raw_tgts):
                    ts = t.strip()
                    if ts:
                        by_target[ts] = entry
                        by_target[ts.lower()] = entry
    return {"by_id": by_id, "by_target": by_target}

def _resolve_ledger_for_item(ledger_idx, target_name, param_unit, instrument_id="", inline_delta=None, inline_delta_unit="", inline_dist="uniform", inline_k=None, hysteresis_pairs=None):
    by_id = ledger_idx.get("by_id") or {}
    by_target = ledger_idx.get("by_target") or {}
    table_entry = None
    if instrument_id and instrument_id in by_id:
        table_entry = by_id[instrument_id]
    elif target_name in by_target:
        table_entry = by_target[target_name]
    elif target_name.lower() in by_target:
        table_entry = by_target[target_name.lower()]
    elif hysteresis_pairs:
        for hp in hysteresis_pairs:
            if target_name in (hp.get("mean_col"), hp.get("load_col"), hp.get("unload_col")):
                for cand in (hp.get("mean_col"), hp.get("load_col"), hp.get("unload_col")):
                    if cand in by_target:
                        table_entry = by_target[cand]
                        break
                    if cand and cand.lower() in by_target:
                        table_entry = by_target[cand.lower()]
                        break
                if table_entry:
                    break

    if inline_delta is not None:
        eff_delta = float(inline_delta)
        eff_dist = inline_dist or (table_entry.get("distribution") if table_entry else "uniform")
        eff_k = inline_k if inline_k is not None else (table_entry.get("k_factor") if table_entry else None)
        eff_source = "inline_column"
        if inline_delta_unit:
            eff_d_unit = _clean_unit(inline_delta_unit)
        elif table_entry and table_entry.get("delta_unit") and abs(float(table_entry["delta_inst"]) - eff_delta) <= 1e-12:
            eff_d_unit = _clean_unit(table_entry["delta_unit"])
            eff_source = f"inline+{table_entry['source_table']}"
        else:
            eff_d_unit = _clean_unit(param_unit)
        return {
            "instrument_id": instrument_id or (table_entry.get("instrument_id") if table_entry else ""),
            "delta_inst": eff_delta,
            "delta_unit": eff_d_unit,
            "distribution": eff_dist or "uniform",
            "k_factor": eff_k,
            "ledger_source": eff_source,
        }

    if table_entry:
        return {
            "instrument_id": instrument_id or table_entry.get("instrument_id", ""),
            "delta_inst": float(table_entry["delta_inst"]),
            "delta_unit": _clean_unit(table_entry.get("delta_unit", "")) or _clean_unit(param_unit),
            "distribution": table_entry.get("distribution", "uniform"),
            "k_factor": table_entry.get("k_factor"),
            "ledger_source": str(table_entry.get("source_table") or "instrument_ledger"),
        }
    return None

def compute_bundle_nodes(in_dir, bundle, plan, channel_results_full, rule_version):
    ledger_idx = load_bundle_external_ledger(in_dir, bundle)
    hyst_pairs = plan.get("hysteresis_pairs") or []
    unit_conversions = []

    param_col_aliases = {"parameter", "param", "param_name", "quantity", "name", "var", "variable", "symbol", "参数", "参数名", "物理量"}
    val_col_aliases = {"value", "val", "measured_value", "reading", "数值", "测量值", "实测值"}
    unit_col_aliases = {"unit", "units", "单位"}
    inst_col_aliases = {"instrument_id", "device_id", "meter_id", "tool_id", "仪器编号", "设备编号"}
    delta_col_aliases = {"delta_inst", "delta_instr", "max_error", "tolerance", "uncertainty_b", "accuracy", "mpe", "允许误差", "仪器误差", "示值误差"}
    du_col_aliases = {"delta_unit"}
    dist_col_aliases = {"distribution"}
    k_col_aliases = {"k_factor"}
    rec_col_aliases = {"record_id", "id", "序号"}

    grouped = {}
    group_order = []
    for tbl in (bundle.get("tables") or []):
        trole = tbl.get("role")
        if trole not in ("static_params", "repeat_measurements", "mixed_long_params"):
            continue
        fname = tbl.get("staged_filename") or Path(tbl["source_path"]).name
        fpath = in_dir / fname
        if not fpath.exists():
            continue
        rows = _read_rows_with_delim(fpath, delimiter_hint=tbl.get("detected_delimiter"))
        headers = tbl.get("headers") or (list(rows[0].keys()) if rows else [])
        p_col = _pick_col(headers, param_col_aliases)
        v_col = _pick_col(headers, val_col_aliases)
        u_col = _pick_col(headers, unit_col_aliases)
        i_col = _pick_col(headers, inst_col_aliases)
        d_col = _pick_col(headers, delta_col_aliases)
        du_col = _pick_col(headers, du_col_aliases)
        dist_col = _pick_col(headers, dist_col_aliases)
        k_col = _pick_col(headers, k_col_aliases)
        r_col = _pick_col(headers, rec_col_aliases)
        if not p_col or not v_col:
            continue
        for ridx, r in enumerate(rows):
            pname = str(r.get(p_col, "")).strip()
            vnum = _parse_num_strict(r.get(v_col), v_col, ridx)
            if not pname or vnum is None:
                continue
            rec_lbl = str(r.get(r_col, "")).strip() if r_col else ""
            if not rec_lbl:
                rec_lbl = f"{pname}_{ridx + 1}"
            punit = _clean_unit(r.get(u_col, "")) if u_col else ""
            inst_id = str(r.get(i_col, "")).strip() if i_col else ""
            d_val = _parse_num_strict(r.get(d_col), d_col, ridx) if d_col else None
            du_val = _clean_unit(r.get(du_col, "")) if du_col else ""
            dist_val = str(r.get(dist_col, "")).strip() if dist_col else ""
            k_val = _parse_num(r.get(k_col)) if k_col else None
            if pname not in grouped:
                grouped[pname] = []
                group_order.append(pname)
            grouped[pname].append({
                "value": float(vnum),
                "unit": punit,
                "instrument_id": inst_id,
                "inline_delta": d_val,
                "inline_delta_unit": du_val,
                "inline_dist": dist_val,
                "inline_k": k_val,
                "label": rec_lbl,
            })

    static_param_results = []
    repeat_group_results = []
    for pname in group_order:
        items = grouped[pname]
        first = items[0]
        punit = first["unit"] or "dimensionless"
        resolved_ledger = _resolve_ledger_for_item(
            ledger_idx,
            target_name=pname,
            param_unit=first["unit"],
            instrument_id=first["instrument_id"],
            inline_delta=first["inline_delta"],
            inline_delta_unit=first["inline_delta_unit"],
            inline_dist=first["inline_dist"],
            inline_k=first["inline_k"],
            hysteresis_pairs=hyst_pairs,
        )
        if resolved_ledger:
            d_scaled, _, conv_note = convert_unit_scale(
                resolved_ledger["delta_inst"],
                resolved_ledger["delta_unit"],
                first["unit"],
            )
            if conv_note and conv_note != "identity_same_unit":
                unit_conversions.append(f"{pname}: {conv_note}")
            u_b, u_b_basis = compute_type_b_uncertainty(
                d_scaled,
                distribution=resolved_ledger["distribution"],
                k_factor=resolved_ledger["k_factor"],
            )
            inst_id_out = resolved_ledger["instrument_id"]
            delta_raw_out = resolved_ledger["delta_inst"]
            delta_unit_out = resolved_ledger["delta_unit"]
            delta_in_unit_out = d_scaled
            l_src_out = resolved_ledger["ledger_source"]
        else:
            conv_note = None
            u_b = None
            u_b_basis = "not evaluated (missing instrument ledger)"
            inst_id_out = first["instrument_id"]
            delta_raw_out = None
            delta_unit_out = ""
            delta_in_unit_out = None
            l_src_out = "none"

        if len(items) == 1:
            val = items[0]["value"]
            u_c = u_b
            fmt = format_value_with_uncertainty(val, u_c, preserve_zero=True) if u_c is not None else None
            ub_fmt = fmt
            static_param_results.append({
                "name": pname,
                "value": val,
                "value_formatted": fmt["value_formatted"] if fmt else f"{val:.6g}",
                "unit": punit,
                "instrument_id": inst_id_out,
                "delta_inst": delta_raw_out,
                "delta_unit": delta_unit_out,
                "delta_inst_in_unit": delta_in_unit_out,
                "unit_conversion_note": conv_note,
                "u_a": 0.0,
                "u_b": u_b,
                "u_b_status": "evaluated" if u_b is not None else "not_evaluated",
                "uncertainty_basis": "type_b_only" if u_b is not None else "not_evaluated",
                "u_b_formatted": ub_fmt["uncertainty_formatted"] if ub_fmt else None,
                "u_b_basis": u_b_basis,
                "u_c": u_c,
                "u_c_rounded": fmt["uncertainty_rounded"] if fmt else None,
                "u_c_formatted": fmt["uncertainty_formatted"] if fmt else None,
                "u_c_sig_figs": fmt["sig_figs"] if fmt else None,
                "ledger_source": l_src_out,
            })
        else:
            vals = [it["value"] for it in items]
            lbls = [it["label"] for it in items]
            kept, gres, _ = _grubbs_selection(
                range(len(vals)), lbls, lambda indices: ([vals[i] for i in indices], None),
                refit=rule_version == "3.0", unit=punit,
            )
            vals = [vals[i] for i in kept]
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1))
            u_a = std_v / math.sqrt(len(vals))
            combined = combined_uncertainty_fields(u_a, u_b, format_value_with_uncertainty, mean_v)
            g_outliers = [{"channel_name": f"repeat:{pname}", "group_label": pname, **o} for o in gres["outliers"]]
            grubbs_check = {"grubbs_target": "repeat_group_values", **gres, "outliers": g_outliers}
            fmt_ua = format_value_with_uncertainty(mean_v, u_a, preserve_zero=True)
            fmt_uc = (format_value_with_uncertainty(mean_v, combined["u_c"], preserve_zero=True)
                      if combined["u_c"] is not None else fmt_ua)
            fmt_ub = format_value_with_uncertainty(mean_v, u_b, preserve_zero=True) if u_b is not None else None
            repeat_group_results.append({
                "name": pname,
                "n": len(vals),
                "values": vals,
                "mean": mean_v,
                "mean_formatted": fmt_uc["value_formatted"],
                "sample_std": std_v,
                "unit": punit,
                "instrument_id": inst_id_out,
                "delta_inst": delta_raw_out,
                "delta_unit": delta_unit_out,
                "delta_inst_in_unit": delta_in_unit_out,
                "unit_conversion_note": conv_note,
                "u_a": u_a,
                "u_a_formatted": fmt_ua["uncertainty_formatted"],
                "u_b": u_b,
                "u_b_status": "evaluated" if u_b is not None else "not_evaluated",
                "uncertainty_basis": "type_a_and_type_b" if u_b is not None else "type_a_only",
                "u_b_formatted": fmt_ub["uncertainty_formatted"] if fmt_ub else None,
                "u_b_basis": u_b_basis,
                **combined,
                "grubbs_check": grubbs_check,
                "ledger_source": l_src_out,
            })

    # Attach external ledger u_B & u_c onto series regression channels
    series_inline = {}
    for tbl in (bundle.get("tables") or []):
        if tbl.get("role") == "series_measurements" and tbl.get("inline_ledger_columns"):
            fname = tbl.get("staged_filename") or Path(tbl["source_path"]).name
            fpath = in_dir / fname
            if fpath.exists():
                srows = _read_rows_with_delim(fpath, delimiter_hint=tbl.get("detected_delimiter"))
                sheaders = tbl.get("headers") or (list(srows[0].keys()) if srows else [])
                ic = _pick_col(sheaders, inst_col_aliases)
                dc = _pick_col(sheaders, delta_col_aliases)
                duc = _pick_col(sheaders, du_col_aliases)
                for ridx, r in enumerate(srows):
                    iid = str(r.get(ic, "")).strip() if ic else ""
                    dv = _parse_num(r.get(dc)) if dc else None
                    duv = _clean_unit(r.get(duc, "")) if duc else ""
                    if iid or dv is not None:
                        series_inline = {"instrument_id": iid, "inline_delta": dv, "inline_delta_unit": duv}
                        break

    hyst_mean_cols = {hp["mean_col"] for hp in hyst_pairs}
    for ch_item in channel_results_full:
        cname = ch_item["channel_name"]
        y_unit_ch = _clean_unit(ch_item.get("y_unit_literal", ""))
        pf = ch_item["primary_fit"]
        if pf.get("status") != "ok":
            ch_item["external_ledger_uncertainty"] = None
            continue
        ch_ledger = _resolve_ledger_for_item(
            ledger_idx,
            target_name=cname,
            param_unit=y_unit_ch,
            instrument_id=series_inline.get("instrument_id", ""),
            inline_delta=series_inline.get("inline_delta"),
            inline_delta_unit=series_inline.get("inline_delta_unit", ""),
            hysteresis_pairs=hyst_pairs,
        )
        if ch_ledger and ch_item["primary_model"] == "linear":
            d_scaled, _, conv_note = convert_unit_scale(
                ch_ledger["delta_inst"],
                ch_ledger["delta_unit"],
                y_unit_ch,
            )
            if conv_note and conv_note != "identity_same_unit":
                unit_conversions.append(f"{cname}: {conv_note}")
            u_b_y, yb_basis = compute_type_b_uncertainty(
                d_scaled,
                distribution=ch_ledger["distribution"],
                k_factor=ch_ledger["k_factor"],
            )
            u_b_slope, slope_basis = compute_ols_slope_u_b(
                ch_item["px"],
                u_b_y,
                is_hysteresis_mean=(cname in hyst_mean_cols),
            )
            u_a_slope = float(pf.get("u_a_value") or 0.0)
            u_c_slope = math.sqrt(u_a_slope ** 2 + u_b_slope ** 2)
            slope_val = float(pf.get("primary_param") or 0.0)
            fmt_uc = format_value_with_uncertainty(slope_val, u_c_slope)
            fmt_ub = format_value_with_uncertainty(slope_val, u_b_slope) if u_b_slope > 0.0 else None
            ch_item["external_ledger_uncertainty"] = {
                "instrument_id": ch_ledger["instrument_id"],
                "ledger_source": ch_ledger["ledger_source"],
                "delta_inst": ch_ledger["delta_inst"],
                "delta_unit": ch_ledger["delta_unit"],
                "delta_inst_in_y_unit": d_scaled,
                "unit_conversion_note": conv_note,
                "u_b_y": u_b_y,
                "u_b_y_basis": yb_basis,
                "u_b_value": u_b_slope,
                "u_b_formatted": fmt_ub["uncertainty_formatted"] if fmt_ub else None,
                "u_b_basis": slope_basis,
                "u_c_value": u_c_slope,
                "u_c_rounded": fmt_uc["uncertainty_rounded"],
                "u_c_formatted": fmt_uc["uncertainty_formatted"],
                "u_c_sig_figs": fmt_uc["sig_figs"],
                "primary_value_rounded": fmt_uc["value_rounded"],
                "primary_value_formatted": fmt_uc["value_formatted"],
            }
        else:
            ch_item["external_ledger_uncertainty"] = None

    return {
        "static_param_results": static_param_results,
        "repeat_group_results": repeat_group_results,
        "unit_conversions": sorted(set(unit_conversions)),
    }

"""

_INDIRECT_RUNTIME = r"""
def evaluate_explicit_pendulum_length(plan, channel_results, identity_map=None):
    length = (plan.get("static_params") or {}).get("L")
    if length is None:
        return []
    damped = [item for item in channel_results if item["primary_model"] == "damped_sinusoid"]
    primary_key = identity_map.get("primary_channel_entity_key") if identity_map is not None else None
    channel = next((item for item in damped if item.get("entity_key") == primary_key), damped[0] if damped else None)
    if channel is None:
        return []
    import sympy as sp

    fit = channel["primary_fit"]
    length_m, length_scale, _ = convert_unit_scale(length["value"], length["unit"], "m")
    if length_m <= 0:
        raise ValueError("Pendulum length L must be positive")
    length_u_b_m = float(length["u_b"]) * length_scale if length.get("u_b") is not None else None
    seconds_per_x, _, _ = convert_unit_scale(1, fit["period_unit"], "s")
    omega_si = fit["params"]["omega"] / seconds_per_x
    omega_u_a = fit["param_stderr"]["omega"] / seconds_per_x
    omega, L = sp.symbols("omega L", positive=True)
    expression = omega ** 2 * L
    values = {omega: omega_si, L: length_m}
    corrected = plan["experiment_type"] == "damped_pendulum_g"
    extra_inputs = {}
    if corrected:
        gamma = sp.Symbol("gamma", nonnegative=True)
        rate = fit["params"]["gamma"] / seconds_per_x
        expression += gamma**2 * L
        values[gamma] = rate
        order = fit["parameter_order"]
        i, j = order.index("omega"), order.index("gamma")
        cov = fit["covariance"][i][j] / seconds_per_x**2
        rate_error = fit["param_stderr"]["gamma"] / seconds_per_x
        if abs(cov) > omega_u_a * rate_error * (1 + 1e-12):
            raise ValueError("Invalid fitted frequency and decay covariance")
        extra_inputs["gamma"] = {"source": "damped_sinusoid_fit", "value": rate, "unit": "1/s",
                                 "u_a": rate_error, "cov_omega_gamma": cov}
    g = float(expression.subs(values))
    derivatives = {str(sym): sp.diff(expression, sym) for sym in values}
    partials = {name: float(derivative.subs(values)) for name, derivative in derivatives.items()}
    u_a_g = abs(partials["omega"]) * omega_u_a
    if corrected:
        cross = 2 * partials["omega"] * partials["gamma"] * cov
        u_a_g = math.sqrt(max(0.0, math.fsum([u_a_g**2, (partials["gamma"] * rate_error)**2, cross])))
    u_b_g = abs(partials["L"]) * length_u_b_m if length_u_b_m is not None else None
    combined = combined_uncertainty_fields(u_a_g, u_b_g, format_value_with_uncertainty, g)
    formatted = format_value_with_uncertainty(g, combined["u_c"] if u_b_g is not None else u_a_g, preserve_zero=True)
    return [{
        "symbol": "g", "formula": str(expression), "unit": "m/s^2", "channel_name": channel["channel_name"],
        **({"entity_key": "derived:g", "channel_entity_key": channel["entity_key"], "depends_on": [
            "primary:period_T" if channel["entity_key"] == primary_key else channel["entity_key"], "input:length_L",
            *(["fit:gamma"] if corrected else []),
        ]}
           if identity_map is not None else {}),
        "value_raw": g, "u_a": u_a_g, "u_b": u_b_g, **combined,
        "u_b_status": "evaluated" if u_b_g is not None else "not_evaluated",
        "uncertainty_basis": "type_a_and_type_b" if u_b_g is not None else "regression_standard_error",
        "value_formatted": formatted["value_formatted"], "clause": "V3-CL-05",
        "uncertainty_assumption": ("Full frequency-decay covariance, independent length" if corrected
                                   else "Independent fitted frequency and human-supplied length"),
        "partial_derivatives": {name: str(derivative) for name, derivative in derivatives.items()},
        "partial_values": partials,
        "inputs": {
            **extra_inputs,
            "L": {"source": "human_explicit", "value": length_m, "unit": "m",
                  "u_b": length_u_b_m if length.get("u_b") is not None else None, "supplied": length},
            "omega": {"source": "damped_sinusoid_fit", "value": omega_si, "unit": "rad/s", "u_a": omega_u_a},
        },
    }]


def evaluate_indirect_formulas_sympy(
    plan_cfg,
    channel_results_full,
    static_param_results,
    repeat_group_results,
):
    formulas = plan_cfg.get("indirect_formulas") or []
    if not formulas:
        return []
    import sympy as sp

    static_map = {str(s["name"]): s for s in (static_param_results or [])}
    repeat_map = {str(r["name"]): r for r in (repeat_group_results or [])}
    chan_map = {str(c["channel_name"]): c for c in (channel_results_full or [])}
    x_unit_plan = _clean_unit(plan_cfg.get("x_unit_literal", ""))

    results = []
    for fspec in formulas:
        expr_str = str(fspec["sympy_expr"]).strip()
        vars_list = fspec.get("variables") or []
        const_map = {str(c["symbol"]): c for c in (fspec.get("constants") or [])}

        sym_objs = {}
        allowed_locals = {
            "pi": sp.pi,
            "sqrt": sp.sqrt,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "exp": sp.exp,
            "log": sp.log,
        }
        for v in vars_list:
            sname = str(v["symbol"])
            s_obj = sp.Symbol(sname, real=True)
            sym_objs[sname] = s_obj
            allowed_locals[sname] = s_obj

        expr = sp.sympify(expr_str, locals=allowed_locals, evaluate=True)
        undeclared = [str(s) for s in expr.free_symbols if str(s) not in sym_objs]
        if undeclared:
            raise ValueError(f"SYMPY_UNDECLARED_SYMBOLS: {undeclared} in '{expr_str}'")

        si_steps = []
        si_vals = {}
        si_ucs = {}
        si_units = {}
        var_descs = {}
        for v in vars_list:
            sname = str(v["symbol"])
            kind = str(v["source_kind"])
            src_name = str(v["source_name"])
            target_si = str(v["si_target_unit"])
            transform = str(v.get("transform") or "identity")
            var_descs[sname] = str(v.get("description") or src_name)

            if kind == "static_param":
                node = static_map.get(src_name)
                if node is None:
                    raise ValueError(f"INDIRECT_MISSING_STATIC_PARAM: '{src_name}'")
                raw_val = float(node["value"])
                raw_ua = 0.0
                raw_ub = node.get("u_b")
                raw_uc = float(node.get("u_c") or 0.0)
                raw_unit = _clean_unit(v.get("raw_unit") or node.get("unit") or "")
            elif kind == "repeat_group":
                node = repeat_map.get(src_name)
                if node is None:
                    raise ValueError(f"INDIRECT_MISSING_REPEAT_GROUP: '{src_name}'")
                raw_val = float(node["mean"])
                raw_ua = float(node.get("u_a") or 0.0)
                raw_ub = node.get("u_b")
                raw_uc = float(node.get("u_c") or 0.0)
                raw_unit = _clean_unit(v.get("raw_unit") or node.get("unit") or "")
            elif kind in ("channel_fit_slope", "channel_fit_intercept", "channel_summary"):
                ch_node = chan_map.get(src_name)
                if ch_node is None:
                    raise ValueError(f"INDIRECT_MISSING_CHANNEL: '{src_name}'")
                pf = ch_node["primary_fit"]
                ext_u = ch_node.get("external_ledger_uncertainty")
                if kind == "channel_fit_slope":
                    raw_val = float(pf["slope"] if pf.get("slope") is not None else pf["primary_param"])
                    raw_ua = float(pf.get("u_a_value") or 0.0)
                    raw_ub = float(ext_u["u_b_value"]) if ext_u else None
                    raw_uc = float(ext_u["u_c_value"]) if ext_u else raw_ua
                    y_u = _clean_unit(ch_node.get("y_unit_literal") or "")
                    inferred_u = _divide_units(y_u, x_unit_plan) if (y_u and x_unit_plan) else ""
                    raw_unit = _clean_unit(v.get("raw_unit") or inferred_u)
                elif kind == "channel_fit_intercept":
                    raw_val = float(pf["intercept"])
                    raw_ua = float(pf.get("intercept_stderr") or 0.0)
                    raw_ub = None
                    raw_uc = raw_ua
                    raw_unit = _clean_unit(v.get("raw_unit") or ch_node.get("y_unit_literal") or "")
                else:
                    raw_val = float(pf.get("mean") or pf.get("primary_param") or 0.0)
                    raw_ua = float(pf.get("u_a_value") or 0.0)
                    raw_ub = None
                    raw_uc = raw_ua
                    raw_unit = _clean_unit(v.get("raw_unit") or ch_node.get("y_unit_literal") or "")
                if transform == "reciprocal":
                    if abs(raw_val) <= 1e-30:
                        raise ValueError(f"INDIRECT_ZERO_RECIPROCAL: '{src_name}'")
                    recip_val = 1.0 / raw_val
                    raw_ua = abs(raw_ua / (raw_val ** 2))
                    raw_ub = abs(raw_ub / (raw_val ** 2)) if raw_ub is not None else None
                    raw_uc = abs(raw_uc / (raw_val ** 2))
                    raw_val = recip_val
            elif kind == "constant":
                cnode = const_map.get(sname) or const_map.get(src_name)
                if cnode is None:
                    raise ValueError(f"INDIRECT_MISSING_CONSTANT: '{sname}'")
                raw_val = float(cnode["value"])
                raw_ua = 0.0
                raw_ub = float(cnode.get("u_c") or 0.0)
                raw_uc = float(cnode.get("u_c") or 0.0)
                raw_unit = _clean_unit(cnode.get("unit") or v.get("raw_unit") or "")
            else:
                raise ValueError(f"INDIRECT_UNKNOWN_SOURCE_KIND: '{kind}'")

            val_si, factor, conv_note = convert_unit_scale(raw_val, raw_unit, target_si)
            ua_si = raw_ua * abs(factor)
            ub_si = raw_ub * abs(factor) if raw_ub is not None else None
            uc_si = raw_uc * abs(factor)
            si_vals[sname] = val_si
            si_ucs[sname] = uc_si
            si_units[sname] = target_si
            si_steps.append({
                "symbol": sname,
                "source_kind": kind,
                "source_name": src_name,
                "raw_value": raw_val,
                "raw_unit": raw_unit,
                "si_unit": target_si,
                "scale_factor": factor,
                "si_value": val_si,
                "raw_u_a": raw_ua,
                "raw_u_b": raw_ub,
                "raw_u_c": raw_uc,
                "si_u_a": ua_si,
                "si_u_b": ub_si,
                "si_u_c": uc_si,
                "conversion_note": conv_note or f"Verified SI unit '{target_si}' (factor={factor:g})",
            })

        missing = [step["symbol"] for step in si_steps if step["raw_u_b"] is None]
        if plan_cfg.get("template_sha256") and any(not math.isfinite(v) or v <= 0 for v in si_vals.values()):
            raise ValueError("Expected positive physical inputs and positive scale slope")
        subs_map = {sym_objs[s]: sp.Float(si_vals[s], 30) for s in si_vals}
        target_val = float(expr.subs(subs_map).evalf(25))

        partials_raw = []
        total_var = 0.0
        for v in vars_list:
            sname = str(v["symbol"])
            partial_sym = sp.simplify(sp.diff(expr, sym_objs[sname]))
            c_i = float(partial_sym.subs(subs_map).evalf(25))
            u_x_si = si_ucs[sname]
            u_i = abs(c_i) * u_x_si
            var_i = u_i ** 2
            total_var += var_i
            partials_raw.append({
                "symbol": sname,
                "description": var_descs[sname],
                "partial_expr": str(partial_sym),
                "sensitivity_c_i": c_i,
                "si_value": si_vals[sname],
                "si_unit": si_units[sname],
                "u_i_x_si": u_x_si,
                "u_i_target": u_i,
                "_var_i": var_i,
            })

        u_c_target = math.sqrt(total_var)
        u_r_target = (u_c_target / abs(target_val)) if abs(target_val) > 1e-30 else 0.0

        partial_derivatives = []
        weight_sum = 0.0
        for item in partials_raw:
            var_i = item.pop("_var_i")
            w_pct = (var_i / total_var * 100.0) if total_var > 1e-60 else 0.0
            weight_sum += w_pct
            item["variance_weight_pct"] = w_pct
            partial_derivatives.append(item)

        sci_fmt = format_scientific_with_uncertainty(
            target_val,
            u_c_target,
            unit=str(fspec.get("target_unit") or "Pa"),
        )

        if missing:
            for step in si_steps:
                if step["symbol"] in missing:
                    step["raw_u_c"] = step["si_u_c"] = None
            for part in partial_derivatives:
                if part["symbol"] in missing:
                    part["u_i_x_si"] = part["u_i_target"] = None
                part["variance_weight_pct"] = None
            weight_sum = u_c_target = None
            sci_fmt = {"formatted_scientific": f"{target_val:.8g} {fspec['target_unit']} (u_c N/A)"}
        results.append({
            "formula_id": str(fspec["formula_id"]),
            "missing_type_b": missing,
            "u_c_status": "not_evaluated" if missing else "evaluated",
            "target_symbol": str(fspec["target_symbol"]),
            "target_name": str(fspec["target_name"]),
            "target_unit": str(fspec.get("target_unit") or "Pa"),
            "sympy_expr": expr_str,
            "si_normalization_steps": si_steps,
            "constants_disclosed": list(fspec.get("constants") or []),
            "partial_derivatives": partial_derivatives,
            "variance_weight_sum_pct": weight_sum,
            "target_value_raw": target_val,
            "target_u_c_raw": u_c_target,
            "relative_uncertainty": None if missing else u_r_target,
            "relative_uncertainty_pct": None if missing else u_r_target * 100.0,
            "scientific_result": sci_fmt,
        })
    return results
"""


_COMPUTE_BODY = r"""
import argparse
import matplotlib
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DATASET_FILE = __DATASET_FILE__
PLAN = json.loads(__PLAN_JSON_STR__)
PLAN_SHA256 = __PLAN_SHA256__
VERSIONED_REPORT = __VERSIONED_REPORT__
EXPECTED_VERSION = __EXPECTED_VERSION__
INSTRUMENT_POLICY = __INSTRUMENT_POLICY__
DYNAMIC_SPEC = json.loads(__DYNAMIC_SPEC_STR__)
INSTRUMENTS = json.loads(__INSTRUMENTS_STR__)

def _axis_label(col_name, unit_literal):
    c = str(col_name or "").strip()
    u = _clean_unit(unit_literal)
    if not c:
        c = "X"
    if not u or u.lower() == "dimensionless":
        return c
    if f"({u})" in c or f"/{u}" in c or f"_{u}" in c:
        return c
    return f"{c} ({u})"

def _format_r2_badge(p_fit, y_unit):
    if p_fit.get("status") != "ok":
        return str(p_fit.get("status") or "N/A")
    model = p_fit.get("model")
    if model == "piecewise_spline":
        return "Shape-preserving interpolation (PCHIP)"
    r2 = p_fit.get("r2")
    sr = p_fit.get("residual_std")
    sr_unit = _clean_unit(y_unit)
    sr_suffix = f" {sr_unit}" if sr_unit else ""
    if r2 is None:
        return f"Summary, s={sr:.3g}{sr_suffix}" if sr is not None else "Summary"
    if r2 > 0.9999:
        one_minus = max(0.0, 1.0 - float(r2))
        return f"1-R²={one_minus:.2e}, s_r={sr:.3g}{sr_suffix}"
    return f"R²={r2:.4f}, s_r={sr:.3g}{sr_suffix}"

def _format_param_box(p_fit, x_unit, y_unit):
    if p_fit.get("status") != "ok":
        return ""
    m = p_fit.get("model")
    u = _clean_unit(p_fit.get("u_a_unit"))
    if m == "thin_lens":
        return f"f={p_fit['primary_param_formatted']} m"
    if m == "linear":
        k_str = p_fit.get("primary_param_formatted") or f"{p_fit.get('slope'):.4g}"
        return f"k={k_str} {u}, b={p_fit.get('intercept'):.4g}"
    if m == "exponential_arrhenius":
        b_str = p_fit.get("primary_param_formatted") or f"{p_fit.get('B'):.4g}"
        return f"B={b_str} K, R²_log={p_fit.get('r2_log'):.5f}"
    if m == "exponential_decay_growth":
        b_str = p_fit.get("primary_param_formatted") or f"{p_fit.get('b'):.4g}"
        return f"b={b_str} {u}, R²_log={p_fit.get('r2_log'):.5f}"
    if m == "power_law":
        b_str = p_fit.get("primary_param_formatted") or f"{p_fit.get('b'):.4g}"
        return f"exponent b={b_str}, R²_log={p_fit.get('r2_log'):.5f}"
    if m in ("polynomial_deg2", "polynomial_deg3"):
        cs = p_fit.get("coeffs") or []
        return "coeffs=[" + ", ".join(f"{c:.3g}" for c in cs) + "]"
    if m == "piecewise_spline":
        su = p_fit.get("sensitivity_unit") or derive_parameter_unit("piecewise_spline", x_unit, y_unit, role="sensitivity")[0]
        return f"knots={p_fit.get('knot_count')}, max|dy/dx|={p_fit.get('max_abs_sensitivity'):.3g} {su}"
    if m == "asymmetric_peak":
        return f"peak={p_fit['primary_param_formatted']} {u}, x_peak={p_fit['params']['peak_x']:.4g} {x_unit}"
    if m == "multi_peak_spectrum":
        return f"Peak center={p_fit['primary_param_formatted']} {u}, FWHM={p_fit['peaks'][0]['fwhm']:.4g} {u}"
    if m == "damped_sinusoid":
        return f"T={p_fit['primary_param_formatted']} {u}, RMSE={p_fit['rmse']:.3g}"
    if m == "summary_stats":
        return f"mean={p_fit.get('primary_param_formatted')} {u}"
    return ""

def _fit_plot_grid(ax, x, fit):
    if fit["model"] == "multi_peak_spectrum" and fit["status"] == "ok":
        peak = fit["peaks"][0]
        center, width = peak["peak_position"], peak["fwhm"]
        baseline = fit["params"]
        half_height = (baseline["baseline_intercept"] + baseline["baseline_slope"] *
                       (center - baseline["baseline_x_origin"]) + peak["peak_height"] / 2)
        ax.axvline(center, color="#9467bd", linestyle=":", label="Dominant peak center")
        ax.hlines(half_height, center - width / 2, center + width / 2, color="#9467bd", label="FWHM")
        return np.sort(np.concatenate((x, np.linspace(np.min(x), np.max(x), 600))))
    return np.linspace(np.min(x), np.max(x), 200)

def _plot_residuals(ax, ch_res, x_label):
    x = np.asarray(ch_res["px"], dtype=float)
    y = np.asarray(ch_res["py"], dtype=float)
    predicted = evaluate_curve(ch_res["primary_fit"], x)
    shown = predicted is not None and bool(np.any(np.isfinite(predicted)))
    if shown:
        ax.axhline(0, color="#555555", linestyle="--", linewidth=1)
        ax.scatter(x, y - predicted, s=12, color="#2ca02c")
        if ch_res["excluded_points"]:
            excluded_x, excluded_y = np.asarray(ch_res["excluded_points"]).T
            ax.scatter(excluded_x, excluded_y - evaluate_curve(ch_res["primary_fit"], excluded_x),
                       marker="x", s=28, color="#d62728", label="Outlier excluded")
            ax.legend(fontsize=7)
    else:
        ax.text(0.5, 0.5, "Residuals unavailable", ha="center", transform=ax.transAxes)
    ax.set_xlabel(x_label, fontsize=9)
    metadata = residual_plot_metadata(ch_res)
    ax.set_title(metadata["title"], fontsize=8)
    ax.set_ylabel(metadata["ylabel"], fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)
    return shown

def _save_standardized_residuals(channels, x_label, path):
    columns = min(4, len(channels))
    rows = math.ceil(len(channels) / columns)
    fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(4.4 * columns, 3 * rows),
                             constrained_layout=True)
    fig.suptitle("Standardized / Studentized Residuals")
    for ax, channel in zip(axes.flat, channels):
        fit = channel["primary_fit"]
        model = fit["model"]
        ax.set_title(channel["channel_name"])
        ax.set_xlabel(x_label)
        ax.set_ylabel("Standardized Residual (dimensionless)")
        if model == "thin_lens":
            ax.scatter(channel["px"], fit["normalized_corrections"])
            ax.set_ylabel("Signed coordinate correction / standard error")
            continue
        if model in {"piecewise_spline", "asymmetric_peak", "summary_stats"}:
            reason = "smoothing has no regression standardization" if model != "summary_stats" else "no fitted regression"
            ax.text(0.5, 0.5, f"N/A: {reason}", ha="center", transform=ax.transAxes, fontsize=8)
            continue
        diagnostic, _ = _regression_diagnostic(fit, channel["px"], channel["py"], channel["fit_record_ids"],
                                               include_scores=True)
        scores = diagnostic.get("standardized_scores")
        if scores is None or not len(scores[0]):
            ax.text(0.5, 0.5, "N/A: insufficient fit degrees of freedom", ha="center", transform=ax.transAxes, fontsize=8)
            continue
        if diagnostic["fit_space"] != "y":
            ax.set_title(f"{channel['channel_name']} ({diagnostic['fit_space']})")
        for level in (-3, -2, 0, 2, 3):
            ax.axhline(level, color="#704040" if abs(level) == 3 else "#777777",
                       linestyle=":" if level else "-", linewidth=0.8)
        ax.scatter(*scores, s=12, color="#175e81")
    for ax in list(axes.flat)[len(channels):]:
        ax.set_visible(False)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_exclusions(ax, channel):
    if channel["excluded_points"]:
        x, y = np.asarray(channel["excluded_points"]).T
        ax.scatter(x, y, marker="x", s=28, color="#d62728", label="Outlier excluded")

delivery_dir = Path(__file__).resolve().parent
default_input = delivery_dir / "normalized_dataset.csv"
if not default_input.is_file() and delivery_dir == Path("/workspace"):
    # The internal sandbox runner mounts input and script separately.
    default_input = Path("/workspace/in") / DATASET_FILE
parser = argparse.ArgumentParser(description="Replay the metrology calculation")
parser.add_argument("--input", type=Path, default=default_input)
parser.add_argument("--output-dir", type=Path, default=delivery_dir)
args = parser.parse_args()
in_path = args.input.resolve()
in_dir = in_path.parent
out_dir = args.output_dir
if out_dir == Path("/workspace"):
    out_dir = Path("/workspace/out")
out_dir.mkdir(parents=True, exist_ok=True)
plot_path = out_dir / "fit_residuals.png"
plot_files = [plot_path.name]

bundle_cfg = PLAN.get("dataset_bundle")
delim_hint = None
if bundle_cfg and in_path.name != "normalized_dataset.csv":
    for _tbl in (bundle_cfg.get("tables") or []):
        if (_tbl.get("staged_filename") or Path(_tbl["source_path"]).name) == DATASET_FILE:
            delim_hint = _tbl.get("detected_delimiter")
            break

raw_rows = _read_rows_with_delim(in_path, delimiter_hint="," if in_path.name == "normalized_dataset.csv" else delim_hint)
rows, PLAN, missing_metadata = prepare_calibration_rows(raw_rows, PLAN, INSTRUMENT_POLICY)
rows, hysteresis_diagnostics = prepare_hysteresis_rows(rows, PLAN)

prescriptions = json.loads(__OUTLIER_PRESCRIPTIONS__)
identity_map = load_runtime_identity(in_dir / "row_mapping.json", PLAN) if VERSIONED_REPORT else None
channel_results_full, u_a_entries = compute_u_a_entries_and_channels(rows, PLAN, EXPECTED_VERSION, prescriptions, identity_map)

bundle_nodes = None
if bundle_cfg is not None:
    bundle_dir = delivery_dir / "inputs_staged"
    if not bundle_dir.is_dir():
        bundle_dir = in_dir / "inputs_staged" if (in_dir / "inputs_staged").is_dir() else in_dir
    bundle_nodes = compute_bundle_nodes(bundle_dir, bundle_cfg, PLAN, channel_results_full, EXPECTED_VERSION)

# Multi-subplot CJK rendering with captured glyph-warning verification & high-precision labels
glyph_warnings = []
plot_annotations = []
with warnings.catch_warnings(record=True) as wlist:
    warnings.simplefilter("always")
    n_ch = len(channel_results_full)
    strat = PLAN.get("plot_strategy", "multi_subplot_per_channel")
    if n_ch > 1 and any(ch["primary_model"] == "multi_peak_spectrum" for ch in channel_results_full):
        strat = "multi_subplot_per_channel"
    x_col = PLAN["x_column"]
    x_unit_plan = _clean_unit(PLAN.get("x_unit_literal", ""))
    x_lbl = _axis_label(x_col, x_unit_plan)

    if n_ch >= 2 and strat != "grouped_by_unit":
        ncols = 4 if n_ch >= 7 else (3 if n_ch >= 5 else 2)
        nrows = math.ceil(n_ch / ncols)
        fig, axes = plt.subplots(
            2 * nrows, ncols, squeeze=False, height_ratios=[3, 1] * nrows,
            figsize=(4.9 * ncols, 5.2 * nrows), constrained_layout=True,
        )
        axes_flat = axes[::2].ravel()
        residual_axes = axes[1::2].ravel()
        for idx, ch_res in enumerate(channel_results_full):
            ax = axes_flat[idx]
            px = np.asarray(ch_res["px"], dtype=float)
            py = np.asarray(ch_res["py"], dtype=float)
            p_fit = ch_res["primary_fit"]
            c_fit = ch_res.get("comparison_fit")
            y_unit_ch = _clean_unit(ch_res.get("y_unit_literal", ""))
            y_lbl = _axis_label(ch_res["channel_name"], y_unit_ch)
            r2_badge = _format_r2_badge(p_fit, y_unit_ch)
            param_box = _format_param_box(p_fit, x_unit_plan, y_unit_ch)

            ax.scatter(px, py, s=18, color="#1f77b4", zorder=3, label="Observed")
            _plot_exclusions(ax, ch_res)
            if len(px) >= 2:
                grid_x = _fit_plot_grid(ax, px, p_fit)
                if p_fit.get("status") == "ok":
                    y_curve = evaluate_curve(p_fit, grid_x)
                    if y_curve is not None:
                        lbl = f"{p_fit['model']} ({r2_badge})"
                        ax.plot(grid_x, y_curve, color="#d62728", linewidth=2.0, label=lbl)
                if c_fit and c_fit.get("status") == "ok":
                    y_comp = evaluate_curve(c_fit, grid_x)
                    if y_comp is not None:
                        c_badge = _format_r2_badge(c_fit, y_unit_ch)
                        ax.plot(grid_x, y_comp, color="#7f7f7f", linestyle="--", linewidth=1.3, alpha=0.85, label=f"{c_fit['model']} ({c_badge})")

            title_txt = ch_res["channel_name"]
            ax.set_title(title_txt, fontsize=9.5)
            ax.set_xlabel(x_lbl, fontsize=9)
            ax.set_ylabel(y_lbl, fontsize=9)
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(fontsize=7.2, loc="best")
            if param_box:
                ax.text(
                    0.03, 0.05, param_box,
                    transform=ax.transAxes,
                    fontsize=7.2,
                    bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ffffff", "alpha": 0.85, "edgecolor": "#cccccc"},
                )
            has_residuals = _plot_residuals(residual_axes[idx], ch_res, x_lbl)
            plot_annotations.append({
                "channel_name": ch_res["channel_name"],
                "title": title_txt,
                "xlabel": x_lbl,
                "ylabel": y_lbl,
                "r2_badge": r2_badge,
                "param_box": param_box,
                "residual_subplot": has_residuals,
                "residual_plot_file": plot_path.name if has_residuals else None,
            })
        for extra_idx in range(n_ch, len(axes_flat)):
            axes_flat[extra_idx].set_visible(False)
            residual_axes[extra_idx].set_visible(False)
        fig.suptitle(f"{PLAN['experiment_type']} | Fits and residuals", fontsize=12)
        fig.savefig(plot_path, dpi=120)
        plt.close(fig)
    elif strat == "grouped_by_unit" and n_ch >= 2:
        unit_groups = {}
        for ch_res in channel_results_full:
            grp_u = _clean_unit(ch_res.get("y_unit_literal")) or "dimensionless"
            unit_groups.setdefault(grp_u, []).append(ch_res)
        fig, axes = plt.subplots(len(unit_groups), 1, figsize=(8.5, 4.1 * len(unit_groups)), constrained_layout=True)
        axes_flat = np.atleast_1d(axes).ravel()
        for ax, (unit_lbl, grp_list) in zip(axes_flat, unit_groups.items()):
            y_lbl = _axis_label("Measurement", unit_lbl)
            for ch_res in grp_list:
                px = np.asarray(ch_res["px"], dtype=float)
                py = np.asarray(ch_res["py"], dtype=float)
                p_fit = ch_res["primary_fit"]
                r2_badge = _format_r2_badge(p_fit, unit_lbl)
                param_box = _format_param_box(p_fit, x_unit_plan, unit_lbl)
                ax.scatter(px, py, s=25, label=f"{ch_res['channel_name']} observed")
                _plot_exclusions(ax, ch_res)
                if len(px) >= 2 and p_fit.get("status") == "ok":
                    gx = np.linspace(float(np.min(px)), float(np.max(px)), 200)
                    gy = evaluate_curve(p_fit, gx)
                    if gy is not None:
                        ax.plot(gx, gy, linewidth=1.8, label=f"{ch_res['channel_name']} ({p_fit['model']}, {r2_badge})")
                plot_annotations.append({
                    "channel_name": ch_res["channel_name"],
                    "title": f"Unit group: {unit_lbl}",
                    "xlabel": x_lbl,
                    "ylabel": y_lbl,
                    "r2_badge": r2_badge,
                    "param_box": param_box,
                })
            ax.set_title(f"Unit group: {unit_lbl}", fontsize=10)
            ax.set_xlabel(x_lbl, fontsize=9)
            ax.set_ylabel(y_lbl, fontsize=9)
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(fontsize=8)
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        annotations_by_channel = {item["channel_name"]: item for item in plot_annotations}
        for offset in range(0, n_ch, 6):
            page = channel_results_full[offset:offset + 6]
            suffix = f"_{offset // 6 + 1}" if offset else ""
            panel_name = f"fit_residuals_panel{suffix}.png"
            fig, axes = plt.subplots(2, math.ceil(len(page) / 2), figsize=(4.8 * math.ceil(len(page) / 2), 6),
                                     squeeze=False, constrained_layout=True)
            for ax, ch_res in zip(axes.ravel(), page):
                ax.set_title(ch_res["channel_name"], fontsize=9)
                has_residuals = _plot_residuals(ax, ch_res, x_lbl)
                annotations_by_channel[ch_res["channel_name"]].update(
                    residual_subplot=has_residuals, residual_plot_file=panel_name if has_residuals else None,
                )
            for ax in axes.ravel()[len(page):]:
                ax.set_visible(False)
            fig.savefig(out_dir / panel_name, dpi=120)
            plt.close(fig)
            plot_files.append(panel_name)
    else:
        ch_res = channel_results_full[0]
        px = np.asarray(ch_res["px"], dtype=float)
        py = np.asarray(ch_res["py"], dtype=float)
        p_fit = ch_res["primary_fit"]
        c_fit = ch_res.get("comparison_fit")
        y_unit_ch = _clean_unit(ch_res.get("y_unit_literal", ""))
        y_lbl = _axis_label(ch_res["channel_name"], y_unit_ch)
        r2_badge = _format_r2_badge(p_fit, y_unit_ch)
        param_box = _format_param_box(p_fit, x_unit_plan, y_unit_ch)

        fig, axes = plt.subplots(2, 1, figsize=(8.2, 6.4), constrained_layout=True)
        axes[0].scatter(px, py, s=30, color="#1f77b4", zorder=3, label="Observed")
        _plot_exclusions(axes[0], ch_res)
        if len(px) >= 2 and p_fit.get("status") == "ok":
            gx = _fit_plot_grid(axes[0], px, p_fit)
            gy = evaluate_curve(p_fit, gx)
            if gy is not None:
                axes[0].plot(gx, gy, color="#d62728", linewidth=2.0, label=f"{p_fit['model']} ({r2_badge})")
            if c_fit and c_fit.get("status") == "ok":
                cy = evaluate_curve(c_fit, gx)
                if cy is not None:
                    c_badge = _format_r2_badge(c_fit, y_unit_ch)
                    axes[0].plot(gx, cy, color="#7f7f7f", linestyle="--", label=f"{c_fit['model']} ({c_badge})")
        has_residuals = _plot_residuals(axes[1], ch_res, x_lbl)
        title_txt = f"{ch_res['channel_name']} fit ({p_fit['model']}, {r2_badge})"
        axes[0].set_title(title_txt)
        axes[0].set_xlabel(x_lbl)
        axes[0].set_ylabel(y_lbl)
        axes[0].grid(True, linestyle=":", alpha=0.5)
        axes[0].legend(fontsize=8)
        if param_box:
            axes[0].text(
                0.02, 0.05, param_box,
                transform=axes[0].transAxes,
                fontsize=8,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ffffff", "alpha": 0.85, "edgecolor": "#cccccc"},
            )
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        plot_annotations.append({
            "channel_name": ch_res["channel_name"],
            "title": title_txt,
            "xlabel": x_lbl,
            "ylabel": y_lbl,
            "r2_badge": r2_badge,
            "param_box": param_box,
            "residual_subplot": has_residuals,
            "residual_plot_file": plot_path.name if has_residuals else None,
        })

    standardized_path = out_dir / "standardized_residuals.png"
    _save_standardized_residuals(channel_results_full, x_lbl, standardized_path)
    plot_files.append(standardized_path.name)
    for w in wlist:
        msg = f"{w.category.__name__}: {w.message}"
        if any(tok in msg.lower() for tok in ("glyph", "missing from", "findfont")):
            glyph_warnings.append(msg)

channel_results = []
channels_compat = {}
series_compat = {}
all_unit_warnings = []
all_grubbs_outliers = []
grubbs_summary = {}

for item in channel_results_full:
    cname = item["channel_name"]
    pf = dict(item["primary_fit"])
    pf.pop("x_knots", None)
    pf.pop("y_knots", None)
    all_unit_warnings.extend(pf.get("unit_warnings") or [])
    if warning := item.get("derived_alpha_warning"):
        all_unit_warnings.append(f"{cname}: {warning}")
    cf = item.get("comparison_fit")
    if cf:
        cf = dict(cf)
        cf.pop("x_knots", None)
        cf.pop("y_knots", None)
    gc = item.get("grubbs_check") or {}
    all_grubbs_outliers.extend(gc.get("outliers") or [])
    grubbs_summary[cname] = {
        "grubbs_target": gc.get("grubbs_target"),
        "applicable": gc.get("applicable"),
        "n": gc.get("n"),
        "sample_size_regime": gc.get("sample_size_regime"),
        "critical_value_method": gc.get("critical_value_method"),
        "G": gc.get("G"),
        "G_crit": gc.get("G_crit"),
        "outlier_count": len(gc.get("outliers") or []),
        "note": gc.get("note"),
        **{key: gc[key] for key in _GRUBBS_CAP_FIELDS if key in gc},
    }
    entry = {
        "channel_name": cname,
        **({"entity_key": item["entity_key"]} if identity_map is not None else {}),
        "y_unit_literal": item["y_unit_literal"],
        "valid_n": item["valid_n"],
        "fit_n": item["fit_n"],
        "missing_count": item["missing_count"],
        "primary_model": item["primary_model"],
        "comparison_model": item["comparison_model"],
        "primary_fit": pf,
        "comparison_fit": cf,
        "grubbs_check": gc,
        "external_ledger_uncertainty": item.get("external_ledger_uncertainty"),
        "linear_baseline": item["linear_baseline"],
        **{key: item[key] for key in ("derived_alpha", "derived_alpha_warning") if key in item},
        **{key: pf[key] for key in _DOMINANT_PEAK_FIELDS if key in pf},
    }
    summary = primary_uncertainty(pf, item.get("external_ledger_uncertainty"))
    entry.update({key: summary[key] for key in (
        "primary_quantity", "u_a", "u_a_value", "u_a_raw", "u_a_basis", "u_b", "u_b_status", "u_c",
        "u_c_raw", "u_c_status", "u_c_basis", "u_c_rounded", "u_c_sig_figs", "uncertainty_basis",
        "u_a_formatted", "u_b_formatted", "u_c_formatted", "u_b_basis",
    )})
    entry.update({key: item[key] for key in ("fit_x_range", "retained_suspect_outliers", "sensitivity_comparison",
                                             "clause_deviation")})
    entry.update({key: item[key] for key in (
        "outlier_method", "outlier_method_label", "comparison_metric", "comparison_n", "model_comparison",
        "inv_t_curvature", "model_approximation_status", "model_approximation_warning",
        "constant_b_same_scale_loocv_rmse", "quadratic_inv_t_same_scale_loocv_rmse", "inv_t_quadratic_loocv_gain_ratio",
        "smoothing_applied", "smoothing_method", "local_error_summary",
        "input_referred_loocv_rmse", "input_unit", "input_referred_loocv_warning",
    ) if key in item})
    entry["residual_plot"] = residual_plot_metadata(item)
    channel_results.append(entry)
    lin_b = item.get("linear_baseline") or {}
    channels_compat[cname] = {
        "valid_n": item["valid_n"],
        "missing_n": item["missing_count"],
        "primary_model": item["primary_model"],
        "primary_r2": pf.get("r2"),
        "linear_slope": lin_b.get("slope"),
        "linear_intercept": lin_b.get("intercept"),
        "linear_r2": lin_b.get("r2"),
        "linear_stderr": lin_b.get("slope_stderr"),
        "recommended_model": item["primary_model"],
        "status": pf.get("status", "ok"),
    }
    series_compat[cname] = {
        "valid_n": item["valid_n"],
        "missing_n": item["missing_count"],
        "model": item["primary_model"],
        "r_squared": pf.get("r2"),
        "slope": pf.get("slope") if pf.get("slope") is not None else lin_b.get("slope"),
        "intercept": pf.get("intercept") if pf.get("intercept") is not None else lin_b.get("intercept"),
        "params": pf.get("params", {}),
    }

static_param_results = []
repeat_group_results = []
bundle_unit_conversions = []
if bundle_nodes is not None:
    static_param_results = bundle_nodes["static_param_results"]
    repeat_group_results = bundle_nodes["repeat_group_results"]
    bundle_unit_conversions = bundle_nodes["unit_conversions"]
    for rg in repeat_group_results:
        rg_gc = rg["grubbs_check"]
        all_grubbs_outliers.extend(rg_gc.get("outliers") or [])
        grubbs_summary[f"repeat:{rg['name']}"] = {
            "grubbs_target": rg_gc.get("grubbs_target"),
            "applicable": rg_gc.get("applicable"),
            "n": rg_gc.get("n"),
            "sample_size_regime": rg_gc.get("sample_size_regime"),
            "critical_value_method": rg_gc.get("critical_value_method"),
            "G": rg_gc.get("G"),
            "G_crit": rg_gc.get("G_crit"),
            "outlier_count": len(rg_gc.get("outliers") or []),
            "note": rg_gc.get("note"),
        }

for annotation in plot_annotations:
    if identity_map is not None:
        annotation["entity_key"] = identity_map["entity_mapping"][annotation["channel_name"]]
    if annotation.get("residual_subplot"):
        annotation["residual_plot"] = next(ch["residual_plot"] for ch in channel_results
                                          if ch["channel_name"] == annotation["channel_name"])

primary_index = 0 if identity_map is None else next(
    i for i, entry in enumerate(channel_results) if entry["entity_key"] == identity_map["primary_channel_entity_key"]
)
first_ch = channel_results[primary_index]
first_pf = first_ch["primary_fit"]
primary_unit = first_pf.get("u_a_unit") or "dimensionless"
primary_summary = primary_uncertainty(first_pf, first_ch.get("external_ledger_uncertainty"))
if calibration := calibration_summary(PLAN, rows, channel_results_full[primary_index], INSTRUMENTS):
    primary_unit, primary_summary = calibration
if identity_map is not None:
    primary_summary["entity_key"] = primary_entity_key(primary_summary["primary_quantity"])

any_bundle_ub_gt_zero = (
    (primary_summary["u_b"] or 0) > 0
    or any(float(sp.get("u_b") or 0.0) > 0.0 for sp in static_param_results)
    or any(float(rg.get("u_b") or 0.0) > 0.0 for rg in repeat_group_results)
)

result_payload = {
    **({"selection_sha256": PLAN["selection_sha256"]} if PLAN.get("selection_sha256") else {}),
    "experiment_type": PLAN["experiment_type"],
    "dataset": DATASET_FILE,
    "active_rule_version": EXPECTED_VERSION,
    "instrument_metadata_policy": INSTRUMENT_POLICY,
    "plan_sha256": PLAN_SHA256,
    "uncertainty_grouping": PLAN["uncertainty_grouping"],
    "expected_u_a_count": PLAN["expected_u_a_count"],
    "plot_strategy": strat,
    "x_column": PLAN["x_column"],
    "x_unit_literal": _clean_unit(PLAN.get("x_unit_literal", "")),
    "y_columns": [c["channel_name"] for c in PLAN["channel_plans"]],
    "clean_n": len(rows),
    "rows_total": len(raw_rows),
    "channel_count": len(channel_results),
    "missing_metadata_records": missing_metadata,
    "grubbs_outliers": all_grubbs_outliers,
    "grubbs_exclusions": [outlier for outlier in all_grubbs_outliers if outlier.get("excluded")],
    "grubbs_retained": [record for ch in channel_results for record in
                        _grubbs_retained_records(ch["channel_name"], ch["grubbs_check"])],
    "grubbs_summary": grubbs_summary,
    "clause_deviation": [{"channel_name": ch["channel_name"], **item}
                         for ch in channel_results for item in ch["clause_deviation"]],
    "unit_warnings": sorted(set(all_unit_warnings)),
    "channel_results": channel_results,
    "u_a_entries": u_a_entries,
    "channels": channels_compat,
    "series_results": series_compat,
    **primary_summary,
    "primary_unit": primary_unit,
    "u_a_unit": primary_unit,
    "u_c_unit": primary_unit,
    "retained_suspect_outliers": [record for ch in channel_results for record in ch["retained_suspect_outliers"]],
    "sensitivity_comparison": [{"channel_name": ch["channel_name"], **item}
                               for ch in channel_results for item in ch["sensitivity_comparison"]],
    "plot_file": plot_path.name,
    "residual_plot": {"kind": "raw", "file": plot_path.name},
    "standardized_residual_plot": {"kind": "standardized", "file": "standardized_residuals.png"},
    "comparison_metric": "same_scale_loocv_rmse",
    "plot_files": plot_files,
    "plot_annotations": plot_annotations,
    "glyph_warnings": glyph_warnings,
    "clause_trace": ["V3-CL-01", "V3-CL-02", "V3-CL-03", "V3-CL-04", "V3-CL-05"],
}
if identity_map is not None:
    result_payload.update(
        report_contract_version="1.0", report_ir_file="report_ir.json",
        identity_provenance=identity_map["identity_provenance"], primary_channel_entity_key=first_ch["entity_key"],
        experiment_semantics=identity_map.get("experiment_semantics", {}),
    )
if len(channel_results_full) > 1:
    result_payload["cross_channel_linear_ranking"] = cross_channel_linear_ranking(
        channel_results_full, result_payload["x_unit_literal"], identity_map, PLAN["x_column"],
    )
if derived := channel_alphas(channel_results):
    result_payload["derived_alpha"] = derived
if PLAN.get("static_params"):
    result_payload["static_params"] = PLAN["static_params"]
    result_payload["indirect_results"] = evaluate_static_inputs(PLAN, channel_results_full, identity_map)
if bundle_cfg is not None:
    result_payload["bundle_id"] = bundle_cfg.get("bundle_id")
    result_payload["bundle_sha256"] = bundle_cfg.get("bundle_sha256")
    result_payload["ledger_source"] = bundle_cfg.get("ledger_source")
    result_payload["external_ledger_used"] = any_bundle_ub_gt_zero
    result_payload["static_param_results"] = static_param_results
    result_payload["repeat_group_results"] = repeat_group_results
    result_payload["hysteresis_diagnostics"] = hysteresis_diagnostics
    result_payload["bundle_unit_conversions"] = bundle_unit_conversions
elif hysteresis_diagnostics:
    result_payload["hysteresis_diagnostics"] = hysteresis_diagnostics

indirect_formula_results = []
if PLAN.get("indirect_formulas"):
    indirect_formula_results = evaluate_indirect_formulas_sympy(
        PLAN,
        channel_results_full,
        static_param_results,
        repeat_group_results,
    )
    result_payload["indirect_formula_results"] = indirect_formula_results
    if identity_map is not None:
        for item in indirect_formula_results:
            item.update(entity_key="derived:" + item["target_symbol"],
                        depends_on=["input:" + part["symbol"] for part in item["partial_derivatives"]])
    if indirect_formula_results:
        first_sci = indirect_formula_results[0]["scientific_result"]["formatted_scientific"]
        result_payload["indirect_primary_formatted"] = first_sci
        for ind_f in indirect_formula_results:
            for st in ind_f.get("si_normalization_steps", []):
                if st.get("conversion_note"):
                    bundle_unit_conversions.append(f"{st['symbol']}: {st['conversion_note']}")
        result_payload["bundle_unit_conversions"] = sorted(set(bundle_unit_conversions))

if PLAN["experiment_type"] == "generic_physics":
    result_payload["mode"] = "Generic Physics (Statistical & Integrity Audit)"
    result_payload["recommended_model"] = first_ch["primary_model"]
if INSTRUMENT_POLICY == "data_only_no_ledger":
    result_payload["policy_warning"] = (
        "本任务策略为无仪器台账纯数据模式（data_only_no_ledger），"
        "已按约定跳过 device_id 强制台账核验并保留全部测量点，未计入仪器台账 u_B。"
    )
elif INSTRUMENT_POLICY == "external_bundle_ledger":
    result_payload["policy_warning"] = (
        "本任务已接入外部仪器台账数据包（external_bundle_ledger），已按仪器最大允许误差 Δ_仪 核算各节点 B 类不确定度 u_B 并合成 u_c。"
    )

serialized = json.dumps(result_payload, ensure_ascii=False, indent=2)
(out_dir / "compute_result.json").write_text(serialized, encoding="utf-8")
(out_dir / "compute_results.json").write_text(serialized, encoding="utf-8")
print(json.dumps({
    "status": "ok",
    "channel_count": len(channel_results),
    "u_a_count": len(u_a_entries),
    "static_count": len(static_param_results),
    "repeat_group_count": len(repeat_group_results),
    "indirect_formula_count": len(indirect_formula_results),
    "grubbs_outlier_count": len(all_grubbs_outliers),
    "glyph_warnings": glyph_warnings,
}, ensure_ascii=False))
"""

_AUDIT_BODY = r"""
DATASET_FILE = __DATASET_FILE__
PLAN = json.loads(__PLAN_JSON_STR__)
PLAN_SHA256 = __PLAN_SHA256__
EXPECTED_VERSION = __EXPECTED_VERSION__
INSTRUMENT_POLICY = __INSTRUMENT_POLICY__
INSTRUMENTS = json.loads(__INSTRUMENTS_STR__)

in_dir = Path("/workspace/in")
in_path = in_dir / DATASET_FILE
out_dir = Path("/workspace/out")
res_path = out_dir / "compute_result.json"
if not res_path.exists():
    res_path = out_dir / "compute_results.json"
plot_path = out_dir / "fit_residuals.png"
report_path = out_dir / "report_draft.md"

hard_failures = []
if not res_path.exists():
    print(json.dumps({"status": "ok", "hard_failures": ["Missing compute_result.json / compute_results.json"], "checks": {}}))
    raise SystemExit(0)

compute_res = json.loads(res_path.read_text(encoding="utf-8"))
versioned_report = __VERSIONED_REPORT__
if versioned_report != ("report_contract_version" in compute_res):
    hard_failures.append("Unexpected report_contract_version for the selected verification contract")
bundle_cfg = PLAN.get("dataset_bundle")
delim_hint = None
if bundle_cfg and DATASET_FILE != "normalized_dataset.csv":
    for _tbl in (bundle_cfg.get("tables") or []):
        if (_tbl.get("staged_filename") or Path(_tbl["source_path"]).name) == DATASET_FILE:
            delim_hint = _tbl.get("detected_delimiter")
            break

raw_rows = _read_rows_with_delim(in_path, delimiter_hint="," if DATASET_FILE == "normalized_dataset.csv" else delim_hint)
rule_path = out_dir / "rule_bundle.json"
prescriptions = outlier_prescriptions(json.loads(rule_path.read_text(encoding="utf-8"))) if rule_path.is_file() else {}
try:
    rows, PLAN, exp_missing_metadata = prepare_calibration_rows(raw_rows, PLAN, INSTRUMENT_POLICY)
    rows, exp_hyst_diags = prepare_hysteresis_rows(rows, PLAN)
    identity_map = None
    if versioned_report:
        identity_path = in_dir / "row_mapping.json"
        if not identity_path.is_file():
            identity_path = out_dir / "row_mapping.json"
        identity_map = load_runtime_identity(identity_path, PLAN)
    expected_channels_full, expected_u_a = compute_u_a_entries_and_channels(
        rows, PLAN, EXPECTED_VERSION, prescriptions, identity_map,
    )
except ValueError as exc:
    print(json.dumps({
        "status": "non_numeric_blocked",
        "hard_failures": [str(exc)],
        "checks": {},
    }, ensure_ascii=False))
    raise SystemExit(0)

if len(rows) < 1 or all(c["primary_fit"].get("status") == "insufficient_data" for c in expected_channels_full):
    print(json.dumps({
        "status": "insufficient_data",
        "clean_n": len(rows),
        "total_rows": len(rows),
        "dropped_reasons": {"insufficient_channels": [c["channel_name"] for c in expected_channels_full]},
        "hard_failures": ["INSUFFICIENT_DATA: no channel reached minimum sample count"],
        "checks": {"clean_n": len(rows)},
    }, ensure_ascii=False))
    raise SystemExit(0)

if compute_res.get("plan_sha256") != PLAN_SHA256:
    hard_failures.append(f"plan_sha256 mismatch: got {compute_res.get('plan_sha256')}, expected {PLAN_SHA256}")

actual_ver = str(compute_res.get("active_rule_version", "")).lstrip("vV")
if actual_ver != EXPECTED_VERSION:
    hard_failures.append(f"Rule version mismatch: got '{actual_ver}', expected '{EXPECTED_VERSION}'")

act_channels_list = compute_res.get("channel_results") or []
act_by_name = {c.get("channel_name"): c for c in act_channels_list if isinstance(c, dict)}
if identity_map is not None:
    for channel in expected_channels_full:
        if act_by_name.get(channel["channel_name"], {}).get("entity_key") != channel["entity_key"]:
            hard_failures.append(f"Channel entity_key differs from the input mapping for {channel['channel_name']}")
if len(expected_channels_full) > 1:
    expected_ranking = cross_channel_linear_ranking(
        expected_channels_full, _clean_unit(PLAN.get("x_unit_literal", "")), identity_map, PLAN["x_column"],
    )
    if compute_res.get("cross_channel_linear_ranking") != expected_ranking:
        hard_failures.append("cross_channel_linear_ranking differs from independent recomputation")
expected_deviations = [{"channel_name": ch["channel_name"], **item}
                      for ch in expected_channels_full for item in ch["clause_deviation"]]
if compute_res.get("clause_deviation") != expected_deviations:
    hard_failures.append("clause_deviation differs from the selected rules and independent diagnostics")

# Hysteresis enforcement: no single-pass fitting & discrepancy <= 1e-5
if exp_hyst_diags and compute_res.get("hysteresis_diagnostics") != exp_hyst_diags:
    hard_failures.append("Paired diagnostics differ from independent recomputation")
for hd in exp_hyst_diags:
    if not hd.get("verified_ok"):
        hard_failures.append(
            f"HYSTERESIS_MEAN_MISMATCH: mean column '{hd['mean_col']}' deviates by {hd.get('max_mean_discrepancy')}"
        )
    if hd["load_col"] in act_by_name or hd["unload_col"] in act_by_name:
        hard_failures.append(
            f"HYSTERESIS_SINGLE_PASS_FORBIDDEN: single-pass column '{hd['load_col']}'/'{hd['unload_col']}' appeared in compute_result channel_results"
        )
    if hd["mean_col"] not in act_by_name:
        hard_failures.append(f"HYSTERESIS_SINGLE_PASS_FORBIDDEN: missing mean channel '{hd['mean_col']}' in compute_result")

exp_bundle_nodes = None
if bundle_cfg is not None:
    if compute_res.get("bundle_sha256") != bundle_cfg.get("bundle_sha256"):
        hard_failures.append("bundle_sha256 mismatch in compute_result.json")
    exp_bundle_nodes = compute_bundle_nodes(in_dir / "inputs_staged" if (in_dir / "inputs_staged").is_dir() else in_dir, bundle_cfg, PLAN, expected_channels_full, EXPECTED_VERSION)

expected_grubbs_outliers = []
for exp_ch in expected_channels_full:
    cname = exp_ch["channel_name"]
    exp_gc = exp_ch.get("grubbs_check") or {}
    expected_grubbs_outliers.extend(exp_gc.get("outliers") or [])

    act_ch = act_by_name.get(cname)
    if act_ch is None:
        hard_failures.append(f"Missing channel_results entry for '{cname}'")
        continue
    if act_ch.get("primary_model") != exp_ch["primary_model"]:
        hard_failures.append(
            f"Channel '{cname}' executed wrong model '{act_ch.get('primary_model')}'; plan required '{exp_ch['primary_model']}'"
        )
    if int(act_ch.get("valid_n", -1)) != int(exp_ch["valid_n"]):
        hard_failures.append(f"Channel '{cname}' valid_n mismatch: got {act_ch.get('valid_n')}, expected {exp_ch['valid_n']}")

    exp_pf = exp_ch["primary_fit"]
    act_pf = act_ch.get("primary_fit") or {}
    for key in ("derived_alpha", "derived_alpha_warning"):
        if act_ch.get(key) != exp_ch.get(key):
            hard_failures.append(f"Channel '{cname}' {key} differs from independent recomputation")
    fit_fields = {
        "thin_lens": ("params", "normalized_corrections", "primary_param", "u_a_value"),
        "asymmetric_peak": ("params", "minimum_fitted_value", "smoothing_method", "local_error_summary", "r2", "rmse", "residual_std",
                            "u_a_value", "primary_param", "primary_param_formatted"),
        "piecewise_spline": ("params", "smoothing_method", "local_error_summary", "r2", "rmse", "residual_std", "u_a_value", "local_sensitivity_summary"),
        "exponential_arrhenius": ("model_comparison", "inv_t_curvature", "model_approximation_status",
                                  "model_approximation_warning", "constant_b_same_scale_loocv_rmse",
                                  "quadratic_inv_t_same_scale_loocv_rmse", "inv_t_quadratic_loocv_gain_ratio"),
        "multi_peak_spectrum": ("params", "peaks", "fit_method", *_DOMINANT_PEAK_FIELDS, "peak_area_basis",
                                "primary_value_raw", "primary_unit", "u_a_value", "u_c_unit", "rmse"),
    }.get(exp_ch["primary_model"])
    if fit_fields:
        for key in (*fit_fields, "residuals", "residual_record_ids"):
            if act_pf.get(key) != exp_pf.get(key):
                hard_failures.append(f"Channel '{cname}' {exp_ch['primary_model']} {key} differs from independent recomputation")
    if exp_ch["primary_model"] == "multi_peak_spectrum":
        for key in _DOMINANT_PEAK_FIELDS:
            if act_ch.get(key) != exp_pf[key]:
                hard_failures.append(f"Channel '{cname}' spectral summary {key} differs from independent recomputation")
    if exp_pf.get("status") == "ok":
        if act_pf.get("u_a_unit") != exp_pf.get("u_a_unit"):
            hard_failures.append(f"Channel '{cname}' unit mismatch: got '{act_pf.get('u_a_unit')}', expected '{exp_pf.get('u_a_unit')}'")
        if str(act_pf.get("u_a_unit") or "").strip().lower() == "unit":
            hard_failures.append(f"Channel '{cname}' leaked placeholder 'unit'")
        if exp_ch["primary_model"] == "linear" and exp_ch.get("y_unit_literal") and act_pf.get("u_a_unit") == exp_ch.get("y_unit_literal"):
            hard_failures.append(f"Channel '{cname}' linear slope unit illegally equals bare y_unit '{exp_ch.get('y_unit_literal')}'")

        if exp_pf.get("r2") is not None:
            try:
                if abs(float(act_pf.get("r2")) - float(exp_pf["r2"])) > 0.02:
                    hard_failures.append(f"Channel '{cname}' r2 mismatch: got {act_pf.get('r2')}, expected {exp_pf['r2']:.6f}")
            except Exception:
                hard_failures.append(f"Channel '{cname}' missing numeric r2")
        if exp_pf.get("primary_param") is not None:
            try:
                exp_p = float(exp_pf["primary_param"])
                act_p = float(act_pf.get("primary_param"))
                tol_p = max(1e-4, 0.02 * abs(exp_p))
                if abs(act_p - exp_p) > tol_p:
                    hard_failures.append(f"Channel '{cname}' primary_param mismatch: got {act_p}, expected {exp_p:.6g}")
            except Exception:
                hard_failures.append(f"Channel '{cname}' missing numeric primary_param")

    act_gc = act_ch.get("grubbs_check") or {}
    if act_gc.get("grubbs_target") != exp_gc.get("grubbs_target"):
        hard_failures.append(
            f"Channel '{cname}' grubbs_target mismatch: got '{act_gc.get('grubbs_target')}', expected '{exp_gc.get('grubbs_target')}'"
        )
    if act_ch.get("fit_n") != exp_ch["fit_n"]:
        hard_failures.append(f"Channel '{cname}' fit_n differs from independent recomputation")
    for key in ("sample_size_regime", "critical_value_method", "n", "G", "G_crit", "outliers", "final_test", "group_checks",
                "fit_space", "diagnostic_method", "retained_diagnostics", *_GRUBBS_CAP_FIELDS):
        if act_gc.get(key) != exp_gc.get(key):
            hard_failures.append(f"Channel '{cname}' Grubbs {key} differs from independent recomputation")
    expected_fields = {key: exp_ch[key] for key in ("fit_x_range", "retained_suspect_outliers",
                                                     "sensitivity_comparison", "linear_baseline", "clause_deviation")}
    expected_fields.update({key: exp_ch[key] for key in (
        "outlier_method", "outlier_method_label", "comparison_metric", "comparison_n", "model_comparison",
        "inv_t_curvature", "model_approximation_status", "model_approximation_warning",
        "constant_b_same_scale_loocv_rmse", "quadratic_inv_t_same_scale_loocv_rmse", "inv_t_quadratic_loocv_gain_ratio",
        "smoothing_applied", "smoothing_method", "local_error_summary",
        "input_referred_loocv_rmse", "input_unit", "input_referred_loocv_warning",
    ) if key in exp_ch})
    expected_fields["residual_plot"] = residual_plot_metadata(exp_ch)
    expected_uncertainty = primary_uncertainty(exp_pf, exp_ch.get("external_ledger_uncertainty"))
    expected_fields.update({key: expected_uncertainty[key] for key in (
        "primary_quantity", "u_a", "u_a_value", "u_a_raw", "u_a_basis", "u_b", "u_b_status", "u_c",
        "u_c_raw", "u_c_status", "u_c_basis", "u_c_rounded", "u_c_sig_figs", "uncertainty_basis",
        "u_a_formatted", "u_b_formatted", "u_c_formatted", "u_b_basis",
    )})
    for key, expected in expected_fields.items():
        if key not in act_ch or act_ch[key] != expected:
            hard_failures.append(f"Channel '{cname}' {key} differs from independent recomputation")
    actual_summary = (compute_res.get("grubbs_summary") or {}).get(cname, {})
    if any(actual_summary.get(key) != exp_gc.get(key) for key in _GRUBBS_CAP_FIELDS):
        hard_failures.append(f"Channel '{cname}' Grubbs cap summary differs from independent recomputation")

expected_alphas = channel_alphas(expected_channels_full)
if compute_res.get("derived_alpha", {}) != expected_alphas:
    hard_failures.append("Top-level derived_alpha differs from independent recomputation")

for annotation in compute_res.get("plot_annotations") or []:
    if annotation.get("residual_subplot"):
        name = annotation["channel_name"]
        expected_channel = next((ch for ch in expected_channels_full if ch["channel_name"] == name), None)
        if expected_channel is None or annotation.get("residual_plot") != residual_plot_metadata(expected_channel):
            hard_failures.append(f"Channel '{name}' residual plot axis or title metadata mismatch")

# Independent verification of static & repeat bundle nodes
if exp_bundle_nodes is not None:
    exp_statics = exp_bundle_nodes["static_param_results"]
    act_statics = {s.get("name"): s for s in (compute_res.get("static_param_results") or []) if isinstance(s, dict)}
    for es in exp_statics:
        as_item = act_statics.get(es["name"])
        if as_item is None:
            hard_failures.append(f"Missing static_param_results entry '{es['name']}'")
            continue
        if abs(float(as_item.get("value", 0.0)) - es["value"]) > 1e-9:
            hard_failures.append(f"Static param '{es['name']}' value mismatch")
        if any(as_item.get(key) != es[key] for key in ("u_b", "u_b_status", "uncertainty_basis")):
            hard_failures.append(f"Static param '{es['name']}' u_b mismatch: got {as_item.get('u_b')}, expected {es['u_b']}")
        if as_item.get("u_c_formatted") != es["u_c_formatted"]:
            hard_failures.append(f"Static param '{es['name']}' u_c_formatted mismatch: got '{as_item.get('u_c_formatted')}', expected '{es['u_c_formatted']}'")

    exp_repeats = exp_bundle_nodes["repeat_group_results"]
    act_repeats = {r.get("name"): r for r in (compute_res.get("repeat_group_results") or []) if isinstance(r, dict)}
    for er in exp_repeats:
        expected_grubbs_outliers.extend(er["grubbs_check"].get("outliers") or [])
        ar_item = act_repeats.get(er["name"])
        if ar_item is None:
            hard_failures.append(f"Missing repeat_group_results entry '{er['name']}'")
            continue
        if int(ar_item.get("n", -1)) != er["n"]:
            hard_failures.append(f"Repeat group '{er['name']}' n mismatch: got {ar_item.get('n')}, expected {er['n']}")
        if abs(float(ar_item.get("u_a", -1.0)) - er["u_a"]) > max(1e-9, 0.01 * er["u_a"]):
            hard_failures.append(f"Repeat group '{er['name']}' u_a mismatch")
        if any(ar_item.get(key) != er[key] for key in ("u_b", "u_b_status", "uncertainty_basis")):
            hard_failures.append(f"Repeat group '{er['name']}' u_b mismatch")
        if ar_item.get("u_c_formatted") != er["u_c_formatted"] or ar_item.get("mean_formatted") != er["mean_formatted"]:
            hard_failures.append(f"Repeat group '{er['name']}' formatted value mismatch")
        if (ar_item.get("grubbs_check") or {}).get("grubbs_target") != "repeat_group_values":
            hard_failures.append(f"Repeat group '{er['name']}' missing grubbs_target='repeat_group_values'")

act_u_a = compute_res.get("u_a_entries") or []
expected_ua_cnt = int(PLAN["expected_u_a_count"])
if len(act_u_a) != expected_ua_cnt:
    hard_failures.append(f"u_a_entries length mismatch: got {len(act_u_a)}, expected {expected_ua_cnt}")
else:
    for idx, (exp_u, act_u) in enumerate(zip(expected_u_a, act_u_a)):
        if act_u.get("channel_name") != exp_u["channel_name"] or act_u.get("group_label") != exp_u["group_label"]:
            hard_failures.append(f"u_a_entries[{idx}] identity mismatch: got {act_u.get('channel_name')}/{act_u.get('group_label')}")
            continue
        if str(act_u.get("u_a_unit") or "").strip().lower() in ("", "unit"):
            hard_failures.append(f"u_a_entries[{idx}] has invalid unit '{act_u.get('u_a_unit')}'")
        if exp_u.get("u_a_unit") and act_u.get("u_a_unit") != exp_u.get("u_a_unit"):
            hard_failures.append(f"u_a_entries[{idx}] unit mismatch: got '{act_u.get('u_a_unit')}', expected '{exp_u.get('u_a_unit')}'")
        if exp_u.get("u_a_value") is None and act_u.get("u_a_value") is not None:
            hard_failures.append(f"u_a_entries[{idx}] claims an unavailable Type A uncertainty")
        if exp_u.get("u_a_value") is not None:
            try:
                ev = float(exp_u["u_a_value"])
                av = float(act_u.get("u_a_value"))
                tol_u = max(1e-5, 0.02 * abs(ev))
                if abs(av - ev) > tol_u:
                    hard_failures.append(f"u_a_entries[{idx}] ({exp_u['channel_name']}/{exp_u['group_label']}) value mismatch: got {av}, expected {ev:.6g}")
                if exp_u.get("u_a_formatted") and act_u.get("u_a_formatted") != exp_u.get("u_a_formatted"):
                    hard_failures.append(
                        f"u_a_entries[{idx}] u_a_formatted mismatch: got '{act_u.get('u_a_formatted')}', expected '{exp_u.get('u_a_formatted')}'"
                    )
            except Exception:
                hard_failures.append(f"u_a_entries[{idx}] missing numeric u_a_value")

# Independent verification of Decimal deterministic rounding + external ledger u_B on top-level summary
exp_first = expected_channels_full[0] if identity_map is None else next(
    entry for entry in expected_channels_full if entry["entity_key"] == identity_map["primary_channel_entity_key"]
)
exp_first_pf = exp_first["primary_fit"]
exp_summary = primary_uncertainty(exp_first_pf, exp_first.get("external_ledger_uncertainty"))
exp_u_b_summary = exp_summary["u_b"]

exp_primary_unit = exp_first_pf.get("u_a_unit") or "dimensionless"
if calibration := calibration_summary(PLAN, rows, exp_first, INSTRUMENTS):
    exp_primary_unit, exp_summary = calibration
    exp_u_b_summary = exp_summary["u_b"]
if compute_res.get("missing_metadata_records") != exp_missing_metadata:
    hard_failures.append("Missing metadata records differ from independent recomputation")
for key in ("primary_unit", "u_c_unit", "u_a_unit"):
    actual_unit = compute_res.get(key)
    try:
        same_scale = bool(_clean_unit(actual_unit)) and math.isclose(
            convert_unit_scale(1, actual_unit, exp_primary_unit)[1], 1.0, rel_tol=1e-12,
        )
    except (ValueError, ArithmeticError):
        same_scale = False
    if not same_scale:
        hard_failures.append(f"{key} mismatch: got {actual_unit!r}, expected {exp_primary_unit!r}")

expected_indirect = []
if PLAN.get("static_params"):
    if compute_res.get("static_params") != PLAN["static_params"]:
        hard_failures.append("Explicit static parameters differ from the verified plan")
    expected_indirect = evaluate_static_inputs(PLAN, expected_channels_full, identity_map)
    if compute_res.get("indirect_results") != expected_indirect:
        hard_failures.append("Explicit indirect_results differ from independent recomputation")

for key, expected in exp_summary.items():
    if key not in compute_res or compute_res[key] != expected:
        hard_failures.append(f"{key} differs from independent recomputation")

if INSTRUMENT_POLICY == "external_bundle_ledger" and exp_bundle_nodes is not None:
    exp_any_ub = (
        (exp_u_b_summary or 0) > 0.0
        or any((s["u_b"] or 0) > 0.0 for s in exp_bundle_nodes["static_param_results"])
        or any((r["u_b"] or 0) > 0.0 for r in exp_bundle_nodes["repeat_group_results"])
    )
    if exp_any_ub and not compute_res.get("external_ledger_used"):
        hard_failures.append("Policy violation: external_bundle_ledger must set external_ledger_used=True with nonzero u_B")

expected_exclusions = [outlier for outlier in expected_grubbs_outliers if outlier.get("excluded")]
if compute_res.get("grubbs_exclusions") != expected_exclusions:
    hard_failures.append("Grubbs exclusions differ from independent recomputation")
expected_retained = [record for ch in expected_channels_full for record in
                     _grubbs_retained_records(ch["channel_name"], ch["grubbs_check"])]
if compute_res.get("grubbs_retained") != expected_retained:
    hard_failures.append("Grubbs retained observations differ from independent recomputation")

# Verify top-level Grubbs outlier summary consistency
act_outliers = compute_res.get("grubbs_outliers") or []
exp_outlier_keys = sorted((str(o.get("channel_name")), str(o.get("label"))) for o in expected_grubbs_outliers)
act_outlier_keys = sorted((str(o.get("channel_name")), str(o.get("label"))) for o in act_outliers if isinstance(o, dict))
if exp_outlier_keys != act_outlier_keys:
    hard_failures.append(f"Grubbs outlier mismatch: got {act_outlier_keys}, expected {exp_outlier_keys}")
elif act_outliers != expected_grubbs_outliers:
    hard_failures.append("Grubbs outlier statistics or exclusion flags differ from independent recomputation")

# Verify chart annotations (no R²=1.0000 and no generic parameter/value axes)
for ann in (compute_res.get("plot_annotations") or []):
    r2b = str(ann.get("r2_badge") or "")
    ttl = str(ann.get("title") or "")
    xl = str(ann.get("xlabel") or "").strip().lower()
    yl = str(ann.get("ylabel") or "").strip().lower()
    if "R²=1.0000" in r2b or "R²=1.0000" in ttl:
        hard_failures.append(f"Low-precision plot label 'R²=1.0000' found on channel '{ann.get('channel_name')}'")
    if xl in ("parameter", "value", "x") or yl in ("parameter", "value", "y"):
        hard_failures.append(f"Generic axis label found on channel '{ann.get('channel_name')}': xlabel='{xl}', ylabel='{yl}'")

annotations = {ann["channel_name"]: ann for ann in compute_res.get("plot_annotations") or []}
spectrum_plot = any(ch["primary_model"] == "multi_peak_spectrum" for ch in expected_channels_full)
for channel in expected_channels_full:
    if channel["primary_fit"]["status"] != "ok":
        continue
    ann = annotations.get(channel["channel_name"], {})
    filename = ann.get("residual_plot_file") or ""
    if (
        not ann.get("residual_subplot") or
        (spectrum_plot and filename != "fit_residuals.png") or
        not re.fullmatch(r"fit_residuals(?:_panel(?:_[0-9]+)?)?\.png", filename) or
        filename not in (compute_res.get("plot_files") or []) or
        not (out_dir / filename).is_file()
    ):
        hard_failures.append(f"Missing residual subplot for channel '{channel['channel_name']}'")

if compute_res.get("glyph_warnings"):
    hard_failures.append(f"Glyph missing warnings recorded during plotting: {compute_res.get('glyph_warnings')}")

if not plot_path.exists() or plot_path.stat().st_size < 1024:
    hard_failures.append("Plot fit_residuals.png missing or too small")
standardized_path = out_dir / "standardized_residuals.png"
has_standardized_plot = standardized_path.is_file() and standardized_path.stat().st_size > 0
if (not has_standardized_plot
        or compute_res.get("standardized_residual_plot") != {"kind": "standardized", "file": standardized_path.name}
        or compute_res.get("residual_plot") != {"kind": "raw", "file": plot_path.name}):
    hard_failures.append("Missing residual plot artifact or inconsistent raw/standardized plot metadata")

if not report_path.exists():
    hard_failures.append("report_draft.md missing")
else:
    rpt = report_path.read_text(encoding="utf-8")
    if not versioned_report:
        hard_failures.extend(verify_residual_and_ranking_claims(rpt, compute_res, has_standardized_plot=has_standardized_plot))
        hard_failures.extend(heterogeneous_rmse_claims(rpt, act_channels_list))
        hard_failures.extend(report_outlier_method_conflicts(rpt, act_channels_list))
    if PLAN["experiment_type"] == "multi_sensor_thermometry":
        for name, alpha in expected_alphas.items():
            rendered = f"{alpha['formatted']} {alpha['unit']}"
            if not any(name in line and rendered in line for line in rpt.splitlines()):
                hard_failures.append(f"Report omits the verified RTD alpha for '{name}'")
    if "fit_residuals.png" not in rpt:
        hard_failures.append("report_draft.md does not reference fit_residuals.png")
    if "V3-CL-" not in rpt and EXPECTED_VERSION.startswith("3"):
        hard_failures.append("report_draft.md missing [V3-CL-*] citations")
    if contains_secret(rpt):
        hard_failures.append("Security violation: secret leaked in report_draft.md")
    if not versioned_report:
        for exp_ch in expected_channels_full:
            if exp_ch["channel_name"] not in rpt:
                hard_failures.append(f"report_draft.md omits channel '{exp_ch['channel_name']}'")
    if exp_bundle_nodes is not None:
        for sp in exp_bundle_nodes["static_param_results"]:
            if sp["name"] not in rpt:
                hard_failures.append(f"report_draft.md omits static parameter '{sp['name']}'")
        for rg in exp_bundle_nodes["repeat_group_results"]:
            if rg["name"] not in rpt:
                hard_failures.append(f"report_draft.md omits repeat group '{rg['name']}'")
        if INSTRUMENT_POLICY == "external_bundle_ledger" and "未计入仪器台账" in rpt:
            hard_failures.append("Contradictory prose: external_bundle_ledger report falsely claims 未计入仪器台账")
    if PLAN["experiment_type"] == "generic_physics" and "Mode: Generic Physics (Statistical & Integrity Audit)" not in rpt:
        hard_failures.append("report_draft.md missing generic_physics mode header")
    if INSTRUMENT_POLICY == "data_only_no_ledger":
        if not any(tok in rpt for tok in ("无仪器台账", "未计入仪器台账", "data_only_no_ledger")):
            hard_failures.append("Policy violation: missing data_only_no_ledger u_B disclosure")
        contradictory_phrases = (
            "未检测到 device_id 为空",
            "未检测到 `device_id` 为空",
            "device_id 无缺失",
            "所有样本均包含 device_id",
            "所有记录均包含 `device_id`",
        )
        for bad_phrase in contradictory_phrases:
            if bad_phrase in rpt:
                hard_failures.append(f"Contradictory data_only_no_ledger prose in report_draft.md: '{bad_phrase}'")

# Independent SymPy re-verification of indirect formulas & variance budget
exp_indirect_results = []
if PLAN.get("indirect_formulas"):
    exp_static_list = exp_bundle_nodes["static_param_results"] if exp_bundle_nodes else []
    exp_repeat_list = exp_bundle_nodes["repeat_group_results"] if exp_bundle_nodes else []
    exp_indirect_results = evaluate_indirect_formulas_sympy(
        PLAN,
        expected_channels_full,
        exp_static_list,
        exp_repeat_list,
    )
    act_indirect_list = compute_res.get("indirect_formula_results") or []
    if len(act_indirect_list) != len(exp_indirect_results):
        hard_failures.append(
            f"indirect_formula_results length mismatch: got {len(act_indirect_list)}, expected {len(exp_indirect_results)}"
        )
    else:
        for exp_ind, act_ind in zip(exp_indirect_results, act_indirect_list):
            fid = exp_ind["formula_id"]
            ev = float(exp_ind["target_value_raw"])
            av = float(act_ind.get("target_value_raw") or 0.0)
            if abs(av - ev) > max(1e-9, 1e-6 * abs(ev)):
                hard_failures.append(f"IndirectFormula '{fid}' target_value_raw mismatch: got {av}, expected {ev}")
            if any(exp_ind.get(k) != act_ind.get(k) for k in exp_ind):
                hard_failures.append(f"IndirectFormula '{fid}' budget differs from independent recomputation")
            if exp_ind["target_u_c_raw"] is None:
                continue
            euc = float(exp_ind["target_u_c_raw"])
            auc = float(act_ind.get("target_u_c_raw") or 0.0)
            if abs(auc - euc) > max(1e-9, 1e-6 * abs(euc)):
                hard_failures.append(f"IndirectFormula '{fid}' target_u_c_raw mismatch: got {auc}, expected {euc}")
            wsum = float(act_ind.get("variance_weight_sum_pct") or 0.0)
            if abs(wsum - exp_ind["variance_weight_sum_pct"]) > 1e-3:
                hard_failures.append(f"IndirectFormula '{fid}' variance weights sum {wsum} != 100%")
            exp_sci = exp_ind["scientific_result"]["formatted_scientific"]
            act_sci = (act_ind.get("scientific_result") or {}).get("formatted_scientific")
            if act_sci != exp_sci:
                hard_failures.append(f"IndirectFormula '{fid}' scientific_result mismatch: got '{act_sci}', expected '{exp_sci}'")
            exp_pds = exp_ind["partial_derivatives"]
            act_pds = act_ind.get("partial_derivatives") or []
            if len(act_pds) != len(exp_pds):
                hard_failures.append(f"IndirectFormula '{fid}' partial_derivatives count mismatch")
            else:
                for epd, apd in zip(exp_pds, act_pds):
                    if epd["symbol"] != apd.get("symbol"):
                        hard_failures.append(f"IndirectFormula '{fid}' partial symbol mismatch")
                    else:
                        ew = float(epd["variance_weight_pct"])
                        aw = float(apd.get("variance_weight_pct") or 0.0)
                        if abs(aw - ew) > 1e-3:
                            hard_failures.append(
                                f"IndirectFormula '{fid}' variance weight for '{epd['symbol']}' mismatch: got {aw}, expected {ew}"
                            )
            if report_path.exists():
                rpt_ind = report_path.read_text(encoding="utf-8")
                if exp_sci not in rpt_ind:
                    hard_failures.append(f"report_draft.md omits verified indirect scientific result '{exp_sci}'")
                for cs in exp_ind.get("constants_disclosed") or []:
                    if str(cs["symbol"]) not in rpt_ind:
                        hard_failures.append(f"report_draft.md omits constant disclosure '{cs['symbol']}'")

checks = {
    "result_units": {key: compute_res.get(key) for key in ("primary_unit", "u_c_unit", "u_a_unit")},
    "plan_sha256": PLAN_SHA256,
    "verified_channel_count": len(expected_channels_full),
    "verified_derived_alpha": expected_alphas,
    "verified_u_a_count": len(expected_u_a),
    "verified_static_count": len(exp_bundle_nodes["static_param_results"]) if exp_bundle_nodes else 0,
    "verified_repeat_group_count": len(exp_bundle_nodes["repeat_group_results"]) if exp_bundle_nodes else 0,
    "verified_indirect_formula_count": len(exp_indirect_results),
    "expected_primary_formatted": exp_summary["primary_value_formatted"],
    "expected_u_b": exp_u_b_summary,
    "expected_u_c_formatted": exp_summary["u_c_formatted"],
    "verified_indirect_uncertainty": {item["symbol"]: {key: item[key] for key in ("u_b_status", "u_c_status", "u_c_formatted", "unit")}
                                      for item in expected_indirect},
    "expected_indirect_scientific": (
        exp_indirect_results[0]["scientific_result"]["formatted_scientific"]
        if exp_indirect_results
        else None
    ),
    # The legacy action list contains only rows that the recomputation actually removed.
    "expected_grubbs_outliers": sorted((o["channel_name"], o["label"]) for o in expected_exclusions),
    "verified_grubbs_exclusions": expected_exclusions,
    "verified_grubbs_retained": expected_retained,
    "grubbs_retention": {
        ch["channel_name"]: {key: ch["grubbs_check"][key] for key in _GRUBBS_CAP_FIELDS}
        for ch in expected_channels_full if ch["grubbs_check"].get("remaining_residual_warning")
    },
    "plot_exists": plot_path.exists(),
    "glyph_warnings": compute_res.get("glyph_warnings", []),
}
print(json.dumps({"status": "ok", "hard_failures": hard_failures, "checks": checks}, ensure_ascii=False))
"""


def evaluate_expansion(plan, channel_results, identity_map, scale_value, combine, formatter):
    container = plan["static_params"]["beta_glass"]
    correction, scale, _ = scale_value(container["value"], container["unit"], "1/K")
    ub = container["u_b"] * scale if container.get("u_b") is not None else None
    results = []
    for channel in channel_results:
        fit = channel["primary_fit"]
        symbol = "beta_" + channel["channel_name"].split(" ")[0].removeprefix("fraction_")
        value = fit["slope"] + correction
        ua = fit["slope_stderr"]
        combined = combine(ua, ub, formatter, value)
        results.append({
            "channel_name": channel["channel_name"], "symbol": symbol, "unit": "1/K",
            "formula": "beta_apparent + beta_glass", "value_raw": value, "u_a": ua, "u_b": ub,
            "u_b_status": "evaluated" if ub is not None else "not_evaluated", **combined,
            "apparent_coefficient": fit["slope"], "temperature_range_K": channel["fit_x_range"],
            "glass_correction": correction, "shared_variance": ub**2 if ub is not None else None,
            **({"entity_key": "derived:" + symbol, "channel_entity_key": channel["entity_key"],
                "depends_on": [channel["entity_key"], "input:beta_glass"]} if identity_map is not None else {}),
        })
    return results


def fit_coordinate_model(rows, labels, formatter):
    readings = conjugates(rows, verify=True)
    estimate = fit_thin_lens(readings)
    focus = estimate.focal_length
    fmt = formatter(focus, estimate.standard_uncertainty)
    residuals, scores = [], []
    for row, x, y in zip(readings, estimate.adjusted_object_distances, estimate.adjusted_image_distances, strict=True):
        u, v, a, b, c = row.differences()
        residuals.append(v-focus*u/(u-focus))
        dx = -(focus/(x-focus))**2
        variance = (a+c)*dx*dx + (b+c) - c*(1+dx)**2
        scores.append(((v-y)-dx*(u-x))/math.sqrt(variance))
    return {
        "model": "thin_lens", "status": "ok", "valid_n": len(rows), "primary_param": focus,
        "primary_param_formatted": fmt["value_formatted"], "u_a_value": estimate.standard_uncertainty,
        "u_a_formatted": fmt["uncertainty_formatted"], "u_a_sig_figs": fmt["sig_figs"], "u_a_unit": "m",
        "u_a_basis": "Generalized orthogonal fit with supplied Type A coordinate standard errors",
        "residuals": residuals, "residual_record_ids": labels, "normalized_corrections": scores,
        "params": {"chi_squared": estimate.chi_squared, "dof": estimate.dof,
                   "adjusted_u": list(estimate.adjusted_object_distances),
                   "adjusted_v": list(estimate.adjusted_image_distances)},
    }, {"applicable": False, "diagnostic_method": "coordinate_residuals", "n": len(rows), "outliers": [],
        "grubbs_target": "not_applicable", "fit_space": "raw_coordinates"}


def _math_runtime_for(plan: AnalysisPlan, *, audit: bool = False, versioned: bool = False) -> str:
    models = {model for channel in plan.channel_plans for model in (channel.primary_model, channel.comparison_model)}
    diagnostics = inspect.getsource(curvature)
    if "exponential_arrhenius" not in models:
        diagnostics = diagnostics.split("\ndef arrhenius_comparison(", 1)[0]
    helpers = _SHARED_MATH_HELPERS
    if audit and not plan.builtin_fast_path:
        first_unused = "calibration_summary" if plan.experiment_type == "multi_sensor_thermometry" else "prepare_thermometry_rows"
        helpers = helpers[:helpers.index(f"def {first_unused}(")] + helpers[helpers.index("def primary_uncertainty("):]
        diagnostics = diagnostics[:diagnostics.index("def curvature_features(")] + diagnostics[diagnostics.index("def residual_sign_pattern("):]
    if not plan.indirect_formulas:
        helpers = helpers[:helpers.index("def format_scientific_with_uncertainty(")] + helpers[helpers.index("def _read_rows_with_delim("):]
    if (audit or plan.template_sha256) and not models.intersection({"polynomial_deg2", "polynomial_deg3"}):
        start = helpers.index('    if model_name in ("polynomial_deg2", "polynomial_deg3"):')
        end = helpers.index('    if model_name == "exponential_arrhenius":', start)
        helpers = helpers[:start] + helpers[end:]
    for model, following in (
        ("exponential_arrhenius", "exponential_decay_growth"),
        ("exponential_decay_growth", "power_law"),
        ("power_law", "piecewise_spline"),
    ):
        if model not in models:
            start = helpers.index(f'    if model_name == "{model}":')
            end = helpers.index(f'    if model_name == "{following}":', start)
            helpers = helpers[:start] + helpers[end:]
    if (audit or plan.template_sha256) and "piecewise_spline" not in models:
        start = helpers.index('    if model_name == "piecewise_spline":')
        end = helpers.index("    # summary_stats", start)
        helpers = helpers[:start] + helpers[end:]
    for model, start, end in (
        ("damped_sinusoid", "def _damped_curve(", "def _smooth_local_knots("),
        ("asymmetric_peak", "def _fit_asymmetric_peak(", "def fit_channel_model("),
    ):
        if model not in models:
            helpers = helpers[:helpers.index(start)] + helpers[helpers.index(end):]
    runtime = (helpers + diagnostics + "\n"
               + "\n".join(inspect.getsource(helper) for helper in (
                   temperature_scale, derive_rtd_alpha, combined_uncertainty_fields, local_prediction_errors,
                   outlier_clause_deviations, output_units_homogeneous,
               )))
    if plan.indirect_formulas:
        runtime += _INDIRECT_RUNTIME[_INDIRECT_RUNTIME.index("def evaluate_indirect_formulas_sympy("):] if (
            plan.template_sha256 and not plan.static_params
        ) else _INDIRECT_RUNTIME
    elif plan.experiment_type == "liquid_expansion":
        runtime += "\n" + inspect.getsource(evaluate_expansion)
        runtime += """
def evaluate_static_inputs(plan, channels, mapping):
    return evaluate_expansion(plan, channels, mapping, convert_unit_scale, combined_uncertainty_fields,
                              format_value_with_uncertainty)
"""
    elif plan.static_params:
        parameters = _INDIRECT_RUNTIME.split("\ndef evaluate_indirect_formulas_sympy(", 1)[0]
        if plan.experiment_type != "damped_pendulum_g":
            # Only the registered viscous-damping model needs the covariance correction.
            parameters = parameters[:parameters.index("    if corrected:")] + parameters[parameters.index("    g = float("):]
            parameters = parameters[:parameters.index("    if corrected:")] + parameters[parameters.index("    u_b_g = "):]
        runtime += parameters
    if plan.static_params and plan.experiment_type != "liquid_expansion":
        runtime += "\nevaluate_static_inputs = evaluate_explicit_pendulum_length\n"
    if plan.dataset_bundle is not None:
        runtime += _BUNDLE_RUNTIME
    if "multi_peak_spectrum" in models:
        runtime += SPECTRUM_RUNTIME
    if "thin_lens" in models:
        runtime += "\nfrom dataclasses import dataclass\nfrom statistics import median\n"
        runtime += "\n".join(inspect.getsource(fn) for fn in (
            raw_coordinates.ConjugateReading, raw_coordinates.ConjugateFit, raw_coordinates.fit_thin_lens,
            raw_coordinates.conjugates, fit_coordinate_model,
        ))
    if versioned:
        helpers = [identity.validate_entity_mapping, identity.load_runtime_identity, identity.primary_entity_key]
        if "multi_peak_spectrum" in models:
            helpers.extend((identity.identity_digest, identity.match_spectral_peaks))
        if "linear" in models and len(plan.channel_plans) >= 2:
            helpers.append(comparable_linear_groups)
        runtime += "\nimport hashlib\n" + "\n".join(inspect.getsource(helper) for helper in helpers)
    return runtime


def _template_runtime(source: str, plan: AnalysisPlan) -> str:
    """Drop unreferenced helper definitions in the self-contained bundle script."""
    tree = ast.parse(source)
    if len(plan.channel_plans) == 1:
        tree.body = [n for n in tree.body if not (isinstance(n, ast.If) and ast.unparse(n.test) in {
            "len(channel_results_full) > 1", "len(expected_channels_full) > 1",
        })]
    while True:
        references = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        kept = [n for n in tree.body if not isinstance(n, ast.FunctionDef) or n.name in references]
        if len(kept) == len(tree.body):
            break
        tree.body = kept
    return ast.unparse(tree) + "\n"


def _portable_source(source: str) -> str:
    """For large scripts, leave room for the sandbox preamble without altering Python tokens."""
    if len(source.encode("utf-8")) < 128_000:
        return source
    lines = {
        token.start[0] for token in tokenize.generate_tokens(StringIO(source).readline)
        if token.type == tokenize.COMMENT and not token.line[:token.start[1]].strip()
    }
    return "".join(line for number, line in enumerate(StringIO(source), 1) if number not in lines)


def build_analysis_plan_compute_script(
    dataset_filename: str,
    plan: AnalysisPlan,
    expected_version: str,
    instrument_policy: str,
    dynamic_spec: dict[str, Any] | None = None,
    *, instruments: dict[str, Any] | None = None, rule_bundle: dict[str, Any] | None = None, versioned: bool = False,
) -> str:
    """Build deterministic Docker compute script adhering to AnalysisPlan & CJK multi-subplot layout."""
    portable_plan = plan.model_dump(mode="json")
    if bundle := portable_plan.get("dataset_bundle"):
        bundle["root_dir"] = "inputs_staged"
        for table in bundle["tables"]:
            table["staged_filename"] = table.get("staged_filename") or table["source_path"].replace("\\\\", "/").split("/")[-1]
            table["source_path"] = table["staged_filename"]
    body = (
        _COMPUTE_BODY
        .replace("__DATASET_FILE__", json.dumps(dataset_filename))
        .replace("__PLAN_JSON_STR__", json.dumps(json.dumps(portable_plan, ensure_ascii=False)))
        .replace("__PLAN_SHA256__", json.dumps(plan.compute_sha256()))
        .replace("__VERSIONED_REPORT__", repr(versioned))
        .replace("__EXPECTED_VERSION__", json.dumps(str(expected_version).lstrip("vV")))
        .replace("__INSTRUMENT_POLICY__", json.dumps(instrument_policy))
        .replace("__INSTRUMENTS_STR__", json.dumps(json.dumps(instruments or {}, ensure_ascii=False)))
        .replace("__DYNAMIC_SPEC_STR__", json.dumps(json.dumps(dynamic_spec or {}, ensure_ascii=False)))
        .replace("__OUTLIER_PRESCRIPTIONS__", json.dumps(json.dumps(outlier_prescriptions(rule_bundle or {}))))
    )
    if plan.template_sha256 and not plan.builtin_fast_path:
        body = body.replace("rows, PLAN, missing_metadata = prepare_calibration_rows(raw_rows, PLAN, INSTRUMENT_POLICY)",
                            "rows, missing_metadata = raw_rows, []")
        body = body[:body.index("if calibration := calibration_summary(")] + body[body.index(
            "if identity_map is not None:", body.index("if calibration := calibration_summary(")
        ):]
    source = _math_runtime_for(plan, versioned=versioned) + body
    return _template_runtime(source, plan) if plan.template_sha256 else _portable_source(source)


def build_analysis_plan_audit_script(
    dataset_filename: str,
    plan: AnalysisPlan,
    expected_version: str,
    instrument_policy: str,
    dynamic_spec: dict[str, Any] | None = None,
    *, instruments: dict[str, Any] | None = None, versioned: bool = False,
) -> str:
    """Build deterministic independent Docker verifier following AnalysisPlan per channel & per group."""
    template = _AUDIT_BODY
    if not plan.builtin_fast_path:
        start = template.index("if calibration := calibration_summary(")
        end = template.index('if compute_res.get("missing_metadata_records")', start)
        template = template[:start] + template[end:]
        if plan.experiment_type != "multi_sensor_thermometry":
            template = template.replace(
                "rows, PLAN, exp_missing_metadata = prepare_calibration_rows(raw_rows, PLAN, INSTRUMENT_POLICY)",
                "rows, exp_missing_metadata = raw_rows, []",
            )
    if plan.dataset_bundle is None:
        start = template.index("# Independent verification of static & repeat bundle nodes")
        end = template.index("act_u_a =", start)
        template = template[:start] + template[end:]
    if not plan.indirect_formulas:
        start = template.index('if PLAN.get("indirect_formulas"):', template.index("exp_indirect_results = []"))
        end = template.index("checks = {", start)
        template = template[:start] + template[end:]
    body = (
        template
        .replace("__DATASET_FILE__", json.dumps(dataset_filename))
        .replace("__PLAN_JSON_STR__", json.dumps(json.dumps(plan.model_dump(mode="json"), ensure_ascii=False)))
        .replace("__PLAN_SHA256__", json.dumps(plan.compute_sha256()))
        .replace("__VERSIONED_REPORT__", repr(versioned))
        .replace("__EXPECTED_VERSION__", json.dumps(str(expected_version).lstrip("vV")))
        .replace("__INSTRUMENT_POLICY__", json.dumps(instrument_policy))
        .replace("__INSTRUMENTS_STR__", json.dumps(json.dumps(instruments or {}, ensure_ascii=False)))
    )
    legacy_checks = (
        report_sentences, affirmative_mentions, channel_mentions, scoped_report_sentences, raw_residual_plot_mislabeled,
        markdown_report_rows, combined_uncertainty_records, report_combined_uncertainty_conflicts,
        verify_residual_and_ranking_claims, report_outlier_method_conflicts, heterogeneous_rmse_claims,
    )
    verification = "\n".join(inspect.getsource(helper) for helper in (
        outlier_prescriptions, *(() if versioned else legacy_checks),
    ))
    source = inspect.getsource(secrets) + _math_runtime_for(plan, audit=True, versioned=versioned) + verification + "\n" + body
    return _template_runtime(source, plan) if plan.template_sha256 else _portable_source(source)
