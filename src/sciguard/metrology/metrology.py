"""Pure-stdlib metrology unit algebra and deterministic V3 uncertainty rounding."""

from __future__ import annotations

import math
import re
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from typing import Any


def _clean_unit(raw: str) -> str:
    cleaned = str(raw or "").strip()
    if cleaned.lower() == "unit":
        return ""
    return cleaned


def _group_unit(unit: str) -> str:
    return f"({unit})" if re.search(r"[\s/*^·⋅•×⁰¹²³⁴⁵⁶⁷⁸⁹]", unit) else unit


def _divide_units(numerator: str, denominator: str, power: int = 1) -> str:
    exponent = f"^{power}" if power != 1 else ""
    return f"{_group_unit(numerator)}/{_group_unit(denominator)}{exponent}"


def combined_uncertainty_fields(u_a, u_b, formatter, value):
    u_c = math.hypot(u_a, u_b) if u_a is not None and u_b is not None else None
    formatted = formatter(value, u_c) if u_c is not None else {}
    return {
        "u_c": u_c, "u_c_raw": u_c,
        "u_c_status": "evaluated" if u_c is not None else "not_evaluated",
        "u_c_basis": (
            "sqrt(u_A^2 + u_B^2)" if u_c is not None
            else "not evaluated (u_B not evaluated; missing instrument ledger)" if u_b is None
            else "not evaluated (u_A not evaluated)"
        ),
        "u_c_formatted": formatted.get("uncertainty_formatted"),
        "u_c_rounded": formatted.get("uncertainty_rounded"),
        "u_c_sig_figs": formatted.get("sig_figs"),
    }


def local_prediction_errors(xs, observed, predicted, labels, unit):
    points = [(float(x), float(y), float(p), label)
              for x, y, p, label in zip(xs, observed, predicted, labels) if math.isfinite(p)]
    if not points:
        return None
    largest = max(points, key=lambda row: abs(row[2] - row[1]))
    relative = [(100 * ((p - y) / abs(y)), (x, y, p, label))
                for x, y, p, label in points if y and math.isfinite(100 * ((p - y) / abs(y)))]
    signed, worst = max(relative, key=lambda item: abs(item[0])) if relative else (None, largest)
    return {
        "max_abs_error": abs(largest[2] - largest[1]), "unit": unit or "dimensionless",
        "max_abs_error_x": largest[0], "max_abs_error_record_id": largest[3],
        "max_rel_error_pct": abs(signed) if signed is not None else None,
        "worst_point_x": worst[0], "worst_point_observed_y": worst[1], "worst_point_predicted_y": worst[2],
        "worst_point_record_id": worst[3], "signed_rel_error_pct": signed,
        "zero_observed_count": sum(y == 0 for _, y, _, _ in points),
    }


def report_sentences(text):
    plain = re.sub(r"[`*$]", "", text)
    return re.split(r"[\n。；;!?！？]+|(?<!\bvs)(?<=\.)\s+", plain, flags=re.IGNORECASE)


def affirmative_mentions(pattern, sentence):
    """Return target spans whose own clause asserts the target."""
    negation = (
        r"并非|不是|未(?:使用|执行|采用|应用)|不(?:使用|执行|采用|应用|用于|应|能|可|宜|再|是)|"
        r"勿|避免|而非|替代|取代|区别于|不同于|偏离|非\s*$|非(?=\s*(?:双侧|标准化|Grubbs|格拉布斯))|"
        r"\b(?:not|no|never|neither|rather\s+than|instead\s+of|replaces?|(?:clause[_ -])?deviat(?:es?|ion)\s+from|departing\s+from|"
        r"unlike|different\s+from|avoid|without)\b|\bnon\s*[-‑–]"
    )
    for match in re.finditer(pattern, sentence, re.IGNORECASE):
        # Commas, table cells, and a new affirmative clause reset a prior negation.
        prefix = re.split(r"[,，、|]|\b(?:but|however)\b(?!\s+not)|但是|但(?=实际|仍|采用|使用)|却", sentence[:match.start()],
                          flags=re.IGNORECASE)[-1]
        if not re.search(negation, prefix, re.IGNORECASE):
            yield match


def channel_mentions(text, names):
    if not names:
        return set()
    aliases = {name.casefold(): name for name in names}
    stems = {}
    for name in names:
        stem = name.partition("/")[0].casefold()
        if stem != name.casefold():
            stems.setdefault(stem, []).append(name)
    aliases.update({stem: matches[0] for stem, matches in stems.items() if len(matches) == 1 and stem not in aliases})
    pattern = "|".join(re.escape(key) for key in sorted(aliases, key=len, reverse=True))
    return {aliases[match.group().casefold()] for match in re.finditer(
        rf"(?<![a-z0-9_])(?:{pattern})(?![a-z0-9_])", text, re.IGNORECASE,
    )}


def scoped_report_sentences(report, names):
    """Bind prose to explicit channel names, table rows, or the current Markdown section."""
    headings = {}
    for line in report.splitlines():
        explicit = channel_mentions(line, names)
        heading = re.match(r"^\s*(#{1,6})\s+", line)
        if heading:
            level = len(heading[1])
            headings = {depth: owners for depth, owners in headings.items() if depth < level}
            if len(explicit) == 1:
                headings[level] = explicit
        table_row = line.lstrip().startswith("|")
        inherited = next(reversed(headings.values()), set()) if not table_row else set()
        for sentence in report_sentences(line):
            owners = channel_mentions(sentence, names)
            if len(owners) > 1 and not table_row:
                current = set()
                for clause in re.split(r"[,，、]|\b(?:whereas|while)\b|而(?=\s*[A-Za-z])", sentence):
                    current = channel_mentions(clause, names) or current
                    yield clause, current
            else:
                yield sentence, owners or (explicit if len(explicit) == 1 else inherited)


def cross_space_r2_claim(text):
    log_r2 = r"(?:r2_log|(?:arrhenius_|exp_)?log_r2|fit_space_r2|(?:log|fit[ -]space|对数(?:空间|尺度)?|拟合空间)\s*(?:\([^)]{1,30}\)\s*)?r\s*(?:\^?2|²))"
    raw_r2 = r"(?:linear_r2|raw(?:_scale)?_r2|(?<![\w_])r2(?![\w_])|(?:raw|linear|original(?:[ -]scale)?|原始(?:尺度|空间)?|线性)\s*(?:\([^)]{1,30}\)\s*)?r\s*(?:\^?2|²))"
    compare = r"(?:[<>]|exceed\w*|greater|higher|lower|versus|\bvs\b|优于|高于|低于|大于|小于|超过)"
    pattern = rf"(?:{log_r2}.{{0,90}}?{compare}.{{0,90}}?{raw_r2}|{raw_r2}.{{0,90}}?{compare}.{{0,90}}?{log_r2})"
    return any(any(affirmative_mentions(pattern, sentence)) for sentence in report_sentences(text))


def markdown_report_rows(report):
    """Yield each line with its Markdown table headers and cells when applicable."""
    headers = ()
    lines = report.splitlines()
    for i, line in enumerate(lines):
        cells = [re.sub(r"[`*$]", "", cell.strip()) for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        if headers and len(cells) > 1:
            if not all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                yield line, headers, cells
        elif len(cells) > 1 and i + 1 < len(lines) and re.fullmatch(r"\s*\|?\s*:?-+:?(?:\s*\|\s*:?-+:?)+\s*\|?\s*", lines[i + 1]):
            headers = tuple(cells)
        else:
            headers = ()
            yield line, (), []


def report_outlier_method_conflicts(report, channels):
    names = {str(channel["channel_name"]): channel for channel in channels if channel.get("channel_name")}
    diagnostics = [name for name, channel in names.items()
                   if channel.get("outlier_method") not in {None, "two_sided_grubbs", "not_applicable"}]
    conflicts = set()
    unscoped = False
    grubbs = r"(?<!\w)(?:two_sided_)?grubbs(?!\w)|格拉布斯"
    filtered = []
    for line, headers, cells in markdown_report_rows(report):
        if cells and any(re.search(r"\bactual\b|实际(?:执行)?方法", header, re.IGNORECASE) and cell
                         for header, cell in zip(headers, cells)):
            cells = ["" if re.search(r"\b(?:prescribed|clause|original method)\b|规定方法|条款规定|原定方法|V3-CL-02",
                                     header, re.IGNORECASE) else cell for header, cell in zip(headers, cells)] + cells[len(headers):]
        filtered.append("| " + " | ".join(cells) + " |" if cells else line)
    for sentence, owners in scoped_report_sentences("\n".join(filtered), names):
        for target in affirmative_mentions(grubbs, sentence):
            prefix = re.split(r"[,，|]", sentence[:target.start()])[-1]
            suffix = re.split(r"[,，|]", sentence[target.end():])[0]
            clause = prefix + target.group() + suffix
            if re.search(r"(?:\bprescribed\s+(?:method\s*(?:(?:is|was)\s+|[:：]\s*)?)?(?:two.sided\s+)?|规定方法(?:为|是)?\s*[:：]?\s*|"
                         r"条款(?:原)?规定(?:的方法)?(?:是|为)\s*)$", prefix, re.IGNORECASE) or re.search(
                r"\b(?:clause|rule)\s+(?:prescribes|requires)\b|repeat.group|重复(?:组|测量)", clause, re.IGNORECASE,
            ) or re.match(r"\s*(?:test\s+)?(?:(?:was|is)\s+(?:not\s+|replaced\s+by)|(?:检验)?\s*(?:未使用|未执行|被替代))",
                          suffix, re.IGNORECASE):
                continue
            if sentence.lstrip().startswith("|") or re.search(
                r"two.sided|appl(?:ied|ies|y)|used?|performed|test|诊断|检验|采用|使用|逐次剔除", clause, re.IGNORECASE,
            ):
                if owners:
                    conflicts.update(owners.intersection(diagnostics))
                elif len(names) == 1 or re.search(r"all channels|each channel|各通道|所有通道", sentence, re.IGNORECASE):
                    conflicts.update(diagnostics)
                elif diagnostics:
                    unscoped = True
    failures = [f"{name}: report claims Grubbs, actual method is {names[name].get('outlier_method_label') or names[name]['outlier_method']}."
                for name in sorted(conflicts)]
    if unscoped:
        failures.append("Report claims Grubbs without specifying the channels. Check the actual channel methods.")
    return failures


def outlier_prescriptions(bundle):
    """Extract only method identifiers from the selected rule bundle."""
    def method(value):
        label = str(value or "").strip()
        if re.search(r"grubbs|格拉布斯", label, re.IGNORECASE):
            return "two_sided_grubbs"
        return label

    default = method((bundle.get("compute_requirements") or {}).get("outlier_method"))
    prescribed = {}
    for clause in bundle.get("clauses") or []:
        clause_id = clause.get("clause_id")
        summary = " ".join(str(clause.get(key) or "") for key in ("rule_summary", "title", "text"))
        selected = method(clause.get("prescribed_method") or clause.get("outlier_method"))
        if not selected and method(summary) == "two_sided_grubbs":
            selected = "two_sided_grubbs"
        if clause_id and (selected or (clause_id == "V3-CL-02" and default)):
            prescribed[clause_id] = selected or default
    if re.search(r"(?im)^#+[^\n]*\[V3-CL-02\][^\n]*(?:Grubbs|格拉布斯)", str(bundle.get("active_rule_body", ""))):
        prescribed.setdefault("V3-CL-02", "two_sided_grubbs")
    if default and not prescribed:
        prescribed["V3-CL-02"] = default
    return dict(sorted(prescribed.items()))


def outlier_clause_deviations(prescriptions, actual_method, fit_space):
    if actual_method in (None, "not_applicable"):
        return []
    if actual_method == "local_smoothing_screen":
        rationale = ("非参数曲线没有参数回归的残差结构。局部平滑筛查按各点对预测的影响评估偏差，"
                     "并保留需要复核的观测。")
    elif actual_method == "two_sided_grubbs":
        rationale = "重复测量组使用同一输入条件下的原始观测，按组内中心和样本标准差进行双侧筛查。"
    else:
        rationale = "回归残差的杠杆值 h_ii 不等，学生化残差按各点杠杆校正，Bonferroni 控制多点筛查的整体错误率。"
        if actual_method == "internally_studentized_jacobian_residual_bonferroni":
            rationale += "非线性拟合以局部 Jacobian 估算杠杆和残差尺度。"
        if fit_space == "ln(y)":
            rationale += "模型在 ln(y) 空间拟合，诊断也在该空间执行。"
    return [{"clause_id": clause_id, "prescribed_method": prescribed, "actual_method": actual_method,
             "deviation_status": "documented_deviation", "rationale": rationale}
            for clause_id, prescribed in prescriptions.items() if actual_method != prescribed]


def temperature_scale(unit):
    literal = str(unit or "").strip().casefold()
    if literal in {"c", "℃", "°c", "degc", "celsius"}:
        return "C"
    if literal in {"k", "kelvin"}:
        return "K"
    return None


def derive_rtd_alpha(fit, xs, x_unit):
    """Propagate the fitted slope and the resistance at the physical Celsius zero."""
    scale = temperature_scale(x_unit)
    if scale is None:
        return None, "RTD alpha requires a Celsius or Kelvin temperature axis."
    zero = 273.15 if scale == "K" else 0.0
    slope, intercept = fit["slope"], fit["intercept"]
    r0 = slope * zero + intercept
    resistance_scale = max(abs(slope * x + intercept) for x in (min(xs), max(xs)))
    if not math.isfinite(r0) or r0 <= max(1e-30, 1e-12 * resistance_scale):
        return None, "RTD alpha unavailable because fitted R_0 at 0 °C is nonpositive or near zero."

    mean_x = math.fsum(xs) / len(xs)
    spread = math.hypot(*(x - mean_x for x in xs)) / math.sqrt(len(xs))
    offset = zero - mean_x
    u_m = fit["slope_stderr"]
    r0_stderr = u_m * math.hypot(spread, offset)
    covariance = offset * u_m ** 2
    alpha = slope / r0
    # Evaluate the same covariance quadratic form in centered coordinates to avoid
    # division by m and cancellation between the variance and covariance terms.
    u_alpha = u_m / r0 * math.hypot(1 - alpha * offset, alpha * spread)
    if not all(map(math.isfinite, (alpha, u_alpha, r0_stderr, covariance))):
        return None, "RTD alpha unavailable because the OLS covariance propagation is non-finite."
    return {
        "symbol": "alpha", "formula": "m / R_0", "unit": "℃^-1",
        "value_raw": alpha, "u_a_raw": u_alpha,
        "r0_value": r0, "r0_stderr": r0_stderr, "slope_stderr": u_m,
        "slope_r0_covariance": covariance,
        "basis": f"OLS covariance of slope and R_0 evaluated at 0 °C ({zero:g} {scale}); Type A [V3-CL-05]",
    }, None


def derive_parameter_unit(
    model_name: str,
    x_unit: str = "",
    y_unit: str = "",
    role: str = "primary",
) -> tuple[str, list[str]]:
    """Derive deterministic parameter unit and missing-unit warnings without 'unit' placeholders."""
    xu = _clean_unit(x_unit)
    yu = _clean_unit(y_unit)
    m = str(model_name or "").strip()
    r = str(role or "primary").strip()

    power = {"linear": 1, "polynomial_deg2": 2, "polynomial_deg3": 3}.get(m)
    if m == "piecewise_spline" and r in {"primary", "sensitivity"}:
        power = 1
    if power is not None:
        unit = _divide_units(yu or "1", xu or "(x_unit_unknown)", power)
        warnings = []
        if not xu:
            warnings.append(f"Missing x_unit for {m}; derived '{unit}'.")
        if not yu:
            warnings.append(f"Missing y_unit for {m}; using a dimensionless numerator.")
        return unit, warnings

    if m == "exponential_arrhenius":
        return "K", []

    if m == "exponential_decay_growth":
        if xu:
            return _divide_units("1", xu), []
        return "1/(x_unit_unknown)", ["Missing x_unit for exponential_decay_growth rate parameter."]

    if m == "power_law":
        return "dimensionless", []

    if m == "thin_lens":
        return "m", []
    if m == "damped_sinusoid":
        return (xu, []) if xu else ("", ["Missing x_unit for damped_sinusoid period."])
    if m == "multi_peak_spectrum":
        return xu or "dimensionless", []

    if m in {
        "asymmetric_peak",
        "piecewise_spline",
        "summary_stats",
        "repeat_group_sample_sem",
    }:
        if yu:
            return yu, []
        return "dimensionless", []

    if yu and xu:
        return _divide_units(yu, xu), []
    if yu:
        return yu, []
    return "dimensionless", []


def format_value_with_uncertainty(value: float, uncertainty: float) -> dict[str, Any]:
    """Deterministically round uncertainty (V3 rule) and align primary value via Decimal.

    Rules:
    - If leading digit of uncertainty is 1 or 2 -> keep 2 significant figures; else 1 sig fig.
    - Round uncertainty UP (ceiling) to that significant place.
    - Align value using ROUND_HALF_UP to the same last decimal digit as the rounded uncertainty,
      preserving trailing zeros in fixed-decimal formatted strings.
    """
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


def format_scientific_with_uncertainty(
    value: float,
    uncertainty: float,
    unit: str = "",
) -> dict[str, Any]:
    """Deterministically format extreme-scale quantity with V3 uncertainty rules in scientific notation."""
    u_is_valid = math.isfinite(uncertainty) and uncertainty > 0.0
    v_raw = float(value) if math.isfinite(value) else 0.0
    d_v = Decimal(f"{v_raw:.12g}")

    if not u_is_valid:
        exp = d_v.adjusted() if d_v != 0 else 0
        m_v = d_v.scaleb(-exp)
        v_str = f"{m_v:.3f}"
        unit_sfx = f" {unit.strip()}" if str(unit or "").strip() else ""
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
            "unit": str(unit or "").strip(),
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

    if v_dec != 0:
        common_exp = v_dec.adjusted()
    else:
        common_exp = u_dec.adjusted()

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
            dec_places = -quant_exp
            vf = f"{v_dec:.{dec_places}f}"
            uf = f"{u_dec:.{dec_places}f}"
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


# Atomic units: symbol -> (Decimal scale to SI, SI symbol powers, SI base dimensions)
_UNIT_ATOM_SPECS: dict[str, tuple[Decimal, dict[str, int], dict[str, int]]] = {
    # Length
    "km": (Decimal("1e3"), {"m": 1}, {"m": 1}),
    "m": (Decimal(1), {"m": 1}, {"m": 1}),
    "dm": (Decimal("1e-1"), {"m": 1}, {"m": 1}),
    "cm": (Decimal("1e-2"), {"m": 1}, {"m": 1}),
    "mm": (Decimal("1e-3"), {"m": 1}, {"m": 1}),
    "um": (Decimal("1e-6"), {"m": 1}, {"m": 1}),
    "nm": (Decimal("1e-9"), {"m": 1}, {"m": 1}),
    # Volume
    "L": (Decimal("1e-3"), {"m": 3}, {"m": 3}),
    "mL": (Decimal("1e-6"), {"m": 3}, {"m": 3}),
    "uL": (Decimal("1e-9"), {"m": 3}, {"m": 3}),
    # Mass
    "kg": (Decimal(1), {"kg": 1}, {"kg": 1}),
    "g": (Decimal("1e-3"), {"kg": 1}, {"kg": 1}),
    "mg": (Decimal("1e-6"), {"kg": 1}, {"kg": 1}),
    "ug": (Decimal("1e-9"), {"kg": 1}, {"kg": 1}),
    # Time
    "s": (Decimal(1), {"s": 1}, {"s": 1}),
    "ms": (Decimal("1e-3"), {"s": 1}, {"s": 1}),
    "us": (Decimal("1e-6"), {"s": 1}, {"s": 1}),
    "ns": (Decimal("1e-9"), {"s": 1}, {"s": 1}),
    "min": (Decimal(60), {"s": 1}, {"s": 1}),
    "h": (Decimal(3600), {"s": 1}, {"s": 1}),
    # Current
    "A": (Decimal(1), {"A": 1}, {"A": 1}),
    "mA": (Decimal("1e-3"), {"A": 1}, {"A": 1}),
    "uA": (Decimal("1e-6"), {"A": 1}, {"A": 1}),
    # Temperature
    "K": (Decimal(1), {"K": 1}, {"K": 1}),
    "C": (Decimal(1), {"K": 1}, {"K": 1}),
    # Voltage
    "kV": (Decimal("1e3"), {"V": 1}, {"kg": 1, "m": 2, "s": -3, "A": -1}),
    "V": (Decimal(1), {"V": 1}, {"kg": 1, "m": 2, "s": -3, "A": -1}),
    "mV": (Decimal("1e-3"), {"V": 1}, {"kg": 1, "m": 2, "s": -3, "A": -1}),
    "uV": (Decimal("1e-6"), {"V": 1}, {"kg": 1, "m": 2, "s": -3, "A": -1}),
    # Resistance
    "MOhm": (Decimal("1e6"), {"Ohm": 1}, {"kg": 1, "m": 2, "s": -3, "A": -2}),
    "kOhm": (Decimal("1e3"), {"Ohm": 1}, {"kg": 1, "m": 2, "s": -3, "A": -2}),
    "Ohm": (Decimal(1), {"Ohm": 1}, {"kg": 1, "m": 2, "s": -3, "A": -2}),
    "mOhm": (Decimal("1e-3"), {"Ohm": 1}, {"kg": 1, "m": 2, "s": -3, "A": -2}),
    # Capacitance
    "F": (Decimal(1), {"F": 1}, {"kg": -1, "m": -2, "s": 4, "A": 2}),
    "mF": (Decimal("1e-3"), {"F": 1}, {"kg": -1, "m": -2, "s": 4, "A": 2}),
    "uF": (Decimal("1e-6"), {"F": 1}, {"kg": -1, "m": -2, "s": 4, "A": 2}),
    "nF": (Decimal("1e-9"), {"F": 1}, {"kg": -1, "m": -2, "s": 4, "A": 2}),
    "pF": (Decimal("1e-12"), {"F": 1}, {"kg": -1, "m": -2, "s": 4, "A": 2}),
    # Magnetic flux density
    "T": (Decimal(1), {"T": 1}, {"kg": 1, "s": -2, "A": -1}),
    "mT": (Decimal("1e-3"), {"T": 1}, {"kg": 1, "s": -2, "A": -1}),
    "uT": (Decimal("1e-6"), {"T": 1}, {"kg": 1, "s": -2, "A": -1}),
    # Frequency
    "THz": (Decimal("1e12"), {"Hz": 1}, {"s": -1}),
    "GHz": (Decimal("1e9"), {"Hz": 1}, {"s": -1}),
    "MHz": (Decimal("1e6"), {"Hz": 1}, {"s": -1}),
    "kHz": (Decimal("1e3"), {"Hz": 1}, {"s": -1}),
    "Hz": (Decimal(1), {"Hz": 1}, {"s": -1}),
    # Force
    "kN": (Decimal("1e3"), {"N": 1}, {"kg": 1, "m": 1, "s": -2}),
    "N": (Decimal(1), {"N": 1}, {"kg": 1, "m": 1, "s": -2}),
    "mN": (Decimal("1e-3"), {"N": 1}, {"kg": 1, "m": 1, "s": -2}),
    # Pressure / viscosity base
    "GPa": (Decimal("1e9"), {"Pa": 1}, {"kg": 1, "m": -1, "s": -2}),
    "MPa": (Decimal("1e6"), {"Pa": 1}, {"kg": 1, "m": -1, "s": -2}),
    "kPa": (Decimal("1e3"), {"Pa": 1}, {"kg": 1, "m": -1, "s": -2}),
    "Pa": (Decimal(1), {"Pa": 1}, {"kg": 1, "m": -1, "s": -2}),
    "mPa": (Decimal("1e-3"), {"Pa": 1}, {"kg": 1, "m": -1, "s": -2}),
    # Energy
    "kJ": (Decimal("1e3"), {"J": 1}, {"kg": 1, "m": 2, "s": -2}),
    "J": (Decimal(1), {"J": 1}, {"kg": 1, "m": 2, "s": -2}),
    "mJ": (Decimal("1e-3"), {"J": 1}, {"kg": 1, "m": 2, "s": -2}),
    # Power
    "kW": (Decimal("1e3"), {"W": 1}, {"kg": 1, "m": 2, "s": -3}),
    "W": (Decimal(1), {"W": 1}, {"kg": 1, "m": 2, "s": -3}),
    "mW": (Decimal("1e-3"), {"W": 1}, {"kg": 1, "m": 2, "s": -3}),
    # Angle
    "rad": (Decimal(1), {"rad": 1}, {"rad": 1}),
    "deg": (Decimal("0.01745329251994329576923690768"), {"rad": 1}, {"rad": 1}),
}

_SUPERSCRIPT_TRANS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")


def _strip_outer_balanced_parens(expr: str) -> str:
    s = expr.strip()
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


def canonicalize_unit_symbol(unit_str: str) -> str:
    """Normalize equivalent physical unit symbols to canonical form."""
    u = _strip_outer_balanced_parens(str(unit_str or ""))
    if not u or u.lower() == "unit":
        return ""
    if u in {"℃", "°C", "°c"} or u.lower() in {"c", "degc", "celsius"}:
        return "C"
    if u.lower() in {"k", "kelvin"}:
        return "K"
    if u in {"°", "deg"} or u.lower() in {"deg", "degree", "degrees"}:
        return "deg"
    if u in {"Ω", "Ω"} or u.lower() in {"ohm", "ohms"}:
        return "Ohm"
    if u in {"kΩ", "kΩ", "KΩ", "KΩ"} or u.lower() in {"kohm", "kohms"}:
        return "kOhm"
    if u in {"MΩ", "MΩ"} or u.lower() in {"mohm_mega"} or u == "MOhm":
        return "MOhm"
    if u in {"mΩ", "mΩ", "mOhm"} or u.lower() == "mohm":
        return "mOhm"
    if u in {"μm", "µm", "um"}:
        return "um"
    if u in {"μg", "µg", "ug"}:
        return "ug"
    if u in {"μV", "µV", "uV"}:
        return "uV"
    if u in {"μA", "µA", "uA"}:
        return "uA"
    if u in {"μs", "µs", "us"}:
        return "us"
    if u in {"μF", "µF", "uF"}:
        return "uF"
    if u in {"μT", "µT", "uT"}:
        return "uT"
    if u in {"mL", "ml"}:
        return "mL"
    if u in {"μL", "µL", "μl", "µl", "uL", "ul"}:
        return "uL"
    if u in {"L", "l"}:
        return "L"
    if u.lower() in {"m", "dm", "cm", "mm", "nm", "km", "kg", "g", "mg", "s", "ms", "ns", "min", "h", "rad"}:
        return u.lower()
    return u


def _preprocess_unit_expr(unit_str: str) -> str:
    s = _strip_outer_balanced_parens(str(unit_str or ""))
    s = s.replace("℃", "C").replace("°C", "C").replace("°c", "C")
    s = s.replace("°", "deg")
    s = s.replace("μ", "u").replace("µ", "u").replace("Ω", "Ohm").replace("Ω", "Ohm")
    s = re.sub(
        r"[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+",
        lambda m: "^" + m.group(0).translate(_SUPERSCRIPT_TRANS),
        s,
    )
    s = re.sub(r"\^+", "^", s)
    s = s.replace("·", "*").replace("⋅", "*").replace("•", "*").replace("×", "*")
    s = re.sub(r"(?<=[A-Za-z0-9_)])\s+(?=[A-Za-z_(])", "*", s)
    s = re.sub(r"\s+", "", s)
    return _strip_outer_balanced_parens(s)


def _tokenize_unit_expr(expr: str) -> list[str]:
    tokens = re.findall(r"\*\*|\^|\*|/|\(|\)|-?\d+|[A-Za-z_]+", expr)
    joined = "".join(tokens)
    if joined != expr:
        raise ValueError(f"UNIT_SYNTAX_INVALID: '{expr}'")
    return tokens


def _parse_unit_to_si_components(unit_str: str) -> tuple[Decimal, dict[str, int], dict[str, int]]:
    """Parse a simple or compound unit expression into (scale_to_SI, base_dims, si_symbol_powers)."""
    cleaned = _preprocess_unit_expr(unit_str)
    if not cleaned or cleaned.lower() in {"dimensionless", "1", "无量纲", "unit"}:
        return Decimal(1), {}, {}

    tokens = _tokenize_unit_expr(cleaned)
    pos = 0

    def _merge_pow(
        target: dict[str, int],
        src: dict[str, int],
        power: int,
    ) -> None:
        for k, v in src.items():
            nv = target.get(k, 0) + v * power
            if nv == 0:
                target.pop(k, None)
            else:
                target[k] = nv

    def _parse_expr() -> tuple[Decimal, dict[str, int], dict[str, int]]:
        nonlocal pos
        scale, dims, syms = _parse_factor()
        while pos < len(tokens) and tokens[pos] in {"*", "/"}:
            op = tokens[pos]
            pos += 1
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

    def _parse_factor() -> tuple[Decimal, dict[str, int], dict[str, int]]:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError(f"UNIT_SYNTAX_INVALID: unexpected end of '{unit_str}'")
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            scale, dims, syms = _parse_expr()
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError(f"UNIT_SYNTAX_INVALID: unmatched '(' in '{unit_str}'")
            pos += 1
        elif tok == "1":
            pos += 1
            scale, dims, syms = Decimal(1), {}, {}
        else:
            pos += 1
            atom = canonicalize_unit_symbol(tok)
            if atom not in _UNIT_ATOM_SPECS:
                raise ValueError(f"UNIT_UNRECOGNIZED: '{tok}' in '{unit_str}'")
            a_scale, a_si_syms, a_dims = _UNIT_ATOM_SPECS[atom]
            scale = a_scale
            dims = dict(a_dims)
            syms = dict(a_si_syms)

        exp_val = 1
        if pos < len(tokens) and tokens[pos] in {"^", "**"}:
            pos += 1
            if pos >= len(tokens):
                raise ValueError(f"UNIT_SYNTAX_INVALID: missing exponent in '{unit_str}'")
            try:
                exp_val = int(tokens[pos])
            except ValueError as exc:
                raise ValueError(f"UNIT_SYNTAX_INVALID: non-integer exponent '{tokens[pos]}' in '{unit_str}'") from exc
            pos += 1

        if exp_val != 1:
            if exp_val >= 0:
                scale = scale ** exp_val
            else:
                scale = Decimal(1) / (scale ** (-exp_val))
            dims = {k: v * exp_val for k, v in dims.items() if v * exp_val != 0}
            syms = {k: v * exp_val for k, v in syms.items() if v * exp_val != 0}
        return scale, dims, syms

    out_scale, out_dims, out_syms = _parse_expr()
    if pos != len(tokens):
        raise ValueError(f"UNIT_SYNTAX_INVALID: trailing tokens in '{unit_str}'")
    return out_scale, out_dims, out_syms


def _format_si_symbol_map(syms: dict[str, int]) -> str:
    if not syms:
        return "dimensionless"
    num = [(k, v) for k, v in syms.items() if v > 0]
    den = [(k, -v) for k, v in syms.items() if v < 0]

    def _fmt_part(items: list[tuple[str, int]]) -> str:
        return "*".join(f"{k}^{p}" if p != 1 else k for k, p in items)

    num_str = _fmt_part(num) if num else "1"
    if not den:
        return num_str
    den_str = _fmt_part(den)
    if len(den) > 1:
        return f"{num_str}/({den_str})"
    return f"{num_str}/{den_str}"


def normalize_unit_to_si(unit_str: str) -> tuple[float, str, str | None]:
    """Normalize a simple or compound unit into SI base/derived symbol with exact scale factor."""
    raw = str(unit_str or "").strip()
    if not raw or raw.lower() == "unit":
        return 1.0, "", None
    scale_dec, _, syms = _parse_unit_to_si_components(raw)
    si_unit = _format_si_symbol_map(syms)
    factor = float(scale_dec)
    canon_raw = canonicalize_unit_symbol(_preprocess_unit_expr(raw))
    if canon_raw == si_unit and factor == 1.0:
        return 1.0, si_unit, None
    note = f"Normalized unit '{raw}' -> SI '{si_unit}' (factor={factor:g})"
    return factor, si_unit, note


def convert_unit_scale(value: float, from_unit: str, to_unit: str) -> tuple[float, float, str | None]:
    """Scale numeric quantity across compatible simple or compound SI units, or raise on mismatch."""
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
    if ratio == Decimal(1) and fu_canon == tu_canon:
        return float(value), 1.0, "identity_same_unit"
    return (
        float(value) * factor,
        factor,
        f"Converted unit '{from_unit}' -> '{to_unit}' (factor={factor:g})",
    )


def compute_type_b_uncertainty(
    delta_inst: float,
    distribution: str = "uniform",
    k_factor: float | None = None,
) -> tuple[float, str]:
    """Compute Type B standard uncertainty u_B from instrument maximum permissible error."""
    delta = abs(float(delta_inst))
    dist = str(distribution or "uniform").strip().lower()
    if k_factor is not None and math.isfinite(float(k_factor)) and float(k_factor) > 0.0:
        kf = float(k_factor)
        return delta / kf, f"{delta:g}/{kf:g} ({dist or 'custom_k'})"
    if dist in {"normal", "gaussian"}:
        return delta / 2.0, f"{delta:g}/2 (normal k=2)"
    if dist in {"normal_k3", "3sigma"}:
        return delta / 3.0, f"{delta:g}/3 (normal k=3)"
    if dist in {"triangular", "tri"}:
        return delta / math.sqrt(6.0), f"{delta:g}/sqrt(6) (triangular)"
    return delta / math.sqrt(3.0), f"{delta:g}/sqrt(3) (uniform)"


def compute_ols_slope_u_b(
    xs: list[float],
    u_b_y: float,
    is_hysteresis_mean: bool = False,
) -> tuple[float, str]:
    """Propagate reading Type B uncertainty u_B(y) to OLS linear slope u_B(k) = u_B(y) / sqrt(S_xx)."""
    if u_b_y <= 0.0 or not math.isfinite(u_b_y) or len(xs) < 2:
        return 0.0, "zero_sxx_or_ub"
    mean_x = sum(xs) / len(xs)
    s_xx = sum((float(x) - mean_x) ** 2 for x in xs)
    if s_xx <= 1e-30:
        return 0.0, "zero_sxx_or_ub"
    u_b_slope = float(u_b_y) / math.sqrt(s_xx)
    if is_hysteresis_mean:
        basis = (
            f"u_B(y)/sqrt(S_xx) with correlated-instrument conservative mean policy "
            f"(u_B(y)={u_b_y:.6g}, S_xx={s_xx:.6g})"
        )
    else:
        basis = f"u_B(y)/sqrt(S_xx) (u_B(y)={u_b_y:.6g}, S_xx={s_xx:.6g})"
    return u_b_slope, basis


GRUBBS_REPORT_DETAIL_LIMIT = 10


def grubbs_report_examples(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(records) <= GRUBBS_REPORT_DETAIL_LIMIT:
        return records
    return sorted(records, key=lambda record: -abs(float(record.get("G") or 0)))[:5]


def format_grubbs_exclusion_disclosure(exclusions: list[dict[str, Any]]) -> str:
    """Render the V3-CL-02 evidence table shared by reporting and audit."""
    lines = [
        "## Outlier exclusions and recomputation [V3-CL-02]",
        "",
        "The results use the retained observations after exclusion and retesting.",
        "",
        "| Channel | Record ID | n | Statistic | Critical value | Reason |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    examples = grubbs_report_examples(exclusions)
    for exclusion in examples:
        cells = [str(exclusion[key]).replace("|", r"\|").replace("\n", " ").replace("\r", " ")
                 for key in ("channel_name", "label", "n", "G", "G_crit", "reason")]
        lines.append("| " + " | ".join(cells) + " |")
    if len(examples) < len(exclusions):
        lines.extend(["", (f"Showing {len(examples)} of {len(exclusions)} exclusions by absolute statistic. "
                           "Full records are in [compute_result.json](compute_result.json) (`grubbs_exclusions`).")])
    return "\n".join(lines)


def format_grubbs_retention_disclosure(retained: list[dict[str, Any]]) -> str:
    """Format the diagnostics that leave observations in the fitted sample."""
    lines = ["## Significant residuals retained", ""]
    for record in grubbs_report_examples(retained):
        lines.append(
            f"- {record['channel_name']} / {record['label']} (statistic {record['G']}, critical value {record['G_crit']}). "
            f"{record['reason']}"
        )
    if len(retained) > GRUBBS_REPORT_DETAIL_LIMIT:
        lines.append("\nFull retention evidence is in [compute_result.json](compute_result.json) (`grubbs_retained`).")
    return "\n".join(lines)


def output_units_homogeneous(channels):
    units = {canonicalize_unit_symbol(ch.get("y_unit_literal", "")) for ch in channels}
    return len(units) <= 1


def comparable_linear_groups(channels, x_column, input_unit, metadata):
    """Partition linear channels by input scale and the actual leave-one-out folds."""
    signatures = {}
    for channel in channels:
        key = channel["entity_key"]
        spec = metadata.get(key, {})
        domain = tuple(sorted(channel["observed_x"]))
        folds = tuple(sorted(zip(channel["px"], channel["fit_record_ids"])))
        signature = (
            spec.get("measurand", x_column), spec.get("input_unit", input_unit), domain,
            (spec.get("cv_split", "leave_one_out"), folds),
        )
        signatures.setdefault(signature, []).append(channel)
    checks = dict(zip(
        ("same_measurand", "unified_input_unit", "comparable_validation_domain", "consistent_cv_split"),
        (len({signature[i] for signature in signatures}) <= 1 for i in range(4)),
    ))
    reasons = [check for check, holds in checks.items() if not holds]
    groups = []
    for (measurand, unit, domain, split), members in signatures.items():
        comparable = bool(measurand and unit == input_unit and split[0] == "leave_one_out")
        entries = [{
            "entity_key": item["entity_key"], "channel": item["channel_name"],
            "output_unit": item["y_unit_literal"], "input_referred_loocv_rmse": item.get("input_referred_loocv_rmse"),
        } for item in sorted(members, key=lambda item: item["entity_key"])]
        rankable = [entry for entry in entries if entry["input_referred_loocv_rmse"] is not None]
        groups.append({
            "measurand": measurand, "input_unit": unit, "validation_count": len(domain),
            "validation_range": [domain[0], domain[-1]] if domain else None,
            "cv_split": split[0], "channels": entries,
            "ranked_channels": sorted(rankable, key=lambda item: (item["input_referred_loocv_rmse"], item["entity_key"]))
            if comparable and len(rankable) >= 2 else [],
            "reasons": reasons + ([] if comparable else ["input_scale_or_cv_split_unverified"]),
        })
    groups.sort(key=lambda group: (-group["validation_count"], group["channels"][0]["entity_key"]))
    return checks, groups


def heterogeneous_rmse_claims(report, channels):
    linear = [ch for ch in channels if ch.get("primary_model") == "linear"]
    if output_units_homogeneous(linear):
        return []
    names = {ch["channel_name"] for ch in linear}
    input_basis = r"input[ _-]referred|equivalent input|反算|等效输入"
    output_basis = r"(?:output|response|same[ _-]scale|raw)[ _-]*(?:loocv[ _-]*)?rmse|输出(?:端|量纲)?\s*(?:loocv\s*)?rmse|同尺度\s*(?:loocv\s*)?rmse"
    comparison = r"best\s+linear|(?:lowest|smallest|least)\s+.{0,30}rmse|最佳线性|最优线性|最低|最小|rank(?:s|ed|ing)?|排名"
    for sentence in report_sentences(report):
        names_in_sentence = channel_mentions(sentence, names)
        unit_comparison = len({canonicalize_unit_symbol(ch.get("y_unit_literal", "")) for ch in linear
                               if ch["channel_name"] in names_in_sentence}) > 1
        if re.search(input_basis, sentence, re.IGNORECASE) and not any(affirmative_mentions(output_basis, sentence)):
            continue
        if (any(affirmative_mentions(comparison, sentence)) and (
                any(affirmative_mentions(output_basis, sentence))
                or (not re.search(input_basis, sentence, re.IGNORECASE) and any(affirmative_mentions(r"\brmse\b|(?<=同尺度)rmse", sentence)))
        )) or (unit_comparison and any(affirmative_mentions(r"\brmse\b", sentence))
               and not re.search(input_basis, sentence, re.IGNORECASE)
               and any(affirmative_mentions(r"[<>]|lower|higher|smaller|低于|高于|小于|大于", sentence))):
            return ["Report compares output RMSE across heterogeneous output units. Use common-domain input-referred LOOCV RMSE."]
    return []


def raw_residual_plot_mislabeled(report, has_standardized_plot):
    """Match a label attached to a figure or a reference to the sole residual figure."""
    raw = r"fit_residuals(?:_panel(?:_\d+)?)?\.png|原量纲(?:残差)?图|原始残差图|\braw residual plot\b"
    if not has_standardized_plot:
        raw += r"|(?<!standardized )(?<!standardised )\bresidual (?:plot|figure)\b|(?<!标准化)残差图"
    label = r"(?:\bdimensionless\s+|无量纲\s*)?(?:\bstandardi[sz]ed[ -]+residuals?\b|标准化残差)"
    following = (r"\s*(?:(?:figure|plot)\s+)?(?:[（(:：]\s*|"
                 r"(?:is|are|shows?|displays?|presents?|contains?)\s+(?:(?:the|an?)\s+)?|(?:为|是|展示|显示|含|呈现)\s*)?")
    preceding = (r"\s*(?:plots?|figures?|图)?\s*(?:\]\(\s*|[（(:：]\s*|"
                 r"(?:are\s+|is\s+)?(?:shown\s+|displayed\s+|provided\s+)?(?:in|at)\s+|(?:见|参见|位于)\s*)")
    coordinated = r"(?:\braw(?:\s+residuals?)?|\b(?:fit|fitted|fitting)\s+residuals?|拟合残差|原始残差)\s*(?:,\s*)?(?:and|与|及|和|、)\s*$"
    caption = rf"\s*(?:#+\s*)?(?:the\s+)?{label}\s*(?:plot|figure|图)\s*[:：.]?\s*"
    for sentence in report_sentences(report):
        for figure in re.finditer(raw, sentence, re.IGNORECASE):
            after = sentence[figure.end():]
            if any(re.fullmatch(following, after[:match.start()], re.IGNORECASE)
                   for match in affirmative_mentions(label, after)):
                return True
            before = sentence[:figure.start()]
            if any(re.fullmatch(preceding, before[match.end():], re.IGNORECASE)
                   and not re.search(coordinated, before[:match.start()], re.IGNORECASE)
                   for match in affirmative_mentions(label, before)):
                return True
        if not has_standardized_plot and re.fullmatch(caption, sentence, re.IGNORECASE):
            return True
    return False


def combined_uncertainty_records(result):
    """List output quantities with their own uncertainty records."""
    primary = result.get("derived_primary") or {}
    main = (result.get("primary_quantity"), primary.get("symbol"), primary.get("quantity"))
    if result.get("primary_quantity") == "period":
        main += ("T", "周期", "omega", "ω", "角频率")
    yield "main", (*main, "primary", "main", "主量", "主拟合量"), result, False
    channels = result.get("channel_results") or []
    alphas = dict(result.get("derived_alpha") or {})
    for ch in channels:
        name = ch["channel_name"]
        yield name, (name,), ch, False
        if alpha := ch.get("derived_alpha"):
            alphas[name] = alpha
    for name, alpha in alphas.items():
        yield f"{name} alpha", ("α", "alpha", "温度系数"), alpha, False
    indirect = result.get("indirect_results") or []
    for item in indirect:
        generic = ("derived coefficient", "derived quantity") if len(indirect) == 1 else ()
        yield item["symbol"], (item["symbol"], item.get("name"), *generic), item, False
    for item in result.get("indirect_formula_results") or []:
        yield item["target_symbol"], (item["target_symbol"], item.get("target_name")), item, True


def report_combined_uncertainty_conflicts(report, result):
    statuses = {}
    for name, labels, record, propagated in combined_uncertainty_records(result):
        unavailable = "not_evaluated" in (record.get("u_b_status"), record.get("u_c_status"))
        if name == "main":
            main_unavailable = unavailable
        if propagated:
            value = record.get("target_u_c_raw")
        else:
            value = record.get("u_c_raw", record.get("u_c")) if record.get("u_b") is not None else None
        evaluated = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
        for alias in filter(None, labels):
            statuses.setdefault(alias.casefold(), []).append(unavailable or not evaluated)

    aliases = {alias for alias, flags in statuses.items() if alias and (len(alias) > 1 or alias not in {"t", "ω"})}
    uc = r"(?:\bu_?(?:\{c\}|c)(?:_(?:raw|formatted|rounded))?(?![a-z0-9_])|合成(?:标准)?不确定度|combined (?:standard )?uncertainty)"
    assigned = r"[+−±-]?\s*(?:\d|\.\d)|u_?(?:\{a\}|a)(?![a-z0-9_])"
    quantity_label = rf"{uc}(?:\s*\(([^)]+)\))?"
    claim = rf"{quantity_label}\s*(?:(?:=|为|置为|[:：]|\bis\b)\s*(?:{assigned})|已评估|\b(?:has been |was |is )evaluated\b)"
    sections = {}
    contrast = r"\||\b(?:while|whereas|but)\b|但(?:是)?|而(?=\s*(?:主|派生|[A-Za-zαω]))"
    clause_break = r"[,，]"

    def mentions(context):
        # Variables on the right of a formula are inputs to its reported quantity.
        context = re.sub(r"=\s*[\w.\\]+(?:\s*[*×/^+−-]+\s*[\w.\\]+)+", " ", context)
        owners = channel_mentions(context, aliases)
        if "t" in statuses and re.search(r"(?<![a-zA-Z0-9_])T(?![a-zA-Z0-9_])", context):
            owners.add("t")
        return owners

    def check(qualifier, context):
        owners = channel_mentions(qualifier, statuses) if qualifier else set()
        if not owners:
            clauses = re.split(clause_break, context, flags=re.IGNORECASE)
            owners = mentions(clauses[-1])
            for prior in reversed(clauses[:-1]):
                if owners:
                    break
                # A preceding formula introduces the quantity on its left-hand side.
                owners = mentions(prior.partition("=")[0])
        if not owners and sections:
            owners = next(reversed(sections.values()))
        return any(any(statuses[owner]) for owner in owners) if owners else main_unavailable

    for line, headers, cells in markdown_report_rows(report):
        if heading := re.match(r"^\s*(#{1,6})\s+", line):
            level = len(heading[1])
            sections = {depth: owners for depth, owners in sections.items() if depth < level}
            if owners := mentions(line):
                sections[level] = owners
        if cells:
            owner = cells[0] if mentions(cells[0]) else " ".join(cells[:2])
            for header, cell in zip(headers, cells):
                label = re.match(quantity_label, header, re.IGNORECASE)
                if label and re.match(assigned, cell, re.IGNORECASE) and check(label[1], owner):
                    return ["Report assigns an evaluated combined uncertainty with an unevaluated component."]
            if len(cells) > 1 and re.match(uc, cells[0], re.IGNORECASE):
                line = f"{cells[0]} = {cells[1]}"
        for sentence in report_sentences(line):
            for match in affirmative_mentions(claim, sentence):
                context = re.split(contrast, sentence[:match.start()], flags=re.IGNORECASE)[-1]
                if check(match[1], context):
                    return ["Report assigns an evaluated combined uncertainty with an unevaluated component."]
    return []


def verify_residual_and_ranking_claims(report: str, result: dict, *, has_standardized_plot: bool | None = None) -> list[str]:
    """Check named report superlatives against the computed linear baselines."""
    failures = []
    channels = result.get("channel_results") or []
    if has_standardized_plot is None:
        has_standardized_plot = (result.get("standardized_residual_plot") or {}).get("kind") == "standardized"
    if ((result.get("residual_plot") or {}).get("kind") == "raw"
        or any((ch.get("residual_plot") or {}).get("kind") == "raw" for ch in channels)
    ) and raw_residual_plot_mislabeled(report, has_standardized_plot):
        failures.append("Report calls the raw residual plot standardized residuals; expected Raw Residuals (y - y_hat).")

    linear = [ch for ch in channels if ch.get("primary_model") == "linear"]
    heterogeneous = not output_units_homogeneous(linear)
    comparison = result.get("cross_channel_linear_ranking")
    common = comparison.get("ranked_channels") or [] if isinstance(comparison, dict) else []
    ranks = {}
    for key, direction in (("r2", -1), ("linear_loocv_rmse", 1)):
        ranked = [
            (ch["channel_name"], (ch.get("linear_baseline") or {}).get(key))
            for ch in linear
        ]
        ranked = [(name, value) for name, value in ranked if isinstance(value, (int, float)) and math.isfinite(value)]
        ranks[key] = sorted(ranked, key=lambda row: (direction * row[1], row[0]))

    ranks["input_referred_loocv_rmse"] = sorted((
        (row["channel"], row["common_domain_input_referred_loocv_rmse"]) for row in common
        if isinstance(row, dict) and isinstance(row.get("channel"), str)
        and isinstance(row.get("common_domain_input_referred_loocv_rmse"), (int, float))
        and math.isfinite(row["common_domain_input_referred_loocv_rmse"])
    ), key=lambda row: (row[1], row[0]))
    best_claim = r"best\s+linear\s+channel|线性最佳|最佳线性通道|最优线性通道"
    r2_claim = r"highest\s+(?:linear\s+)?r\s*(?:\^?2|²)|最高\s*r\s*(?:\^?2|²)"
    cv_claim = r"(?:lowest|smallest|最低|最小)\s*(?:linear\s+)?loocv\s+rmse"
    input_claim = r"(?:lowest|smallest)\s+(?:common[ -]domain\s+)?input[ _-]referred|最[低小].{0,12}(?:等效输入|反算)|(?:等效输入|反算).{0,20}最[低小]"
    plain = re.sub(r"[`*$\\]", "", report)
    if result.get("u_b_status") == "not_evaluated" and re.search(
        r"\bu_?\{?b\}?\s*(?:=|置为|为)\s*0(?:\.0+)?(?![\d.])", plain, re.IGNORECASE,
    ):
        failures.append("Report asserts zero Type B uncertainty; expected not evaluated (missing instrument ledger).")
    failures.extend(report_combined_uncertainty_conflicts(report, result))
    checks = [("r2", r2_claim), ("input_referred_loocv_rmse", input_claim)]
    checks.append(("input_referred_loocv_rmse" if heterogeneous else "r2", best_claim))
    if not heterogeneous:
        checks.append(("linear_loocv_rmse", cv_claim))
    input_order = {name: position for position, (name, _) in enumerate(ranks["input_referred_loocv_rmse"], 1)}
    rank_table = False
    for line in report_sentences(report):
        if line.lstrip().startswith("|"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if cells[0].casefold() in {"rank", "排名"}:
                rank_table = bool(re.search(r"共同区间反算|common[ -]domain.*input[ _-]referred", line, re.IGNORECASE))
            elif (rank_table and len(cells) > 1 and re.fullmatch(r"[0-9]+", cells[0])
                  and input_order.get(cells[1]) != int(cells[0])):
                failures.append(f"Report common-domain input-referred LOOCV RMSE ranking mismatch: {cells[1]!r} at rank {cells[0]}.")
        else:
            rank_table = False
        for key, pattern in checks:
            claim = next(affirmative_mentions(pattern, line), None)
            ranking = ranks[key]
            if not claim or not ranking:
                continue
            named = []
            candidates = ranking + [(ch["channel_name"], None) for ch in linear
                                    if ch["channel_name"] not in {name for name, _ in ranking}]
            for i, (name, value) in enumerate(candidates, 1):
                mentions = list(re.finditer(rf"(?<![a-z0-9_]){re.escape(name)}(?![a-z0-9_])", line, re.IGNORECASE))
                if mentions:
                    distance = min(max(claim.start() - m.end(), m.start() - claim.end(), 0) for m in mentions)
                    named.append((distance, -len(name), i, name, value))
            if not named:
                continue
            _, _, position, name, value = min(named)
            winner, best = ranking[0]
            if value != best:
                metric = {"r2": "R²", "linear_loocv_rmse": "linear LOOCV RMSE",
                          "input_referred_loocv_rmse": "common-domain input-referred LOOCV RMSE"}[key]
                position_text = f"ranks #{position} ({value:.12g})" if value is not None else "is outside the ranking"
                failures.append(
                    f"Report {metric} ranking mismatch: {name!r} {position_text}, "
                    f"while {winner!r} ranks #1 ({best:.12g})."
                )
    return failures


def primary_uncertainty_dimension_failures(result: dict[str, Any]) -> list[str]:
    """Compare the primary measurand and uncertainty dimensions using the SI parser."""
    primary = _clean_unit(result.get("primary_unit") or "")
    failures = []
    for field in ("u_c_unit", "u_a_unit"):
        uncertainty = _clean_unit(result.get(field) or "")
        if primary and uncertainty:
            try:
                convert_unit_scale(1, uncertainty, primary)
            except (ValueError, ArithmeticError):
                failures.append(f"Primary uncertainty dimension mismatch: primary_unit={primary!r}, {field}={uncertainty!r}")
    return failures


def verify_report_v3_consistency(
    report_markdown: str,
    val_formatted: str,
    uc_formatted: str,
    decimal_places: int,
) -> tuple[bool, list[str]]:
    """Shared strict [V3-CL-05] verifier for summary, tables, scientific notation, and conclusions.

    Checks:
    1. All formal `±` / `+/-` expressions (including scientific scaling `× 10^k`) align decimals & match [V3-CL-05].
    2. Formal rounded summary table rows/columns (whitelisting raw disclosures) match `val_formatted` & `uc_formatted`.
    3. Report contains BOTH formal primary value AND formal uncertainty (missing uncertainty fails).
    4. Summary/conclusion prose assertions (excluding raw/intermediate quantities) never omit uncertainty
       or truncate/mismatch `val_formatted` ("head-right / tail-wrong" prevention).
    """
    reasons: list[str] = []
    norm = str(report_markdown or "").replace("−", "-")
    val_fmt = str(val_formatted)
    uc_fmt = str(uc_formatted)
    dec_places = int(decimal_places)
    is_zero_uc = float(uc_fmt) == 0.0

    sup_trans = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
    pm_pair_re = re.compile(
        r"(?:\(\s*)?(?P<p>[+-]?\d+(?:\.\d+)?)\s*(?:±|\+/-)\s*(?P<u>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?:\s*\))?"
        r"(?:\s*(?:[×\*]|(?<=\s)x(?=\s*10))\s*10\s*(?:\^\{?(?P<exp1>[+-]?\d+)\}?|(?P<exp2>[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)))?"
    )
    num_tok_re = re.compile(
        r"(?<![A-Za-z0-9_.\-])([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:\s*[×\*]\s*10(?:\^\{?[+-]?\d+\}?|[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+))?)"
    )

    def _expected_at_scale(scale_exp: int) -> tuple[str, str]:
        d_p = Decimal(val_fmt).scaleb(-scale_exp)
        d_u = Decimal(uc_fmt).scaleb(-scale_exp)
        dec_at_scale = max(0, dec_places + scale_exp)
        q_s = Decimal(1).scaleb(-dec_at_scale) if dec_at_scale > 0 else Decimal(1)
        exp_p = f"{d_p.quantize(q_s):.{dec_at_scale}f}" if dec_at_scale > 0 else f"{d_p:.0f}"
        exp_u = f"{d_u.quantize(q_s):.{dec_at_scale}f}" if dec_at_scale > 0 else f"{d_u:.0f}"
        return exp_p, exp_u

    def _strip_md(s: str) -> str:
        return s.replace("**", "").replace("__", "").replace("`", "").strip()

    def _parse_num_and_scale(tok: str) -> tuple[str, str | None, int] | None:
        s = _strip_md(tok)
        m = re.match(
            r"^(?P<num>[+-]?\d+(?:\.\d+)?)(?:[eE](?P<sci_e>[+-]?\d+))?"
            r"(?:\s*[×\*]\s*10\s*(?:\^\{?(?P<exp1>[+-]?\d+)\}?|(?P<exp2>[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)))?$",
            s,
        )
        if not m:
            return None
        exp1, exp2, sci_e = m.group("exp1"), m.group("exp2"), m.group("sci_e")
        scale = int(exp1) if exp1 else (int(exp2.translate(sup_trans)) if exp2 else 0)
        return m.group("num"), sci_e, scale

    def _uc_matches_expected(tok: str) -> bool:
        parsed = _parse_num_and_scale(tok)
        if not parsed:
            return False
        num_s, sci_e, scale = parsed
        if is_zero_uc:
            return float(num_s) == 0.0
        if sci_e is not None:
            sc = int(sci_e)
            exp_u = _expected_at_scale(sc)[1]
            # Normalize scientific mantissa like 1.8e-02 -> exp=-2 -> expected '1.8' or '1.2'
            d_u_exp = Decimal(uc_fmt).scaleb(-sc)
            return Decimal(num_s) == d_u_exp and len(num_s.split(".", 1)[1] if "." in num_s else "") >= (
                len(str(d_u_exp.normalize()).split(".", 1)[1]) if "." in str(d_u_exp.normalize()) else 0
            )
        exp_u = _expected_at_scale(scale)[1]
        if num_s == exp_u:
            return True
        # Also allow compact scientific presentation like 1.2e-06 (2 sig figs) if not in ± pair
        if scale != 0:
            d_u_scaled = Decimal(uc_fmt).scaleb(-scale)
            return Decimal(num_s) == d_u_scaled
        return False

    # A) Check all ± / +/- pairs across the entire report
    has_valid_pm_pair = False
    for m in pm_pair_re.finditer(norm):
        p_str = m.group("p")
        u_str = m.group("u")
        if "e" in u_str.lower():
            reasons.append(
                f"Report precision mismatch per [V3-CL-05]: '{m.group(0).strip()}' mixes fixed primary with exponential u_c "
                f"(expected '{val_fmt} ± {uc_fmt}')"
            )
            continue
        dp_p = len(p_str.split(".", 1)[1]) if "." in p_str else 0
        dp_u = len(u_str.split(".", 1)[1]) if "." in u_str else 0
        exp1, exp2 = m.group("exp1"), m.group("exp2")
        scale_exp = int(exp1) if exp1 else (int(exp2.translate(sup_trans)) if exp2 else 0)
        exp_p_str, exp_u_str = _expected_at_scale(scale_exp)
        if is_zero_uc and p_str == val_fmt and float(u_str) == 0.0:
            has_valid_pm_pair = True
            continue
        if dp_p != dp_u:
            reasons.append(
                f"Report alignment mismatch per [V3-CL-05]: '{m.group(0).strip()}' has {dp_p} vs {dp_u} decimals, "
                f"expected '{exp_p_str} ± {exp_u_str}'" + (f" × 10^{scale_exp}" if scale_exp else "")
            )
            continue
        if p_str != exp_p_str or u_str != exp_u_str:
            reasons.append(
                f"Report rounding value mismatch per [V3-CL-05]: '{m.group(0).strip()}' != "
                f"expected '{exp_p_str} ± {exp_u_str}'" + (f" × 10^{scale_exp}" if scale_exp else "")
            )
            continue
        has_valid_pm_pair = True

    # B) Check formal Markdown summary tables (ignoring explicitly whitelisted raw/process disclosures)
    raw_row_markers = (
        "primary_value_raw",
        "u_c_raw",
        "原始",
        "未修约",
        "拟合原始",
        "拟合值",
        "拟合斜率",
        "斜率",
        "截距",
        "相关系数",
        "标准误",
        "stderr",
        "u_a",
        "u_b",
        "g_stat",
        "g_crit",
        "clean_n",
        "有效样本",
        "p 值",
        "p-value",
        "有效数字位数",
        "sig_figs",
        "decimal_places",
        "小数位",
        "r₀",
        "r0",
    )
    rounded_primary_markers = (
        "primary_value_formatted",
        "primary_value_rounded",
        "修约值",
        "报告值",
        "最终结果",
        "主值",
    )
    rounded_uc_markers = (
        "u_c_formatted",
        "u_c_rounded",
        "合成标准不确定度",
        "u_c（修约",
        "u_c(修约",
        "u_c 修约",
        "不确定度",
    )

    table_has_primary_ok = False
    table_has_uc_ok = False
    lines = norm.splitlines()
    current_headers: list[str] = []
    in_table = False

    for ln in lines:
        s_ln = ln.strip()
        if not (s_ln.startswith("|") and s_ln.endswith("|")):
            in_table = False
            current_headers = []
            continue
        cells = [_strip_md(c) for c in s_ln.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells if c):
            in_table = True
            continue
        if not in_table and not current_headers:
            current_headers = [c.lower() for c in cells]
            continue

        # Skip clause traceability tables (e.g. | 结论 / 处理 | 依据条款 | 说明 |)
        if any("条款" in h or "clause" in h for h in current_headers):
            continue

        row_label = cells[0].lower() if cells else ""
        # Check multi-column header structure (e.g. | 量 | 符号 | 原始值 (raw) | 修约值 |)
        has_multi_rounded_col = any(("修约" in h or "rounded" in h or "formatted" in h) for h in current_headers)
        if has_multi_rounded_col:
            p_col_idx = next(
                (i for i, h in enumerate(current_headers) if "修约" in h or "formatted" in h or "主值" in h),
                None,
            )
            u_col_idx = next(
                (i for i, h in enumerate(current_headers) if "不确定度" in h or "u_c" in h),
                None,
            )
            if p_col_idx is not None and p_col_idx < len(cells):
                if any(k in row_label for k in ("主值", "primary", "重力加速度", "温度系数", "结果")) and not any(
                    rk in row_label for rk in ("u_c", "不确定度", "u_a", "u_b")
                ):
                    p_tokens = num_tok_re.findall(cells[p_col_idx])
                    if p_tokens:
                        p_num, _, sc = _parse_num_and_scale(p_tokens[0]) or (p_tokens[0], None, 0)
                        exp_p = _expected_at_scale(sc)[0]
                        if p_num == exp_p:
                            table_has_primary_ok = True
                        else:
                            reasons.append(
                                f"Table [V3-CL-05] rounded primary mismatch in '{s_ln}': got '{p_num}', expected '{exp_p}'"
                            )
                elif any(k in row_label for k in ("u_c", "不确定度", "uncertainty")) and not any(
                    rk in row_label for rk in ("u_a", "u_b", "raw", "原始")
                ):
                    u_tokens = num_tok_re.findall(cells[p_col_idx])
                    if u_tokens:
                        if _uc_matches_expected(u_tokens[0]):
                            table_has_uc_ok = True
                        else:
                            reasons.append(
                                f"Table [V3-CL-05] rounded u_c mismatch in '{s_ln}': got '{u_tokens[0]}', expected '{uc_fmt}'"
                            )
            if u_col_idx is not None and p_col_idx is not None and u_col_idx != p_col_idx and u_col_idx < len(cells):
                p_tokens = num_tok_re.findall(cells[p_col_idx])
                u_tokens = num_tok_re.findall(cells[u_col_idx])
                if p_tokens and u_tokens:
                    p_num, _, sc = _parse_num_and_scale(p_tokens[0]) or (p_tokens[0], None, 0)
                    exp_p = _expected_at_scale(sc)[0]
                    if p_num == exp_p and _uc_matches_expected(u_tokens[0]):
                        table_has_primary_ok = True
                        table_has_uc_ok = True
                    else:
                        reasons.append(
                            f"Table [V3-CL-05] paired column mismatch in '{s_ln}': expected '{val_fmt}' and '{uc_fmt}'"
                        )
            continue

        # Standard 2-column key-value table: whitelist skip explicit raw disclosures unless marked 修约/formatted
        is_explicit_rounded = any(k in row_label for k in ("修约", "formatted", "rounded", "最终结果")) and (
            "raw" not in row_label and "原始" not in row_label
        )
        if not is_explicit_rounded and any(rk in row_label for rk in raw_row_markers):
            continue

        val_cell = cells[1] if len(cells) >= 2 else ""
        if pm_pair_re.search(val_cell):
            # Already checked in section A
            if any(rk in row_label for rk in rounded_primary_markers) or "结果" in row_label:
                table_has_primary_ok = True
                table_has_uc_ok = True
            continue

        if any(k in row_label for k in rounded_primary_markers) and "u_c" not in row_label and "不确定度" not in row_label:
            p_tokens = num_tok_re.findall(val_cell)
            if p_tokens:
                p_num, _, sc = _parse_num_and_scale(p_tokens[0]) or (p_tokens[0], None, 0)
                exp_p = _expected_at_scale(sc)[0]
                if p_num == exp_p:
                    table_has_primary_ok = True
                else:
                    reasons.append(
                        f"Table [V3-CL-05] rounded primary mismatch in '{s_ln}': got '{p_num}', expected '{exp_p}'"
                    )
        elif any(k in row_label for k in rounded_uc_markers) and is_explicit_rounded:
            u_tokens = num_tok_re.findall(val_cell)
            if u_tokens:
                if _uc_matches_expected(u_tokens[0]):
                    table_has_uc_ok = True
                else:
                    reasons.append(
                        f"Table [V3-CL-05] rounded u_c mismatch in '{s_ln}': got '{u_tokens[0]}', expected '{uc_fmt}'"
                    )

    # C) Require explicit presence of BOTH primary value AND uncertainty in formal delivery
    has_valid_table_pair = table_has_primary_ok and table_has_uc_ok
    if not (has_valid_pm_pair or has_valid_table_pair):
        reasons.append(
            f"Report [V3-CL-05] incomplete result delivery: must explicitly report BOTH aligned primary value "
            f"'{val_fmt}' AND uncertainty '{uc_fmt}' (missing paired uncertainty or rounded table columns)"
        )

    # D) Enforce consistency in formal Summary & Conclusion prose sections ("head-right / tail-wrong" guard)
    summary_conclusion_hdr_re = re.compile(
        r"^#{1,4}\s*.*(?:摘要|总结|结论|结果汇总|最终结果|结果表述|abstract|summary|conclusion|final\s+result)",
        re.IGNORECASE,
    )
    standalone_concl_re = re.compile(
        r"^(?:最终结果|最终结论|最终测量结果|结论|摘要|summary|conclusion|final\s+result)(?:\s*[:：]|\s+)",
        re.IGNORECASE,
    )
    prose_primary_assign_re = re.compile(
        r"(?:^|[\s(>：:，,])(?:g|α|alpha|重力加速度|温度系数|主值|最终结果|测量结果)\s*(?:为|是|[=≈:：])\s*"
        r"(?:\(\s*)?(?P<num>[+-]?\d+(?:\.\d+)?)(?!\s*(?:±|\+/-))",
        re.IGNORECASE,
    )
    raw_prose_skip_re = re.compile(
        r"(?:primary_value_raw|u_c_raw|原始|未修约|拟合|fit_value|g_fit|alpha_fit|slope|斜率|截距|intercept|4π²/k|4\\pi\^2/k|ols|最小二乘)",
        re.IGNORECASE,
    )

    in_target_section = False
    for raw_ln in lines:
        stripped_ln = _strip_md(raw_ln)
        if not stripped_ln:
            continue
        if stripped_ln.startswith("#"):
            in_target_section = bool(summary_conclusion_hdr_re.match(stripped_ln))
            continue
        if stripped_ln.startswith("|"):
            continue
        is_conclusion_line = in_target_section or bool(standalone_concl_re.match(stripped_ln))
        if not is_conclusion_line:
            continue
        if pm_pair_re.search(stripped_ln):
            # Paired ± expressions were already validated by Check A
            continue
        if raw_prose_skip_re.search(stripped_ln):
            continue

        m_assign = prose_primary_assign_re.search(stripped_ln)
        if m_assign:
            stated_p = m_assign.group("num")
            has_uc_on_line = (
                any(kw in stripped_ln.lower() for kw in ("u_c", "uc", "不确定度", "uncertainty"))
                and any(_uc_matches_expected(tok) for tok in num_tok_re.findall(stripped_ln))
            )
            if not has_uc_on_line:
                reasons.append(
                    f"Report conclusion/summary omits uncertainty per [V3-CL-05]: '{stripped_ln}' "
                    f"(expected '{val_fmt} ± {uc_fmt}')"
                )
            elif stated_p != val_fmt:
                reasons.append(
                    f"Report conclusion/summary primary mismatch per [V3-CL-05]: got '{stated_p}', expected '{val_fmt}'"
                )

    return len(reasons) == 0, reasons
