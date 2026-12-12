"""Pure-offline & local-Docker metrology, Decimal rounding, final-report consistency,
and compound SI unit parsing tests (zero LLM calls).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from sciguard.agents.auditor import audit_check_report_v3_consistency
from sciguard.kernel.sandbox import DockerSandbox, format_stderr_excerpt
from sciguard.metrology.analysis_plan_runtime import _SHARED_MATH_HELPERS
from sciguard.metrology.metrology import (
    convert_unit_scale,
    derive_parameter_unit,
    format_value_with_uncertainty,
    normalize_unit_to_si,
    verify_report_v3_consistency,
)
from sciguard.metrology.modeling_probe import _decode_bytes, _extract_unit_literal, parse_measurement_table
from sciguard.tools.format_tools import _infer_unit_literal_from_header


@pytest.mark.parametrize(("name", "target"), [
    ("Channel_A", "current_unit"), ("Sample_V", "voltage_unit"), ("Group_K", "temp_unit"), ("Run_A", "x_unit"),
])
def test_ambiguous_channel_suffix_needs_unit_evidence(name, target):
    assert _extract_unit_literal(name) == ""
    assert _infer_unit_literal_from_header(name, target) is None
    data = "0,1\n1,2\n2,3\n"
    plain = parse_measurement_table(f"t (s),{name}\n{data}".encode(), ".csv")
    assert plain.unit_sources[name] == "ambiguous_suffix" and name not in plain.profile.column_units
    explicit = parse_measurement_table(f"t (s),{name}\ns,mV\n{data}".encode(), ".csv")
    assert not explicit.issues
    assert explicit.profile.column_units[name] == "mV" and explicit.unit_sources[name] == "unit_row"


def test_explicit_unit_conflict_and_legacy_field_names():
    table = parse_measurement_table(b"time (s),current_A\ns,mA\n0,1\n1,2\n2,3\n", ".csv")
    assert table.unit_sources["current_A"] == "conflict"
    assert "Conflicting units" in table.issues[0]
    assert _extract_unit_literal("voltage_V") == "V"
    assert _extract_unit_literal("temperature_K") == "K"
    assert _extract_unit_literal("speed/m/s") == "m/s"


def test_modeling_probe_decodes_western_science_symbols_and_chinese() -> None:
    western = b"r^2 (\xb5m^2);r (\xb5m);Temp (\xb0C);x \xb1 1;y \xd7 2\n"
    assert _decode_bytes(western) == ("r^2 (µm^2);r (µm);Temp (°C);x ± 1;y × 2\n", "cp1252")
    chinese = "时间(s),长度(cm)\n"
    assert _decode_bytes(chinese.encode("gb18030")) == (chinese, "gb18030")
    assert _decode_bytes(chinese.encode("utf-8-sig")) == (chinese, "utf-8-sig")


def test_modeling_probe_preserves_compound_unit_literals() -> None:
    assert _extract_unit_literal("Bet surface area (m2/g)") == "m2/g"
    assert _extract_unit_literal("Activation energy [kJ/mol]") == "kJ/mol"
    assert _extract_unit_literal("3 s +15min MC Heat flow (mW / g of C3S)") == "mW / g of C3S"
    assert _extract_unit_literal("Thermal conductivity (W/(m K))") == "W/(m K)"
    assert _extract_unit_literal("r^2 (µm^2)") == "µm^2"
    assert _extract_unit_literal("length/cm") == "cm"
    assert _extract_unit_literal("total_time_s") == "s"


def test_unit_algebra_and_no_unit_placeholder() -> None:
    u_lin, w_lin = derive_parameter_unit("linear", "℃", "mV")
    assert u_lin == "mV/℃"
    assert w_lin == []

    u_missing_x, w_missing_x = derive_parameter_unit("linear", "", "mm")
    assert u_missing_x == "mm/(x_unit_unknown)"
    assert w_missing_x and "x_unit" in w_missing_x[0]

    u_lit_unit, w_lit_unit = derive_parameter_unit("linear", "unit", "mm")
    assert u_lit_unit == "mm/(x_unit_unknown)"
    assert w_lit_unit

    u_arrh, _ = derive_parameter_unit("exponential_arrhenius", "℃", "kΩ")
    assert u_arrh == "K"

    u_exp, _ = derive_parameter_unit("exponential_decay_growth", "s", "V")
    assert u_exp == "1/s"

    u_pow, _ = derive_parameter_unit("power_law", "m", "N")
    assert u_pow == "dimensionless"

    u_poly, _ = derive_parameter_unit("polynomial_deg2", "℃", "mV")
    assert u_poly == "mV/℃^2"
    assert derive_parameter_unit("polynomial_deg3", "h", "mW / g of C3S")[0] == "(mW / g of C3S)/h^3"
    assert derive_parameter_unit("linear", "h", "mW / g of C3S")[0] == "(mW / g of C3S)/h"
    assert derive_parameter_unit("linear", "m/s", "N")[0] == "N/(m/s)"
    assert derive_parameter_unit("polynomial_deg2", "s²", "m")[0] == "m/(s²)^2"
    assert derive_parameter_unit("exponential_decay_growth", "m / s", "N")[0] == "1/(m / s)"

    u_pchip_sens, _ = derive_parameter_unit("piecewise_spline", "℃", "Ω", role="sensitivity")
    assert derive_parameter_unit("piecewise_spline", "℃", "Ω")[0] == u_pchip_sens
    assert derive_parameter_unit("damped_sinusoid", "ms", "degrees")[0] == "ms"
    assert u_pchip_sens == "Ω/℃"

    u_rep_empty, _ = derive_parameter_unit("repeat_group_sample_sem", "g", "unit")
    assert u_rep_empty == "dimensionless"


def test_decimal_deterministic_rounding() -> None:
    fmt1 = format_value_with_uncertainty(5.5, 0.0102)
    assert fmt1["sig_figs"] == 2
    assert fmt1["decimal_places"] == 3
    assert fmt1["value_formatted"] == "5.500"
    assert fmt1["uncertainty_formatted"] == "0.011"
    assert fmt1["value_rounded"] == 5.5
    assert fmt1["uncertainty_rounded"] == 0.011

    fmt2 = format_value_with_uncertainty(9.79204, 0.0176)
    assert fmt2["sig_figs"] == 2
    assert fmt2["value_formatted"] == "9.792"
    assert fmt2["uncertainty_formatted"] == "0.018"

    fmt3 = format_value_with_uncertainty(12.3471, 0.0321)
    assert fmt3["sig_figs"] == 1
    assert fmt3["value_formatted"] == "12.35"
    assert fmt3["uncertainty_formatted"] == "0.04"
    assert fmt3["formatted_pair"] == "12.35 ± 0.04"


def test_final_report_v3_consistency_gate() -> None:
    """Verify [V3-CL-05] checks across missing uncertainty, head-right/tail-wrong, raw whitelist, and sci notation."""
    rpt_missing_uc = (
        "# 实验报告\n\n"
        "## 结论\n\n"
        "最终测定结果为 g = 9.792 m/s²。\n"
    )
    ok_a1, errs_a1 = audit_check_report_v3_consistency(rpt_missing_uc, "9.792", "0.018", 3)
    ok_m1, errs_m1 = verify_report_v3_consistency(rpt_missing_uc, "9.792", "0.018", 3)
    assert not ok_a1 and not ok_m1 and errs_a1 == errs_m1
    assert any("V3-CL-05" in e for e in errs_a1)

    rpt_head_right_tail_wrong = (
        "# 实验报告\n\n"
        "## 数值结果摘要\n\n"
        "**最终结果：** g = 9.792 ± 0.018 m/s²。\n\n"
        "## 结论\n\n"
        "最终结论：g = 9.79 ± 0.018 m/s²。\n"
    )
    ok_a2, errs_a2 = audit_check_report_v3_consistency(rpt_head_right_tail_wrong, "9.792", "0.018", 3)
    assert not ok_a2
    assert any("9.792 ± 0.018" in e for e in errs_a2)

    rpt_valid_with_raw = (
        "# 实验报告\n\n"
        "## 数值结果摘要\n\n"
        "| 项目 | 数值 |\n|---|---|\n"
        "| 重力加速度 g（拟合原始值） | 9.79204439615623 m/s² |\n"
        "| 合成标准不确定度 u_c（原始） | 0.01726411330900858 m/s² |\n"
        "| **最终结果（修约后）** | **9.792 ± 0.018 m/s²** |\n\n"
        "## 结论\n\n"
        "g = 9.792 ± 0.018 m/s²。\n"
    )
    ok_a3, errs_a3 = audit_check_report_v3_consistency(rpt_valid_with_raw, "9.792", "0.018", 3)
    assert ok_a3 and not errs_a3

    rpt_valid_sci_metal = (
        "# 金属电阻实验报告\n\n"
        "## 数值结果摘要\n\n"
        "| 量 | 符号 | 原始值 (raw) | 修约值 | 说明 |\n"
        "|---|---|---|---|---|\n"
        "| 温度系数 | α | 0.003930372 | 0.0039304 | primary_value_formatted |\n"
        "| 合成标准不确定度 | u_c | 1.118e-06 | 0.0000012 | u_c_formatted |\n\n"
        "## 结论\n\n"
        "最终结果：α = (3.9304 ± 0.0012) × 10^-3 °C⁻¹。\n"
    )
    ok_m, errs_m = verify_report_v3_consistency(rpt_valid_sci_metal, "0.0039304", "0.0000012", 7)
    assert ok_m and not errs_m


def test_same_unit_passthrough_and_incompatible_rejection() -> None:
    """Same-unit scaling short-circuits cleanly; mismatched or unknown cross-units raise ValueError."""
    v1, f1, n1 = convert_unit_scale(0.05, "mL", "mL")
    assert v1 == pytest.approx(0.05) and f1 == pytest.approx(1.0) and n1 == "identity_same_unit"

    v2, f2, n2 = convert_unit_scale(3.5, "(mL)", "mL")
    assert v2 == pytest.approx(3.5) and f2 == pytest.approx(1.0) and n2 == "identity_same_unit"

    v3, f3, n3 = convert_unit_scale(2.0, "arb", "arb")
    assert v3 == pytest.approx(2.0) and f3 == pytest.approx(1.0) and n3 == "identity_same_unit"

    v4, f4, n4 = convert_unit_scale(25.0, "℃", "°C")
    assert v4 == pytest.approx(25.0) and f4 == pytest.approx(1.0) and n4 == "identity_same_unit"

    with pytest.raises(ValueError, match="UNIT_DIMENSION_INCOMPATIBLE"):
        convert_unit_scale(1.0, "mL", "kg")
    with pytest.raises(ValueError, match="UNIT_DIMENSION_INCOMPATIBLE"):
        convert_unit_scale(1.0, "m", "s")
    with pytest.raises(ValueError, match="UNIT_UNRECOGNIZED"):
        convert_unit_scale(1.0, "arb", "m")


def test_compound_si_units_host_and_docker_sandbox_parity(tmp_path: Path) -> None:
    """Host metrology.py and sandbox _SHARED_MATH_HELPERS produce identical SI scaling on compound Unicode units."""
    norm_cases = [
        ("mL", 1e-6, "m^3"),
        ("L", 1e-3, "m^3"),
        ("cm³", 1e-6, "m^3"),
        ("g/cm³", 1000.0, "kg/m^3"),
        ("mPa·s", 1e-3, "Pa*s"),
        ("mN/m", 1e-3, "N/m"),
        ("mm/kg", 1e-3, "m/kg"),
        ("μm", 1e-6, "m"),
        ("s⁻¹", 1.0, "1/s"),
        ("uF", 1e-6, "F"),
        ("mT", 1e-3, "T"),
        ("deg", math.pi / 180.0, "rad"),
    ]
    for unit_s, exp_fac, exp_si in norm_cases:
        fac, si, _ = normalize_unit_to_si(unit_s)
        assert si == exp_si, f"{unit_s} -> got SI '{si}', expected '{exp_si}'"
        assert fac == pytest.approx(exp_fac, rel=1e-9), f"{unit_s} -> factor {fac} != {exp_fac}"

    conv_cases = [
        (25.0, "mL", "m^3", 25.0e-6),
        (1.0, "g/cm³", "kg/m^3", 1000.0),
        (10.0, "mPa·s", "Pa*s", 0.01),
        (72.8, "mN/m", "N/m", 0.0728),
        (180.0, "deg", "rad", math.pi),
    ]
    for raw_v, fu, tu, exp_v in conv_cases:
        val_out, _, _ = convert_unit_scale(raw_v, fu, tu)
        assert val_out == pytest.approx(exp_v, rel=1e-9)

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    script = (
        _SHARED_MATH_HELPERS
        + "\n"
        + f"norm_cases = {json.dumps(norm_cases, ensure_ascii=False)}\n"
        + f"conv_cases = {json.dumps(conv_cases, ensure_ascii=False)}\n"
        + """
for unit_s, exp_fac, exp_si in norm_cases:
    fac, si, _ = normalize_unit_to_si(unit_s)
    assert si == exp_si, f"{unit_s}: {si} != {exp_si}"
    assert abs(fac - exp_fac) <= max(1e-15, 1e-9 * abs(exp_fac)), f"{unit_s}: {fac} != {exp_fac}"
for raw_v, fu, tu, exp_v in conv_cases:
    vo, _, _ = convert_unit_scale(raw_v, fu, tu)
    assert abs(vo - exp_v) <= max(1e-15, 1e-9 * abs(exp_v)), f"{fu}->{tu}: {vo} != {exp_v}"
v_same, f_same, n_same = convert_unit_scale(0.05, "mL", "mL")
assert abs(v_same - 0.05) < 1e-12 and f_same == 1.0 and n_same == "identity_same_unit"
print(json.dumps({"parity": "ok", "count": len(norm_cases) + len(conv_cases)}))
"""
    )
    sbx = DockerSandbox()
    res = sbx.run_python(script, input_dir=in_dir, output_dir=out_dir, read_only_output=False)
    assert res.success, f"Sandbox parity failed: {format_stderr_excerpt(res.stderr)}"
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload["parity"] == "ok"


def test_sandbox_stderr_truncation_preserves_tail_exception() -> None:
    frames = "\n".join(f'  File "app/frame_{i:02d}.py", line {i + 10}, in step_{i}\n    call_next()' for i in range(45))
    long_tb = f"Traceback (most recent call last):\n{frames}\nValueError: TAIL_SENTINEL_ERROR: UNIT_UNRECOGNIZED"
    excerpt = format_stderr_excerpt(long_tb)
    assert "stderr truncated" in excerpt
    assert "TAIL_SENTINEL_ERROR: UNIT_UNRECOGNIZED" in excerpt
