"""Bindings for trusted, versioned measurement operators."""
from __future__ import annotations

import re

from ..kernel.schemas import FormulaVariableBinding, IndirectFormulaSpec, PhysicalConstantSpec
from ..metrology.metrology import convert_unit_scale


def optical_lever_tension(template, probe, bundle, units):
    pairs = probe["hysteresis_pairs"]
    if len(pairs) != 1:
        raise ValueError("missing_pair" if not pairs else "ambiguous_pair")
    if not bundle or len(bundle.series_table_ids) != 1:
        raise ValueError("Expected one load series and a geometry table")
    if set(bundle.static_param_names) & set(bundle.repeat_group_names):
        raise ValueError("Ambiguous static/repeat binding")
    pair = pairs[0]
    if len(probe["channels"]) != 1 or probe["channels"][0]["channel_name"] != pair["mean_col"]:
        raise ValueError("Expected a unique paired response")
    channel = probe["channels"][0]
    if channel["missing_count"] or channel["unique_x_count"] < 3 or probe["has_repeat_groups"]:
        raise ValueError("Expected complete, distinct load pairs at three or more masses")
    if channel.get("is_unimodal_peak_candidate") or channel.get("is_multi_peak_spectrum_candidate"):
        raise ValueError("Peak-shaped data conflict with the elastic-regime assumption")
    x, y = probe["x_unit_literal"], channel["y_unit_literal"]
    template.bind_units(x, y, units)
    measurements = set(bundle.static_param_names) | set(bundle.repeat_group_names)

    def bind(symbol, target):
        if symbol not in measurements or not units.get(symbol):
            raise ValueError(f"Missing geometry or unit for {symbol}")
        convert_unit_scale(1, units[symbol], target)
        return FormulaVariableBinding(
            symbol=symbol, source_kind="repeat_group" if symbol in bundle.repeat_group_names else "static_param",
            source_name=symbol, raw_unit=units[symbol], si_target_unit=target,
        )

    variables = [bind(p.symbol, p.si_unit) for p in template.parameters]
    variables.append(FormulaVariableBinding(
        symbol="k", source_kind="channel_fit_slope", source_name=pair["mean_col"],
        raw_unit=f"{y}/{x}", si_target_unit="m/kg",
    ))
    constants = []
    if "g" in measurements:
        variables.append(bind("g", "m/s^2"))
    else:
        constants.append(PhysicalConstantSpec(symbol="g", name="课程约定重力加速度", value=9.8,
                                              unit="m/s^2", source="course_standard_9.80"))
        variables.append(FormulaVariableBinding(symbol="g", source_kind="constant", source_name="g",
                                                raw_unit="m/s^2", si_target_unit="m/s^2"))
    return IndirectFormulaSpec(
        formula_id="youngs_modulus_optical_lever_E", target_symbol=template.output.symbol,
        target_name="金属丝杨氏模量", target_unit=template.output.si_unit,
        sympy_expr="(8 * g * L * D) / (pi * d**2 * b * k)", variables=variables, constants=constants,
        rationale="加载和卸载标尺读数的均值对质量拟合。小角度、弹性范围、输入独立且忽略质量误差。",
    )


def real_conjugates(template, probe, bundle, units):
    if bundle or len(probe["channels"]) != 1:
        raise ValueError("Expected a single coordinate table")
    template.bind_units(probe["x_unit_literal"], probe["channels"][0]["y_unit_literal"], units)


def viscous_pendulum(template, probe, bundle, units):
    if bundle or len(probe["channels"]) != 1 or probe["has_repeat_groups"]:
        raise ValueError("Expected a single angular trace with distinct times")
    channel = probe["channels"][0]
    template.bind_units(probe["x_unit_literal"], channel["y_unit_literal"], units)
    if not channel["is_oscillatory_candidate"]:
        raise ValueError("Insufficient evidence for damped oscillation")


def apparent_volume(template, probe, bundle, units):
    if bundle or probe["has_repeat_groups"] or probe["x_unit_literal"] != "K" or probe["hysteresis_pairs"]:
        raise ValueError("Expected a single temperature table with distinct temperatures in K")
    for channel in probe["channels"]:
        if not re.fullmatch(r"fraction_[a-zA-Z0-9]+ \(1\)", channel["channel_name"]):
            raise ValueError("Expected dimensionless fractional volume changes named fraction_<segment> (1)")
        if channel["valid_n"] < 3 or channel.get("is_unimodal_peak_candidate"):
            raise ValueError("Each temperature segment requires at least three points in a linear regime")
        template.bind_units(probe["x_unit_literal"], channel["y_unit_literal"], units)


OPERATORS = {
    "apparent_volume": apparent_volume,
    "optical_lever_tension": optical_lever_tension,
    "real_conjugates": real_conjugates,
    "viscous_pendulum": viscous_pendulum,
}
