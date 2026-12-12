"""Supplementary V1 findings and disclosures sourced from the calculation."""

from __future__ import annotations

import re
from html import escape

from ..metrology.metrology import format_grubbs_exclusion_disclosure, format_grubbs_retention_disclosure
from .schemas import RankingEntry, RankingFact, RankingGroup, ReportSectionFact, finite_number

BACKGROUND = "## Experiment Context"
DETAILS = "## Measurement Details"
RANKING = "## Input-referred LOOCV"
CROSS_CHANNEL = "### Cross-channel Comparison"
_PRECONDITIONS = {"same_measurand", "unified_input_unit", "comparable_validation_domain", "consistent_cv_split"}


def plain(text: str, *, preserve_whitespace: bool = False) -> str:
    """Keep evidence and interpretation text inside its Markdown slot."""
    value = text if preserve_whitespace else " ".join(text.split())
    return re.sub(r"[\\|`*\[\]~\n\r]", lambda match: f"&#{ord(match[0])};", escape(value))


def runtime_sections(result: dict) -> tuple[ReportSectionFact, ...]:
    context = result.get("experiment_semantics") or {}
    background = tuple(
        f"{label} — {plain(value, preserve_whitespace=True)}"
        for field, label in (("experiment_name", "Experiment"), ("experiment_context", "Context"))
        if isinstance((value := context.get(field)), str)
    )
    details = []
    if mode := result.get("mode"):
        details.append(f"Mode: {mode}")
    if policy := result.get("instrument_metadata_policy"):
        details.append(f"Instrument metadata policy — {policy}")
        if policy == "data_only_no_ledger":
            details.append("仪器台账 | N/A")
    if trace := result.get("clause_trace"):
        details.append(" ".join(f"[{clause}]" for clause in trace))
    for field in ("static_param_results", "repeat_group_results"):
        for item in result.get(field) or []:
            value = item.get("value_formatted") or item.get("mean_formatted") or item.get("value", item.get("mean"))
            details.append(f"- {plain(item['name'])} = {value} {plain(item.get('unit', ''))}".rstrip())
    for pair in result.get("hysteresis_diagnostics") or []:
        if "load_slope" in pair:
            unit = plain(pair["unit_literal"])
            slope_unit = unit + "/" + plain(result["x_unit_literal"])
            delta = pair["successive_difference_slope"]
            comparison = "N/A" if delta is None else f"{delta:.8g} {slope_unit}"
            details.extend((
                f"- {pair['pair_count']} 对读数，最大加减载差 {pair['max_backlash']:.8g} {unit}。",
                f"- 加载斜率 {pair['load_slope']:.8g} {slope_unit}，卸载斜率 {pair['unload_slope']:.8g} {slope_unit}。",
                f"- 逐差法斜率 {comparison}。主结果采用成对均值的最小二乘拟合。",
            ))
    for item in result.get("indirect_formula_results") or []:
        if item.get("formula_id") == "youngs_modulus_optical_lever_E":
            details.append("- 采用小角度和弹性范围假设，忽略质量误差，各输入量按独立传播。")
            if item.get("missing_type_b"):
                details.append("- 缺少 B 类不确定度的输入为 " + "、".join(item["missing_type_b"]) + "。")
            for step in item["si_normalization_steps"]:
                details.append(f"- {step['symbol']} = {step['si_value']:.8g} {step['si_unit']}")
            for part in item["partial_derivatives"]:
                weight = part["variance_weight_pct"]
                share = "N/A" if weight is None else f"{weight:.5g}%"
                details.append(f"- ∂E/∂{part['symbol']} = {part['sensitivity_c_i']:.8g}，方差占比 {share}。")
        scientific = item.get("scientific_result") or {}
        if scientific.get("formatted_scientific"):
            details.append(scientific["formatted_scientific"])
        for constant in item.get("constants_disclosed") or []:
            details.append(f"- Constant {constant['symbol']} = {constant.get('value')} {constant.get('unit', '')}".rstrip())
    rows = result.get("channel_results") or []
    if result.get("experiment_type") == "liquid_expansion":
        details.append("- 按已分列温区拟合表观相对体积变化，假定热平衡且温区内可用一阶近似。")
        details.append("- 各温区共享容器体膨胀修正，修正的不确定度不能按温区数量缩小。")
        for item in result.get("indirect_results", []):
            low, high = item["temperature_range_K"]
            details.append(f"- {plain(item['symbol'])}（{low:g}–{high:g} K）= 表观斜率 "
                           f"{item['apparent_coefficient']:.8g} 1/K + 容器修正 {item['glass_correction']:.8g} 1/K。")
    if result.get("experiment_type") == "damped_pendulum_g":
        details.append("- 小角度和线性黏滞阻尼假设下，g = L(ω² + γ²)，其中 ω 为阻尼角频率。")
        for item in result.get("indirect_results", []):
            inputs = item["inputs"]
            details.append(f"- L = {inputs['L']['value']:.8g} m，ω = {inputs['omega']['value']:.8g} rad/s，"
                           f"γ = {inputs['gamma']['value']:.8g} 1/s。")
            details.append(f"- 摆长与拟合参数独立，计入 Cov(ω, γ) = {inputs['gamma']['cov_omega_gamma']:.8g} rad/s²。")
    if result.get("experiment_type") == "thin_lens":
        details.extend((
            "- 实物实像薄透镜模型。对物、镜、屏原始位置作双轴误差拟合，各组读数独立。",
            "- 物距和像距的协方差取透镜位置方差的负值。输入为重复读数均值的 A 类标准误。",
            "- 原始残差按像距显示，标准化图显示带符号的坐标修正量。全部观测参与拟合。",
        ))
    if rows and all("u_b_status" in channel for channel in rows):
        ordered = sorted(rows, key=lambda row: row.get("entity_key", row["channel_name"]))
        details.extend((
            "| Channel | u_A | u_B | u_c |",
            "| --- | --- | --- | --- |",
            *(f"| {ch['channel_name']} | {_component(ch, 'u_a')} | {_component(ch, 'u_b')} | {_component(ch, 'u_c')} |"
              for ch in ordered),
            "| Channel | Type A | Type B | Combined | Basis |",
            "| --- | --- | --- | --- | --- |",
            *(f"| {ch['channel_name']} | {_component(ch, 'u_a')} | {_component(ch, 'u_b')} | {_component(ch, 'u_c')} | "
              + "；".join(str(item) for item in ((ch.get("primary_fit") or {}).get("u_a_basis"), ch.get("u_b_basis")) if item)
              + " |" for ch in ordered),
        ))
    if entries := result.get("u_a_entries"):
        details.extend(("| Channel | Group | u_A | Unit | Basis |", "| --- | --- | --- | --- | --- |"))
        details.extend(
            f"| `{row['channel_name']}` | `{row['group_label']}` | `{_component(row, 'u_a')}` | "
            f"{row.get('u_a_unit', '')} | {row.get('u_a_basis', '')} |" for row in entries
        )
    sections = [ReportSectionFact(heading, tuple(lines)) for heading, lines in ((BACKGROUND, background), (DETAILS, details)) if lines]
    for key, format_rows in (("grubbs_exclusions", format_grubbs_exclusion_disclosure),
                             ("grubbs_retained", format_grubbs_retention_disclosure)):
        if records := result.get(key):
            heading, _, body = format_rows(records).partition("\n\n")
            sections.append(ReportSectionFact(heading, tuple(body.splitlines())))
    return tuple(sections)


def _component(record: dict, component: str) -> str:
    if record.get(component + "_status") == "not_evaluated":
        return "N/A"
    value = record.get(component + "_formatted")
    if value in (None, "", "null", "ok", "None"):
        return "N/A"
    return str(value)


def extract_ranking(result: dict) -> RankingFact | None:
    ranking = result.get("cross_channel_linear_ranking") or {}
    if "ranking_mode" not in ranking or not ranking.get("groups"):
        return None
    preconditions = ranking["comparability_preconditions"]
    mode = ranking["ranking_mode"]
    if (preconditions.keys() != _PRECONDITIONS or any(type(value) is not bool for value in preconditions.values())
            or mode not in ("global_ranking", "grouped_rankings")
            or (mode == "global_ranking" and (not all(preconditions.values()) or len(ranking["groups"]) != 1))
            or (mode == "grouped_rankings" and ranking.get("ranked_channels"))):
        raise ValueError("Inconsistent global ranking and comparability preconditions")
    channel_keys = {channel.get("entity_key"): channel["channel_name"] for channel in result.get("channel_results", [])}
    groups = tuple(RankingGroup(
        group["input_unit"], group["measurand"], group["validation_count"], tuple(group["validation_range"] or ()),
        group["cv_split"], tuple(RankingEntry(
            item["entity_key"], item["channel"], finite_number(item["input_referred_loocv_rmse"]),
        ) for item in group["channels"]),
        tuple(item["entity_key"] for item in group["ranked_channels"]), tuple(group["reasons"]),
    ) for group in ranking["groups"])
    for group in groups:
        entries = {item.entity_key: item for item in group.channels}
        if any(channel_keys.get(item.entity_key) != item.channel_name for item in entries.values()):
            raise ValueError("Comparability group refers to an unknown channel entity")
        if set(group.ranked_keys) - entries.keys() or any(entries[key].rmse is None for key in group.ranked_keys):
            raise ValueError("Ranked channel is outside its comparability group or lacks numeric LOOCV")
    return RankingFact(mode, tuple(preconditions.items()), groups)
