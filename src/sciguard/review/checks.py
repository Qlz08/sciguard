"""Read-only metrology and reporting checks on a public artifact snapshot."""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import re
from itertools import pairwise
from typing import Any

from ..kernel.secrets import redact_secret_patterns
from ..metrology.curvature import arrhenius_comparison, curvature_features
from ..metrology.metrology import (
    cross_space_r2_claim,
    report_outlier_method_conflicts,
    temperature_scale,
    verify_residual_and_ranking_claims,
)
from .schemas import FORMATTING, REPORT_AGENT, Finding, Severity, Track

RESULT = "compute_result.json"
REPORT = "report_draft.md"
PLAN = "analysis_plan.json"
DATASET = "normalized_dataset.csv"
MAPPING = "row_mapping.json"
SCRIPT = "compute_script.py"
RUNTIME = "src/sciguard/metrology/analysis_plan_runtime.py"
REPLAY = "src/sciguard/metrology/replay.py"
_TRANSFORMED = {"exponential_arrhenius", "exponential_decay_growth", "power_law"}
_RANK_CLAIM = re.compile(
    r"best\s+linear\s+channel|highest\s+(?:linear\s+)?r\s*(?:\^?2|²)|"
    r"(?:lowest|smallest|最低)\s+(?:linear\s+)?loocv\s+rmse|最佳线性|线性最佳|最高\s*r\s*(?:\^?2|²)",
    re.IGNORECASE,
)


def add_finding(
    findings: list[Finding], rule: str, category: str, evidence: str,
    artifacts: list[str], modules: list[str], action: str, *,
    track: Track = "code", severity: Severity = "major",
) -> None:
    tier = "none" if track == "skill" else "tier1" if category == FORMATTING else "tier2"
    findings.append(Finding(
        finding_id=f"F-{len(findings) + 1:03d}", rule_id=rule, category=category,
        severity=severity, track=track, risk_tier=tier,
        evidence=redact_secret_patterns(evidence)[:1200], affected_artifacts=artifacts,
        suspected_modules=modules, recommended_action=action,
    ))


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if not isinstance(value, bool) and math.isfinite(number) else None


def _object(payloads: dict[str, bytes], name: str, findings: list[Finding]) -> dict:
    if name not in payloads:
        return {}
    try:
        value = json.loads(payloads[name])
        if not isinstance(value, dict):
            raise TypeError("expected a JSON object")
        return value
    except (ValueError, TypeError) as exc:
        add_finding(findings, "INVALID_ARTIFACT", "delivery", f"{name}: {exc}", [name],
                    [REPLAY], "Produce valid public JSON.", severity="critical")
        return {}


def _csv_rows(payloads: dict[str, bytes], findings: list[Finding]) -> list[dict]:
    if DATASET not in payloads:
        return []
    try:
        reader = csv.DictReader(io.StringIO(payloads[DATASET].decode("utf-8-sig"), newline=""), strict=True)
        rows = list(reader)
        if not reader.fieldnames or not rows or any(None in row for row in rows):
            raise ValueError("CSV is empty or wider than its header")
        return rows
    except (ValueError, csv.Error) as exc:
        add_finding(findings, "INVALID_ARTIFACT", "delivery", f"{DATASET}: {exc}", [DATASET],
                    [REPLAY], "Deliver a readable table with headers and measurement rows.", severity="critical")
        return []


def _host_path(script: str) -> str | None:
    tree = ast.parse(script)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        value = node.value
        if re.search(r"""(?i)(?:^|[\s"'])(?:[a-z]:[\\/]|\\\\[^\\\s]+\\[^\\\s]+)""", value):
            return f"Compute script contains a host path literal on line {node.lineno}."
        if re.match(r"^/(?:home|users|mnt|var|tmp)/", value, re.IGNORECASE) or (
            re.match(r"^/[\w.-]+/[\w.-]+", value)
            and not value.startswith(("/workspace/", "/usr/share/fonts/"))
        ):
            return f"Compute script contains a host path literal on line {node.lineno}."
    return None


def _append_delivery_checks(
    payloads: dict[str, bytes], digests: dict[str, str], rows: list[dict], findings: list[Finding],
) -> None:
    for name in (RESULT, PLAN, REPORT, DATASET, MAPPING, SCRIPT):
        if name not in payloads:
            add_finding(findings, "MISSING_DELIVERY_ARTIFACT", "delivery", f"Delivery is missing {name}.",
                        [name], [REPLAY], f"Export {name} as part of the reproducible delivery.", severity="critical")
    if SCRIPT in payloads:
        try:
            if evidence := _host_path(payloads[SCRIPT].decode("utf-8-sig")):
                add_finding(findings, "HOST_PATH_LITERAL", "delivery", evidence, [SCRIPT], [RUNTIME, REPLAY],
                            "Resolve input paths from the script directory or explicit arguments.", severity="critical")
        except (SyntaxError, ValueError) as exc:
            add_finding(findings, "INVALID_ARTIFACT", "delivery", f"Compute script cannot be parsed: {exc}",
                        [SCRIPT], [REPLAY], "Deliver a valid Python compute script.", severity="critical")
    mapping = _object(payloads, MAPPING, findings)
    if mapping and rows:
        entries = mapping.get("records")
        match = (isinstance(entries, list) and len(entries) == len(rows)
                 and all(isinstance(entry, dict) and row.get("record_id") and entry.get("record_id") == row["record_id"]
                         for row, entry in zip(rows, entries)))
        if not match or mapping.get("dataset_sha256") != digests[DATASET]:
            add_finding(findings, "ROW_MAPPING_MISMATCH", "delivery", "Record mapping or CSV digest differs from the delivered table.",
                        [DATASET, MAPPING], [REPLAY], "Regenerate the row mapping from the exact delivered table.", severity="critical")


def _absent_type_b(record: dict, no_ledger: bool) -> bool:
    status = record.get("u_b_status")
    if status is None and _number(record.get("u_b")) == 0 and not (
        record.get("external_ledger_used") or record.get("external_ledger_uncertainty")
        or record.get("instrument_metadata_policy") == "strict_ledger"
    ):
        return True
    return (no_ledger or status == "not_evaluated") and (
        "u_b" not in record or record["u_b"] is not None or status != "not_evaluated"
    )


def _adjacent_exclusions(rows: list[dict], x_col: str, channel: str, labels: set[str]) -> tuple[str, str] | None:
    pairs = [(x, row["record_id"]) for row in rows if row.get("record_id")
             and (x := _number(row.get(x_col))) is not None and _number(row.get(channel)) is not None]
    ordered = [label for _, label in sorted(pairs, key=lambda pair: pair[0])]
    return next(((left, right) for left, right in pairwise(ordered)
                 if left in labels and right in labels), None)


def _append_fit_checks(result: dict, channels: list[dict], rows: list[dict], findings: list[Finding]) -> None:
    no_ledger = result.get("instrument_metadata_policy") == "data_only_no_ledger"
    if result and _absent_type_b(result, no_ledger):
        add_finding(findings, "MISSING_TYPE_B", "uncertainty", "The main result lacks null u_B with status not_evaluated.",
                    [RESULT], [RUNTIME], "Represent missing instrument uncertainty explicitly and label the evaluated basis.")
    exclusions = result.get("grubbs_exclusions") or []
    for ch in channels:
        name = ch["channel_name"]
        model = ch.get("primary_model")
        fit = ch.get("primary_fit") or {}
        diagnostic = ch.get("grubbs_check") or {}
        if _absent_type_b(ch, no_ledger and ("u_b" in ch or "u_b_status" in ch)):
            add_finding(findings, "MISSING_TYPE_B", "uncertainty", f"{name}: u_B and its status contradict the missing ledger.",
                        [RESULT], [RUNTIME], "Set u_B to null and mark it not_evaluated.")
        if model == "piecewise_spline" and any(value is not None for value in (
            fit.get("u_a_value"), ch.get("u_a"), ch.get("u_c_raw"),
            *(entry.get("u_a_value") for entry in result.get("u_a_entries") or []
              if entry.get("channel_name") == name and entry.get("group_label") == "all_points"),
        )):
            add_finding(findings, "SPLINE_SECANT_UNCERTAINTY", "uncertainty", f"{name}: spline slope variation is reported as uncertainty.",
                        [RESULT], [RUNTIME], "Publish descriptive local-sensitivity intervals and no regression uncertainty.")
        removed = {str(item.get("label") or item.get("record_id")) for item in exclusions if item.get("channel_name") == name}
        removed.update(str(item.get("label") or item.get("record_id")) for item in diagnostic.get("outliers") or []
                       if item.get("excluded") is True)
        if model in _TRANSFORMED and removed and diagnostic.get("fit_space") != "ln(y)":
            add_finding(findings, "OUTLIER_FIT_SPACE", "outlier_diagnostics",
                        f"{name}: {len(removed)} exclusions with fit_space={diagnostic.get('fit_space')!r} for {model}.",
                        [RESULT], [RUNTIME], "Diagnose outliers on the residuals of the fitted log response.")
        if model != "summary_stats" and len(removed) > 1:
            adjacent = _adjacent_exclusions(rows, result.get("x_column", ""), name, removed)
            if adjacent:
                add_finding(findings, "ADJACENT_EXCLUSIONS", "outlier_diagnostics",
                            f"{name}: {adjacent[0]} and {adjacent[1]} were adjacent along the fitted axis.",
                            [RESULT, DATASET], [RUNTIME], "Retain adjacent observations and report a sensitivity comparison.")


def _append_alpha_checks(result: dict, channels: list[dict], findings: list[Finding]) -> None:
    if result.get("experiment_type") != "multi_sensor_thermometry":
        return
    top = result.get("derived_alpha") or {}
    for ch in channels:
        name = ch["channel_name"]
        fit = ch.get("primary_fit") or {}
        if ch.get("primary_model") != "linear" or fit.get("status") != "ok" or not re.search(
            r"(?:^|[\W_])(?:rtd|pt1000?)(?=$|[\W_])", name, re.IGNORECASE,
        ):
            continue
        scale = temperature_scale(result.get("x_unit_literal"))
        m, b = _number(fit.get("slope")), _number(fit.get("intercept"))
        r0 = None if m is None or b is None or scale is None else m * (273.15 if scale == "K" else 0) + b
        alpha = ch.get("derived_alpha")
        if r0 is not None and r0 <= max(1e-30, 1e-12 * max(abs(b), abs(m * 273.15))) and (
            ch.get("derived_alpha_warning") and alpha is None
        ):
            continue
        numeric = ("value_raw", "u_a_raw", "r0_value", "r0_stderr")
        valid = (isinstance(alpha, dict) and alpha.get("formula") == "m / R_0" and alpha.get("symbol") == "alpha"
                 and alpha.get("unit") == "℃^-1" and all(isinstance(alpha.get(key), (int, float))
                 and _number(alpha[key]) is not None for key in numeric)
                 and bool(alpha.get("formatted")) and bool(alpha.get("basis"))
                 and alpha["r0_value"] > 0 and alpha["r0_stderr"] >= 0 and alpha["u_a_raw"] >= 0
                 and isinstance(top, dict) and top.get(name) == alpha)
        if valid and r0 is not None:
            valid = r0 > 0 and math.isclose(alpha["r0_value"], r0, rel_tol=1e-9) and math.isclose(
                alpha["value_raw"], m / r0, rel_tol=1e-9, abs_tol=1e-15,
            )
        if not valid:
            add_finding(findings, "RTD_DERIVED_ALPHA", "derived_quantity", f"{name}: missing or inconsistent RTD temperature coefficient.",
                        [RESULT], [RUNTIME], "Use the fitted resistance at 0 °C and propagate the OLS covariance.")


def _uncertainty_placeholders(report: str):
    columns: list[int] = []
    lines = report.splitlines()
    for index, line in enumerate(lines):
        if "|" not in line:
            columns = []
            continue
        cells = re.split(r"(?<!\\)\|", line)
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if re.fullmatch(r"\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*", following):
            columns = [position for position, label in enumerate(cells)
                       if re.search(r"(?i)u_?[abc]\b|u_[abc]_formatted|(?:[AB]类|合成)(?:标准)?不确定度",
                                    re.sub(r"[{}$\s]", "", label))
                       and not re.search(r"basis|依据|说明", label, re.IGNORECASE)]
        elif any(position < len(cells) and cells[position].strip(" `*$").casefold() in {"ok", "null"} for position in columns):
            yield index + 1


def _curvature_channels(result: dict, plan: dict, channels: list[dict], rows: list[dict]) -> set[str]:
    probe = plan.get("probe_summary") or result.get("probe_summary") or {}
    warned = {ch["channel_name"] for ch in probe.get("channels", []) if ch.get("systematic_curvature_detected") is True}
    for ch in channels:
        name = ch["channel_name"]
        if ch.get("systematic_curvature_detected") is True:
            warned.add(name)
        if ch.get("primary_model") != "linear" or name in warned:
            continue
        pairs = [(x, y) for row in rows if (x := _number(row.get(result.get("x_column", "")))) is not None
                 and (y := _number(row.get(name))) is not None]
        if len(pairs) >= 7:
            xs, ys = zip(*pairs)
            features = curvature_features(xs, ys, None)
            if features["systematic_curvature_detected"]:
                warned.add(name)
    return warned


def _append_report_checks(
    report: str, result: dict, plan: dict, channels: list[dict], rows: list[dict], findings: list[Finding],
) -> None:
    if lines := list(_uncertainty_placeholders(report)):
        add_finding(findings, "REPORT_NULL_UNCERTAINTY", FORMATTING, f"Uncertainty table cells on lines {lines} contain ok/null.",
                    [REPORT], [REPORT_AGENT], "Render unavailable uncertainty as N/A and preserve its basis.", severity="minor")
    for failure in verify_residual_and_ranking_claims(report, {**result, "channel_results": channels}):
        rule = "REPORT_RESIDUAL_SPACE" if "raw residual plot" in failure else (
            "REPORT_RANKING" if "ranking mismatch" in failure else "REPORT_UNCERTAINTY_CLAIM"
        )
        add_finding(findings, rule, "scientific_narrative", failure, [REPORT, RESULT], [REPORT_AGENT],
                    "Align the narrative with the measured values and definitions.", track="skill")
    for name in sorted(_curvature_channels(result, plan, channels, rows)):
        mentioned = [line for line in report.splitlines() if name.casefold() in line.casefold()]
        if any(_RANK_CLAIM.search(line) for line in mentioned) and not any(
            re.search(r"curvature|nonlinearity|U.shape|曲率|弯曲|非线性", line, re.IGNORECASE) for line in mentioned
        ):
            add_finding(findings, "REPORT_IGNORED_CURVATURE", "scientific_narrative",
                        f"The narrative calls {name} the leading linear channel without disclosing detected curvature.",
                        [REPORT, RESULT, DATASET], [REPORT_AGENT], "State the curvature evidence alongside the ranking.", track="skill")
    if re.search(r"strict prohibition|mandatory_disclosures|system prompt|负向禁令|内部提示词", report, re.IGNORECASE):
        add_finding(findings, "REPORT_INTERNAL_DIRECTIVE", "scientific_narrative", "Report prose contains internal instruction wording.",
                    [REPORT], [REPORT_AGENT], "Present the verified metrology statements directly.", track="skill", severity="minor")


def _append_axiom_checks(payloads, result, plan, channels, rows, report, findings):
    standardized = "standardized_residuals.png"
    registered = result.get("standardized_residual_plot")
    if result and (not payloads.get(standardized, b"").startswith(b"\x89PNG\r\n\x1a\n")
                   or registered != {"file": standardized, "kind": "standardized"}):
        add_finding(findings, "MISSING_STANDARDIZED_RESIDUAL_PLOT", "delivery",
                    "Standardized residual figure or matching metadata is missing.",
                    [RESULT, standardized], [RUNTIME, REPLAY], "Publish the separate dimensionless residual figure.")

    for conflict in report_outlier_method_conflicts(report, channels):
        add_finding(findings, "OUTLIER_METHOD_MISMATCH", "scientific_narrative", conflict,
                    [REPORT, RESULT], [REPORT_AGENT], "Use the diagnostic label from the calculation.", track="skill")

    records = [("main", result), *[(ch["channel_name"], ch) for ch in channels]]
    records += [(f"{name} alpha", record["derived_alpha"]) for name, record in records
                if isinstance(record.get("derived_alpha"), dict) and "u_a_raw" in record["derived_alpha"]]
    for name, record in records:
        if (record.get("u_b_status") == "not_evaluated" or record.get("u_b") is None) and any(
            _number(record.get(key)) is not None for key in ("u_c", "u_c_raw", "u_c_formatted")
        ):
            add_finding(findings, "UC_POPULATED_WITHOUT_UB", "uncertainty",
                        f"{name}: combined uncertainty is populated with no evaluated u_B.",
                        [RESULT], [RUNTIME], "Set u_c fields to null and retain the separately evaluated u_A.")

    script = payloads.get(SCRIPT, b"").decode("utf-8-sig", errors="replace")
    calls_node_smoothing = len(re.findall(r"(?m)^(?!\s*def\s).*\b(?:_smooth_local_knots|median_filter)\s*\(", script)) > 0
    planner = plan.get("plan") or plan
    plan_channels = {c["channel_name"]: c for c in planner.get("channel_plans") or []
                     if isinstance(c, dict) and c.get("channel_name")}
    for ch in channels:
        name = ch["channel_name"]
        fit = ch.get("primary_fit") or {}
        rationale = str(plan_channels.get(name, {}).get("rationale") or "")
        if name.casefold() in str(planner.get("planner_notes", "")).casefold():
            rationale += "\n" + str(planner["planner_notes"])
        comparisons = ch.get("model_comparison") or (plan.get("model_comparisons") or {}).get(name, {}).get("model_comparison", {})
        has_cv = isinstance(comparisons, dict) and sum(
            isinstance(candidate, dict) and _number(candidate.get("same_scale_loocv_rmse")) is not None
            for candidate in comparisons.values()
        ) >= 2
        legacy_pair = ch.get("primary_model") in _TRANSFORMED and (
            _number(fit.get("r2_log")) is not None and _number((ch.get("comparison_fit") or {}).get("r2")) is not None
        )
        if cross_space_r2_claim(rationale) or (legacy_pair and not has_cv):
            add_finding(findings, "CROSS_SPACE_R2_COMPARISON", "model_comparison",
                        f"{name}: transformed and original-scale R² are used without a valid same-scale comparison.",
                        [PLAN, RESULT], [RUNTIME], "Compare original-response LOOCV on identical valid observations.")

        if ch.get("primary_model") == "exponential_arrhenius":
            pairs = [(x, y) for row in rows if (x := _number(row.get(result.get("x_column", "")))) is not None
                     and (y := _number(row.get(name))) is not None]
            independent = arrhenius_comparison(
                *zip(*pairs), celsius=temperature_scale(result.get("x_unit_literal")) != "K",
            ) if pairs else {}
            flagged = any((source.get("inv_t_curvature") or {}).get("detected") is True for source in (fit, ch, independent))
            if flagged and fit.get("model_approximation_status", ch.get("model_approximation_status")) != (
                "first_order_constant_b_approximation"
            ):
                add_finding(findings, "UNFLAGGED_INV_T_CURVATURE", "model_comparison",
                            f"{name}: a systematic inverse-temperature curvature signal lacks the constant-B approximation label.",
                            [RESULT, DATASET], [RUNTIME], "Disclose the first-order approximation and original-scale LOOCV errors.")

        method = fit.get("smoothing_method") or ch.get("smoothing_method")
        smoothed = ch.get("smoothing_applied", fit.get("smoothing_applied"))
        model_smooths = ch.get("primary_model") in {"piecewise_spline", "asymmetric_peak"} and calls_node_smoothing
        if not (smoothed is True or (smoothed is None and method) or model_smooths):
            continue
        errors = ch.get("local_error_summary") or fit.get("local_error_summary") or {}
        disclosures = [line for line in report.splitlines() if name.casefold() in line.casefold()]
        if (smoothed is not True or not method
                or not all(key in errors for key in ("max_rel_error_pct", "max_abs_error", "worst_point_x"))
                or not any(re.search(r"smooth|平滑", line, re.IGNORECASE) for line in disclosures)
                or not any(re.search(r"worst|local (?:absolute |relative )?error|局部(?:绝对|相对)?误差", line,
                                     re.IGNORECASE) for line in disclosures)):
            add_finding(findings, "UNDISCLOSED_SMOOTHING_LOCAL_ERROR", "local_error",
                        f"{name}: smoother lacks local error evidence or report disclosure.",
                        [RESULT, REPORT], [RUNTIME, REPORT_AGENT], "Publish the smoothing method and worst local errors.")


def deterministic_checks(payloads: dict[str, bytes], digests: dict[str, str]) -> tuple[list[Finding], dict]:
    findings: list[Finding] = []
    result = _object(payloads, RESULT, findings)
    plan = _object(payloads, PLAN, findings)
    rows = _csv_rows(payloads, findings)
    report = payloads.get(REPORT, b"").decode("utf-8-sig", errors="replace")
    _append_delivery_checks(payloads, digests, rows, findings)
    channels = [ch for ch in result.get("channel_results") or []
                if isinstance(ch, dict) and isinstance(ch.get("channel_name"), str)]
    _append_fit_checks(result, channels, rows, findings)
    _append_alpha_checks(result, channels, findings)
    _append_report_checks(report, result, plan, channels, rows, findings)
    _append_axiom_checks(payloads, result, plan, channels, rows, report, findings)
    return findings, {"result": result, "report": report, "columns": list(rows[0]) if rows else [], "row_count": len(rows)}
