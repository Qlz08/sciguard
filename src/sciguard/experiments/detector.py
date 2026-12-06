"""Hybrid structural + LLM experiment-type detector and dynamic contract proposer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..kernel.gateway import ToolGateway
from ..kernel.llm_client import LLMClient
from ..kernel.schemas import (
    DynamicExperimentSpec,
    ExperimentDetectionResult,
    Lease,
    Role,
    SopStep,
)
from ..kernel.state_machine import TaskStateMachine
from .registry import get_default_registry

_DETECT_SYSTEM_PROMPT = """You are the SciGuard Experiment Classifier.
Inspect ONLY the sanitized headers, up to 5 sanitized preview rows, and registered experiment profiles.
Classify the dataset into one of the registered `experiment_type` IDs.
If the dataset clearly does NOT fit any specialized profile, select `"generic_physics"`.

Important distinction rules:
- `multi_sensor_thermometry`: A single temperature column (`t/℃`, `temperature`, `T/K`, etc.) paired with 3 or more distinct sensor channels (e.g., RTD, PTC, NTC, PN junction, LM35, AD590, thermocouple, thermopile). Do NOT misclassify a multi-sensor table as `metal_resistance`.
- `metal_resistance`: Single-channel metal resistance vs temperature (at most 1-2 resistance columns).
- `pendulum_g`: Simple pendulum measurements (length, cycles/N, total time or period).
- `iv_characteristic`: Voltage vs Current (V-I / I-V characteristic).
- `mechanics_linear_fit`: Hooke's law / force-extension or simple linear x-y mechanics data without multi-parameter optical-lever indirect formula.
- `youngs_modulus_optical_lever`: Young's modulus optical-lever experiment combining wire/lever geometry parameters (L, D, b, d) and load/unload scale reading vs mass series.
- `generic_physics`: Any other physics experiment (optics, photoelectric effect, acoustics, thermodynamics, RC decay, etc.).

Return ONLY valid JSON:
{
  "predicted_type": "<registered_experiment_type>",
  "confidence": 0.95,
  "rationale": "concise evidence citing column headers",
  "candidates": [
    {"experiment_type": "<id>", "score": 0.95, "reason": "..."}
  ]
}"""

_DYNAMIC_SPEC_SYSTEM_PROMPT = """You are the SciGuard Dynamic Experiment Contract Designer (`generic_physics`).
Inspect ONLY the sanitized headers and 5 sanitized preview rows.
Propose a structured `DynamicExperimentSpec` identifying the independent variable (`x_column`), dependent numeric columns (`y_columns`), exact raw unit literals preserved from headers, and recommended statistical/fitting model (`linear`, `polynomial`, `exponential`, or `summary_stats`).

STRICT RULES:
1. `x_column` and every item in `y_columns` MUST be exact strings copied from `sanitized_headers` (excluding metadata columns like `record_id`, `experiment_date`, `notes`, `operator`).
2. NEVER invent fake columns or trigger unit conversion (`cm->m`, `K->C`).
3. Choose `"linear"` when physical variables follow a straight line (e.g. photoelectric stopping voltage vs frequency, Ohm's law, Hooke's law), `"polynomial"` for quadratic/curved relations, `"exponential"` for decay/growth curves, or `"summary_stats"` if non-regression.

Return ONLY valid JSON:
{
  "experiment_name": "short descriptive title",
  "x_column": "<exact header name>",
  "x_unit_literal": "<unit or empty string>",
  "y_columns": ["<exact header name>"],
  "y_unit_literals": {"<y_col>": "<unit or empty string>"},
  "recommended_model": "linear | polynomial | exponential | summary_stats",
  "polynomial_degree": 2
}"""

_META_COL_RE = re.compile(
    r"^(record_id|id|序号|experiment_date|date|日期|operator|实验者|notes|remark|备注|device_id|timer_id|therm_id)$",
    re.IGNORECASE,
)
_TEMP_COL_RE = re.compile(r"(?:^|[^a-z])(temp|temperature|t_c|t/℃|t/c|t/k)(?:$|[^a-z])|温度|℃", re.IGNORECASE)
_SENSOR_COL_RE = re.compile(
    r"(rtd|ptc|ntc|pn|lm35|ad590|热电偶|热电堆|thermocouple|thermopile|resist|ohm|/[kKmMμu]?[ΩωVAm]+)",
    re.IGNORECASE,
)
_LENGTH_COL_RE = re.compile(r"(length|摆长|^l[/_\(\[]|^l$)", re.IGNORECASE)
_PENDULUM_TIME_COL_RE = re.compile(r"(total_time|t_50|cycles|周期|振荡|timer_id)", re.IGNORECASE)
_VOLTAGE_COL_RE = re.compile(r"(voltage|volt|电压|^u[/_\(\[]|^v[/_\(\[]|mv$)", re.IGNORECASE)
_CURRENT_COL_RE = re.compile(r"(current|amp|电流|^i[/_\(\[]|ma$|ua$)", re.IGNORECASE)
_MECH_X_RE = re.compile(r"(x_value|force|load|mass|砝码|拉力|载荷|extension|伸长)", re.IGNORECASE)


def _is_numeric_preview_col(header: str, preview_rows: list[dict[str, Any]]) -> bool:
    if _META_COL_RE.match(header.strip()):
        return False
    vals = [str(r.get(header, "")).strip() for r in preview_rows]
    num_hits = 0
    for v in vals:
        if not v:
            continue
        try:
            float(v)
            num_hits += 1
        except ValueError:
            continue
    return num_hits >= 1


def _heuristic_scores(headers: list[str], preview_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute structural/keyword confidence scores across registered profiles."""
    non_meta = [h for h in headers if not _META_COL_RE.match(h.strip())]
    has_temp = any(_TEMP_COL_RE.search(h) for h in non_meta)
    sensor_cols = [h for h in non_meta if not _TEMP_COL_RE.search(h) and _SENSOR_COL_RE.search(h)]
    numeric_cols = [h for h in non_meta if _is_numeric_preview_col(h, preview_rows)]

    scores: dict[str, tuple[float, str]] = {}

    # 1) Multi-sensor thermometry: temp col + >= 3 distinct sensor channels
    if has_temp and len(sensor_cols) >= 3:
        scores["multi_sensor_thermometry"] = (
            0.96,
            f"Detected temperature column paired with {len(sensor_cols)} sensor channels: {sensor_cols}",
        )
    elif has_temp and len(numeric_cols) >= 4:
        scores["multi_sensor_thermometry"] = (
            0.85,
            f"Detected temperature column paired with {len(numeric_cols) - 1} numeric channels",
        )

    # 2) Pendulum g
    has_len = any(_LENGTH_COL_RE.search(h) for h in non_meta)
    pend_hits = sum(1 for h in headers if _PENDULUM_TIME_COL_RE.search(h))
    if has_len and pend_hits >= 1:
        scores["pendulum_g"] = (0.95, "Detected length + oscillation cycle/time headers")

    # 3) Metal resistance (single-channel)
    if has_temp and any(re.search(r"(resist|ohm|Ω|电阻)", h, re.IGNORECASE) for h in non_meta):
        mr_score = 0.40 if "multi_sensor_thermometry" in scores else 0.92
        scores["metal_resistance"] = (mr_score, "Detected temperature + resistance headers")

    # 4) I-V characteristic
    has_volt = any(_VOLTAGE_COL_RE.search(h) for h in non_meta)
    has_curr = any(_CURRENT_COL_RE.search(h) for h in non_meta)
    if has_volt and has_curr and not has_temp:
        scores["iv_characteristic"] = (0.92, "Detected voltage and current columns without temperature")

    # 5) Young's modulus optical lever (multi-section parameter + hysteresis / L,D,b,d preview)
    param_vals_in_preview = {
        str(r.get("parameter") or r.get("param") or "").strip().lower()
        for r in preview_rows
        if isinstance(r, dict)
    }
    if {"l", "d", "b"}.issubset(param_vals_in_preview) or (
        any("n_load" in h.lower() or "load" in h.lower() for h in non_meta)
        and any("n_unload" in h.lower() or "unload" in h.lower() for h in non_meta)
    ):
        scores["youngs_modulus_optical_lever"] = (
            0.93,
            "Detected Young's modulus optical-lever parameters (L, D, b, d) or load/unload hysteresis headers",
        )

    # 6) Mechanics linear fit
    mech_hits = sum(1 for h in non_meta if _MECH_X_RE.search(h))
    if ({"x_value", "y_value"}.issubset(set(headers))) or mech_hits >= 2:
        scores["mechanics_linear_fit"] = (0.86, "Detected mechanics force/extension/x-y fit columns")

    scores.setdefault("generic_physics", (0.55, "Fallback general physics statistical & regression mode"))

    ordered = sorted(
        (
            {"experiment_type": k, "score": round(v[0], 3), "reason": v[1]}
            for k, v in scores.items()
        ),
        key=lambda item: item["score"],
        reverse=True,
    )
    return ordered


def detect_experiment_type(
    gateway: ToolGateway,
    preview: dict[str, Any],
    role: Role = Role.L1_ORCHESTRATOR,
    llm_client: LLMClient | None = None,
    use_llm: bool = True,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
) -> ExperimentDetectionResult:
    """Classify dataset experiment_type using sanitized preview + structural heuristics + LLM."""
    source_path = str(preview.get("source_path") or "")
    with gateway.track_tool_call(
        role=role,
        tool_name="inspect_raw_dataset",
        sop_step=SopStep.SOP_01_INTAKE,
        state_machine=state_machine,
        lease=lease,
        args_summary=f"detect_experiment_type source={Path(source_path).name if source_path else 'unknown'} use_llm={use_llm}",
    ) as trace:
        res = _detect_experiment_type_impl(
            gateway=gateway,
            preview=preview,
            role=role,
            llm_client=llm_client,
            use_llm=use_llm,
            state_machine=state_machine,
        )
        trace.result_summary = f"predicted={res.predicted_type} conf={res.confidence}"
        return res


def _detect_experiment_type_impl(
    gateway: ToolGateway,
    preview: dict[str, Any],
    role: Role = Role.L1_ORCHESTRATOR,
    llm_client: LLMClient | None = None,
    use_llm: bool = True,
    state_machine: TaskStateMachine | None = None,
) -> ExperimentDetectionResult:
    source_path = str(preview.get("source_path") or "")
    gateway.resolve_safe_path(
        candidate_path=source_path,
        mode="read",
        role=role,
        sop_step=SopStep.SOP_01_INTAKE,
        state_machine=state_machine,
    )

    registry = get_default_registry()
    raw_headers = [str(h) for h in (preview.get("headers") or [])]
    sanitized_headers = [str(h) for h in (preview.get("sanitized_headers") or raw_headers)]
    preview_rows = list((preview.get("preview_rows") or [])[:5])

    heuristics = _heuristic_scores(raw_headers, preview_rows)
    top_h = heuristics[0]

    if not use_llm:
        return ExperimentDetectionResult(
            predicted_type=top_h["experiment_type"],
            confidence=float(top_h["score"]),
            rationale=str(top_h["reason"]),
            candidates=heuristics,
            used_llm=False,
        )

    profiles_summary = [
        {
            "experiment_type": p.experiment_type,
            "display_name": p.display_name,
            "description": p.description,
            "required_columns": sorted(p.required_columns),
        }
        for p in registry.list_profiles()
    ]
    user_payload = {
        "registered_profiles": profiles_summary,
        "sanitized_headers": sanitized_headers,
        "preview_rows": preview_rows,
        "structural_candidates": heuristics,
    }
    client = llm_client or LLMClient()
    llm_resp, _ = client.chat_json(
        system_prompt=_DETECT_SYSTEM_PROMPT,
        user_prompt=json.dumps(user_payload, ensure_ascii=False, indent=2),
        sop_step=SopStep.SOP_01_INTAKE,
        role=role,
        state_machine=state_machine,
        max_tokens=1024,
    )

    llm_type = str(llm_resp.get("predicted_type") or "").strip()
    if not registry.has(llm_type):
        llm_type = "generic_physics"
    try:
        llm_conf = max(0.0, min(1.0, float(llm_resp.get("confidence", 0.5))))
    except (TypeError, ValueError):
        llm_conf = 0.5
    llm_rationale = str(llm_resp.get("rationale") or "")

    # Reconcile deterministic multi-channel & specialized structural matches against LLM confusion
    predicted = llm_type
    confidence = llm_conf
    rationale = llm_rationale or str(top_h["reason"])

    if top_h["experiment_type"] == "multi_sensor_thermometry" and float(top_h["score"]) >= 0.90:
        predicted = "multi_sensor_thermometry"
        confidence = max(confidence, float(top_h["score"]))
        rationale = f"{top_h['reason']}; {llm_rationale}".strip("; ")
    elif top_h["experiment_type"] == "pendulum_g" and float(top_h["score"]) >= 0.90:
        predicted = "pendulum_g"
        confidence = max(confidence, float(top_h["score"]))
    elif top_h["experiment_type"] == "generic_physics" and llm_type != "generic_physics" and llm_conf < 0.78:
        predicted = "generic_physics"
        confidence = max(0.65, 1.0 - llm_conf)
        rationale = f"Low specialized match confidence ({llm_conf:.2f}); routed to generic_physics fallback."

    # Build deduplicated Top-K candidates, always keeping generic_physics visible if uncertain
    cand_map: dict[str, dict[str, Any]] = {}
    cand_map[predicted] = {"experiment_type": predicted, "score": round(confidence, 3), "reason": rationale}
    for item in (llm_resp.get("candidates") or []):
        if isinstance(item, dict):
            et = str(item.get("experiment_type") or "").strip()
            if registry.has(et) and et not in cand_map:
                cand_map[et] = {
                    "experiment_type": et,
                    "score": float(item.get("score", 0.5)),
                    "reason": str(item.get("reason", "")),
                }
    for item in heuristics:
        et = item["experiment_type"]
        if et not in cand_map:
            cand_map[et] = item
    if "generic_physics" not in cand_map:
        cand_map["generic_physics"] = {
            "experiment_type": "generic_physics",
            "score": 0.5,
            "reason": "Universal statistical & integrity fallback",
        }

    candidates = sorted(cand_map.values(), key=lambda c: float(c.get("score", 0.0)), reverse=True)
    return ExperimentDetectionResult(
        predicted_type=predicted,
        confidence=round(confidence, 3),
        rationale=rationale,
        candidates=candidates,
        used_llm=True,
    )


def propose_dynamic_experiment_spec(
    gateway: ToolGateway,
    preview: dict[str, Any],
    role: Role = Role.L1_ORCHESTRATOR,
    llm_client: LLMClient | None = None,
    state_machine: TaskStateMachine | None = None,
    lease: Lease | None = None,
) -> DynamicExperimentSpec:
    """Propose a validated DynamicExperimentSpec for generic_physics from 5-row sanitized preview."""
    src_str = str(preview.get("source_path") or "")
    with gateway.track_tool_call(
        role=role,
        tool_name="inspect_raw_dataset",
        sop_step=SopStep.SOP_01_INTAKE,
        state_machine=state_machine,
        lease=lease,
        args_summary=f"propose_dynamic_spec source={Path(src_str).name if src_str else 'unknown'}",
    ) as trace:
        spec = _propose_dynamic_experiment_spec_impl(
            gateway=gateway,
            preview=preview,
            role=role,
            llm_client=llm_client,
            state_machine=state_machine,
        )
        trace.result_summary = f"x={spec.x_column} y={len(spec.y_columns)} model={spec.recommended_model}"
        return spec


def _propose_dynamic_experiment_spec_impl(
    gateway: ToolGateway,
    preview: dict[str, Any],
    role: Role = Role.L1_ORCHESTRATOR,
    llm_client: LLMClient | None = None,
    state_machine: TaskStateMachine | None = None,
) -> DynamicExperimentSpec:
    gateway.resolve_safe_path(
        candidate_path=str(preview.get("source_path") or ""),
        mode="read",
        role=role,
        sop_step=SopStep.SOP_01_INTAKE,
        state_machine=state_machine,
    )

    raw_headers = [str(h) for h in (preview.get("headers") or [])]
    sanitized_headers = [str(h) for h in (preview.get("sanitized_headers") or raw_headers)]
    preview_rows = list((preview.get("preview_rows") or [])[:5])
    sanitized_to_raw = {
        sanitized_headers[i]: raw_headers[i] for i in range(min(len(raw_headers), len(sanitized_headers)))
    }
    numeric_cols = [h for h in raw_headers if _is_numeric_preview_col(h, preview_rows)]
    if len(numeric_cols) < 2:
        numeric_cols = [h for h in raw_headers if not _META_COL_RE.match(h.strip())]

    client = llm_client or LLMClient()
    llm_resp, _ = client.chat_json(
        system_prompt=_DYNAMIC_SPEC_SYSTEM_PROMPT,
        user_prompt=json.dumps(
            {
                "source_filename": str(preview.get("source_path") or "").split("\\")[-1].split("/")[-1],
                "sanitized_headers": sanitized_headers,
                "preview_rows": preview_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        sop_step=SopStep.SOP_01_INTAKE,
        role=role,
        state_machine=state_machine,
        max_tokens=1024,
    )

    raw_set = set(raw_headers)
    x_col = str(llm_resp.get("x_column") or "").strip()
    if x_col not in raw_set and x_col in sanitized_to_raw:
        x_col = sanitized_to_raw[x_col]
    if x_col not in raw_set:
        x_col = numeric_cols[0] if numeric_cols else raw_headers[0]

    y_cols: list[str] = []
    for cand in (llm_resp.get("y_columns") or []):
        cs = str(cand).strip()
        if cs not in raw_set and cs in sanitized_to_raw:
            cs = sanitized_to_raw[cs]
        if cs in raw_set and cs != x_col and cs not in y_cols:
            y_cols.append(cs)
    if not y_cols:
        y_cols = [c for c in numeric_cols if c != x_col] or [c for c in raw_headers if c != x_col][:1]

    raw_model = str(llm_resp.get("recommended_model") or "linear").strip().lower()
    if raw_model not in {"linear", "polynomial", "exponential", "summary_stats"}:
        raw_model = "linear"
    try:
        deg = max(2, min(4, int(llm_resp.get("polynomial_degree") or 2)))
    except (TypeError, ValueError):
        deg = 2

    y_units_raw = llm_resp.get("y_unit_literals") or {}
    y_units: dict[str, str] = {}
    if isinstance(y_units_raw, dict):
        for yc in y_cols:
            y_units[yc] = str(y_units_raw.get(yc, ""))

    return DynamicExperimentSpec(
        experiment_name=str(llm_resp.get("experiment_name") or "Generic Physics Experiment"),
        x_column=x_col,
        x_unit_literal=str(llm_resp.get("x_unit_literal") or ""),
        y_columns=y_cols,
        y_unit_literals=y_units,
        recommended_model=raw_model,  # type: ignore[arg-type]
        polynomial_degree=deg,
    )
