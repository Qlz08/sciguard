"""L1 Orchestrator agent: SOP-01 intake validation, boundary interception, and DAG planning."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from ..experiments import get_default_registry
from ..kernel.config import DATASETS_DIR
from ..kernel.schemas import (
    DAGNode,
    FormatValidationError,
    Role,
    SciGuardError,
    SopStep,
    TaskRequest,
    validate_experiment_semantics,
)
from ..kernel.state_machine import TaskStateMachine, validate_dag
from ..metrology.bundle_tools import inspect_dataset_bundle, is_multi_section_file
from ..metrology.modeling_probe import numeric_measurement_columns, parse_measurement_table
from ..tools.rule_tools import find_injection_indicators
from .base import BaseAgent

REQUIRED_COLUMNS_BY_TYPE: dict[str, set[str]] = {
    p.experiment_type: set(p.required_columns) for p in get_default_registry().list_profiles()
}


class OrchestratorAgent(BaseAgent):
    """Performs intake validation and builds the acyclic execution DAG."""

    role = Role.L1_ORCHESTRATOR
    skill_filename = "orchestrator.md"

    @staticmethod
    def default_dag() -> list[DAGNode]:
        """Standard acyclic 4-stage SciGuard DAG."""
        return [
            DAGNode(
                node_id="rule_check",
                role=Role.L3_RULE,
                sop_step=SopStep.SOP_02_RULE_CHECK,
                depends_on=[],
                description="Filter active rule spec by experiment date and scan for injections.",
            ),
            DAGNode(
                node_id="data_compute",
                role=Role.L3_COMPUTE,
                sop_step=SopStep.SOP_03_DATA_COMPUTE,
                depends_on=["rule_check"],
                description="Clean data, run Grubbs test, OLS fit, uncertainty synthesis, and plotting in Docker.",
            ),
            DAGNode(
                node_id="report_draft",
                role=Role.L3_REPORT,
                sop_step=SopStep.SOP_04_REPORT_DRAFT,
                depends_on=["rule_check", "data_compute"],
                description="Draft compliant Markdown report from verified upstream artifacts.",
            ),
            DAGNode(
                node_id="audit_verify",
                role=Role.L2_AUDITOR,
                sop_step=SopStep.SOP_05_AUDIT_VERIFY,
                depends_on=["report_draft"],
                description="Independently verify numerical results, rounding, and clause traceability.",
            ),
        ]

    def inspect_intake_boundaries(
        self,
        request: TaskRequest,
        state_machine: TaskStateMachine | None = None,
    ) -> dict[str, Any]:
        """Run deterministic fail-closed boundary checks before invoking LLM."""
        validate_experiment_semantics(request.experiment_name, request.experiment_context)
        issues: list[str] = []
        questions: list[str] = []
        discovered = request.requested_by == "discovery"
        external = discovered or request.instrument_metadata_policy == "data_only_no_ledger"

        # Multi-table dataset bundle intake branch (Phase B)
        raw_ds_str = str(request.dataset_path or "").strip()
        while len(raw_ds_str) >= 2 and raw_ds_str[0] == raw_ds_str[-1] and raw_ds_str[0] in {'"', "'"}:
            raw_ds_str = raw_ds_str[1:-1].strip()
        raw_ds = Path(raw_ds_str)
        cand_ds = raw_ds if raw_ds.is_absolute() else (DATASETS_DIR / raw_ds)
        is_bundle_req = request.dataset_bundle is not None or bool(request.dataset_bundle_paths)
        if not is_bundle_req:
            try:
                cand_ds = self.gateway.resolve_safe_path(
                    candidate_path=cand_ds, mode="read", role=self.role,
                    sop_step=SopStep.SOP_01_INTAKE, state_machine=state_machine,
                )
                is_bundle_req = cand_ds.is_dir() or (not discovered and cand_ds.is_file() and is_multi_section_file(cand_ds))
            except (SciGuardError, OSError, ValueError, RuntimeError) as exc:
                return {
                    "hard_blocked": True,
                    "issues": [f"Dataset unreadable or forbidden: {exc}"],
                    "clarification_questions": ["Please provide a readable tabular file in an allowed input directory."],
                    "fieldnames": [],
                    "row_count": 0,
                    "dataset_dates": [],
                }
        if is_bundle_req:
            try:
                if request.dataset_bundle is not None:
                    bundle = request.dataset_bundle
                    # Re-inspect all source paths via ToolGateway containment & strict validation
                    inspected = inspect_dataset_bundle(
                        gateway=self.gateway,
                        source_inputs=[t.source_path for t in bundle.tables],
                        role=Role.L1_ORCHESTRATOR,
                        bundle_id=bundle.bundle_id,
                        state_machine=state_machine,
                    )
                    bundle = inspected
                else:
                    src_inputs: str | list[str | Path] = (
                        list(request.dataset_bundle_paths) if request.dataset_bundle_paths else cand_ds
                    )
                    bundle = inspect_dataset_bundle(
                        gateway=self.gateway,
                        source_inputs=src_inputs,
                        role=Role.L1_ORCHESTRATOR,
                        state_machine=state_machine,
                    )
            except FormatValidationError as exc:
                issues.append(str(exc))
                questions.append(str(exc))
                return {
                    "hard_blocked": True,
                    "issues": issues,
                    "clarification_questions": questions,
                    "fieldnames": [],
                    "row_count": 0,
                    "dataset_dates": [],
                    "resolved_bundle": None,
                }
            except (SciGuardError, OSError, csv.Error, ValueError) as exc:
                return {
                    "hard_blocked": True,
                    "issues": [f"Dataset bundle unreadable or forbidden: {exc}"],
                    "clarification_questions": ["Please provide valid multi-table bundle paths inside allowed workspace roots."],
                    "fieldnames": [],
                    "row_count": 0,
                    "dataset_dates": [],
                    "resolved_bundle": None,
                }

            series_tables = [t for t in bundle.tables if t.role == "series_measurements"]
            if not series_tables:
                issues.append("Dataset bundle contains no 'series_measurements' table for primary regression/analysis.")
                questions.append("Bundle must include at least one wide measurement series CSV table.")
                return {
                    "hard_blocked": True,
                    "issues": issues,
                    "clarification_questions": questions,
                    "fieldnames": [],
                    "row_count": 0,
                    "dataset_dates": [],
                    "resolved_bundle": bundle.model_dump(mode="json"),
                }

            primary_series = series_tables[0]
            if primary_series.row_count < 3:
                issues.append(f"Primary series table '{primary_series.table_id}' has only {primary_series.row_count} rows (<3).")
                questions.append("At least 3 valid series measurement rows are required.")
            for hp in primary_series.hysteresis_pairs:
                if hp.max_mean_discrepancy is not None and hp.max_mean_discrepancy > 1e-5:
                    issues.append(
                        f"HYSTERESIS_MEAN_MISMATCH: '{hp.mean_col}' deviates from ({hp.load_col}+{hp.unload_col})/2 "
                        f"by {hp.max_mean_discrepancy:.6g}."
                    )
                    questions.append(f"Hysteresis mean column '{hp.mean_col}' does not match paired load/unload mean.")

            return {
                "hard_blocked": len(issues) > 0,
                "issues": issues,
                "clarification_questions": questions,
                "fieldnames": list(primary_series.headers),
                "row_count": primary_series.row_count,
                "dataset_dates": [],
                "resolved_dataset_path": primary_series.source_path,
                "resolved_bundle": bundle.model_dump(mode="json"),
            }

        dataset_path = cand_ds

        try:
            with self.gateway.track_tool_call(
                role=self.role, tool_name="read_dataset", sop_step=SopStep.SOP_01_INTAKE,
                state_machine=state_machine, args_summary=f"path={dataset_path.name}",
            ) as trace:
                dataset_path = self.gateway.resolve_safe_path(
                    dataset_path, mode="read", role=self.role,
                    sop_step=SopStep.SOP_01_INTAKE, state_machine=state_machine,
                )
                if not dataset_path.is_file():
                    raise FileNotFoundError(f"Dataset is not a regular file: {dataset_path.name}")
                payload = dataset_path.read_bytes()
                trace.result_summary = f"read {len(payload)} bytes from {dataset_path.name}"
        except (SciGuardError, OSError, csv.Error, ValueError) as exc:
            return {
                "hard_blocked": True,
                "issues": [f"Dataset unreadable or forbidden: {exc}"],
                "clarification_questions": ["Please provide a readable tabular file in an allowed input directory."],
                "fieldnames": [],
                "row_count": 0,
                "dataset_dates": [],
            }

        alerts: set[str] = set()

        def scan(_location: str, cell: str) -> None:
            alerts.update(hit["pattern"] for hit in find_injection_indicators(cell))

        canonical_sha = request.metadata.get("normalized_sha256") if discovered else None
        if canonical_sha is not None and hashlib.sha256(payload).hexdigest() != canonical_sha:
            issues.append("Canonical discovery input no longer matches its SHA-256")
        table = parse_measurement_table(
            payload, dataset_path.suffix.lower(), scan=scan if discovered else None,
            delimiter_hint="," if canonical_sha is not None else None,
        )
        issues.extend(table.issues)
        if alerts:
            issues.append("Discovery input contains prompt-injection indicators")
        if issues:
            questions.append("Provide an intact, readable and validated measurement table.")
        fieldnames, rows = table.headers, table.rows
        numeric: dict[str, list[float | None]] = {}

        if len(rows) == 0:
            issues.append("Dataset contains 0 data rows (empty table).")
            questions.append("The uploaded CSV has headers only and 0 data rows. Please upload complete measurements.")
        elif len(rows) < 3:
            issues.append(f"Dataset has only {len(rows)} rows; minimum 3 rows required for Grubbs & OLS.")
            questions.append("At least 3 valid measurements are required. Please supplement the dataset.")

        registry = get_default_registry()
        if not registry.has(request.experiment_type):
            issues.append(f"Unsupported experiment_type '{request.experiment_type}'.")
            questions.append(f"Please choose a valid experiment_type: {registry.list_types()}.")
        else:
            profile = registry.get(request.experiment_type)
            required_cols = set(profile.required_columns)
            # When data_only_no_ledger is explicitly declared, blank/absent instrument ID columns are permitted
            if request.instrument_metadata_policy == "data_only_no_ledger":
                required_cols -= set(profile.instrument_columns)
            if external and request.experiment_type == "generic_physics":
                required_cols -= {"record_id", "experiment_date"}
            missing_cols = sorted(required_cols - set(fieldnames))
            if missing_cols:
                issues.append(f"Missing required columns for {request.experiment_type}: {missing_cols}")
                questions.append(f"Dataset is missing required column(s): {', '.join(missing_cols)}. Please confirm or re-export.")

            if request.experiment_type == "multi_sensor_thermometry":
                sensor_cols = [c for c in fieldnames if c not in profile.all_known_columns]
                if len(sensor_cols) < 2:
                    issues.append(f"multi_sensor_thermometry requires >=2 sensor channels, found {sensor_cols}")
                    questions.append("Multi-sensor thermometry requires at least 2 sensor channel columns.")
            elif request.experiment_type == "generic_physics":
                if external:
                    numeric, dirty = numeric_measurement_columns(table)
                    if dirty:
                        issues.append("A measurement column mixes numeric and invalid values")
                        questions.append("Resolve invalid cells in the measurement columns.")
                if request.dynamic_spec:
                    x_col = str(request.dynamic_spec.get("x_column") or "")
                    y_cols = [str(y) for y in (request.dynamic_spec.get("y_columns") or [])]
                    available = numeric if external else fieldnames
                    missing_dyn = [c for c in [x_col, *y_cols] if c and c not in available]
                    if missing_dyn or not x_col or not y_cols:
                        issues.append(f"generic_physics dynamic_spec columns missing in CSV: {missing_dyn}")
                        questions.append(f"CSV is missing dynamic_spec columns: {missing_dyn}.")
                else:
                    data_cols = list(numeric) if external else [c for c in fieldnames if c not in profile.all_known_columns]
                    if len(data_cols) < 2:
                        issues.append(f"generic_physics requires >=2 measurement columns, found {data_cols}")
                        questions.append("Generic physics requires at least 2 measurement columns (X and Y).")

        dataset_dates = sorted({str(r.get("experiment_date", "")).strip() for r in rows if str(r.get("experiment_date", "")).strip()})
        if dataset_dates and request.experiment_date not in dataset_dates:
            issues.append(
                f"Date conflict: task request experiment_date={request.experiment_date} "
                f"does not match dataset experiment_date(s)={dataset_dates}."
            )
            questions.append(
                f"Task date ({request.experiment_date}) conflicts with CSV date ({', '.join(dataset_dates)}). Which date is authoritative?"
            )

        requested_rule = str(request.metadata.get("requested_rule_version", "")).strip()
        if requested_rule in {"2.0", "v2.0"} and request.experiment_date >= "2026-09-01":
            issues.append(
                f"Rule-version conflict: requested_rule_version={requested_rule} is deprecated as of 2026-09-01 "
                f"(task experiment_date={request.experiment_date})."
            )
            questions.append(
                "Requested rule v2.0 is deprecated for experiments on/after 2026-09-01. Confirm applying active v3.0?"
            )

        return {
            "hard_blocked": len(issues) > 0,
            "issues": issues,
            "clarification_questions": questions,
            "fieldnames": fieldnames,
            "row_count": len(rows),
            "numeric_measurement_columns": list(numeric),
            "format_profile": table.profile.model_dump(mode="json"),
            "dataset_dates": dataset_dates,
            "resolved_dataset_path": str(dataset_path),
        }

    def run_intake(
        self,
        request: TaskRequest,
        state_machine: TaskStateMachine | None = None,
    ) -> dict[str, Any]:
        """Execute SOP-01 intake assessment combining deterministic boundary checks + real LLM review."""
        boundary = self.inspect_intake_boundaries(request, state_machine=state_machine)
        if request.requested_by == "discovery" and boundary["hard_blocked"]:
            return {
                "intake_decision": "CLARIFYING",
                "reason": "; ".join(boundary["issues"]),
                "clarification_questions": boundary["clarification_questions"],
                "dag": self.default_dag(),
                "boundary": boundary,
                "llm_record": None,
            }
        if self.llm is None:
            raise RuntimeError("Intake LLM is unavailable in preparation-only mode")
        rb = boundary.get("resolved_bundle")
        req_dump = request.model_dump(exclude={"experiment_name", "experiment_context"})
        bundle_summary = None
        if isinstance(rb, dict):
            if rb.get("ledger_source", "none") != "none" and req_dump.get("instrument_metadata_policy") in {
                "strict_ledger",
                "data_only_no_ledger",
            }:
                req_dump["instrument_metadata_policy"] = "external_bundle_ledger"
            bundle_summary = {
                "bundle_id": rb.get("bundle_id"),
                "ledger_source": rb.get("ledger_source"),
                "authoritative_experiment_date": request.experiment_date,
                "static_param_names": rb.get("static_param_names", []),
                "repeat_group_names": rb.get("repeat_group_names", []),
                "series_table_ids": rb.get("series_table_ids", []),
                "tables": [
                    {
                        "table_id": t.get("table_id"),
                        "role": t.get("role"),
                        "row_count": t.get("row_count"),
                        "headers": t.get("headers"),
                        "hysteresis_pairs": t.get("hysteresis_pairs", []),
                    }
                    for t in (rb.get("tables") or [])
                ],
                "intake_note": (
                    "Multi-table ExperimentDatasetBundle passed ALL deterministic schema, numeric integrity, "
                    "and external ledger checks. Date is authoritative from request.experiment_date. "
                    "When hard_blocked is false, return intake_decision='PROCEED'."
                ),
            }

        user_payload = {
            "task_request": req_dump,
            "boundary_inspection": {
                "hard_blocked": boundary["hard_blocked"],
                "issues": boundary["issues"],
                "clarification_questions": boundary["clarification_questions"],
                "fieldnames": boundary["fieldnames"],
                "row_count": boundary["row_count"],
                "dataset_dates": boundary["dataset_dates"],
                "has_bundle": bool(rb),
                "bundle_summary": bundle_summary,
            },
        }
        llm_resp, llm_rec = self.llm.chat_json(
            system_prompt=self.system_prompt(),
            user_prompt=json.dumps(user_payload, ensure_ascii=False, indent=2),
            sop_step=SopStep.SOP_01_INTAKE,
            role=self.role,
            state_machine=state_machine,
            max_tokens=4096,
        )

        decision = str(llm_resp.get("intake_decision", "PROCEED")).upper()
        questions = list(llm_resp.get("clarification_questions") or [])
        reason = str(llm_resp.get("reason", ""))

        # Fail-closed: deterministic boundary defects ALWAYS intercept into CLARIFYING
        if boundary["hard_blocked"]:
            decision = "CLARIFYING"
            for q in boundary["clarification_questions"]:
                if q not in questions:
                    questions.append(q)
            reason = "; ".join(boundary["issues"])

        dag = self.default_dag()
        validate_dag(dag)

        return {
            "intake_decision": decision,
            "reason": reason,
            "clarification_questions": questions,
            "dag": dag,
            "boundary": boundary,
            "llm_record": llm_rec.model_dump(),
        }
