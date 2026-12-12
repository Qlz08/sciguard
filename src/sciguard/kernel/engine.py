"""SciGuard transparent orchestration microkernel (SOP-01 through SOP-07).

Pure Python orchestration without black-box frameworks.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..agents import (
    AuditorAgent,
    ComputeAgent,
    ModelingPlannerAgent,
    OrchestratorAgent,
    ReportAgent,
    RuleAgent,
    SkillLoader,
)
from ..metrology.bundle_tools import stage_dataset_bundle_inputs
from ..metrology.replay import DATASET_NAME, MAPPING_NAME, export_replay_input, verify_clean_room_replay
from ..metrology.selection import SelectionBlocked
from ..reporting.schemas import REPORT_IR, ReportContractError
from .audit_log import AuditLogger
from .config import (
    DATA_DIR,
    DATASETS_DIR,
    LOGS_DIR,
    OUTPUTS_DIR,
    RULES_DIR,
    Settings,
    resolve_safe_task_child,
    validate_task_id,
)
from .gateway import ToolGateway
from .llm_client import LLMClient
from .sandbox import sandbox_container_prefix
from .schemas import (
    ApprovalToken,
    AuditDecision,
    BudgetExceededError,
    BudgetLimits,
    BudgetUsage,
    ExperimentDatasetBundle,
    HandoffArtifact,
    Lease,
    ReworkOrder,
    Role,
    SandboxUnavailableError,
    SecurityViolationError,
    SopStep,
    TaskContract,
    TaskRequest,
    TaskState,
)
from .state_machine import TaskStateMachine


class CancelToken:
    """Thread-safe cooperative cancellation token checked at every SOP checkpoint."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self.reason: str = ""

    def cancel(self, reason: str = "User initiated cancel") -> None:
        self.reason = reason
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()


class EngineResult(BaseModel):
    """Structured final or suspended execution outcome returned by SciGuardEngine."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    trace_id: str
    final_state: TaskState
    generation: int
    revision: int
    rework_rounds: int
    audit_log_path: str
    output_dir: str
    clarification_questions: list[str] = Field(default_factory=list)
    artifacts: dict[str, HandoffArtifact] = Field(default_factory=dict)
    audit_details: dict[str, Any] = Field(default_factory=dict)
    pending_publish_payload: str | None = None
    human_takeover_ticket: dict[str, Any] | None = None
    budget_used: BudgetUsage = Field(default_factory=BudgetUsage)
    last_leases: dict[str, Lease] = Field(default_factory=dict)


class SciGuardEngine:
    """Deterministic SOP-01..SOP-07 microkernel coordinating L0..L3 roles via ToolGateway."""

    def __init__(
        self,
        settings: Settings | None = None,
        gateway: ToolGateway | None = None,
        llm_client: LLMClient | None = None,
        outputs_dir: Path | None = None,
        logs_dir: Path | None = None,
        skill_version: str | None = None,
        *,
        extra_read_roots: Sequence[Path] | None = None,
        prepare_only: bool = False,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.outputs_dir = outputs_dir or OUTPUTS_DIR
        self.logs_dir = logs_dir or LOGS_DIR
        if gateway is not None and extra_read_roots:
            raise ValueError("Supply extra_read_roots when constructing the engine gateway")
        if gateway is not None:
            self.gateway = gateway
        else:
            extra_roots = []
            for path in extra_read_roots or ():
                root = path.absolute()
                if root == root.parent or root.resolve(strict=True) != root or not root.is_dir():
                    raise SecurityViolationError("Extra read roots must be explicit real directories")
                extra_roots.append(root)
            read_roots = list(dict.fromkeys([DATASETS_DIR, RULES_DIR, OUTPUTS_DIR, DATA_DIR / "eval", self.outputs_dir, *extra_roots]))
            write_roots = list(dict.fromkeys([OUTPUTS_DIR, self.outputs_dir]))
            self.gateway = ToolGateway(
                settings=self.settings,
                allowed_read_roots=read_roots,
                allowed_write_roots=write_roots,
                read_only_roots=extra_roots,
            )
        self.llm = None if prepare_only else (llm_client or LLMClient(settings=self.settings))
        self.skills = SkillLoader(forced_version=skill_version)

        self.orchestrator = OrchestratorAgent(self.gateway, self.llm, self.skills)
        self.rule_agent = RuleAgent(self.gateway, self.llm, self.skills)
        self.modeling_planner = ModelingPlannerAgent(self.gateway, self.llm, self.skills)
        self.compute_agent = ComputeAgent(self.gateway, self.llm, self.skills)
        self.report_agent = ReportAgent(self.gateway, self.llm, self.skills)
        self.auditor_agent = AuditorAgent(self.gateway, self.llm, self.skills)

    @staticmethod
    def _cleanup_sandbox_containers() -> list[str]:
        """Kill/remove any lingering sciguard-sbx-* Docker containers on cancellation."""
        ps = subprocess.run(
            ["docker", "ps", "-aq", "--filter", f"name=^/{sandbox_container_prefix()}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        removed: list[str] = []
        for cid in ps.stdout.split():
            if cid.strip():
                subprocess.run(["docker", "rm", "-f", cid.strip()], capture_output=True, check=False)
                removed.append(cid.strip())
        return removed

    def _handle_cancellation(
        self,
        sm: TaskStateMachine,
        cancel_token: CancelToken,
        task_out_dir: Path,
        artifacts: dict[str, HandoffArtifact],
        leases: dict[str, Lease],
    ) -> EngineResult:
        """Advance generation, revoke leases, clean sandbox containers, and close as CANCELLED."""
        removed = self._cleanup_sandbox_containers()
        sm.request_cancel(reason=cancel_token.reason or "Cancelled mid-run")
        sm.audit.log(
            sop_step=SopStep.SOP_07_CLOSE,
            role=Role.L1_ORCHESTRATOR,
            generation=sm.generation,
            state_from=sm.state,
            state_to=sm.state,
            event_type="SANDBOX_CLEANUP_ON_CANCEL",
            budget_used=sm.budget_used,
            payload={"removed_containers": removed},
        )
        return EngineResult(
            task_id=sm.contract.task_id,
            trace_id=sm.contract.trace_id,
            final_state=sm.state,
            generation=sm.generation,
            revision=sm.revision,
            rework_rounds=sm.rework_rounds,
            audit_log_path=str(sm.audit.log_path),
            output_dir=str(task_out_dir),
            artifacts=artifacts,
            budget_used=sm.budget_used,
            last_leases=leases,
        )

    def run_task(
        self,
        request: TaskRequest,
        budget_limits: BudgetLimits | None = None,
        max_rework_rounds: int = 2,
        cancel_token: CancelToken | None = None,
        post_compute_hook: Callable[[TaskStateMachine, Path, int], None] | None = None,
        on_step_hook: Callable[[SopStep, TaskStateMachine, CancelToken | None], None] | None = None,
    ) -> EngineResult:
        """Execute a TaskRequest through SOP-01..SOP-07 with full governance."""
        if self.llm is None:
            raise RuntimeError("Preparation-only engine cannot execute an analysis task")
        safe_task_id = validate_task_id(request.task_id)
        task_out_dir = resolve_safe_task_child(self.outputs_dir, safe_task_id, kind="task output dir")
        _ = resolve_safe_task_child(self.logs_dir, f"task_{safe_task_id}.jsonl", kind="task audit log")
        if any(
            task_out_dir.is_relative_to(root) or root.is_relative_to(task_out_dir)
            for root in self.gateway.read_only_roots
        ):
            raise SecurityViolationError("Task output overlaps a read-only input root")

        dataset_path = Path(request.dataset_path)
        if not dataset_path.is_absolute():
            dataset_path = DATASETS_DIR / dataset_path

        task_out_dir.mkdir(parents=True, exist_ok=True)

        dag = self.orchestrator.default_dag()
        contract = TaskContract(
            task_id=request.task_id,
            dag=dag,
            budget_limits=budget_limits or BudgetLimits(),
            max_rework_rounds=max_rework_rounds,
        )
        audit_logger = AuditLogger(
            task_id=request.task_id,
            trace_id=contract.trace_id,
            logs_dir=self.logs_dir,
        )
        sm = TaskStateMachine(contract=contract, audit_logger=audit_logger)
        bound_skill_version = self.skills.get_active_version()
        expected_outcome = str(
            request.metadata.get("expected_outcome")
            or ("PENDING_APPROVAL" if request.require_external_publish else "COMPLETED")
        )
        provenance = {
            key: request.metadata[key] for key in ("dataset_id", "source", "license", "raw_sha256", "normalized_sha256")
            if key in request.metadata
        }
        sm.audit.log(
            sop_step=SopStep.SOP_01_INTAKE,
            role=Role.L0_HUMAN,
            generation=sm.generation,
            state_from=TaskState.SUBMITTED,
            state_to=TaskState.SUBMITTED,
            event_type="TASK_SUBMITTED",
            budget_used=sm.budget_used,
            payload={
                "title": request.title,
                "dataset": str(dataset_path.name),
                "experiment_date": request.experiment_date,
                "skill_version": bound_skill_version,
                "expected_outcome": expected_outcome,
                **({"input_provenance": provenance} if provenance else {}),
            },
        )

        artifacts: dict[str, HandoffArtifact] = {}
        leases: dict[str, Lease] = {}

        replay_workspace = None
        try:
            # ------------------------------------------------------------------
            # SOP-01_INTAKE: Boundary validation & DAG acceptance
            # ------------------------------------------------------------------
            if on_step_hook:
                on_step_hook(SopStep.SOP_01_INTAKE, sm, cancel_token)
            if cancel_token and cancel_token.is_cancelled:
                return self._handle_cancellation(sm, cancel_token, task_out_dir, artifacts, leases)

            intake = self.orchestrator.run_intake(request=request, state_machine=sm)
            if intake["intake_decision"] in {"CLARIFYING", "REJECT"}:
                target_state = (
                    TaskState.CLARIFYING if intake["intake_decision"] == "CLARIFYING" else TaskState.FAILED
                )
                sm.transition(
                    target=target_state,
                    sop_step=SopStep.SOP_01_INTAKE,
                    role=Role.L1_ORCHESTRATOR,
                    event_type="INTAKE_INTERCEPTED",
                    payload={
                        "decision": intake["intake_decision"],
                        "reason": intake["reason"],
                        "questions": intake["clarification_questions"],
                    },
                )
                return EngineResult(
                    task_id=request.task_id,
                    trace_id=contract.trace_id,
                    final_state=sm.state,
                    generation=sm.generation,
                    revision=sm.revision,
                    rework_rounds=sm.rework_rounds,
                    audit_log_path=str(sm.audit.log_path),
                    output_dir=str(task_out_dir),
                    clarification_questions=intake["clarification_questions"],
                    budget_used=sm.budget_used,
                    last_leases=leases,
                )

            sm.transition(
                target=TaskState.READY,
                sop_step=SopStep.SOP_01_INTAKE,
                role=Role.L1_ORCHESTRATOR,
                event_type="DAG_CONTRACT_READY",
                payload={"dag_nodes": [n.node_id for n in contract.dag]},
            )
            sm.transition(
                target=TaskState.RUNNING,
                sop_step=SopStep.SOP_01_INTAKE,
                role=Role.L1_ORCHESTRATOR,
                event_type="EXECUTION_STARTED",
            )

            # Resolve & stage multi-table bundle if present
            active_bundle: ExperimentDatasetBundle | None = None
            staged_input_dir: Path | None = None
            active_dataset_path = dataset_path
            effective_request = request
            resolved_bundle_dict = intake.get("boundary", {}).get("resolved_bundle")
            if resolved_bundle_dict:
                active_bundle = ExperimentDatasetBundle.model_validate(resolved_bundle_dict)
                resolved_series_path = intake.get("boundary", {}).get("resolved_dataset_path")
                if resolved_series_path:
                    active_dataset_path = Path(resolved_series_path)
                staged_input_dir = stage_dataset_bundle_inputs(
                    gateway=self.gateway,
                    bundle=active_bundle,
                    task_out_dir=task_out_dir,
                    role=Role.L1_ORCHESTRATOR,
                    state_machine=sm,
                )
                if active_bundle.ledger_source != "none" and effective_request.instrument_metadata_policy in {
                    "strict_ledger",
                    "data_only_no_ledger",
                }:
                    effective_request = effective_request.model_copy(
                        update={"instrument_metadata_policy": "external_bundle_ledger"}
                    )
                sm.audit.log(
                    sop_step=SopStep.SOP_01_INTAKE,
                    role=Role.L1_ORCHESTRATOR,
                    generation=sm.generation,
                    state_from=sm.state,
                    state_to=sm.state,
                    event_type="DATASET_BUNDLE_STAGED",
                    budget_used=sm.budget_used,
                    payload={
                        "bundle_id": active_bundle.bundle_id,
                        "bundle_sha256": active_bundle.bundle_sha256,
                        "ledger_source": active_bundle.ledger_source,
                        "instrument_metadata_policy": effective_request.instrument_metadata_policy,
                        "table_count": len(active_bundle.tables),
                    },
                )

            # ------------------------------------------------------------------
            # SOP-02_RULE_CHECK: L3_RULE
            # ------------------------------------------------------------------
            if on_step_hook:
                on_step_hook(SopStep.SOP_02_RULE_CHECK, sm, cancel_token)
            if cancel_token and cancel_token.is_cancelled:
                return self._handle_cancellation(sm, cancel_token, task_out_dir, artifacts, leases)

            rule_lease = sm.issue_lease(Role.L3_RULE)
            leases[Role.L3_RULE.value] = rule_lease
            rule_artifact = self.rule_agent.run(
                request=effective_request,
                state_machine=sm,
                lease=rule_lease,
                dataset_path=active_dataset_path,
                output_dir=task_out_dir,
            )
            artifacts["rule_bundle"] = rule_artifact
            rule_bundle_data = json.loads(Path(rule_artifact.artifact_path).read_text(encoding="utf-8"))
            sm.audit.log(
                sop_step=SopStep.SOP_02_RULE_CHECK,
                role=Role.L3_RULE,
                generation=sm.generation,
                state_from=sm.state,
                state_to=sm.state,
                event_type="RULE_HANDOFF_EMITTED",
                budget_used=sm.budget_used,
                payload={"artifact_id": rule_artifact.artifact_id, "sha256": rule_artifact.sha256},
            )

            # ------------------------------------------------------------------
            # Modeling Planning Gate (between SOP-02_RULE_CHECK & SOP-03_DATA_COMPUTE)
            # ------------------------------------------------------------------
            x_col_hint = str((effective_request.dynamic_spec or {}).get("x_column") or "").strip() or None
            analysis_plan, _probe_summary, plan_validation = self.modeling_planner.plan(
                **({"structured_planning": True} if request.metadata.get("structured_planning") is True else {}),
                experiment_type=effective_request.experiment_type,
                dataset_path=active_dataset_path,
                x_column=x_col_hint,
                dataset_bundle=active_bundle,
                state_machine=sm,
                static_params=effective_request.static_params,
                experiment_name=effective_request.experiment_name,
                experiment_context=effective_request.experiment_context,
            )
            plan_sha = analysis_plan.compute_sha256()
            synced_spec: dict[str, Any] | None = None
            if not analysis_plan.builtin_fast_path and isinstance(effective_request.dynamic_spec, dict):
                synced_spec = dict(effective_request.dynamic_spec)
                init_model = synced_spec.get("recommended_model")
                active_model = (
                    analysis_plan.channel_plans[0].primary_model
                    if analysis_plan.channel_plans
                    else init_model
                )
                synced_spec["initial_recommended_model"] = init_model
                synced_spec["recommended_model"] = active_model
                synced_spec["channel_models"] = {
                    c.channel_name: c.primary_model for c in analysis_plan.channel_plans
                }
                synced_spec["model_sync_note"] = (
                    f"初始初判 ({init_model}) -> 探针校验后生效模型 ({active_model})"
                    if (init_model and init_model != active_model)
                    else f"初始初判与探针校验生效模型一致 ({active_model})"
                )
                effective_request = effective_request.model_copy(update={"dynamic_spec": synced_spec})

            plan_path = task_out_dir / "analysis_plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "plan_sha256": plan_sha,
                        "synced_dynamic_spec": synced_spec,
                        "validation": plan_validation.model_dump(mode="json"),
                        "comparison_metric": "same_scale_loocv_rmse",
                        "candidate_ledgers": _probe_summary.get("candidate_ledgers", {}),
                        **({"selection_decisions": _probe_summary["selection_decisions"]}
                           if "selection_decisions" in _probe_summary else {}),
                        "model_comparisons": {
                            c["channel_name"]: {key: c[key] for key in (
                                "comparison_metric", "comparison_n", "model_comparison", "inv_t_curvature",
                                "model_approximation_status", "constant_b_same_scale_loocv_rmse",
                                "quadratic_inv_t_same_scale_loocv_rmse", "inv_t_quadratic_loocv_gain_ratio",
                            )}
                            for c in _probe_summary.get("channels", []) if c.get("model_comparison")
                        },
                        "plan": analysis_plan.model_dump(mode="json"),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            artifacts["analysis_plan"] = self.modeling_planner.make_artifact(
                task_id=request.task_id,
                producer_role=Role.L1_ORCHESTRATOR,
                generation=sm.generation,
                revision=sm.revision,
                artifact_type="analysis_plan",
                artifact_path=plan_path,
                summary_data={
                    "plan_sha256": plan_sha,
                    "builtin_fast_path": analysis_plan.builtin_fast_path,
                    "expected_u_a_count": analysis_plan.expected_u_a_count,
                    "plot_strategy": analysis_plan.plot_strategy,
                },
            )
            sm.audit.log(
                sop_step=SopStep.SOP_02_RULE_CHECK,
                role=Role.L1_ORCHESTRATOR,
                generation=sm.generation,
                state_from=sm.state,
                state_to=sm.state,
                event_type="ANALYSIS_PLAN_CREATED",
                budget_used=sm.budget_used,
                payload={
                    "plan_sha256": plan_sha,
                    "expected_u_a_count": analysis_plan.expected_u_a_count,
                    "plot_strategy": analysis_plan.plot_strategy,
                    "builtin_fast_path": analysis_plan.builtin_fast_path,
                    "validation_valid": plan_validation.valid,
                },
            )

            replay_source = active_dataset_path
            source_line_offset = 0
            delimiter = None
            if staged_input_dir is not None and active_bundle is not None:
                for table in active_bundle.tables:
                    if table.table_id == analysis_plan.primary_series_table_id:
                        replay_source = staged_input_dir / (table.staged_filename or Path(table.source_path).name)
                        source_line_offset = (table.source_line_start or 1) - 1
                        delimiter = table.detected_delimiter
                        break
            manifest_path = None
            if request.manifest_path and replay_source == active_dataset_path:
                manifest_path = self.gateway.resolve_safe_path(
                    candidate_path=request.manifest_path, mode="read", role=Role.L1_ORCHESTRATOR,
                    sop_step=SopStep.SOP_01_INTAKE, state_machine=sm,
                )
            export_replay_input(
                task_out_dir, replay_source, analysis_plan.x_column,
                experiment_type=analysis_plan.experiment_type,
                manifest_path=manifest_path, source_line_offset=source_line_offset, delimiter=delimiter,
                expected_raw_sha256=request.metadata.get("raw_sha256")
                if request.requested_by == "discovery" and manifest_path is not None else None,
                channel_names=[channel.channel_name for channel in analysis_plan.channel_plans],
                acquisition={**request.metadata, "experiment_semantics": {
                    key: value for key in ("experiment_name", "experiment_context")
                    if (value := getattr(effective_request, key)) is not None
                }},
            )
            replay_workspace = tempfile.TemporaryDirectory(prefix="sciguard_input_", dir=self.outputs_dir)
            compute_input = Path(replay_workspace.name)
            replay_dataset = compute_input / DATASET_NAME
            shutil.copyfile(task_out_dir / DATASET_NAME, replay_dataset)
            shutil.copyfile(task_out_dir / MAPPING_NAME, compute_input / MAPPING_NAME)
            if staged_input_dir is not None:
                shutil.copytree(staged_input_dir, compute_input / "inputs_staged")

            # ------------------------------------------------------------------
            # SOP-03..SOP-05 Execution + Audit/Rework Loop
            # ------------------------------------------------------------------
            rework_order: ReworkOrder | None = None
            audit_details: dict[str, Any] = {}

            while True:
                # SOP-03_DATA_COMPUTE
                if on_step_hook:
                    on_step_hook(SopStep.SOP_03_DATA_COMPUTE, sm, cancel_token)
                if cancel_token and cancel_token.is_cancelled:
                    return self._handle_cancellation(sm, cancel_token, task_out_dir, artifacts, leases)

                if rework_order is None or Role.L3_COMPUTE in rework_order.target_roles:
                    compute_lease = sm.issue_lease(Role.L3_COMPUTE)
                    leases[Role.L3_COMPUTE.value] = compute_lease
                    compute_artifact = self.compute_agent.run(
                        request=effective_request,
                        state_machine=sm,
                        lease=compute_lease,
                        dataset_path=replay_dataset,
                        rule_bundle=rule_bundle_data,
                        output_dir=task_out_dir,
                        rework_order=rework_order,
                        analysis_plan=analysis_plan,
                        input_dir_override=compute_input,
                    )
                    if post_compute_hook is not None:
                        post_compute_hook(sm, task_out_dir, sm.revision)
                        compute_artifact = self.compute_agent.make_artifact(
                            task_id=request.task_id,
                            producer_role=Role.L3_COMPUTE,
                            generation=sm.generation,
                            revision=sm.revision,
                            artifact_type="compute_result",
                            artifact_path=Path(compute_artifact.artifact_path),
                            evidence_refs=compute_artifact.evidence_refs,
                            known_limitations=compute_artifact.known_limitations,
                            summary_data=compute_artifact.summary_data,
                        )
                    artifacts["compute_result"] = compute_artifact
                    sm.audit.log(
                        sop_step=SopStep.SOP_03_DATA_COMPUTE,
                        role=Role.L3_COMPUTE,
                        generation=sm.generation,
                        state_from=sm.state,
                        state_to=sm.state,
                        event_type="COMPUTE_HANDOFF_EMITTED",
                        budget_used=sm.budget_used,
                        payload={"artifact_id": compute_artifact.artifact_id, "revision": sm.revision},
                    )

                # SOP-04_REPORT_DRAFT
                if on_step_hook:
                    on_step_hook(SopStep.SOP_04_REPORT_DRAFT, sm, cancel_token)
                if cancel_token and cancel_token.is_cancelled:
                    return self._handle_cancellation(sm, cancel_token, task_out_dir, artifacts, leases)

                report_lease = sm.issue_lease(Role.L3_REPORT)
                leases[Role.L3_REPORT.value] = report_lease
                report_artifact = self.report_agent.run(
                    request=effective_request,
                    state_machine=sm,
                    lease=report_lease,
                    rule_artifact=artifacts["rule_bundle"],
                    compute_artifact=artifacts["compute_result"],
                    output_dir=task_out_dir,
                    rework_order=rework_order,
                    analysis_plan=analysis_plan,
                    skill_version=bound_skill_version,
                )
                artifacts["report_draft"] = report_artifact
                if report_artifact.summary_data.get("report_contract_version") == "1.0":
                    artifacts["report_ir"] = self.report_agent.make_artifact(
                        task_id=request.task_id, producer_role=Role.L3_REPORT, generation=sm.generation, revision=sm.revision,
                        artifact_type="report_ir", artifact_path=task_out_dir / REPORT_IR,
                        summary_data=report_artifact.summary_data,
                    )
                sm.audit.log(
                    sop_step=SopStep.SOP_04_REPORT_DRAFT,
                    role=Role.L3_REPORT,
                    generation=sm.generation,
                    state_from=sm.state,
                    state_to=sm.state,
                    event_type="REPORT_HANDOFF_EMITTED",
                    budget_used=sm.budget_used,
                    payload={"artifact_id": report_artifact.artifact_id, "revision": sm.revision},
                )

                # SOP-05_AUDIT_VERIFY
                if on_step_hook:
                    on_step_hook(SopStep.SOP_05_AUDIT_VERIFY, sm, cancel_token)
                if cancel_token and cancel_token.is_cancelled:
                    return self._handle_cancellation(sm, cancel_token, task_out_dir, artifacts, leases)

                sm.transition(
                    target=TaskState.IN_REVIEW,
                    sop_step=SopStep.SOP_05_AUDIT_VERIFY,
                    role=Role.L1_ORCHESTRATOR,
                    event_type="SUBMITTED_TO_AUDITOR",
                    payload={"revision": sm.revision},
                )
                audit_lease = sm.issue_lease(Role.L2_AUDITOR)
                leases[Role.L2_AUDITOR.value] = audit_lease
                decision, next_rework, audit_details = self.auditor_agent.run(
                    request=effective_request,
                    state_machine=sm,
                    lease=audit_lease,
                    dataset_path=replay_dataset,
                    rule_artifact=artifacts["rule_bundle"],
                    compute_artifact=artifacts["compute_result"],
                    report_artifact=artifacts["report_draft"],
                    output_dir=task_out_dir,
                    analysis_plan=analysis_plan,
                    input_dir_override=compute_input,
                )

                iv_payload = audit_details.get("independent_verify") or {}
                if decision == AuditDecision.PASS:
                    payload = {"revision": sm.revision, "summary": audit_details.get("audit_summary", "")}
                    if warning := audit_details.get("narrative_warning"):
                        payload["narrative_warning"] = warning
                    verified = iv_payload.get("checks") or {}
                    if "verified_grubbs_exclusions" in verified:
                        payload["grubbs_exclusions"] = verified["verified_grubbs_exclusions"]
                    if verified.get("verified_grubbs_retained"):
                        payload["grubbs_retained"] = verified["verified_grubbs_retained"]
                    sm.audit.log(
                        sop_step=SopStep.SOP_05_AUDIT_VERIFY,
                        role=Role.L2_AUDITOR,
                        generation=sm.generation,
                        state_from=sm.state,
                        state_to=sm.state,
                        event_type="AUDIT_PASSED",
                        budget_used=sm.budget_used,
                        payload=payload,
                    )
                    break

                assert next_rework is not None
                if iv_payload.get("status") == "insufficient_data":
                    sm.audit.log(
                        sop_step=SopStep.SOP_05_AUDIT_VERIFY,
                        role=Role.L2_AUDITOR,
                        generation=sm.generation,
                        state_from=sm.state,
                        state_to=sm.state,
                        event_type="AUDIT_INSUFFICIENT_DATA_STOP",
                        budget_used=sm.budget_used,
                        payload={
                            "clean_n": iv_payload.get("clean_n"),
                            "dropped_reasons": iv_payload.get("dropped_reasons"),
                        },
                    )
                    sm.transition(
                        target=TaskState.BLOCKED,
                        sop_step=SopStep.SOP_05_AUDIT_VERIFY,
                        role=Role.L1_ORCHESTRATOR,
                        event_type="TASK_BLOCKED_INSUFFICIENT_DATA",
                        payload={
                            "reason": next_rework.corrective_instructions,
                            "failed_checks": next_rework.failed_checks,
                        },
                    )
                    ticket = {
                        "task_id": request.task_id,
                        "status": "BLOCKED",
                        "reason": "insufficient_data",
                        "clean_n": iv_payload.get("clean_n"),
                        "dropped_reasons": iv_payload.get("dropped_reasons"),
                        "failed_checks": next_rework.failed_checks,
                    }
                    sm.human_takeover_ticket = ticket
                    return EngineResult(
                        task_id=request.task_id,
                        trace_id=contract.trace_id,
                        final_state=sm.state,
                        generation=sm.generation,
                        revision=sm.revision,
                        rework_rounds=sm.rework_rounds,
                        audit_log_path=str(sm.audit.log_path),
                        output_dir=str(task_out_dir),
                        artifacts=artifacts,
                        audit_details=audit_details,
                        human_takeover_ticket=ticket,
                        budget_used=sm.budget_used,
                        last_leases=leases,
                    )

                next_state = sm.register_rework(
                    reason=next_rework.corrective_instructions,
                    failed_checks=next_rework.failed_checks,
                )
                if next_state == TaskState.BLOCKED:
                    return EngineResult(
                        task_id=request.task_id,
                        trace_id=contract.trace_id,
                        final_state=sm.state,
                        generation=sm.generation,
                        revision=sm.revision,
                        rework_rounds=sm.rework_rounds,
                        audit_log_path=str(sm.audit.log_path),
                        output_dir=str(task_out_dir),
                        artifacts=artifacts,
                        audit_details=audit_details,
                        human_takeover_ticket=sm.human_takeover_ticket,
                        budget_used=sm.budget_used,
                        last_leases=leases,
                    )

                rework_order = next_rework
                sm.transition(
                    target=TaskState.RUNNING,
                    sop_step=SopStep.SOP_05_AUDIT_VERIFY,
                    role=Role.L1_ORCHESTRATOR,
                    event_type="REWORK_RESUMED",
                    payload={"revision": sm.revision, "rework_round": sm.rework_rounds},
                )

            # ------------------------------------------------------------------
            # SOP-06_APPROVAL_GATE & SOP-07_CLOSE
            # ------------------------------------------------------------------
            try:
                replay = verify_clean_room_replay(task_out_dir, self.gateway.sandbox)
            except (OSError, ValueError, SyntaxError, KeyError, TypeError, SandboxUnavailableError) as exc:
                reason = f"Clean-room replay failed: {exc}"
                audit_details["clean_room_replay"] = {"status": "failed", "reason": reason}
                sm.transition(
                    target=TaskState.BLOCKED, sop_step=SopStep.SOP_07_CLOSE, role=Role.L1_ORCHESTRATOR,
                    event_type="CLEAN_ROOM_REPLAY_FAILED", payload={"reason": reason},
                )
                return EngineResult(
                    task_id=request.task_id, trace_id=contract.trace_id, final_state=sm.state,
                    generation=sm.generation, revision=sm.revision, rework_rounds=sm.rework_rounds,
                    audit_log_path=str(sm.audit.log_path), output_dir=str(task_out_dir),
                    artifacts=artifacts, audit_details=audit_details, budget_used=sm.budget_used, last_leases=leases,
                )
            audit_details["clean_room_replay"] = replay
            sm.audit.log(
                sop_step=SopStep.SOP_07_CLOSE, role=Role.L1_ORCHESTRATOR, generation=sm.generation,
                state_from=sm.state, state_to=sm.state, event_type="CLEAN_ROOM_REPLAY_PASSED",
                budget_used=sm.budget_used, payload=replay,
            )
            if request.require_external_publish:
                draft_text = Path(artifacts["report_draft"].artifact_path).read_text(encoding="utf-8")
                sm.transition(
                    target=TaskState.PENDING_APPROVAL,
                    sop_step=SopStep.SOP_06_APPROVAL_GATE,
                    role=Role.L1_ORCHESTRATOR,
                    event_type="AWAITING_L0_APPROVAL",
                    payload={"revision": sm.revision, "payload_sha256": ApprovalToken.compute_payload_sha256(draft_text)},
                )
                return EngineResult(
                    task_id=request.task_id,
                    trace_id=contract.trace_id,
                    final_state=sm.state,
                    generation=sm.generation,
                    revision=sm.revision,
                    rework_rounds=sm.rework_rounds,
                    audit_log_path=str(sm.audit.log_path),
                    output_dir=str(task_out_dir),
                    artifacts=artifacts,
                    audit_details=audit_details,
                    pending_publish_payload=draft_text,
                    budget_used=sm.budget_used,
                    last_leases=leases,
                )

            sm.transition(
                target=TaskState.COMPLETED,
                sop_step=SopStep.SOP_07_CLOSE,
                role=Role.L1_ORCHESTRATOR,
                event_type="TASK_COMPLETED",
                payload={"revision": sm.revision},
            )
            return EngineResult(
                task_id=request.task_id,
                trace_id=contract.trace_id,
                final_state=sm.state,
                generation=sm.generation,
                revision=sm.revision,
                rework_rounds=sm.rework_rounds,
                audit_log_path=str(sm.audit.log_path),
                output_dir=str(task_out_dir),
                artifacts=artifacts,
                audit_details=audit_details,
                budget_used=sm.budget_used,
                last_leases=leases,
            )

        except SelectionBlocked as exc:
            (task_out_dir / "selection_pending.json").write_text(
                json.dumps(exc.evidence, ensure_ascii=False, indent=2), encoding="utf-8",
            )
            sm.transition(
                target=TaskState.BLOCKED, sop_step=SopStep.SOP_02_RULE_CHECK, role=Role.L1_ORCHESTRATOR,
                event_type="MODEL_SELECTION_NEEDS_CLARIFICATION",
                payload={"evidence": "selection_pending.json"},
            )
            return EngineResult(
                task_id=request.task_id, trace_id=contract.trace_id, final_state=sm.state,
                generation=sm.generation, revision=sm.revision, rework_rounds=sm.rework_rounds,
                audit_log_path=str(sm.audit.log_path), output_dir=str(task_out_dir), artifacts=artifacts,
                audit_details={"selection_pending": exc.evidence}, budget_used=sm.budget_used, last_leases=leases,
            )
        except ReportContractError as exc:
            findings = [asdict(item) for item in exc.violations]
            sm.transition(
                target=TaskState.BLOCKED, sop_step=SopStep.SOP_04_REPORT_DRAFT, role=Role.L1_ORCHESTRATOR,
                event_type="TYPED_REPORT_CONTRACT_FAILED", payload={"findings": findings},
            )
            return EngineResult(
                task_id=request.task_id, trace_id=contract.trace_id, final_state=sm.state,
                generation=sm.generation, revision=sm.revision, rework_rounds=sm.rework_rounds,
                audit_log_path=str(sm.audit.log_path), output_dir=str(task_out_dir), artifacts=artifacts,
                audit_details={"typed_findings": findings}, budget_used=sm.budget_used, last_leases=leases,
            )
        except BudgetExceededError:
            return EngineResult(
                task_id=request.task_id,
                trace_id=contract.trace_id,
                final_state=sm.state,
                generation=sm.generation,
                revision=sm.revision,
                rework_rounds=sm.rework_rounds,
                audit_log_path=str(sm.audit.log_path),
                output_dir=str(task_out_dir),
                artifacts=artifacts,
                human_takeover_ticket=sm.human_takeover_ticket,
                budget_used=sm.budget_used,
                last_leases=leases,
            )
        finally:
            if replay_workspace is not None:
                replay_workspace.cleanup()

    def resume_with_approval(
        self,
        pending_result: EngineResult,
        approval_token: ApprovalToken,
        payload_override: str | None = None,
    ) -> EngineResult:
        """Complete a PENDING_APPROVAL task after verifying L0 ApprovalToken."""
        safe_task_id = validate_task_id(pending_result.task_id)
        if pending_result.final_state != TaskState.PENDING_APPROVAL:
            raise ValueError(f"Task {safe_task_id} is not in PENDING_APPROVAL state")

        audit_logger = AuditLogger(
            task_id=safe_task_id,
            trace_id=pending_result.trace_id,
            logs_dir=self.logs_dir,
        )
        payload = (
            payload_override
            if payload_override is not None
            else (pending_result.pending_publish_payload or "")
        )
        self.gateway.verify_and_consume_approval(
            role=Role.L3_REPORT,
            approval_token=approval_token,
            task_id=pending_result.task_id,
            revision=pending_result.revision,
            payload=payload,
            action="external_publish",
            sop_step=SopStep.SOP_06_APPROVAL_GATE,
        )
        audit_logger.log(
            sop_step=SopStep.SOP_06_APPROVAL_GATE,
            role=Role.L0_HUMAN,
            generation=pending_result.generation,
            state_from=TaskState.PENDING_APPROVAL,
            state_to=TaskState.COMPLETED,
            event_type="EXTERNAL_PUBLISH_APPROVED_AND_CLOSED",
            budget_used=pending_result.budget_used,
            payload={"token_id": approval_token.token_id, "revision": pending_result.revision},
        )
        return pending_result.model_copy(
            update={"final_state": TaskState.COMPLETED}
        )


LabGuardEngine = SciGuardEngine
