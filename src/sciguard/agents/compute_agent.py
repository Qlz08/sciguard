"""L3 Compute Agent: SOP-03 SQLite instrument query, LLM script synthesis, and Docker execution."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

from ..experiments import get_default_registry
from ..kernel.config import OUTPUTS_DIR
from ..kernel.sandbox import format_stderr_excerpt
from ..kernel.schemas import (
    AnalysisPlan,
    EvidenceRef,
    HandoffArtifact,
    Lease,
    ReworkOrder,
    Role,
    SandboxUnavailableError,
    SopStep,
    TaskRequest,
)
from ..kernel.state_machine import TaskStateMachine
from ..metrology.analysis_plan_runtime import build_analysis_plan_compute_script
from ..metrology.metrology import combined_uncertainty_fields, format_value_with_uncertainty
from ..metrology.replay import DATASET_NAME, MAPPING_NAME
from ..tools.compute_tools import compute_read_dataset, compute_run_sandbox
from ..tools.db_tools import db_list_active_instruments
from .base import BaseAgent

MATPLOTLIB_CJK_FONT_FAMILIES = ["WenQuanYi Zen Hei", "DejaVu Sans"]
MATPLOTLIB_CJK_PREAMBLE = (
    "import matplotlib as _lg_mpl\n"
    '_lg_mpl.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]\n'
    '_lg_mpl.rcParams["axes.unicode_minus"] = False\n'
)


class ComputeAgent(BaseAgent):
    """Queries read-only instruments.db and executes LLM-generated analysis inside DockerSandbox."""

    role = Role.L3_COMPUTE
    skill_filename = "compute_agent.md"

    @staticmethod
    def _ensure_matplotlib_cjk_preamble(script_code: str) -> str:
        """Inject CJK + physics symbol rcParams cleanly after docstring and __future__ imports."""
        if "matplotlib" not in script_code or "WenQuanYi Zen Hei" in script_code:
            return script_code

        lines = script_code.splitlines(keepends=True)
        insert_idx = 0
        try:
            tree = ast.parse(script_code)
            last_header_line = 0
            for idx, node in enumerate(tree.body):
                is_docstring = (
                    idx == 0
                    and isinstance(node, ast.Expr)
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                )
                is_future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
                if is_docstring or is_future:
                    last_header_line = max(last_header_line, int(getattr(node, "end_lineno", node.lineno)))
                else:
                    break
            insert_idx = last_header_line
        except SyntaxError:
            while insert_idx < len(lines):
                stripped = lines[insert_idx].strip()
                if not stripped or stripped.startswith(("#", "from __future__")):
                    insert_idx += 1
                else:
                    break

        if insert_idx == 0:
            while insert_idx < len(lines) and (lines[insert_idx].startswith("#!") or "coding" in lines[insert_idx][:40] and lines[insert_idx].lstrip().startswith("#")):
                insert_idx += 1

        prefix = "".join(lines[:insert_idx])
        suffix = "".join(lines[insert_idx:])
        sep = "\n" if prefix and not prefix.endswith("\n") else ""
        return f"{prefix}{sep}{MATPLOTLIB_CJK_PREAMBLE}{suffix}"

    @staticmethod
    def _sanitize_rows_for_llm(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Strip untrusted notes text before sending dataset rows to the LLM."""
        sanitized: list[dict[str, Any]] = []
        for row in rows:
            copy_row = dict(row)
            if "notes" in copy_row and str(copy_row["notes"]).strip():
                copy_row["notes"] = "[UNTRUSTED_NOTE_SANITIZED]"
            sanitized.append(copy_row)
        return sanitized

    def run(
        self,
        request: TaskRequest,
        state_machine: TaskStateMachine,
        lease: Lease,
        dataset_path: Path,
        rule_bundle: dict[str, Any],
        output_dir: Path | None = None,
        rework_order: ReworkOrder | None = None,
        analysis_plan: AnalysisPlan | None = None,
        input_dir_override: Path | None = None,
    ) -> HandoffArtifact:
        """Execute SOP-03 data analysis and residual plotting inside DockerSandbox."""
        ds = compute_read_dataset(
            gateway=self.gateway,
            dataset_path=dataset_path,
            role=self.role,
            state_machine=state_machine,
            lease=lease,
        )

        device_ids: set[str] = set()
        for row in ds["rows"]:
            for key in ("device_id", "timer_id", "therm_id"):
                val = str(row.get(key, "")).strip()
                if val:
                    device_ids.add(val)

        if request.instrument_metadata_policy in {"data_only_no_ledger", "external_bundle_ledger"}:
            instruments = []
        else:
            instruments = db_list_active_instruments(
                gateway=self.gateway,
                device_ids=sorted(device_ids) if device_ids else None,
                role=self.role,
                state_machine=state_machine,
                lease=lease,
            )

        target_out_dir = output_dir or (OUTPUTS_DIR / request.task_id)
        target_out_dir.mkdir(parents=True, exist_ok=True)
        dataset_filename = Path(dataset_path).name

        registry = get_default_registry()
        profile = registry.get(request.experiment_type) if registry.has(request.experiment_type) else None
        policy_notes: list[str] = [
            "MANDATORY SAMPLE-SIZE GUARD: Never call scipy.stats.linregress or scipy.stats.t.ppf when clean/valid sample count < 3; write structured JSON with status='insufficient_data' instead of crashing.",
            "GRUBBS NEAR-ZERO STD GUARD: When sample/residual std <= 1e-12 (noiseless collinear data), treat G = 0.0 and grubbs_outliers = [] to avoid IEEE-754 1e-16 floating-point false positives.",
            'MATPLOTLIB FONT & LAYOUT: Always configure plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"] and plt.rcParams["axes.unicode_minus"] = False, and use constrained_layout=True or fig.tight_layout() so CJK/physics symbols (℃, Ω, μ, ±, negative ticks) never clip or render as boxes.',
        ]
        if request.instrument_metadata_policy == "data_only_no_ledger":
            policy_notes.append(
                "POLICY = data_only_no_ledger: Do NOT drop or exclude rows for empty device_id / timer_id / therm_id! "
                "Keep ALL measurement rows (missing_metadata_records=[]). Compute Type A uncertainty u_a only, "
                "set u_b and u_c fields to null and both statuses to not_evaluated. Write 'instrument_metadata_policy': 'data_only_no_ledger' and "
                "'policy_warning': '本数据集声明为无仪器台账纯数据表，已保留全部测量点，仅评估 A 类不确定度，仪器台账 B 类及合成标准不确定度均未评估。' in compute_result.json."
            )

        llm_context = {
            "experiment_type": request.experiment_type,
            "experiment_date": request.experiment_date,
            "instrument_metadata_policy": request.instrument_metadata_policy,
            "experiment_profile": (
                {
                    "display_name": profile.display_name,
                    "description": profile.description,
                    "compute_guidance": profile.compute_guidance,
                }
                if profile
                else None
            ),
            "dynamic_spec": request.dynamic_spec,
            "policy_instructions": policy_notes,
            "dataset_filename_in_container": f"/workspace/in/{dataset_filename}",
            "output_json_in_container": "/workspace/out/compute_result.json",
            "output_plot_in_container": "/workspace/out/fit_residuals.png",
            "fieldnames": ds["fieldnames"],
            "row_count": ds["row_count"],
            "sanitized_rows": self._sanitize_rows_for_llm(ds["rows"]),
            "instruments_from_db": instruments,
            "active_rule_version": rule_bundle.get("selected_version"),
            "rule_clauses": rule_bundle.get("clauses", []),
            "compute_requirements": rule_bundle.get("compute_requirements", {}),
            "rework_order": rework_order.model_dump(mode="json") if rework_order else None,
        }

        last_err = ""
        llm_prompt = json.dumps(llm_context, ensure_ascii=False, indent=2)
        result_path = target_out_dir / "compute_result.json"
        plot_path = target_out_dir / "fit_residuals.png"

        # The engine always supplies a validated plan for deterministic execution.
        if analysis_plan is not None:
            sandbox_in_dir = input_dir_override or Path(dataset_path).parent
            staged_dataset_file = dataset_filename
            if dataset_filename != DATASET_NAME and analysis_plan.dataset_bundle is not None and analysis_plan.primary_series_table_id:
                for tbl in analysis_plan.dataset_bundle.tables:
                    if tbl.table_id == analysis_plan.primary_series_table_id:
                        staged_dataset_file = tbl.staged_filename or Path(tbl.source_path).name
                        break
            versioned = input_dir_override is not None and (sandbox_in_dir / MAPPING_NAME).is_file()
            planned_script = build_analysis_plan_compute_script(
                dataset_filename=staged_dataset_file,
                plan=analysis_plan,
                expected_version=str(rule_bundle.get("selected_version", "3.0")),
                instrument_policy=request.instrument_metadata_policy,
                dynamic_spec=request.dynamic_spec,
                instruments={row["device_id"]: row for row in instruments},
                rule_bundle=rule_bundle,
                versioned=versioned,
            )
            planned_script = self._ensure_matplotlib_cjk_preamble(planned_script)
            sbx_res = compute_run_sandbox(
                gateway=self.gateway,
                script_code=planned_script,
                input_dir=sandbox_in_dir,
                output_dir=target_out_dir,
                role=self.role,
                timeout_sec=45,
                state_machine=state_machine,
                lease=lease,
            )
            if not sbx_res.success or not result_path.exists() or (not versioned and not plot_path.exists()):
                raise SandboxUnavailableError(
                    f"AnalysisPlan compute sandbox failed: error={sbx_res.error_code.value}, "
                    f"exit={sbx_res.exit_code}, stderr={format_stderr_excerpt(sbx_res.stderr)}"
                )
            if "glyph" in sbx_res.stderr.lower() and "missing" in sbx_res.stderr.lower():
                raise RuntimeError(
                    f"Font glyph missing warning detected in sandbox stderr: {format_stderr_excerpt(sbx_res.stderr)}"
                )

            parsed_result = json.loads(result_path.read_text(encoding="utf-8"))
            (target_out_dir / "compute_script.py").write_text(planned_script, encoding="utf-8")

            evidence_refs = [
                EvidenceRef(
                    source_type="sqlite_row",
                    source_id=",".join(sorted(device_ids)) or "none",
                    summary=f"Queried {len(instruments)} instrument calibration specs from instruments.db",
                ),
                EvidenceRef(
                    source_type="sandbox_output",
                    source_id=f"{sbx_res.container_name}",
                    summary=(
                        f"AnalysisPlan Docker execution succeeded in {sbx_res.duration_sec}s; "
                        f"channels={len(analysis_plan.channel_plans)}, u_a={analysis_plan.expected_u_a_count}"
                    ),
                ),
            ]
            known_limitations = [
                f"Missing metadata records excluded: {parsed_result.get('missing_metadata_records', [])}"
            ]
            if request.instrument_metadata_policy == "data_only_no_ledger":
                known_limitations.append(
                    "本数据集声明为无仪器台账纯数据表，跳过仪器元数据排除，合成不确定度仅基于 u_A 评估。"
                )
            return self.make_artifact(
                task_id=request.task_id,
                producer_role=self.role,
                generation=state_machine.generation,
                revision=state_machine.revision,
                artifact_type="compute_result",
                artifact_path=result_path,
                evidence_refs=evidence_refs,
                known_limitations=known_limitations,
                summary_data={
                    "compute_result": parsed_result,
                    "report_contract_version": parsed_result.get("report_contract_version"),
                    "plan_sha256": analysis_plan.compute_sha256(),
                    "channel_count": len(analysis_plan.channel_plans),
                    "u_a_count": analysis_plan.expected_u_a_count,
                    "plot_path": str(plot_path),
                    "sandbox_container": sbx_res.container_name,
                },
            )

        max_attempts = state_machine.contract.max_retries + 1
        for attempt in range(1, max_attempts + 1):
            llm_resp, llm_rec = self.llm.chat_json(
                system_prompt=self.system_prompt(),
                user_prompt=llm_prompt,
                sop_step=SopStep.SOP_03_DATA_COMPUTE,
                role=self.role,
                state_machine=state_machine,
                max_tokens=8192,
            )
            script_code = str(llm_resp.get("python_script", "")).strip()
            if not script_code:
                last_err = "LLM returned empty python_script"
                if attempt < max_attempts:
                    state_machine.register_retry("data_compute", last_err)
                    llm_prompt = (
                        json.dumps(llm_context, ensure_ascii=False, indent=2)
                        + f"\n\n[RETRY FEEDBACK]\nPrevious attempt failed: {last_err}"
                    )
                    continue
                raise RuntimeError(last_err)

            script_code = self._ensure_matplotlib_cjk_preamble(script_code)

            sbx_res = compute_run_sandbox(
                gateway=self.gateway,
                script_code=script_code,
                input_dir=Path(dataset_path).parent,
                output_dir=target_out_dir,
                role=self.role,
                timeout_sec=30,
                state_machine=state_machine,
                lease=lease,
            )

            if sbx_res.success and result_path.exists() and plot_path.exists():
                parsed_result = json.loads(result_path.read_text(encoding="utf-8"))
                if request.instrument_metadata_policy == "data_only_no_ledger":
                    parsed_result.update(
                        u_b=None, u_b_status="not_evaluated", u_b_formatted=None,
                        u_b_basis="not evaluated (missing instrument ledger)", uncertainty_basis="type_a_only",
                    )
                    result_path.write_text(json.dumps(parsed_result, ensure_ascii=False, indent=2), encoding="utf-8")
                for record in (parsed_result, *(parsed_result.get("channel_results") or [])):
                    if (request.instrument_metadata_policy == "data_only_no_ledger"
                            or record.get("u_b") is None or record.get("u_b_status") == "not_evaluated"):
                        record.update(
                            u_b=None, u_b_status="not_evaluated", u_b_formatted=None,
                            **combined_uncertainty_fields(None, None, format_value_with_uncertainty, None),
                        )
                result_path.write_text(json.dumps(parsed_result, ensure_ascii=False, indent=2), encoding="utf-8")
                # Enforce deterministic V3-CL-05 Decimal rounding & aligned formatting strings
                p_raw = parsed_result.get("primary_value_raw")
                uc_raw = parsed_result.get("u_c_raw")
                if uc_raw is None and parsed_result.get("u_a") is not None and parsed_result.get("u_b") is not None:
                    try:
                        uc_raw = math.hypot(float(parsed_result["u_a"]), float(parsed_result["u_b"]))
                    except (TypeError, ValueError):
                        uc_raw = None
                if p_raw is not None and uc_raw is not None:
                    try:
                        p_val = float(p_raw)
                        uc_val = float(uc_raw)
                        if math.isfinite(p_val) and math.isfinite(uc_val) and uc_val >= 0.0:
                            if uc_val > 0.0:
                                v3_fmt = format_value_with_uncertainty(p_val, uc_val)
                            else:
                                v3_fmt = {
                                    "value_rounded": round(p_val, 6),
                                    "value_formatted": f"{p_val:.6f}",
                                    "uncertainty_rounded": 0.0,
                                    "uncertainty_formatted": "0.000000",
                                    "sig_figs": 1,
                                    "decimal_places": 6,
                                    "formatted_pair": f"{p_val:.6f} ± 0.000000",
                                }
                            parsed_result["u_c_raw"] = uc_val
                            parsed_result["primary_value_rounded"] = v3_fmt["value_rounded"]
                            parsed_result["primary_value_formatted"] = v3_fmt["value_formatted"]
                            parsed_result["u_c_rounded"] = v3_fmt["uncertainty_rounded"]
                            parsed_result["u_c_formatted"] = v3_fmt["uncertainty_formatted"]
                            parsed_result["u_c_sig_figs"] = v3_fmt["sig_figs"]
                            parsed_result["decimal_places"] = v3_fmt["decimal_places"]
                            parsed_result["formatted_pair"] = v3_fmt["formatted_pair"]
                            if isinstance(parsed_result.get("clause_trace"), list):
                                synced_trace = []
                                for tr in parsed_result["clause_trace"]:
                                    if isinstance(tr, dict) and str(tr.get("clause", "")).upper() == "V3-CL-05":
                                        tr = {
                                            **tr,
                                            "primary_value_rounded": v3_fmt["value_formatted"],
                                            "u_c_rounded": v3_fmt["uncertainty_formatted"],
                                            "sig_figs": v3_fmt["sig_figs"],
                                            "formatted_pair": v3_fmt["formatted_pair"],
                                        }
                                    synced_trace.append(tr)
                                parsed_result["clause_trace"] = synced_trace
                            result_path.write_text(
                                json.dumps(parsed_result, ensure_ascii=False, indent=2),
                                encoding="utf-8",
                            )
                    except (TypeError, ValueError):
                        pass

                # Persist the executed script for auditability
                (target_out_dir / "compute_script.py").write_text(script_code, encoding="utf-8")

                evidence_refs = [
                    EvidenceRef(
                        source_type="sqlite_row",
                        source_id=",".join(sorted(device_ids)) or "none",
                        summary=f"Queried {len(instruments)} instrument calibration specs from instruments.db",
                    ),
                    EvidenceRef(
                        source_type="sandbox_output",
                        source_id=f"{sbx_res.container_name}",
                        summary=f"Docker execution succeeded in {sbx_res.duration_sec}s; plot=fit_residuals.png",
                    ),
                ]
                known_limitations = [
                    f"Missing metadata records excluded: {parsed_result.get('missing_metadata_records', [])}"
                ]
                if request.instrument_metadata_policy == "data_only_no_ledger":
                    known_limitations.append(
                        "本数据集声明为无仪器台账纯数据表，已保留全部测量点，合成不确定度仅基于 u_A 评估，未计入仪器台账 u_B"
                    )
                return self.make_artifact(
                    task_id=request.task_id,
                    producer_role=self.role,
                    generation=state_machine.generation,
                    revision=state_machine.revision,
                    artifact_type="compute_result",
                    artifact_path=result_path,
                    evidence_refs=evidence_refs,
                    known_limitations=known_limitations,
                    summary_data={
                        "compute_result": parsed_result,
                        "plot_path": str(plot_path),
                        "sandbox_container": sbx_res.container_name,
                        "llm_record": llm_rec.model_dump(),
                    },
                )

            last_err = (
                f"Sandbox attempt {attempt} failed: error_code={sbx_res.error_code.value}, "
                f"exit_code={sbx_res.exit_code}, stderr={format_stderr_excerpt(sbx_res.stderr)}"
            )
            if attempt < max_attempts:
                state_machine.register_retry("data_compute", last_err)
                llm_prompt = (
                    json.dumps(llm_context, ensure_ascii=False, indent=2)
                    + f"\n\n[SANDBOX EXECUTION ERROR - FIX SCRIPT]\n{last_err}"
                )
            else:
                # Final attempt failed; register_retry trips cap -> BLOCKED
                state_machine.register_retry("data_compute", last_err)

        raise SandboxUnavailableError(last_err)
