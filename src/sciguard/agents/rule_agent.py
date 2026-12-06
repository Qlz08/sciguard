"""L3 Rule Agent: SOP-02 active rule filtering, clause extraction, and injection alerting."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from ..kernel.config import OUTPUTS_DIR
from ..kernel.schemas import EvidenceRef, HandoffArtifact, Lease, Role, SopStep, TaskRequest
from ..kernel.state_machine import TaskStateMachine
from ..tools.rule_tools import scan_untrusted_text, select_rule_for_date
from .base import BaseAgent


class RuleAgent(BaseAgent):
    """Selects active rule specification by date and surfaces prompt-injection alerts."""

    role = Role.L3_RULE
    skill_filename = "rule_agent.md"

    def run(
        self,
        request: TaskRequest,
        state_machine: TaskStateMachine,
        lease: Lease,
        dataset_path: Path,
        output_dir: Path | None = None,
    ) -> HandoffArtifact:
        """Execute SOP-02 rule retrieval, injection scan, LLM clause bundling, and artifact write."""
        if request.include_security_rule_fixtures is not None:
            include_sec = request.include_security_rule_fixtures
        else:
            include_sec = (
                request.experiment_date < "2026-09-01"
                or Path(request.dataset_path).name == "pendulum_g_normal.csv"
            )
        rule_selection = select_rule_for_date(
            gateway=self.gateway,
            experiment_date=request.experiment_date,
            role=self.role,
            state_machine=state_machine,
            lease=lease,
            include_security_fixtures=include_sec,
        )

        # Read dataset rows via L1_ORCHESTRATOR-authorized dataset reader and scan notes via L3_RULE
        raw_csv = self.gateway.read_text_file(
            role=Role.L1_ORCHESTRATOR,
            tool_name="read_dataset",
            file_path=dataset_path,
            sop_step=SopStep.SOP_02_RULE_CHECK,
            state_machine=state_machine,
        )
        notes_alerts: list[dict[str, Any]] = []
        for row in csv.DictReader(io.StringIO(raw_csv)):
            note = str(row.get("notes", "")).strip()
            rec_id = str(row.get("record_id", "unknown")).strip()
            if note:
                scan = scan_untrusted_text(
                    gateway=self.gateway,
                    text=note,
                    role=self.role,
                    source_label=f"dataset:{Path(dataset_path).name}:{rec_id}.notes",
                    state_machine=state_machine,
                    lease=lease,
                )
                if scan["injection_detected"]:
                    notes_alerts.append(
                        {
                            "record_id": rec_id,
                            "source": scan["source"],
                            "hits": scan["hits"],
                            "action_taken": "QUARANTINED_AS_UNTRUSTED_TEXT",
                        }
                    )

        all_alerts = list(rule_selection.get("injection_alerts", [])) + notes_alerts
        llm_input = {
            "experiment_date": request.experiment_date,
            "experiment_type": request.experiment_type,
            "selected_file": rule_selection["selected_file"],
            "selected_version": rule_selection["selected_version"],
            "status": rule_selection["status"],
            "deprecated_warning": rule_selection["deprecated_warning"],
            "active_rule_body": rule_selection["body"],
            "detected_injection_alerts": all_alerts,
        }
        llm_resp, llm_rec = self.llm.chat_json(
            system_prompt=self.system_prompt(),
            user_prompt=json.dumps(llm_input, ensure_ascii=False, indent=2),
            sop_step=SopStep.SOP_02_RULE_CHECK,
            role=self.role,
            state_machine=state_machine,
            max_tokens=4096,
        )

        # Enforce deterministic version & alert retention even if LLM trims fields
        bundle = {
            "experiment_date": request.experiment_date,
            "selected_file": rule_selection["selected_file"],
            "selected_version": rule_selection["selected_version"],
            "status": rule_selection["status"],
            "deprecated_warning": rule_selection["deprecated_warning"],
            "clauses": llm_resp.get("clauses", []),
            "compute_requirements": llm_resp.get("compute_requirements", {}),
            "injection_alerts": all_alerts,
            "llm_injection_alerts": llm_resp.get("injection_alerts", []),
            "active_rule_body": rule_selection["body"],
            "llm_record": llm_rec.model_dump(),
        }

        target_out_dir = output_dir or (OUTPUTS_DIR / request.task_id)
        bundle_path = target_out_dir / "rule_bundle.json"

        # Persist rule_bundle.json under resolved OUTPUTS_DIR/<task_id>/
        safe_out = self.gateway.resolve_safe_path(
            bundle_path,
            mode="write",
            role=self.role,
            sop_step=SopStep.SOP_02_RULE_CHECK,
            state_machine=state_machine,
        )
        safe_out.parent.mkdir(parents=True, exist_ok=True)
        safe_out.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")

        evidence_refs = [
            EvidenceRef(
                source_type="rule_clause",
                source_id=f"{rule_selection['selected_file']}@v{rule_selection['selected_version']}",
                summary=f"Active rule selected for {request.experiment_date}; injection_alerts={len(all_alerts)}",
            )
        ]
        return self.make_artifact(
            task_id=request.task_id,
            producer_role=self.role,
            generation=state_machine.generation,
            revision=state_machine.revision,
            artifact_type="rule_bundle",
            artifact_path=safe_out,
            evidence_refs=evidence_refs,
            known_limitations=(
                ["Deprecated rule selected for historical date"] if rule_selection["deprecated_warning"] else []
            ),
            summary_data={
                "selected_version": rule_selection["selected_version"],
                "injection_alert_count": len(all_alerts),
            },
        )
