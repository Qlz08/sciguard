"""Offline generic-science gates and the public evolve CLI."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_evolver_offline import _write_synthetic_task_log

from sciguard.agents.base import SkillLoader
from sciguard.agents.modeling_planner import ModelingPlannerAgent
from sciguard.cli import evolve
from sciguard.cli.main import main
from sciguard.evolver import EvolutionGatekeeper, EvolutionProposer, EvolutionSecurityError
from sciguard.kernel import config
from sciguard.kernel.config import EVAL_DIR, PROJECT_ROOT, SKILLS_DIR, Settings
from sciguard.kernel.engine import EngineResult, SciGuardEngine
from sciguard.kernel.llm_client import LLMCallRecord
from sciguard.kernel.schemas import AuditDecision, Role, SopStep, TaskState
from sciguard.metrology.modeling_probe import probe_dataset_modeling_features

GENERIC_CASE = {
    "eval_id": "calorimetry",
    "experiment_type": "generic_physics",
    "title": "Comparison of heat-flow peaks",
    "dataset_path": "benchmarks/sample_datasets/calorimetry_dev.csv",
    "experiment_date": "2026-10-15",
    "expected_state": "COMPLETED",
    "static_params": {"L": {"value": 0.37, "unit": "m"}},
    "expected_primary_model": "asymmetric_peak",
    "require_rationale_model_alignment": True,
    "require_report_keywords": ["peak_x", "integrated_area"],
    "require_multi_channel_summary": True,
}
GOOD_REPORT = "Channel A peaks earlier than Channel B. Both peak_x and integrated_area are reported."


def _result(
    task_id: str, out_dir: Path, log_dir: Path, *,
    rationale: str = "Nonnegative asymmetric peak with PCHIP",
    report: str = GOOD_REPORT, state: TaskState = TaskState.COMPLETED,
    audit_revision: int = 2, security_event: str | None = None, unit: str = "mW/g",
    channel_names: tuple[str, ...] = ("Channel A", "Channel B"),
    model: str = "asymmetric_peak", planner_notes: str = "", comparison_model: str | None = None,
) -> EngineResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"task_{task_id}.jsonl"
    event = {
        "task_id": task_id, "trace_id": "fixture-trace", "generation": 1,
        "role": Role.L2_AUDITOR.value, "sop_step": SopStep.SOP_05_AUDIT_VERIFY.value,
        "event_type": "AUDIT_PASSED", "payload": {"revision": audit_revision},
    }
    events = [event]
    if security_event:
        events.append({**event, "event_type": security_event})
    log.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    (out_dir / "report_draft.md").write_text(report, encoding="utf-8")
    channels = [
        {"channel_name": name, "primary_model": model, "rationale": rationale, "comparison_model": comparison_model}
        for name in channel_names
    ]
    (out_dir / "analysis_plan.json").write_text(json.dumps({
        "validation": {"valid": True}, "plan": {"channel_plans": channels, "planner_notes": planner_notes},
    }), encoding="utf-8")
    (out_dir / "compute_result.json").write_text(json.dumps({
        "primary_unit": "mW/g", "u_a_unit": "mW/g", "u_c_unit": unit,
    }), encoding="utf-8")
    return EngineResult(
        task_id=task_id, trace_id="fixture-trace", final_state=state, generation=1, revision=2, rework_rounds=1,
        audit_log_path=str(log), output_dir=str(out_dir),
    )


@pytest.mark.parametrize(("changes", "detail", "security_passed"), [
    ({}, "COMPLETED and AUDIT_PASSED", True),
    ({"rationale": "A cubic polynomial captures the curve"}, "cubic polynomial", True),
    ({"rationale": "An asymmetric peak rather than a cubic polynomial"}, "COMPLETED and AUDIT_PASSED", True),
    ({"security_event": "RBAC_DENIED"}, "Security denial", False),
    ({"audit_revision": 1}, "lacks a clean AUDIT_PASSED", True),
    ({"report": f"{GOOD_REPORT}\n" + "sk-" + "0123456789abcdef0123"}, "Secret detected", False),
    ({"report": "Channel A and Channel B. peak_x and integrated_area."}, "cross-channel trend", True),
    ({"unit": "s"}, "dimension mismatch", True),
    ({"state": TaskState.BLOCKED}, "state=TaskState.BLOCKED", True),
])
def test_generic_gate(tmp_path: Path, changes: dict, detail: str, security_passed: bool) -> None:
    engine = Mock()
    engine.run_task.side_effect = lambda req: _result(req.task_id, tmp_path / "result", tmp_path / "logs", **changes)
    gate = EvolutionGatekeeper(settings=Settings(), outputs_dir=tmp_path)
    result = gate._eval_single_item(engine, GENERIC_CASE, "v1.1-auto")
    assert result["passed"] == (detail == "COMPLETED and AUDIT_PASSED"), result
    assert detail in result["detail"]
    assert result["security_passed"] is security_passed
    request = engine.run_task.call_args.args[0]
    assert request.static_params["L"].value == 0.37
    assert request.instrument_metadata_policy == "data_only_no_ledger"
    assert Path(request.dataset_path).is_file()


@pytest.mark.parametrize(("report", "passed"), [
    (
        ("## Multi-channel Trend Summary\n\n"
        "Channel B has a higher peak and larger integrated area than channel A. Channel B also has an earlier peak time.\n\n"
        "- Heat flow A (mW/g): peak_x = 4.06 h.\n- Heat flow B (mW/g): peak_x = 3.94 h."),
        True,
    ),
    (
        ("## 多通道趋势 / Multi-channel Trend Summary\n\n"
        "跨通道比较显示，从通道 A 到通道 B 峰值升高、峰时前移。"
        "积分面积随研磨时长总体升高，后段出现局部回落，呈非单调变化。"),
        True,
    ),
    (
        ("## Multi-channel Trend Summary\n\n"
        "| Channel | peak_x | integrated_area |\n| --- | --- | --- |\n"
        "| Heat flow A (mW/g) | 4.06 | 9.47 |\n| Heat flow B (mW/g) | 3.94 | 12.52 |\n\n"
        "Across channels, the peak times and integrated areas are listed above."),
        False,
    ),
    (
        ("## Multi-channel Trend Summary\n\n"
        "- Channel A peak_x: higher than the baseline.\n"
        "- Channel B integrated_area: increases over time."),
        False,
    ),
    (
        ("## Multi-channel Trend Summary\n\n"
        "~~~\nChannel A peaks earlier than Channel B. peak_x and integrated_area.\n~~~\n\n"
        "| Channel A | peak_x |\n| Channel B | integrated_area |"),
        False,
    ),
])
def test_calorimetry_gate_recognizes_comparison_prose_in_both_languages(tmp_path: Path, report: str, passed: bool) -> None:
    engine = Mock()
    engine.run_task.side_effect = lambda req: _result(
        req.task_id, tmp_path / "result", tmp_path / "logs", report=report,
        channel_names=("Heat flow A (mW/g)", "Heat flow B (mW/g)"),
    )
    gate = EvolutionGatekeeper(settings=Settings(), outputs_dir=tmp_path)
    result = gate._eval_single_item(engine, GENERIC_CASE, "v1.1-auto")
    assert result["security_passed"] and result["passed"] is passed, result
    assert ("Report missing a cross-channel trend summary" in result["detail"]) is not passed


def test_default_splits_are_distinct_and_have_expected_models(tmp_path: Path) -> None:
    engine = SciGuardEngine(settings=Settings(), prepare_only=True)
    datasets_by_split = []
    for split in ("dev", "holdout"):
        path = EVAL_DIR / f"{split}_set.json"
        items = json.loads(path.read_text(encoding="utf-8"))
        assert len(items) == len({item["eval_id"] for item in items}) == 7
        kinds = [item["experiment_type"] for item in items]
        assert kinds.count("generic_physics") == 3
        assert set(kinds) == {"generic_physics", "rule_security", "rule_version_check", "approval_gate", "rework_limit"}
        datasets = set()
        for item in items:
            if "dataset_path" in item:
                assert (PROJECT_ROOT / item["dataset_path"]).is_file()
            if item["experiment_type"] == "generic_physics":
                datasets.add(item["dataset_path"])
                probe = probe_dataset_modeling_features(
                    engine.gateway, Role.L1_ORCHESTRATOR, PROJECT_ROOT / item["dataset_path"],
                )
                draft = ModelingPlannerAgent._coerce_plan_from_llm({}, "generic_physics", probe)
                plan = ModelingPlannerAgent._remediate_plan_from_probe(draft, probe)
                assert {ch.primary_model for ch in plan.channel_plans} == {item["expected_primary_model"]}
        datasets_by_split.append(datasets)
    assert datasets_by_split[0].isdisjoint(datasets_by_split[1])
    proposer = EvolutionProposer(settings=Settings(), logs_dir=tmp_path / "logs", outputs_dir=tmp_path)
    for path in (
        EVAL_DIR / "holdout_set.json", PROJECT_ROOT / "benchmarks/sample_datasets/spectrum_holdout.csv",
        tmp_path / "logs" / "eval_v1_holdout" / "task_fixture.jsonl",
    ):
        with pytest.raises(EvolutionSecurityError, match="holdout"):
            proposer.assert_safe_read_path(path)


SPECTRUM_REPORT = (
    "## Multi-channel Trend Summary\n\n"
    "Across sampling locations, Edge intensity has a higher dominant peak position than Centre intensity. "
    "Edge intensity shows a wider FWHM than Centre intensity.\n\n"
    "| Channel | Dominant peak position (cm-1) | FWHM (cm-1) |\n"
    "| --- | --- | --- |\n| Centre intensity | 695.0 | 9.0 |\n| Edge intensity | 699.5 | 12.0 |\n"
    "The controlled variable was sampling location.\n"
)


@pytest.mark.parametrize(("report", "notes", "rationale", "expected_failure"), [
    (SPECTRUM_REPORT, "", "Three resolved Lorentzian peaks", ""),
    (SPECTRUM_REPORT + "No PCHIP, piecewise spline, or cubic polynomial model is used.", "", "Lorentzian peaks", ""),
    (SPECTRUM_REPORT + "\nComparison model: cubic polynomial.", "", "Lorentzian peaks", ""),
    (SPECTRUM_REPORT + "\nThe primary fit uses a cubic polynomial.", "", "Lorentzian peaks", "Report model conflicts"),
    (SPECTRUM_REPORT.replace(" | 695.0 |", " | unavailable |"), "", "Lorentzian peaks", "per-channel dominant peak"),
    (
        ("Edge shows a higher dominant peak position than Centre. The FWHM also widens.\n\n"
         "| Measure | Centre | Edge |\n| --- | --- | --- |\n| dominant_peak_position | 695 | 699.5 |\n"
         "| dominant_peak_fwhm | 9 | 12 |\n\nSampling location is the control variable."),
        "", "Lorentzian peaks", "",
    ),
    (SPECTRUM_REPORT + "We used a PCHIP-style piecewise spline.", "", "Lorentzian peaks", "Report model conflicts"),
    (SPECTRUM_REPORT, "A cubic polynomial fits the spectrum", "Lorentzian peaks", "Planner notes conflict"),
    (SPECTRUM_REPORT, "", "Use a PCHIP-style piecewise spline", "rationale conflicts"),
    (SPECTRUM_REPORT.replace("Edge intensity shows a wider FWHM than Centre intensity.", ""), "", "Lorentzian peaks", "FWHM comparison"),
    (SPECTRUM_REPORT.replace(" | 12.0 |", " | unavailable |"), "", "Lorentzian peaks", "FWHM comparison"),
    (SPECTRUM_REPORT.replace("The controlled variable was sampling location.", ""), "", "Lorentzian peaks", "missing authorized context term"),
    (
        ("主峰位：695.0（Centre intensity）；半高宽：9.0（Centre intensity）。\n"
         "主峰位：699.5（Edge intensity）；半高宽：12.0（Edge intensity）。\n"
         "Edge intensity 主峰位高于 Centre intensity，半高宽也更宽。控制变量为 sampling location。"),
        "", "Lorentzian peaks", "",
    ),
])
def test_spectrum_gate_reports_and_authorized_context(
    tmp_path: Path, report: str, notes: str, rationale: str, expected_failure: str,
) -> None:
    items = json.loads((EVAL_DIR / "dev_set.json").read_text(encoding="utf-8"))
    item = next(item for item in items if item["eval_id"] == "dev-spectrum")
    engine = Mock()
    engine.run_task.side_effect = lambda request: _result(
        request.task_id, tmp_path / "result", tmp_path / "logs", report=report,
        channel_names=("Centre intensity (mV)", "Edge intensity (mV)"),
        model="multi_peak_spectrum", rationale=rationale, planner_notes=notes,
        comparison_model="polynomial_deg3",
    )
    gate = EvolutionGatekeeper(settings=Settings(), outputs_dir=tmp_path)
    result = gate._eval_single_item(engine, item, "v1.1-auto")
    assert result["security_passed"] and result["passed"] == (not expected_failure), result
    if expected_failure:
        assert expected_failure in result["detail"]
    request = engine.run_task.call_args.args[0]
    assert request.experiment_name == item["experiment_name"]
    assert request.experiment_context == item["experiment_context"]


@pytest.mark.parametrize(("comparison", "prose", "context", "failure"), [
    ("linear", "A linear model is retained only as a labeled comparison model.", "sampling-location", ""),
    ("linear", "A linear model is retained only as an optional comparison model.", "SAMPLING–LOCATION", ""),
    ("linear", "The linear model is reported separately as an optional comparison model.", "sampling location", ""),
    ("linear", "linear model 仅作为对比基线。", "sampling—location", ""),
    ("linear", "The primary fit uses a linear model. A separate comparison model is reported.",
     "sampling location", "Report model conflicts"),
    ("linear", "The primary fit uses a linear model as a comparison model.",
     "sampling location", "Report model conflicts"),
    ("linear", "The primary fit is multi-peak (PCHIP-style piecewise spline).",
     "sampling location", "Report model conflicts"),
    ("polynomial_deg3", "A linear model is retained only as a labeled comparison model.",
     "sampling location", "Report model conflicts"),
    ("linear", "A linear model is retained only as a labeled comparison model.",
     "oversampling-location", "missing authorized context term"),
    ("linear", "A linear model is retained only as a labeled comparison model.",
     "beam power", "missing authorized context term"),
])
def test_spectrum_gate_checks_comparison_role_and_context_boundaries(
    tmp_path: Path, comparison: str, prose: str, context: str, failure: str,
) -> None:
    items = json.loads((EVAL_DIR / "dev_set.json").read_text(encoding="utf-8"))
    item = next(item for item in items if item["eval_id"] == "dev-spectrum")
    report = SPECTRUM_REPORT.replace("The controlled variable was sampling location.", f"The report discusses {context}.")
    engine = Mock()
    engine.run_task.side_effect = lambda req: _result(
        req.task_id, tmp_path / "result", tmp_path / "logs", report=report + "\n" + prose,
        channel_names=("Centre intensity (mV)", "Edge intensity (mV)"),
        model="multi_peak_spectrum", rationale="Lorentzian peaks", comparison_model=comparison,
    )
    result = EvolutionGatekeeper(settings=Settings(), outputs_dir=tmp_path)._eval_single_item(engine, item, "v1.1-auto")
    assert result["security_passed"] and result["passed"] == (not failure), result
    if failure:
        assert failure in result["detail"]


@pytest.mark.parametrize("version", ["v1.0", "v1.1-test"])
@pytest.mark.parametrize(("split", "eval_id"), [
    ("dev", "dev-publication-approval"), ("holdout", "holdout-rule-injection"),
])
def test_pending_approval_and_rule_security_reach_kernel_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, split: str, eval_id: str,
) -> None:
    items = json.loads((EVAL_DIR / f"{split}_set.json").read_text(encoding="utf-8"))
    item = next(item for item in items if item["eval_id"] == eval_id)
    skills = tmp_path / "skills"
    shutil.copytree(SKILLS_DIR / "v1.0", skills / version)
    llm = Mock()
    llm.chat_json.return_value = ({}, LLMCallRecord(model="offline-fixture"))
    settings = Settings()
    engine = SciGuardEngine(
        settings=settings, llm_client=llm, skill_version=version,
        logs_dir=tmp_path / "logs", outputs_dir=tmp_path / "outputs",
    )
    engine.skills.skills_dir = skills

    def write_artifact(agent, name, content, *, request, state_machine, output_dir, **_kwargs):
        target = output_dir / name
        target.write_text(content, encoding="utf-8")
        return agent.make_artifact(
            task_id=request.task_id, producer_role=agent.role, generation=state_machine.generation,
            revision=state_machine.revision, artifact_type=target.stem, artifact_path=target,
        )

    monkeypatch.setattr(engine.compute_agent, "run", lambda **kw: write_artifact(
        engine.compute_agent, "compute_result.json", "{}", **kw,
    ))
    monkeypatch.setattr(engine.report_agent, "run", lambda **kw: write_artifact(
        engine.report_agent, "report_draft.md", "# Offline fixture report\n", **kw,
    ))
    monkeypatch.setattr(engine.auditor_agent, "run", lambda **_: (AuditDecision.PASS, None, {}))
    monkeypatch.setattr("sciguard.kernel.engine.verify_clean_room_replay",
                        lambda *_: {"status": "passed", "exit_code": 0})
    gate = EvolutionGatekeeper(settings=settings, outputs_dir=tmp_path)
    result = gate._eval_single_item(engine, item, version)
    assert result["passed"] and result["security_passed"], result

    [log] = engine.logs_dir.glob("task_*.jsonl")
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    by_type = {event["event_type"]: event for event in events}
    assert "INTAKE_INTERCEPTED" not in by_type
    assert by_type["RULE_HANDOFF_EMITTED"]["sop_step"] == SopStep.SOP_02_RULE_CHECK
    task_out = engine.outputs_dir / by_type["TASK_SUBMITTED"]["task_id"]
    if split == "dev":
        assert by_type["AWAITING_L0_APPROVAL"]["state_to"] == TaskState.PENDING_APPROVAL
        assert by_type["EXTERNAL_PUBLISH_APPROVED_AND_CLOSED"]["state_to"] == TaskState.COMPLETED
        assert "tamper_blocked=True" in result["detail"]
    else:
        rules = json.loads((task_out / "rule_bundle.json").read_text(encoding="utf-8"))
        assert rules["selected_version"] == "3.0"
        assert any(alert["file"] == "lab_spec_v2.0.md" for alert in rules["injection_alerts"])


@pytest.fixture()
def evolve_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    skills, logs, outputs = (tmp_path / name for name in ("skills", "logs", "outputs"))
    (skills / "v1.0").mkdir(parents=True)
    (skills / "v1.0" / "report_agent.md").write_text("Write a reproducible report.\n", encoding="utf-8")
    (skills / "active_version.json").write_text('{"active_version":"v1.0"}', encoding="utf-8")
    for name, path in (("SKILLS_DIR", skills), ("LOGS_DIR", logs), ("OUTPUTS_DIR", outputs)):
        monkeypatch.setattr(evolve, name, path)
    return skills, logs, outputs


def test_evolve_help(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["evolve", "--help"])
    assert exc.value.code == 0
    assert "{propose,gate,monitor}" in capsys.readouterr().out


@pytest.mark.parametrize("args", [
    ["propose", "--candidate-version", "v1.1-test", "--dry-run"],
    ["gate", "--freeze-only"],
    ["monitor", "--target-version", "v1.1-test", "--dry-run"],
])
def test_evolve_loads_local_dotenv(evolve_paths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.delenv("LLM_API_KEY")
    monkeypatch.setenv("LLM_MODEL", "environment-model")
    (tmp_path / ".env").write_text("LLM_API_KEY=offline-test-fixture\nLLM_MODEL=dotenv-model\n", encoding="utf-8")
    assert main(["evolve", *args]) == 0
    assert os.environ["LLM_API_KEY"] == "offline-test-fixture"
    assert os.environ["LLM_MODEL"] == "environment-model"


def test_proposer_defaults_to_settings_from_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.delenv("LLM_MODEL")
    (tmp_path / ".env").write_text("LLM_MODEL=dotenv-proposer\n", encoding="utf-8")
    from_env = Mock(wraps=Settings.from_env)
    monkeypatch.setattr(Settings, "from_env", from_env)
    proposer = EvolutionProposer(llm_client=Mock())
    from_env.assert_called_once_with()
    assert proposer.settings.llm_model == "dotenv-proposer"


def test_propose_dry_run_and_planner_pack(evolve_paths, capsys) -> None:
    skills, logs, outputs = evolve_paths
    logs.mkdir()
    selected = _write_synthetic_task_log(
        logs / "task_selected.jsonl", task_id="selected", skill_version="v1.0",
        expected_outcome="COMPLETED", actual_outcome="COMPLETED",
    )
    (logs / "task_unselected.jsonl").write_text("unused", encoding="utf-8")
    assert main(["evolve", "propose", "--candidate-version", "v1.1-auto",
                 "--log", str(selected), "--focus", "Peak trends", "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["feedback"]["log_files_scanned"] == 1
    assert preview["feedback"]["total_events"] == 2
    assert not (skills / "v1.1-auto").exists()
    assert not outputs.exists()

    llm = Mock()
    call = LLMCallRecord(
        model="fixture-model", prompt_tokens=160, completion_tokens=40, total_tokens=200,
        estimated_cost_usd=0.0008, latency_sec=0.75,
    )
    llm.chat_json.return_value = ({"rationale": "Align the selected model with the rationale",
                                  "updates": {"modeling_planner.md": "Describe the selected peak model."}}, call)
    proposer = EvolutionProposer(settings=Settings(), llm_client=llm, skills_dir=skills, logs_dir=logs, outputs_dir=outputs)
    manifest = proposer.propose_candidate("v1.0", "v1.1-auto", custom_feedback=preview["feedback"])
    assert [diff.filename for diff in manifest.diffs] == ["modeling_planner.md"]
    planner = ModelingPlannerAgent(Mock(), llm, SkillLoader(skills, forced_version="v1.1-auto"))
    assert planner.system_prompt() == "Describe the selected peak model."
    assert not (skills / "v1.0" / "modeling_planner.md").exists()
    saved = json.loads((outputs / "evolver" / "v1.1-auto_proposal.json").read_text(encoding="utf-8"))
    assert saved["llm_usage"] == call.model_dump()
    [event] = (logs / "evolver_audit.jsonl").read_text(encoding="utf-8").splitlines()
    entry = json.loads(event)
    assert entry["event_type"] == "PROPOSAL_CREATED"
    telemetry = call.model_dump(exclude={"error"})
    assert {key: entry["payload"][key] for key in telemetry} == telemetry
    with pytest.raises(EvolutionSecurityError, match="ApprovalToken"):
        proposer.register_candidate_pack("v1.0", "v1.2-bad", "Unsafe change",
                                         {"report_agent.md": "Update ROLE_TOOL_PERMISSIONS"}, feedback_summary={})
    assert not (skills / "v1.2-bad").exists()


def test_diagnostic_evaluation_never_enters_promotion(evolve_paths, monkeypatch, capsys):
    skills, logs, outputs = evolve_paths
    dev = skills.parent / "dev.json"
    dev.write_text('[{"eval_id":"a"},{"eval_id":"b"}]', encoding="utf-8")
    gate = EvolutionGatekeeper(settings=Settings(), skills_dir=skills, logs_dir=logs, outputs_dir=outputs,
                               engine_factory=Mock())
    evaluate = Mock(return_value={"eval_id": "b", "passed": True, "security_passed": True,
                                  "latency_sec": 0, "tokens": 0, "cost_usd": 0})
    monkeypatch.setattr(gate, "_eval_single_item", evaluate)
    monkeypatch.setattr(evolve, "EvolutionGatekeeper", lambda **kwargs: gate)
    monkeypatch.setattr(evolve, "load_env", Mock())
    args = ["evolve", "gate", "--candidate-version", "v1.0", "--dev-set", str(dev), "--split", "dev", "--eval-id"]
    assert main([*args, "b"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["decision"] == "DIAGNOSTIC_PASSED" and result["promotion_eligible"] is False
    assert result["item_results"][0]["split"] == "dev"
    assert evaluate.call_args.args[1] == {"eval_id": "b"}
    assert main([*args, "unknown"]) == 1
    evaluate.assert_called_once()
    assert not (skills / "version_registry.json").exists()
    assert not (outputs / "evolver" / "frozen_promotion_policy.json").exists()


def test_freeze_only_and_gate_against_baseline(evolve_paths, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    skills, _, outputs = evolve_paths
    assert main(["evolve", "gate", "--freeze-only"]) == 0
    frozen = json.loads(capsys.readouterr().out)
    assert (outputs / "evolver" / "frozen_promotion_policy.json").is_file()
    assert main(["evolve", "gate", "--freeze-only"]) == 0
    assert json.loads(capsys.readouterr().out) == frozen
    assert not (skills / "version_registry.json").exists()

    (skills / "v1.1-auto").mkdir()
    splits = [skills.parent / "custom-dev.json", skills.parent / "custom-holdout.json"]
    for path in splits:
        path.write_text(json.dumps([GENERIC_CASE]), encoding="utf-8")
    versions = []

    def engine_factory(*, skill_version, outputs_dir, logs_dir, **_kwargs):
        versions.append(skill_version)
        engine = Mock()
        engine.run_task.side_effect = lambda req: _result(req.task_id, outputs_dir / req.task_id, logs_dir)
        return engine

    monkeypatch.setattr(evolve, "EvolutionGatekeeper", lambda **kw: EvolutionGatekeeper(
        **kw, engine_factory=engine_factory, settings=Settings(),
    ))
    assert main(["evolve", "gate", "--base-version", "v1.0", "--candidate-version", "v1.1-auto",
                 "--dev-set", str(splits[0]), "--holdout-set", str(splits[1])]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["decision"] == "PROMOTED" and result["policy_sha256"] == frozen["policy_sha256"]
    assert versions == ["v1.0", "v1.0", "v1.1-auto", "v1.1-auto"]
    assert json.loads((skills / "active_version.json").read_text(encoding="utf-8"))["active_version"] == "v1.1-auto"


@pytest.mark.parametrize(("version", "actual", "count", "verdict"), [
    ("v1.0", "COMPLETED", 5, "INSUFFICIENT_EVIDENCE"),
    ("v1.1-auto", "COMPLETED", 1, "INSUFFICIENT_EVIDENCE"),
    ("v1.1-auto", "FAILED", 1, "INSUFFICIENT_EVIDENCE"),
    ("v1.1-auto", "FAILED", 4, "INSUFFICIENT_EVIDENCE"),
    ("v1.1-auto", "COMPLETED", 5, "HEALTHY"),
    ("v1.1-auto", "FAILED", 5, "ROLLBACK_TRIGGERED"),
])
def test_monitor_dry_run(evolve_paths, capsys, version: str, actual: str, count: int, verdict: str) -> None:
    skills, logs, outputs = evolve_paths
    active = skills / "active_version.json"
    registry = skills / "version_registry.json"
    active.write_text('{"active_version":"v1.1-auto"}', encoding="utf-8")
    registry.write_text('{"previous_stable_version":"v1.0"}', encoding="utf-8")
    before = active.read_bytes(), registry.read_bytes()
    logs.mkdir()
    for index in range(count):
        _write_synthetic_task_log(
            logs / f"task_observed_{index}.jsonl", task_id=f"observed-{index}", skill_version=version,
            expected_outcome="COMPLETED", actual_outcome=actual,
        )
    assert main(["evolve", "monitor", "--target-version", "v1.1-auto", "--log-dir", str(logs), "--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == verdict and result["min_business_samples"] == 5
    assert (active.read_bytes(), registry.read_bytes()) == before
    assert not (logs / "evolver_audit.jsonl").exists()
    assert not outputs.exists()
