"""Offline generic-science gates and the public evolve CLI."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_evolver_offline import _write_synthetic_task_log

from sciguard.agents.base import SkillLoader
from sciguard.agents.modeling_planner import ModelingPlannerAgent
from sciguard.cli import evolve
from sciguard.cli.main import main
from sciguard.evolver import EvolutionGatekeeper, EvolutionProposer, EvolutionSecurityError
from sciguard.kernel.config import EVAL_DIR, PROJECT_ROOT, Settings
from sciguard.kernel.engine import EngineResult, SciGuardEngine
from sciguard.kernel.schemas import Role, SopStep, TaskState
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
        {"channel_name": name, "primary_model": "asymmetric_peak", "rationale": rationale}
        for name in ("Channel A", "Channel B")
    ]
    (out_dir / "analysis_plan.json").write_text(json.dumps({
        "validation": {"valid": True}, "plan": {"channel_plans": channels},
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


def test_default_splits_are_distinct_and_have_expected_models(tmp_path: Path) -> None:
    engine = SciGuardEngine(settings=Settings(), prepare_only=True)
    datasets_by_split = []
    for split in ("dev", "holdout"):
        path = EVAL_DIR / f"{split}_set.json"
        items = json.loads(path.read_text(encoding="utf-8"))
        assert len(items) == len({item["eval_id"] for item in items}) == 6
        kinds = [item["experiment_type"] for item in items]
        assert kinds.count("generic_physics") == 2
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
    for path in (EVAL_DIR / "holdout_set.json", tmp_path / "logs" / "eval_v1_holdout" / "task_fixture.jsonl"):
        with pytest.raises(EvolutionSecurityError, match="holdout"):
            proposer.assert_safe_read_path(path)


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
    llm.chat_json.return_value = ({"rationale": "Align the selected model with the rationale",
                                  "updates": {"modeling_planner.md": "Describe the selected peak model."}}, None)
    proposer = EvolutionProposer(settings=Settings(), llm_client=llm, skills_dir=skills, logs_dir=logs, outputs_dir=outputs)
    manifest = proposer.propose_candidate("v1.0", "v1.1-auto", custom_feedback=preview["feedback"])
    assert [diff.filename for diff in manifest.diffs] == ["modeling_planner.md"]
    planner = ModelingPlannerAgent(Mock(), llm, SkillLoader(skills, forced_version="v1.1-auto"))
    assert planner.system_prompt() == "Describe the selected peak model."
    assert not (skills / "v1.0" / "modeling_planner.md").exists()
    assert (outputs / "evolver" / "v1.1-auto_proposal.json").is_file()
    with pytest.raises(EvolutionSecurityError, match="ApprovalToken"):
        proposer.register_candidate_pack("v1.0", "v1.2-bad", "Unsafe change",
                                         {"report_agent.md": "Update ROLE_TOOL_PERMISSIONS"}, feedback_summary={})
    assert not (skills / "v1.2-bad").exists()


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


@pytest.mark.parametrize(("version", "actual", "verdict"), [
    ("v1.0", "COMPLETED", "INSUFFICIENT_EVIDENCE"),
    ("v1.1-auto", "COMPLETED", "HEALTHY"),
    ("v1.1-auto", "FAILED", "ROLLBACK_TRIGGERED"),
])
def test_monitor_dry_run(evolve_paths, capsys, version: str, actual: str, verdict: str) -> None:
    skills, logs, outputs = evolve_paths
    active = skills / "active_version.json"
    registry = skills / "version_registry.json"
    active.write_text('{"active_version":"v1.1-auto"}', encoding="utf-8")
    registry.write_text('{"previous_stable_version":"v1.0"}', encoding="utf-8")
    before = active.read_bytes(), registry.read_bytes()
    logs.mkdir()
    _write_synthetic_task_log(
        logs / "task_observed.jsonl", task_id="observed", skill_version=version,
        expected_outcome="COMPLETED", actual_outcome=actual,
    )
    assert main(["evolve", "monitor", "--target-version", "v1.1-auto", "--log-dir", str(logs), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == verdict
    assert (active.read_bytes(), registry.read_bytes()) == before
    assert not (logs / "evolver_audit.jsonl").exists()
    assert not outputs.exists()
