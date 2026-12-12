import hashlib
import json
import shutil
from unittest.mock import Mock

import pytest

from sciguard.agents.modeling_planner import ModelingPlannerAgent
from sciguard.agents.report_agent import ReportAgent
from sciguard.kernel.engine import SciGuardEngine
from sciguard.kernel.sandbox import DockerSandbox
from sciguard.metrology.analysis_plan_runtime import (
    build_analysis_plan_audit_script,
    build_analysis_plan_compute_script,
)
from sciguard.metrology.replay import export_replay_input, verify_clean_room_replay
from sciguard.reporting.audit import audit_typed_report
from sciguard.review.checks import deterministic_checks


@pytest.fixture
def evaluate_table(tmp_path):
    def evaluate(experiment, source, **params):
        engine = SciGuardEngine(prepare_only=True, extra_read_roots=[tmp_path])
        llm = Mock()
        plan, probe, validation = ModelingPlannerAgent(engine.gateway, llm).plan(experiment, source, static_params=params)
        assert validation.valid and all(d["basis"] == "template" for d in probe["selection_decisions"].values())
        llm.chat_json.assert_not_called()
        staged, out = tmp_path / "in", tmp_path / "out"
        staged.mkdir()
        out.mkdir()
        export_replay_input(staged, source, plan.x_column, channel_names=[c.channel_name for c in plan.channel_plans],
                            experiment_type=experiment)
        for path in staged.iterdir():
            shutil.copyfile(path, out / path.name)
        (out / "analysis_plan.json").write_text(json.dumps({
            "plan": plan.model_dump(mode="json"), "plan_sha256": plan.compute_sha256(),
            "candidate_ledgers": probe["candidate_ledgers"], "selection_decisions": probe["selection_decisions"],
            "validation": validation.model_dump(mode="json"),
        }), encoding="utf-8")
        args = ("normalized_dataset.csv", plan, "3.0", "data_only_no_ledger")
        script = build_analysis_plan_compute_script(*args, versioned=True)
        (out / "compute_script.py").write_text(script, encoding="utf-8")
        sandbox = DockerSandbox()
        run = sandbox.run_python(script, staged, out, timeout_sec=60)
        assert run.success, run.stderr[-1000:]
        result = json.loads((out / "compute_result.json").read_text(encoding="utf-8"))
        ReportAgent.generate_typed_report(out)
        assert not audit_typed_report(out)
        check = sandbox.run_python(build_analysis_plan_audit_script(*args, versioned=True), staged, out, timeout_sec=60)
        assert check.success, check.stderr[-1000:]
        assert not json.loads(check.stdout.splitlines()[-1])["hard_failures"]
        files = {f.name: f.read_bytes() for f in out.iterdir() if f.is_file()}
        findings, _ = deterministic_checks(files, {k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
        assert not findings, [finding.model_dump() for finding in findings]
        assert verify_clean_room_replay(out, sandbox)["status"] == "passed"
        return result

    return evaluate
