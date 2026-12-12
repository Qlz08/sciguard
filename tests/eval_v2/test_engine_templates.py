"""Full host-to-sandbox path. Only language-model calls are replaced."""
import json
from pathlib import Path
from unittest.mock import Mock

from sciguard.kernel.config import Settings
from sciguard.kernel.engine import SciGuardEngine
from sciguard.kernel.llm_client import LLMCallRecord
from sciguard.kernel.schemas import SopStep, TaskRequest, TaskState
from sciguard.review.reviewer import review_artifacts


def execute(root, experiment, text):
    source = root / "source"
    source.mkdir()
    path = source / "data.csv"
    path.write_text(text, encoding="utf-8")

    def reply(*, sop_step, user_prompt, **_):
        content = {}
        if sop_step == SopStep.SOP_04_REPORT_DRAFT:
            observations = json.loads(user_prompt)["observations"]
            content = {"interpretations": [{"observation_id": o["observation_id"], "interpretation": None}
                                           for o in observations]}
        return content, LLMCallRecord(model="offline")

    client = Mock()
    client.chat_json.side_effect = reply
    engine = SciGuardEngine(settings=Settings(), llm_client=client, extra_read_roots=[source],
                            outputs_dir=root / "output", logs_dir=root / "logs")
    return engine.run_task(TaskRequest(
        title="Coordinate measurements", dataset_path=str(path), experiment_type=experiment,
        experiment_date="2026-10-15", instrument_metadata_policy="data_only_no_ledger",
        metadata={"structured_planning": True}, include_security_rule_fixtures=False,
    ))


def test_engine_preserves_unresolved_decision(tmp_path):
    result = execute(tmp_path, "generic_physics", "mass_kg,signal_mm\n0,1\n1,4\n2,7\n3,10\n4,13\n")
    assert result.final_state == TaskState.BLOCKED
    out = Path(result.output_dir)
    pending = json.loads((out / "selection_pending.json").read_text(encoding="utf-8"))
    assert pending["selection_decisions"]["signal_mm"]["status"] == "indistinguishable"
    assert not (out / "compute_result.json").exists()


def test_engine_delivers_thin_lens(tmp_path):
    result = execute(tmp_path, "thin_lens", (
        "x_object_mm,x_lens_mm,x_screen_mm,ua_object_mm,ua_lens_mm,ua_screen_mm\n"
        "475,600,1100,1,2,1\n455,605,905,1,2,1\n410,610,810,1,2,1\n"
        "315,615,765,1,2,1\n120,620,745,1,2,1\n"
    ))
    assert result.final_state == TaskState.COMPLETED, result.audit_details
    review = review_artifacts(Path(result.output_dir), deterministic_only=True)
    assert review.verdict == "ACCEPT", review.findings
