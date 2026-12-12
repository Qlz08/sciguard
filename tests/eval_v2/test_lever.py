"""Exercise real multi-table intake and sandbox computation against the frozen mechanical case."""
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest

from sciguard.agents.compute_agent import ComputeAgent
from sciguard.agents.modeling_planner import ModelingPlannerAgent
from sciguard.agents.report_agent import ReportAgent
from sciguard.kernel.engine import SciGuardEngine
from sciguard.kernel.sandbox import DockerSandbox
from sciguard.metrology.analysis_plan_runtime import (
    build_analysis_plan_audit_script,
    build_analysis_plan_compute_script,
)
from sciguard.metrology.bundle_tools import inspect_dataset_bundle, stage_dataset_bundle_inputs
from sciguard.metrology.replay import export_replay_input
from sciguard.metrology.selection import SelectionBlocked
from sciguard.reporting.audit import audit_typed_report
from sciguard.review.checks import deterministic_checks
from sciguard.review.reviewer import review_artifacts

CASE = json.loads(Path(__file__).with_name("lever.json").read_text(encoding="utf-8"))


def setup_lever(root, variant):
    base = root / "source"
    base.mkdir()
    unit = variant.get("length_unit", "mm")
    scale = 0.001 if unit == "m" else 1
    with (base / "params.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["parameter", "value", "unit", "delta_inst", "delta_unit"])
        for name, value in CASE["geometry_mm"].items():
            if name == "d":
                value *= variant.get("diameter_factor", 1)
            for _ in range(3 if name == "d" else 1):
                missing = variant.get("omit") == "d_limit" and name == "d"
                writer.writerow([name, scale * value, unit, "" if missing else scale * 0.001, unit])
    path = base / "series.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        single = variant.get("omit") == "unload_mm"
        writer.writerow(["mass_kg", f"n_load_{unit}"] + ([] if single else [f"n_unload_{unit}"])
                        + ["delta_inst", "delta_unit"])
        data = list(zip(*CASE["series"].values(), strict=True))
        for x, up, down in reversed(data) if variant.get("reverse") else data:
            zero = variant.get("offset_mm", 0)
            gap = variant.get("branch_offset_mm", 0)
            writer.writerow([x, (up+zero+gap)*scale] + ([] if single else [(down+zero-gap)*scale])
                            + [0.01*scale, unit])
    out = root / "out"
    out.mkdir()
    engine = SciGuardEngine(prepare_only=True, extra_read_roots=[base], outputs_dir=out)
    bundle = inspect_dataset_bundle(engine.gateway, base)
    llm = Mock()
    plan, probe, val = ModelingPlannerAgent(engine.gateway, llm).plan(CASE["experiment"], path, dataset_bundle=bundle)
    assert val.valid and plan.template_sha256 and probe["selection_decisions"]
    llm.chat_json.assert_not_called()
    staged = stage_dataset_bundle_inputs(engine.gateway, bundle, out)
    series = next(t for t in bundle.tables if t.table_id == plan.primary_series_table_id)
    return plan, staged, series.staged_filename, {
        "plan": plan.model_dump(mode="json"), "plan_sha256": plan.compute_sha256(),
        "candidate_ledgers": probe["candidate_ledgers"], "selection_decisions": probe["selection_decisions"],
        "validation": val.model_dump(mode="json"),
    }


def test_missing_pair_blocks_before_calculation(tmp_path):
    with pytest.raises(SelectionBlocked) as error:
        setup_lever(tmp_path, CASE["variants"][-2])
    assert "missing_pair" in error.value.evidence["errors"]


@pytest.mark.parametrize("variant", [{"id": "base"}] + [v for v in CASE["variants"] if v["id"] != "missing_branch"],
                         ids=lambda v: v["id"])
def test_lever_docker(tmp_path, variant):
    plan, staged, name, document = setup_lever(tmp_path, variant)
    out = tmp_path / "delivery"
    sandbox = DockerSandbox()
    out.mkdir()
    (out / "analysis_plan.json").write_text(json.dumps(document), encoding="utf-8")
    export_replay_input(out, staged / name, plan.x_column, channel_names=[plan.channel_plans[0].channel_name])
    for file in ("normalized_dataset.csv", "row_mapping.json"):
        shutil.copyfile(out / file, staged / file)
    args = ("normalized_dataset.csv", plan, "3.0", "external_bundle_ledger")
    compute = build_analysis_plan_compute_script(*args, versioned=True)
    compute = ComputeAgent._ensure_matplotlib_cjk_preamble(compute)
    audit = build_analysis_plan_audit_script(*args, versioned=True)
    (out / "compute_script.py").write_text(compute, encoding="utf-8")
    shutil.copytree(staged, out / "inputs_staged")
    run = sandbox.run_python(compute, staged, out, timeout_sec=60)
    assert run.success, run.stderr[-1500:]
    result = json.loads((out / "compute_result.json").read_text(encoding="utf-8"))
    derived, = result["indirect_formula_results"]
    assert derived["target_value_raw"] == pytest.approx(CASE["expected"]["E_Pa"] * variant.get("E_ratio", 1))
    paired, = result["hysteresis_diagnostics"]
    scale = 0.001 if variant.get("length_unit") == "m" else 1
    assert paired["max_backlash"] == pytest.approx(variant.get("gap_mm", 0) * scale)
    assert paired["successive_difference_slope"] == pytest.approx(12 * scale)
    assert result["primary_value_raw"] == pytest.approx(12 * scale)
    missing = variant["id"] == "missing_B"
    if missing:
        assert derived["missing_type_b"] == ["d"]
        assert derived["u_c_status"] == variant["status"] and derived["target_u_c_raw"] is None
        assert derived["variance_weight_sum_pct"] is None
    else:
        diameter = 0.5 * variant.get("diameter_factor", 1)
        expected_relative = math.hypot(0.001/1000, 0.001/1500, 0.001/60, 0.002/diameter,
                                       0.01/(12*math.sqrt(4.375))) / math.sqrt(3)
        assert derived["target_u_c_raw"] == pytest.approx(derived["target_value_raw"] * expected_relative)
        assert derived["variance_weight_sum_pct"] == pytest.approx(100)
    ReportAgent.generate_typed_report(out)
    assert not audit_typed_report(out)
    report = (out / "report_draft.md").read_text(encoding="utf-8")
    assert "逐差法斜率" in report and "最大加减载差" in report
    assert ("缺少 B 类不确定度的输入为 d" in report) == missing
    if variant["id"] not in {"base", "missing_B"}:
        return
    files = {f.name: f.read_bytes() for f in out.iterdir() if f.is_file()}
    findings, _ = deterministic_checks(files, {name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
    assert not findings, [finding.model_dump() for finding in findings]
    check = sandbox.run_python(audit, staged, out, timeout_sec=60)
    assert check.success, check.stderr[-1500:]
    assert not json.loads(check.stdout.splitlines()[-1])["hard_failures"]
    review = review_artifacts(out, check_replay=True, sandbox=sandbox)
    assert review.verdict == "ACCEPT", review.findings
    (out / "inputs_staged" / "params.csv").write_bytes(b"changed")
    assert review_artifacts(out, check_replay=True, sandbox=sandbox).verdict == "REJECT"
