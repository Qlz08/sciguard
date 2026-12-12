import csv
import json
import math
import shutil
from dataclasses import astuple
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
from sciguard.metrology.raw_coordinates import ConjugateReading, fit_thin_lens
from sciguard.metrology.replay import export_replay_input, verify_clean_room_replay
from sciguard.reporting.audit import audit_typed_report


def readings(scale=1, offset=0, noise=0):
    data = []
    for i, (u, v) in enumerate([(125, 500), (150, 300), (200, 200), (300, 150), (500, 125)]):
        lens = 600 + 5*i
        positions = (lens-u, lens + (noise if i == 1 else 0), lens+v)
        data.append(ConjugateReading(*(offset+x*scale for x in positions), scale, 2*scale, scale))
    return data


def test_shared_coordinate_uncertainty_by_independent_implicit_derivative():
    rows = readings()
    fit = fit_thin_lens(rows)
    assert fit.focal_length == pytest.approx(100)
    assert fit.chi_squared == pytest.approx(0) and fit.dof == 4
    weights = []
    for row in rows:
        u, v, *_ = row.differences()
        # For each pair f = uv/(u+v). Perturb the three positions independently.
        a, b = (v/(u+v))**2, (u/(u+v))**2
        weights.append(1 / (a*a + 4*(a-b)**2 + b*b))
    assert fit.standard_uncertainty == pytest.approx(1/math.sqrt(sum(weights)))


def test_reciprocity_origin_scale_and_noisy_coordinates():
    rows = readings(noise=2)
    fit = fit_thin_lens(rows)
    assert 0 < fit.chi_squared < 1
    assert fit.adjusted_object_distances[1] != pytest.approx(152)
    scaled = fit_thin_lens(readings(scale=0.001, offset=3, noise=2))
    assert scaled.focal_length == pytest.approx(fit.focal_length / 1000)
    assert scaled.standard_uncertainty == pytest.approx(fit.standard_uncertainty / 1000)
    mirrored = fit_thin_lens([ConjugateReading(-r.screen_position, -r.lens_position, -r.object_position,
                                              r.u_screen, r.u_lens, r.u_object) for r in reversed(rows)])
    assert mirrored.focal_length == pytest.approx(fit.focal_length)
    assert mirrored.chi_squared == pytest.approx(fit.chi_squared)


@pytest.mark.parametrize("invalid", [(0, 1, 2, 0, 1, 1), (1, 1, 2, 1, 1, 1), (0, 1, math.nan, 1, 1, 1)])
def test_unsupported_triplet_abstains(invalid):
    with pytest.raises(ValueError):
        fit_thin_lens([*readings(), ConjugateReading(*invalid)])


def test_coordinate_template_replay(tmp_path):
    source = tmp_path / "positions.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x_object_mm", "x_lens_mm", "x_screen_mm", "ua_object_mm", "ua_lens_mm", "ua_screen_mm"])
        writer.writerows(astuple(row) for row in readings(noise=2))
    engine = SciGuardEngine(prepare_only=True, extra_read_roots=[tmp_path])
    llm = Mock()
    plan, probe, validation = ModelingPlannerAgent(engine.gateway, llm).plan("thin_lens", source)
    assert validation.valid and probe["selection_decisions"]["image_distance_m"]["basis"] == "template"
    llm.chat_json.assert_not_called()
    staged, out = tmp_path / "in", tmp_path / "out"
    staged.mkdir()
    out.mkdir()
    export_replay_input(staged, source, plan.x_column, channel_names=["image_distance_m"], experiment_type="thin_lens")
    for path in staged.iterdir():
        shutil.copyfile(path, out / path.name)
    args = ("normalized_dataset.csv", plan, "3.0", "data_only_no_ledger")
    script = build_analysis_plan_compute_script(*args, versioned=True)
    (out / "compute_script.py").write_text(script, encoding="utf-8")
    sandbox = DockerSandbox()
    run = sandbox.run_python(script, staged, out, timeout_sec=60)
    assert run.success, run.stderr[-1000:]
    result = json.loads((out / "compute_result.json").read_text(encoding="utf-8"))
    assert result["primary_quantity"] == "focal_length"
    assert result["primary_value_raw"] == pytest.approx(fit_thin_lens(readings(noise=2)).focal_length/1000)
    assert result["u_c_status"] == "not_evaluated" and result["u_a_raw"] > 0
    ReportAgent.generate_typed_report(out)
    assert not audit_typed_report(out)
    check = sandbox.run_python(build_analysis_plan_audit_script(*args, versioned=True), staged, out, timeout_sec=60)
    assert check.success, check.stderr[-1000:]
    assert not json.loads(check.stdout.splitlines()[-1])["hard_failures"]
    assert verify_clean_room_replay(out, sandbox)["status"] == "passed"
