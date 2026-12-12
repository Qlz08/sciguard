import math

import pytest

from sciguard.kernel.schemas import StaticPhysicalParameter
from sciguard.metrology.analysis_plan_runtime import propagate_decay_error, viscous_decay_input
from sciguard.metrology.selection import SelectionBlocked


def trace(tmp_path):
    path = tmp_path / "angle.csv"
    rows = ["time_s,angle (rad)"]
    for i in range(601):
        t = i/40
        theta = 0.08*math.exp(-0.12*t)*math.cos(3.13*t) + 0.0001*math.sin(11.2*t)
        rows.append(f"{t},{theta}")
    path.write_text("\n".join(rows), encoding="utf-8")
    return path


def test_length_required(tmp_path, evaluate_table):
    with pytest.raises(SelectionBlocked):
        evaluate_table("damped_pendulum_g", trace(tmp_path))


def test_decay_covariance_preserves_sign_and_scales_both_axes():
    fit = {"parameter_order": ["gamma", "omega"], "params": {"gamma": 0.001},
           "param_stderr": {"gamma": 0.0001}, "covariance": [[1e-8, -1e-8], [-1e-8, 4e-8]]}
    decay = viscous_decay_input(fit, 0.001, 0.2)
    assert decay["value"] == 1 and decay["cov_omega_gamma"] == pytest.approx(-0.01)
    assert propagate_decay_error(0.4, {"omega": 2, "gamma": 1}, decay) == pytest.approx(math.sqrt(0.13))
    with pytest.raises(ValueError, match="covariance"):
        viscous_decay_input(fit, 0.001, 0.01)


def test_damping_correction_and_covariance(tmp_path, evaluate_table):
    length = StaticPhysicalParameter(value=1000, unit="mm", u_b=1)
    result = evaluate_table("damped_pendulum_g", trace(tmp_path), L=length)
    g, = result["indirect_results"]
    assert result["u_c_status"] == "not_evaluated"
    assert g["value_raw"] == pytest.approx(3.13**2 + 0.12**2, abs=0.001)
    fit = result["channel_results"][0]["primary_fit"]
    w, rate = (fit["params"][key] for key in ("omega", "gamma"))
    cov = fit["covariance"]
    expected = 4*(w*w*cov[3][3] + rate*rate*cov[2][2] + 2*w*rate*cov[3][2])
    assert g["u_a"]**2 == pytest.approx(expected, rel=1e-10, abs=1e-20)
    assert g["u_c"] == pytest.approx(math.hypot(g["u_a"], g["value_raw"]*0.001))
