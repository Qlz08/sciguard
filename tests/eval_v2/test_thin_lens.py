import csv
import math
from dataclasses import astuple

import pytest

from sciguard.metrology.raw_coordinates import ConjugateReading, fit_thin_lens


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


def test_coordinate_template_replay(tmp_path, evaluate_table):
    source = tmp_path / "positions.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x_object_mm", "x_lens_mm", "x_screen_mm", "ua_object_mm", "ua_lens_mm", "ua_screen_mm"])
        writer.writerows(astuple(row) for row in readings(noise=2))
    result = evaluate_table("thin_lens", source)
    assert result["primary_quantity"] == "focal_length"
    assert result["primary_value_raw"] == pytest.approx(fit_thin_lens(readings(noise=2)).focal_length/1000)
    assert result["u_c_status"] == "not_evaluated" and result["u_a_raw"] > 0
