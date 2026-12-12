import pytest

from sciguard.kernel.schemas import StaticPhysicalParameter
from sciguard.metrology.selection import SelectionBlocked


def table(tmp_path):
    source = tmp_path / "liquid.csv"
    source.write_text(
        "temperature_K,fraction_low (1),fraction_high (1)\n"
        "280,0,\n285,0.0035,\n290,0.007,\n295,0.0105,\n"
        "300,,0\n305,,0.004\n310,,0.008\n315,,0.012\n", encoding="utf-8",
    )
    return source


def test_glass_not_inferred_from_an_apparent_slope(tmp_path, evaluate_table):
    with pytest.raises(SelectionBlocked):
        evaluate_table("liquid_expansion", table(tmp_path))


def test_shared_glass_correction(tmp_path, evaluate_table):
    glass = StaticPhysicalParameter(value=0.000025, unit="1/K", u_b=0.000001)
    result = evaluate_table("liquid_expansion", table(tmp_path), beta_glass=glass)
    by_name = {row["symbol"]: row for row in result["indirect_results"]}
    assert by_name["beta_low"]["value_raw"] == pytest.approx(0.000725)
    assert by_name["beta_high"]["value_raw"] == pytest.approx(0.000825)
    assert by_name["beta_high"]["temperature_range_K"] == [300, 315]
    for row in by_name.values():
        assert row["u_c"] == pytest.approx(1e-6)
        assert row["shared_variance"] == pytest.approx(1e-12, abs=1e-20)
