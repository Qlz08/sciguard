"""Independent mechanical check of the frozen synthetic case. No production imports."""
import json
import math
from pathlib import Path

import pytest


def test_lever_reference_satisfies_force_balance():
    case = json.loads(Path(__file__).with_name("lever.json").read_text(encoding="utf-8"))
    geom = case["geometry_mm"]
    area = math.pi * (geom["d"] / 2000) ** 2
    data = case["series"]
    for mass, up, down in zip(*data.values(), strict=True):
        assert up == down
        shift = (up - data["load_mm"][0]) / 1000
        assert shift == pytest.approx(mass * case["expected"]["slope_m_per_kg"])
        extension = shift * geom["b"] / (2 * geom["D"])
        strain = extension / (geom["L"] / 1000)
        assert area * case["expected"]["E_Pa"] * strain == pytest.approx(mass * case["g"])


def test_variant_ids_are_unique():
    case = json.loads(Path(__file__).with_name("lever.json").read_text(encoding="utf-8"))
    assert len(set(item["id"] for item in case["variants"])) == len(case["variants"]) == 7
