import math

import pytest
from pydantic import ValidationError

from sciguard.metrology.candidates import CandidateLedger, build_ledger


def ledger(xs, ys, unit="", **options):
    return build_ledger({"channel_name": "A", "y_unit_literal": "mV"}, xs, ys, unit, **options)


def test_power_and_exponential_predictions_are_back_transformed():
    xs = [1, 2, 3, 4, 5, 6]
    a = ledger(xs, [2**x for x in xs], "K")
    assert len(a.candidates) == 11 and len(a.ranked()) == 6
    assert a.ranked()[0].model == "exponential_decay_growth"
    assert a.ranked()[0].same_scale_loocv_rmse < 1e-10
    b = ledger(xs, [x**1.5 for x in xs])
    assert b.ranked()[0].model == "power_law"
    assert b.observations_sha256 != a.observations_sha256
    assert CandidateLedger.model_validate_json(b.model_dump_json()) == b


def test_arrhenius_same_scale_and_no_positive_subset():
    xs = [10, 20, 30, 40, 50]
    ys = [math.exp(3500 / (x + 273.15)) for x in xs]
    assert ledger(xs, ys, "C").ranked()[0].model == "exponential_arrhenius"
    ys[-1] = 0
    result = ledger(xs, ys, "C")
    assert result.n == 5
    assert sum(c.reason == "outside_domain" for c in result.candidates) == 3


@pytest.mark.parametrize("time", [True, False])
def test_no_false_precision_for_dependent_rows(time):
    a = ledger([1, 2, 3, 4, 5 if time else 4], [1, 2, 3, 4, 5], time_series=time)
    assert not a.ranked()
    assert a.validation == ("blocked_required" if time else "grouped_required")


def test_inconsistent_ledger_rejected():
    a = ledger([1, 2, 3], [1, 2, 3]).model_dump(mode="json")
    a["candidates"][0]["same_scale_loocv_rmse"] = None
    with pytest.raises(ValidationError):
        CandidateLedger.model_validate(a)
    a["candidates"].pop(0)
    with pytest.raises(ValidationError):
        CandidateLedger.model_validate(a)
