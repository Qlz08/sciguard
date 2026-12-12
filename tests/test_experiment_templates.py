import pytest
from pydantic import ValidationError

from sciguard.experiments.template_registry import ExperimentTemplate, load_template


def test_template_resolves_only_registered_ids():
    assert load_template("../youngs_modulus_optical_lever") is None
    assert load_template("generic_physics") is None
    template = load_template("youngs_modulus_optical_lever")
    assert template.digest() == ExperimentTemplate.model_validate_json(template.model_dump_json()).digest()
    template.bind_units("kg", "mm", dict.fromkeys("LDbd", "mm"))
    with pytest.raises(ValueError, match="Missing unit for d"):
        template.bind_units("kg", "mm", dict.fromkeys("LDb", "mm"))
    with pytest.raises(ValueError):
        template.bind_units("s", "mm", dict.fromkeys("LDbd", "mm"))


@pytest.mark.parametrize("field,value", [
    ("operator", "unregistered"), ("version", "2"), ("sympy_expr", "1"),
    ("model", "piecewise_spline"), ("parameters", []), ("assumptions", []),
    ("output", {"symbol": "E", "si_unit": "m"}),
])
def test_invalid_operator_contract_rejected(field, value):
    raw = load_template("youngs_modulus_optical_lever").model_dump(mode="json")
    with pytest.raises(ValidationError):
        ExperimentTemplate.model_validate({**raw, field: value})
