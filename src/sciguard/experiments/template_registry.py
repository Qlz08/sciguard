"""Versioned package resources with allowlisted physical signatures."""
from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..kernel.schemas import ExperimentFitModel
from ..metrology.metrology import convert_unit_scale


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class QuantityRole(Contract):
    symbol: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
    si_unit: str = Field(min_length=1)


class SeriesRole(Contract):
    input_unit: str = Field(min_length=1)
    response_unit: str = Field(min_length=1)
    paired: bool


class ExperimentTemplate(Contract):
    version: Literal["1.0"]
    experiment_type: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    operator: str
    model: ExperimentFitModel
    series: SeriesRole
    parameters: tuple[QuantityRole, ...]
    output: QuantityRole
    assumptions: tuple[str, ...]

    @model_validator(mode="after")
    def validate_operator(self) -> Self:
        roles = {p.symbol: p.si_unit for p in self.parameters}
        if len(roles) != len(self.parameters) or self.output.symbol in roles:
            raise ValueError("Duplicate quantity role")
        if not self.assumptions or not all(self.assumptions) or len(set(self.assumptions)) != len(self.assumptions):
            raise ValueError("Invalid assumptions")
        signature = (self.model, self.series.input_unit, self.series.response_unit, self.series.paired,
                     roles, self.output.symbol, self.output.si_unit)
        if signature != OPERATOR_SIGNATURES.get(self.operator):
            raise ValueError("Unknown operator or inconsistent physical signature")
        return self

    def digest(self) -> str:
        raw = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()

    def bind_units(self, input_unit, response_unit, parameters):
        for name, raw, target in [
            ("x", input_unit, self.series.input_unit),
            ("y", response_unit, self.series.response_unit),
            *((p.symbol, parameters.get(p.symbol), p.si_unit) for p in self.parameters),
        ]:
            if not raw:
                raise ValueError(f"Missing unit for {name}")
            convert_unit_scale(1.0, raw, target)


OPERATOR_SIGNATURES = {
    "apparent_volume": ("linear", "K", "1", False, {"beta_glass": "1/K"}, "beta", "1/K"),
    "viscous_pendulum": ("damped_sinusoid", "s", "rad", False, {"L": "m"}, "g", "m/s^2"),
    "real_conjugates": ("thin_lens", "m", "m", False, {}, "f", "m"),
    "optical_lever_tension": ("linear", "kg", "m", True, dict.fromkeys(("L", "D", "b", "d"), "m"), "E", "Pa"),
}
TEMPLATES = {key: key + ".json" for key in (
    "youngs_modulus_optical_lever", "thin_lens", "damped_pendulum_g", "liquid_expansion",
)}


def load_template(experiment_type: str) -> ExperimentTemplate | None:
    resource = TEMPLATES.get(experiment_type)
    if resource is None:
        return None
    raw = files("sciguard.experiments").joinpath("templates", resource).read_text(encoding="utf-8")
    template = ExperimentTemplate.model_validate_json(raw)
    if template.experiment_type != experiment_type:
        raise ValueError("Template identity mismatch")
    return template
