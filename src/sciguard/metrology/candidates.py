"""Model eligibility and comparable, original-response prediction errors."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..kernel.schemas import SupportedFitModel
from .curvature import polynomial_press
from .metrology import temperature_scale


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    model: SupportedFitModel
    reason: Literal[
        "scored", "insufficient_data", "outside_domain", "missing_temperature_unit",
        "requires_grouped_cv", "requires_blocked_cv", "singular_fold", "shape_supported",
        "shape_absent", "smoothing_unscored", "descriptive_only",
    ]
    same_scale_loocv_rmse: float | None = Field(default=None, ge=0)


class CandidateLedger(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    version: Literal["1.0"] = "1.0"
    channel_name: str
    response_unit: str
    physical_model: Literal["thin_lens"] | None = None
    n: int = Field(ge=1)
    observations_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    validation: Literal["leave_one_out", "grouped_required", "blocked_required"]
    numerical_floor: float = Field(ge=0)
    candidates: tuple[Candidate, ...]

    @model_validator(mode="after")
    def check_coverage(self) -> Self:
        models = [c.model for c in self.candidates]
        if len(models) != len(set(models)) or set(models) != set(get_args(SupportedFitModel)):
            raise ValueError("Expected exactly one entry per supported model")
        for c in self.candidates:
            if (c.reason == "scored") != (c.same_scale_loocv_rmse is not None):
                raise ValueError("Inconsistent score status")
            if c.reason == "scored" and self.validation != "leave_one_out":
                raise ValueError("Cannot rank non-independent observations by row")
        return self

    def ranked(self) -> list[Candidate]:
        return sorted((c for c in self.candidates if c.reason == "scored"),
                      key=lambda c: (c.same_scale_loocv_rmse, c.model))


def preferred_shape(channel):
    if channel.get("is_oscillatory_candidate") or channel.get("oscillation_reference_channel"):
        return "damped_sinusoid"
    if channel.get("is_multi_peak_spectrum_candidate"):
        return "multi_peak_spectrum"
    if channel.get("is_unimodal_peak_candidate"):
        return "asymmetric_peak"
    return None


def build_ledger(channel, xs, ys, x_unit, *, time_series=False, physical_model=None, coordinate_data=None):
    if not xs or len(xs) != len(ys) or not all(map(math.isfinite, (*xs, *ys))):
        raise ValueError("Expected finite paired measurements")
    n = len(xs)
    distinct = len(set(xs))
    validation = "blocked_required" if time_series else "grouped_required" if distinct < n else "leave_one_out"
    shape = preferred_shape(channel)
    scale = temperature_scale(x_unit)

    def assess(model):
        def entry(reason, score=None):
            return Candidate(model=model, reason=reason, same_scale_loocv_rmse=score)

        if model == "summary_stats":
            return entry("descriptive_only")
        if model in {"damped_sinusoid", "asymmetric_peak", "multi_peak_spectrum"}:
            return entry("shape_supported" if shape == model else "shape_absent")
        if model == "piecewise_spline":
            return entry("smoothing_unscored" if distinct >= 3 else "insufficient_data")
        degree = {"polynomial_deg2": 2, "polynomial_deg3": 3}.get(model, 1)
        if distinct <= degree + 1:
            return entry("insufficient_data")
        log = model in {"exponential_arrhenius", "exponential_decay_growth", "power_law"}
        if log and min(ys) <= 0:
            return entry("outside_domain")
        predictor = xs
        if model == "power_law":
            if min(xs) <= 0:
                return entry("outside_domain")
            predictor = [math.log(x) for x in xs]
        if model == "exponential_arrhenius":
            if not scale:
                return entry("missing_temperature_unit")
            kelvin = [x + 273.15 if scale == "C" else x for x in xs]
            if min(kelvin) <= 0:
                return entry("outside_domain")
            predictor = [1 / t for t in kelvin]
        if validation != "leave_one_out":
            return entry("requires_blocked_cv" if time_series else "requires_grouped_cv")
        try:
            score, _ = polynomial_press(predictor, ys, degree, log_response=log)
        except (ArithmeticError, ValueError):
            score = None
        return entry("scored", score) if score is not None and math.isfinite(score) else entry("singular_fold")

    inputs = [x_unit, xs, ys]
    if coordinate_data is not None:
        inputs.append(coordinate_data)
    raw = json.dumps(inputs, allow_nan=False, separators=(",", ":"))
    return CandidateLedger(
        channel_name=channel["channel_name"], response_unit=channel.get("y_unit_literal", ""), physical_model=physical_model,
        observations_sha256=hashlib.sha256(raw.encode()).hexdigest(), n=n, validation=validation,
        numerical_floor=64 * math.ulp(max(map(abs, ys))),
        candidates=tuple(assess(model) for model in get_args(SupportedFitModel)),
    )
