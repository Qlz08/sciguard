"""Errors-in-variables fits to raw position readings, in a single length unit."""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class ConjugateReading:
    """Independent object, lens and screen readings and their standard uncertainties."""
    object_position: float
    lens_position: float
    screen_position: float
    u_object: float
    u_lens: float
    u_screen: float

    def differences(self):
        u = self.lens_position - self.object_position
        v = self.screen_position - self.lens_position
        scales = self.u_object, self.u_lens, self.u_screen
        if not all(math.isfinite(x) and x > 0 for x in (u, v, *scales)):
            raise ValueError("Expected object < lens < screen and positive finite coordinate uncertainties")
        # Eliminating the unknown origin of each triplet gives Cov(u,v) = -Var(lens).
        o, lens, screen = (s*s for s in scales)
        return u, v, o + lens, lens + screen, -lens


@dataclass(frozen=True)
class ConjugateFit:
    focal_length: float
    standard_uncertainty: float
    adjusted_object_distances: tuple[float, ...]
    adjusted_image_distances: tuple[float, ...]
    chi_squared: float
    dof: int


def fit_thin_lens(readings: list[ConjugateReading]) -> ConjugateFit:
    """Fit positive real conjugates by generalized orthogonal distance regression.

    Each triplet is independent. Coordinate errors must be known, in the same unit.
    The standard uncertainty is local, conditional on the supplied covariance model.
    """
    if len(readings) < 3:
        raise ValueError("At least three conjugate triplets are required")
    rows = [row.differences() for row in readings]
    f = median(u*v/(u+v) for u, v, *_ in rows)
    if not math.isfinite(f) or f <= 0 or any(u <= f or v <= f for u, v, *_ in rows):
        raise ValueError("Observations outside the resolved real-image branch")
    positions = [u for u, *_ in rows]

    def cost(focus, distances):
        terms = []
        for x, (u, v, a, b, c) in zip(distances, rows, strict=True):
            du, dv = x-u, focus*x/(x-focus)-v
            # Stable conditional variance even when the shared lens term dominates.
            det = (a+c)*b - c*(b+c)
            if not math.isfinite(det) or det <= 0:
                raise ValueError("Coordinate covariance is numerically singular")
            terms.append(du*du/a + (dv - c*du/a)**2 * a/det)
        return math.fsum(terms)

    score = cost(f, positions)
    for _ in range(100):
        # Schur complement: profile one nuisance object distance out of each row.
        info, gradient, corrections = [], [], []
        for x, (u, v, a, b, c) in zip(positions, rows, strict=True):
            dx = -(f/(x-f))**2
            df = (x/(x-f))**2
            du, dv = x-u, f*x/(x-f)-v
            variance = (a+c)*dx*dx + (b+c) - c*(1+dx)**2
            info.append(df*df/variance)
            gradient.append(df*(dv-dx*du)/variance)
            corrections.append((du, dv, dx, df, a, b, c, variance))
        information = math.fsum(info)
        if not math.isfinite(information) or information <= 0:
            raise ValueError("Unresolved focal length")
        step = -math.fsum(gradient)/information
        shifts = [-((b-c*dx)*du + (a*dx-c)*(dv+df*step))/variance
                  for du, dv, dx, df, a, b, c, variance in corrections]
        if max(abs(step)/f, *(abs(d)/x for x, d in zip(positions, shifts))) < 1e-10:
            if any(min(u, v) <= f for u, v, *_ in rows):
                raise ValueError("Measurements straddle a focal singularity")
            return ConjugateFit(f, 1/math.sqrt(information), tuple(positions),
                                tuple(f*x/(x-f) for x in positions), score, len(rows)-1)
        scale = 1.0
        for _ in range(30):
            proposed = f + scale*step
            adjusted = [x + scale*d for x, d in zip(positions, shifts)]
            if 0 < proposed < min(adjusted):
                updated = cost(proposed, adjusted)
                if updated <= score + 1e-14 * max(1, score):
                    f, positions, score = proposed, adjusted, updated
                    break
            scale /= 2
        else:
            break
    raise ValueError("Conjugate fit failed to converge")


def conjugates(rows, *, verify=False):
    """Convert explicit mm coordinates/Type A standard errors to SI. Keep raw readings for refits."""
    readings = []
    for index, row in enumerate(rows, 1):
        try:
            reading = ConjugateReading(*(float(row[f"{prefix}_{role}_mm"]) / 1000
                                         for prefix in ("x", "ua") for role in ("object", "lens", "screen")))
            u, v, *_ = reading.differences()
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid thin lens coordinates or standard errors in row {index}") from exc
        for name, value in (("object_distance_m", u), ("image_distance_m", v)):
            if verify:
                if float(row[name]) != value:
                    raise ValueError(f"{name} does not match the raw coordinates")
            else:
                if name in row:
                    raise ValueError(f"Reserved derived column {name}")
                row[name] = repr(value)
        readings.append(reading)
    return readings
