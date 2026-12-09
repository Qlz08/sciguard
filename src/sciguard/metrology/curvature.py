"""Small polynomial diagnostics shared by the host probe and Docker runtime."""

import math
from itertools import pairwise


def input_referred_loocv_fields(xs, ys, input_unit):
    """Invert every deleted OLS fit in input units, using centered sufficient statistics."""
    failure = {"input_referred_loocv_rmse": None, "input_unit": input_unit}
    n = len(xs)
    if n < 3 or len(set(xs)) < 2:
        return {**failure, "input_referred_loocv_warning": "Insufficient distinct input data for leave-one-out fits."}
    x_min, y_min = min(xs), min(ys)
    x_span, y_span = max(xs) - x_min, max(ys) - y_min
    resolution = 8 * math.ulp(max(map(abs, ys)))
    if y_span <= resolution or not math.isfinite(x_span) or not math.isfinite(y_span):
        return {**failure, "input_referred_loocv_warning": "Response is constant or unresolved at numerical precision."}
    x = [(v - x_min) / x_span for v in xs]
    y = [(v - y_min) / y_span for v in ys]
    x_mean, y_mean = math.fsum(x) / n, math.fsum(y) / n
    dx, dy = [v - x_mean for v in x], [v - y_mean for v in y]
    xx, xy = math.fsum(v * v for v in dx), math.fsum(a * b for a, b in zip(dx, dy))
    correction = n / (n - 1)
    errors = []
    for a, b in zip(dx, dy):
        variance = xx - correction * a * a
        if variance <= 1e-13 * xx:
            return {**failure, "input_referred_loocv_warning": "A leave-one-out fit has unresolved input variance."}
        slope = (xy - correction * a * b) / variance
        if abs(slope) <= resolution / y_span:
            return {**failure, "input_referred_loocv_warning": "A leave-one-out slope is too close to zero to invert."}
        errors.append(correction * (b / slope - a) * x_span)
    rmse = math.hypot(*errors) / math.sqrt(n)
    if not math.isfinite(rmse):
        return {**failure, "input_referred_loocv_warning": "Inverted leave-one-out errors exceed numerical range."}
    return {"input_referred_loocv_rmse": rmse, "input_unit": input_unit}


def polynomial_press(xs, ys, degree, *, log_response=False):
    """Return original-response PRESS RMSE and residuals in the fitted space."""
    n = len(xs)
    origin = min(xs, default=0)
    span = max(xs, default=0) - origin
    if n <= degree + 1 or not span or not math.isfinite(span):
        return None, []
    scaled = [(x - origin) / span for x in xs]
    center = math.fsum(scaled) / n
    x = [v - center for v in scaled]
    basis = [[1 / math.sqrt(n)] * n]
    for power in range(1, degree + 1):
        column = [v ** power for v in x]
        for q in basis:
            projection = math.fsum(a * b for a, b in zip(column, q))
            column = [v - projection * b for v, b in zip(column, q)]
        norm = math.sqrt(math.fsum(v * v for v in column))
        if norm <= 1e-13:
            return None, []
        basis.append([v / norm for v in column])
    observed = [math.log(v) for v in ys] if log_response else ys
    y_origin = observed[0]
    y = [v - y_origin for v in observed]
    for q in basis:
        projection = math.fsum(a * b for a, b in zip(y, q))
        y = [v - projection * b for v, b in zip(y, q)]
    complements = [1 - math.fsum(v * v for v in row) for row in zip(*basis)]
    if min(complements) <= 1e-12:
        return None, y
    deleted = [e / c for e, c in zip(y, complements)]
    if log_response:
        try:
            deleted = [v - math.exp(z - e) for v, z, e in zip(ys, observed, deleted)]
        except OverflowError:
            return None, y
    rmse = math.hypot(*deleted) / math.sqrt(n)
    return (rmse if math.isfinite(rmse) else None), y


def curvature_features(xs, ys, linear_r2):
    linear, residuals = polynomial_press(xs, ys, 1)
    quadratic, _ = polynomial_press(xs, ys, 2)
    floor = 64 * math.ulp(max(map(abs, ys), default=0.0))
    gain = (linear - quadratic) / linear if linear is not None and linear > floor and quadratic is not None else None
    runs, u_shape, unique_n = residual_sign_pattern(xs, residuals, floor)
    detected = unique_n >= 7 and gain is not None and gain > 0.30 and (u_shape or runs == 3)
    evidence = (
        f"Quadratic LOOCV RMSE improves by {gain:.1%}; linear residuals have {runs} sign runs"
        if detected else f"No joint LOOCV and curvature signal; linear residuals have {runs} sign runs"
    )
    return {
        "linear_loocv_rmse": linear,
        "quadratic_loocv_rmse": quadratic,
        "quadratic_loocv_gain_ratio": gain,
        "systematic_curvature_detected": detected,
        "curvature_evidence": evidence,
        "curvature_warning": f"High linear R² ({linear_r2:.6f}) masks systematic curvature. {evidence}."
        if detected and linear_r2 is not None and linear_r2 > 0.999 else None,
    }


def residual_sign_pattern(xs, residuals, floor):
    by_x = {}
    for x, e in zip(xs, residuals):
        by_x.setdefault(x, []).append(e)
    means = [math.fsum(by_x[x]) / len(by_x[x]) for x in sorted(by_x)]
    signs = [e > 0 for e in means if abs(e) > floor]
    runs = 1 + sum(a != b for a, b in pairwise(signs)) if signs else 0
    thirds = len(means) // 3
    u_shape = False
    if thirds:
        first, middle, last = (math.fsum(group) for group in (means[:thirds], means[thirds:-thirds], means[-thirds:]))
        u_shape = first * middle < 0 and last * middle < 0
    return runs, u_shape, len(means)


def response_r2(observed, predicted):
    mean = math.fsum(observed) / len(observed)
    total = math.hypot(*(v - mean for v in observed))
    error = math.hypot(*(v - p for v, p in zip(observed, predicted)))
    return 1 - (error / total) ** 2 if total else (1.0 if not error else None)


def arrhenius_comparison(xs, ys, *, celsius):
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys)]
    offset = 273.15 if celsius else 0
    pairs = [(x, y) for x, y in pairs if x + offset > 0 and y > 0]
    if len(pairs) < 3:
        return {}
    x, y = zip(*pairs)
    inverse = [1 / (v + offset) for v in x]
    logs = [math.log(v) for v in y]
    constant, residuals = polynomial_press(inverse, y, 1, log_response=True)
    quadratic, quadratic_residuals = polynomial_press(inverse, y, 2, log_response=True)
    linear, linear_residuals = polynomial_press(x, y, 1)
    runs, shape, unique_n = residual_sign_pattern(x, residuals, 64 * math.ulp(max(map(abs, logs))))
    floor = 64 * math.ulp(max(y))
    gain = 1 - quadratic / constant if quadratic is not None and constant is not None and constant > floor else None
    detected = unique_n >= 7 and gain is not None and gain >= 0.30 and (shape or runs == 3)

    def metrics(error, fitted_residuals, log):
        observed = logs if log else y
        fitted = [v - e for v, e in zip(observed, fitted_residuals)]
        try:
            raw_fitted = [math.exp(v) for v in fitted] if log else fitted
        except OverflowError:
            raw_fitted = []
        return {
            "fit_space_r2": response_r2(observed, fitted) if fitted else None,
            "raw_scale_r2": response_r2(y, raw_fitted) if raw_fitted else None,
            "same_scale_loocv_rmse": error,
        }

    return {
        "comparison_metric": "same_scale_loocv_rmse",
        "comparison_n": len(x),
        "model_comparison": {
            "linear": metrics(linear, linear_residuals, False),
            "constant_b": metrics(constant, residuals, True),
            "quadratic_inv_t": metrics(quadratic, quadratic_residuals, True),
        },
        "constant_b_same_scale_loocv_rmse": constant,
        "quadratic_inv_t_same_scale_loocv_rmse": quadratic,
        "inv_t_quadratic_loocv_gain_ratio": gain,
        "inv_t_curvature": {"detected": detected, "log_residual_sign_runs": runs, "systematic_shape": shape},
        "model_approximation_status": "first_order_constant_b_approximation" if detected else None,
        "model_approximation_warning": (
            "Constant B is a first-order approximation across the observed temperature range. "
            "Log-residual curvature and original-response LOOCV favor a quadratic term in inverse temperature."
            if detected else None
        ),
    }
