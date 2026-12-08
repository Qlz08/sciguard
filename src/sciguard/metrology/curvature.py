"""Small polynomial diagnostics shared by the host probe and Docker runtime."""

import math
from itertools import pairwise


def polynomial_press(xs, ys, degree):
    """Return PRESS RMSE and in-sample residuals using an orthogonal polynomial basis."""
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
    y_origin = ys[0]
    y = [v - y_origin for v in ys]
    for q in basis:
        projection = math.fsum(a * b for a, b in zip(y, q))
        y = [v - projection * b for v, b in zip(y, q)]
    complements = [1 - math.fsum(v * v for v in row) for row in zip(*basis)]
    if min(complements) <= 1e-12:
        return None, y
    return math.hypot(*(e / c for e, c in zip(y, complements))) / math.sqrt(n), y


def curvature_features(xs, ys, linear_r2):
    linear, residuals = polynomial_press(xs, ys, 1)
    quadratic, _ = polynomial_press(xs, ys, 2)
    floor = 64 * math.ulp(max(map(abs, ys), default=0.0))
    gain = (linear - quadratic) / linear if linear is not None and linear > floor and quadratic is not None else None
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
    detected = len(means) >= 7 and gain is not None and gain > 0.30 and (u_shape or runs == 3)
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
