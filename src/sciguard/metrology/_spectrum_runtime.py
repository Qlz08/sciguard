"""Source embedded in the sandbox compute and independent audit scripts."""

SPECTRUM_RUNTIME = r"""
def _lorentzian(x, height, center, width):
    return height / (1 + (2 * (x - center) / width) ** 2)


def _lorentzian_sum(x, intercept, slope, *components):
    values = intercept + slope * x
    for i in range(0, len(components), 3):
        values = values + _lorentzian(x, *components[i:i + 3])
    return values


def _lorentzian_jacobian(x, intercept, slope, *components):
    columns = [np.ones_like(x), x]
    for i in range(0, len(components), 3):
        height, center, width = components[i:i + 3]
        q = 2 * (x - center) / width
        denom = 1 + q ** 2
        columns.extend((1 / denom, 4 * height * q / (width * denom ** 2),
                        2 * height * q ** 2 / (width * denom ** 2)))
    return np.column_stack(columns)


def _spectrum_peak_seeds(knots, levels):
    smooth = ndimage.median_filter(levels, size=3, mode="nearest")
    edge = max(3, len(knots) // 10)
    left, right = np.quantile(smooth[:edge], 0.2), np.quantile(smooth[-edge:], 0.2)
    slope = (right - left) / (np.median(knots[-edge:]) - np.median(knots[:edge]))
    baseline = (left - slope * np.median(knots[:edge]), slope)
    detrended = ndimage.uniform_filter1d(smooth, size=3, mode="nearest") - np.polyval(baseline[::-1], knots)
    intensity_scale = float(np.max(detrended) - np.quantile(detrended, 0.1))
    noise = float(np.median(np.abs(levels - smooth)))
    indices, props = signal.find_peaks(
        detrended, prominence=max(0.065 * intensity_scale, 5 * noise), width=(2, None),
    )
    resolution = float(np.median(np.diff(knots)))
    seeds = []
    for i in np.argsort(-props["prominences"], kind="stable"):
        idx = indices[i]
        center = knots[idx]
        left_ip, right_ip = np.interp([props["left_ips"][i], props["right_ips"][i]],
                                      np.arange(len(knots)), knots)
        width = right_ip - left_ip
        if width > 0.20 or any(abs(center - s[1]) < max(0.022, 0.7 * width) for s in seeds):
            continue
        seeds.append((max(float(detrended[idx]), float(props["prominences"][i])), center, max(width, resolution)))
        if len(seeds) == 6:
            break
    return baseline, sorted(seeds, key=lambda peak: peak[1]), smooth, intensity_scale, noise, resolution


def _spectrum_components(t, values, sigma, baseline, seeds, resolution):
    lower, upper = [], []
    for i, (_, center, width) in enumerate(seeds):
        left = (seeds[i - 1][1] + center) / 2 if i else 0.0
        right = (seeds[i + 1][1] + center) / 2 if i + 1 < len(seeds) else 1.0
        radius = max(2 * resolution, width)
        lower.extend((0.0, max(left, center - radius), min(resolution, width / 2)))
        upper.extend((np.inf, min(right, center + radius), min(0.40, max(3 * width, 4 * resolution))))
    try:
        fitted, covariance = optimize.curve_fit(
            _lorentzian_sum, t, values, p0=(*baseline, *(v for seed in seeds for v in seed)),
            bounds=([-np.inf] * 2 + lower, [np.inf] * 2 + upper), sigma=sigma,
            jac=_lorentzian_jacobian, max_nfev=250,
        )
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        # Fit bounded local windows independently against the initial baseline.
        components = []
        detrended = values - np.polyval(baseline[::-1], t)
        for i, seed in enumerate(seeds):
            _, center, width = seed
            first = (seeds[i - 1][1] + center) / 2 if i else 0.0
            last = (seeds[i + 1][1] + center) / 2 if i + 1 < len(seeds) else 1.0
            mask = (t >= max(first, center - 3 * width)) & (t <= min(last, center + 3 * width))
            if len(np.unique(t[mask])) < 5:
                continue
            try:
                local, cov = optimize.curve_fit(
                    _lorentzian, t[mask], detrended[mask], p0=seed, sigma=sigma[mask],
                    bounds=(lower[3 * i:3 * i + 3], upper[3 * i:3 * i + 3]), max_nfev=150,
                )
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                continue
            components.append((local, np.diag(cov)))
        return baseline, components, "local_windows"
    components = zip(fitted[2:].reshape(-1, 3), np.diag(covariance)[2:].reshape(-1, 3))
    return fitted[:2], list(components), "joint"


def _fit_multi_peak_spectrum(x, y, x_unit, y_unit):
    model = "multi_peak_spectrum"
    knots, groups = np.unique(x, return_inverse=True)
    if len(knots) < 15:
        return {"model": model, "status": "insufficient_data", "valid_n": len(x)}
    origin, span = float(knots[0]), float(knots[-1] - knots[0])
    # Sort the observed samples for fitting, while preserving input row order for residual IDs.
    order = np.argsort(x, kind="stable")
    t = (x[order] - origin) / span
    knots = (knots - origin) / span
    y_origin, y_scale = float(np.median(y)), float(np.max(np.abs(y - np.median(y))))
    if not np.isfinite(span) or not y_scale or not np.isfinite(y_scale):
        return {"model": model, "status": "invalid_spectrum_scale", "valid_n": len(x)}
    normalized = (y - y_origin) / y_scale
    levels = np.bincount(groups, weights=normalized) / np.bincount(groups)
    baseline, seeds, smooth, dynamic, noise, resolution = _spectrum_peak_seeds(knots, levels)
    if len(seeds) < 2:
        return {"model": model, "status": "fewer_than_two_significant_peaks", "valid_n": len(x)}
    values = normalized[order]
    # Downweight gross isolated spikes during fitting. Their original values remain in diagnostics.
    sigma = np.where(np.abs(values - smooth[groups[order]]) > max(8 * noise, 0.30 * dynamic), 20.0, 1.0)
    baseline, components, method = _spectrum_components(t, values, sigma, baseline, seeds, resolution)
    if len(components) < 2:
        return {"model": model, "status": "peak_fits_did_not_converge", "valid_n": len(x)}

    position_unit, unit_warnings = derive_parameter_unit(model, x_unit, y_unit)
    height_unit = y_unit or "dimensionless"
    area_unit = "*".join(_group_unit(unit) for unit in (y_unit, x_unit) if unit) or "dimensionless"
    peaks = []
    for (height, center, width), (_, center_var, width_var) in components:
        height, position, width = float(y_scale * height), float(origin + span * center), float(span * width)
        peaks.append({
            "peak_position": position, "peak_position_unit": position_unit,
            "peak_position_stderr": math.sqrt(center_var) * span if 0 <= center_var < math.inf else None,
            "peak_height": height, "peak_height_unit": height_unit,
            "fwhm": width, "fwhm_unit": position_unit,
            "fwhm_stderr": math.sqrt(width_var) * span if 0 <= width_var < math.inf else None,
            "peak_area": math.pi * height * width / 2, "peak_area_unit": area_unit,
        })
    peaks.sort(key=lambda peak: -peak["peak_height"])
    dominant = peaks[0]
    primary = dominant["peak_position"]
    u_a = dominant["peak_position_stderr"]
    basis = "Dominant peak center standard error from fit covariance"
    if u_a is None or u_a <= 10 * math.ulp(primary):
        peak_index = np.searchsorted(knots, (primary - origin) / span)
        bins = np.diff(knots[max(0, peak_index - 3):peak_index + 4])
        u_a = float(np.median(bins) if len(bins) else resolution) * span / math.sqrt(12)
        basis = "Local grid spacing / sqrt(12), used for unresolved covariance"
    fmt = format_value_with_uncertainty(primary, u_a)
    intercept, slope = float(y_origin + y_scale * baseline[0]), float(y_scale * baseline[1] / span)
    predicted = _lorentzian_sum(x - origin, intercept, slope, *(
        v for p in peaks for v in (p["peak_height"], p["peak_position"] - origin, p["fwhm"])
    ))
    r2, res_std = _r2_and_res_std(y, predicted, 2 + 3 * len(peaks))
    return {
        "model": model, "status": "ok", "valid_n": len(x), "r2": r2,
        "fit_method": method, "peaks": peaks, "peak_area_basis": "Full baseline-subtracted Lorentzian component",
        "dominant_peak_position": primary, "primary_param": primary, "primary_value_raw": primary,
        "dominant_peak_fwhm": dominant["fwhm"], "fwhm_unit": dominant["fwhm_unit"],
        "dominant_peak_height": dominant["peak_height"], "dominant_peak_area": dominant["peak_area"],
        "primary_unit": position_unit, "u_c_unit": position_unit,
        "primary_param_formatted": fmt["value_formatted"], "u_a_value": u_a,
        "u_a_formatted": fmt["uncertainty_formatted"], "u_a_sig_figs": fmt["sig_figs"],
        "u_a_unit": position_unit, "u_a_basis": basis, "unit_warnings": unit_warnings,
        "params": {"baseline_x_origin": origin, "baseline_intercept": intercept, "baseline_slope": slope},
        "rmse": float(np.sqrt(np.mean((y - predicted) ** 2))),
        "residual_std": res_std, "residual_std_unit": height_unit,
    }


def _evaluate_multi_peak_spectrum(fit, x):
    baseline = fit["params"]
    origin = baseline["baseline_x_origin"]
    return _lorentzian_sum(x - origin, baseline["baseline_intercept"], baseline["baseline_slope"], *(
        v for p in fit["peaks"] for v in (p["peak_height"], p["peak_position"] - origin, p["fwhm"])
    ))
"""
