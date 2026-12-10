"""Map compute artifacts and independently probed files to V1 report facts."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from hashlib import sha256
from pathlib import Path
from typing import Literal

from ..review.io import read_public_file, unlinked_path
from .schemas import (
    ChannelMetricFact,
    ContractViolation,
    MethodDeviationFact,
    MetricValue,
    ObservationItem,
    PlotArtifactFact,
    QuantityFact,
    TypedFactBundle,
    finite_number,
)

RESULT = "compute_result.json"
REPORT = "report_draft.md"
PLOT_SPECS = (
    ("raw", "residual_plot", "fit_residuals.png", "Raw Fit Residuals", "plot:raw_residuals"),
    ("standardized", "standardized_residual_plot", "standardized_residuals.png",
     "Standardized Residuals", "plot:standardized_residuals"),
)
PLOT_FILES = tuple(spec[2] for spec in PLOT_SPECS)
PlotProbe = Callable[[str], tuple[str | None, bool]]


def _object(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _records(value: object):
    if isinstance(value, list):
        yield from ((index, item) for index, item in enumerate(value) if isinstance(item, dict))


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _key(record: dict, *keys: str) -> str:
    return next((key for key in keys if key in record), keys[0])


def _path(base: str, key: str) -> str:
    return f"{base}.{key}" if base else key


def _quantity(
    record: dict, path: str, entity_id: str, label: str, role: Literal["primary_fit", "derived_quantity"],
    violations: list[ContractViolation], *, propagated: bool = False,
) -> QuantityFact:
    value_key = _key(record, *(
        ("primary_value_raw", "primary_value", "primary_value_rounded") if role == "primary_fit"
        else ("target_value_raw", "target_value") if propagated else ("value_raw", "value")
    ))
    uc_key = _key(record, "target_u_c_raw") if propagated else _key(record, "u_c", "u_c_raw")
    uc_path = _path(path, uc_key)
    raw = record.get(uc_key)
    uc = finite_number(raw)
    status = record.get("u_c_status", "legacy_unspecified")
    if "u_c_status" in record and status not in ("evaluated", "not_evaluated"):
        violations.append(ContractViolation("INVALID_UNCERTAINTY_STATE", entity_id, _path(path, "u_c_status"),
                                            "evaluated or not_evaluated", repr(status), "computation"))
        status = "legacy_unspecified"
    if status == "evaluated" and uc is None:
        violations.append(ContractViolation("EVALUATED_VALUE_MISSING", entity_id, uc_path,
                                            "finite real number", repr(raw), "computation"))
    if status == "not_evaluated" and raw is not None:
        violations.append(ContractViolation("UNEVALUATED_VALUE_PRESENT", entity_id, uc_path,
                                            "null", repr(raw), "computation"))
    return QuantityFact(
        entity_id, role, label, finite_number(record.get(value_key)),
        _text(record.get("primary_unit" if role == "primary_fit" else "target_unit" if propagated else "unit")),
        _path(path, value_key), finite_number(record.get(_key(record, "u_a", "u_a_raw"))),
        finite_number(record.get("u_b")), _text(record.get("u_b_status")) or None, uc, status, uc_path,
    )


def _quantities(result: dict, violations: list[ContractViolation]):
    if result and any(key in result for key in ("primary_quantity", "primary_value_raw", "primary_value",
                                                "primary_value_rounded", "u_c_status")):
        name = _text(result.get("primary_quantity")) or "result"
        symbol = _text(_object(result.get("derived_primary")).get("symbol"))
        key = "period_T" if name in ("period", "period_T") else name
        label = "Period T" if key == "period_T" else symbol or name
        yield _quantity(result, "", f"primary:{key}", label, "primary_fit", violations)
    for collection in ("derived_quantities", "indirect_results", "indirect_formula_results"):
        value = result.get(collection)
        entries = ((str(key), item, f"{collection}.{key}") for key, item in value.items()
                   if isinstance(item, dict)) if isinstance(value, dict) else (
                       ("", item, f"{collection}[{index}]") for index, item in _records(value)
                   )
        propagated = collection == "indirect_formula_results"
        for key, record, path in entries:
            symbol = _text(record.get("target_symbol" if propagated else "symbol")) or key
            if symbol:
                yield _quantity(record, path, f"derived:{symbol}", symbol, "derived_quantity", violations,
                                propagated=propagated)


def _plots(result: dict, probe: PlotProbe, violations: list[ContractViolation]):
    for kind, key, canonical, label, entity_id in PLOT_SPECS:
        declaration = _object(result.get(key))
        if key not in result and not (kind == "raw" and (
            result.get("plot_file") == canonical or canonical in (result.get("plot_files") or [])
        )):
            continue
        field = _key(declaration, "filename", "file")
        path = f"{key}.{field}" if key in result else (
            "plot_file" if result.get("plot_file") == canonical else f"plot_files[{result['plot_files'].index(canonical)}]"
        )
        filename = _text(declaration.get(field)) if key in result else canonical
        declared_kind = declaration.get("kind", kind)
        digest, nonempty = probe(filename) if filename in PLOT_FILES else (None, False)
        if filename != canonical or declared_kind != kind:
            mismatch = filename != canonical
            violations.append(ContractViolation("INVALID_PLOT_DECLARATION", entity_id, path if mismatch else f"{key}.kind",
                                                canonical if mismatch else kind, filename if mismatch else repr(declared_kind),
                                                "computation"))
        elif not nonempty:
            rule = "REQUIRED_PLOT_MISSING" if digest is None else "REQUIRED_PLOT_EMPTY"
            violations.append(ContractViolation(rule, entity_id, path, canonical,
                                                "missing" if digest is None else "empty file", "computation"))
        yield PlotArtifactFact(entity_id, kind, filename, label, digest is not None, nonempty, digest, path)


def _channel_metric(source: dict, path: str, key: str, label: str, unit: str):
    if (value := finite_number(source.get(key))) is not None:
        yield MetricValue(label, value, unit, f"{path}.{key}")


def _channel_facts(result: dict, channels: list[tuple[int, dict]]):
    captions = {}
    for _, record in _records(result.get("plot_annotations")):
        key = _text(record.get("entity_key")) or _text(record.get("channel_name"))
        captions[key] = _text(record.get("caption")) or _text(record.get("title"))
    for index, channel in channels:
        name = _text(channel.get("channel_name"))
        if not name:
            continue
        # Current compute outputs have only the source column name. Durable keys are needed across renames.
        key = _text(channel.get("entity_key")) or name
        path = f"channel_results[{index}]"
        fit = _object(channel.get("primary_fit"))
        x_unit = _text(result.get("x_unit_literal"))
        metrics = []
        for field, label, unit in (
            ("dominant_peak_position", "Peak position", x_unit),
            ("dominant_peak_fwhm", "FWHM", _text(channel.get("fwhm_unit") or fit.get("fwhm_unit")) or x_unit),
        ):
            source, prefix = (channel, path) if field in channel else (fit, f"{path}.primary_fit")
            metrics.extend(_channel_metric(source, prefix, field, label, unit))
        errors, prefix = ((channel, path) if "local_error_summary" in channel else (fit, f"{path}.primary_fit"))
        errors = _object(errors.get("local_error_summary"))
        for field, label, unit in (
            ("max_abs_error", "Worst local absolute error", _text(errors.get("unit"))),
            ("max_rel_error_pct", "Worst local relative error", "%"),
            ("worst_point_x", "Worst local error location", x_unit),
        ):
            metrics.extend(_channel_metric(errors, f"{prefix}.local_error_summary", field, label, unit))
        caption = _text(channel.get("figure_caption")) or captions.get(key) or captions.get(name) or ""
        smoothing = _text(channel.get("smoothing_method") or fit.get("smoothing_method"))
        yield ChannelMetricFact(f"channel:{key}", name, tuple(metrics), caption, smoothing)


def _deviations(result: dict, channels: list[tuple[int, dict]], violations: list[ContractViolation]):
    by_name = {_text(record.get("channel_name")): record for _, record in channels}
    sources = [("clause_deviation", result), *(
        (f"channel_results[{index}].clause_deviation", channel) for index, channel in channels
    )]
    seen: dict[str, tuple[str, str, str]] = {}
    for path, owner in sources:
        for index, record in _records(owner.get("clause_deviation")):
            name = _text(record.get("channel_name") or owner.get("channel_name"))
            channel = by_name.get(name, {})
            key = _text(channel.get("entity_key")) or name
            clause, prescribed, actual, rationale = (
                _text(record.get(field)) for field in ("clause_id", "prescribed_method", "actual_method", "rationale")
            )
            method = _text(channel.get("outlier_method") or result.get("outlier_method"))
            entity = f"method:{key}:{clause}" if key else f"method:{clause}"
            field = f"{path}[{index}]"
            if not all((clause, prescribed, actual, rationale)):
                violations.append(ContractViolation("INCOMPLETE_METHOD_DEVIATION", entity, field,
                                                    "clause, prescribed method, actual method and rationale",
                                                    repr(record), "computation"))
            if method and actual != method:
                violations.append(ContractViolation("METHOD_DEVIATION_MISMATCH", entity, f"{field}.actual_method",
                                                    method, actual, "computation"))
            data = (prescribed, actual, rationale)
            if entity in seen:
                if seen[entity] != data:
                    violations.append(ContractViolation("METHOD_DEVIATION_MISMATCH", entity, field,
                                                        repr(seen[entity]), repr(data), "computation"))
                continue
            seen[entity] = data
            yield MethodDeviationFact(entity, clause, prescribed, actual, rationale, field)


def map_typed_facts(result: dict, probe: PlotProbe) -> TypedFactBundle:
    violations: list[ContractViolation] = []
    channels = list(_records(result.get("channel_results")))
    groups = (tuple(_quantities(result, violations)), tuple(_plots(result, probe, violations)),
              tuple(_deviations(result, channels, violations)), tuple(_channel_facts(result, channels)))
    seen = set()
    for group in groups:
        for item in group:
            if item.entity_id in seen:
                violations.append(ContractViolation("DUPLICATE_ENTITY_ID", item.entity_id, "entity_id",
                                                    "unique entity identifier", item.entity_id, "fact_mapping"))
            seen.add(item.entity_id)
    quantities, plots, deviations, metrics = groups
    return TypedFactBundle(quantities, plots, deviations, metrics, tuple(violations))


def extract_typed_facts(compute_result: Mapping | Path, artifact_dir: Path) -> TypedFactBundle:
    """Accept loaded JSON or a compute artifact path and probe only public residual files."""
    directory = unlinked_path(Path(artifact_dir))
    if not isinstance(compute_result, Mapping):
        compute_result = json.loads(read_public_file(unlinked_path(Path(compute_result)))[1])
    if not isinstance(compute_result, Mapping):
        raise TypeError("compute_result.json must contain an object")

    def probe(filename: str) -> tuple[str | None, bool]:
        try:
            digest, prefix = read_public_file(directory / filename, retain=False)
        except FileNotFoundError:
            return None, False
        return digest, bool(prefix)

    return map_typed_facts(dict(compute_result), probe)


def extract_observations(facts: TypedFactBundle) -> tuple[ObservationItem, ...]:
    def observe(entity_id: str, label: str, metric: MetricValue) -> ObservationItem:
        key = f"{entity_id}\0{metric.metric}".encode()
        return ObservationItem(f"obs-{sha256(key).hexdigest()[:24]}", entity_id, label,
                               metric.metric, str(metric.value), metric.unit, metric.evidence_path)

    observations = []
    for quantity in facts.quantities:
        for name, value, path in (
            ("Value", quantity.value, quantity.value_path), ("u_c", quantity.u_c, quantity.uncertainty_path),
        ):
            if value is not None:
                observations.append(observe(quantity.entity_id, quantity.label,
                                            MetricValue(name, value, quantity.unit, path)))
    for channel in facts.channels:
        observations.extend(observe(channel.entity_id, channel.channel_name, metric) for metric in channel.metrics)
    return tuple(observations)
