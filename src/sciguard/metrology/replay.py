"""Export a portable measurement table and verify the delivered computation in Docker."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import re
import tempfile
from pathlib import Path
from typing import Any

from ..kernel.sandbox import DockerSandbox, format_stderr_excerpt
from ..tools.format_tools import _decode_bytes, _parse_tabular_records
from .identity import identity_digest, validate_entity_mapping
from .raw_coordinates import conjugates

DATASET_NAME = "normalized_dataset.csv"
MAPPING_NAME = "row_mapping.json"


def export_replay_input(
    delivery: Path,
    source: Path,
    x_column: str,
    *,
    manifest_path: Path | None = None,
    source_line_offset: int = 0,
    delimiter: str | None = None,
    expected_raw_sha256: str | None = None,
    channel_names: list[str] | None = None,
    acquisition: dict[str, Any] | None = None,
    experiment_type: str | None = None,
) -> None:
    source_bytes = source.read_bytes()
    raw, _ = _decode_bytes(source_bytes)
    lines: list[int] = []
    columns, rows, _, _ = _parse_tabular_records(raw, source, delimiter_hint=delimiter, row_lines=lines)
    if experiment_type == "thin_lens":
        conjugates(rows)
        columns = [*columns, "object_distance_m", "image_distance_m"]
    if not columns or not rows or x_column not in columns or len(columns) != len(set(columns)):
        raise ValueError(f"Clean-room export requires unique input columns and independent column {x_column!r}")
    mapping = {name: name for name in columns}
    provenance = []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path else {}
    if manifest:
        if manifest.get("csv_sha256") != hashlib.sha256(source_bytes).hexdigest():
            raise ValueError("Clean-room export: format manifest does not match the normalized CSV")
        mapping = manifest["source_to_target"]
        provenance = manifest.get("source_rows") or []
        if len(provenance) != len(rows):
            raise ValueError("Clean-room export: format manifest lacks complete source row provenance")
    if expected_raw_sha256 is not None and manifest.get("raw_sha256") != expected_raw_sha256:
        raise ValueError("Clean-room export: provenance does not match the original catalog SHA-256")
    original_x = next((src for src, target in mapping.items() if target == x_column), x_column)
    identity = {}
    if channel_names is not None:
        supplied = {**manifest, **(acquisition or {})}
        provided = supplied.get("entity_mapping")
        if provided is None:
            origin = identity_digest([columns, rows])
            channels = {name: "ch-" + identity_digest([origin, name]) for name in channel_names}
            provenance_kind = "independent_unmapped"
        else:
            channels = validate_entity_mapping(provided, channel_names)
            provenance_kind = "mapped"
        active_keys = {channels[name] for name in channel_names}
        primary_key = supplied.get("primary_channel_entity_key")
        if primary_key is not None and primary_key not in active_keys:
            raise ValueError("Preserved primary channel key is outside the selected measurement channels")
        if primary_key is None:
            primary_key = next((key for key in channels.values() if key in active_keys), None)
        identity = {"entity_mapping": channels, "identity_provenance": provenance_kind, "report_contract_version": "1.0",
                    "primary_channel_entity_key": primary_key}
        for field in ("reference_peaks", "peak_position_tolerance", "linear_comparability", "experiment_semantics"):
            if field in supplied:
                identity[field] = supplied[field]
    seen = {row["record_id"] for row in rows if row.get("record_id")}
    if "record_id" not in columns:
        columns.append("record_id")
    records = []
    for i, row in enumerate(rows):
        record_id = row.get("record_id", "")
        if not record_id:
            record_id = f"REC-{i + 1:04d}"
            while record_id in seen:
                record_id += "-generated"
            row["record_id"] = record_id
            seen.add(record_id)
        origin = provenance[i] if provenance else {}
        if origin.get("record_id") and origin["record_id"] != record_id:
            raise ValueError("Clean-room export: record IDs differ from the format manifest")
        original_values = {**origin.get("original_missing_cells", {}), **origin.get("original_values", {})}
        records.append({
            "record_id": record_id,
            "source_row_number": origin.get("source_row_number", lines[i] + source_line_offset),
            "original_x_value": original_values.get(original_x, row[x_column]),
            "normalized_x_value": row[x_column],
        })
    with (delivery / DATASET_NAME).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (delivery / MAPPING_NAME).write_text(json.dumps({
        "source_to_target": mapping, "x_column": x_column, "original_x_column": original_x,
        "normalized_columns": columns, "records": records,
        "dataset_sha256": hashlib.sha256((delivery / DATASET_NAME).read_bytes()).hexdigest(),
        **identity,
        **({"raw_sha256": manifest["raw_sha256"]} if "raw_sha256" in manifest else {}),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def _validate_replay_input(delivery: Path, result: dict[str, Any]) -> int:
    dataset, mapping_path = (delivery / name for name in (DATASET_NAME, MAPPING_NAME))
    for path in (dataset, mapping_path, delivery / "compute_script.py"):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Clean-room replay missing regular file {path.name}")
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    if hashlib.sha256(dataset.read_bytes()).hexdigest() != mapping["dataset_sha256"]:
        raise ValueError("Clean-room replay: normalized_dataset.csv hash differs from row_mapping.json")
    with dataset.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        columns = reader.fieldnames
    x = mapping["x_column"]
    source_x = mapping["original_x_column"]
    required = {x, "record_id", *mapping["source_to_target"].values()}
    derived = {pair["mean_col"] for pair in result.get("hysteresis_diagnostics") or []
               if pair.get("mean_source") == "derived_mean"
               and {pair["load_col"], pair["unload_col"]}.issubset(columns or [])}
    if columns != mapping["normalized_columns"] or not required.issubset(columns or []):
        raise ValueError("Clean-room replay: normalized CSV and column mapping differ")
    if (mapping["source_to_target"].get(source_x, source_x) != x or result.get("x_column", x) != x
            or not set(result.get("y_columns") or []).issubset(set(columns or []) | derived)):
        raise ValueError("Clean-room replay: independent column mapping differs from compute result")
    records = mapping["records"]
    ids = {row["record_id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError("Clean-room replay: duplicate record IDs")
    if len(rows) != len(records) or not rows:
        raise ValueError("Clean-room replay: row mapping is incomplete")
    last_source = 0
    for row, record in zip(rows, records):
        line = record["source_row_number"]
        if (not row["record_id"] or record["record_id"] != row["record_id"]
                or type(line) is not int or line <= last_source
                or "original_x_value" not in record or record["normalized_x_value"] != row[x]):
            raise ValueError(f"Clean-room replay: invalid source-row mapping for {row['record_id']!r}")
        last_source = line
    tree = ast.parse((delivery / "compute_script.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.search(r"(?i)(?:^|[\s\"'])(?:[a-z]:[\\/]|/(?:home|users|mnt|var|tmp)/)", node.value):
            raise ValueError("Clean-room replay: compute_script.py contains a hard-coded host path")
    return len(rows)


def _replay_values(result: dict[str, Any]) -> dict[str, float | None]:
    def value(number: Any) -> float | None:
        if number is None:
            return None
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
            raise ValueError("Clean-room replay: a core value is non-numeric or non-finite")
        return number

    values = {"main": value(result["primary_value_raw"])}
    derived = {}
    for channel in result.get("channel_results") or []:
        name = channel["channel_name"]
        if f"channel:{name}" in values:
            raise ValueError(f"Clean-room replay: duplicate channel {name!r}")
        values[f"channel:{name}"] = value(channel["primary_fit"].get("primary_param"))
        if "input_referred_loocv_rmse" in channel:
            values[f"input_referred_loocv_rmse:{name}"] = value(channel["input_referred_loocv_rmse"])
        if alpha := channel.get("derived_alpha"):
            derived[name] = alpha
            values[f"alpha:{name}"] = value(alpha["value_raw"])
            values[f"alpha_u_a:{name}"] = value(alpha["u_a_raw"])
    if result.get("derived_alpha", {}) != derived:
        raise ValueError("Clean-room replay: inconsistent derived_alpha summaries")
    if not any(number is not None for number in values.values()):
        raise ValueError("Clean-room replay: no numerical primary value")
    return values


def _verify_residual_plots(output: Path, result: dict[str, Any]) -> None:
    for key, filename, kind in (
        ("residual_plot", "fit_residuals.png", "raw"),
        ("standardized_residual_plot", "standardized_residuals.png", "standardized"),
    ):
        destination = output / filename
        if (result.get(key) != {"kind": kind, "file": filename} or not destination.is_file()
                or destination.stat().st_size == 0):
            raise ValueError(f"Clean-room replay missing {filename} or its matching metadata")


def _local_error_summaries(result: dict[str, Any]) -> dict:
    return {
        channel["channel_name"]: (channel.get("smoothing_method"), channel.get("local_error_summary"))
        for channel in result.get("channel_results") or [] if channel.get("smoothing_applied")
    }


def _entity_values(result: dict, mapping: dict) -> dict:
    if result.get("report_contract_version") != "1.0":
        raise ValueError("Clean-room replay lost report_contract_version 1.0")
    channels = result.get("channel_results") or []
    expected = validate_entity_mapping(mapping.get("entity_mapping"), (channel["channel_name"] for channel in channels))
    if result.get("primary_channel_entity_key") != mapping.get("primary_channel_entity_key"):
        raise ValueError("Clean-room replay primary channel entity_key differs from row_mapping.json")
    values = {}

    def add(record, value):
        key = record.get("entity_key")
        if not isinstance(key, str) or not key or key in values:
            raise ValueError(f"Clean-room replay invalid or duplicate entity_key {key!r}")
        values[key] = (value, record.get("identity_status"), record.get("depends_on"))

    add(result, result["primary_value_raw"])
    for channel in channels:
        name = channel["channel_name"]
        if channel.get("entity_key") != expected[name]:
            raise ValueError(f"Clean-room replay entity_key for {name!r} differs from row_mapping.json")
        fit = channel["primary_fit"]
        add(channel, fit.get("primary_param"))
        for peak in fit.get("peaks") or []:
            add(peak, peak.get("peak_position"))
    for collection, field in (("indirect_results", "value_raw"), ("indirect_formula_results", "target_value_raw")):
        for record in result.get(collection) or []:
            add(record, record.get(field))
    return values


def verify_clean_room_replay(delivery: Path, sandbox: DockerSandbox) -> dict[str, Any]:
    """Fail closed before delivery unless the packaged script exactly reproduces all primary values."""
    published = json.loads((delivery / "compute_result.json").read_text(encoding="utf-8"))
    row_count = _validate_replay_input(delivery, published)
    expected = _replay_values(published)
    mapping = json.loads((delivery / MAPPING_NAME).read_text(encoding="utf-8"))
    versioned = "report_contract_version" in published or "report_contract_version" in mapping
    entities = _entity_values(published, mapping) if versioned else {}
    with tempfile.TemporaryDirectory(prefix="sciguard_replay_") as temporary:
        output = Path(temporary)
        run = sandbox.run_python(
            (delivery / "compute_script.py").read_text(encoding="utf-8"),
            delivery, output, timeout_sec=45, delivered=True,
        )
        if not run.success or run.exit_code != 0:
            raise ValueError(f"Clean-room replay exit {run.exit_code}: {format_stderr_excerpt(run.stderr)}")
        recomputed = json.loads((output / "compute_result.json").read_text(encoding="utf-8"))
        _verify_residual_plots(output, recomputed)
        if versioned and _entity_values(recomputed, mapping) != entities:
            raise ValueError("Clean-room replay entity_key set or per-entity primary value differs")
        actual = _replay_values(recomputed)
        if _local_error_summaries(published) != _local_error_summaries(recomputed):
            raise ValueError("Clean-room replay local error summaries differ from recomputation")
        for key in ("cross_channel_linear_ranking", "clause_deviation", "indirect_formula_results",
                    "hysteresis_diagnostics", "selection_sha256", "plan_sha256", "indirect_results"):
            if published.get(key) != recomputed.get(key):
                raise ValueError(f"Clean-room replay {key} differs from recomputation")
    if actual != expected:
        differences = {key: (expected.get(key), actual.get(key)) for key in expected.keys() | actual.keys()
                       if key not in expected or key not in actual or expected[key] != actual[key]}
        raise ValueError(f"Clean-room replay primary values differ: {differences!r}")
    return {"status": "passed", "exit_code": 0, "records": row_count, "primary_values": actual,
            **({"entity_values": entities} if versioned else {})}
