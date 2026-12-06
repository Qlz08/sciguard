"""Pluggable connector interfaces, admission gate, and offline coordinator for dataset discovery."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable

from ..tools.rule_tools import _INJECTION_PATTERNS
from .schemas import (
    DatasetCatalog,
    DatasetQualityReport,
    DiscoveredDatasetRecord,
    DiscoveryQuery,
    SourceProvider,
)

ALLOWED_OPEN_LICENSES: frozenset[str] = frozenset(
    {
        "CC-BY-4.0",
        "CC0-1.0",
        "MIT",
        "BSD-3-Clause",
        "Apache-2.0",
        "ODC-BY-1.0",
    }
)


def _scan_text_for_injection(text: str) -> list[str]:
    hits: list[str] = []
    if not text:
        return hits
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    return hits


def _is_float_like(val: str) -> bool:
    s = str(val or "").strip()
    if not s:
        return False
    try:
        float(s)
        return True
    except ValueError:
        return False


class BaseDatasetConnector(ABC):
    """Abstract connector interface for open-science repositories (Zenodo, Figshare, Dryad, local)."""

    provider: SourceProvider

    @abstractmethod
    def search(self, query: DiscoveryQuery) -> list[DiscoveredDatasetRecord]:
        """Search metadata records matching ``query`` without downloading large payloads."""

    @abstractmethod
    def fetch(self, record: DiscoveredDatasetRecord, target_dir: Path) -> Path:
        """Download or stage the dataset payload into ``target_dir`` and return its local path."""


class DatasetAdmissionGate:
    """Offline quality, licensing, and prompt-injection gate before benchmark admission."""

    def __init__(
        self,
        *,
        allowed_licenses: Iterable[str] = ALLOWED_OPEN_LICENSES,
        min_rows: int = 3,
        min_numeric_columns: int = 1,
    ) -> None:
        self.allowed_licenses = frozenset(lic.strip().upper() for lic in allowed_licenses)
        self.min_rows = min_rows
        self.min_numeric_columns = min_numeric_columns

    def evaluate(self, record: DiscoveredDatasetRecord, file_path: Path) -> DatasetQualityReport:
        """Validate license, injection hygiene, tabular structure, and numeric columns."""
        reasons: list[str] = []
        warnings: list[str] = []

        lic = record.provenance.license_id.strip().upper()
        license_ok = lic in self.allowed_licenses
        if not license_ok:
            reasons.append(f"License '{record.provenance.license_id}' is not in approved open-license allowlist")

        meta_hits = _scan_text_for_injection(f"{record.title}\n{record.description}")
        if meta_hits:
            reasons.append(f"Prompt-injection indicator detected in metadata: {', '.join(meta_hits)}")

        if not file_path.exists() or not file_path.is_file():
            reasons.append(f"Dataset file missing: {file_path}")
            return DatasetQualityReport(
                admitted=False,
                license_approved=license_ok,
                injection_detected=bool(meta_hits),
                rejection_reasons=reasons,
                warnings=warnings,
            )

        raw_bytes = file_path.read_bytes()
        record.provenance.sha256 = hashlib.sha256(raw_bytes).hexdigest()

        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw_bytes.decode("gb18030", errors="replace")
            warnings.append("Decoded non-UTF-8 file with gb18030 fallback")

        cell_hits = _scan_text_for_injection(text)
        if cell_hits:
            warnings.append(f"Untrusted text injection pattern quarantined in file body: {', '.join(cell_hits)}")

        delimiter = "\t" if file_path.suffix.lower() == ".tsv" else ","
        reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
        headers = [h for h in (reader.fieldnames or []) if h is not None]
        rows = list(reader)

        if not headers:
            reasons.append("Missing tabular header row")
        if len(rows) < self.min_rows:
            reasons.append(f"Insufficient rows: {len(rows)} < min_rows={self.min_rows}")

        numeric_cols = 0
        for col in headers:
            col_vals = [str(r.get(col, "")).strip() for r in rows if str(r.get(col, "")).strip() != ""]
            if col_vals and all(_is_float_like(v) for v in col_vals):
                numeric_cols += 1

        if numeric_cols < self.min_numeric_columns:
            reasons.append(f"Insufficient numeric columns: {numeric_cols} < {self.min_numeric_columns}")

        has_units = any(("/" in h or "(" in h or "unit" in h.lower()) for h in headers)
        if not has_units:
            warnings.append("No explicit unit markers detected in column headers")

        record.headers = headers
        record.local_path = str(file_path)

        return DatasetQualityReport(
            admitted=len(reasons) == 0,
            row_count=len(rows),
            column_count=len(headers),
            numeric_column_count=numeric_cols,
            has_unit_annotations=has_units,
            license_approved=license_ok,
            injection_detected=bool(meta_hits or cell_hits),
            rejection_reasons=reasons,
            warnings=warnings,
        )


class DiscoveryAgent:
    """Coordinator orchestrating connectors, admission checks, and catalog persistence."""

    def __init__(
        self,
        connectors: list[BaseDatasetConnector] | None = None,
        admission_gate: DatasetAdmissionGate | None = None,
    ) -> None:
        self._connectors: dict[SourceProvider, BaseDatasetConnector] = {}
        for conn in connectors or []:
            self._connectors[conn.provider] = conn
        self.admission_gate = admission_gate or DatasetAdmissionGate()

    def register_connector(self, connector: BaseDatasetConnector) -> None:
        """Register or replace a repository connector."""
        self._connectors[connector.provider] = connector

    @property
    def registered_providers(self) -> list[SourceProvider]:
        return list(self._connectors.keys())

    def discover_and_admit(
        self,
        query: DiscoveryQuery,
        staging_dir: Path,
        *,
        providers: list[SourceProvider] | None = None,
    ) -> DatasetCatalog:
        """Query selected connectors, stage files, and admit passing records into a DatasetCatalog."""
        staging_dir.mkdir(parents=True, exist_ok=True)
        selected = providers or list(self._connectors.keys())
        records: list[DiscoveredDatasetRecord] = []

        for prov in selected:
            connector = self._connectors.get(prov)
            if connector is None:
                continue
            for candidate in connector.search(query)[: query.max_results]:
                fetched_path = connector.fetch(candidate, staging_dir)
                report = self.admission_gate.evaluate(candidate, fetched_path)
                candidate.quality = report
                records.append(candidate)

        return DatasetCatalog(records=records)

    @staticmethod
    def save_catalog(catalog: DatasetCatalog, output_path: Path) -> Path:
        """Persist a DatasetCatalog to JSON."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(catalog.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return output_path
