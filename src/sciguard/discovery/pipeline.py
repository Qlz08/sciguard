"""Coordinate dataset search, staging, inspection, and catalog snapshots."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..kernel.schemas import SecurityViolationError, TaskRequest
from ..tools.rule_tools import find_injection_indicators
from ._files import DatasetAdmissionError, license_allowed, open_dataset, prepare_staging_root, replace_atomically
from .inspector import _inspect_staged
from .schemas import (
    DatasetCandidate,
    DiscoveredDatasetManifest,
    DiscoveryQuery,
    DiscoveryStatus,
    TabularSuitabilityReport,
)
from .sources import BaseDatasetSource


class DiscoveryPipeline:
    def __init__(self, staging_dir: Path | str, catalog_path: Path | str) -> None:
        self.staging_dir = Path(staging_dir).absolute()
        self.catalog_path = Path(catalog_path).absolute()

    def run(self, source: BaseDatasetSource, query: DiscoveryQuery) -> list[DiscoveredDatasetManifest]:
        """Inspect up to `max_results` candidates and replace the catalog with a complete snapshot."""
        candidates = source.search(query)
        manifests = [
            manifest for candidate in candidates[:query.max_results]
            for manifest in self._process(source, candidate, query)
        ]
        self._save_catalog(manifests)
        return manifests

    @staticmethod
    def _metadata_alerts(candidate: DatasetCandidate, filenames: list[str]) -> set[str]:
        return {
            f"metadata:{hit['pattern']}"
            for field in (candidate.title, candidate.external_id, *filenames)
            for hit in find_injection_indicators(field)
        }

    def _process(
        self, source: BaseDatasetSource, candidate: DatasetCandidate, query: DiscoveryQuery,
    ) -> list[DiscoveredDatasetManifest]:
        expected_hash = candidate.sha256
        try:
            if candidate.source != source.source_name:
                raise DatasetAdmissionError("Candidate source identifier differs from its adapter")
            if not license_allowed(candidate.license, query.allowed_licenses):
                raise DatasetAdmissionError("License is outside the allowlist")
            fetched = source.fetch(candidate, prepare_staging_root(self.staging_dir))
            if isinstance(fetched, list) and (not fetched or len(fetched) != len(candidate.files)):
                raise DatasetAdmissionError("Source did not stage exactly one payload per candidate file")
        except (DatasetAdmissionError, SecurityViolationError, OSError) as exc:
            reason = "Could not stage the dataset payload" if isinstance(exc, OSError) else str(exc)
            return [self._manifest(
                candidate,
                TabularSuitabilityReport(is_suitable=False),
                self._metadata_alerts(candidate, candidate.files),
                rejection=reason,
            )]

        if not isinstance(fetched, list):
            return [self._inspect(
                candidate, Path(fetched), query, self._metadata_alerts(candidate, candidate.files),
                (expected_hash, candidate.sha256),
            )]
        file_hashes = candidate.metadata.get("file_sha256")
        file_hashes = file_hashes if isinstance(file_hashes, dict) else {}
        record_hashes = (expected_hash, candidate.sha256) if len(fetched) == 1 else ()
        return [
            self._inspect(
                candidate, Path(path), query, self._metadata_alerts(candidate, [name]),
                (*record_hashes, file_hashes.get(name)), filename=name,
            )
            for name, path in zip(candidate.files, fetched, strict=True)
        ]

    def _inspect(
        self, candidate: DatasetCandidate, file_path: Path, query: DiscoveryQuery,
        alerts: set[str], expected_hashes: tuple[str | None, ...], *, filename: str | None = None,
    ) -> DiscoveredDatasetManifest:
        path = None
        checksum = None
        experiment_type = "generic_physics"
        rejection = None
        try:
            original_name = filename or (candidate.files[0] if len(candidate.files) == 1 else None)
            inspection = _inspect_staged(file_path, self.staging_dir, query, original_name=original_name)
            path, checksum = str(inspection.path), inspection.sha256
            report, experiment_type = inspection.report, inspection.experiment_type
            alerts.update(report.injection_alerts)
            if any(digest is not None and digest != checksum for digest in expected_hashes):
                rejection = "Staged payload does not match the source SHA-256"
        except DatasetAdmissionError as exc:
            rejection = str(exc)
            report = TabularSuitabilityReport(is_suitable=False)
        except (OSError, SecurityViolationError):
            rejection = "Staged payload is unreadable or violates the path boundary"
            report = TabularSuitabilityReport(is_suitable=False)

        return self._manifest(
            candidate, report, alerts, path=path, checksum=checksum,
            experiment_type=experiment_type, rejection=rejection, filename=filename,
        )

    @staticmethod
    def _manifest(
        candidate: DatasetCandidate, report: TabularSuitabilityReport, alerts: set[str],
        *, path: str | None = None, checksum: str | None = None, experiment_type: str = "generic_physics",
        rejection: str | None = None, filename: str | None = None,
    ) -> DiscoveredDatasetManifest:
        report.injection_alerts = sorted(alerts)
        if rejection:
            report.rejection_reasons.append(rejection)
        report.is_suitable = report.is_suitable and not alerts and not rejection
        if alerts:
            status = DiscoveryStatus.QUARANTINED
        elif report.is_suitable:
            status = DiscoveryStatus.VALIDATED
        else:
            status = DiscoveryStatus.REJECTED

        parts = [candidate.source, candidate.external_id, checksum]
        if filename is not None:
            parts.append(filename)
        identity = json.dumps(parts, ensure_ascii=True)
        return DiscoveredDatasetManifest(
            dataset_id=f"dataset-{hashlib.sha256(identity.encode('ascii')).hexdigest()}",
            source=candidate.source,
            external_id=candidate.external_id,
            title=candidate.title,
            license=candidate.license,
            staged_path=path,
            sha256=checksum,
            suitability=report,
            recommended_experiment_type=experiment_type,
            status=status,
        )

    def _save_catalog(self, manifests: list[DiscoveredDatasetManifest]) -> None:
        self.catalog_path.parent.mkdir(parents=True, exist_ok=True)
        document = {"schema_version": "2.0", "records": [m.model_dump(mode="json") for m in manifests]}
        temp_path = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.catalog_path.parent, suffix=".tmp", delete=False,
            ) as temp:
                temp_path = Path(temp.name)
                json.dump(document, temp, ensure_ascii=False, indent=2)
                temp.write("\n")
                temp.flush()
                os.fsync(temp.fileno())
            replace_atomically(temp_path, self.catalog_path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def to_task_request(
        self, manifest: DiscoveredDatasetManifest, experiment_date: date | str | None = None,
    ) -> TaskRequest:
        """Hand off validated data for read-only sandbox input. Never execute a staged file on the host."""
        if (
            manifest.status != DiscoveryStatus.VALIDATED or not manifest.staged_path or not manifest.sha256
            or not manifest.suitability.is_suitable or manifest.suitability.injection_alerts
            or manifest.suitability.rejection_reasons
        ):
            raise ValueError(f"Only VALIDATED datasets can become tasks (status={manifest.status})")
        with open_dataset(self.staging_dir, Path(manifest.staged_path)) as (path, stream, _):
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest.sha256:
                raise ValueError("Staged payload no longer matches the manifest SHA-256")
        if experiment_date is None:
            experiment_date = manifest.discovered_at.date()
        elif isinstance(experiment_date, str):
            experiment_date = date.fromisoformat(experiment_date)
        return TaskRequest(
            title=manifest.title,
            experiment_type=manifest.recommended_experiment_type,
            dataset_path=str(path),
            experiment_date=experiment_date.isoformat(),
            requested_by="discovery",
            instrument_metadata_policy="data_only_no_ledger",
            metadata={"dataset_id": manifest.dataset_id, "sha256": manifest.sha256, "source": manifest.source},
        )
