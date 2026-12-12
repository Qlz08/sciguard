"""Coordinate dataset search, staging, inspection, and catalog snapshots."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from ..kernel.schemas import SecurityViolationError, StaticParameters, TaskRequest, validate_experiment_semantics
from ..metrology.replay import DATASET_NAME, export_replay_input
from ..tools.format_tools import render_discovery_csv
from ..tools.rule_tools import find_injection_indicators
from ._files import (
    DatasetAdmissionError,
    license_allowed,
    open_dataset,
    prepare_staging_root,
    replace_atomically,
    staged_batch,
)
from .inspector import _inspect_staged, parse_discovery_table
from .schemas import (
    DatasetCandidate,
    DiscoveredDatasetManifest,
    DiscoveryDomain,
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
            for field in (candidate.title, candidate.external_id, str(candidate.metadata.get("doi") or ""), *filenames)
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
                domain=query.domain, rejection=reason,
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
            domain=query.domain, experiment_type=experiment_type, rejection=rejection, filename=filename,
        )

    @staticmethod
    def _manifest(
        candidate: DatasetCandidate, report: TabularSuitabilityReport, alerts: set[str],
        *, domain: DiscoveryDomain, path: str | None = None, checksum: str | None = None, experiment_type: str = "generic_physics",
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
        raw_files = candidate.metadata.get("files")
        remote_md5 = None
        attributed_file = filename or (candidate.files[0] if len(candidate.files) == 1 else None)
        if attributed_file is not None and isinstance(raw_files, list):
            checksum_label = next((file.get("checksum") for file in raw_files
                                   if isinstance(file, dict) and file.get("name") == attributed_file), None)
            if isinstance(checksum_label, str) and checksum_label.startswith("md5:"):
                digest = checksum_label.removeprefix("md5:")
                if len(digest) == 32 and set(digest) <= set("0123456789abcdef"):
                    remote_md5 = digest
        doi = candidate.metadata.get("doi")
        return DiscoveredDatasetManifest(
            dataset_id=f"dataset-{hashlib.sha256(identity.encode('ascii')).hexdigest()}",
            source=candidate.source,
            external_id=candidate.external_id,
            title=candidate.title,
            license=candidate.license,
            domain=domain,
            doi=doi.strip() or None if isinstance(doi, str) else None,
            remote_md5=remote_md5,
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
        *, input_root: Path | None = None, static_params: StaticParameters | None = None,
        experiment_name: str | None = None, experiment_context: str | None = None,
        experiment_input_source: Literal["explicit", "cli"] = "explicit",
        auto_format: bool = False,
        template_id: str | None = None,
    ) -> TaskRequest:
        """Verify raw bytes and optionally publish a separate, canonical task input."""
        if (
            manifest.status != DiscoveryStatus.VALIDATED or not manifest.staged_path or not manifest.sha256
            or not manifest.suitability.is_suitable or manifest.suitability.injection_alerts
            or manifest.suitability.rejection_reasons
        ):
            raise ValueError(f"Only VALIDATED datasets can become tasks (status={manifest.status})")
        manifest_title = manifest.title if manifest.title.strip() else None
        # The original title remains a task display label even with a manual override.
        if experiment_name is not None:
            validate_experiment_semantics(manifest_title, experiment_context)
        semantics = validate_experiment_semantics(
            experiment_name if experiment_name is not None else manifest_title, experiment_context,
        )
        staged_path = Path(manifest.staged_path)
        if staged_path.name.casefold() == ".env" or staged_path.name.casefold().startswith(".env."):
            raise SecurityViolationError("Discovery input cannot be an environment file")
        with open_dataset(self.staging_dir, staged_path) as (path, stream, size):
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest.sha256:
                raise ValueError("Staged payload no longer matches the manifest SHA-256")
            stream.seek(0)
            payload = stream.read(size + 1)
        if len(payload) != size or hashlib.sha256(payload).hexdigest() != manifest.sha256:
            raise ValueError("Staged payload changed while preparing the task")
        table, alerts = parse_discovery_table(payload, path.suffix.lower())
        if alerts or any(find_injection_indicators(value) for value in (
            manifest.title, manifest.external_id, manifest.dataset_id, manifest.license, manifest.source, manifest.doi or "",
        )):
            raise SecurityViolationError("Discovery input contains prompt-injection indicators")
        if table.issues:
            raise ValueError("Could not prepare discovery table: " + ", ".join(table.issues))
        if manifest.suitability.format_profile is not None and manifest.suitability.format_profile != table.profile:
            raise ValueError("Staged payload format differs from the discovery manifest")

        if experiment_date is None:
            experiment_date = manifest.discovered_at.date()
            if input_root is not None:
                dates = {row.get("experiment_date", "").strip() for row in table.rows} - {""}
                if len(dates) == 1:
                    experiment_date = date.fromisoformat(dates.pop())
        elif isinstance(experiment_date, str):
            experiment_date = date.fromisoformat(experiment_date)
        if template_id:
            from ..experiments.template_registry import load_template

            template = load_template(template_id)
            if template is None or template.series.paired:
                raise ValueError("Expected a registered single-table experiment template")
        task = TaskRequest(
            title=manifest.title,
            experiment_type=template_id or manifest.recommended_experiment_type,
            dataset_path=str(path),
            experiment_date=experiment_date.isoformat(),
            requested_by="discovery",
            instrument_metadata_policy="data_only_no_ledger",
            static_params=static_params or {},
            experiment_name=semantics.get("experiment_name"),
            experiment_context=semantics.get("experiment_context"),
            metadata={
                "dataset_id": manifest.dataset_id,
                "sha256": manifest.sha256,
                "raw_sha256": manifest.sha256,
                "source": manifest.source,
                "license": manifest.license,
                "external_id": manifest.external_id,
                **manifest.model_dump(include={"doi", "remote_md5", "domain"}, exclude_none=True),
                "format_profile": table.profile.model_dump(mode="json"),
            },
        )
        if template_id:
            task.metadata.update(template_id=template_id, template_sha256=template.digest(),
                                 original_recommendation=manifest.recommended_experiment_type)
        if task.static_params:
            task.metadata["static_params"] = task.model_dump(mode="json")["static_params"]
        if task.experiment_name is not None:
            task.metadata["experiment_name_source"] = (
                experiment_input_source if experiment_name is not None else "manifest_title"
            )
        if task.experiment_context is not None:
            task.metadata["experiment_context_source"] = experiment_input_source
        if input_root is None:
            return task

        canonical, row_provenance = render_discovery_csv(
            table, task.experiment_type, task.experiment_date, auto_format=auto_format,
        )
        task.metadata["normalized_sha256"] = hashlib.sha256(canonical).hexdigest()
        task.metadata["catalog_original_headers"] = table.headers
        root = prepare_staging_root(input_root)
        auto_thermometry = auto_format and task.experiment_type == "multi_sensor_thermometry"
        filename = DATASET_NAME if auto_thermometry else "data.csv"
        with staged_batch(root, f"{task.task_id}-") as (pending, published):
            input_dir = pending / "input"
            input_dir.mkdir()
            (input_dir / filename).write_bytes(canonical)
            provenance_path = pending / "provenance.json"
            provenance_path.write_text(
                json.dumps(
                    {
                        **task.metadata, **semantics,
                        **row_provenance, "csv_sha256": task.metadata["normalized_sha256"],
                        "raw_path": str(path), "experiment_date": task.experiment_date,
                    },
                    ensure_ascii=False, indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            if auto_thermometry:
                export_replay_input(
                    input_dir, input_dir / filename, "temperature", manifest_path=provenance_path,
                    expected_raw_sha256=manifest.sha256,
                )
        return task.model_copy(update={
            "dataset_path": str(published / "input" / filename),
            "manifest_path": str(published / "provenance.json"),
        })
