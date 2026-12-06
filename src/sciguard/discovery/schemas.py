"""Pydantic v2 contracts for the SciGuard automated scientific dataset discovery module."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class SourceProvider(str, Enum):
    """Supported open-science repository providers for dataset discovery."""

    ZENODO = "zenodo"
    FIGSHARE = "figshare"
    DRYAD = "dryad"
    DATAVERSE = "dataverse"
    OPENML = "openml"
    LOCAL_SAMPLE = "local_sample"


class DiscoveryQuery(BaseModel):
    """Structured search query submitted to one or more dataset connectors."""

    model_config = ConfigDict(extra="forbid")

    keywords: list[str] = Field(min_length=1)
    disciplines: list[str] = Field(default_factory=lambda: ["physics"])
    required_formats: list[str] = Field(default_factory=lambda: ["csv", "tsv"])
    allowed_licenses: list[str] = Field(
        default_factory=lambda: ["CC-BY-4.0", "CC0-1.0", "MIT", "BSD-3-Clause", "Apache-2.0", "ODC-BY-1.0"]
    )
    max_results: int = Field(default=20, ge=1, le=200)
    require_uncertainty_or_units: bool = False


class DatasetProvenance(BaseModel):
    """Source attribution, licensing, and cryptographic integrity metadata."""

    model_config = ConfigDict(extra="forbid")

    provider: SourceProvider
    external_id: str
    doi: str | None = None
    source_url: str = ""
    license_id: str
    authors: list[str] = Field(default_factory=list)
    published_at: str | None = None
    fetched_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    sha256: str | None = None


class DatasetQualityReport(BaseModel):
    """Offline admission-gate quality and security assessment for a candidate dataset."""

    model_config = ConfigDict(extra="forbid")

    admitted: bool
    row_count: int = 0
    column_count: int = 0
    numeric_column_count: int = 0
    has_unit_annotations: bool = False
    license_approved: bool = False
    injection_detected: bool = False
    rejection_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class DiscoveredDatasetRecord(BaseModel):
    """Catalog entry describing a discovered open-science dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    title: str
    description: str = ""
    experiment_domain: str = "generic_physics"
    local_path: str | None = None
    file_format: str = "csv"
    headers: list[str] = Field(default_factory=list)
    provenance: DatasetProvenance
    quality: DatasetQualityReport | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetCatalog(BaseModel):
    """Versioned catalog of discovered and admitted benchmark datasets."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    records: list[DiscoveredDatasetRecord] = Field(default_factory=list)
