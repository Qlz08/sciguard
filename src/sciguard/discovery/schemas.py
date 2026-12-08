"""Validated contracts for offline discovery and benchmark admission."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from ..kernel.schemas import TabularFormatProfile

DEFAULT_EXTENSIONS = ("csv", "tsv", "txt")
FIGSHARE_EXTENSIONS = (*DEFAULT_EXTENSIONS, "dat")
DEFAULT_LICENSES = ("CC-BY-4.0", "CC0-1.0", "MIT", "BSD-3-Clause")
_LICENSE_IDS = {license_id.casefold(): license_id for license_id in DEFAULT_LICENSES}
_LICENSE_IDS.update({"cc-zero": "CC0-1.0", "cc0": "CC0-1.0", "cc0 1.0": "CC0-1.0", "cc by 4.0": "CC-BY-4.0"})


def normalize_license_id(value: str) -> str:
    """Canonicalize known identifiers and exact aliases without guessing a license version."""
    stripped = value.strip()
    return _LICENSE_IDS.get(" ".join(stripped.casefold().split()), stripped)


NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Md5 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
DiscoveryDomain = Literal["mechanics", "optics", "thermodynamics", "electromagnetism", "general"]
Extension = Annotated[
    str,
    StringConstraints(pattern=r"^[a-z0-9]+$"),
    BeforeValidator(lambda value: value.strip().lower().removeprefix(".") if isinstance(value, str) else value),
]


class DiscoveryQuery(BaseModel):
    """Search criteria and admission limits for a single discovery run."""

    model_config = ConfigDict(extra="forbid")

    keywords: list[NonBlank]
    domain: DiscoveryDomain = "general"
    allowed_extensions: list[Extension] = Field(default_factory=lambda: list(DEFAULT_EXTENSIONS), min_length=1)
    max_file_size_mb: float = Field(default=10.0, gt=0, allow_inf_nan=False, strict=True)
    allowed_licenses: list[NonBlank] = Field(default_factory=lambda: list(DEFAULT_LICENSES), min_length=1)
    max_results: int = Field(default=20, ge=1, le=200, strict=True)

    @property
    def max_file_size_bytes(self) -> int:
        numerator, denominator = self.max_file_size_mb.as_integer_ratio()
        return numerator * 1024**2 // denominator


class DatasetCandidate(BaseModel):
    """Source metadata for one candidate with a fetchable tabular payload."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    source: NonBlank
    external_id: NonBlank
    title: NonBlank
    url: NonBlank
    license: NonBlank
    files: list[NonBlank] = Field(min_length=1)
    sha256: Sha256 | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TabularSuitabilityReport(BaseModel):
    """Physical morphology and admission findings from static inspection."""

    model_config = ConfigDict(extra="forbid")

    row_count: int = Field(default=0, ge=0)
    col_count: int = Field(default=0, ge=0)
    numeric_column_ratio: float = Field(default=0.0, ge=0, le=1)
    detected_units: list[str] = Field(default_factory=list)
    has_repeat_groups: bool = False
    has_hysteresis_pairs: bool = False
    injection_alerts: list[str] = Field(default_factory=list)
    is_suitable: bool
    rejection_reasons: list[str] = Field(default_factory=list)
    format_profile: TabularFormatProfile | None = None


class DiscoveryStatus(StrEnum):
    DISCOVERED = "DISCOVERED"
    VALIDATED = "VALIDATED"
    QUARANTINED = "QUARANTINED"
    REJECTED = "REJECTED"


class DiscoveredDatasetManifest(BaseModel):
    """Catalog entry describing the exact staged bytes and their disposition."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: NonBlank
    source: NonBlank
    external_id: NonBlank
    title: NonBlank
    license: NonBlank
    doi: NonBlank | None = None
    remote_md5: Md5 | None = None
    domain: DiscoveryDomain | None = None
    staged_path: NonBlank | None = None
    sha256: Sha256 | None = None
    suitability: TabularSuitabilityReport
    recommended_experiment_type: NonBlank = "generic_physics"
    status: DiscoveryStatus
    discovered_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("discovered_at")
    @classmethod
    def normalize_utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def check_disposition(self) -> Self:
        if self.status == DiscoveryStatus.VALIDATED and (
            not self.staged_path or not self.sha256 or not self.suitability.is_suitable
            or self.suitability.injection_alerts or self.suitability.rejection_reasons
        ):
            raise ValueError("VALIDATED requires an intact staged payload and a clean suitability report")
        if self.status == DiscoveryStatus.QUARANTINED and not self.suitability.injection_alerts:
            raise ValueError("QUARANTINED requires injection alerts")
        return self
