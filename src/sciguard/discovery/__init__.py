"""Automated open-science dataset discovery interfaces and offline admission gate."""

from .interfaces import (
    ALLOWED_OPEN_LICENSES,
    BaseDatasetConnector,
    DatasetAdmissionGate,
    DiscoveryAgent,
)
from .schemas import (
    DatasetCatalog,
    DatasetProvenance,
    DatasetQualityReport,
    DiscoveredDatasetRecord,
    DiscoveryQuery,
    SourceProvider,
)

__all__ = [
    "ALLOWED_OPEN_LICENSES",
    "BaseDatasetConnector",
    "DatasetAdmissionGate",
    "DiscoveryAgent",
    "DatasetCatalog",
    "DatasetProvenance",
    "DatasetQualityReport",
    "DiscoveredDatasetRecord",
    "DiscoveryQuery",
    "SourceProvider",
]
