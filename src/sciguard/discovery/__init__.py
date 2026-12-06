"""Offline dataset discovery and benchmark admission."""

from .inspector import inspect_tabular_file
from .pipeline import DiscoveryPipeline
from .schemas import (
    DatasetCandidate,
    DiscoveredDatasetManifest,
    DiscoveryQuery,
    DiscoveryStatus,
    TabularSuitabilityReport,
)
from .sources import BaseDatasetSource, HarvardDataverseSource, LocalDirectorySource, OpenMLSource, ZenodoSource

__all__ = [
    "BaseDatasetSource",
    "DatasetCandidate",
    "DiscoveredDatasetManifest",
    "DiscoveryPipeline",
    "DiscoveryQuery",
    "DiscoveryStatus",
    "HarvardDataverseSource",
    "LocalDirectorySource",
    "OpenMLSource",
    "TabularSuitabilityReport",
    "ZenodoSource",
    "inspect_tabular_file",
]
