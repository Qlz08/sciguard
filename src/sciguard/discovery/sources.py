"""Local dataset source and offline interfaces for future public repositories."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from tempfile import mkdtemp

from ..kernel.schemas import SecurityViolationError
from ._files import DatasetAdmissionError, check_extension, license_allowed, open_dataset, read_dataset
from .schemas import DEFAULT_LICENSES, DatasetCandidate, DiscoveryQuery


class BaseDatasetSource(ABC):
    source_name: str

    @abstractmethod
    def search(self, query: DiscoveryQuery) -> list[DatasetCandidate]:
        """Return source metadata for matching datasets."""

    @abstractmethod
    def fetch(self, candidate: DatasetCandidate, staging_dir: Path) -> Path:
        """Stage one candidate payload and return its local path."""


class LocalDirectorySource(BaseDatasetSource):
    """Search a single local directory whose files share a declared license."""

    source_name = "local_directory"

    def __init__(self, directory: Path | str, *, license: str) -> None:
        self.directory = Path(directory).resolve(strict=True)
        if not self.directory.is_dir() or not license.strip():
            raise ValueError("A local directory and its declared license are required")
        self.license = license.strip()

    def search(self, query: DiscoveryQuery) -> list[DatasetCandidate]:
        if not license_allowed(self.license, query.allowed_licenses):
            return []
        if self.directory.resolve(strict=True) != self.directory:
            raise SecurityViolationError("Local dataset directory changed")
        terms = [keyword.casefold() for keyword in query.keywords]
        candidates: list[DatasetCandidate] = []
        for path in sorted(self.directory.iterdir()):
            title = path.stem.replace("_", " ").replace("-", " ")
            if not all(term in f"{path.name} {title}".casefold() for term in terms):
                continue
            try:
                check_extension(path, query.allowed_extensions)
                with open_dataset(self.directory, path) as (_, _, size):
                    if size > query.max_file_size_bytes:
                        continue
            except (DatasetAdmissionError, SecurityViolationError, OSError):
                continue
            candidates.append(DatasetCandidate(
                source=self.source_name,
                external_id=path.name,
                title=title.strip() or path.name,
                url=path.as_uri(),
                license=self.license,
                files=[path.name],
                metadata={"query": query.model_dump(mode="json")},
            ))
            if len(candidates) == query.max_results:
                break
        return candidates

    def fetch(self, candidate: DatasetCandidate, staging_dir: Path) -> Path:
        name = candidate.external_id
        if (
            candidate.source != self.source_name or candidate.files != [name]
            or any(char in name for char in "/\\:") or name in {".", ".."}
        ):
            raise SecurityViolationError("Invalid local file identifier")
        path = self.directory / name
        if candidate.url != path.as_uri() or candidate.license != self.license:
            raise SecurityViolationError("Local dataset URL or license differs from its source")
        query = DiscoveryQuery.model_validate(candidate.metadata.get("query", {"keywords": []}))
        if not license_allowed(self.license, query.allowed_licenses):
            raise DatasetAdmissionError("License is outside the allowlist")
        check_extension(path, query.allowed_extensions)
        _, content = read_dataset(self.directory, path, query.max_file_size_bytes)
        digest = hashlib.sha256(content).hexdigest()
        if candidate.sha256 is not None and candidate.sha256 != digest:
            raise DatasetAdmissionError("Local payload no longer matches its SHA-256")

        root = Path(staging_dir).absolute()
        if root.resolve() != root:
            raise SecurityViolationError("Staging directory must not traverse links")
        root.mkdir(parents=True, exist_ok=True)
        target = Path(mkdtemp(prefix="dataset-", dir=root)) / f"data{path.suffix.lower()}"
        try:
            with target.open("xb") as stream:
                stream.write(content)
        except OSError:
            target.unlink(missing_ok=True)
            target.parent.rmdir()
            raise
        candidate.sha256 = digest
        return target


class _PendingNetworkSource(BaseDatasetSource):
    def __init__(self, timeout_sec: float = 30.0, allowed_licenses: Iterable[str] = DEFAULT_LICENSES) -> None:
        self.timeout_sec = timeout_sec
        self.allowed_licenses = tuple(allowed_licenses)

    def search(self, query: DiscoveryQuery) -> list[DatasetCandidate]:
        raise NotImplementedError("Pending Phase 2 network adapter implementation")

    def fetch(self, candidate: DatasetCandidate, staging_dir: Path) -> Path:
        raise NotImplementedError("Pending Phase 2 network adapter implementation")


class ZenodoSource(_PendingNetworkSource):
    source_name = "zenodo"


class HarvardDataverseSource(_PendingNetworkSource):
    source_name = "dataverse"


class OpenMLSource(_PendingNetworkSource):
    source_name = "openml"
