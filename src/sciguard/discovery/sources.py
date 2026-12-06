"""Dataset adapters for local tables and public Zenodo records."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import mkdtemp
from typing import Any
from urllib.parse import urlencode

from ..kernel.schemas import SecurityViolationError
from ._files import (
    DatasetAdmissionError,
    check_extension,
    check_remote_filename,
    license_allowed,
    open_dataset,
    prepare_staging_root,
    read_dataset,
    staged_batch,
)
from ._zenodo_http import (
    ZENODO_API,
    Transport,
    ZenodoRequestError,
    bounded_chunks,
    check_zenodo_url,
    request_zenodo,
    urllib_transport,
)
from .schemas import DEFAULT_LICENSES, DatasetCandidate, DiscoveryQuery, normalize_license_id

_ZENODO_FILE_LIMIT = 100
_ZENODO_PAGE_LIMIT = 8
_ZENODO_JSON_LIMIT = 4 * 1024**2
_ZENODO_ID = re.compile(r"[0-9]{1,20}")
_ZENODO_CHECKSUM = re.compile(r"(?:md5:[0-9a-f]{32}|sha256:[0-9a-f]{64})")


class BaseDatasetSource(ABC):
    source_name: str

    @abstractmethod
    def search(self, query: DiscoveryQuery) -> list[DatasetCandidate]:
        """Return source metadata for matching datasets."""

    @abstractmethod
    def fetch(self, candidate: DatasetCandidate, staging_dir: Path) -> Path | list[Path]:
        """Stage one payload or return one path per candidate file in source order."""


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

        root = prepare_staging_root(Path(staging_dir))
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


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(value: Any) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _quoted_term(term: str) -> str:
    return '"' + term.replace("\\", "\\\\").replace('"', '\\"') + '"'


@dataclass(frozen=True)
class _ZenodoFile:
    name: str
    url: str
    size: int
    checksum: str | None

    @classmethod
    def from_metadata(cls, raw: dict[str, Any], query: DiscoveryQuery) -> _ZenodoFile:
        name = raw.get("name")
        if not isinstance(name, str):
            raise DatasetAdmissionError("Zenodo file has no filename")
        check_remote_filename(name)
        check_extension(Path(name), query.allowed_extensions)
        size = raw.get("size")
        if type(size) is not int or not 0 <= size <= query.max_file_size_bytes:
            raise DatasetAdmissionError("Zenodo declared file size is missing or exceeds the configured limit")
        url = raw.get("url")
        if not isinstance(url, str):
            raise DatasetAdmissionError("Zenodo file has no download URL")
        check_zenodo_url(url)
        checksum = raw.get("checksum")
        if checksum is not None:
            if not isinstance(checksum, str) or not _ZENODO_CHECKSUM.fullmatch(checksum.lower()):
                raise DatasetAdmissionError("Zenodo file checksum has an unsupported format")
            checksum = checksum.lower()
        return cls(name, url, size, checksum)


class ZenodoSource(BaseDatasetSource):
    """Search and download public records with an injectable, single-request HTTP transport."""

    source_name = "zenodo"

    def __init__(
        self,
        timeout_sec: float = 30.0,
        allowed_licenses: Iterable[str] | None = None,
        *,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(timeout_sec) or timeout_sec <= 0:
            raise ValueError("Zenodo timeout must be finite and positive")
        self.timeout_sec = timeout_sec
        self.allowed_licenses = tuple(allowed_licenses) if allowed_licenses is not None else None
        self._transport = transport if transport is not None else urllib_transport()
        self._sleep = sleep

    def _allowed_license(self, value: str, query: DiscoveryQuery) -> str | None:
        if self.allowed_licenses is not None and not license_allowed(value, self.allowed_licenses):
            return None
        return next(
            (normalize_license_id(lic) for lic in query.allowed_licenses if license_allowed(value, (lic,))), None,
        )

    def _get_json(self, url: str) -> dict[str, Any]:
        raw = request_zenodo(
            url, "application/json", self._transport, self.timeout_sec, self._sleep,
            lambda response, deadline: b"".join(bounded_chunks(response, deadline, _ZENODO_JSON_LIMIT)),
        )
        try:
            document = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise ZenodoRequestError("Zenodo returned invalid JSON metadata") from exc
        if not isinstance(document, dict):
            raise ZenodoRequestError("Zenodo returned invalid JSON metadata")
        return document

    def search(self, query: DiscoveryQuery) -> list[DatasetCandidate]:
        keywords = query.keywords or ([query.domain] if query.domain != "general" else [])
        filters = [
            "metadata.resource_type.id:dataset",
            "access.status:open",
            "(" + " OR ".join(f"files.types:{ext}" for ext in query.allowed_extensions) + ")",
            *(_quoted_term(term) for term in keywords),
        ]
        page_size = min(25, query.max_results)
        candidates: list[DatasetCandidate] = []
        seen: set[str] = set()
        for page in range(1, _ZENODO_PAGE_LIMIT + 1):
            params = urlencode({
                "q": " AND ".join(filters), "type": "dataset", "access_right": "open",
                "size": page_size, "sort": "bestmatch", "page": page,
            })
            document = self._get_json(f"{ZENODO_API}?{params}")
            hits = _mapping(document.get("hits")).get("hits")
            if not isinstance(hits, list):
                raise ZenodoRequestError("Zenodo response is missing the record list")
            for hit in hits:
                candidate = self._candidate(_mapping(hit), query, seen)
                if candidate is not None:
                    candidates.append(candidate)
                    seen.add(candidate.external_id)
                    if len(candidates) == query.max_results:
                        return candidates
            if not hits or not _mapping(document.get("links")).get("next"):
                break
        return candidates

    def _candidate(
        self, record: dict[str, Any], query: DiscoveryQuery, seen: set[str],
    ) -> DatasetCandidate | None:
        record_id = str(record.get("id", ""))
        metadata = _mapping(record.get("metadata"))
        if not _ZENODO_ID.fullmatch(record_id) or record_id in seen or not (title := _text(metadata.get("title"))):
            return None
        access = _mapping(record.get("access"))
        access_values = (
            metadata.get("access_right"), record.get("access_right"),
            access.get("record"), access.get("files"), access.get("status"),
        )
        if any(value is not None and value not in ("open", "public") for value in access_values):
            return None
        resource = _mapping(metadata.get("resource_type"))
        if any(value is not None and value != "dataset" for value in (resource.get("id"), resource.get("type"))):
            return None
        rights = metadata.get("rights")
        identifiers = [_text(_mapping(metadata.get("license")).get("id"))]
        if isinstance(rights, list):
            identifiers.extend(_text(_mapping(right).get("id")) for right in rights)
        licenses = {normalize_license_id(identifier).casefold() for identifier in identifiers if identifier}
        if len(licenses) != 1 or not (license_id := self._allowed_license(licenses.pop(), query)):
            return None

        files = self._candidate_files(record, record_id, query)
        if not files:
            return None
        doi_pid = _mapping(_mapping(record.get("pids")).get("doi"))
        return DatasetCandidate(
            source=self.source_name,
            external_id=record_id,
            title=title,
            url=f"https://zenodo.org/records/{record_id}",
            license=license_id,
            files=[file.name for file in files],
            metadata={
                "doi": _text(metadata.get("doi") or record.get("doi") or doi_pid.get("identifier")),
                "publication_date": _text(metadata.get("publication_date") or metadata.get("publicationdate")),
                "files": [asdict(file) for file in files],
                "query": query.model_dump(mode="json"),
            },
        )

    def _candidate_files(self, record: dict[str, Any], record_id: str, query: DiscoveryQuery) -> list[_ZenodoFile]:
        raw_files = record.get("files")
        if not isinstance(raw_files, list):
            files_metadata = _mapping(raw_files)
            if files_metadata.get("enabled") is False:
                return []
            raw_files = files_metadata.get("entries")
            if raw_files is None and (files_metadata.get("enabled") or _mapping(record.get("links")).get("files")):
                raw_files = self._get_json(f"{ZENODO_API}/{record_id}/files").get("entries")
        if isinstance(raw_files, dict):
            raw_files = [{**_mapping(file), "key": name} for name, file in raw_files.items()]
        if not isinstance(raw_files, list) or len(raw_files) > _ZENODO_FILE_LIMIT:
            return []
        eligible: dict[str, _ZenodoFile] = {}
        for item in raw_files:
            raw = _mapping(item)
            links = _mapping(raw.get("links"))
            try:
                file = _ZenodoFile.from_metadata({
                    "name": raw.get("key") or raw.get("filename"),
                    "url": links.get("content") or links.get("download") or links.get("self"),
                    "size": raw.get("size"),
                    "checksum": raw.get("checksum"),
                }, query)
            except (DatasetAdmissionError, SecurityViolationError):
                continue
            eligible.setdefault(file.name, file)
        return list(eligible.values())

    def fetch(self, candidate: DatasetCandidate, staging_dir: Path) -> list[Path]:
        if candidate.source != self.source_name or not _ZENODO_ID.fullmatch(candidate.external_id):
            raise SecurityViolationError("Invalid Zenodo record identifier")
        check_zenodo_url(candidate.url)
        try:
            query = DiscoveryQuery.model_validate(candidate.metadata.get("query", {"keywords": []}))
        except ValueError as exc:
            raise DatasetAdmissionError("Invalid Zenodo staging policy") from exc
        if not self._allowed_license(candidate.license, query):
            raise DatasetAdmissionError("Zenodo license is outside the allowlist")
        raw_files = candidate.metadata.get("files")
        if not isinstance(raw_files, list) or not 1 <= len(raw_files) <= _ZENODO_FILE_LIMIT:
            raise DatasetAdmissionError("Invalid Zenodo file manifest")
        files = [_ZenodoFile.from_metadata(_mapping(file), query) for file in raw_files]
        if [file.name for file in files] != candidate.files or len(set(candidate.files)) != len(files):
            raise SecurityViolationError("Zenodo file identifiers differ from the candidate")
        if candidate.sha256 and len(files) != 1:
            raise DatasetAdmissionError("A record SHA-256 requires a single Zenodo file")

        root = prepare_staging_root(staging_dir)
        paths: list[Path] = []
        digests: dict[str, str] = {}
        with staged_batch(root, f"zenodo-{candidate.external_id}-") as (pending, published):
            for index, file in enumerate(files, start=1):
                # The upstream key is metadata only. Each payload has a separate task input directory.
                relative = Path(f"file-{index}") / f"data{Path(file.name).suffix.lower()}"
                target = pending / relative
                target.parent.mkdir()
                digest = self._download(file, target, query.max_file_size_bytes)
                if candidate.sha256 is not None and candidate.sha256 != digest:
                    raise DatasetAdmissionError("Zenodo payload does not match the candidate SHA-256")
                digests[file.name] = digest
                paths.append(published / relative)
        candidate.metadata["file_sha256"] = digests
        if len(files) == 1:
            candidate.sha256 = digests[files[0].name]
        return paths

    def _download(self, file: _ZenodoFile, target: Path, max_bytes: int) -> str:
        return request_zenodo(
            file.url, "*/*", self._transport, self.timeout_sec, self._sleep,
            lambda response, deadline: self._write_download(
                file, target, bounded_chunks(response, deadline, max_bytes),
            ),
        )

    @staticmethod
    def _write_download(file: _ZenodoFile, target: Path, chunks: Iterable[bytes]) -> str:
        sha256 = hashlib.sha256()
        md5 = hashlib.md5(usedforsecurity=False) if file.checksum and file.checksum.startswith("md5:") else None
        total = 0
        output = target.open("xb")
        complete = False
        try:
            with output:
                for chunk in chunks:
                    output.write(chunk)
                    sha256.update(chunk)
                    if md5 is not None:
                        md5.update(chunk)
                    total += len(chunk)
                if total != file.size:
                    raise DatasetAdmissionError("Zenodo payload size does not match the declared file size")
                if file.checksum:
                    verified = f"md5:{md5.hexdigest()}" if md5 is not None else f"sha256:{sha256.hexdigest()}"
                    if verified != file.checksum:
                        raise DatasetAdmissionError("Zenodo payload does not match the remote checksum")
                output.flush()
                os.fsync(output.fileno())
            complete = True
        finally:
            if not complete:
                target.unlink(missing_ok=True)
        return sha256.hexdigest()


class _PendingNetworkSource(BaseDatasetSource):
    def __init__(self, timeout_sec: float = 30.0, allowed_licenses: Iterable[str] = DEFAULT_LICENSES) -> None:
        self.timeout_sec = timeout_sec
        self.allowed_licenses = tuple(allowed_licenses)

    def search(self, query: DiscoveryQuery) -> list[DatasetCandidate]:
        raise NotImplementedError("Pending Phase 2 network adapter implementation")

    def fetch(self, candidate: DatasetCandidate, staging_dir: Path) -> Path:
        raise NotImplementedError("Pending Phase 2 network adapter implementation")


class HarvardDataverseSource(_PendingNetworkSource):
    source_name = "dataverse"


class OpenMLSource(_PendingNetworkSource):
    source_name = "openml"
