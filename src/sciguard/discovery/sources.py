"""Dataset adapters for local tables and public research repositories."""

from __future__ import annotations

import hashlib
import json
import logging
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
from urllib.parse import SplitResult, unquote, urlencode, urlsplit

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
from ._http import (
    DatasetRequestError,
    TransientDatasetRequestError,
    Transport,
    check_url_text,
    request_dataset,
    transport_session,
)
from ._http import bounded_chunks as http_chunks
from ._zenodo_http import (
    ZENODO_API,
    ZenodoRequestError,
    bounded_chunks,
    check_zenodo_url,
    request_zenodo,
)
from .schemas import DEFAULT_LICENSES, DatasetCandidate, DiscoveryQuery, normalize_license_id

_ZENODO_FILE_LIMIT = 100
_ZENODO_PAGE_LIMIT = 8
_ZENODO_JSON_LIMIT = 4 * 1024**2
_ZENODO_ID = re.compile(r"[0-9]{1,20}")
_REMOTE_CHECKSUM = re.compile(r"(?:md5:[0-9a-f]{32}|sha256:[0-9a-f]{64})")
_FIGSHARE_API = "https://api.figshare.com/v2/articles"
_FIGSHARE_ID = re.compile(r"[1-9][0-9]{0,19}")
_FIGSHARE_HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)*figshare\.com")
_FIGSHARE_R2_HOST = "44c1cec316ec56bca76dfd65d2882b20.r2.cloudflarestorage.com"
_FIGSHARE_R2_BUCKET = "figshare-com-storage"
_FIGSHARE_S3_BUCKET = re.compile(r"pfigshare-u-files|pstorage-[a-z0-9-]+")
_FIGSHARE_S3_ENDPOINTS = {"s3-eu-west-1.amazonaws.com", "s3.eu-west-1.amazonaws.com", "s3.amazonaws.com"}
_FIGSHARE_DATASET_TYPE = 3
_FIGSHARE_PAGE_SIZE = 20
_FIGSHARE_MAX_PAGES = 4
_FIGSHARE_MAX_FILES = 100
_FIGSHARE_JSON_LIMIT = 4 * 1024**2
_LOGGER = logging.getLogger(__name__)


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
class _RemoteFile:
    name: str
    url: str
    size: int
    checksum: str | None

    @classmethod
    def from_metadata(
        cls, raw: dict[str, Any], query: DiscoveryQuery, *, source: str, check_url: Callable[[str], None],
    ) -> _RemoteFile:
        name = raw.get("name")
        if not isinstance(name, str):
            raise DatasetAdmissionError(f"{source} file has no filename")
        check_remote_filename(name)
        check_extension(Path(name), query.allowed_extensions)
        size = raw.get("size")
        if type(size) is not int or not 0 <= size <= query.max_file_size_bytes:
            raise DatasetAdmissionError(f"{source} declared file size is missing or exceeds the configured limit")
        url = raw.get("url")
        if not isinstance(url, str):
            raise DatasetAdmissionError(f"{source} file has no download URL")
        check_url(url)
        checksum = raw.get("checksum")
        if checksum is not None:
            if not isinstance(checksum, str) or not _REMOTE_CHECKSUM.fullmatch(checksum.lower()):
                raise DatasetAdmissionError(f"{source} file checksum has an unsupported format")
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
        self._transport = transport
        self._sleep = sleep

    def _allowed_license(self, value: str, query: DiscoveryQuery) -> str | None:
        if self.allowed_licenses is not None and not license_allowed(value, self.allowed_licenses):
            return None
        return next(
            (normalize_license_id(lic) for lic in query.allowed_licenses if license_allowed(value, (lic,))), None,
        )

    def _get_json(self, url: str, transport: Transport) -> dict[str, Any]:
        raw = request_zenodo(
            url, "application/json", transport, self.timeout_sec, self._sleep,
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
        with transport_session(self._transport) as transport:
            return self._search(query, transport)

    def _search(self, query: DiscoveryQuery, transport: Transport) -> list[DatasetCandidate]:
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
            document = self._get_json(f"{ZENODO_API}?{params}", transport)
            hits = _mapping(document.get("hits")).get("hits")
            if not isinstance(hits, list):
                raise ZenodoRequestError("Zenodo response is missing the record list")
            for hit in hits:
                candidate = self._candidate(_mapping(hit), query, seen, transport)
                if candidate is not None:
                    candidates.append(candidate)
                    seen.add(candidate.external_id)
                    if len(candidates) == query.max_results:
                        return candidates
            if not hits or not _mapping(document.get("links")).get("next"):
                break
        return candidates

    def _candidate(
        self, record: dict[str, Any], query: DiscoveryQuery, seen: set[str], transport: Transport,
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

        files = self._candidate_files(record, record_id, query, transport)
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

    def _candidate_files(
        self, record: dict[str, Any], record_id: str, query: DiscoveryQuery, transport: Transport,
    ) -> list[_RemoteFile]:
        raw_files = record.get("files")
        if not isinstance(raw_files, list):
            files_metadata = _mapping(raw_files)
            if files_metadata.get("enabled") is False:
                return []
            raw_files = files_metadata.get("entries")
            if raw_files is None and (files_metadata.get("enabled") or _mapping(record.get("links")).get("files")):
                raw_files = self._get_json(f"{ZENODO_API}/{record_id}/files", transport).get("entries")
        if isinstance(raw_files, dict):
            raw_files = [{**_mapping(file), "key": name} for name, file in raw_files.items()]
        if not isinstance(raw_files, list) or len(raw_files) > _ZENODO_FILE_LIMIT:
            return []
        eligible: dict[str, _RemoteFile] = {}
        for item in raw_files:
            raw = _mapping(item)
            links = _mapping(raw.get("links"))
            try:
                file = _RemoteFile.from_metadata({
                    "name": raw.get("key") or raw.get("filename"),
                    "url": links.get("content") or links.get("download") or links.get("self"),
                    "size": raw.get("size"),
                    "checksum": raw.get("checksum"),
                }, query, source="Zenodo", check_url=check_zenodo_url)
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
        files = [
            _RemoteFile.from_metadata(_mapping(file), query, source="Zenodo", check_url=check_zenodo_url)
            for file in raw_files
        ]
        with transport_session(self._transport) as transport:
            return _stage_remote_files(
                candidate, staging_dir, files, source="Zenodo",
                download=lambda file, target: self._download(file, target, query.max_file_size_bytes, transport),
            )

    def _download(self, file: _RemoteFile, target: Path, max_bytes: int, transport: Transport) -> str:
        return request_zenodo(
            file.url, "*/*", transport, self.timeout_sec, self._sleep,
            lambda response, deadline: _write_remote_download(
                file, target, bounded_chunks(response, deadline, max_bytes), source="Zenodo",
            ),
        )


def _stage_remote_files(
    candidate: DatasetCandidate, staging_dir: Path, files: list[_RemoteFile], *,
    source: str, download: Callable[[_RemoteFile, Path], str],
) -> list[Path]:
    if [file.name for file in files] != candidate.files or len(set(candidate.files)) != len(files):
        raise SecurityViolationError(f"{source} file identifiers differ from the candidate")
    if candidate.sha256 and len(files) != 1:
        raise DatasetAdmissionError(f"A record SHA-256 requires a single {source} file")

    root = prepare_staging_root(staging_dir)
    paths: list[Path] = []
    digests: dict[str, str] = {}
    with staged_batch(root, f"{candidate.source}-{candidate.external_id}-") as (pending, published):
        for index, file in enumerate(files, start=1):
            # The upstream key is metadata only. Each payload has a separate task input directory.
            relative = Path(f"file-{index}") / f"data{Path(file.name).suffix.lower()}"
            target = pending / relative
            target.parent.mkdir()
            digest = download(file, target)
            if candidate.sha256 is not None and candidate.sha256 != digest:
                raise DatasetAdmissionError(f"{source} payload does not match the candidate SHA-256")
            digests[file.name] = digest
            paths.append(published / relative)
    candidate.metadata["file_sha256"] = digests
    if len(files) == 1:
        candidate.sha256 = digests[files[0].name]
    return paths


def _write_remote_download(file: _RemoteFile, target: Path, chunks: Iterable[bytes], *, source: str) -> str:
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
                raise DatasetAdmissionError(f"{source} payload size does not match the declared file size")
            if file.checksum:
                verified = f"md5:{md5.hexdigest()}" if md5 is not None else f"sha256:{sha256.hexdigest()}"
                if verified != file.checksum:
                    raise DatasetAdmissionError(f"{source} payload does not match the remote checksum")
            output.flush()
            os.fsync(output.fileno())
        complete = True
    finally:
        if not complete:
            target.unlink(missing_ok=True)
    return sha256.hexdigest()


def _figshare_url(url: str) -> SplitResult:
    check_url_text(url, "Figshare")
    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise SecurityViolationError("Malformed Figshare URL") from exc
    host = parsed.hostname
    if parsed.scheme != "https" or not host or parsed.netloc.lower() not in {host, f"{host}:443"}:
        raise SecurityViolationError("Figshare URL must use HTTPS on an approved host")
    return parsed


def _check_figshare_api(url: str, _redirected: bool) -> None:
    parsed = _figshare_url(url)
    if parsed.hostname != "api.figshare.com" or not re.fullmatch(r"/v2/articles/(?:search|[1-9][0-9]{0,19})", parsed.path):
        raise SecurityViolationError("Figshare API URL is outside the public articles endpoint")


def _check_figshare_redirect_location(location: str) -> None:
    # Check the original path before urljoin can normalize relative dot segments.
    if any(unquote(part) in {".", ".."} for part in urlsplit(location).path.split("/")):
        raise SecurityViolationError("Figshare redirect contains an unsafe storage path")


def _check_figshare_download(url: str, redirected: bool = False) -> None:
    parsed = _figshare_url(url)
    host = parsed.hostname or ""
    if _FIGSHARE_HOST.fullmatch(host):
        return
    if redirected:
        path = parsed.path.removeprefix("/")
        segments = [unquote(part) for part in path.split("/")]
        if any(not part or part in {".", ".."} or any(char in part for char in "/\\%")
               or any(ord(char) < 32 or ord(char) == 127 for char in part) for part in segments):
            raise SecurityViolationError("Figshare redirect contains an unsafe storage path")
        bucket, _, key = path.partition("/")
        if host == _FIGSHARE_R2_HOST and bucket == _FIGSHARE_R2_BUCKET and key:
            return
        # Approve the bucket as well as the AWS endpoint for both addressing styles.
        if host in _FIGSHARE_S3_ENDPOINTS and _FIGSHARE_S3_BUCKET.fullmatch(bucket) and key:
            return
        bucket, _, endpoint = host.partition(".")
        if endpoint in _FIGSHARE_S3_ENDPOINTS and _FIGSHARE_S3_BUCKET.fullmatch(bucket):
            return
    raise SecurityViolationError("Figshare download URL is outside the approved hosts or storage buckets")


def _is_figshare_dataset(article: dict[str, Any]) -> bool:
    type_id = article.get("defined_type", _FIGSHARE_DATASET_TYPE)
    type_name = _text(article.get("defined_type_name"))
    return str(type_id) == str(_FIGSHARE_DATASET_TYPE) and (not type_name or type_name.casefold() == "dataset")


class FigshareSource(BaseDatasetSource):
    """Search public Figshare v2 dataset records and stage their direct file downloads."""

    source_name = "figshare"

    def __init__(
        self, timeout_sec: float = 30.0, allowed_licenses: Iterable[str] | None = None, *,
        transport: Transport | None = None, sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(timeout_sec) or timeout_sec <= 0:
            raise ValueError("Figshare timeout must be finite and positive")
        self.timeout_sec = timeout_sec
        self.allowed_licenses = tuple(allowed_licenses) if allowed_licenses is not None else DEFAULT_LICENSES
        self._transport = transport
        self._sleep = sleep

    def _json(self, url: str, transport: Transport, *, body: dict[str, Any] | None = None) -> Any:
        raw = request_dataset(
            url, "application/json", transport, self.timeout_sec, self._sleep,
            lambda response, deadline: b"".join(http_chunks(response, deadline, _FIGSHARE_JSON_LIMIT, source="Figshare")),
            source="Figshare", check_url=_check_figshare_api, max_redirects=0,
            json_body=None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8"),
        )
        try:
            return json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise DatasetRequestError("Figshare returned invalid JSON metadata") from exc

    def _allowed_license(self, value: str, query: DiscoveryQuery) -> str | None:
        licenses = (DEFAULT_LICENSES, self.allowed_licenses, query.allowed_licenses)
        return normalize_license_id(value) if all(license_allowed(value, allowed) for allowed in licenses) else None

    def search(self, query: DiscoveryQuery) -> list[DatasetCandidate]:
        with transport_session(self._transport) as transport:
            return self._search(query, transport)

    def _search(self, query: DiscoveryQuery, transport: Transport) -> list[DatasetCandidate]:
        search_for = " ".join(query.keywords) if query.keywords else (query.domain if query.domain != "general" else "")
        candidates: list[DatasetCandidate] = []
        seen: set[str] = set()
        detail_failures = successful_details = 0
        last_detail_error: TransientDatasetRequestError | None = None
        # The page width and page count bound unique detail lookups even when no candidate qualifies.
        for page in range(1, _FIGSHARE_MAX_PAGES + 1):
            try:
                hits = self._json(f"{_FIGSHARE_API}/search", transport, body={
                    "search_for": search_for, "page_size": _FIGSHARE_PAGE_SIZE,
                    "page": page, "item_type": _FIGSHARE_DATASET_TYPE,
                })
            except TransientDatasetRequestError:
                if not candidates:
                    raise
                _LOGGER.warning("Figshare stopped at search page %d after a transient failure", page)
                break
            if not isinstance(hits, list) or len(hits) > _FIGSHARE_PAGE_SIZE:
                raise DatasetRequestError("Figshare returned an invalid article list")
            for raw_hit in hits:
                hit = _mapping(raw_hit)
                article_id = str(hit.get("id", ""))
                if not _FIGSHARE_ID.fullmatch(article_id) or article_id in seen or not _is_figshare_dataset(hit):
                    continue
                seen.add(article_id)
                try:
                    document = self._json(f"{_FIGSHARE_API}/{article_id}", transport)
                except TransientDatasetRequestError as exc:
                    detail_failures += 1
                    last_detail_error = exc
                    continue
                successful_details += 1
                if candidate := self._candidate(document, article_id, query):
                    candidates.append(candidate)
                    if len(candidates) == query.max_results:
                        break
            if len(candidates) == query.max_results or len(hits) < _FIGSHARE_PAGE_SIZE:
                break
        if detail_failures:
            if not successful_details:
                raise DatasetRequestError(
                    f"Figshare could not fetch any of {detail_failures} article details after transient failures",
                ) from last_detail_error
            _LOGGER.warning("Figshare skipped %d article detail(s) after transient failures", detail_failures)
        return candidates

    def _candidate(self, document: Any, article_id: str, query: DiscoveryQuery) -> DatasetCandidate | None:
        article = _mapping(document)
        title = _text(article.get("title"))
        if str(article.get("id")) != article_id or not title:
            return None
        if article.get("is_public", True) is not True or any(
            article.get(flag) for flag in ("is_embargoed", "is_link_only", "is_confidential")
        ):
            return None
        if not _is_figshare_dataset(article):
            return None
        license_meta = article.get("license")
        license_text = _text(license_meta) or _text(_mapping(license_meta).get("name"))
        if not license_text or not (license_id := self._allowed_license(license_text, query)):
            return None
        url = _text(article.get("url_public_html")) or f"https://figshare.com/articles/dataset/{article_id}"
        try:
            _check_figshare_download(url)
        except SecurityViolationError:
            return None
        files = self._candidate_files(article.get("files"), query)
        if not files:
            return None
        return DatasetCandidate(
            source=self.source_name, external_id=article_id, title=title, url=url, license=license_id,
            files=[file.name for file in files], metadata={
                "doi": _text(article.get("doi")), "publication_date": _text(article.get("published_date")),
                "files": [asdict(file) for file in files], "query": query.model_dump(mode="json"),
            },
        )

    @staticmethod
    def _candidate_files(raw_files: Any, query: DiscoveryQuery) -> list[_RemoteFile]:
        if not isinstance(raw_files, list) or len(raw_files) > _FIGSHARE_MAX_FILES:
            return []
        files: dict[str, _RemoteFile] = {}
        for raw in raw_files:
            file = _mapping(raw)
            if file.get("is_link_only", False) is not False:
                continue
            digest = file.get("computed_md5")
            if digest in (None, ""):
                digest = file.get("supplied_md5")
            try:
                parsed = _RemoteFile.from_metadata({
                    "name": file.get("name"), "url": file.get("download_url") or file.get("downloadUrl"),
                    "size": file.get("size"),
                    "checksum": None if digest in (None, "") else f"md5:{digest}",
                }, query, source="Figshare", check_url=_check_figshare_download)
            except (DatasetAdmissionError, SecurityViolationError):
                continue
            files.setdefault(parsed.name, parsed)
        return list(files.values())

    def fetch(self, candidate: DatasetCandidate, staging_dir: Path) -> list[Path]:
        if candidate.source != self.source_name or not _FIGSHARE_ID.fullmatch(candidate.external_id):
            raise SecurityViolationError("Invalid Figshare article identifier")
        _check_figshare_download(candidate.url)
        query = DiscoveryQuery.model_validate(candidate.metadata.get("query", {"keywords": []}))
        if not self._allowed_license(candidate.license, query):
            raise DatasetAdmissionError("Figshare license is outside the allowlist")
        raw_files = candidate.metadata.get("files")
        if not isinstance(raw_files, list) or not 1 <= len(raw_files) <= _FIGSHARE_MAX_FILES:
            raise DatasetAdmissionError("Invalid Figshare file manifest")
        files = [
            _RemoteFile.from_metadata(_mapping(raw), query, source="Figshare", check_url=_check_figshare_download)
            for raw in raw_files
        ]
        with transport_session(self._transport) as transport:
            return _stage_remote_files(
                candidate, staging_dir, files, source="Figshare",
                download=lambda file, target: self._download(file, target, query.max_file_size_bytes, transport),
            )

    def _download(self, file: _RemoteFile, target: Path, max_bytes: int, transport: Transport) -> str:
        return request_dataset(
            file.url, "*/*", transport, self.timeout_sec, self._sleep,
            lambda response, deadline: _write_remote_download(
                file, target, http_chunks(response, deadline, max_bytes, source="Figshare"), source="Figshare",
            ),
            source="Figshare", check_url=_check_figshare_download, max_redirects=5,
            check_location=_check_figshare_redirect_location,
        )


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
