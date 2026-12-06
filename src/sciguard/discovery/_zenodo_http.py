"""Bounded HTTPS transport for Zenodo public discovery."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from typing import Protocol
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from ..kernel.schemas import SecurityViolationError
from ._files import DatasetAdmissionError

ZENODO_API = "https://zenodo.org/api/records"
_USER_AGENT = "SciGuard-Discovery/0.1"
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_MAX_REDIRECTS = 3
_MAX_RETRIES = 2
_MAX_RETRY_DELAY = 5.0
_CHUNK_BYTES = 64 * 1024


class ZenodoRequestError(DatasetAdmissionError):
    """A Zenodo request could not be completed within the configured limits."""


class _Response(Protocol):
    status: int
    headers: Mapping[str, str]

    def read(self, size: int) -> bytes: ...

    def close(self) -> None: ...


Transport = Callable[[Request, float], _Response]


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl) -> None:
        return None


def urllib_transport() -> Transport:
    """Open direct HTTPS requests with certificate verification and explicit redirect handling."""
    opener = build_opener(ProxyHandler({}), _NoRedirect())

    def get(request: Request, timeout: float) -> _Response:
        try:
            return opener.open(request, timeout=timeout)
        except HTTPError as exc:
            return exc

    return get


def _check_url_text(value: str) -> None:
    if not value or len(value) > 4096 or any(not 33 <= ord(char) <= 126 or char in "\\#" for char in value):
        raise SecurityViolationError("Malformed Zenodo URL")


def check_zenodo_url(url: str) -> None:
    """Allow exactly the Zenodo public HTTPS origin and its default port."""
    _check_url_text(url)
    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise SecurityViolationError("Malformed Zenodo URL") from exc
    if parsed.scheme != "https" or parsed.netloc.lower() not in {"zenodo.org", "zenodo.org:443"}:
        raise SecurityViolationError("Zenodo URL must use HTTPS on zenodo.org")


def _retry_delay(header: str | None, retries: int) -> float:
    if header and header.isascii() and header.isdecimal():
        # A huge decimal exceeds the retry budget without requiring arbitrary-size conversion.
        digits = header.lstrip("0")
        return float(digits or "0") if len(digits) <= 2 else _MAX_RETRY_DELAY + 1
    if header:
        try:
            until = parsedate_to_datetime(header)
            if until.tzinfo is None:
                until = until.replace(tzinfo=UTC)
            return max(0.0, (until - datetime.now(UTC)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            pass
    return float(2**retries)


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ZenodoRequestError("Zenodo request timed out")
    return remaining


@contextmanager
def zenodo_response(
    url: str, accept: str, transport: Transport, timeout: float, sleep: Callable[[float], None],
) -> Iterator[tuple[_Response, float]]:
    deadline = time.monotonic() + timeout
    retries = redirects = 0
    while True:
        check_zenodo_url(url)
        request = Request(url, headers={
            "User-Agent": _USER_AGENT, "Accept": accept, "Accept-Encoding": "identity",
        })
        try:
            response = transport(request, _remaining(deadline))
        except TimeoutError as exc:
            raise ZenodoRequestError("Zenodo request timed out") from exc
        except (OSError, HTTPException) as exc:
            if isinstance(getattr(exc, "reason", None), TimeoutError):
                raise ZenodoRequestError("Zenodo request timed out") from exc
            raise ZenodoRequestError("Zenodo connection failed") from exc

        with closing(response):
            status = response.status
            if status == 200:
                _remaining(deadline)
                if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise ZenodoRequestError("Zenodo response used unsupported content encoding")
                yield response, deadline
                return
            if status in _REDIRECT_STATUSES:
                location = response.headers.get("Location")
                if redirects >= _MAX_REDIRECTS or not location:
                    raise SecurityViolationError("Zenodo redirect limit exceeded or missing Location")
                _check_url_text(location)
                url = urljoin(url, location)
                redirects += 1
                continue
            if retries >= _MAX_RETRIES or not (status == 429 or 500 <= status <= 599):
                raise ZenodoRequestError(f"Zenodo returned HTTP {status}")
            delay = _retry_delay(response.headers.get("Retry-After"), retries)
        if delay > _MAX_RETRY_DELAY or delay >= _remaining(deadline):
            raise ZenodoRequestError(f"Zenodo returned HTTP {status} with a retry delay outside the wait budget")
        retries += 1
        sleep(delay)


def bounded_chunks(response: _Response, deadline: float, max_bytes: int) -> Iterator[bytes]:
    """Read at most one byte beyond the limit to detect an oversized response."""
    reader = getattr(response, "read1", response.read)
    remaining_bytes = max_bytes
    while True:
        _remaining(deadline)
        try:
            chunk = reader(min(_CHUNK_BYTES, remaining_bytes + 1))
        except TimeoutError as exc:
            raise ZenodoRequestError("Zenodo response timed out") from exc
        except (OSError, HTTPException) as exc:
            raise ZenodoRequestError("Zenodo response was interrupted") from exc
        _remaining(deadline)
        if not chunk:
            return
        remaining_bytes -= len(chunk)
        if remaining_bytes < 0:
            raise DatasetAdmissionError("Zenodo response exceeds the configured size limit")
        yield chunk
