"""Shared bounded HTTPS transport for public dataset adapters."""

from __future__ import annotations

import ssl
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from http.client import HTTPException, IncompleteRead
from typing import Protocol, TypeVar
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from ..kernel.schemas import SecurityViolationError
from ._files import DatasetAdmissionError

_USER_AGENT = "SciGuard-Discovery/0.1"
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_MAX_RETRIES = 3
_MAX_HTTP_RETRIES = 2
_MAX_RETRY_DELAY = 5.0
_CHUNK_BYTES = 64 * 1024


class DatasetRequestError(DatasetAdmissionError):
    """A dataset request could not be completed within the configured limits."""


class _TransientNetworkError(DatasetRequestError):
    """Network failure that can be retried from the start of the response."""


class _Response(Protocol):
    status: int
    headers: Mapping[str, str]

    def read(self, size: int) -> bytes: ...

    def close(self) -> None: ...


Transport = Callable[[Request, float], _Response]
_Result = TypeVar("_Result")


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


def check_url_text(value: str, source: str) -> None:
    if not value or len(value) > 4096 or any(not 33 <= ord(char) <= 126 or char in "\\#" for char in value):
        raise SecurityViolationError(f"Malformed {source} URL")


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


def _remaining(deadline: float, source: str) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise DatasetRequestError(f"{source} request timed out")
    return remaining


def _network_error(exc: OSError | HTTPException, message: str, source: str) -> DatasetRequestError:
    reason = exc.reason if isinstance(exc, URLError) else exc
    if isinstance(reason, TimeoutError):
        return _TransientNetworkError(f"{source} request timed out")
    if isinstance(reason, (ssl.SSLEOFError, ConnectionResetError, IncompleteRead)):
        return _TransientNetworkError(message)
    return DatasetRequestError(message)


def _connect(transport: Transport, request: Request, timeout: float, source: str) -> _Response:
    try:
        return transport(request, timeout)
    except (OSError, HTTPException) as exc:
        raise _network_error(exc, f"{source} connection failed", source) from exc


def request_dataset(
    url: str, accept: str, transport: Transport, timeout: float, sleep: Callable[[float], None],
    consume: Callable[[_Response, float], _Result],
    *,
    source: str,
    check_url: Callable[[str, bool], None],
    max_redirects: int,
    json_body: bytes | None = None,
    check_location: Callable[[str], None] | None = None,
) -> _Result:
    """Consume a response with one retry budget across status, connection, and body failures."""
    deadline = time.monotonic() + timeout
    retries = redirects = 0
    while True:
        check_url(url, redirects > 0)
        headers = {"User-Agent": _USER_AGENT, "Accept": accept, "Accept-Encoding": "identity"}
        if json_body is not None:
            headers["Content-Type"] = "application/json"
        request = Request(url, headers=headers, data=json_body)
        try:
            # Reserve part of the overall deadline so a socket timeout can leave room for retry.
            socket_timeout = min(_remaining(deadline, source), timeout / 2)
            with closing(_connect(transport, request, socket_timeout, source)) as response:
                status = response.status
                if status == 200:
                    _remaining(deadline, source)
                    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                        raise DatasetRequestError(f"{source} response used unsupported content encoding")
                    return consume(response, deadline)
                if status in _REDIRECT_STATUSES:
                    location = response.headers.get("Location")
                    if redirects >= max_redirects or not location:
                        raise SecurityViolationError(f"{source} redirect limit exceeded or missing Location")
                    if json_body is not None and status in {301, 302, 303}:
                        raise SecurityViolationError(f"{source} redirect would change the request method")
                    check_url_text(location, source)
                    try:
                        if check_location is not None:
                            check_location(location)
                        url = urljoin(url, location)
                    except ValueError as exc:
                        raise SecurityViolationError(f"Malformed {source} redirect URL") from exc
                    redirects += 1
                    continue
                failure = f"{source} returned HTTP {status}"
                if retries >= _MAX_HTTP_RETRIES or not (status == 429 or 500 <= status <= 599):
                    raise DatasetRequestError(failure)
                delay = _retry_delay(response.headers.get("Retry-After"), retries)
        except _TransientNetworkError as exc:
            if retries >= _MAX_RETRIES:
                raise
            failure = str(exc)
            delay = 0.25 * 2**retries
        if delay > _MAX_RETRY_DELAY or delay >= _remaining(deadline, source):
            raise DatasetRequestError(f"{failure} with a retry delay outside the wait budget")
        retries += 1
        sleep(delay)


def bounded_chunks(response: _Response, deadline: float, max_bytes: int, *, source: str) -> Iterator[bytes]:
    """Read at most one byte beyond the limit to detect an oversized response."""
    reader = getattr(response, "read1", response.read)
    remaining_bytes = max_bytes
    while True:
        _remaining(deadline, source)
        try:
            chunk = reader(min(_CHUNK_BYTES, remaining_bytes + 1))
        except (OSError, HTTPException) as exc:
            raise _network_error(exc, f"{source} response was interrupted", source) from exc
        _remaining(deadline, source)
        if not chunk:
            return
        remaining_bytes -= len(chunk)
        if remaining_bytes < 0:
            raise DatasetAdmissionError(f"{source} response exceeds the configured size limit")
        yield chunk
