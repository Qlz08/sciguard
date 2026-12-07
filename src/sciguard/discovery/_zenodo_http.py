"""Zenodo origin policy for public discovery."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from urllib.parse import urlsplit

from ..kernel.schemas import SecurityViolationError
from ._http import DatasetRequestError, Transport, _Response, _Result, check_url_text, request_dataset
from ._http import bounded_chunks as _bounded_chunks

ZENODO_API = "https://zenodo.org/api/records"


class ZenodoRequestError(DatasetRequestError):
    """A Zenodo request failed within the bounded transport."""


def check_zenodo_url(url: str, _redirected: bool = False) -> None:
    """Allow exactly the Zenodo public HTTPS origin and its default port."""
    check_url_text(url, "Zenodo")
    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise SecurityViolationError("Malformed Zenodo URL") from exc
    if parsed.scheme != "https" or parsed.netloc.lower() not in {"zenodo.org", "zenodo.org:443"}:
        raise SecurityViolationError("Zenodo URL must use HTTPS on zenodo.org")


def request_zenodo(
    url: str, accept: str, transport: Transport, timeout: float, sleep: Callable[[float], None],
    consume: Callable[[_Response, float], _Result],
) -> _Result:
    try:
        return request_dataset(url, accept, transport, timeout, sleep, consume,
                               source="Zenodo", check_url=check_zenodo_url, max_redirects=3)
    except DatasetRequestError as exc:
        raise ZenodoRequestError(str(exc)) from exc


def bounded_chunks(response: _Response, deadline: float, max_bytes: int) -> Iterator[bytes]:
    return _bounded_chunks(response, deadline, max_bytes, source="Zenodo")
