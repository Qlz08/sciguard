"""Shared boundary checks for local sources and staged payloads."""

from __future__ import annotations

import ntpath
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import BinaryIO

from ..kernel.schemas import SecurityViolationError


class DatasetAdmissionError(ValueError):
    """Dataset violates a static admission requirement."""


def license_allowed(license_id: str, allowed: list[str]) -> bool:
    return license_id.casefold() in {item.casefold() for item in allowed}


def check_extension(path: Path, allowed_extensions: list[str]) -> None:
    if path.suffix.lower().removeprefix(".") not in allowed_extensions:
        raise DatasetAdmissionError("File extension is outside the allowlist")


def _is_reserved(part: str) -> bool:
    if hasattr(ntpath, "isreserved"):
        return ntpath.isreserved(part)
    return PureWindowsPath(part).is_reserved()


def check_remote_filename(name: str) -> None:
    """Accept portable file keys with no directory, device, or stream syntax."""
    if (
        not name or len(name) > 255 or name != name.strip() or name.endswith(".") or ".." in name
        or any(ord(char) < 32 or ord(char) == 127 or char in '/\\:<>|?*"' for char in name)
        or _is_reserved(name)
    ):
        raise SecurityViolationError("Unsafe remote dataset filename")


def prepare_staging_root(staging_dir: Path) -> Path:
    root = staging_dir.absolute()
    if root.resolve() != root:
        raise SecurityViolationError("Staging directory must not traverse links")
    root.mkdir(parents=True, exist_ok=True)
    if root.resolve(strict=True) != root:
        raise SecurityViolationError("Staging directory changed")
    return root


@contextmanager
def staged_batch(root: Path, prefix: str) -> Iterator[tuple[Path, Path]]:
    """Publish a complete isolated group after all its files pass verification."""
    with TemporaryDirectory(prefix=f".{prefix}", dir=root) as directory:
        pending = Path(directory)
        published = root / pending.name.removeprefix(".")
        yield pending, published
        if root.resolve(strict=True) != root or os.path.lexists(published):
            raise SecurityViolationError("Staging destination changed")
        os.replace(pending, published)


def _file_state(root: Path, path: Path) -> tuple[Path, os.stat_result]:
    """Check components before following them and reject links and special files."""
    target = path if path.is_absolute() else root / path
    if not target.is_relative_to(root) or root.resolve(strict=True) != root:
        raise SecurityViolationError("Dataset path escapes the configured directory")
    parts = target.relative_to(root).parts
    if not parts or any(part == ".." or ":" in part or _is_reserved(part) for part in parts):
        raise SecurityViolationError("Unsafe dataset path component")
    current = root
    for part in parts:
        current /= part
        info = current.lstat()
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise SecurityViolationError("Dataset path contains a symbolic link or reparse point")
    if not stat.S_ISREG(info.st_mode):
        raise SecurityViolationError("Dataset payload must be a regular file")
    return target, info


@contextmanager
def open_dataset(root: Path, path: Path) -> Iterator[tuple[Path, BinaryIO, int]]:
    """Open one checked file and confirm its identity before reading bytes."""
    target, expected = _file_state(root, path)

    def opener(name: str, flags: int) -> int:
        return os.open(name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))

    with open(target, "rb", opener=opener) as stream:
        opened = os.fstat(stream.fileno())
        _, current = _file_state(root, target)
        if not os.path.samestat(opened, expected) or not os.path.samestat(opened, current):
            raise SecurityViolationError("Dataset file changed during open")
        yield target, stream, opened.st_size


def read_dataset(root: Path, path: Path, max_bytes: int) -> tuple[Path, bytes]:
    with open_dataset(root, path) as (target, stream, size):
        if size > max_bytes:
            raise DatasetAdmissionError("File size exceeds the configured limit")
        content = stream.read(size + 1)
        if len(content) != size:
            raise DatasetAdmissionError("Dataset file size changed during read")
    return target, content
