"""Path and file boundaries shared by review and ticket issuance."""

import hashlib
import os
import stat
from pathlib import Path

from ..kernel.config import PROJECT_ROOT
from ..reporting.schemas import REPORT_IR

PUBLIC_ARTIFACTS = (
    "compute_result.json", "analysis_plan.json", "report_draft.md", "normalized_dataset.csv",
    "row_mapping.json", "compute_script.py", "provenance.json", "fit_residuals.png", "standardized_residuals.png",
    "rule_bundle.json", REPORT_IR,
)


def unlinked_path(path: Path) -> Path:
    path = path.absolute()
    if path.anchor.startswith("\\\\") or ".." in path.parts or path.resolve() != path:
        raise ValueError(f"Expected a local path without links or traversal: {path}")
    return path


def _regular(info: os.stat_result) -> bool:
    return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1
            and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def read_public_file(path: Path, *, retain: bool = True) -> tuple[str, bytes]:
    """Read a regular non-linked file and bind the digest to the bytes inspected."""
    expected = path.lstat()
    if not _regular(expected):
        raise ValueError(f"Expected a regular, non-linked file: {path.name}")
    if any(part.casefold() == ".env" or part.casefold().startswith(".env.") for part in path.parts):
        raise ValueError("Environment files are outside the public input scope")
    with path.open("rb") as stream:
        actual = os.fstat(stream.fileno())
        if not _regular(actual) or not os.path.samestat(expected, actual):
            raise ValueError(f"File identity changed while opening {path.name}")
        if retain:
            data = stream.read()
            digest = hashlib.sha256(data).hexdigest()
        else:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            data = stream.read(33) if path.suffix.lower() == ".png" else b""
        final = os.fstat(stream.fileno())
        if (actual.st_size, actual.st_mtime_ns) != (final.st_size, final.st_mtime_ns):
            raise ValueError(f"File changed while reading {path.name}")
    return digest, data


def checked_output_path(path: Path, *, extra_protected: tuple[Path, ...] = ()) -> Path:
    dest = unlinked_path(path)
    protected = (PROJECT_ROOT / directory for directory in ("src", "tests", "skills", "data", ".git", ".venv"))
    if any(dest.is_relative_to(root.resolve()) for root in (*protected, *extra_protected)):
        raise ValueError(f"Output is inside a protected directory: {dest}")
    if any(part.casefold() == ".env" or part.casefold().startswith(".env.") for part in dest.parts):
        raise ValueError("An environment file cannot be an output")
    return dest
