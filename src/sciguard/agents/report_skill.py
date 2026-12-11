"""Read the leading report skill contract without a YAML dependency."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..kernel.config import resolve_safe_task_child
from ..kernel.schemas import SciGuardError, SecurityViolationError
from ..reporting.schemas import REPORT_CONTRACT_VERSION

_HEADER_KEY = r"""(?:[A-Za-z_][A-Za-z0-9_-]*|'[A-Za-z_][A-Za-z0-9_-]*'|"[A-Za-z_][A-Za-z0-9_-]*")"""
_BARE_CONTRACT = re.compile(r"""^[ \t]*(['"]?)report_contract\1[ \t]*:""")
_HEADER_ENTRY = re.compile(
    rf"""(?P<key>{_HEADER_KEY})[ \t]*:(?:[ \t]+(?P<value>.*)|$)"""
)
_QUOTED_VALUE = re.compile(r"""(?P<value>'(?:[^']|'')*'|"(?:[^"\\]|\\.)*")(?:[ \t]+\#.*)?""")


class SkillPromptContractError(SciGuardError):
    def __init__(self, skill_version: str, file_path: Path, reason: str, line: int | None = None):
        self.skill_version = skill_version
        self.file_path = file_path
        self.reason = reason
        self.line = line
        location = f"{file_path}:{line}" if line is not None else str(file_path)
        super().__init__(f"Report skill {skill_version!r} at {location}: {reason}")


def _scalar(value: str) -> str:
    value = value.strip()
    if value.startswith(("'", '"')):
        match = _QUOTED_VALUE.fullmatch(value)
        if not match:
            raise ValueError("invalid quoted front-matter value")
        quoted = match["value"]
        return quoted[1:-1].replace("''", "'") if quoted.startswith("'") else json.loads(quoted)
    value = re.split(r"(?:^|[ \t]+)#", value, maxsplit=1)[0].rstrip()
    if value.startswith(("[", "{", "]", "}", "|", ">", "!", "&", "*", "@", "`")) or re.search(r":(?:\s|$)", value):
        raise ValueError("report skill front matter supports flat YAML scalar entries")
    return value


def load_report_guidance(skills_dir: Path, version: str, filename: str) -> str | None:
    """Return the trimmed contract body, or None for a readable skill without a declaration."""
    path = (skills_dir / version / filename).absolute()
    try:
        directory = resolve_safe_task_child(skills_dir, version, kind="skill version")
        skill_file = resolve_safe_task_child(directory, filename, kind="report skill file")
        text = skill_file.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeError, SecurityViolationError) as exc:
        raise SkillPromptContractError(version, path, f"cannot read skill as UTF-8: {exc}") from exc

    lines = text.splitlines(keepends=True)
    first = lines[0].rstrip("\r\n") if lines else ""
    if first != "---":
        if _BARE_CONTRACT.match(first):
            raise SkillPromptContractError(version, path, "report_contract requires leading front matter", 1)
        return None
    end = next((index for index in range(1, len(lines)) if lines[index].rstrip("\r\n") == "---"), None)
    if end is None:
        raise SkillPromptContractError(version, path, "unclosed front matter", 1)

    fields = {}
    for line_number, raw in enumerate(lines[1:end], 2):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        entry = _HEADER_ENTRY.fullmatch(raw.rstrip("\r\n"))
        if not entry:
            raise SkillPromptContractError(version, path, "expected a top-level YAML key and scalar", line_number)
        key = entry["key"].strip("'\"")
        if key in fields:
            raise SkillPromptContractError(version, path, f"duplicate front-matter key {key!r}", line_number)
        try:
            fields[key] = (_scalar(entry["value"] or ""), line_number)
        except ValueError as exc:
            raise SkillPromptContractError(version, path, str(exc), line_number) from exc

    if "report_contract" not in fields:
        return None
    contract, line_number = fields["report_contract"]
    if contract != REPORT_CONTRACT_VERSION:
        raise SkillPromptContractError(version, path, f"unsupported report_contract {contract!r}", line_number)
    guidance = "".join(lines[end + 1:]).strip()
    if not guidance:
        raise SkillPromptContractError(version, path, "report skill guidance is empty", end + 2)
    return guidance
