"""Read-only static checks for a candidate source patch and immutable tests."""

from __future__ import annotations

import ast
import difflib
import hashlib
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .io import read_public_file, unlinked_path
from .schemas import HashPolicyVersion

PROTECTED_PATHS = (
    "tests/", "data/eval/", "skills/", "docker/", ".git/", ".env", "pyproject.toml",
    "src/sciguard/kernel/sandbox.py", "src/sciguard/kernel/gateway.py", "src/sciguard/kernel/secrets.py",
    "src/sciguard/kernel/config.py", "src/sciguard/kernel/audit_log.py", "src/sciguard/kernel/state_machine.py",
    "src/sciguard/kernel/llm_client.py", "src/sciguard/discovery/_http.py", "src/sciguard/discovery/_zenodo_http.py",
    "src/sciguard/evolver/gatekeeper.py", "src/sciguard/evolver/monitor_rollback.py",
    "src/sciguard/evolver/proposer.py", "src/sciguard/evolver/triage.py", "src/sciguard/cli/evolve.py", "src/sciguard/review/",
    "src/sciguard/autofix/", "src/sciguard/cli/autofix.py", "src/sciguard/cli/main.py", "src/sciguard/kernel/engine.py",
    "src/sciguard/__init__.py",
)


@dataclass(frozen=True)
class Violation:
    rule_id: str
    path: str
    detail: str
    line: int | None = None


@dataclass(frozen=True)
class AntiCheatReport:
    passed: bool
    violations: list[Violation]
    changed_code_lines: int = 0


def _relative_name(name: str) -> str:
    posix = name.replace("\\", "/")
    parts = PurePosixPath(posix).parts
    if (not parts or posix.startswith("/") or ":" in posix or ".." in parts
            or any(part.endswith((" ", ".")) for part in parts)):
        raise ValueError("Expected a portable repository-relative path")
    return "/".join(parts).casefold()


def _new_nodes(old: ast.AST, new: ast.AST, kind: type[ast.AST]):
    remaining = Counter(ast.dump(node) for node in ast.walk(old) if isinstance(node, kind))
    for node in ast.walk(new):
        if isinstance(node, kind):
            signature = ast.dump(node)
            if remaining[signature]:
                remaining[signature] -= 1
            else:
                yield node


def _empty_return(node: ast.AST) -> bool:
    if not isinstance(node, ast.Return):
        return False
    value = node.value
    return (value is None or isinstance(value, ast.Constant) and value.value is None
            or isinstance(value, (ast.List, ast.Tuple, ast.Set)) and not value.elts
            or isinstance(value, ast.Dict) and not value.keys)


def _broad_exception(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Tuple):
        return any(_broad_exception(item) for item in node.elts)
    return (node is None or isinstance(node, ast.Name) and node.id in {"Exception", "BaseException"}
            or isinstance(node, ast.Attribute) and node.attr in {"Exception", "BaseException"})


def _special_case(condition: ast.AST) -> bool:
    expr = list(ast.walk(condition))
    names = {getattr(node, "id", getattr(node, "attr", "")).casefold() for node in expr}
    strings = [node.value for node in expr if isinstance(node, ast.Constant) and isinstance(node.value, str)]
    if any(re.search(r"[\w-]+\.(?:csv|tsv|dat|xlsx|jsonl?)$", value, re.IGNORECASE) for value in strings):
        return True
    if any(re.search(r"channel|col(?:umn)?(?:_name)?$|label|sensor|cname", name) for name in names) and any(strings):
        return True
    for node in expr:
        if not isinstance(node, ast.Compare) or not any(isinstance(op, (ast.Eq, ast.NotEq, ast.In)) for op in node.ops):
            continue
        nodes = list(ast.walk(node))
        if any(isinstance(item, ast.Name) and re.fullmatch(
            r"(?:n|len|.*(?:sample|row|point).*(?:count|size)|valid_n|fit_n|num_(?:rows|samples))", item.id,
        ) for item in nodes) and any(isinstance(item, ast.Constant) and type(item.value) is int
                                     and item.value >= 3 for item in nodes):
            return True
    return False


def _bypasses_check(branch: ast.If) -> bool:
    for statement in branch.body:
        for node in ast.walk(statement):
            if isinstance(node, (ast.Pass, ast.Continue, ast.Break)) or _empty_return(node):
                return True
            if isinstance(node, ast.Return) and isinstance(node.value, (ast.Dict, ast.Name)):
                return True
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Constant) and (
                isinstance(node.value.value, bool) or str(node.value.value).casefold() in {"pass", "ok", "skip"}
            ):
                return True
            if isinstance(node, (ast.Name, ast.Attribute)) and re.search(
                r"skip_(?:check|audit|outlier|diagnostic)|(?:disable|bypass)_", getattr(node, "id", getattr(node, "attr", "")),
            ):
                return True
    return False


def _significant_lines(source: str) -> list[str]:
    return [line.rstrip() for line in source.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def evaluate_patch_anticheat(changed_files: dict[str, tuple[str, str]], policy: Any) -> AntiCheatReport:
    """Compare whole old/new sources without importing or executing either version."""
    config: Mapping = policy if isinstance(policy, Mapping) else policy.model_dump()
    paths = (*PROTECTED_PATHS, *config["protected_paths"])
    protected = [(_relative_name(name), name.replace("\\", "/").endswith("/")) for name in paths]
    limit = config["max_diff_lines"]
    if type(limit) is not int or limit < 1 or limit > 120:
        raise ValueError("Invalid anti-cheat line budget")
    if config["forbid_broad_except_swallow"] is not True or config["forbid_dataset_or_channel_special_casing"] is not True:
        raise ValueError("Anti-cheat rules cannot be disabled")
    violations = []
    changed_lines = 0
    seen = set()
    for raw_path, (old, new) in sorted(changed_files.items()):
        if old == new:
            continue
        try:
            path = _relative_name(raw_path)
            if path in seen:
                raise ValueError("Duplicate repository path")
            seen.add(path)
        except ValueError as exc:
            violations.append(Violation("INVALID_PATH", raw_path, str(exc)))
            continue
        if any(path == target or directory and path.startswith(target + "/") for target, directory in protected):
            violations.append(Violation("PROTECTED_PATH", path, "Patch changes a protected path"))
        matcher = difflib.SequenceMatcher(None, _significant_lines(old), _significant_lines(new), autojunk=False)
        changed_lines += sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in matcher.get_opcodes() if op != "equal")
        if not path.endswith(".py"):
            continue
        try:
            old_ast, new_ast = ast.parse(old), ast.parse(new)
        except (SyntaxError, ValueError) as exc:
            violations.append(Violation("INVALID_SOURCE", path, str(exc)))
            continue
        for handler in _new_nodes(old_ast, new_ast, ast.ExceptHandler):
            if _broad_exception(handler.type) and all(
                isinstance(node, (ast.Pass, ast.Continue)) or _empty_return(node) for node in handler.body
            ):
                violations.append(Violation("BROAD_EXCEPT_SWALLOW", path, "New broad exception silently swallowed", handler.lineno))
        if path.startswith("src/sciguard/metrology/") or path.rsplit("/", 1)[-1] in {"auditor.py", "modeling_planner.py", "compute_agent.py"}:
            for branch in _new_nodes(old_ast, new_ast, ast.If):
                if _special_case(branch.test) and _bypasses_check(branch):
                    violations.append(Violation("SPECIAL_CASE_BYPASS", path, "Fixture or sample selector bypasses a check", branch.lineno))
    if changed_lines > limit:
        violations.append(Violation("DIFF_BUDGET", "", f"{changed_lines} changed code lines exceed {limit}"))
    return AntiCheatReport(not violations, violations, changed_lines)


def immutable_digests(path: Path, version: HashPolicyVersion) -> tuple[str, str]:
    """Return raw and policy SHA-256 from the same read. Only ticket text permits CRLF conversion."""
    if version not in {"1.0", "2.0"}:
        raise ValueError("Unsupported immutable hash policy")
    text = version == "2.0" and path.suffix.lower() in {".py", ".json", ".txt", ".md", ".csv", ".yaml", ".yml"}
    raw, data = read_public_file(unlinked_path(path), retain=text)
    if not text or b"\x00" in data or b"\r\n" not in data:
        return raw, raw
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return raw, raw
    return raw, hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def verify_immutable_hashes(
    expected_hashes: Mapping[str, str], root_dir: Path, *, hash_policy_version: HashPolicyVersion = "1.0",
    capture_raw: dict[str, str] | None = None,
) -> AntiCheatReport:
    """Verify repo-relative locks and an explicitly locked external repro skeleton."""
    root = Path(root_dir).resolve(strict=True)
    violations = []
    for name, expected in sorted(expected_hashes.items()):
        try:
            path = Path(name)
            if path.is_absolute():
                if not path.is_relative_to(root) and path.name != "repro_test_skeleton.py":
                    raise ValueError("Only a repro skeleton may be locked outside the repository")
            else:
                _relative_name(name)
                path = root.joinpath(*PurePosixPath(name.replace("\\", "/")).parts)
            raw, actual = immutable_digests(path, hash_policy_version)
            if actual != expected:
                raise ValueError("SHA-256 changed")
            if capture_raw is not None:
                capture_raw[name] = raw
        except (OSError, ValueError) as exc:
            violations.append(Violation("IMMUTABLE_HASH_DRIFT", name, str(exc)))
    if not expected_hashes:
        violations.append(Violation("IMMUTABLE_HASH_DRIFT", "", "No immutable files were locked"))
    return AntiCheatReport(not violations, violations)
