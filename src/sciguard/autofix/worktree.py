"""Own the temporary checkout, path boundaries, and verified patch commit."""

from __future__ import annotations

import os
import stat
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from ..kernel.config import validate_task_id
from ..review.anticheat import AntiCheatReport, Violation, _relative_name, verify_immutable_hashes
from ..review.io import read_public_file, unlinked_path
from .schemas import AutofixJobSpec

_RUNTIME_DIRS = {".pytest_cache", ".ruff_cache", "logs", "outputs"}
_IMPORT_GUARDS = {"sitecustomize", "usercustomize", "pytest", "_pytest", "ruff", "conftest"}


def run_command(argv: list[str], *, cwd: Path, timeout: float, **kwargs) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv, cwd=cwd, shell=False, timeout=timeout, capture_output=True,
        encoding="utf-8", errors="replace", check=False, **kwargs,
    )


def gate_environment(root: Path, scope: str) -> dict[str, str]:
    names = {
        "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR",
        "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "LANG", "LC_ALL",
        "DOCKER_CONFIG", "DOCKER_CONTEXT", "DOCKER_HOST", "XDG_RUNTIME_DIR",
    }
    return {key: value for key, value in os.environ.items() if key.upper() in names} | {
        "PYTHONPATH": str(root / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
        "SCIGUARD_AUTOFIX_SCOPE": scope,
    }


def git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_NO_LAZY_FETCH="1")
    result = run_command(
        ["git", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null", *args],
        cwd=root, timeout=60, env=env,
    )
    if check and result.returncode:
        raise RuntimeError(f"Git {args[0]} failed ({result.returncode}): {result.stderr.strip()}")
    return result


def _protected(name: str, paths: tuple[str, ...]) -> bool:
    return any(name == _relative_name(path) or (
        path.replace("\\", "/").endswith("/") and name.startswith(_relative_name(path) + "/")
    ) for path in paths)


def _linked(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def lock_protected(root: Path, repo: Path, spec: AutofixJobSpec) -> tuple[dict[str, str], AntiCheatReport]:
    """Hash a checkout's protected files and check the ticket's independently issued locks."""
    locks = {}
    for name in spec.ast_anticheat_policy.protected_paths:
        _relative_name(name)
        if root == repo and name.casefold() == ".env":
            # Preview observes the host checkout. Never read its live environment file.
            continue
        path = root / name.replace("\\", "/")
        if not path.exists() and not path.is_symlink():
            continue
        if _relative_name(name) == ".git" and root == repo:
            # Preview must not inspect the primary repository's Git metadata.
            continue
        candidates = path.rglob("*") if path.is_dir() and not _linked(path) else (path,)
        for item in candidates:
            if item.is_dir() and not _linked(item):
                continue
            key = item.relative_to(root).as_posix()
            if key not in locks:
                locks[key] = read_public_file(unlinked_path(item), retain=False)[0]

    ticket_locks = {}
    skeleton = spec.repro_test_skeleton_path
    for name, digest in spec.immutable_test_hashes.items():
        path = Path(name)
        source = path if path.is_absolute() else repo / name.replace("\\", "/")
        if source == skeleton:
            ticket_locks[str(skeleton)] = digest
        else:
            _relative_name(name)
            ticket_locks[name.replace("\\", "/")] = digest
    if skeleton is not None and str(skeleton) not in ticket_locks:
        raise ValueError("The defect ticket must lock its reproduction skeleton")
    if ticket_locks:
        # Only admission uses the ticket policy. Freeze this checkout's exact bytes for all later gates.
        verified = verify_immutable_hashes(
            ticket_locks, root, hash_policy_version=spec.hash_policy_version, capture_raw=locks,
        )
        if not verified.passed:
            return locks, verified
    return locks, verify_immutable_hashes(locks, root)


class RepairWorktree:
    def __init__(self, path: Path, branch: str, base: str):
        self.path = path
        self.branch = branch
        self.base = base
        self.kept = False
        self.accepted = False

    def patch(self, paths: tuple[str, ...], *, after_checks: bool = False) -> tuple[dict, list[Violation]]:
        """Check the whole worktree, including untracked and ignored new files."""
        root = self.path
        if (git(root, "rev-parse", "HEAD").stdout.strip() != self.base
                or git(root, "symbolic-ref", "--quiet", "HEAD", check=False).stdout.strip() != f"refs/heads/{self.branch}"
                or git(root, "diff", "--cached", "--quiet", self.base, "--", check=False).returncode
                or any(not item.startswith("H ") for item in git(root, "ls-files", "-v", "-z").stdout.split("\0") if item)):
            return {}, [Violation("GIT_STATE_CHANGED", "", "Fixer altered the worktree branch or index")]
        status = git(root, "status", "--porcelain=v1", "-z", "--no-renames",
                     "--untracked-files=all", "--ignored=matching")
        changed, violations = {}, []
        for entry in filter(None, status.stdout.split("\0")):
            name = entry[3:].rstrip("/")
            try:
                key = _relative_name(name)
                parts = key.split("/")
                if after_checks and entry.startswith("!! ") and parts[0] in _RUNTIME_DIRS:
                    continue
                if (_protected(key, paths) or not key.startswith("src/")
                        or parts[-1] in {".gitattributes", ".gitignore", ".gitmodules", "conftest.py"}
                        or Path(parts[1]).stem in _IMPORT_GUARDS):
                    violations.append(Violation("PROTECTED_PATH", name, "Patch changes a path outside writable source"))
                    continue
                path = root / name
                old = ""
                if not entry.startswith(("?? ", "!! ")):
                    old = git(root, "show", f"{self.base}:{name}").stdout
                new = "" if entry.startswith(" D ") else read_public_file(unlinked_path(path))[1].decode("utf-8")
                if "\0" in new or "\0" in old:
                    raise ValueError("Expected a text source file")
                changed[name] = (old, new.replace("\r\n", "\n"))
            except (OSError, ValueError) as exc:
                violations.append(Violation("INVALID_PATH", name, str(exc)))
        return changed, violations

    def commit(self, job_id: str, changed: dict) -> tuple[str, str]:
        # Literal pathspecs prevent source filenames from expanding the staging scope.
        git(self.path, "--literal-pathspecs", "add", "-f", "--", *changed)
        diff_stat = git(self.path, "diff", "--cached", "--stat", "--no-ext-diff", self.base, "--").stdout.strip()
        git(self.path, "-c", "user.name=SciGuard Autofix", "-c", "user.email=autofix@sciguard.invalid",
            "commit", "--no-gpg-sign", "-m", f"fix(autofix): resolve {job_id}")
        return git(self.path, "rev-parse", "HEAD").stdout.strip(), diff_stat


@contextmanager
def isolated_worktree(repo: Path, job_id: str):
    if Path(git(repo, "rev-parse", "--show-toplevel").stdout.strip()).resolve() != repo:
        raise ValueError("Autofix requires a repository root")
    base = git(repo, "rev-parse", "--verify", "HEAD^{commit}").stdout.strip()
    branch = f"autofix/{validate_task_id(job_id)}"
    # Branch creation is atomic. Never remove a branch that predated this run.
    git(repo, "branch", branch, base)
    tree = None
    registered = False
    gitfile: bytes | None = None
    try:
        path = Path(mkdtemp(prefix="sciguard_autofix_")).resolve()
        tree = RepairWorktree(path, branch, base)
        git(repo, "worktree", "add", "--checkout", str(path), branch)
        registered = True
        gitfile = read_public_file(path / ".git")[1]
        yield tree
    finally:
        if tree is None or not tree.kept:
            try:
                if tree is not None and tree.path.exists() and tree.path.resolve() != tree.path:
                    raise ValueError("Worktree root was replaced by a link")
                if tree is not None:
                    control = tree.path / ".git"
                    if gitfile is not None and tree.path.is_dir():
                        try:
                            current = read_public_file(unlinked_path(control))[1]
                        except (OSError, ValueError):
                            current = None
                        if current != gitfile:
                            # Restore the checkout's original Git pointer so Git can unregister it.
                            # Moving the damaged entry does not follow a link it may have become.
                            with TemporaryDirectory(dir=tree.path) as temporary:
                                scratch = Path(temporary)
                                if control.exists() or control.is_symlink():
                                    control.rename(scratch / "damaged")
                                control.write_bytes(gitfile)
                    if registered or control.is_file():
                        git(repo, "worktree", "remove", "--force", "--force", str(tree.path))
                    elif tree.path.is_dir():
                        tree.path.rmdir()
            finally:
                # A successful commit retains its branch even when the checkout is removed.
                if tree is None or not tree.accepted:
                    git(repo, "branch", "--delete", "--force", branch)
