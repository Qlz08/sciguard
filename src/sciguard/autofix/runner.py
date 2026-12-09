"""Subprocess boundary for the headless fixer and independent verification."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Protocol

from .intake import safe_excerpt
from .schemas import FixerResult
from .worktree import run_command


class FixerRunner(Protocol):
    def run(self, prompt: str, *, cwd: Path, timeout: int, scope: str) -> FixerResult: ...


def _usage(stdout: str) -> tuple[int | None, float | None]:
    tokens, cost = None, None
    for line in stdout.splitlines():
        if not line.lstrip().startswith("{"):
            continue
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            continue
        usage = event.get("usage", {})
        if not isinstance(usage, dict):
            continue
        total = usage.get("total_tokens", event.get("total_tokens"))
        if total is None:
            counts = [usage.get(key) for key in ("input_tokens", "output_tokens")]
            if all(type(value) is int and value >= 0 for value in counts):
                total = sum(counts)
        if type(total) is int and total >= 0:
            tokens = total
        for data in (usage, event):
            for key in ("total_cost_usd", "estimated_cost_usd", "cost_usd"):
                value = data.get(key)
                if type(value) in {float, int} and 0 <= value <= sys.float_info.max:
                    cost = float(value)
                    break
    return tokens, cost


class HeadlessCodexRunner:
    def __init__(self, binary: str = "codex", extra_args: tuple[str, ...] = ()):
        self.binary = binary
        self.extra_args = extra_args

    def run(self, prompt: str, *, cwd: Path, timeout: int, scope: str) -> FixerResult:
        binary = shutil.which(self.binary)
        if binary is None:
            raise FileNotFoundError(f"Codex CLI not found: {self.binary}")
        if os.name == "nt" and Path(binary).suffix.casefold() != ".exe":
            raise ValueError("On Windows, --codex-bin must identify the native Codex executable")
        env = os.environ.copy()
        for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "PYTHONPATH"):
            env.pop(name, None)
        env["SCIGUARD_AUTOFIX_SCOPE"] = scope
        started = time.monotonic()
        result = run_command(
            [str(Path(binary).absolute()), "exec", "--json", "--sandbox", "workspace-write",
             *self.extra_args, "-"],
            cwd=cwd, timeout=timeout, input=prompt, env=env,
        )
        tokens, cost = _usage(result.stdout)
        return FixerResult(result.returncode, time.monotonic() - started, safe_excerpt(result.stdout),
                           safe_excerpt(result.stderr), tokens, cost)


def replay_artifacts(directory: Path, *, cwd: Path, env: dict[str, str], timeout: float) -> None:
    code = (
        "import sys; from pathlib import Path; "
        "from sciguard.kernel.config import Settings; "
        "from sciguard.kernel.sandbox import DockerSandbox; "
        "from sciguard.metrology.replay import verify_clean_room_replay; "
        "verify_clean_room_replay(Path(sys.argv[1]), DockerSandbox(settings=Settings()))"
    )
    result = run_command([sys.executable, "-P", "-c", code, str(directory)], cwd=cwd, env=env, timeout=timeout)
    if result.returncode:
        raise ValueError(safe_excerpt(result.stderr or result.stdout) or f"Replay exited {result.returncode}")


def clean_containers(root: Path, scope: str, env: dict[str, str]) -> None:
    if shutil.which("docker", path=env.get("PATH")) is None:
        return
    command = ["docker", "ps", "-aq", "--filter", f"name=^/sciguard-sbx-{scope}-"]
    def listed() -> list[str]:
        result = run_command(command, cwd=root, timeout=15, env=env)
        if result.returncode:
            raise RuntimeError(f"Cannot confirm sandbox cleanup: {safe_excerpt(result.stderr)}")
        ids = result.stdout.split()
        if any(not re.fullmatch(r"[0-9a-f]{12,64}", item) for item in ids):
            raise RuntimeError("Unexpected Docker container identifier during cleanup")
        return ids

    ids = listed()
    if ids:
        run_command(["docker", "rm", "-f", *ids], cwd=root, timeout=15, env=env)
        if listed():
            raise RuntimeError("Autofix sandbox containers remain after cleanup")
