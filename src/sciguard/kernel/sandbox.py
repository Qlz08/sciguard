"""Real Docker container Python sandbox (inner isolation layer).

Enforces strict container flags from docker/sandbox_policy.yaml and fails explicitly
when Docker daemon or the sandbox image is unavailable (never falls back to local exec).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from .config import Settings, load_sandbox_policy
from .schemas import SandboxErrorCode, SandboxResult, SandboxUnavailableError


def sandbox_container_prefix() -> str:
    """Name autofix containers so one job can clean up only its own runs."""
    scope = os.environ.get("SCIGUARD_AUTOFIX_SCOPE", "")
    if len(scope) == 32 and all(char in "0123456789abcdef" for char in scope):
        return f"sciguard-sbx-{scope}-"
    return "sciguard-sbx-"


def format_stderr_excerpt(
    stderr: str,
    head_chars: int = 300,
    tail_chars: int = 1200,
    max_tail_lines: int = 15,
) -> str:
    """Format sandbox stderr keeping brief head context and preserving the trailing exception."""
    text = str(stderr or "")
    if len(text) <= head_chars + tail_chars + 64:
        return text
    head = text[:head_chars].rstrip()
    lines = text.splitlines()
    last_lines = "\n".join(lines[-max_tail_lines:]) if lines else ""
    char_tail = text[-tail_chars:]
    if len(last_lines) >= len(char_tail) and len(last_lines) <= 2400:
        tail = last_lines
    else:
        tail = char_tail.lstrip("\n")
    return f"{head}\n... [stderr truncated: {len(text)} chars total] ...\n{tail}"


def _clamp_stderr_bytes(stderr: str, max_len: int) -> str:
    text = str(stderr or "")
    if len(text) <= max_len:
        return text
    head_keep = min(4096, max(128, max_len // 4))
    tail_keep = max(256, max_len - head_keep - 64)
    return f"{text[:head_keep].rstrip()}\n... [stderr truncated: {len(text)} chars total] ...\n{text[-tail_keep:]}"


class DockerSandbox:
    """Ephemeral Docker container runner for untrusted data-science & verification code."""

    def __init__(self, settings: Settings | None = None, *, sleep: Callable[[float], None] = time.sleep) -> None:
        self.settings = settings or Settings.from_env()
        self._sleep = sleep
        self.policy = load_sandbox_policy()
        self.image = str(self.policy.get("image") or self.settings.docker_image)
        limits = self.policy.get("limits", {})
        self.default_timeout_sec = int(limits.get("default_timeout_sec", self.settings.sandbox_timeout_sec))
        self.max_timeout_sec = int(limits.get("max_timeout_sec", 120))
        self.max_stdout_bytes = int(limits.get("max_stdout_bytes", 262144))
        self.max_stderr_bytes = int(limits.get("max_stderr_bytes", 262144))
        self.max_script_bytes = int(limits.get("max_script_bytes", 131072))

    def ensure_docker_ready(self) -> str:
        """Verify Docker daemon is running and sandbox image exists locally.

        Raises SandboxUnavailableError on any failure; never silently degrades.
        """
        retry_delays = (0.2, 0.4)
        for attempt in range(len(retry_delays) + 1):
            try:
                info_proc = subprocess.run(
                    ["docker", "info", "--format", "{{.ServerVersion}}"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise SandboxUnavailableError("Docker CLI not found in PATH; cannot start isolated sandbox.") from exc
            except subprocess.TimeoutExpired as exc:
                if attempt == len(retry_delays):
                    raise SandboxUnavailableError(f"Docker daemon check timed out after {attempt + 1} attempts.") from exc
                self._sleep(retry_delays[attempt])
            else:
                break

        if info_proc.returncode != 0:
            detail = (info_proc.stderr or info_proc.stdout or "").strip()
            raise SandboxUnavailableError(
                f"Docker daemon is not running or inaccessible (exit {info_proc.returncode}): {detail}"
            )

        img_proc = subprocess.run(
            ["docker", "image", "inspect", self.image, "--format", "{{.Id}}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if img_proc.returncode != 0:
            detail = (img_proc.stderr or img_proc.stdout or "").strip()
            raise SandboxUnavailableError(
                f"Docker sandbox image '{self.image}' not found. "
                f"Build it with `docker build -t {self.image} -f docker/Dockerfile.sandbox .`. Detail: {detail}"
            )
        return info_proc.stdout.strip()

    @staticmethod
    def _format_docker_volume_path(path: Path) -> str:
        """Resolve canonical host path string suitable for Docker -v mount on Windows/POSIX."""
        return os.path.realpath(path)

    def _force_kill_container(self, container_name: str) -> None:
        """Best-effort host-side kill and removal for timed-out containers."""
        subprocess.run(
            ["docker", "kill", container_name],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

    def build_docker_command(
        self,
        container_name: str,
        script_host_path: Path,
        input_dir: Path,
        output_dir: Path,
        read_only_output: bool = False,
    ) -> list[str]:
        """Construct the exact hardened `docker run` argument vector."""
        out_mode = "ro" if read_only_output else "rw"
        return [
            "docker",
            "run",
            "--name",
            container_name,
            "--rm",
            "--pull=never",
            "--network",
            "none",
            "--read-only",
            "--user",
            "1000:1000",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--cpus=0.5",
            "--memory=256m",
            "--memory-swap=256m",
            "--pids-limit=64",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "-e",
            "HOME=/tmp",
            "-e",
            "MPLCONFIGDIR=/tmp/matplotlib",
            "-e",
            "XDG_CACHE_HOME=/tmp/.cache",
            "-e",
            "MPLBACKEND=Agg",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONUNBUFFERED=1",
            "-v",
            f"{self._format_docker_volume_path(script_host_path)}:/workspace/run_script.py:ro",
            "-v",
            f"{self._format_docker_volume_path(input_dir)}:/workspace/in:ro",
            "-v",
            f"{self._format_docker_volume_path(output_dir)}:/workspace/out:{out_mode}",
            self.image,
            "python",
            "/workspace/run_script.py",
        ]

    def run_python(
        self,
        script_code: str,
        input_dir: Path,
        output_dir: Path,
        timeout_sec: int | None = None,
        read_only_output: bool = False,
        *,
        delivered: bool = False,
    ) -> SandboxResult:
        """Execute Python code inside a disposable, hardened Docker container."""
        self.ensure_docker_ready()

        script_bytes = script_code.encode("utf-8")
        if len(script_bytes) > self.max_script_bytes:
            return SandboxResult(
                success=False,
                exit_code=-1,
                error_code=SandboxErrorCode.SANDBOX_POLICY_VIOLATION,
                stderr=f"Script size {len(script_bytes)} exceeds max_script_bytes={self.max_script_bytes}",
            )

        effective_timeout = timeout_sec if timeout_sec is not None else self.default_timeout_sec
        effective_timeout = max(1, min(effective_timeout, self.max_timeout_sec))

        resolved_in = Path(os.path.realpath(input_dir))
        resolved_out = Path(os.path.realpath(output_dir))
        resolved_in.mkdir(parents=True, exist_ok=True)
        resolved_out.mkdir(parents=True, exist_ok=True)

        container_name = f"{sandbox_container_prefix()}{uuid4().hex[:12]}"
        start = time.monotonic()

        with tempfile.TemporaryDirectory(prefix="sciguard_script_") as tmp_dir:
            script_path = Path(tmp_dir) / "run_script.py"
            script_path.write_text(script_code, encoding="utf-8")

            cmd = self.build_docker_command(
                container_name=container_name,
                script_host_path=script_path,
                input_dir=resolved_in,
                output_dir=resolved_out,
                read_only_output=read_only_output,
            )
            if delivered:
                # Run the actual packaged script. The delivery is the only input mount.
                script_mount = cmd.index(f"{self._format_docker_volume_path(script_path)}:/workspace/run_script.py:ro")
                del cmd[script_mount - 1:script_mount + 1]
                cmd[-1:] = ["/workspace/in/compute_script.py", "--output-dir", "/workspace/out"]

            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=effective_timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                self._force_kill_container(container_name)
                elapsed = time.monotonic() - start
                stdout_str = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                stderr_str = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
                return SandboxResult(
                    success=False,
                    exit_code=124,
                    error_code=SandboxErrorCode.SANDBOX_TIMEOUT,
                    stdout=stdout_str[: self.max_stdout_bytes],
                    stderr=_clamp_stderr_bytes(
                        f"SANDBOX_TIMEOUT: Container '{container_name}' killed after {effective_timeout}s.\n"
                        + stderr_str,
                        self.max_stderr_bytes,
                    ),
                    duration_sec=round(elapsed, 3),
                    container_name=container_name,
                )

        elapsed = time.monotonic() - start
        stdout_trimmed = proc.stdout[: self.max_stdout_bytes]
        stderr_trimmed = _clamp_stderr_bytes(proc.stderr, self.max_stderr_bytes)

        if proc.returncode == 137:
            return SandboxResult(
                success=False,
                exit_code=137,
                error_code=SandboxErrorCode.SANDBOX_OOM,
                stdout=stdout_trimmed,
                stderr=_clamp_stderr_bytes(
                    f"SANDBOX_OOM: Container '{container_name}' terminated with Exit 137.\n" + stderr_trimmed,
                    self.max_stderr_bytes,
                ),
                duration_sec=round(elapsed, 3),
                container_name=container_name,
            )

        output_files = sorted(
            str(p.relative_to(resolved_out).as_posix())
            for p in resolved_out.rglob("*")
            if p.is_file()
        )

        if proc.returncode != 0:
            return SandboxResult(
                success=False,
                exit_code=proc.returncode,
                error_code=SandboxErrorCode.SANDBOX_RUNTIME_ERROR,
                stdout=stdout_trimmed,
                stderr=stderr_trimmed,
                duration_sec=round(elapsed, 3),
                container_name=container_name,
                output_files=output_files,
            )

        return SandboxResult(
            success=True,
            exit_code=0,
            error_code=SandboxErrorCode.OK,
            stdout=stdout_trimmed,
            stderr=stderr_trimmed,
            duration_sec=round(elapsed, 3),
            container_name=container_name,
            output_files=output_files,
        )
