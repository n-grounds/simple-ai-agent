"""Local shell command execution with approval, policy, limits, and a clean env."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .policy import check_command

Approver = Callable[[list[str]], bool]


@dataclass
class CommandResult:
    command: str
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    duration_ms: int = 0
    timed_out: bool = False
    denied: bool = False
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.denied and not self.timed_out and self.exit_code == 0

    def render(self) -> str:
        """Render this result as text for the model."""
        lines = [f"$ {self.command}"]
        if self.denied:
            lines.append("status: denied")
            if self.error:
                lines.append(f"reason: {self.error}")
            return "\n".join(lines)
        if self.timed_out:
            lines.append("status: timed out")
        if self.exit_code is None:
            lines.append("exit_code: unknown")
        else:
            lines.append(f"exit_code: {self.exit_code}")
        if self.error:
            lines.append(f"error: {self.error}")
        if self.stdout:
            lines.append("stdout:")
            lines.append(self.stdout.rstrip("\n"))
        if self.stderr:
            lines.append("stderr:")
            lines.append(self.stderr.rstrip("\n"))
        if not self.stdout and not self.stderr:
            lines.append("output: (none)")
        return "\n".join(lines)


def format_results(results: Sequence[CommandResult]) -> str:
    """Join command results into one message for the model."""
    return "\n\n".join(result.render() for result in results)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = f"\n...[truncated {len(text) - limit} characters]...\n"
    head = (limit * 2) // 3
    tail = limit - head
    return text[:head] + marker + (text[-tail:] if tail > 0 else "")


class CommandExecutor:
    """Run shell commands for the agent.

    Each command runs in a new shell process, starting in ``workspace``.
    The environment is rebuilt from a small allowlist so provider API keys in
    the parent environment are not passed to commands unless configured in
    ``extra_env``.

    Safety model: hard-deny patterns, then the approval mode. This class is not
    an operating-system sandbox.
    """

    def __init__(
        self,
        *,
        workspace: str | os.PathLike[str],
        timeout: float = 30.0,
        output_limit: int = 6000,
        approval: str = "ask",
        approver: Approver | None = None,
        extra_env: Mapping[str, str] | None = None,
        shell: str | None = None,
    ) -> None:
        if approval not in ("ask", "allow", "deny"):
            raise ValueError("approval must be 'ask', 'allow', or 'deny'")
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        if output_limit < 1:
            raise ValueError("output_limit must be at least 1")
        self.workspace = Path(workspace).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.timeout = float(timeout)
        self.output_limit = int(output_limit)
        self.approval = approval
        self.approver = approver
        self.extra_env = dict(extra_env or {})
        if shell:
            self.shell = shell
        else:
            self.shell = "/bin/bash" if os.path.exists("/bin/bash") else "/bin/sh"

    def run(self, commands: Sequence[str]) -> list[CommandResult]:
        """Check, approve, and run commands. Returns one result per command."""
        cleaned = [str(command).strip() for command in commands]
        results: list[CommandResult | None] = [None] * len(cleaned)
        to_run: list[int] = []

        for index, command in enumerate(cleaned):
            if not command:
                results[index] = CommandResult(command=command, denied=True, error="Empty command.")
                continue
            verdict = check_command(command)
            if not verdict.allowed:
                results[index] = CommandResult(command=command, denied=True, error=verdict.reason)
                continue
            if self.approval == "deny":
                results[index] = CommandResult(
                    command=command,
                    denied=True,
                    error='Command execution is disabled (approval = "deny").',
                )
                continue
            to_run.append(index)

        approved = True
        if to_run and self.approval == "ask":
            approved = False
            reason = ""
            if self.approver is None:
                reason = (
                    "This command needs approval, but no interactive approver is available. "
                    'Ask the user to confirm and run with --yes or approval = "allow".'
                )
            else:
                try:
                    approved = bool(self.approver([cleaned[index] for index in to_run]))
                    if not approved:
                        reason = "The user denied this command."
                except KeyboardInterrupt:
                    raise
                except Exception as exc:  # noqa: BLE001 - approval must fail closed
                    approved = False
                    reason = f"Approval failed: {exc}"
            if not approved:
                for index in to_run:
                    results[index] = CommandResult(command=cleaned[index], denied=True, error=reason)

        if approved:
            for index in to_run:
                results[index] = self._run_one(cleaned[index])

        return [result for result in results if result is not None]

    def _environment(self) -> dict[str, str]:
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"),
            "HOME": str(self.workspace),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "TERM": "dumb",
            "PYTHONIOENCODING": "utf-8",
            "MINICLAW": "1",
        }
        if os.environ.get("LC_ALL"):
            env["LC_ALL"] = os.environ["LC_ALL"]
        env.update(self.extra_env)
        return env

    @staticmethod
    def _kill(process: subprocess.Popen[bytes]) -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                process.kill()
            except OSError:
                pass

    def _run_one(self, command: str) -> CommandResult:
        started = time.monotonic()
        try:
            process = subprocess.Popen(
                [self.shell, "-c", command],
                cwd=str(self.workspace),
                env=self._environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            return CommandResult(
                command=command,
                error=f"Could not start shell: {exc}",
                duration_ms=int((time.monotonic() - started) * 1000),
            )

        timed_out = False
        error = ""
        try:
            out_bytes, err_bytes = process.communicate(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            error = f"Command timed out after {self.timeout:g} seconds."
            self._kill(process)
            try:
                out_bytes, err_bytes = process.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                out_bytes, err_bytes = b"", b""
                for stream in (process.stdout, process.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass

        duration_ms = int((time.monotonic() - started) * 1000)
        stdout = _truncate(out_bytes.decode("utf-8", errors="replace"), self.output_limit)
        stderr = _truncate(err_bytes.decode("utf-8", errors="replace"), self.output_limit)
        return CommandResult(
            command=command,
            exit_code=process.returncode,
            stdout=stdout,
            stderr=stderr,
            duration_ms=duration_ms,
            timed_out=timed_out,
            error=error,
        )
