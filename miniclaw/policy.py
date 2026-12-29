"""Best-effort refusal of catastrophic shell commands.

This is a guardrail, not an operating-system sandbox. Approval mode is the
main control. These rules only stop common, clearly destructive mistakes.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass


@dataclass(frozen=True)
class PolicyVerdict:
    allowed: bool
    reason: str = ""


_CRITICAL_PATHS = {
    "/", "/*",
    "~", "~/", "~/*",
    "$HOME", "$HOME/", "$HOME/*",
    "/etc", "/etc/*",
    "/home", "/home/*",
    "/root", "/root/*",
    "/usr", "/usr/*",
    "/var", "/var/*",
    "/bin", "/bin/*",
    "/sbin", "/sbin/*",
    "/boot", "/boot/*",
    "/dev", "/dev/*",
    "/proc", "/proc/*",
    "/sys", "/sys/*",
    "/lib", "/lib/*",
    "/lib64", "/lib64/*",
    "/opt", "/opt/*",
    "/srv", "/srv/*",
    "/mnt", "/mnt/*",
    "/media", "/media/*",
}

_RM_CALL_RE = re.compile(r"\brm\s+([^;&|\n]*)", re.IGNORECASE)
_RECURSIVE_FLAG_RE = re.compile(r"(?:^|\s)(?:-[a-zA-Z]*[rR][a-zA-Z]*|--recursive)(?=\s|$)", re.IGNORECASE)
_BLOCK_DEVICE = r"/dev/(?:sd|hd|vd|xvd|nvme|mmcblk|md|dm-|loop|disk|rdisk|mapper/)"

_DENY_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(?:mkfs(?:\.[a-z0-9]+)?|mke2fs|mkswap|wipefs|fdisk|sfdisk|parted|sgdisk|gdisk|blkdiscard)\b[^\n;&|]*\s/dev/", re.IGNORECASE),
        "formatting or partitioning a device is not allowed",
    ),
    (
        re.compile(r"\bdd\b[^\n;&|]*\bof=" + _BLOCK_DEVICE, re.IGNORECASE),
        "writing directly to a block device is not allowed",
    ),
    (
        re.compile(r"(?:>\s*|tee\s+(?:-\S+\s+)*)" + _BLOCK_DEVICE, re.IGNORECASE),
        "writing directly to a block device is not allowed",
    ),
    (
        re.compile(r"(?:^|[;&|(\n])\s*(?:sudo\s+)?(?:shutdown|reboot|poweroff|halt|init\s+[06])\b", re.IGNORECASE),
        "shutting down or rebooting the machine is not allowed",
    ),
    (
        re.compile(r"\bsystemctl\s+(?:poweroff|reboot|halt|kexec)\b", re.IGNORECASE),
        "shutting down or rebooting the machine is not allowed",
    ),
    (
        re.compile(r":\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
        "fork bombs are not allowed",
    ),
    (
        re.compile(r"\b(?:curl|wget)\b[^\n;&|]*\|\s*(?:sudo\s+)?(?:[\w./-]*/)?(?:(?:ba|z|da|k|fi)?sh|python[0-9.]*|perl|ruby|node)\b", re.IGNORECASE),
        "piping a download directly into an interpreter is not allowed",
    ),
    (
        re.compile(r"\b(?:ba|z|da|k)?sh\s+<\(\s*(?:curl|wget)\b", re.IGNORECASE),
        "running a downloaded script directly is not allowed",
    ),
    (
        re.compile(r"\b(?:eval|source)\s+[\"']?\$\(\s*(?:curl|wget)\b", re.IGNORECASE),
        "evaluating a downloaded script is not allowed",
    ),
    (
        re.compile(r"\b(?:chmod|chown)\s+(?:-[a-zA-Z]*R[a-zA-Z]*|--recursive)\b[^\n;&|]*\s+/(?:\s|$|[;&|])", re.IGNORECASE),
        "recursively changing permissions or ownership of the root directory is not allowed",
    ),
    (
        re.compile(r"\bkill\s+(?:-9|-KILL|-SIGKILL)\s+-1\b"),
        "killing every process is not allowed",
    ),
)


def _normalise_target(token: str) -> str:
    target = token.strip().strip("'\"").strip()
    target = target.replace("${HOME}", "$HOME")
    target = re.sub(r"/{2,}", "/", target)
    if target.endswith("/") and target != "/":
        target = target.rstrip("/")
    return target


def _rm_is_catastrophic(command: str) -> bool:
    for match in _RM_CALL_RE.finditer(command):
        args = match.group(1)
        if not _RECURSIVE_FLAG_RE.search(args):
            continue
        try:
            tokens = shlex.split(args)
        except ValueError:
            tokens = args.split()
        after_double_dash = False
        for raw_token in tokens:
            token = raw_token.strip()
            if token == "--":
                after_double_dash = True
                continue
            if not after_double_dash and token.startswith("-"):
                continue
            if _normalise_target(token) in _CRITICAL_PATHS:
                return True
    return False


def check_command(command: str) -> PolicyVerdict:
    """Return a verdict for one command. Denied commands must not run."""
    if not command.strip():
        return PolicyVerdict(False, "Empty command.")
    if "\x00" in command:
        return PolicyVerdict(False, "Command contains a NUL byte.")
    if _rm_is_catastrophic(command):
        return PolicyVerdict(False, "Refused: recursive removal of a critical path.")
    for pattern, reason in _DENY_RULES:
        if pattern.search(command):
            return PolicyVerdict(False, f"Refused: {reason}.")
    return PolicyVerdict(True)
