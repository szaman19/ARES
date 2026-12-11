"""Opt-in read-only sandboxed shell inspection tool rooted at a run's ``proc/`` directory."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import Any

from ares.ext.tools.base import Tool, ToolContext, ToolResult

_ALLOWED_BINARIES = frozenset({"ls", "find", "grep", "rg", "head", "tail", "cat", "wc", "sed", "jq"})
_FORBIDDEN_SUBSTRINGS = ("|", ";", "&", ">", "<", "`", "$(", "${", "\n", "\r", "..")


class ProcShellTool(Tool):
    """Strict read-only shell inspector rooted at ``proc_dir`` (opt-in only)."""

    name: str = "proc_shell"
    description: str = (
        "Run a read-only shell inspection command (ls, find, grep, rg, head, tail, cat, wc, sed -n, jq) "
        "strictly inside the proc/ directory."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Read-only command without pipes or redirections."},
        },
        "required": ["command"],
    }

    def __init__(
        self,
        proc_dir: str | Path,
        *,
        timeout_s: float = 5.0,
        max_output_bytes: int = 8192,
    ) -> None:
        self._proc_dir = Path(proc_dir).resolve()
        self._timeout_s = float(timeout_s)
        self._max_output_bytes = max(256, int(max_output_bytes))

    def _validate_command(self, raw_command: str) -> tuple[list[str] | None, str | None]:
        cmd_str = raw_command.strip()
        if not cmd_str:
            return None, "Command must not be empty."
        for bad in _FORBIDDEN_SUBSTRINGS:
            if bad in cmd_str:
                return None, f"Disallowed token/operator {bad!r} in read-only proc_shell command."
        try:
            tokens = shlex.split(cmd_str)
        except ValueError as exc:
            return None, f"Failed to parse command: {exc}"
        if not tokens:
            return None, "Empty command after parsing."

        prog = Path(tokens[0]).name
        if "/" in tokens[0] or "\\" in tokens[0] or prog not in _ALLOWED_BINARIES:
            return None, f"Command {tokens[0]!r} is not in allowlist: {sorted(_ALLOWED_BINARIES)}"

        if prog == "find":
            for tok in tokens[1:]:
                if tok in ("-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprintf"):
                    return None, f"Disallowed find flag {tok!r}."
        if prog == "sed":
            for tok in tokens[1:]:
                if tok == "-i" or tok.startswith("-i"):
                    return None, "In-place sed editing (-i) is forbidden."

        for tok in tokens[1:]:
            if tok.startswith("~"):
                return None, f"Home expansion is forbidden: {tok!r}"
            if tok.startswith("/"):
                resolved = Path(tok).resolve()
                if not resolved.is_relative_to(self._proc_dir):
                    return None, f"Absolute path outside proc_dir is forbidden: {tok!r}"

        return tokens, None

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        _ = ctx
        raw_cmd = str(args.get("command") or "")
        tokens, err = self._validate_command(raw_cmd)
        if err is not None or tokens is None:
            return ToolResult(ok=False, error=err or "Invalid command.")
        if not self._proc_dir.is_dir():
            return ToolResult(ok=False, error=f"proc_dir does not exist: {self._proc_dir}")

        try:
            proc = subprocess.run(
                tokens,
                cwd=self._proc_dir,
                shell=False,
                capture_output=True,
                timeout=self._timeout_s,
            )
        except subprocess.TimeoutExpired:
            return ToolResult(ok=False, error=f"Command timed out after {self._timeout_s}s")
        except FileNotFoundError:
            return ToolResult(ok=False, error=f"Binary {tokens[0]!r} is not available in PATH.")

        stdout_bytes = proc.stdout[: self._max_output_bytes]
        stderr_bytes = proc.stderr[: min(2048, self._max_output_bytes)]
        out_text = stdout_bytes.decode("utf-8", errors="replace")
        err_text = stderr_bytes.decode("utf-8", errors="replace")
        if len(proc.stdout) > self._max_output_bytes:
            out_text += "\n...[truncated]"

        if proc.returncode != 0 and not out_text and err_text:
            return ToolResult(ok=False, error=err_text.strip())
        return ToolResult(
            ok=proc.returncode in (0, 1),  # grep/rg exit 1 on 0 matches cleanly
            output={
                "returncode": proc.returncode,
                "stdout": out_text,
                "stderr": err_text,
            },
            error=err_text.strip() if proc.returncode not in (0, 1) and err_text else None,
        )
