"""Deterministic Verifier protocol and built-in Callable/Command adapters."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import ValidationError

from ares.ext.solver.models import ProblemSpec, ValidationIssue, VerificationResult
from ares.store import ArtifactStore
from ares.types import ArtifactRef

_UNSET = object()


@dataclass
class VerifyContext:
    """Context passed into ``Verifier.verify``."""

    store: ArtifactStore
    run_dir: Path | None
    problem: ProblemSpec


@runtime_checkable
class Verifier(Protocol):
    """Protocol for deterministic candidate verification."""

    def check_ready(self) -> list[ValidationIssue]:
        """Lightweight pre-flight check (no LLM calls, no heavy search work)."""
        ...

    def verify(self, candidate: Any, ctx: VerifyContext) -> VerificationResult:
        """Deterministically evaluate a candidate solution."""
        ...


def _make_smoke_context(problem: ProblemSpec | None = None) -> VerifyContext:
    return VerifyContext(
        store=ArtifactStore(),
        run_dir=None,
        problem=problem or ProblemSpec(goal="smoke_check"),
    )


def _truncate_text(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text, False
    suffix = "\n...[truncated]"
    keep = max(0, max_bytes - len(suffix.encode("utf-8")))
    sliced = encoded[:keep].decode("utf-8", errors="ignore")
    return sliced + suffix, True


class CallableVerifier:
    """Verifier adapter wrapping an in-process Python callable."""

    def __init__(
        self,
        fn: Callable[[Any, VerifyContext], VerificationResult],
        *,
        ready_check: Callable[[], list[ValidationIssue]] | None = None,
        smoke_candidate: Any = _UNSET,
    ) -> None:
        self.fn = fn
        self.ready_check = ready_check
        self.smoke_candidate = smoke_candidate

    def check_ready(self) -> list[ValidationIssue]:
        """Check callable readiness and optional smoke candidate without LLM calls."""
        issues: list[ValidationIssue] = []
        if not callable(self.fn):
            issues.append(
                ValidationIssue(
                    code="verifier_not_callable",
                    path="verifier",
                    message="CallableVerifier target is not callable.",
                )
            )
            return issues

        if self.ready_check is not None:
            try:
                extra = self.ready_check()
                issues.extend(extra)
            except Exception as exc:  # noqa: BLE001
                issues.append(
                    ValidationIssue(
                        code="verifier_ready_check_failed",
                        path="verifier",
                        message=f"Verifier ready_check raised {type(exc).__name__}: {exc}",
                    )
                )
                return issues

        if self.smoke_candidate is not _UNSET and not any(i.severity == "error" for i in issues):
            try:
                result = self.verify(self.smoke_candidate, _make_smoke_context())
                if not isinstance(result, VerificationResult):
                    issues.append(
                        ValidationIssue(
                            code="verifier_smoke_failed",
                            path="verifier",
                            message=f"Smoke probe returned {type(result).__name__}, expected VerificationResult.",
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                issues.append(
                    ValidationIssue(
                        code="verifier_smoke_failed",
                        path="verifier",
                        message=f"Smoke probe failed: {exc}",
                    )
                )
        return issues

    def verify(self, candidate: Any, ctx: VerifyContext) -> VerificationResult:
        """Invoke the wrapped callable and enforce a VerificationResult return."""
        raw = self.fn(candidate, ctx)
        if isinstance(raw, VerificationResult):
            return raw
        if isinstance(raw, Mapping):
            return VerificationResult.model_validate(raw)
        raise TypeError(
            f"CallableVerifier expected VerificationResult, got {type(raw).__name__}"
        )


def _looks_like_python_exe(exe_name: str) -> bool:
    base = Path(exe_name).name.lower()
    return base == "python" or base.startswith("python3")


class CommandVerifier:
    """Verifier adapter running an external command/script over subprocess."""

    def __init__(
        self,
        command: str | Sequence[str],
        *,
        cwd: str | Path | None = None,
        timeout_s: float = 60.0,
        env: Mapping[str, str] | None = None,
        result_mode: Literal["exit_code_or_json", "json", "exit_code"] = "exit_code_or_json",
        smoke_candidate: Any = _UNSET,
        max_inline_bytes: int = 4096,
        max_diagnostics_bytes: int = 4096,
    ) -> None:
        if isinstance(command, str):
            self.raw_command: str | list[str] = command
            self.argv: list[str] = shlex.split(command)
        else:
            self.argv = [str(part) for part in command]
            self.raw_command = list(self.argv)
        self.cwd = Path(cwd) if cwd is not None else None
        self.timeout_s = float(timeout_s)
        self.env = dict(env) if env is not None else None
        self.result_mode = result_mode
        self.smoke_candidate = smoke_candidate
        self.max_inline_bytes = max_inline_bytes
        self.max_diagnostics_bytes = max_diagnostics_bytes

    def to_metadata(self) -> dict[str, Any]:
        """Serialize non-secret configuration for CLI/resume reconstruction."""
        return {
            "kind": "command",
            "command": self.raw_command,
            "cwd": str(self.cwd) if self.cwd is not None else None,
            "timeout_s": self.timeout_s,
            "result_mode": self.result_mode,
        }

    def check_ready(self) -> list[ValidationIssue]:
        """Validate command executable, script target, cwd, timeout, and optional smoke probe."""
        issues: list[ValidationIssue] = []

        if not self.argv:
            issues.append(
                ValidationIssue(
                    code="verifier_empty_command",
                    path="verifier",
                    message="CommandVerifier command must not be empty.",
                )
            )
            return issues

        if self.timeout_s <= 0:
            issues.append(
                ValidationIssue(
                    code="verifier_invalid_timeout",
                    path="verifier.timeout_s",
                    message=f"timeout_s must be positive, got {self.timeout_s}.",
                )
            )

        if self.cwd is not None:
            if not self.cwd.exists() or not self.cwd.is_dir():
                issues.append(
                    ValidationIssue(
                        code="verifier_invalid_cwd",
                        path="verifier.cwd",
                        message=f"Verifier cwd does not exist or is not a directory: {self.cwd}",
                    )
                )

        exe = self.argv[0]
        has_sep = os.sep in exe or (os.altsep is not None and os.altsep in exe)
        if has_sep:
            exe_path = Path(exe)
            if not exe_path.is_absolute() and self.cwd is not None:
                exe_path = self.cwd / exe_path
            if not exe_path.exists():
                issues.append(
                    ValidationIssue(
                        code="verifier_not_found",
                        path="verifier",
                        message=f"Verifier executable not found: {exe_path}",
                    )
                )
            elif exe_path.is_dir() or not os.access(exe_path, os.X_OK):
                issues.append(
                    ValidationIssue(
                        code="verifier_not_executable",
                        path="verifier",
                        message=f"Verifier executable is not executable: {exe_path}",
                    )
                )
        else:
            resolved = shutil.which(exe)
            if resolved is None:
                issues.append(
                    ValidationIssue(
                        code="verifier_not_found",
                        path="verifier",
                        message=f"Verifier executable not found on PATH: {exe}",
                    )
                )

        if _looks_like_python_exe(exe) and len(self.argv) >= 2 and not self.argv[1].startswith("-"):
            script_arg = self.argv[1]
            if "{candidate_path}" not in script_arg:
                script_path = Path(script_arg)
                if not script_path.is_absolute():
                    base_dir = self.cwd if self.cwd is not None else Path.cwd()
                    script_path = base_dir / script_path
                if not script_path.exists() or not script_path.is_file():
                    issues.append(
                        ValidationIssue(
                            code="verifier_script_not_found",
                            path="verifier",
                            message=f"Verifier Python script not found: {script_path}",
                        )
                    )

        if self.smoke_candidate is not _UNSET and not any(i.severity == "error" for i in issues):
            smoke_res = self._run_subprocess(
                self.smoke_candidate,
                _make_smoke_context(),
                strict_json=(self.result_mode == "json"),
            )
            if isinstance(smoke_res, str):
                issues.append(
                    ValidationIssue(
                        code="verifier_smoke_failed",
                        path="verifier",
                        message=smoke_res,
                    )
                )

        return issues

    def verify(self, candidate: Any, ctx: VerifyContext) -> VerificationResult:
        """Execute the configured command on ``candidate`` and return VerificationResult."""
        result = self._run_subprocess(candidate, ctx, strict_json=False)
        if isinstance(result, str):
            return VerificationResult(passed=False, diagnostics=result)
        return result

    def _prepare_candidate_payload(
        self,
        candidate: Any,
        store: ArtifactStore,
    ) -> tuple[str, str, str | None, Path | None]:
        """Return (stdin_text, candidate_path, ref_id, temp_path_to_cleanup)."""
        temp_path: Path | None = None

        ref_id: str | None = None
        if isinstance(candidate, ArtifactRef):
            ref_id = candidate.ref_id
        elif ArtifactStore.is_artifact_handle(candidate):
            ref_id = ArtifactStore.extract_ref_id(candidate)

        if ref_id is not None:
            ref = store.get_ref(ref_id)
            raw_bytes = store.get_bytes(ref_id)
            if ref is not None and ref.path is not None and Path(ref.path).exists():
                candidate_path = ref.path
            else:
                fd, tmp_name = tempfile.mkstemp(prefix="ares_cand_", suffix=".bin")
                temp_path = Path(tmp_name)
                with os.fdopen(fd, "wb") as handle:
                    handle.write(raw_bytes)
                candidate_path = str(temp_path)
            handle_payload = {
                "__ares_ref__": ref_id,
                "candidate_path": candidate_path,
                "byte_size": len(raw_bytes),
            }
            return json.dumps(handle_payload, ensure_ascii=False), candidate_path, ref_id, temp_path

        serialized = json.dumps(candidate, ensure_ascii=False, sort_keys=True)
        raw_bytes = serialized.encode("utf-8")
        if len(raw_bytes) > self.max_inline_bytes:
            ref = store.put_json(candidate)
            ref_id = ref.ref_id
            if ref.path is not None and Path(ref.path).exists():
                candidate_path = ref.path
            else:
                fd, tmp_name = tempfile.mkstemp(prefix="ares_cand_", suffix=".json")
                temp_path = Path(tmp_name)
                with os.fdopen(fd, "wb") as handle:
                    handle.write(raw_bytes)
                candidate_path = str(temp_path)
            handle_payload = {
                "__ares_ref__": ref.ref_id,
                "candidate_path": candidate_path,
                "byte_size": ref.byte_size,
            }
            return json.dumps(handle_payload, ensure_ascii=False), candidate_path, ref_id, temp_path

        fd, tmp_name = tempfile.mkstemp(prefix="ares_cand_", suffix=".json")
        temp_path = Path(tmp_name)
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw_bytes)
        return serialized, str(temp_path), None, temp_path

    def _run_subprocess(
        self,
        candidate: Any,
        ctx: VerifyContext,
        *,
        strict_json: bool,
    ) -> VerificationResult | str:
        """Run subprocess and return VerificationResult (or error str in strict smoke mode)."""
        if not self.argv:
            msg = "CommandVerifier command must not be empty."
            return msg if strict_json else VerificationResult(passed=False, diagnostics=msg)

        temp_path: Path | None = None
        try:
            stdin_text, candidate_path, ref_id, temp_path = self._prepare_candidate_payload(
                candidate, ctx.store
            )
            cmd = [token.replace("{candidate_path}", candidate_path) for token in self.argv]
            proc_env = os.environ.copy()
            if self.env:
                proc_env.update(self.env)
            proc_env["ARES_CANDIDATE_PATH"] = candidate_path
            if ref_id is not None:
                proc_env["ARES_CANDIDATE_REF_ID"] = ref_id
            else:
                proc_env.pop("ARES_CANDIDATE_REF_ID", None)
            if ctx.run_dir is not None:
                proc_env["ARES_RUN_DIR"] = str(ctx.run_dir)

            try:
                proc = subprocess.run(
                    cmd,
                    input=stdin_text,
                    text=True,
                    capture_output=True,
                    cwd=str(self.cwd) if self.cwd is not None else None,
                    env=proc_env,
                    timeout=self.timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                artifacts: list[ArtifactRef] = []
                combined_parts: list[str] = []
                if exc.stdout:
                    out_str = exc.stdout if isinstance(exc.stdout, str) else exc.stdout.decode("utf-8", errors="replace")
                    combined_parts.append(f"stdout:\n{out_str}")
                if exc.stderr:
                    err_str = exc.stderr if isinstance(exc.stderr, str) else exc.stderr.decode("utf-8", errors="replace")
                    combined_parts.append(f"stderr:\n{err_str}")
                msg = f"CommandVerifier timed out after {self.timeout_s}s"
                if combined_parts:
                    raw_log = "\n".join(combined_parts)
                    bounded, spilled = _truncate_text(raw_log, self.max_diagnostics_bytes)
                    if spilled:
                        artifacts.append(ctx.store.put_text(raw_log, name="verifier_timeout.log"))
                    msg = f"{msg}\n{bounded}"
                return msg if strict_json else VerificationResult(
                    passed=False,
                    diagnostics=msg,
                    artifacts=artifacts,
                )
            except OSError as exc:
                msg = f"Failed to launch verifier command: {exc}"
                return msg if strict_json else VerificationResult(passed=False, diagnostics=msg)

            return self._parse_process_output(proc, ctx.store, strict_json=strict_json)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def _parse_process_output(
        self,
        proc: subprocess.CompletedProcess[str],
        store: ArtifactStore,
        *,
        strict_json: bool,
    ) -> VerificationResult | str:
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        artifacts: list[ArtifactRef] = []

        if self.result_mode in ("json", "exit_code_or_json"):
            parsed = self._try_parse_json_result(stdout)
            if parsed is not None:
                if isinstance(parsed.diagnostics, str):
                    bounded, spilled = _truncate_text(parsed.diagnostics, self.max_diagnostics_bytes)
                    if spilled:
                        artifacts.append(store.put_text(parsed.diagnostics, name="verifier_diagnostics.txt"))
                        parsed = parsed.model_copy(
                            update={
                                "diagnostics": bounded,
                                "artifacts": [*parsed.artifacts, *artifacts],
                            }
                        )
                return parsed
            if self.result_mode == "json":
                raw_combined = _combine_streams(stdout, stderr)
                bounded, spilled = _truncate_text(raw_combined, self.max_diagnostics_bytes)
                if spilled:
                    artifacts.append(store.put_text(raw_combined, name="verifier_output.log"))
                msg = (
                    f"CommandVerifier expected JSON VerificationResult on stdout "
                    f"(exit_code={proc.returncode}): {bounded}"
                )
                return msg if strict_json else VerificationResult(
                    passed=False,
                    diagnostics=msg,
                    artifacts=artifacts,
                )

        passed = proc.returncode == 0
        raw_combined = _combine_streams(stdout, stderr)
        bounded, spilled = _truncate_text(raw_combined, self.max_diagnostics_bytes)
        if spilled:
            artifacts.append(store.put_text(raw_combined, name="verifier_output.log"))
        diagnostics = bounded if bounded else ("" if passed else f"Command exited with code {proc.returncode}")
        return VerificationResult(passed=passed, diagnostics=diagnostics, artifacts=artifacts)

    @staticmethod
    def _try_parse_json_result(stdout: str) -> VerificationResult | None:
        text = stdout.strip()
        if not text:
            return None

        candidates = [text]
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines and lines[-1] != text:
            candidates.append(lines[-1])

        for chunk in candidates:
            try:
                data = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict) or "passed" not in data:
                continue
            try:
                return VerificationResult.model_validate(data)
            except ValidationError:
                continue
        return None


def _combine_streams(stdout: str, stderr: str) -> str:
    parts: list[str] = []
    if stdout.strip():
        parts.append(stdout.strip())
    if stderr.strip():
        parts.append(f"stderr: {stderr.strip()}")
    return "\n".join(parts)
