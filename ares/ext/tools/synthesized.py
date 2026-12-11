"""Per-run subprocess-isolated synthesized tools and thread-safe ToolRegistry for ARES L2."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from ares.ext.tools.base import Tool, ToolContext, ToolResult
from ares.ext.tools.builtins import _spill_tool_output, _truncate_str
from ares.store import ArtifactStore, _atomic_write_bytes

_VALID_TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_RESERVED_TOOL_NAMES = frozenset({"register_tool", "request_tool"})

_RUNNER_HARNESS = r"""
import contextlib
import importlib.util
import inspect
import io
import json
import sys
import traceback

real_stdout = sys.stdout
script_path = sys.argv[1]
raw_in = sys.stdin.read()
payload = json.loads(raw_in) if raw_in.strip() else {}
args = payload.get("args", {})
context = payload.get("context", {})

captured = io.StringIO()
result_obj = None
try:
    with contextlib.redirect_stdout(captured):
        spec = importlib.util.spec_from_file_location("ares_synthesized_tool", script_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load script from {script_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        run_fn = getattr(mod, "run", None)
        if not callable(run_fn):
            raise AttributeError("Synthesized tool must define callable run(args, context)")
        sig = inspect.signature(run_fn)
        params = list(sig.parameters.values())
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        pos_params = [
            p for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if has_varargs or len(pos_params) >= 2:
            output = run_fn(args, context)
        elif len(pos_params) == 1:
            output = run_fn(args)
        else:
            raise TypeError("run() must accept (args, context) or (args)")
    try:
        encoded = json.dumps({"ok": True, "output": output}, ensure_ascii=False, default=str)
    except Exception as ser_exc:
        encoded = json.dumps(
            {"ok": False, "error": f"Tool output serialization failed: {type(ser_exc).__name__}: {ser_exc}"},
            ensure_ascii=False,
        )
    result_obj = encoded
except Exception as exc:
    tb = traceback.format_exc(limit=8)
    result_obj = json.dumps(
        {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": tb,
        },
        ensure_ascii=False,
    )

real_stdout.write(result_obj + "\n")
real_stdout.flush()
""".strip()


class SmokeTestCase(BaseModel):
    """Deterministic smoke test required before registering a synthesized tool."""

    args: dict[str, Any] = Field(default_factory=dict)
    expect_ok: bool = True
    expect_equal: Any = None
    expect_contains: str | None = None


class SynthesizedToolSpec(BaseModel):
    """Serializable manifest for a verified per-run synthesized tool."""

    name: str
    version: int = 1
    description: str
    parameters_schema: dict[str, Any]
    code_ref_id: str
    script_path: str | None = None
    cacheable: bool = False
    timeout_s: float = 10.0


def _validate_parameters_schema(schema: Any) -> str | None:
    if not isinstance(schema, dict):
        return "parameters_schema must be a JSON Schema dict."
    if schema.get("type") != "object":
        return f"parameters_schema.type must be 'object', got {schema.get('type')!r}."
    props = schema.get("properties")
    if props is not None:
        if not isinstance(props, dict) or any(
            not isinstance(k, str) or not isinstance(v, dict) for k, v in props.items()
        ):
            return "parameters_schema.properties must map string property names to schema dicts."
    req = schema.get("required")
    if req is not None:
        if not isinstance(req, list) or any(not isinstance(item, str) for item in req):
            return "parameters_schema.required must be a list of strings."
    return None


def _validate_code_ast(code: str) -> str | None:
    if not isinstance(code, str) or not code.strip():
        return "code must be a non-empty Python source string."
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError at line {exc.lineno}: {exc.msg}"

    run_defs = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run"
    ]
    if not run_defs:
        return "Tool code must define a top-level synchronous function `def run(args, context):`."

    fn = run_defs[-1]
    pos_args = list(fn.args.posonlyargs) + list(fn.args.args)
    has_varargs = fn.args.vararg is not None
    min_required = len(pos_args) - len(fn.args.defaults)
    if not has_varargs and len(pos_args) == 0:
        return "Function `run` must accept at least one positional argument `(args)` or `(args, context)`."
    if min_required > 2:
        return (
            f"Function `run` requires {min_required} positional arguments, "
            "but caller invokes `run(args, context)` with 2 arguments."
        )
    return None


class SubprocessScriptTool:
    """Executes a verified synthesized Python script in an isolated subprocess."""

    def __init__(
        self,
        spec: SynthesizedToolSpec,
        *,
        allowed_read_roots: Sequence[str | Path] = (),
        max_inline_bytes: int = 4096,
        inline_code: str | None = None,
    ) -> None:
        self.spec = spec
        self.name = spec.name
        self.description = spec.description
        self.parameters_schema = spec.parameters_schema
        self.cacheable = spec.cacheable
        self.cache_version = f"v{spec.version}:{spec.code_ref_id}"
        self.timeout_s = float(spec.timeout_s)
        self.allowed_read_roots = [Path(r).resolve(strict=False) for r in allowed_read_roots]
        self.max_inline_bytes = max_inline_bytes
        self._inline_code = inline_code

    def _resolve_code_source(self, store: ArtifactStore) -> str | None:
        if self._inline_code is not None:
            return self._inline_code
        if not self.spec.code_ref_id:
            return None
        try:
            return store.get_text(self.spec.code_ref_id)
        except Exception:  # noqa: BLE001
            return None

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if not isinstance(args, dict):
            return ToolResult(ok=False, error="Tool args must be a JSON object.")

        clean_env: dict[str, str] = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if self.allowed_read_roots:
            clean_env["ARES_DATA_ROOTS"] = os.pathsep.join(str(r) for r in self.allowed_read_roots)

        payload_str = json.dumps(
            {
                "args": args,
                "context": {
                    "task_id": ctx.task_id,
                    "run_dir": str(ctx.run_dir) if ctx.run_dir is not None else None,
                    "data_roots": [str(r) for r in self.allowed_read_roots],
                },
            },
            ensure_ascii=False,
            default=str,
        )

        with tempfile.TemporaryDirectory(prefix=f"ares_tool_{self.name}_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            script_to_run: Path | None = None
            if self.spec.script_path:
                candidate = Path(self.spec.script_path)
                if candidate.is_file():
                    script_to_run = candidate
            if script_to_run is None:
                source = self._resolve_code_source(ctx.store)
                if source is None:
                    return ToolResult(
                        ok=False,
                        error=f"Missing source code for synthesized tool {self.name!r} (ref={self.spec.code_ref_id!r}).",
                    )
                script_to_run = tmp_path / "tool.py"
                script_to_run.write_text(source, encoding="utf-8")

            try:
                proc = subprocess.run(
                    [sys.executable, "-c", _RUNNER_HARNESS, str(script_to_run)],
                    input=payload_str,
                    cwd=str(tmp_path),
                    env=clean_env,
                    text=True,
                    capture_output=True,
                    timeout=self.timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return ToolResult(
                    ok=False,
                    error=f"Synthesized tool {self.name!r} timed out after {self.timeout_s}s.",
                )

        stdout_text = (proc.stdout or "").strip()
        stderr_text = (proc.stderr or "").strip()
        if not stdout_text:
            err_msg, _ = _truncate_str(
                stderr_text or f"Subprocess exited with code {proc.returncode} and no output.",
                self.max_inline_bytes,
            )
            return ToolResult(ok=False, error=err_msg)

        last_line = stdout_text.splitlines()[-1]
        try:
            parsed = json.loads(last_line)
        except json.JSONDecodeError:
            err_msg, _ = _truncate_str(
                f"Malformed tool stdout (rc={proc.returncode}): {stdout_text}\nstderr: {stderr_text}",
                self.max_inline_bytes,
            )
            return ToolResult(ok=False, error=err_msg)

        if not isinstance(parsed, dict) or not parsed.get("ok"):
            raw_err = str(parsed.get("error") if isinstance(parsed, dict) else "Tool execution failed")
            tb = parsed.get("traceback") if isinstance(parsed, dict) else None
            full_err = f"{raw_err}\n{tb}".strip() if tb else raw_err
            bounded_err, _ = _truncate_str(full_err, self.max_inline_bytes)
            return ToolResult(ok=False, error=bounded_err)

        bounded_out, artifacts = _spill_tool_output(
            parsed.get("output"),
            ctx.store,
            self.max_inline_bytes,
            name=f"{self.name}_output.json",
        )
        return ToolResult(ok=True, output=bounded_out, artifacts=artifacts)


class ToolRegistry:
    """Thread-safe per-run registry managing static and verified synthesized tools."""

    def __init__(
        self,
        static_tools: Sequence[Tool] = (),
        *,
        allowed_read_roots: Sequence[str | Path] = (),
        max_synthesized: int = 8,
        default_timeout_s: float = 10.0,
    ) -> None:
        self._lock = threading.Lock()
        self._static_tools: dict[str, Tool] = {t.name: t for t in static_tools}
        self._synthesized_tools: dict[str, SubprocessScriptTool] = {}
        self._version_counts: dict[str, int] = {}
        self._allowed_read_roots = [Path(r).resolve(strict=False) for r in allowed_read_roots]
        self._max_synthesized = max(0, int(max_synthesized))
        self._default_timeout_s = float(default_timeout_s)

    def get(self, name: str) -> Tool | None:
        with self._lock:
            if name in self._static_tools:
                return self._static_tools[name]
            return self._synthesized_tools.get(name)

    def get_all(self) -> list[Tool]:
        with self._lock:
            return [*self._static_tools.values(), *self._synthesized_tools.values()]

    def resolve(self, tool_names: Sequence[str] | None) -> list[Tool]:
        if tool_names is None:
            return self.get_all()
        resolved: list[Tool] = []
        seen: set[str] = set()
        for name in tool_names:
            if name in seen:
                continue
            seen.add(name)
            tool = self.get(name)
            if tool is not None:
                resolved.append(tool)
        return resolved

    def unassigned_catalog(self, assigned_names: set[str]) -> list[dict[str, str]]:
        catalog: list[dict[str, str]] = []
        for tool in self.get_all():
            if tool.name in assigned_names:
                continue
            desc = (tool.description or "").strip().replace("\n", " ")
            if len(desc) > 160:
                desc = desc[:157] + "..."
            catalog.append({"name": tool.name, "description": desc})
        return catalog

    def export_specs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [tool.spec.model_dump() for tool in self._synthesized_tools.values()]

    def load_specs(
        self,
        raw_specs: Sequence[dict[str, Any]],
        *,
        store: ArtifactStore,
        run_dir: Path | None,
    ) -> None:
        for raw in raw_specs:
            spec = SynthesizedToolSpec.model_validate(raw)
            if run_dir is not None and spec.code_ref_id:
                expected_dir = run_dir / "tools" / f"{spec.name}_v{spec.version}"
                expected_py = expected_dir / "tool.py"
                if not expected_py.is_file():
                    try:
                        code = store.get_text(spec.code_ref_id)
                        _atomic_write_bytes(expected_py, code.encode("utf-8"))
                        spec = spec.model_copy(update={"script_path": str(expected_py)})
                    except Exception:  # noqa: BLE001
                        pass
            tool = SubprocessScriptTool(
                spec,
                allowed_read_roots=self._allowed_read_roots,
            )
            with self._lock:
                self._synthesized_tools[spec.name] = tool
                self._version_counts[spec.name] = max(
                    self._version_counts.get(spec.name, 0),
                    spec.version,
                )

    def register(
        self,
        *,
        name: str,
        description: str,
        parameters_schema: dict[str, Any],
        code: str,
        smoke_tests: Sequence[SmokeTestCase | dict[str, Any]],
        store: ArtifactStore,
        run_dir: Path | None,
        task_id: str,
        cacheable: bool = False,
        timeout_s: float | None = None,
    ) -> ToolResult:
        clean_name = str(name or "").strip()
        if not _VALID_TOOL_NAME_RE.match(clean_name):
            return ToolResult(
                ok=False,
                error=(
                    f"Invalid tool name {name!r}; must match ^[a-z][a-z0-9_]{{1,63}}$ "
                    "(lowercase ASCII identifier)."
                ),
            )
        if clean_name.startswith("proc_") or clean_name in _RESERVED_TOOL_NAMES:
            return ToolResult(
                ok=False,
                error=f"Tool name {clean_name!r} is reserved and cannot be synthesized.",
            )

        with self._lock:
            if clean_name in self._static_tools:
                return ToolResult(
                    ok=False,
                    error=f"Cannot overwrite caller-provided static tool {clean_name!r}.",
                )
            is_update = clean_name in self._synthesized_tools
            if not is_update and len(self._synthesized_tools) >= self._max_synthesized:
                return ToolResult(
                    ok=False,
                    error=(
                        f"Synthesized tool cap reached (max_synthesized_tools={self._max_synthesized}); "
                        f"cannot register new tool {clean_name!r}."
                    ),
                )
            next_ver = self._version_counts.get(clean_name, 0) + 1

        clean_desc = str(description or "").strip()
        if not clean_desc:
            return ToolResult(ok=False, error="Tool description must be non-empty.")

        schema_err = _validate_parameters_schema(parameters_schema)
        if schema_err is not None:
            return ToolResult(ok=False, error=schema_err)

        ast_err = _validate_code_ast(code)
        if ast_err is not None:
            return ToolResult(ok=False, error=ast_err)

        if not isinstance(smoke_tests, Sequence) or isinstance(smoke_tests, (str, bytes)) or not smoke_tests:
            return ToolResult(
                ok=False,
                error="At least one smoke_test case is required before registering a synthesized tool.",
            )

        parsed_tests: list[SmokeTestCase] = []
        for idx, raw_tc in enumerate(smoke_tests, start=1):
            try:
                tc = raw_tc if isinstance(raw_tc, SmokeTestCase) else SmokeTestCase.model_validate(raw_tc)
            except ValidationError as exc:
                return ToolResult(ok=False, error=f"Invalid smoke_test #{idx}: {exc}")
            parsed_tests.append(tc)

        eff_timeout = float(timeout_s) if timeout_s is not None else self._default_timeout_s
        probe_spec = SynthesizedToolSpec(
            name=clean_name,
            version=next_ver,
            description=clean_desc,
            parameters_schema=dict(parameters_schema),
            code_ref_id="probe",
            script_path=None,
            cacheable=bool(cacheable),
            timeout_s=eff_timeout,
        )
        probe_tool = SubprocessScriptTool(
            probe_spec,
            allowed_read_roots=self._allowed_read_roots,
            inline_code=code,
        )
        probe_store = ArtifactStore()
        probe_ctx = ToolContext(store=probe_store, task_id=f"{task_id}_smoke", run_dir=run_dir)

        for idx, tc in enumerate(parsed_tests, start=1):
            res = probe_tool.execute(tc.args, probe_ctx)
            if res.ok != tc.expect_ok:
                return ToolResult(
                    ok=False,
                    error=(
                        f"Smoke test #{idx} failed: expected ok={tc.expect_ok}, got ok={res.ok} "
                        f"(error={res.error!r}, output={res.output!r})."
                    ),
                )
            out_val = res.output
            if ArtifactStore.is_artifact_handle(out_val):
                ref_id = ArtifactStore.extract_ref_id(out_val)
                if ref_id is not None:
                    try:
                        out_val = json.loads(probe_store.get_text(ref_id))
                    except Exception:  # noqa: BLE001
                        out_val = probe_store.get_text(ref_id)

            if "expect_equal" in tc.model_fields_set and out_val != tc.expect_equal:
                return ToolResult(
                    ok=False,
                    error=(
                        f"Smoke test #{idx} failed: expected output == {tc.expect_equal!r}, "
                        f"got {out_val!r}."
                    ),
                )
            if tc.expect_contains is not None:
                rendered = out_val if isinstance(out_val, str) else json.dumps(out_val, default=str)
                if tc.expect_contains not in rendered:
                    return ToolResult(
                        ok=False,
                        error=(
                            f"Smoke test #{idx} failed: expected {tc.expect_contains!r} in output, "
                            f"got {rendered[:300]!r}."
                        ),
                    )

        code_ref = store.put_text(
            code,
            mime_type="text/x-python",
            name=f"{clean_name}_v{next_ver}.py",
        )
        script_path_str: str | None = None
        if run_dir is not None:
            tool_dir = run_dir / "tools" / f"{clean_name}_v{next_ver}"
            py_path = tool_dir / "tool.py"
            manifest_path = tool_dir / "tool.json"
            _atomic_write_bytes(py_path, code.encode("utf-8"))
            script_path_str = str(py_path)

        final_spec = SynthesizedToolSpec(
            name=clean_name,
            version=next_ver,
            description=clean_desc,
            parameters_schema=dict(parameters_schema),
            code_ref_id=code_ref.ref_id,
            script_path=script_path_str,
            cacheable=bool(cacheable),
            timeout_s=eff_timeout,
        )
        if run_dir is not None:
            manifest_payload = {
                **final_spec.model_dump(),
                "smoke_tests": [tc.model_dump(exclude_unset=True) for tc in parsed_tests],
            }
            _atomic_write_bytes(
                manifest_path,
                (json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
            )

        registered_tool = SubprocessScriptTool(
            final_spec,
            allowed_read_roots=self._allowed_read_roots,
        )

        with self._lock:
            # Re-verify cap & version under lock in case of concurrent registration
            if clean_name not in self._synthesized_tools and len(self._synthesized_tools) >= self._max_synthesized:
                return ToolResult(
                    ok=False,
                    error=f"Synthesized tool cap reached (max_synthesized_tools={self._max_synthesized}).",
                )
            self._synthesized_tools[clean_name] = registered_tool
            self._version_counts[clean_name] = max(self._version_counts.get(clean_name, 0), next_ver)

        return ToolResult(
            ok=True,
            output={
                "name": clean_name,
                "version": next_ver,
                "code_ref_id": code_ref.ref_id,
                "script_path": script_path_str,
                "smoke_tests_passed": len(parsed_tests),
                "cacheable": bool(cacheable),
            },
            artifacts=[code_ref],
        )


class RegisterToolMetaTool:
    """Planner-only meta-tool to synthesize, smoke-test, and register a per-run Python tool."""

    name = "register_tool"
    description = (
        "Synthesize, smoke-test, and register a reusable Python tool (`def run(args, context): ...`) "
        "for this run. Requires valid JSON Schema parameters_schema and >=1 passing smoke_test."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Lowercase ASCII identifier (^[a-z][a-z0-9_]{1,63}$).",
            },
            "description": {"type": "string", "description": "Short description for workers."},
            "parameters_schema": {
                "type": "object",
                "description": "JSON Schema object describing args passed to run(args, context).",
            },
            "code": {
                "type": "string",
                "description": "Python source defining `def run(args: dict, context: dict) -> Any:`.",
            },
            "smoke_tests": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "args": {"type": "object"},
                        "expect_ok": {"type": "boolean", "default": True},
                        "expect_equal": {},
                        "expect_contains": {"type": "string"},
                    },
                },
                "description": "At least one deterministic smoke test that must pass before registration.",
            },
            "cacheable": {
                "type": "boolean",
                "default": False,
                "description": "Set true only if tool is pure/deterministic for identical args.",
            },
        },
        "required": ["name", "description", "parameters_schema", "code", "smoke_tests"],
    }

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return self._registry.register(
            name=str(args.get("name") or ""),
            description=str(args.get("description") or ""),
            parameters_schema=args.get("parameters_schema") or {},
            code=str(args.get("code") or ""),
            smoke_tests=args.get("smoke_tests") or (),
            store=ctx.store,
            run_dir=ctx.run_dir,
            task_id=ctx.task_id,
            cacheable=bool(args.get("cacheable", False)),
        )
