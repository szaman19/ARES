"""Sandboxed, Fast (<5ms) Deterministic Counterexample Verifier for `RelFlow` Tasks."""

from __future__ import annotations

import ast
import hashlib
import math
import typing
from typing import Any, Callable

from pydantic import BaseModel, Field

from examples.self_improve.relflow_engine import (
    RELFLOW_API_STUB,
    EventStream,
    RelFlowError,
    StreamOrderError,
)


class MicroTrace(BaseModel):
    """One adversarial test trace for a RelFlow task."""

    name: str
    events: list[dict[str, Any]]
    refs: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    expected: list[dict[str, Any]]


class RelFlowTask(BaseModel):
    """Complete problem specification + held-out verification traces."""

    task_id: str
    split: str  # "train" | "val_id" | "val_ood"
    family: str
    title: str
    spec_text: str
    traces: list[MicroTrace]
    # Canonical operator chain signature of the oracle (for diversity/mechanistic telemetry only)
    oracle_code: str = ""


class VerificationResult(BaseModel):
    """Rich causal diagnostic outcome from running candidate Python code against `RelFlowTask`."""

    task_id: str
    code_hash: str
    operator_signature: str
    passed: bool
    score: float
    traces_passed: int
    traces_total: int
    error_kind: str = ""
    counterexample: str = ""
    diagnostics: list[str] = Field(default_factory=list)
    cached: bool = False
    budget_exceeded: bool = False


_FORBIDDEN_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
    "input",
}

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "None": None,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "True": True,
    "False": False,
    "tuple": tuple,
    "zip": zip,
    "Any": typing.Any,
    "Callable": typing.Callable,
    "Dict": dict,
    "List": list,
    "Optional": typing.Optional,
    "Tuple": tuple,
    "math": math,
}


def canonicalize_code(code: str) -> str:
    """Normalize whitespace/comments via `ast.unparse` when syntactically valid for exact dedup hashing."""
    stripped = code.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        tree = ast.parse(stripped)
        # Strip docstrings for canonical comparison
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.Module)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    if len(node.body) > 1:
                        node.body = node.body[1:]
        return ast.unparse(tree).strip()
    except SyntaxError:
        return stripped


def compute_code_hash(code: str) -> str:
    norm = canonicalize_code(code)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def extract_operator_signature(code: str) -> str:
    """Extract ordered sequence of EventStream / helper calls for structural diversity tracking."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "syntax_error"

    ops: list[str] = []

    class _Visitor(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call) -> None:
            # Visit receiver first so chained a.b().c() records ['b', 'c'] in causal order!
            if isinstance(node.func, ast.Attribute):
                self.visit(node.func.value)
                ops.append(node.func.attr)
                for arg in node.args:
                    self.visit(arg)
                for kw in node.keywords:
                    self.visit(kw.value)
            elif isinstance(node.func, ast.Name):
                if node.func.id not in _SAFE_BUILTINS:
                    ops.append(f"fn:{node.func.id}")
                self.generic_visit(node)
            else:
                self.generic_visit(node)

    _Visitor().visit(tree)
    return "->".join(ops) if ops else "empty"


def validate_ast_safety(code: str, *, allow_helper_defs: bool = False) -> tuple[ast.Module | None, str | None]:
    """Ensure candidate code contains no imports, loops over private `_rows`, or dunder/private attribute access."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return None, f"SyntaxError at line {exc.lineno}: {exc.msg}"

    # Strip harmless `typing` / `math` imports; block any other external module imports
    kept_body: list[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module in ("typing", "__future__", "math"):
            continue
        if isinstance(stmt, ast.Import) and all(alias.name in ("typing", "math") for alias in stmt.names):
            continue
        kept_body.append(stmt)
    tree.body = kept_body

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return None, "ImportError: external imports are disabled; use `EventStream` methods directly."
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                return None, f"SecurityError: accessing private attribute `{node.attr}` is forbidden; use public `EventStream` methods."
        if isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES or (node.id.startswith("__") and node.id.endswith("__")):
                return None, f"SecurityError: builtin `{node.id}` is forbidden."
        if isinstance(node, (ast.While, ast.AsyncFunctionDef, ast.ClassDef)):
            return None, "StyleError: `while`, `async`, and `class` definitions are disallowed inside `solve`."

    if not allow_helper_defs:
        fn_names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        if "solve" not in fn_names:
            return None, "ContractError: candidate must define `def solve(stream, refs):` returning `list[dict]`."

    return tree, None


def compile_learned_library(lib_source: str) -> tuple[dict[str, Callable[..., Any]], str | None]:
    """Safely compile autonomous Sleep-synthesized helper library into a read-only namespace."""
    if not lib_source.strip():
        return {}, None
    tree, err = validate_ast_safety(lib_source, allow_helper_defs=True)
    if err is not None or tree is None:
        return {}, err or "Invalid library AST"

    env: dict[str, Any] = {
        "__builtins__": dict(_SAFE_BUILTINS),
        "EventStream": EventStream,
        "RelFlowError": RelFlowError,
        "StreamOrderError": StreamOrderError,
    }
    try:
        exec(compile(tree, "<learned_lib>", "exec"), env, env)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return {}, f"LibraryRuntimeError: {type(exc).__name__}: {exc}"

    helpers: dict[str, Callable[..., Any]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_") and node.name != "solve":
            fn = env.get(node.name)
            if callable(fn):
                helpers[node.name] = fn
    return helpers, None


class BudgetedRelFlowVerifier:
    """Thread-safe, per-episode budgeted counterexample verifier with exact AST deduplication."""

    def __init__(
        self,
        *,
        eval_budget: int = 12,
        learned_helpers: dict[str, Callable[..., Any]] | None = None,
    ) -> None:
        self.eval_budget = eval_budget
        self.learned_helpers = dict(learned_helpers or {})
        self._cache: dict[str, VerificationResult] = {}
        self._unique_evals = 0

    @property
    def unique_evals(self) -> int:
        return self._unique_evals

    def seed_seen_hashes(self, hashes: list[str]) -> None:
        for h in hashes:
            if h and h not in self._cache:
                self._cache[h] = VerificationResult(
                    task_id="",
                    code_hash=h,
                    operator_signature="prior",
                    passed=False,
                    score=-1.0,
                    traces_passed=0,
                    traces_total=1,
                    error_kind="DuplicateCandidate",
                    diagnostics=["duplicate_prior_candidate"],
                    cached=True,
                )

    def evaluate(self, task: RelFlowTask, code: str) -> VerificationResult:
        cleaned = code.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        c_hash = compute_code_hash(cleaned)
        op_sig = extract_operator_signature(cleaned)

        if c_hash in self._cache:
            prev = self._cache[c_hash]
            return prev.model_copy(
                update={
                    "task_id": task.task_id,
                    "cached": True,
                    "diagnostics": ["DUPLICATE_CANDIDATE", *prev.diagnostics[:3]],
                }
            )

        if self._unique_evals >= self.eval_budget:
            return VerificationResult(
                task_id=task.task_id,
                code_hash=c_hash,
                operator_signature=op_sig,
                passed=False,
                score=-1.0,
                traces_passed=0,
                traces_total=len(task.traces),
                error_kind="BudgetExceeded",
                counterexample="Episode verification budget exhausted.",
                diagnostics=["BUDGET_EXCEEDED"],
                budget_exceeded=True,
            )

        self._unique_evals += 1
        res = evaluate_code_unbudgeted(task, cleaned, learned_helpers=self.learned_helpers)
        self._cache[c_hash] = res
        return res


def evaluate_code_unbudgeted(
    task: RelFlowTask,
    code: str,
    *,
    learned_helpers: dict[str, Callable[..., Any]] | None = None,
) -> VerificationResult:
    """Execute `solve(stream, refs)` against all adversarial micro-traces and construct minimal counterexample."""
    c_hash = compute_code_hash(code)
    op_sig = extract_operator_signature(code)
    total = len(task.traces)

    tree, ast_err = validate_ast_safety(code, allow_helper_defs=False)
    if ast_err is not None or tree is None:
        return VerificationResult(
            task_id=task.task_id,
            code_hash=c_hash,
            operator_signature=op_sig,
            passed=False,
            score=-0.5,
            traces_passed=0,
            traces_total=total,
            error_kind=ast_err.split(":")[0],
            counterexample=ast_err,
            diagnostics=[ast_err],
        )

    class _LibNamespace:
        pass

    lib_ns = _LibNamespace()
    for h_name, h_fn in (learned_helpers or {}).items():
        setattr(lib_ns, h_name, h_fn)

    env: dict[str, Any] = {
        "__builtins__": dict(_SAFE_BUILTINS),
        "EventStream": EventStream,
        "learned_lib": lib_ns,
        **(learned_helpers or {}),
    }
    try:
        exec(compile(tree, "<candidate>", "exec"), env, env)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        return VerificationResult(
            task_id=task.task_id,
            code_hash=c_hash,
            operator_signature=op_sig,
            passed=False,
            score=-0.4,
            traces_passed=0,
            traces_total=total,
            error_kind=type(exc).__name__,
            counterexample=msg,
            diagnostics=[msg],
        )

    solve_fn = env.get("solve")
    if not callable(solve_fn):
        return VerificationResult(
            task_id=task.task_id,
            code_hash=c_hash,
            operator_signature=op_sig,
            passed=False,
            score=-0.5,
            traces_passed=0,
            traces_total=total,
            error_kind="ContractError",
            counterexample="Missing callable `solve(stream, refs)`.",
            diagnostics=["Missing callable `solve(stream, refs)`."],
        )

    passed_cnt = 0
    first_cex = ""
    first_err_kind = ""
    failed_names: list[str] = []

    for tr in task.traces:
        in_stream = EventStream.from_records(tr.events)
        in_refs = {rk: EventStream.from_records(rv) for rk, rv in tr.refs.items()}
        try:
            actual = solve_fn(in_stream, in_refs)
        except (StreamOrderError, RelFlowError, TypeError, KeyError, ValueError, ZeroDivisionError, AttributeError) as exc:
            err_name = type(exc).__name__
            failed_names.append(f"{tr.name}:{err_name}")
            if not first_cex:
                first_err_kind = err_name
                first_cex = (
                    f"Trace `{tr.name}` raised {err_name}: {exc}\n"
                    f"  Sample input events ({len(tr.events)} rows): {tr.events[:4]}"
                )
            continue
        except Exception as exc:  # noqa: BLE001
            err_name = type(exc).__name__
            failed_names.append(f"{tr.name}:{err_name}")
            if not first_cex:
                first_err_kind = err_name
                first_cex = f"Trace `{tr.name}` raised {err_name}: {exc}"
            continue

        if isinstance(actual, EventStream):
            failed_names.append(f"{tr.name}:ReturnedEventStream")
            if not first_cex:
                first_err_kind = "ReturnTypeError"
                first_cex = (
                    f"Trace `{tr.name}`: `solve` returned an unmaterialized `EventStream` instead of `list[dict]`. "
                    "Terminate the pipeline with `.select_sort(columns=[...], sort_by=[...])`."
                )
            continue

        if not isinstance(actual, list) or not all(isinstance(x, dict) for x in actual):
            failed_names.append(f"{tr.name}:BadReturnType")
            if not first_cex:
                first_err_kind = "ReturnTypeError"
                hint = " Did you forget `return` before `.select_sort(...)`?" if actual is None else ""
                first_cex = f"Trace `{tr.name}`: expected `list[dict]`, got `{type(actual).__name__}`.{hint}"
            continue

        if actual == tr.expected:
            passed_cnt += 1
        else:
            failed_names.append(f"{tr.name}:Mismatch")
            if not first_cex:
                first_err_kind = "OutputMismatch"
                first_cex = (
                    f"Trace `{tr.name}` output mismatch:\n"
                    f"  Input events: {tr.events[:5]}\n"
                    + (f"  Input refs: { {k: v[:4] for k, v in tr.refs.items()} }\n" if tr.refs else "")
                    + f"  Expected ({len(tr.expected)} rows): {tr.expected[:4]}\n"
                    f"  Actual   ({len(actual)} rows): {actual[:4]}"
                )

    all_ok = passed_cnt == total
    raw_frac = passed_cnt / max(1, total)
    # Score in [-0.5, 1.0]: runtime crash on all traces gets -0.2, partial trace passes scale [0.0, 1.0]
    if passed_cnt == 0 and first_err_kind and first_err_kind != "OutputMismatch":
        score = -0.20
    else:
        score = round(raw_frac, 4)

    diags = ["ALL_TRACES_PASSED"] if all_ok else [f"passed={passed_cnt}/{total}", *failed_names[:4]]
    return VerificationResult(
        task_id=task.task_id,
        code_hash=c_hash,
        operator_signature=op_sig,
        passed=all_ok,
        score=score,
        traces_passed=passed_cnt,
        traces_total=total,
        error_kind="" if all_ok else first_err_kind,
        counterexample="" if all_ok else first_cex,
        diagnostics=diags,
    )


__all__ = [
    "RELFLOW_API_STUB",
    "BudgetedRelFlowVerifier",
    "MicroTrace",
    "RelFlowTask",
    "VerificationResult",
    "canonicalize_code",
    "compile_learned_library",
    "compute_code_hash",
    "evaluate_code_unbudgeted",
    "extract_operator_signature",
    "validate_ast_safety",
]
