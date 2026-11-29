"""CLI entrypoint for ARES L2 Solver (`python -m ares.ext.solver` / `ares-solve`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ares.ext.llm.base import LLMClient
from ares.ext.solver.models import ProblemSpec, SolverConfig, SpecValidationError
from ares.ext.solver.schemas import export_contract_schemas, get_contract_schemas
from ares.ext.solver.solver import Solver, StubLLMClient
from ares.ext.solver.validation import validate
from ares.ext.solver.verifier import CommandVerifier
from ares.types import RunBudget


def _load_json_file(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _parse_provide_items(items: list[str]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --provide value {item!r}; expected <key>=<json>")
        key, raw_val = item.split("=", 1)
        if not key:
            raise ValueError(f"Empty key in --provide {item!r}")
        parsed[key] = json.loads(raw_val)
    return parsed


def _build_llm_from_args(
    *,
    base_url: str | None,
    model: str | None,
    api_key_env: str | None,
    stub_response: str | None,
) -> LLMClient:
    if base_url and model:
        try:
            from ares.ext.llm.openai_compat import OpenAICompatClient
        except ModuleNotFoundError as exc:
            raise ImportError(
                'Optional LLM dependencies are not installed; install with `pip install "ares-sdk[llm]"`.'
            ) from exc
        api_key = os.environ.get(api_key_env, "") if api_key_env else None
        return OpenAICompatClient(base_url=base_url, model=model, api_key=api_key or None)
    if stub_response is not None:
        try:
            decoded = json.loads(stub_response)
            return StubLLMClient(decoded)
        except json.JSONDecodeError:
            return StubLLMClient(stub_response)
    return StubLLMClient()


def _cmd_validate(args: argparse.Namespace) -> int:
    raw_spec = _load_json_file(args.problem)
    verifier = CommandVerifier(
        args.verifier_cmd,
        cwd=args.verifier_cwd,
        timeout_s=args.verifier_timeout,
        result_mode=args.verifier_mode,
    )
    report = validate(raw_spec, verifier)
    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        status = "OK" if report.ok else "INVALID"
        print(f"Validation: {status} ({len(report.issues)} issue(s))")
        for issue in report.issues:
            print(f"  [{issue.severity}] {issue.code} at {issue.path}: {issue.message}")
    return 0 if report.ok else 2


def _cmd_solve(args: argparse.Namespace) -> int:
    raw_spec = _load_json_file(args.problem)
    verifier = CommandVerifier(
        args.verifier_cmd,
        cwd=args.verifier_cwd,
        timeout_s=args.verifier_timeout,
        result_mode=args.verifier_mode,
    )
    report = validate(raw_spec, verifier)
    if not report.ok:
        if args.json:
            print(report.model_dump_json(indent=2))
        else:
            for issue in report.issues:
                print(f"[{issue.code}] {issue.path}: {issue.message}", file=sys.stderr)
        return 2

    spec = ProblemSpec.model_validate(raw_spec)
    planner_llm = _build_llm_from_args(
        base_url=args.planner_base_url,
        model=args.planner_model,
        api_key_env=args.planner_api_key_env,
        stub_response=args.stub_response,
    )
    worker_llm: LLMClient | None = None
    if args.worker_base_url and args.worker_model:
        worker_llm = _build_llm_from_args(
            base_url=args.worker_base_url,
            model=args.worker_model,
            api_key_env=args.worker_api_key_env,
            stub_response=args.stub_response,
        )

    budget = RunBudget(
        max_tasks=args.max_tasks,
        max_tokens=args.max_tokens,
    )
    config = SolverConfig(
        budget=budget,
        max_concurrent=args.max_concurrent,
        validate_before_run=True,
    )
    solver = Solver(planner_llm=planner_llm, worker_llm=worker_llm, config=config)

    try:
        result = solver.solve(spec, verifier, run_dir=args.run_dir)
    except SpecValidationError as exc:
        if args.json:
            print(exc.report.model_dump_json(indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        print(f"Run ID: {result.run_id} status={result.status} summary={result.summary}")
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    planner_llm = _build_llm_from_args(
        base_url=args.planner_base_url,
        model=args.planner_model,
        api_key_env=args.planner_api_key_env,
        stub_response=args.stub_response,
    )
    worker_llm: LLMClient | None = None
    if args.worker_base_url and args.worker_model:
        worker_llm = _build_llm_from_args(
            base_url=args.worker_base_url,
            model=args.worker_model,
            api_key_env=args.worker_api_key_env,
            stub_response=args.stub_response,
        )

    solver = Solver(planner_llm=planner_llm, worker_llm=worker_llm)
    verifier = (
        CommandVerifier(
            args.verifier_cmd,
            cwd=args.verifier_cwd,
            timeout_s=args.verifier_timeout,
            result_mode=args.verifier_mode,
        )
        if args.verifier_cmd
        else None
    )
    resume_inputs = _parse_provide_items(args.provide)
    budget_override = None
    if args.max_tasks is not None or args.max_tokens is not None:
        budget_override = RunBudget(
            max_tasks=args.max_tasks if args.max_tasks is not None else 500,
            max_tokens=args.max_tokens,
        )

    try:
        result = solver.resume(
            args.run_dir,
            resume_inputs=resume_inputs or None,
            guidance=args.guidance,
            budget=budget_override,
            verifier=verifier,
        )
    except SpecValidationError as exc:
        if args.json:
            print(exc.report.model_dump_json(indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        print(f"Run ID: {result.run_id} status={result.status} summary={result.summary}")
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    if args.out_dir:
        written = export_contract_schemas(args.out_dir)
        payload = {name: str(path) for name, path in written.items()}
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        schemas = get_contract_schemas()
        print(json.dumps(schemas, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the ArgumentParser for ``ares.ext.solver`` CLI."""
    parser = argparse.ArgumentParser(
        prog="ares-solve",
        description="ARES L2 Dynamic Solver CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    val_p = subparsers.add_parser("validate", help="Pre-flight validate a ProblemSpec and verifier")
    val_p.add_argument("problem", help="Path to ProblemSpec JSON file")
    val_p.add_argument("--verifier-cmd", required=True, help="Shell command for CommandVerifier")
    val_p.add_argument("--verifier-cwd", default=None, help="Working directory for verifier")
    val_p.add_argument("--verifier-timeout", type=float, default=60.0, help="Verifier timeout (s)")
    val_p.add_argument(
        "--verifier-mode",
        choices=("exit_code_or_json", "json", "exit_code"),
        default="exit_code_or_json",
        help="CommandVerifier output parsing mode",
    )
    val_p.add_argument("--json", action="store_true", help="Print ValidationReport JSON")
    val_p.set_defaults(handler=_cmd_validate)

    solve_p = subparsers.add_parser("solve", help="Solve a ProblemSpec using ARES Solver")
    solve_p.add_argument("problem", help="Path to ProblemSpec JSON file")
    solve_p.add_argument("--verifier-cmd", required=True, help="Shell command for CommandVerifier")
    solve_p.add_argument("--verifier-cwd", default=None, help="Working directory for verifier")
    solve_p.add_argument("--verifier-timeout", type=float, default=60.0, help="Verifier timeout (s)")
    solve_p.add_argument(
        "--verifier-mode",
        choices=("exit_code_or_json", "json", "exit_code"),
        default="exit_code_or_json",
        help="CommandVerifier output parsing mode",
    )
    solve_p.add_argument("--run-dir", default=None, help="Output bundle directory")
    solve_p.add_argument("--planner-base-url", default=None, help="OpenAI-compatible planner base URL")
    solve_p.add_argument("--planner-model", default=None, help="Planner model name")
    solve_p.add_argument("--planner-api-key-env", default=None, help="Env var for planner API key")
    solve_p.add_argument("--worker-base-url", default=None, help="OpenAI-compatible worker base URL")
    solve_p.add_argument("--worker-model", default=None, help="Worker model name")
    solve_p.add_argument("--worker-api-key-env", default=None, help="Env var for worker API key")
    solve_p.add_argument("--max-tasks", type=int, default=500, help="Maximum tasks in RunBudget")
    solve_p.add_argument("--max-tokens", type=int, default=None, help="Maximum tokens in RunBudget")
    solve_p.add_argument("--max-concurrent", type=int, default=4, help="Maximum concurrent workers")
    solve_p.add_argument("--stub-response", default=None, help="JSON/text response for StubLLMClient")
    solve_p.add_argument("--json", action="store_true", help="Print SolveResult JSON")
    solve_p.set_defaults(handler=_cmd_solve)

    res_p = subparsers.add_parser("resume", help="Resume a suspended or incomplete Solver run")
    res_p.add_argument("run_dir", help="Existing Solver run_dir")
    res_p.add_argument(
        "--provide",
        action="append",
        default=[],
        metavar="KEY=JSON",
        help="Input value keyed by request_id or task_id (repeatable)",
    )
    res_p.add_argument("--guidance", default=None, help="Extra steering guidance for replanning")
    res_p.add_argument("--max-tasks", type=int, default=None, help="Override RunBudget.max_tasks")
    res_p.add_argument("--max-tokens", type=int, default=None, help="Override RunBudget.max_tokens")
    res_p.add_argument("--verifier-cmd", default=None, help="Optional CommandVerifier override")
    res_p.add_argument("--verifier-cwd", default=None, help="Working directory for verifier")
    res_p.add_argument("--verifier-timeout", type=float, default=60.0, help="Verifier timeout (s)")
    res_p.add_argument(
        "--verifier-mode",
        choices=("exit_code_or_json", "json", "exit_code"),
        default="exit_code_or_json",
        help="CommandVerifier output parsing mode",
    )
    res_p.add_argument("--planner-base-url", default=None, help="OpenAI-compatible planner base URL")
    res_p.add_argument("--planner-model", default=None, help="Planner model name")
    res_p.add_argument("--planner-api-key-env", default=None, help="Env var for planner API key")
    res_p.add_argument("--worker-base-url", default=None, help="OpenAI-compatible worker base URL")
    res_p.add_argument("--worker-model", default=None, help="Worker model name")
    res_p.add_argument("--worker-api-key-env", default=None, help="Env var for worker API key")
    res_p.add_argument("--stub-response", default=None, help="JSON/text response for StubLLMClient")
    res_p.add_argument("--json", action="store_true", help="Print SolveResult JSON")
    res_p.set_defaults(handler=_cmd_resume)

    sch_p = subparsers.add_parser("schema", help="Export frozen L2 contract JSON Schemas")
    sch_p.add_argument("--out-dir", default=None, help="Directory to write <Model>.schema.json files")
    sch_p.add_argument("--json", action="store_true", help="Emit JSON output")
    sch_p.set_defaults(handler=_cmd_schema)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.handler(args))
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
