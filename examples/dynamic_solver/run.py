"""Quickstart demonstrating L2 Solver + CommandVerifier + built-in tools + HTML trace."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ares.ext.llm.base import LLMClient, LLMMessage, LLMResponse, LLMUsage
from ares.ext.solver import (
    CommandVerifier,
    DataSource,
    ProblemSpec,
    SolveResult,
    Solver,
    SolverConfig,
)
from ares.ext.tools import (
    ListDirTool,
    PythonExecTool,
    ReadArtifactTool,
    ReadFileTool,
    SearchTextTool,
)
from ares.ext.viz import write_visualizer_html
from ares.types import RunBudget


class _ScriptedQuickstartLLM:
    """Deterministic offline mock illustrating plan -> tool_call -> propose -> verify."""

    def __init__(self, role: str) -> None:
        self.role = role
        self._step = 0

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        system: str | None = None,
        response_model: type[Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        _ = (system, response_model, temperature, max_tokens)
        self._step += 1
        prompt = messages[-1].content if messages else ""

        if self.role == "planner":
            if self._step == 1:
                payload: dict[str, Any] = {
                    "summary": "Scan workspace files and compute verified formula",
                    "tasks": [
                        {
                            "id": "find_inputs",
                            "title": "Inspect data files and compute LEFT * RIGHT + 100",
                            "instructions": "Use search_text/read_file and run_python to compute LEFT * RIGHT + 100.",
                            "kind": "work",
                        }
                    ],
                }
            else:
                payload = {"action": "stop", "summary": "Completed."}
        else:
            if "ToolTrace" not in prompt:
                payload = {
                    "action": "tool_call",
                    "tool_call": {"name": "search_text", "args": {"pattern": "="}},
                }
            elif "run_python" not in prompt:
                payload = {
                    "action": "tool_call",
                    "tool_call": {
                        "name": "run_python",
                        "args": {"code": "print(17 * 23 + 100)"},
                    },
                }
            else:
                payload = {
                    "action": "propose",
                    "summary": "Computed 17 * 23 + 100 = 491",
                    "candidate": 491,
                }

        return LLMResponse(
            text=json.dumps(payload),
            usage=LLMUsage(prompt_tokens=40, completion_tokens=20, total_tokens=60),
        )


def _build_workspace(workspace_dir: Path) -> tuple[Path, Path]:
    data_dir = workspace_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "part_a.txt").write_text("LEFT=17\n", encoding="utf-8")
    (data_dir / "part_b.txt").write_text("RIGHT=23\n", encoding="utf-8")
    (data_dir / "noise.txt").write_text("background telemetry line\n", encoding="utf-8")

    verifier_script = workspace_dir / "verify_formula.py"
    verifier_script.write_text(
        "import json, sys\n"
        "cand = json.load(sys.stdin)\n"
        "try:\n"
        "    val = int(str(cand).strip())\n"
        "except Exception:\n"
        "    val = None\n"
        "ok = (val == 491)\n"
        "print(json.dumps({'passed': ok, 'score': 1.0 if ok else 0.0, 'diagnostics': f'got={val}, expected=491'}))\n",
        encoding="utf-8",
    )
    return data_dir, verifier_script


def run_quickstart(
    *,
    planner_llm: LLMClient,
    worker_llm: LLMClient | None = None,
    run_dir: str | Path | None = None,
    viz_out: str | Path | None = None,
) -> SolveResult:
    """Execute the Dynamic Solver quickstart against a self-contained workspace."""
    with tempfile.TemporaryDirectory(prefix="ares_dyn_ws_") as tmp_ws:
        data_dir, verifier_script = _build_workspace(Path(tmp_ws))
        spec = ProblemSpec(
            goal=(
                f"Find integers LEFT and RIGHT inside {data_dir}, compute "
                "LEFT * RIGHT + 100 using run_python, and propose that integer."
            ),
            constraints=["Propose only the final integer candidate."],
            data_sources=[DataSource(name="data", kind="dir", uri=str(data_dir))],
        )
        verifier = CommandVerifier([sys.executable, str(verifier_script)], result_mode="json")
        tools = [
            ListDirTool([data_dir]),
            ReadFileTool([data_dir]),
            SearchTextTool([data_dir]),
            PythonExecTool(timeout_s=10.0),
            ReadArtifactTool(),
        ]
        solver = Solver(
            planner_llm=planner_llm,
            worker_llm=worker_llm,
            tools=tools,
            config=SolverConfig(budget=RunBudget(max_tasks=30), max_concurrent=2, max_replans=3),
        )
        result = solver.solve(spec, verifier, run_dir=run_dir)
        if viz_out is not None and run_dir is not None:
            write_visualizer_html(viz_out, run_dir=run_dir, title="ARES Dynamic Solver Quickstart")
        return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ARES L2 Dynamic Solver Quickstart")
    parser.add_argument("--mock", action="store_true", help="Use offline mock LLM clients")
    parser.add_argument("--planner-base-url", default=None, help="OpenAI-compatible planner base URL")
    parser.add_argument("--planner-model", default="qwen3.8:latest", help="Planner model name")
    parser.add_argument("--worker-base-url", default=None, help="Optional worker base URL")
    parser.add_argument("--worker-model", default=None, help="Optional smaller worker model name")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var for API key")
    parser.add_argument("--run-dir", default=None, help="Directory to write Solver bundle")
    parser.add_argument("--viz-out", default=None, help="Optional path to export HTML visualizer")
    parser.add_argument("--json", action="store_true", help="Print SolveResult JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    use_mock = args.mock or not args.planner_base_url

    if use_mock:
        planner_llm: LLMClient = _ScriptedQuickstartLLM("planner")
        worker_llm: LLMClient | None = _ScriptedQuickstartLLM("worker")
    else:
        from ares.ext.llm.openai_compat import OpenAICompatClient

        api_key = os.environ.get(args.api_key_env, "") or "ollama"
        planner_llm = OpenAICompatClient(
            base_url=args.planner_base_url,
            model=args.planner_model,
            api_key=api_key,
            timeout_s=120.0,
            max_validation_retries=2,
        )
        worker_llm = None
        if args.worker_model or args.worker_base_url:
            worker_llm = OpenAICompatClient(
                base_url=args.worker_base_url or args.planner_base_url,
                model=args.worker_model or args.planner_model,
                api_key=api_key,
                timeout_s=120.0,
                max_validation_retries=2,
            )

    tmp_run: tempfile.TemporaryDirectory[str] | None = None
    resolved_run_dir = args.run_dir
    if resolved_run_dir is None and args.viz_out is not None:
        tmp_run = tempfile.TemporaryDirectory(prefix="ares_dyn_run_")
        resolved_run_dir = tmp_run.name

    try:
        res = run_quickstart(
            planner_llm=planner_llm,
            worker_llm=worker_llm,
            run_dir=resolved_run_dir,
            viz_out=args.viz_out,
        )
    finally:
        if tmp_run is not None:
            tmp_run.cleanup()

    if args.json:
        print(res.model_dump_json(indent=2))
    else:
        print(
            f"Status: {res.status} | Solution: {res.solution!r} | "
            f"Tasks: {res.stats.tasks_completed}/{res.stats.tasks_total} | "
            f"Usage: {res.usage.total_tokens} tokens ({res.usage.llm_calls} calls)"
        )
    return 0 if res.status == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
