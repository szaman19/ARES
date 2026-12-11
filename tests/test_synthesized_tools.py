"""Tests for Option A per-run synthesized tools, verification gates, and worker request_tool(name)."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ares.ext.llm.base import LLMMessage, LLMResponse, LLMUsage
from ares.ext.solver import (
    CallableVerifier,
    DataSource,
    ProblemSpec,
    Solver,
    SolverConfig,
    VerificationResult,
)
from ares.ext.tools import (
    FunctionTool,
    RegisterToolMetaTool,
    SubprocessScriptTool,
    SynthesizedToolSpec,
    ToolContext,
    ToolRegistry,
    ToolResult,
)
from ares.store import ArtifactStore


class _MockLLM:
    def __init__(
        self,
        responder: Callable[[list[dict[str, str]], str | None, int], dict[str, Any]],
    ) -> None:
        self._responder = responder
        self._lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        system: str | None = None,
        response_model: type[Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        _ = (response_model, temperature, max_tokens)
        msg_dicts = [{"role": m.role, "content": m.content} for m in messages]
        with self._lock:
            idx = len(self.calls)
            self.calls.append({"index": idx, "system": system, "messages": msg_dicts})
        payload = self._responder(msg_dicts, system, idx)
        return LLMResponse(
            text=json.dumps(payload),
            usage=LLMUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        )


def test_subprocess_script_tool_execution_print_isolation_spill_timeout_and_fallback(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    code = (
        "def run(args, context):\n"
        "    print('debug noise that must not corrupt stdout json')\n"
        "    return {'sum': int(args['a']) + int(args['b']), 'task': context['task_id']}\n"
    )
    ref = store.put_text(code, mime_type="text/x-python", name="add_v1.py")
    script_path = tmp_path / "add_v1.py"
    script_path.write_text(code, encoding="utf-8")

    spec = SynthesizedToolSpec(
        name="add_nums",
        version=1,
        description="Add two numbers",
        parameters_schema={"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
        code_ref_id=ref.ref_id,
        script_path=str(script_path),
        cacheable=True,
        timeout_s=5.0,
    )
    tool = SubprocessScriptTool(spec, max_inline_bytes=120)
    ctx = ToolContext(store=store, task_id="t_1", run_dir=tmp_path)

    res = tool.execute({"a": 4, "b": 9}, ctx)
    assert res.ok is True
    assert res.output == {"sum": 13, "task": "t_1"}
    assert tool.cache_version == f"v1:{ref.ref_id}"

    # Fallback to ArtifactStore when materialized script_path is missing
    script_path.unlink()
    res_fallback = tool.execute({"a": 2, "b": 3}, ctx)
    assert res_fallback.ok is True
    assert res_fallback.output == {"sum": 5, "task": "t_1"}

    # Oversized output spills to ArtifactStore
    big_code = "def run(args, context):\n    return 'X' * 500\n"
    big_ref = store.put_text(big_code, name="big_v1.py")
    big_tool = SubprocessScriptTool(
        SynthesizedToolSpec(
            name="big_out",
            version=1,
            description="Big output",
            parameters_schema={"type": "object"},
            code_ref_id=big_ref.ref_id,
        ),
        max_inline_bytes=120,
    )
    big_res = big_tool.execute({}, ctx)
    assert big_res.ok is True
    assert ArtifactStore.is_artifact_handle(big_res.output)
    assert len(big_res.artifacts) == 1

    # Timeout enforcement
    slow_code = "import time\ndef run(args, context):\n    time.sleep(5)\n    return 1\n"
    slow_ref = store.put_text(slow_code, name="slow_v1.py")
    slow_tool = SubprocessScriptTool(
        SynthesizedToolSpec(
            name="slow_tool",
            version=1,
            description="Sleeps",
            parameters_schema={"type": "object"},
            code_ref_id=slow_ref.ref_id,
            timeout_s=0.15,
        ),
    )
    slow_res = slow_tool.execute({}, ctx)
    assert slow_res.ok is False
    assert "timed out" in (slow_res.error or "").lower()


def test_tool_registry_verification_gates_and_materialization(tmp_path: Path) -> None:
    static_fn = FunctionTool(
        name="static_helper",
        description="Caller static tool",
        parameters_schema={"type": "object"},
        fn=lambda args, ctx: "ok",
    )
    reg = ToolRegistry([static_fn], max_synthesized=2)
    store = ArtifactStore(tmp_path / "artifacts")
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    # Reject invalid name, reserved name, and static overwrite
    assert not reg.register(
        name="Bad-Name",
        description="desc",
        parameters_schema={"type": "object"},
        code="def run(args, context): return 1",
        smoke_tests=[{"args": {}, "expect_equal": 1}],
        store=store,
        run_dir=run_dir,
        task_id="plan_1",
    ).ok
    assert not reg.register(
        name="proc_hack",
        description="desc",
        parameters_schema={"type": "object"},
        code="def run(args, context): return 1",
        smoke_tests=[{"args": {}, "expect_equal": 1}],
        store=store,
        run_dir=run_dir,
        task_id="plan_1",
    ).ok
    assert not reg.register(
        name="static_helper",
        description="desc",
        parameters_schema={"type": "object"},
        code="def run(args, context): return 1",
        smoke_tests=[{"args": {}, "expect_equal": 1}],
        store=store,
        run_dir=run_dir,
        task_id="plan_1",
    ).ok

    # Reject syntax error, missing run(), missing smoke_tests, failing smoke test
    for kwargs in [
        {
            "name": "bad_syn",
            "parameters_schema": {"type": "object"},
            "code": "def run(args, context):\n    return (",
            "smoke_tests": [{"args": {}}],
        },
        {
            "name": "no_run",
            "parameters_schema": {"type": "object"},
            "code": "def helper(args): return 1",
            "smoke_tests": [{"args": {}}],
        },
        {
            "name": "no_tests",
            "parameters_schema": {"type": "object"},
            "code": "def run(args, context): return 1",
            "smoke_tests": [],
        },
        {
            "name": "fail_smoke",
            "parameters_schema": {"type": "object"},
            "code": "def run(args, context): return 42",
            "smoke_tests": [{"args": {}, "expect_equal": 99}],
        },
    ]:
        bad = reg.register(
            description="desc",
            store=store,
            run_dir=run_dir,
            task_id="plan_1",
            **kwargs,
        )
        assert bad.ok is False
        assert reg.get(kwargs["name"]) is None
    assert not (run_dir / "tools").exists()

    # Valid registration materializes <run_dir>/tools/<name>_v1/
    good = reg.register(
        name="double_val",
        description="Doubles x",
        parameters_schema={"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
        code="def run(args, context):\n    return {'val': args['x'] * 2}\n",
        smoke_tests=[{"args": {"x": 5}, "expect_equal": {"val": 10}}],
        store=store,
        run_dir=run_dir,
        task_id="plan_1",
        cacheable=True,
    )
    assert good.ok is True
    assert good.output["version"] == 1
    assert (run_dir / "tools" / "double_val_v1" / "tool.py").is_file()
    assert (run_dir / "tools" / "double_val_v1" / "tool.json").is_file()

    # Version bump on same name works; third distinct tool hits cap=2
    v2 = reg.register(
        name="double_val",
        description="Triples x",
        parameters_schema={"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
        code="def run(args, context):\n    return {'val': args['x'] * 3}\n",
        smoke_tests=[{"args": {"x": 5}, "expect_equal": {"val": 15}}],
        store=store,
        run_dir=run_dir,
        task_id="plan_1",
    )
    assert v2.ok is True
    assert v2.output["version"] == 2

    t2 = reg.register(
        name="second_tool",
        description="Second",
        parameters_schema={"type": "object"},
        code="def run(args, context): return 'ok'",
        smoke_tests=[{"args": {}, "expect_contains": "ok"}],
        store=store,
        run_dir=run_dir,
        task_id="plan_1",
    )
    assert t2.ok is True

    capped = reg.register(
        name="third_tool",
        description="Over cap",
        parameters_schema={"type": "object"},
        code="def run(args, context): return 'no'",
        smoke_tests=[{"args": {}, "expect_equal": "no"}],
        store=store,
        run_dir=run_dir,
        task_id="plan_1",
    )
    assert capped.ok is False
    assert "cap reached" in (capped.error or "").lower()


def test_allow_tool_synthesis_false_hides_register_tool(tmp_path: Path) -> None:
    planner = _MockLLM(
        lambda msgs, sys, idx: {
            "summary": "Plan single worker",
            "tasks": [{"id": "w1", "title": "Work", "instructions": "Emit 42", "kind": "work"}],
        }
    )
    worker = _MockLLM(
        lambda msgs, sys, idx: {"action": "propose", "candidate": 42, "summary": "done"}
    )
    verifier = CallableVerifier(
        lambda cand, ctx: VerificationResult(passed=(cand == 42), score=1.0 if cand == 42 else 0.0)
    )
    solver = Solver(
        planner_llm=planner,
        worker_llm=worker,
        config=SolverConfig(allow_tool_synthesis=False),
    )
    res = solver.solve(ProblemSpec(goal="Return 42"), verifier, run_dir=tmp_path / "run_off")
    assert res.status == "verified"
    assert "register_tool" not in planner.calls[0]["messages"][0]["content"]


def test_e2e_upfront_plan_synthesis_with_smoke_repair_and_scoping(tmp_path: Path) -> None:
    data_file = tmp_path / "records.csv"
    data_file.write_text("k,v\nalpha,19\nbeta,23\n", encoding="utf-8")

    def planner_fn(msgs: list[dict[str, str]], system: str | None, idx: int) -> dict[str, Any]:
        body = msgs[0]["content"]
        if idx == 0:
            # First attempt has a deliberate bug that fails the smoke test
            return {
                "summary": "Synthesize CSV summer (v1 buggy)",
                "tool_call": {
                    "name": "register_tool",
                    "args": {
                        "name": "sum_csv",
                        "description": "Sum column v from CSV",
                        "parameters_schema": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                        "code": "def run(args, context):\n    return 0\n",
                        "smoke_tests": [{"args": {"path": str(data_file)}, "expect_equal": 42}],
                        "cacheable": True,
                    },
                },
                "tasks": [],
            }
        if idx == 1:
            assert "Smoke test #1 failed" in body
            return {
                "summary": "Fix sum_csv implementation",
                "tool_call": {
                    "name": "register_tool",
                    "args": {
                        "name": "sum_csv",
                        "description": "Sum column v from CSV",
                        "parameters_schema": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                        "code": (
                            "import csv\n"
                            "def run(args, context):\n"
                            "    with open(args['path'], newline='', encoding='utf-8') as f:\n"
                            "        return sum(int(r['v']) for r in csv.DictReader(f))\n"
                        ),
                        "smoke_tests": [{"args": {"path": str(data_file)}, "expect_equal": 42}],
                        "cacheable": True,
                    },
                },
                "tasks": [],
            }
        assert "sum_csv" in body
        return {
            "summary": "Run worker with sum_csv",
            "tasks": [
                {
                    "id": "w1",
                    "title": "Sum CSV",
                    "instructions": f"Run sum_csv on {data_file}",
                    "kind": "work",
                    "tools": ["sum_csv"],
                }
            ],
        }

    def worker_fn(msgs: list[dict[str, str]], system: str | None, idx: int) -> dict[str, Any]:
        body = msgs[0]["content"]
        assert "register_tool" not in body
        if idx == 0:
            return {"action": "tool_call", "tool_call": {"name": "sum_csv", "args": {"path": str(data_file)}}}
        assert "42" in body
        return {"action": "propose", "candidate": 42, "summary": "Summed CSV to 42"}

    planner = _MockLLM(planner_fn)
    worker = _MockLLM(worker_fn)
    verifier = CallableVerifier(
        lambda cand, ctx: VerificationResult(passed=(cand == 42), score=1.0 if cand == 42 else 0.0)
    )
    run_dir = tmp_path / "run_upfront"
    solver = Solver(
        planner_llm=planner,
        worker_llm=worker,
        config=SolverConfig(allow_tool_synthesis=True),
    )
    res = solver.solve(
        ProblemSpec(goal="Sum CSV column v", data_sources=[DataSource(name="csv", kind="file", uri=str(data_file))]),
        verifier,
        run_dir=run_dir,
    )
    assert res.status == "verified"
    assert res.solution == 42
    assert (run_dir / "tools" / "sum_csv_v1" / "tool.py").is_file()


def test_e2e_worker_escalates_blocked_replan_synthesizes_tool(tmp_path: Path) -> None:
    def planner_fn(msgs: list[dict[str, str]], system: str | None, idx: int) -> dict[str, Any]:
        body = msgs[0]["content"]
        if idx == 0:
            return {
                "summary": "Try computing checksum",
                "tasks": [
                    {
                        "id": "w_need",
                        "title": "Compute checksum",
                        "instructions": "Need a checksum tool for 'ares-v3'",
                        "kind": "work",
                    }
                ],
            }
        if "TaskInbox" in body and "register_tool" in body and "checksum_fn" not in body:
            return {
                "action": "tool_call",
                "summary": "Build checksum_fn requested by worker",
                "tool_call": {
                    "name": "register_tool",
                    "args": {
                        "name": "checksum_fn",
                        "description": "Compute deterministic tag for text",
                        "parameters_schema": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"],
                        },
                        "code": "def run(args, context):\n    return f\"{args['text']}:{len(args['text'])}\"\n",
                        "smoke_tests": [{"args": {"text": "abc"}, "expect_equal": "abc:3"}],
                    },
                },
            }
        return {
            "action": "spawn_wave",
            "summary": "Run worker with checksum_fn",
            "tasks": [
                {
                    "id": "w_use",
                    "title": "Use checksum_fn",
                    "instructions": "Call checksum_fn on 'ares-v3'",
                    "kind": "work",
                    "tools": ["checksum_fn"],
                }
            ],
        }

    def worker_fn(msgs: list[dict[str, str]], system: str | None, idx: int) -> dict[str, Any]:
        body = msgs[0]["content"]
        if "w_need" in body:
            return {
                "action": "escalate",
                "summary": "Missing checksum_fn tool",
                "message": {"to": "replanner", "kind": "blocked", "summary": "Need checksum_fn tool"},
            }
        if '"step": 1' not in body:
            return {"action": "tool_call", "tool_call": {"name": "checksum_fn", "args": {"text": "ares-v3"}}}
        return {"action": "propose", "candidate": "ares-v3:7"}

    verifier = CallableVerifier(
        lambda cand, ctx: VerificationResult(passed=(cand == "ares-v3:7"), score=1.0 if cand == "ares-v3:7" else 0.0)
    )
    solver = Solver(
        planner_llm=_MockLLM(planner_fn),
        worker_llm=_MockLLM(worker_fn),
        config=SolverConfig(allow_tool_synthesis=True),
    )
    res = solver.solve(ProblemSpec(goal="Compute checksum"), verifier, run_dir=tmp_path / "run_escalate")
    assert res.status == "verified"
    assert res.solution == "ares-v3:7"


def test_e2e_worker_request_tool_on_demand_binding_without_replan(tmp_path: Path) -> None:
    tool_a = FunctionTool(
        name="tool_a",
        description="First helper returning prefix",
        parameters_schema={"type": "object", "properties": {"alpha_param": {"type": "string"}}},
        fn=lambda args, ctx: "PREFIX",
    )
    tool_b = FunctionTool(
        name="tool_b",
        description="Second helper returning secret suffix",
        parameters_schema={"type": "object", "properties": {"beta_secret_arg": {"type": "integer"}}, "required": ["beta_secret_arg"]},
        fn=lambda args, ctx: f"SUFFIX_{int(args['beta_secret_arg']) * 2}",
    )

    def planner_fn(msgs: list[dict[str, str]], system: str | None, idx: int) -> dict[str, Any]:
        if idx == 0:
            return {
                "summary": "Assign only tool_a initially",
                "tasks": [
                    {
                        "id": "w_dyn",
                        "title": "Compute combined token",
                        "instructions": "Use tool_a and request tool_b if needed",
                        "kind": "work",
                        "tools": ["tool_a"],
                    }
                ],
            }
        raise AssertionError("Replanner should not be woken when worker binds tool_b on demand")

    seen_prompts: list[str] = []

    def worker_fn(msgs: list[dict[str, str]], system: str | None, idx: int) -> dict[str, Any]:
        body = msgs[0]["content"]
        seen_prompts.append(body)
        if idx == 0:
            # Verify initial prompt includes tool_a schema and OtherAvailableTools=[tool_b], NOT tool_b's full schema
            assert "alpha_param" in body
            assert "beta_secret_arg" not in body
            assert "OtherAvailableTools" in body
            assert "tool_b" in body
            assert "request_tool" in body
            return {"action": "tool_call", "tool_call": {"name": "request_tool", "args": {"name": "tool_b"}}}
        if idx == 1:
            # Now tool_b schema IS bound and available
            assert "beta_secret_arg" in body
            return {"action": "tool_call", "tool_call": {"name": "tool_b", "args": {"beta_secret_arg": 21}}}
        assert "SUFFIX_42" in body
        return {"action": "propose", "candidate": "SUFFIX_42"}

    verifier = CallableVerifier(
        lambda cand, ctx: VerificationResult(passed=(cand == "SUFFIX_42"), score=1.0 if cand == "SUFFIX_42" else 0.0)
    )
    solver = Solver(
        planner_llm=_MockLLM(planner_fn),
        worker_llm=_MockLLM(worker_fn),
        tools=[tool_a, tool_b],
        config=SolverConfig(allow_tool_synthesis=False),
    )
    res = solver.solve(ProblemSpec(goal="Get SUFFIX_42"), verifier, run_dir=tmp_path / "run_req")
    assert res.status == "verified"
    assert res.solution == "SUFFIX_42"
    assert res.stats.replans == 0
    assert len(seen_prompts) == 3


def test_e2e_synthesized_tool_persists_across_suspend_and_resume(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_resume"
    verifier = CallableVerifier(
        lambda cand, ctx: VerificationResult(passed=(cand == "HELLO_99"), score=1.0 if cand == "HELLO_99" else 0.0)
    )

    def planner_phase1(msgs: list[dict[str, str]], system: str | None, idx: int) -> dict[str, Any]:
        if idx == 0:
            return {
                "summary": "Build formatter tool",
                "tool_call": {
                    "name": "register_tool",
                    "args": {
                        "name": "fmt_tag",
                        "description": "Format tag with number",
                        "parameters_schema": {
                            "type": "object",
                            "properties": {"num": {"type": "integer"}},
                            "required": ["num"],
                        },
                        "code": "def run(args, context):\n    return f\"HELLO_{int(args['num'])}\"\n",
                        "smoke_tests": [{"args": {"num": 1}, "expect_equal": "HELLO_1"}],
                    },
                },
                "tasks": [],
            }
        return {
            "summary": "Ask user for number then format",
            "tasks": [
                {
                    "id": "ask_num",
                    "title": "Ask number",
                    "instructions": "Provide num",
                    "kind": "user_input",
                    "input_request": {"request_id": "req_num", "prompt": "Enter num", "kind": "text"},
                },
                {
                    "id": "w_fmt",
                    "title": "Format tag",
                    "instructions": "Call fmt_tag with user number",
                    "kind": "work",
                    "depends_on": ["ask_num"],
                    "tools": ["fmt_tag"],
                },
            ],
        }

    solver1 = Solver(
        planner_llm=_MockLLM(planner_phase1),
        worker_llm=_MockLLM(lambda msgs, sys, idx: {"action": "fail", "error": "should not run before resume"}),
        config=SolverConfig(allow_tool_synthesis=True),
    )
    suspended = solver1.solve(ProblemSpec(goal="Format user number"), verifier, run_dir=run_dir)
    assert suspended.status == "suspended"

    def worker_phase2(msgs: list[dict[str, str]], system: str | None, idx: int) -> dict[str, Any]:
        body = msgs[0]["content"]
        if idx == 0:
            assert "fmt_tag" in body
            return {"action": "tool_call", "tool_call": {"name": "fmt_tag", "args": {"num": 99}}}
        assert "HELLO_99" in body
        return {"action": "propose", "candidate": "HELLO_99"}

    # Fresh Solver instance on resume() reloads fmt_tag from .solver_state.json + ArtifactStore
    solver2 = Solver(
        planner_llm=_MockLLM(lambda msgs, sys, idx: {"action": "stop"}),
        worker_llm=_MockLLM(worker_phase2),
        config=SolverConfig(allow_tool_synthesis=True),
    )
    resumed = solver2.resume(
        run_dir,
        resume_inputs={"req_num": 99},
        verifier=verifier,
    )
    assert resumed.status == "verified"
    assert resumed.solution == "HELLO_99"


def test_synthesized_tool_cache_invalidation_across_versions(tmp_path: Path) -> None:
    from ares.ext.solver.solver import _ToolCache

    store = ArtifactStore(tmp_path / "artifacts")
    reg = ToolRegistry()
    reg.register(
        name="calc",
        description="v1",
        parameters_schema={"type": "object", "properties": {"x": {"type": "integer"}}},
        code="def run(args, context): return int(args['x']) + 1",
        smoke_tests=[{"args": {"x": 2}, "expect_equal": 3}],
        store=store,
        run_dir=tmp_path,
        task_id="plan_1",
        cacheable=True,
    )
    t_v1 = reg.get("calc")
    assert t_v1 is not None

    cache = _ToolCache(store)
    ctx = ToolContext(store=store, task_id="w1", run_dir=tmp_path)
    res1, hit1 = cache.execute_cached(t_v1, {"x": 10}, ctx)
    assert res1.ok and res1.output == 11 and hit1 is False
    res1_cached, hit1_cached = cache.execute_cached(t_v1, {"x": 10}, ctx)
    assert res1_cached.output == 11 and hit1_cached is True

    # Upgrade calc to v2 (different implementation, same args)
    reg.register(
        name="calc",
        description="v2",
        parameters_schema={"type": "object", "properties": {"x": {"type": "integer"}}},
        code="def run(args, context): return int(args['x']) + 100",
        smoke_tests=[{"args": {"x": 2}, "expect_equal": 102}],
        store=store,
        run_dir=tmp_path,
        task_id="replan_2",
        cacheable=True,
    )
    t_v2 = reg.get("calc")
    assert t_v2 is not None
    res2, hit2 = cache.execute_cached(t_v2, {"x": 10}, ctx)
    assert res2.ok and res2.output == 110 and hit2 is False

