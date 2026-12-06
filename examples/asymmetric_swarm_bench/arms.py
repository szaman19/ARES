"""5 Controlled Arms for Milestone 3.2 Asymmetric Planner + Worker Swarm Benchmark."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ares.ext.llm.base import ContextLengthExceededError, LLMMessage
from ares.ext.solver import (
    SolveResult,
    Solver,
    SolverConfig,
    VerifyContext,
)
from ares.ext.tools.base import ToolContext
from ares.store import ArtifactStore
from ares.types import RunBudget
from examples.asymmetric_swarm_bench.llm_client import VLLMSolverClient
from examples.asymmetric_swarm_bench.tasks import BenchTaskBundle

ARM_NAMES: tuple[str, ...] = (
    "4b_rolling_react",
    "4b_static_solver",
    "4b_dynamic_solver",
    "asymmetric_ares",
    "32b_rolling_react",
)


class _ReActStep(BaseModel):
    """Structured step schema for single-agent Rolling-ReAct baselines."""

    thought: str = ""
    action: Literal["tool_call", "propose"] = "tool_call"
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    candidate: Any = None


class ArmRunMetrics(BaseModel):
    """Unified telemetry across ARES Solver arms and Rolling-ReAct arms."""

    arm: str
    task_id: str
    regime: str
    passed: bool
    best_score: float
    wall_clock_s: float
    planner_32b_tokens: int = 0
    planner_32b_calls: int = 0
    worker_4b_tokens: int = 0
    worker_4b_calls: int = 0
    total_tokens: int = 0
    peak_prompt_tokens: int = 0
    tasks_completed: int = 0
    tasks_pruned: int = 0
    replans_used: int = 0
    verifications_run: int = 0
    context_overflows: int = 0
    diagnostics: str = ""
    solution_preview: str = ""


def _run_rolling_react_arm(
    arm_name: str,
    bundle: BenchTaskBundle,
    llm: VLLMSolverClient,
    *,
    is_32b: bool,
    run_dir: Path,
    max_turns: int = 12,
) -> ArmRunMetrics:
    """Strong single-chain Rolling-ReAct agent with full tool access + verifier feedback."""
    t0 = time.perf_counter()
    run_dir.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(run_dir / "artifacts")
    tool_ctx = ToolContext(store=store, task_id="react_agent", run_dir=run_dir)
    verify_ctx = VerifyContext(store=store, run_dir=run_dir, problem=bundle.spec)
    tool_map = {t.name: t for t in bundle.tools}

    llm.reset_telemetry()
    tools_desc = json.dumps(
        [
            {"name": t.name, "description": t.description, "parameters_schema": t.parameters_schema}
            for t in bundle.tools
        ]
    )
    sys_prompt = (
        "You are a ReAct scientific & engineering agent operating in a multi-turn loop.\n"
        "On each turn, output JSON matching _ReActStep:\n"
        "- Call a tool: {\"thought\": \"...\", \"action\": \"tool_call\", \"tool_name\": \"<name>\", \"tool_args\": {...}}\n"
        "- Propose candidate for verification: {\"thought\": \"...\", \"action\": \"propose\", \"candidate\": <candidate>}\n"
        "If verification fails, read the verifier diagnostics and continue investigating."
    )
    init_user = (
        f"Goal: {bundle.spec.goal}\n"
        f"Constraints: {json.dumps(bundle.spec.constraints)}\n"
        f"DataSources: {json.dumps([ds.model_dump() for ds in bundle.spec.data_sources])}\n"
        f"AvailableTools: {tools_desc}"
    )
    messages: list[LLMMessage] = [LLMMessage(role="user", content=init_user)]

    passed = False
    best_score = -1e9
    best_diag = ""
    sol_preview = ""
    verifications = 0

    for _turn in range(max_turns):
        try:
            resp = llm.complete(
                messages,
                system=sys_prompt,
                response_model=_ReActStep,
                temperature=0.1,
                max_tokens=1536 if is_32b else 768,
            )
        except ContextLengthExceededError:
            # Rolling chat overflowed context window: keep initial goal + last 4 messages
            if len(messages) > 5:
                messages = [messages[0], *messages[-4:]]
                continue
            best_diag = "context_length_exceeded"
            break

        step_obj = resp.parsed if isinstance(resp.parsed, _ReActStep) else None
        messages.append(LLMMessage(role="assistant", content=resp.text or "{}"))

        if step_obj is None:
            messages.append(
                LLMMessage(
                    role="user",
                    content="Invalid _ReActStep JSON. Return {'thought': ..., 'action': 'tool_call'|'propose', ...}.",
                )
            )
            continue

        if step_obj.action == "propose":
            verifications += 1
            vr = bundle.verifier.verify(step_obj.candidate, verify_ctx)
            sc = float(vr.score) if vr.score is not None else (1.0 if vr.passed else 0.0)
            if sc > best_score:
                best_score = sc
                best_diag = str(vr.diagnostics or "")
            if vr.passed:
                passed = True
                sol_preview = json.dumps(step_obj.candidate, default=str)[:200]
                break
            messages.append(
                LLMMessage(
                    role="user",
                    content=f"VerifierResult: passed=False, score={sc}, diagnostics={vr.diagnostics}",
                )
            )
            continue

        tname = step_obj.tool_name or ""
        if tname not in tool_map:
            obs = {"ok": False, "error": f"Unknown tool {tname!r}; available={sorted(tool_map.keys())}"}
        else:
            try:
                tres = tool_map[tname].execute(step_obj.tool_args or {}, tool_ctx)
                obs = {"ok": tres.ok, "output": tres.output, "error": tres.error}
            except Exception as exc:  # noqa: BLE001
                obs = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        # Standard ReAct appends raw tool observation into rolling conversation history
        obs_str = json.dumps(obs, ensure_ascii=False, default=str)
        if len(obs_str) > 14000:
            obs_str = obs_str[:14000] + "...[truncated_by_client]"
        messages.append(LLMMessage(role="user", content=f"ToolObservation ({tname}): {obs_str}"))

    tel = llm.snapshot_telemetry()
    elapsed = round(time.perf_counter() - t0, 3)
    return ArmRunMetrics(
        arm=arm_name,
        task_id=bundle.task_id,
        regime=bundle.regime,
        passed=passed,
        best_score=0.0 if best_score < -1e8 else round(best_score, 4),
        wall_clock_s=elapsed,
        planner_32b_tokens=tel["total_tokens"] if is_32b else 0,
        planner_32b_calls=tel["llm_calls"] if is_32b else 0,
        worker_4b_tokens=0 if is_32b else tel["total_tokens"],
        worker_4b_calls=0 if is_32b else tel["llm_calls"],
        total_tokens=tel["total_tokens"],
        peak_prompt_tokens=tel["peak_prompt_tokens"],
        tasks_completed=1 if passed else 0,
        tasks_pruned=0,
        replans_used=0,
        verifications_run=verifications,
        context_overflows=tel["context_overflows"],
        diagnostics=best_diag[:240],
        solution_preview=sol_preview,
    )


def _run_solver_arm(
    arm_name: str,
    bundle: BenchTaskBundle,
    *,
    planner_client: VLLMSolverClient,
    worker_client: VLLMSolverClient,
    planner_is_32b: bool,
    max_replans: int,
    run_dir: Path,
) -> ArmRunMetrics:
    """Execute production ``ares.ext.solver.Solver`` arm and collect exact role-split telemetry."""
    t0 = time.perf_counter()
    planner_client.reset_telemetry()
    if worker_client is not planner_client:
        worker_client.reset_telemetry()

    solver = Solver(
        planner_llm=planner_client,
        worker_llm=worker_client,
        tools=bundle.tools,
        config=SolverConfig(
            budget=RunBudget(max_tasks=36, max_depth=16, max_wall_clock_s=240.0),
            max_concurrent=3,
            max_replans=max_replans,
            max_prompt_chars=10_500,
        ),
    )
    res: SolveResult = solver.solve(
        bundle.spec,
        bundle.verifier,
        run_dir=run_dir,
        on_input_request=lambda _req: "Autonomous benchmark mode: no human input available; proceed using tools and verifier feedback.",
    )
    elapsed = round(time.perf_counter() - t0, 3)

    p_tel = planner_client.snapshot_telemetry()
    w_tel = worker_client.snapshot_telemetry()
    peak_prompt = max(p_tel["peak_prompt_tokens"], w_tel["peak_prompt_tokens"])
    overflows = p_tel["context_overflows"] + (0 if worker_client is planner_client else w_tel["context_overflows"])

    p_usage = res.usage_by_role.get("planner")
    w_usage = res.usage_by_role.get("worker")
    p_tok = p_usage.total_tokens if p_usage else 0
    p_calls = p_usage.llm_calls if p_usage else 0
    w_tok = w_usage.total_tokens if w_usage else 0
    w_calls = w_usage.llm_calls if w_usage else 0

    passed = res.status == "verified"
    ver_obj = res.verification or res.best_verification
    best_sc = (
        float(ver_obj.score)
        if (ver_obj and ver_obj.score is not None)
        else (1.0 if passed else 0.0)
    )
    diag = str(ver_obj.diagnostics if ver_obj else (res.summary or res.status))

    return ArmRunMetrics(
        arm=arm_name,
        task_id=bundle.task_id,
        regime=bundle.regime,
        passed=passed,
        best_score=round(best_sc, 4),
        wall_clock_s=elapsed,
        planner_32b_tokens=p_tok if planner_is_32b else 0,
        planner_32b_calls=p_calls if planner_is_32b else 0,
        worker_4b_tokens=w_tok if planner_is_32b else (p_tok + w_tok),
        worker_4b_calls=w_calls if planner_is_32b else (p_calls + w_calls),
        total_tokens=p_tok + w_tok,
        peak_prompt_tokens=peak_prompt,
        tasks_completed=res.stats.tasks_completed,
        tasks_pruned=res.stats.tasks_pruned,
        replans_used=res.stats.replans,
        verifications_run=res.stats.verifications_run,
        context_overflows=overflows,
        diagnostics=diag[:240],
        solution_preview=json.dumps(res.solution if passed else res.best_candidate, default=str)[:200],
    )


def run_single_arm_on_task(
    arm_name: str,
    bundle: BenchTaskBundle,
    *,
    planner32b: VLLMSolverClient,
    worker4b: VLLMSolverClient,
    run_dir: Path,
) -> ArmRunMetrics:
    """Dispatch ``arm_name`` onto ``bundle``."""
    if arm_name == "4b_rolling_react":
        return _run_rolling_react_arm(arm_name, bundle, worker4b, is_32b=False, run_dir=run_dir)
    if arm_name == "32b_rolling_react":
        return _run_rolling_react_arm(arm_name, bundle, planner32b, is_32b=True, run_dir=run_dir)
    if arm_name == "4b_static_solver":
        return _run_solver_arm(
            arm_name,
            bundle,
            planner_client=worker4b,
            worker_client=worker4b,
            planner_is_32b=False,
            max_replans=0,
            run_dir=run_dir,
        )
    if arm_name == "4b_dynamic_solver":
        return _run_solver_arm(
            arm_name,
            bundle,
            planner_client=worker4b,
            worker_client=worker4b,
            planner_is_32b=False,
            max_replans=3,
            run_dir=run_dir,
        )
    if arm_name == "asymmetric_ares":
        return _run_solver_arm(
            arm_name,
            bundle,
            planner_client=planner32b,
            worker_client=worker4b,
            planner_is_32b=True,
            max_replans=3,
            run_dir=run_dir,
        )
    raise ValueError(f"Unknown arm_name {arm_name!r}")
