"""5 Controlled Experimental Arms for the Norman 2019 Combinatorial CRISPRa ARES Showcase."""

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
from examples.norman_crispr_swarm.tools import NormanTaskBundle

ARM_NAMES: tuple[str, ...] = (
    "4b_rolling_react",
    "4b_static_ares",
    "4b_dynamic_ares",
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


class NormanArmMetrics(BaseModel):
    """Unified telemetry & biological assay metrics across all 5 arms."""

    arm: str
    task_id: str
    passed: bool
    best_score: float
    winning_perturbation: str | None = None
    assays_used: int = 0
    assays_to_win: int | None = None
    assay_budget: int = 10
    assayed_order: list[str] = Field(default_factory=list)
    cellgemma_calls: int = 0
    kg_calls: int = 0
    search_calls: int = 0
    invalid_pair_hallucinations: int = 0
    wall_clock_s: float = 0.0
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
    bundle: NormanTaskBundle,
    llm: VLLMSolverClient,
    *,
    is_32b: bool,
    run_dir: Path,
    max_turns: int = 14,
) -> NormanArmMetrics:
    """Single-chain Rolling-ReAct baseline with full access to all 4 tools & verifier."""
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
        ],
        ensure_ascii=False,
    )
    sys_prompt = (
        "You are a combinatorial CRISPRa Perturb-seq discovery agent operating in a multi-turn loop.\n"
        "On each turn, output strictly ONE JSON object matching _ReActStep:\n"
        "- Call a tool: {\"thought\": \"...\", \"action\": \"tool_call\", \"tool_name\": \"<name>\", \"tool_args\": {...}}\n"
        "- Propose final candidate for verification: {\"thought\": \"...\", \"action\": \"propose\", "
        "\"candidate\": {\"perturbation\": \"GENE1_GENE2\"}}\n"
        "Use free tools (search_library, inspect_gene_kg, screen_cellgemma) to prioritize candidates BEFORE "
        "spending your scarce run_wetlab_assay budget."
    )
    init_user = (
        f"Goal:\n{bundle.spec.goal}\n\n"
        f"Constraints: {json.dumps(bundle.spec.constraints)}\n\n"
        f"AvailableTools: {tools_desc}"
    )
    messages: list[LLMMessage] = [LLMMessage(role="user", content=init_user)]

    passed = False
    best_score = -1e9
    best_diag = ""
    sol_preview = ""
    verifications = 0

    for _turn in range(max_turns):
        if bundle.ledger.snapshot()["assays_used"] >= bundle.ledger.budget:
            break
        try:
            resp = llm.complete(
                messages,
                system=sys_prompt,
                response_model=_ReActStep,
                temperature=0.1,
                max_tokens=1024 if is_32b else 768,
            )
        except ContextLengthExceededError:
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
            obs: dict[str, Any] = {"ok": False, "error": f"Unknown tool {tname!r}; available={sorted(tool_map.keys())}"}
        else:
            try:
                tres = tool_map[tname].execute(step_obj.tool_args or {}, tool_ctx)
                obs = {"ok": tres.ok, "output": tres.output, "error": tres.error}
                # Track best partial progress observed via run_wetlab_assay
                if tres.ok and isinstance(tres.output, dict) and "score" in tres.output:
                    sc = float(tres.output["score"])
                    if sc > best_score:
                        best_score = sc
                        best_diag = str(tres.output.get("diagnostics") or "")
                    if tres.output.get("passed"):
                        # Run deterministic verifier (charges 0 extra budget since cached in ledger)
                        verifications += 1
                        vr = bundle.verifier.verify({"perturbation": tres.output["perturbation"]}, verify_ctx)
                        if vr.passed:
                            passed = True
                            sol_preview = json.dumps({"perturbation": tres.output["perturbation"]})
                            break
            except Exception as exc:  # noqa: BLE001
                obs = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        obs_str = json.dumps(obs, ensure_ascii=False, default=str)
        if len(obs_str) > 8000:
            obs_str = obs_str[:8000] + "...[truncated]"
        messages.append(LLMMessage(role="user", content=f"ToolObservation ({tname}): {obs_str}"))

    tel = llm.snapshot_telemetry()
    snap = bundle.ledger.snapshot()
    # If won via run_wetlab_assay even without explicit propose or vice versa, mirror ground truth
    if snap["win_pert"] is not None:
        passed = True
        best_score = 1.0
        if not sol_preview:
            sol_preview = json.dumps({"perturbation": snap["win_pert"]})

    elapsed = round(time.perf_counter() - t0, 3)
    return NormanArmMetrics(
        arm=arm_name,
        task_id=bundle.task_id,
        passed=passed,
        best_score=0.0 if best_score < -1e8 else round(best_score, 4),
        winning_perturbation=snap["win_pert"],
        assays_used=snap["assays_used"],
        assays_to_win=snap["assays_to_win"],
        assay_budget=snap["assay_budget"],
        assayed_order=snap["assayed_order"],
        cellgemma_calls=snap["cellgemma_calls"],
        kg_calls=snap["kg_calls"],
        search_calls=snap["search_calls"],
        invalid_pair_hallucinations=snap["invalid_pair_hallucinations"],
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
    bundle: NormanTaskBundle,
    *,
    planner_client: VLLMSolverClient,
    worker_client: VLLMSolverClient,
    planner_is_32b: bool,
    max_replans: int,
    run_dir: Path,
) -> NormanArmMetrics:
    """Execute production ``ares.ext.solver.Solver`` arm and collect exact role-split & assay telemetry."""
    t0 = time.perf_counter()
    planner_client.reset_telemetry()
    if worker_client is not planner_client:
        worker_client.reset_telemetry()

    eff_max_replans = 8 if max_replans > 0 else 0
    solver = Solver(
        planner_llm=planner_client,
        worker_llm=worker_client,
        tools=bundle.tools,
        config=SolverConfig(
            budget=RunBudget(max_tasks=48, max_depth=16, max_wall_clock_s=300.0),
            max_concurrent=3,
            max_replans=eff_max_replans,
            max_prompt_chars=None,
            planner_max_prompt_chars=None,
            worker_max_prompt_chars=None,
            event_driven_replan=(eff_max_replans > 0),
        ),
    )
    res: SolveResult = solver.solve(
        bundle.spec,
        bundle.verifier,
        run_dir=run_dir,
        on_input_request=lambda _req: "Autonomous mode: proceed using tools and verifier feedback.",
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

    snap = bundle.ledger.snapshot()
    passed = (res.status == "verified") or (snap["win_pert"] is not None)
    ver_obj = res.verification or res.best_verification
    best_sc = (
        float(ver_obj.score)
        if (ver_obj and ver_obj.score is not None)
        else (1.0 if passed else 0.0)
    )
    if passed:
        best_sc = 1.0
    diag = str(ver_obj.diagnostics if ver_obj else (res.summary or res.status))
    sol_obj = res.solution if res.status == "verified" else (
        {"perturbation": snap["win_pert"]} if snap["win_pert"] else res.best_candidate
    )

    return NormanArmMetrics(
        arm=arm_name,
        task_id=bundle.task_id,
        passed=passed,
        best_score=round(best_sc, 4),
        winning_perturbation=snap["win_pert"],
        assays_used=snap["assays_used"],
        assays_to_win=snap["assays_to_win"],
        assay_budget=snap["assay_budget"],
        assayed_order=snap["assayed_order"],
        cellgemma_calls=snap["cellgemma_calls"],
        kg_calls=snap["kg_calls"],
        search_calls=snap["search_calls"],
        invalid_pair_hallucinations=snap["invalid_pair_hallucinations"],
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
        solution_preview=json.dumps(sol_obj, default=str)[:200],
    )


def run_single_arm_on_task(
    arm_name: str,
    bundle: NormanTaskBundle,
    *,
    planner32b: VLLMSolverClient,
    worker4b: VLLMSolverClient,
    run_dir: Path,
) -> NormanArmMetrics:
    """Dispatch ``arm_name`` onto ``bundle``."""
    if arm_name == "4b_rolling_react":
        return _run_rolling_react_arm(arm_name, bundle, worker4b, is_32b=False, run_dir=run_dir)
    if arm_name == "32b_rolling_react":
        return _run_rolling_react_arm(arm_name, bundle, planner32b, is_32b=True, run_dir=run_dir)
    if arm_name == "4b_static_ares":
        return _run_solver_arm(
            arm_name,
            bundle,
            planner_client=worker4b,
            worker_client=worker4b,
            planner_is_32b=False,
            max_replans=0,
            run_dir=run_dir,
        )
    if arm_name == "4b_dynamic_ares":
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
