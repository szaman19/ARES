"""ARES Dynamic DAG Wake Solver + Pass@1 Evaluator for Symbolic Self-Improvement."""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

import httpx
from pydantic import BaseModel, Field

from ares import (
    ArtifactStore,
    DepOutcome,
    Done,
    PruneBranch,
    RunBudget,
    Spawn,
    StateMachine,
    Task,
    TaskContext,
    TaskSpec,
    Usage,
)
from ares.ext.memory import JsonlNoteIndex
from examples.self_improve.verifier import (
    RELFLOW_API_STUB,
    BudgetedRelFlowVerifier,
    RelFlowTask,
    VerificationResult,
    canonicalize_code,
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(raw_text: str) -> str:
    """Strip `<think>` blocks and extract Python `def solve(stream, refs):` source."""
    cleaned = _THINK_RE.sub("", raw_text).strip()
    matches = _CODE_FENCE_RE.findall(cleaned)
    if matches:
        for m in matches:
            if "def solve" in m:
                return m.strip()
        return matches[0].strip()
    idx = cleaned.find("def solve")
    if idx >= 0:
        return cleaned[idx:].strip()
    return cleaned


def format_canonical_completion(code: str) -> str:
    """Format verified/candidate Python code into canonical fenced completion for training."""
    norm = canonicalize_code(code)
    return f"```python\n{norm}\n```"


WORKER_SYSTEM_PROMPT = (
    "You are an expert Python stream-algebra synthesis engine. "
    "Output ONLY one ```python ... ``` code block defining `def solve(stream, refs):` "
    "(no prose before or after the code fence; keep comments brief and end with `return ...select_sort(...)`)."
)


def format_task_prompt(
    task: RelFlowTask,
    *,
    learned_lib_source: str = "",
    playbook_notes: list[str] | None = None,
    strategy_hint: str = "",
) -> str:
    """Construct O(1) bounded initial synthesis prompt."""
    parts: list[str] = [RELFLOW_API_STUB.strip()]
    if learned_lib_source.strip():
        parts.append(
            "# Verified `learned_lib` Helper Functions (pre-imported as `learned_lib.<fn>` or `<fn>`):\n"
            f"```python\n{learned_lib_source.strip()}\n```"
        )
    if playbook_notes:
        parts.append(
            "# Discovered Engine Contract Rules:\n"
            + "\n".join(f"- {n}" for n in playbook_notes[:6])
        )
    parts.append(task.spec_text.strip())
    if strategy_hint:
        parts.append(f"Search Hypothesis Focus: {strategy_hint}")
    parts.append("Write `def solve(stream, refs):` inside a ```python``` block.")
    return "\n\n".join(parts)


def format_repair_prompt(
    task: RelFlowTask,
    anchor_code: str,
    anchor_res: VerificationResult,
    *,
    learned_lib_source: str = "",
    playbook_notes: list[str] | None = None,
    taboo_signatures: list[str] | None = None,
) -> str:
    """Construct O(1) bounded counterexample-guided repair prompt (< 1,300 tokens)."""
    parts: list[str] = [RELFLOW_API_STUB.strip()]
    if learned_lib_source.strip():
        parts.append(
            "# Verified `learned_lib` Helper Functions:\n"
            f"```python\n{learned_lib_source.strip()}\n```"
        )
    if playbook_notes:
        parts.append(
            "# Discovered Engine Contract Rules:\n"
            + "\n".join(f"- {n}" for n in playbook_notes[:5])
        )
    parts.append(task.spec_text.strip())
    parts.append(
        f"# Current Best Candidate (passed {anchor_res.traces_passed}/{anchor_res.traces_total} traces):\n"
        f"```python\n{canonicalize_code(anchor_code)}\n```"
    )
    parts.append(
        f"# Deterministic Verifier Counterexample ({anchor_res.error_kind or 'Failure'}):\n"
        f"{anchor_res.counterexample[:700]}"
    )
    if taboo_signatures:
        parts.append(f"Already tried operator chains (avoid repeating verbatim bugs): {taboo_signatures[-4:]}")
    parts.append(
        "Diagnose the exact contract/boundary bug exposed by the counterexample and output the corrected "
        "`def solve(stream, refs):` inside a ```python``` block."
    )
    return "\n\n".join(parts)


class EpisodeSummary(BaseModel):
    """Telemetry for a single Pass@1 or ARES Search episode."""

    task_id: str
    split: str
    family: str
    passed: bool
    best_score: float
    traces_passed: int
    traces_total: int
    evals_used: int
    evals_to_pass: int | None = None
    total_proposals: int = 0
    unique_proposals: int = 0
    distinct_op_signatures: list[str] = Field(default_factory=list)
    code_hashes: list[str] = Field(default_factory=list)
    best_code: str = ""
    repair_steps: int = 0
    repair_improvements: int = 0
    used_learned_lib: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0
    wall_clock_s: float = 0.0
    run_dir: str | None = None


class VLLMCodeClient:
    """Thread-safe OpenAI-compatible vLLM client for fast non-thinking code & note generation."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8765/v1",
        default_model: str = "base",
        timeout_s: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.endpoint = f"{self.base_url}/chat/completions"
        self.default_model = default_model
        self._client = httpx.Client(
            timeout=timeout_s,
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
        )

    def close(self) -> None:
        self._client.close()

    def complete_text(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 512,
        enable_thinking: bool = False,
    ) -> tuple[str, Usage]:
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": model or self.default_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "top_p": 0.90 if temperature > 0.0 else 1.0,
            "repetition_penalty": 1.06,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        resp = self._client.post(self.endpoint, json=payload)
        resp.raise_for_status()
        body = resp.json()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw_content = str(body["choices"][0]["message"].get("content") or "")
        u_raw = body.get("usage") or {}
        usage = Usage(
            prompt_tokens=int(u_raw.get("prompt_tokens", 0)),
            completion_tokens=int(u_raw.get("completion_tokens", 0)),
            llm_calls=1,
            wall_clock_ms=elapsed_ms,
        )
        return raw_content, usage

    def complete_code(
        self,
        *,
        system: str,
        user: str,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        allow_syntax_retry: bool = True,
    ) -> tuple[str, Usage]:
        """Generate `def solve(stream, refs):` with at most 1 fast AST syntax-repair retry on truncation/syntax error."""
        raw, usage = self.complete_text(
            system=system,
            user=user,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        code = extract_python_code(raw)
        if not allow_syntax_retry:
            return code, usage
        import ast

        try:
            tree = ast.parse(code)
            has_solve = any(isinstance(n, ast.FunctionDef) and n.name == "solve" for n in tree.body)
            if has_solve:
                return code, usage
            err_msg = "Missing `def solve(stream, refs):` function definition."
        except SyntaxError as exc:
            err_msg = f"SyntaxError at line {exc.lineno}: {exc.msg}"

        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": model or self.default_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": raw[-700:]},
                {
                    "role": "user",
                    "content": f"Your code had `{err_msg}`. Output ONLY a valid, complete ```python``` block defining `def solve(stream, refs):` with zero comments.",
                },
            ],
            "temperature": 0.05,
            "top_p": 1.0,
            "repetition_penalty": 1.08,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp = self._client.post(self.endpoint, json=payload)
        resp.raise_for_status()
        body = resp.json()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw2 = str(body["choices"][0]["message"].get("content") or "")
        u2 = body.get("usage") or {}
        usage = usage.add(
            Usage(
                prompt_tokens=int(u2.get("prompt_tokens", 0)),
                completion_tokens=int(u2.get("completion_tokens", 0)),
                llm_calls=1,
                wall_clock_ms=elapsed_ms,
            )
        )
        return extract_python_code(raw2), usage


def retrieve_playbook_notes(
    playbook: JsonlNoteIndex | None,
    query: str,
    *,
    limit: int = 5,
) -> list[str]:
    if playbook is None:
        return []
    hits = playbook.search(query, limit=limit)
    out: list[str] = []
    seen: set[str] = set()
    for h in hits:
        txt = h.note.summary.strip()
        if txt and txt not in seen:
            seen.add(txt)
            out.append(txt)
    # Fallback: if lexical overlap misses general engine rules, pad up to limit with top general rules
    if len(out) < limit:
        for h in playbook.search("EventStream canonicalize drop_late sessionize asof_join", limit=limit):
            txt = h.note.summary.strip()
            if txt and txt not in seen:
                seen.add(txt)
                out.append(txt)
                if len(out) >= limit:
                    break
    return out[:limit]


def evaluate_pass_at_1(
    task: RelFlowTask,
    client: VLLMCodeClient,
    *,
    model: str = "base",
    learned_lib_source: str = "",
    learned_helpers: dict[str, Callable[..., Any]] | None = None,
    playbook: JsonlNoteIndex | None = None,
    temperature: float = 0.0,
) -> EpisodeSummary:
    """Single-shot Pass@1 evaluation (1 LLM call, 1 verifier call)."""
    t0 = time.perf_counter()
    notes = retrieve_playbook_notes(playbook, f"{task.family} {task.spec_text[:240]}", limit=5)
    prompt = format_task_prompt(
        task,
        learned_lib_source=learned_lib_source,
        playbook_notes=notes,
    )
    raw, usage = client.complete_text(
        system=WORKER_SYSTEM_PROMPT,
        user=prompt,
        model=model,
        temperature=temperature,
        max_tokens=1024,
    )
    code = extract_python_code(raw)
    verifier = BudgetedRelFlowVerifier(eval_budget=1, learned_helpers=learned_helpers)
    res = verifier.evaluate(task, code)
    used_lib = ("learned_lib." in code) or any(f"{fn}(" in code for fn in (learned_helpers or {}))
    return EpisodeSummary(
        task_id=task.task_id,
        split=task.split,
        family=task.family,
        passed=res.passed,
        best_score=res.score,
        traces_passed=res.traces_passed,
        traces_total=res.traces_total,
        evals_used=verifier.unique_evals,
        evals_to_pass=1 if res.passed else None,
        total_proposals=1,
        unique_proposals=1,
        distinct_op_signatures=[res.operator_signature] if res.operator_signature else [],
        code_hashes=[res.code_hash],
        best_code=canonicalize_code(code),
        used_learned_lib=used_lib,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        llm_calls=usage.llm_calls,
        wall_clock_s=round(time.perf_counter() - t0, 3),
    )


_BRANCH_STRATEGIES = [
    "Check required pre-canonicalization vs arrival-order operators (`drop_late` BEFORE `canonicalize`) and exact output schema/sort order.",
    "Verify stateful operator contracts: tuple aggregation syntax `{'out': ('op', 'col')}`, boundary flags (`allow_exact`, `max_span`, `ttl`, `keep`, `mode`), and causal filter ordering.",
    "Inspect intermediate stream timestamp column changes (`start_ts` after `sessionize`, `window_start` after `tumbling_window`, `match_ts` after `cep_sequence`) and edge-case defaults.",
]


def run_ares_wake_episode(
    task: RelFlowTask,
    client: VLLMCodeClient,
    *,
    run_dir: Path,
    eval_budget: int = 12,
    policy_model: str = "base",
    explorer_model: str | None = None,
    learned_lib_source: str = "",
    learned_helpers: dict[str, Callable[..., Any]] | None = None,
    playbook: JsonlNoteIndex | None = None,
    num_beams: int = 2,
    siblings_per_step: int = 2,
    max_rounds_per_wave: int = 3,
    max_waves: int = 2,
) -> EpisodeSummary:
    """Solve `task` using an ARES dynamic DAG (`launch_wave -> parallel propose(G) -> select_and_repair -> wave_gate`).

    Logs complete on-policy initial attempts, repair edges `(broken_anchor, counterexample -> sibling_candidates)`,
    and final verified solutions to `run_dir` for downstream Sleep distillation.
    """
    t0 = time.perf_counter()
    run_dir.mkdir(parents=True, exist_ok=True)
    verifier = BudgetedRelFlowVerifier(eval_budget=eval_budget, learned_helpers=learned_helpers)

    lock = threading.Lock()
    state: dict[str, Any] = {
        "passed": False,
        "evals_to_pass": None,
        "best_score": -1e9,
        "best_traces": 0,
        "best_code": "",
        "best_res": None,
        "total_proposals": 0,
        "code_hashes": [],
        "op_signatures": [],
        "repair_steps": 0,
        "repair_improvements": 0,
        "initial_attempts": [],
        "repair_groups": [],
    }

    notes = retrieve_playbook_notes(playbook, f"{task.family} {task.spec_text[:240]}", limit=5)

    def _record_eval(
        *,
        code: str,
        res: VerificationResult,
        frame_kind: str,
        model_used: str,
        anchor_score: float | None,
    ) -> bool:
        with lock:
            state["total_proposals"] += 1
            if not res.budget_exceeded:
                state["code_hashes"].append(res.code_hash)
                if res.operator_signature and res.operator_signature not in state["op_signatures"]:
                    state["op_signatures"].append(res.operator_signature)
            if anchor_score is not None and not res.budget_exceeded and not res.cached:
                state["repair_steps"] += 1
                if res.score > anchor_score + 1e-4:
                    state["repair_improvements"] += 1

            if res.passed and not state["passed"]:
                state["passed"] = True
                state["evals_to_pass"] = verifier.unique_evals

            if not res.budget_exceeded and (
                (res.passed and not (state["best_res"] and state["best_res"].passed))
                or (res.score > state["best_score"] and (res.passed or not state["passed"]))
            ):
                state["best_score"] = res.score
                state["best_traces"] = res.traces_passed
                state["best_code"] = canonicalize_code(code)
                state["best_res"] = res

            if frame_kind == "initial" and not res.budget_exceeded:
                state["initial_attempts"].append(
                    {
                        "task_id": task.task_id,
                        "model": model_used,
                        "code": canonicalize_code(code),
                        "code_hash": res.code_hash,
                        "passed": res.passed,
                        "score": res.score,
                        "traces_passed": res.traces_passed,
                        "error_kind": res.error_kind,
                        "counterexample": res.counterexample[:500],
                    }
                )
            return bool(state["passed"])

    def _build_step_tasks(
        *,
        wave_idx: int,
        beam_idx: int,
        round_idx: int,
        beam_model: str,
        strategy_hint: str,
        anchor_code: str | None,
        anchor_res_dump: dict[str, Any] | None,
    ) -> tuple[list[TaskSpec], TaskSpec]:
        with lock:
            taboo_sigs = list(state["op_signatures"][-4:])

        if anchor_code is None or anchor_res_dump is None:
            frame_kind = "initial"
            # Beam 0 Wave 0 uses clean prompt (no strategy_hint) so Round-0 distribution matches Pass@1!
            hint = "" if (wave_idx == 0 and beam_idx == 0) else strategy_hint
            prompt = format_task_prompt(
                task,
                learned_lib_source=learned_lib_source,
                playbook_notes=notes,
                strategy_hint=hint,
            )
        else:
            frame_kind = "repair"
            anc_res = VerificationResult.model_validate(anchor_res_dump)
            prompt = format_repair_prompt(
                task,
                anchor_code,
                anc_res,
                learned_lib_source=learned_lib_source,
                playbook_notes=notes,
                taboo_signatures=taboo_sigs,
            )

        g = 1 if (frame_kind == "initial" and wave_idx == 0) else siblings_per_step
        sib_specs: list[TaskSpec] = []
        for s_idx in range(g):
            if g == 1:
                # Beam 0 Wave 0 is greedy (T=0.0) so ARES strictly dominates Pass@1; Beam 1 explores at T=0.35!
                temp = 0.0 if (wave_idx == 0 and beam_idx == 0) else 0.35
            else:
                temp = 0.15 + 0.25 * s_idx
            sib_specs.append(
                TaskSpec(
                    state="worker_propose",
                    input={
                        "wave_idx": wave_idx,
                        "beam_idx": beam_idx,
                        "round_idx": round_idx,
                        "sib_idx": s_idx,
                        "frame_kind": frame_kind,
                        "model": beam_model,
                        "temperature": round(temp, 2),
                        "prompt": prompt,
                        "anchor_score": anchor_res_dump["score"] if anchor_res_dump else None,
                    },
                )
            )
        advance_spec = TaskSpec(
            state="select_and_repair",
            input={
                "wave_idx": wave_idx,
                "beam_idx": beam_idx,
                "round_idx": round_idx,
                "frame_kind": frame_kind,
                "beam_model": beam_model,
                "strategy_hint": strategy_hint,
                "prompt": prompt,
                "anchor_code": anchor_code,
                "anchor_res": anchor_res_dump,
            },
        )
        return sib_specs, advance_spec

    def launch_wave_handler(t: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn | Done:
        _ = (deps, ctx)
        wave_idx = int(t.input.get("wave_idx", 0))
        with lock:
            if state["passed"] or verifier.unique_evals >= eval_budget:
                return Done(output={"status": "done_early", "wave_idx": wave_idx})
            seed_code = state["best_code"] if (wave_idx > 0 and state["best_score"] > 0.0) else None
            seed_res = state["best_res"].model_dump() if (wave_idx > 0 and state["best_res"] is not None and state["best_score"] > 0.0) else None

        beam_tasks: list[TaskSpec] = []
        for b_idx in range(num_beams):
            use_explorer = (explorer_model is not None) and (b_idx == num_beams - 1) and (explorer_model != policy_model)
            b_model = explorer_model if use_explorer else policy_model
            strat = _BRANCH_STRATEGIES[(wave_idx + b_idx) % len(_BRANCH_STRATEGIES)]
            # In Wave > 0, Beam 0 repairs from best partial solution while Beam 1 tries a fresh initial angle!
            b_anc_code = seed_code if (wave_idx > 0 and b_idx == 0) else None
            b_anc_res = seed_res if (wave_idx > 0 and b_idx == 0) else None
            beam_tasks.append(
                TaskSpec(
                    state="start_beam",
                    input={
                        "wave_idx": wave_idx,
                        "beam_idx": b_idx,
                        "beam_model": b_model,
                        "strategy_hint": strat,
                        "anchor_code": b_anc_code,
                        "anchor_res": b_anc_res,
                    },
                )
            )

        return Spawn(
            tasks=beam_tasks,
            then=TaskSpec(state="wave_gate", input={"wave_idx": wave_idx}),
        )

    def start_beam_handler(t: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn:
        _ = (deps, ctx)
        sibs, adv = _build_step_tasks(
            wave_idx=int(t.input["wave_idx"]),
            beam_idx=int(t.input["beam_idx"]),
            round_idx=0,
            beam_model=str(t.input["beam_model"]),
            strategy_hint=str(t.input["strategy_hint"]),
            anchor_code=t.input.get("anchor_code"),
            anchor_res_dump=t.input.get("anchor_res"),
        )
        return Spawn(tasks=sibs, then=adv)

    def worker_propose_handler(t: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        _ = deps
        with lock:
            already_solved = state["passed"]
        if already_solved or verifier.unique_evals >= eval_budget:
            return Done(output={"skipped": True})

        if hasattr(client, "complete_code"):
            code, usage = client.complete_code(
                system=WORKER_SYSTEM_PROMPT,
                user=str(t.input["prompt"]),
                model=str(t.input["model"]),
                temperature=float(t.input["temperature"]),
                max_tokens=1024,
                allow_syntax_retry=True,
            )
        else:
            raw_fallback, usage = client.complete_text(
                system=WORKER_SYSTEM_PROMPT,
                user=str(t.input["prompt"]),
                model=str(t.input["model"]),
                temperature=float(t.input["temperature"]),
                max_tokens=1024,
            )
            code = extract_python_code(raw_fallback)
        res = verifier.evaluate(task, code)
        solved_now = _record_eval(
            code=code,
            res=res,
            frame_kind=str(t.input["frame_kind"]),
            model_used=str(t.input["model"]),
            anchor_score=t.input.get("anchor_score"),
        )

        # If this worker solved the task, prune any remaining pending sibling proposals in the DAG!
        edits = []
        if solved_now:
            for snap in ctx.graph.tasks():
                if snap.id != t.id and snap.state in ("start_beam", "worker_propose") and snap.status == "pending":
                    edits.append(PruneBranch(task_id=snap.id, reason="episode_solved_early"))

        return Done(
            output={
                "skipped": False,
                "sib_idx": int(t.input["sib_idx"]),
                "model": str(t.input["model"]),
                "code": canonicalize_code(code),
                "res": res.model_dump(),
            },
            usage=usage,
            graph_edits=edits,
        )

    def select_and_repair_handler(t: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn | Done:
        raw_children: list[dict[str, Any]] = []
        for dep_val in deps.values():
            out = dep_val.output if isinstance(dep_val, DepOutcome) else dep_val
            ref_id = ArtifactStore.extract_ref_id(out)
            if ref_id is not None:
                out = ctx.store.get_json(ref_id)
            if isinstance(out, dict) and not out.get("skipped") and "res" in out:
                raw_children.append(out)

        if not raw_children:
            return Done(output={"status": "stopped"})

        frame_kind = str(t.input["frame_kind"])
        anc_code = t.input.get("anchor_code")
        anc_res_dump = t.input.get("anchor_res")

        if frame_kind == "repair" and anc_code is not None and anc_res_dump is not None:
            with lock:
                state["repair_groups"].append(
                    {
                        "task_id": task.task_id,
                        "family": task.family,
                        "prompt": str(t.input["prompt"]),
                        "anchor_code": str(anc_code),
                        "anchor_res": anc_res_dump,
                        "candidates": [
                            {
                                "model": c["model"],
                                "code": c["code"],
                                "passed": c["res"]["passed"],
                                "score": c["res"]["score"],
                                "traces_passed": c["res"]["traces_passed"],
                                "cached": c["res"]["cached"],
                                "error_kind": c["res"]["error_kind"],
                                "counterexample": c["res"]["counterexample"][:400],
                            }
                            for c in raw_children
                            if not c["res"]["budget_exceeded"]
                        ],
                    }
                )

        with lock:
            if state["passed"] or verifier.unique_evals >= eval_budget:
                return Done(output={"status": "solved_or_budget_exhausted"})

        # Pick best non-budget-exceeded child
        valid_children = [c for c in raw_children if not c["res"]["budget_exceeded"]]
        if not valid_children:
            return Done(output={"status": "budget_exhausted"})
        best_child = max(valid_children, key=lambda c: (1 if c["res"]["passed"] else 0, float(c["res"]["score"])))

        # Never promote an unparseable SyntaxError stub as a repair anchor; if Round-0 had a syntax error, retry clean initial!
        if anc_code is None and float(best_child["res"]["score"]) <= -0.45:
            next_code: str | None = None
            next_res: dict[str, Any] | None = None
        else:
            next_code = str(best_child["code"])
            next_res = dict(best_child["res"])
            if anc_code is not None and anc_res_dump is not None:
                if float(anc_res_dump["score"]) > float(next_res["score"]) + 1e-4:
                    next_code = str(anc_code)
                    next_res = dict(anc_res_dump)

        round_idx = int(t.input["round_idx"])
        if round_idx + 1 >= max_rounds_per_wave:
            return Done(output={"status": "wave_beam_complete", "best_score": next_res["score"] if next_res else -0.5})

        sibs, adv = _build_step_tasks(
            wave_idx=int(t.input["wave_idx"]),
            beam_idx=int(t.input["beam_idx"]),
            round_idx=round_idx + 1,
            beam_model=str(t.input["beam_model"]),
            strategy_hint=str(t.input["strategy_hint"]),
            anchor_code=next_code,
            anchor_res_dump=next_res,
        )
        return Spawn(tasks=sibs, then=adv)

    def wave_gate_handler(t: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn | Done:
        _ = (deps, ctx)
        wave_idx = int(t.input["wave_idx"])
        with lock:
            solved = state["passed"]
        if solved or verifier.unique_evals >= eval_budget or (wave_idx + 1 >= max_waves):
            return Done(output={"status": "episode_finished", "wave_idx": wave_idx})
        return Spawn(
            tasks=[TaskSpec(state="launch_wave", input={"wave_idx": wave_idx + 1})],
            then=None,
        )

    machine = StateMachine()
    machine.register_state("launch_wave", launch_wave_handler)
    machine.register_state("start_beam", start_beam_handler)
    machine.register_state("worker_propose", worker_propose_handler)
    machine.register_state("select_and_repair", select_and_repair_handler)
    machine.register_state("wave_gate", wave_gate_handler)

    run_res = machine.run(
        TaskSpec(id="launch_wave_0", state="launch_wave", input={"wave_idx": 0}),
        run_dir=run_dir,
        max_concurrent=4,
        budget=RunBudget(max_tasks=max(128, eval_budget * 8), max_depth=48, max_wall_clock_s=240.0),
    )

    # Persist structured episode artifact log for Sleep compiler
    episode_record = {
        "task_id": task.task_id,
        "split": task.split,
        "family": task.family,
        "passed": state["passed"],
        "best_score": state["best_score"] if state["best_score"] > -1e8 else -0.5,
        "traces_passed": state["best_traces"],
        "traces_total": len(task.traces),
        "evals_used": verifier.unique_evals,
        "evals_to_pass": state["evals_to_pass"],
        "best_code": state["best_code"],
        "initial_attempts": state["initial_attempts"],
        "repair_groups": state["repair_groups"],
    }
    (run_dir / "episode_trace.json").write_text(json.dumps(episode_record, indent=2), encoding="utf-8")

    used_lib = bool(state["best_code"]) and (
        ("learned_lib." in state["best_code"])
        or any(f"{fn}(" in state["best_code"] for fn in (learned_helpers or {}))
    )
    return EpisodeSummary(
        task_id=task.task_id,
        split=task.split,
        family=task.family,
        passed=bool(state["passed"]),
        best_score=round(float(state["best_score"]) if state["best_score"] > -1e8 else -0.5, 4),
        traces_passed=int(state["best_traces"]),
        traces_total=len(task.traces),
        evals_used=verifier.unique_evals,
        evals_to_pass=state["evals_to_pass"],
        total_proposals=int(state["total_proposals"]),
        unique_proposals=len(set(state["code_hashes"])),
        distinct_op_signatures=list(state["op_signatures"]),
        code_hashes=list(state["code_hashes"]),
        best_code=str(state["best_code"]),
        repair_steps=int(state["repair_steps"]),
        repair_improvements=int(state["repair_improvements"]),
        used_learned_lib=used_lib,
        prompt_tokens=run_res.usage.prompt_tokens,
        completion_tokens=run_res.usage.completion_tokens,
        llm_calls=run_res.usage.llm_calls,
        wall_clock_s=round(time.perf_counter() - t0, 3),
        run_dir=str(run_dir),
    )
