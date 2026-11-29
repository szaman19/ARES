"""Milestone 3 offline end-to-end and adversarial tests for L2 Dynamic Solver."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ares.ext.llm.base import LLMMessage, LLMResponse, LLMUsage
from ares.ext.memory import JsonlNoteIndex, Note
from ares.ext.solver import (
    CallableVerifier,
    ProblemSpec,
    Solver,
    SolverConfig,
    VerificationResult,
)
from ares.ext.tools import ListDirTool, PythonExecTool, ReadFileTool, SearchNotesTool
from ares.types import RunBudget


class _RecordingMockLLM:
    """Thread-safe deterministic mock LLM tracking prompt lengths and call payloads."""

    def __init__(
        self,
        responder: Callable[[list[dict[str, str]], str | None, int], dict[str, Any] | str],
        *,
        tokens_per_call: int = 20,
    ) -> None:
        self._responder = responder
        self._tokens_per_call = tokens_per_call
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
        total_chars = len(system or "") + sum(len(m["content"]) for m in msg_dicts)
        with self._lock:
            idx = len(self.calls)
            self.calls.append(
                {
                    "index": idx,
                    "system": system,
                    "messages": msg_dicts,
                    "total_chars": total_chars,
                }
            )
        raw = self._responder(msg_dicts, system, idx)
        text = json.dumps(raw) if isinstance(raw, dict) else str(raw)
        pt = self._tokens_per_call // 2
        ct = self._tokens_per_call - pt
        return LLMResponse(
            text=text,
            usage=LLMUsage(
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=self._tokens_per_call,
            ),
        )


def test_e2e_in_task_enqueue_tool_use_and_dead_dep_orphan_pruning(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "clue.txt").write_text("MULTIPLIER=7\n", encoding="utf-8")

    run_dir = tmp_path / "run_enqueue"
    executed_tasks: list[str] = []

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        if idx == 0:
            return {
                "summary": "Spawn main worker and a gated dead branch",
                "tasks": [
                    {"id": "gate", "title": "Gate", "instructions": "Run gate", "kind": "work"},
                    {
                        "id": "dead_branch",
                        "title": "Dead end",
                        "instructions": "Should be orphan-pruned",
                        "kind": "work",
                        "depends_on": ["gate"],
                    },
                    {
                        "id": "worker_main",
                        "title": "Main worker",
                        "instructions": "Inspect clue.txt, drop dead_branch, enqueue prereq",
                        "kind": "work",
                    },
                ],
            }
        return {"action": "stop", "summary": "Done"}

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        prompt = msgs[-1]["content"]
        if '"task_id": "gate"' in prompt:
            executed_tasks.append("gate")
            return {"action": "note_only", "summary": "gate complete"}
        if '"task_id": "dead_branch"' in prompt:
            executed_tasks.append("dead_branch")
            return {"action": "propose", "candidate": "SHOULD_NOT_RUN"}
        if '"task_id": "prereq_calc"' in prompt:
            executed_tasks.append("prereq_calc")
            if "ToolTrace" not in prompt:
                return {
                    "action": "tool_call",
                    "tool_call": {"name": "run_python", "args": {"code": "print(6 * 7)"}},
                }
            return {"action": "propose", "candidate": 42}
        if "Resume Main worker" in prompt:
            executed_tasks.append("worker_main_cont")
            return {"action": "propose", "candidate": "KEY_42"}

        executed_tasks.append("worker_main")
        if "ToolTrace" not in prompt:
            return {
                "action": "tool_call",
                "tool_call": {"name": "read_file", "args": {"path": "clue.txt"}},
            }
        return {
            "action": "enqueue_subtask",
            "summary": "Found MULTIPLIER=7; dropping dead_branch and spawning prereq_calc",
            "remove_dep_id": "dead_branch",
            "prune_orphans": True,
            "subtask": {
                "id": "prereq_calc",
                "title": "Compute 6*7",
                "instructions": "Compute 6*7 using run_python",
                "kind": "work",
            },
        }

    planner_llm = _RecordingMockLLM(planner_fn)
    worker_llm = _RecordingMockLLM(worker_fn)
    tools = [
        ListDirTool([data_dir]),
        ReadFileTool([data_dir]),
        PythonExecTool(timeout_s=5.0),
    ]
    verifier = CallableVerifier(
        lambda cand, _ctx: VerificationResult(
            passed=(cand == 42 or cand == "KEY_42"),
            score=1.0 if cand in (42, "KEY_42") else 0.0,
        )
    )

    solver = Solver(
        planner_llm=planner_llm,
        worker_llm=worker_llm,
        tools=tools,
        config=SolverConfig(max_concurrent=1),
    )
    res = solver.solve(ProblemSpec(goal="Find verified product"), verifier, run_dir=run_dir)
    assert res.status == "verified"
    assert "dead_branch" not in executed_tasks

    graph = json.loads((run_dir / "graph.json").read_text(encoding="utf-8"))
    assert graph["nodes"]["dead_branch"]["status"] == "cancelled"
    events = [
        json.loads(line)
        for line in (run_dir / "solver_events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(e["event_type"] == "branch_pruned" and e["task_id"] == "dead_branch" for e in events)


def test_e2e_cross_branch_notes_path_combining_and_o1_prompt_ceiling(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_notes"
    notes = JsonlNoteIndex(run_dir / "notes.jsonl")

    seed_ids: list[str] = []
    for i in range(105):
        n = notes.put(
            Note(
                note_id=f"bg_{i}",
                title=f"Background noise note {i}",
                summary=("Filler text " * 20) + f"item_{i}",
                tags=["noise"],
            )
        )
        seed_ids.append(n.note_id)
    notes.rollup(
        seed_ids[:50],
        Note(
            note_id="bg_rollup",
            title="Noise rollup",
            summary="Archived 50 background noise notes.",
            tags=["rollup"],
        ),
    )

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        if idx == 0:
            return {
                "summary": "Split across two discovery branches",
                "tasks": [
                    {"id": "branch_a", "title": "Branch A", "instructions": "Find first half", "kind": "work"},
                    {"id": "branch_b", "title": "Branch B", "instructions": "Find second half", "kind": "work"},
                ],
            }
        prompt = msgs[-1]["content"]
        assert "ALPHA" in prompt and "OMEGA" in prompt
        return {
            "action": "propose",
            "summary": "Combined ALPHA + OMEGA from branch notes",
            "candidate": "ALPHA-OMEGA",
        }

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        prompt = msgs[-1]["content"]
        if '"task_id": "branch_a"' in prompt:
            return {
                "action": "note_only",
                "summary": "Discovered left half",
                "note": {
                    "note_id": "clue_a",
                    "title": "Combined secret left half",
                    "summary": "Left token is ALPHA",
                    "tags": ["combine", "secret"],
                },
            }
        return {
            "action": "note_only",
            "summary": "Discovered right half",
            "note": {
                "note_id": "clue_b",
                "title": "Combined secret right half",
                "summary": "Right token is OMEGA",
                "tags": ["combine", "secret"],
            },
        }

    planner_llm = _RecordingMockLLM(planner_fn)
    worker_llm = _RecordingMockLLM(worker_fn)
    verifier = CallableVerifier(
        lambda cand, _ctx: VerificationResult(passed=(cand == "ALPHA-OMEGA"), score=1.0 if cand == "ALPHA-OMEGA" else 0.0)
    )
    solver = Solver(
        planner_llm=planner_llm,
        worker_llm=worker_llm,
        tools=[SearchNotesTool(notes)],
        note_index=notes,
    )
    res = solver.solve(ProblemSpec(goal="Combine secret token halves"), verifier, run_dir=run_dir)
    assert res.status == "verified"
    assert res.solution == "ALPHA-OMEGA"
    assert res.stats.notes_written == 2

    all_calls = planner_llm.calls + worker_llm.calls
    assert all(c["total_chars"] <= 12_000 for c in all_calls)


def test_e2e_parallel_ask_user_completes_sibling_before_suspend_and_resumes_cleanly(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run_parallel_io"
    branch_b_runs = 0
    lock = threading.Lock()

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        if idx == 0:
            return {
                "summary": "Ask user while running independent Branch B",
                "tasks": [
                    {
                        "id": "ask_branch",
                        "title": "Ask user",
                        "instructions": "Ask for color",
                        "kind": "user_input",
                        "input_request": {
                            "request_id": "req_color",
                            "prompt": "Pick color",
                            "kind": "choice",
                            "choices": ["COBALT", "CRIMSON"],
                        },
                    },
                    {
                        "id": "work_branch",
                        "title": "Independent work",
                        "instructions": "Compute base prefix",
                        "kind": "work",
                    },
                ],
            }
        prompt = msgs[-1]["content"]
        assert "COBALT" in prompt
        assert "BASE" in prompt
        return {"action": "propose", "candidate": "BASE-COBALT"}

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        nonlocal branch_b_runs
        with lock:
            branch_b_runs += 1
        return {
            "action": "note_only",
            "summary": "Computed BASE prefix",
            "note": {
                "note_id": "note_base",
                "title": "Base prefix",
                "summary": "Prefix is BASE",
                "tags": ["base"],
            },
        }

    planner_llm = _RecordingMockLLM(planner_fn)
    worker_llm = _RecordingMockLLM(worker_fn)
    verifier = CallableVerifier(
        lambda cand, _ctx: VerificationResult(passed=(cand == "BASE-COBALT"))
    )
    solver = Solver(planner_llm=planner_llm, worker_llm=worker_llm)

    susp = solver.solve(ProblemSpec(goal="Combine color and base"), verifier, run_dir=run_dir)
    assert susp.status == "suspended"
    assert len(susp.pending_inputs) == 1
    assert susp.pending_inputs[0].request_id == "req_color"
    assert branch_b_runs == 1
    graph_before = json.loads((run_dir / "graph.json").read_text(encoding="utf-8"))
    assert graph_before["nodes"]["work_branch"]["status"] == "done"

    resumed = solver.resume(run_dir, resume_inputs={"req_color": "COBALT"}, verifier=verifier)
    assert resumed.status == "verified"
    assert resumed.solution == "BASE-COBALT"
    assert branch_b_runs == 1


def test_e2e_resume_budget_exceeded_run_without_rerunning_completed_tasks(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_budget_resume"
    worker_runs = 0

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        if idx == 0:
            return {
                "summary": "Plan single worker",
                "tasks": [{"id": "w1", "title": "Work 1", "instructions": "Try initial"}],
            }
        return {"action": "propose", "candidate": "FINAL_GOOD"}

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        nonlocal worker_runs
        worker_runs += 1
        return {"action": "propose", "candidate": "NEAR_MISS"}

    planner_llm = _RecordingMockLLM(planner_fn, tokens_per_call=25)
    worker_llm = _RecordingMockLLM(worker_fn, tokens_per_call=25)
    verifier = CallableVerifier(
        lambda cand, _ctx: VerificationResult(
            passed=(cand == "FINAL_GOOD"),
            score=1.0 if cand == "FINAL_GOOD" else 0.5,
        )
    )
    solver = Solver(
        planner_llm=planner_llm,
        worker_llm=worker_llm,
        config=SolverConfig(budget=RunBudget(max_tokens=40)),
    )

    first = solver.solve(ProblemSpec(goal="Budget recovery test"), verifier, run_dir=run_dir)
    assert first.status == "budget_exceeded"
    assert first.best_candidate == "NEAR_MISS"
    assert worker_runs == 1

    resumed = solver.resume(
        run_dir,
        guidance="Propose FINAL_GOOD",
        budget=RunBudget(max_tokens=500),
        verifier=verifier,
    )
    assert resumed.status == "verified"
    assert resumed.solution == "FINAL_GOOD"
    assert worker_runs == 1


def test_e2e_worker_scope_guardrail_blocks_sibling_prune_while_replan_prunes_globally(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run_scope"

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        if idx == 0:
            return {
                "summary": "Spawn rogue worker and gated sibling",
                "tasks": [
                    {"id": "gate", "title": "Gate", "instructions": "Gate"},
                    {
                        "id": "target_sibling",
                        "title": "Sibling",
                        "instructions": "Pending sibling",
                        "depends_on": ["gate"],
                    },
                    {"id": "rogue_worker", "title": "Rogue", "instructions": "Try global prune"},
                ],
            }
        if idx == 1:
            return {
                "action": "spawn_wave",
                "summary": "Spawn optional user query",
                "tasks": [
                    {
                        "id": "ask_optional",
                        "title": "Optional ask",
                        "instructions": "Optional clarification",
                        "kind": "user_input",
                        "input_request": {
                            "request_id": "req_opt",
                            "prompt": "Optional?",
                            "required": False,
                        },
                    }
                ],
            }
        return {
            "action": "propose",
            "summary": "Replanner pruned optional branch globally and solved",
            "prune_task_ids": ["ask_optional"],
            "candidate": "GLOBAL_OK",
        }

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        prompt = msgs[-1]["content"]
        if '"task_id": "rogue_worker"' in prompt:
            return {
                "action": "propose",
                "candidate": "ROGUE",
                "prune_task_id": "target_sibling",
            }
        return {"action": "note_only", "summary": "ok"}

    planner_llm = _RecordingMockLLM(planner_fn)
    worker_llm = _RecordingMockLLM(worker_fn)
    verifier = CallableVerifier(
        lambda cand, _ctx: VerificationResult(passed=(cand == "GLOBAL_OK"))
    )
    solver = Solver(
        planner_llm=planner_llm,
        worker_llm=worker_llm,
        config=SolverConfig(max_concurrent=1),
    )

    susp = solver.solve(ProblemSpec(goal="Enforce mutation scope"), verifier, run_dir=run_dir)
    assert susp.status == "suspended"

    graph_mid = json.loads((run_dir / "graph.json").read_text(encoding="utf-8"))
    assert graph_mid["nodes"]["rogue_worker"]["status"] == "failed"
    err_msg = (graph_mid["nodes"]["rogue_worker"]["error"] or "").lower()
    assert "local scope" in err_msg or "cannot prune" in err_msg
    assert graph_mid["nodes"]["target_sibling"]["status"] == "done"

    res = solver.resume(run_dir, guidance="Prune optional branch and propose GLOBAL_OK", verifier=verifier)
    assert res.status == "verified"
    assert res.solution == "GLOBAL_OK"
    assert res.pending_inputs == []

    graph_end = json.loads((run_dir / "graph.json").read_text(encoding="utf-8"))
    assert graph_end["nodes"]["ask_optional"]["status"] == "cancelled"


def test_e2e_adversarial_malformed_llm_and_tool_errors_recover_cleanly(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "ok.txt").write_text("RECOVERED\n", encoding="utf-8")
    run_dir = tmp_path / "run_adversarial"

    worker_step = 0

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        if idx == 0:
            return {
                "summary": "Single worker",
                "tasks": [{"id": "w_adv", "title": "Adversarial", "instructions": "Read ok.txt"}],
            }
        return {"action": "stop"}

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any] | str:
        nonlocal worker_step
        worker_step += 1
        if worker_step == 1:
            return "{broken json!!!"
        if worker_step == 2:
            return {"action": "tool_call", "tool_call": {"name": "nonexistent_tool", "args": {}}}
        if worker_step == 3:
            return {"action": "tool_call", "tool_call": {"name": "read_file", "args": {"path": "../secret"}}}
        if worker_step == 4:
            return {"action": "tool_call", "tool_call": {"name": "read_file", "args": {"path": "ok.txt"}}}
        return {"action": "propose", "candidate": "RECOVERED"}

    verifier = CallableVerifier(
        lambda cand, _ctx: VerificationResult(passed=(cand == "RECOVERED"))
    )
    res = Solver(
        planner_llm=_RecordingMockLLM(planner_fn),
        worker_llm=_RecordingMockLLM(worker_fn),
        tools=[ReadFileTool([data_dir])],
    ).solve(ProblemSpec(goal="Recover from errors"), verifier, run_dir=run_dir)

    assert res.status == "verified"
    assert res.solution == "RECOVERED"
    assert (run_dir / "result.json").exists()
    assert (run_dir / "graph.json").exists()
    assert (run_dir / "solver_events.jsonl").exists()
