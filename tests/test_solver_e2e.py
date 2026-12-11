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


def test_e2e_replan_propose_loops_on_failed_verify_and_passes_grounded_tool_evidence(
    tmp_path: Path,
) -> None:
    """Regression test for Milestone 3.2 live-discovered L2 bugs:
    1. Worker tool_evidence + grounded_by_tools provenance reach Replanner.
    2. Failed replan action='propose' loops into wave+1 with verifier diagnostics (instead of exiting at wave 1).
    3. Replanner can execute bounded action='tool_call' spot-checks directly.
    """
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "slots.txt").write_text("SLOT_3=HNF4A\nSLOT_14=FOXA2\n", encoding="utf-8")
    (data_dir / "override.txt").write_text("BONUS=5\n", encoding="utf-8")
    run_dir = tmp_path / "run_m32_fixes"

    replan_calls = 0

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        nonlocal replan_calls
        prompt = msgs[-1]["content"]
        if idx == 0:
            return {
                "summary": "Spawn worker and hallucinating sibling",
                "tasks": [
                    {"id": "t_real", "title": "Scan slots", "instructions": "Read slots.txt"},
                    {"id": "t_fake", "title": "Fake note", "instructions": "Write ungrounded note"},
                ],
            }
        replan_calls += 1
        if replan_calls == 1:
            # Grounded tool output from t_real must be visible in DepOutcomes/NoteHits,
            # while t_fake's note is marked grounded_by_tools=false.
            assert "SLOT_3=HNF4A" in prompt
            assert '"grounded_by_tools": false' in prompt
            # First replan proposal intentionally misses BONUS=5 so verify fails at wave 1
            return {"action": "propose", "summary": "First synthesis attempt", "candidate": "HNF4A_0"}
        if replan_calls == 2:
            # Wave 2 must receive verifier diagnostics from failed wave-1 proposal!
            assert "missing_bonus_5" in prompt
            return {
                "action": "tool_call",
                "summary": "Spot-check override.txt",
                "tool_call": {"name": "read_file", "args": {"path": "override.txt"}},
            }
        assert "BONUS=5" in prompt
        return {"action": "propose", "summary": "Verified synthesis", "candidate": "HNF4A_5"}

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        prompt = msgs[-1]["content"]
        if '"task_id": "t_fake"' in prompt:
            return {
                "action": "note_only",
                "summary": "Guessed fake slot",
                "note": {"title": "Fake", "summary": "Use SLOT_99=FAKE", "tags": ["slot"]},
            }
        if "ToolTrace" not in prompt:
            return {
                "action": "tool_call",
                "tool_call": {"name": "read_file", "args": {"path": "slots.txt"}},
            }
        return {
            "action": "note_only",
            "summary": "Scanned slots file",
            "note": {"title": "Slots", "summary": "Found HNF4A slot", "tags": ["slot"]},
        }

    verifier = CallableVerifier(
        lambda cand, _ctx: VerificationResult(
            passed=(cand == "HNF4A_5"),
            score=1.0 if cand == "HNF4A_5" else 0.25,
            diagnostics="ok" if cand == "HNF4A_5" else "missing_bonus_5",
        )
    )
    res = Solver(
        planner_llm=_RecordingMockLLM(planner_fn),
        worker_llm=_RecordingMockLLM(worker_fn),
        tools=[ReadFileTool([data_dir]), ListDirTool([data_dir])],
        config=SolverConfig(max_concurrent=1, max_replans=3),
    ).solve(ProblemSpec(goal="Synthesize slot + bonus"), verifier, run_dir=run_dir)

    assert res.status == "verified"
    assert res.solution == "HNF4A_5"
    assert res.stats.replans == 2
    assert res.stats.verifications_run == 2


def test_event_driven_escalation_prunes_and_steers_pending_siblings(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_irq_steer"
    worker_seen: list[str] = []

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = sys_p
        if idx == 0:
            return {
                "summary": "Spawn t1 probe plus two pending dependent siblings t2 and t3",
                "tasks": [
                    {"id": "t1", "title": "Probe hypothesis A", "instructions": "Test hypothesis A"},
                    {
                        "id": "t2",
                        "title": "Hypothesis A follow-up",
                        "instructions": "Extend dead hypothesis A",
                        "depends_on": ["t1"],
                    },
                    {
                        "id": "t3",
                        "title": "Adaptive follow-up",
                        "instructions": "Use directed pivot",
                        "depends_on": ["t1"],
                    },
                ],
            }
        prompt = msgs[-1]["content"]
        assert "Trigger" in prompt and "escalation" in prompt
        assert "TaskInbox" in prompt and "DEAD_END_ALPHA" in prompt
        assert "PendingSiblings" in prompt and '"t2"' in prompt and '"t3"' in prompt
        return {
            "action": "steer",
            "summary": "Pruned t2 based on t1 dead-end escalation; steered t3 onto BETA.",
            "prune_task_ids": ["t2"],
            "directives": [
                {"target_task_id": "t3", "instruction_delta": "Pivot away from ALPHA; propose SOLUTION_BETA."}
            ],
        }

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        prompt = msgs[-1]["content"]
        if '"task_id": "t1"' in prompt:
            worker_seen.append("t1")
            return {
                "action": "escalate",
                "summary": "Hypothesis ALPHA is invalid",
                "message": {
                    "to": "replanner",
                    "kind": "dead_end",
                    "summary": "DEAD_END_ALPHA confirmed; cancel t2 and redirect t3.",
                    "suggested_prune_ids": ["t2"],
                },
            }
        if '"task_id": "t2"' in prompt:
            worker_seen.append("t2")
            return {"action": "fail", "error": "t2 should have been pruned by interrupt replan!"}
        if '"task_id": "t3"' in prompt:
            worker_seen.append("t3")
            assert "ReplannerDirectives" in prompt
            assert "SOLUTION_BETA" in prompt
            return {"action": "propose", "summary": "Followed directive", "candidate": "SOLUTION_BETA"}
        return {"action": "fail", "error": f"Unexpected worker task: {prompt[:160]}"}

    verifier = CallableVerifier(
        lambda cand, _ctx: VerificationResult(passed=(cand == "SOLUTION_BETA"), score=1.0 if cand == "SOLUTION_BETA" else 0.0)
    )
    res = Solver(
        planner_llm=_RecordingMockLLM(planner_fn),
        worker_llm=_RecordingMockLLM(worker_fn),
        config=SolverConfig(max_concurrent=1, max_replans=3, event_driven_replan=True),
    ).solve(ProblemSpec(goal="Event-driven escalation & steering"), verifier, run_dir=run_dir)

    assert res.status == "verified"
    assert res.solution == "SOLUTION_BETA"
    assert worker_seen == ["t1", "t3"]
    assert res.stats.tasks_pruned >= 1
    assert res.stats.replans == 1


def test_contrastive_best_and_failing_runs_and_duplicate_bounce(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_contrastive"
    verify_calls: list[str] = []

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = sys_p
        if idx == 0:
            return {
                "summary": "Wave 1 initial candidate",
                "tasks": [{"id": "w1", "title": "Wave 1 worker", "instructions": "Propose candidate"}],
            }
        prompt = msgs[-1]["content"]
        if idx == 1:
            assert "FailingRuns" in prompt and "BAD_V1" in prompt
            return {
                "summary": "Wave 2 worker after contrasting Wave 1 failure",
                "action": "spawn_wave",
                "tasks": [{"id": "w2", "title": "Wave 2 worker", "instructions": "Try something new"}],
            }
        # Wave 3 replan sees BOTH BestRuns (SCORE=0.6) and FailingRuns (BAD_V1 score=0.1, NEAR_V2 score=0.6)
        assert "BestRuns" in prompt and "FailingRuns" in prompt
        assert "BAD_V1" in prompt and "NEAR_V2" in prompt
        return {"action": "propose", "summary": "Synthesize winner", "candidate": "GOLD_V3"}

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        prompt = msgs[-1]["content"]
        if '"task_id": "w1"' in prompt:
            return {"action": "propose", "summary": "Try V1", "candidate": "BAD_V1"}
        if '"task_id": "w2"' in prompt:
            # First try accidentally repeats BAD_V1 -> duplicate bounce must prevent calling verifier again!
            if "Correction" not in prompt:
                return {"action": "propose", "summary": "Repeat V1", "candidate": "BAD_V1"}
            assert "Duplicate candidate" in prompt and "BAD_V1" in prompt
            return {"action": "propose", "summary": "Pivoted to NEAR_V2", "candidate": "NEAR_V2"}
        return {"action": "fail", "error": "Unexpected task"}

    def verify_fn(cand: Any, _ctx: VerifyContext) -> VerificationResult:
        verify_calls.append(str(cand))
        if cand == "GOLD_V3":
            return VerificationResult(passed=True, score=1.0, diagnostics="exact_match")
        if cand == "NEAR_V2":
            return VerificationResult(passed=False, score=0.6, diagnostics="close_missing_tail")
        return VerificationResult(passed=False, score=0.1, diagnostics="wrong_prefix")

    res = Solver(
        planner_llm=_RecordingMockLLM(planner_fn),
        worker_llm=_RecordingMockLLM(worker_fn),
        config=SolverConfig(max_concurrent=1, max_replans=4),
    ).solve(ProblemSpec(goal="Contrastive optimization"), CallableVerifier(verify_fn), run_dir=run_dir)

    assert res.status == "verified"
    assert res.solution == "GOLD_V3"
    # BAD_V1 was verified only ONCE even though w2 proposed it before duplicate bounce!
    assert verify_calls == ["BAD_V1", "NEAR_V2", "GOLD_V3"]
    assert res.stats.verifications_run == 3


def test_configurable_unbounded_and_per_role_prompt_budgets(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_budgets"
    notes = JsonlNoteIndex(run_dir / "notes.jsonl")
    long_note_body = "EVIDENCE_MARKER " + ("X " * 1600) + " TAIL_TOKEN"
    notes.put(
        Note(
            note_id="long_1",
            title="Long grounded evidence",
            summary=long_note_body,
            tags=["evidence"],
        )
    )

    seen_planner_lens: list[int] = []
    seen_worker_prompts: list[str] = []

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = sys_p
        seen_planner_lens.append(len(msgs[-1]["content"]))
        if idx == 0:
            return {
                "summary": "Run worker",
                "tasks": [{"id": "w1", "title": "Read evidence", "instructions": "Find EVIDENCE_MARKER"}],
            }
        return {"action": "stop", "summary": "Done"}

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        prompt = msgs[-1]["content"]
        seen_worker_prompts.append(prompt)
        # With worker_max_prompt_chars=None, the long note is NOT artificially clipped below 280 chars
        assert "TAIL_TOKEN" in prompt
        return {"action": "propose", "candidate": "OK"}

    res = Solver(
        planner_llm=_RecordingMockLLM(planner_fn),
        worker_llm=_RecordingMockLLM(worker_fn),
        note_index=notes,
        config=SolverConfig(
            max_concurrent=1,
            planner_max_prompt_chars=1800,
            worker_max_prompt_chars=None,
        ),
    ).solve(ProblemSpec(goal="Find EVIDENCE_MARKER"), CallableVerifier(lambda c, _ctx: VerificationResult(passed=(c == "OK"))), run_dir=run_dir)

    assert res.status == "verified"
    assert len(seen_worker_prompts[0]) > 3000
    assert all(n <= 1800 for n in seen_planner_lens)


def test_concurrent_verify_failures_coalesce_to_single_interrupt(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_irq_coalesce"
    replan_triggers: list[str] = []

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = msgs
        _ = sys_p
        if idx == 0:
            return {
                "summary": "Parallel wave with two failing probes and a pending dependent sibling",
                "tasks": [
                    {"id": "p1", "title": "Probe 1", "instructions": "Try C1"},
                    {"id": "p2", "title": "Probe 2", "instructions": "Try C2"},
                    {"id": "p3", "title": "Combined probe", "instructions": "Follow-up", "depends_on": ["p1", "p2"]},
                ],
            }
        replan_triggers.append(f"call_{idx}")
        return {"action": "propose", "summary": "Coalesced synthesis", "candidate": "WIN"}

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        prompt = msgs[-1]["content"]
        if '"task_id": "p1"' in prompt:
            return {"action": "propose", "candidate": "FAIL_1"}
        if '"task_id": "p2"' in prompt:
            return {"action": "propose", "candidate": "FAIL_2"}
        return {"action": "propose", "candidate": "FAIL_3"}

    res = Solver(
        planner_llm=_RecordingMockLLM(planner_fn),
        worker_llm=_RecordingMockLLM(worker_fn),
        config=SolverConfig(max_concurrent=3, max_replans=4, event_driven_replan=True),
    ).solve(
        ProblemSpec(goal="Coalesce concurrent IRQs"),
        CallableVerifier(lambda c, _ctx: VerificationResult(passed=(c == "WIN"), score=1.0 if c == "WIN" else 0.1)),
        run_dir=run_dir,
    )

    assert res.status == "verified"
    assert res.solution == "WIN"
    # Even though p1 and p2 both failed verify in the same max_concurrent=3 wave, IRQ coalesced to 1 replan
    assert len(replan_triggers) == 1


def test_interrupt_spawn_wave_pruning_wave1_siblings_completes_full_subtree(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_irq_subtree"
    events_seen: list[str] = []

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (msgs, sys_p)
        if idx == 0:
            return {
                "summary": "Wave 1 with t1 and gated sibling t2",
                "tasks": [
                    {"id": "t1", "title": "Initial probe", "instructions": "Try INITIAL_BAD"},
                    {"id": "t2", "title": "Gated sibling", "instructions": "Run DEAD_SIB", "depends_on": ["t1"]},
                ],
            }
        # Interrupt replan prunes t2 AND spawns Wave 2 [w2_1] whose winner must complete BEFORE root finishes!
        return {
            "action": "spawn_wave",
            "summary": "Pruned t2 and spawned replacement Wave 2",
            "prune_task_ids": ["t2"],
            "tasks": [{"id": "w2_1", "title": "Replacement probe", "instructions": "Propose SUBTREE_WIN"}],
        }

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        prompt = msgs[-1]["content"]
        if '"task_id": "t1"' in prompt:
            events_seen.append("t1")
            return {"action": "propose", "candidate": "INITIAL_BAD"}
        if '"task_id": "t2"' in prompt:
            events_seen.append("t2")
            return {"action": "fail", "error": "t2 must be pruned"}
        events_seen.append("w2_1")
        return {"action": "propose", "candidate": "SUBTREE_WIN"}

    res = Solver(
        planner_llm=_RecordingMockLLM(planner_fn),
        worker_llm=_RecordingMockLLM(worker_fn),
        config=SolverConfig(max_concurrent=2, max_replans=4, event_driven_replan=True),
    ).solve(
        ProblemSpec(goal="Interrupt spawns subtree safely"),
        CallableVerifier(lambda c, _ctx: VerificationResult(passed=(c == "SUBTREE_WIN"), score=1.0 if c == "SUBTREE_WIN" else 0.1)),
        run_dir=run_dir,
    )

    assert res.status == "verified"
    assert res.solution == "SUBTREE_WIN"
    assert events_seen == ["t1", "w2_1"]
    assert res.stats.tasks_pruned >= 1


def test_replan_sanitizes_active_ancestor_depends_on_without_cycle(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_sanitize_deps"

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (msgs, sys_p)
        if idx == 0:
            return {
                "summary": "Wave 1 probe",
                "tasks": [{"id": "t1", "title": "Probe 1", "instructions": "Try V1"}],
            }
        # Deliberately reference active ancestor 'plan_1' + 'replan_1' and unknown 'phantom_dep'
        return {
            "action": "spawn_wave",
            "summary": "Wave 2 with bad ancestor depends_on",
            "tasks": [
                {
                    "id": "w2_win",
                    "title": "Valid work",
                    "instructions": "Propose SAFE_WIN",
                    "depends_on": ["plan_1", "replan_1", "phantom_dep"],
                }
            ],
        }

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        if '"task_id": "t1"' in msgs[-1]["content"]:
            return {"action": "propose", "candidate": "V1"}
        return {"action": "propose", "candidate": "SAFE_WIN"}

    res = Solver(
        planner_llm=_RecordingMockLLM(planner_fn),
        worker_llm=_RecordingMockLLM(worker_fn),
        config=SolverConfig(max_concurrent=2, max_replans=3),
    ).solve(
        ProblemSpec(goal="Sanitize ancestor depends_on"),
        CallableVerifier(lambda c, _ctx: VerificationResult(passed=(c == "SAFE_WIN"), score=1.0 if c == "SAFE_WIN" else 0.1)),
        run_dir=run_dir,
    )

    assert res.status == "verified"
    assert res.solution == "SAFE_WIN"


def test_unbounded_wall_clock_and_replans_complete_multi_wave(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_unbounded_budget"

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (msgs, sys_p)
        if idx == 0:
            return {
                "summary": "Wave 1 initial probe",
                "tasks": [{"id": "w1", "title": "Probe 1", "instructions": "Try BAD_1"}],
            }
        if idx == 1:
            return {
                "summary": "Wave 2 follow-up",
                "action": "spawn_wave",
                "tasks": [{"id": "w2", "title": "Probe 2", "instructions": "Try BAD_2"}],
            }
        return {"action": "propose", "summary": "Wave 3 final candidate", "candidate": "UNBOUNDED_WIN"}

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        if '"task_id": "w1"' in msgs[-1]["content"]:
            return {"action": "propose", "candidate": "BAD_1"}
        return {"action": "propose", "candidate": "BAD_2"}

    res = Solver(
        planner_llm=_RecordingMockLLM(planner_fn),
        worker_llm=_RecordingMockLLM(worker_fn),
        config=SolverConfig(
            budget=RunBudget(max_wall_clock_s=None),
            max_concurrent=2,
            max_replans=None,
            event_driven_replan=True,
        ),
    ).solve(
        ProblemSpec(goal="Solve with unbounded wall clock and replans"),
        CallableVerifier(lambda c, _ctx: VerificationResult(passed=(c == "UNBOUNDED_WIN"), score=1.0 if c == "UNBOUNDED_WIN" else 0.1)),
        run_dir=run_dir,
    )

    assert res.status == "verified"
    assert res.solution == "UNBOUNDED_WIN"
    assert res.stats.replans == 2


def test_midrun_cancel_short_circuits_and_json_candidate_unwrapping(tmp_path: Path) -> None:
    from ares.ext.solver import CancelToken
    from ares.ext.solver.protocol import ReplanDecision, WorkerAction, canonical_candidate_key, run_replan_step
    from ares.types import GraphView

    # 1. Stringified JSON candidate unwraps identically across WorkerAction, ReplanDecision, canonical key
    wa = WorkerAction.model_validate({"action": "propose", "candidate": '{"perturbation": "A_B"}'})
    assert wa.candidate == {"perturbation": "A_B"}
    rd = ReplanDecision.model_validate({"action": "propose", "candidate": '{"perturbation": "A_B"}'})
    assert rd.candidate == {"perturbation": "A_B"}
    assert canonical_candidate_key('{"perturbation":"A_B"}') == canonical_candidate_key({"perturbation": "A_B"})

    # 2. run_replan_step bounces duplicate ReplanDecision.propose and stops cleanly if repeated
    replan_calls: list[list[dict[str, str]]] = []

    def dup_planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        replan_calls.append(msgs)
        return {"action": "propose", "candidate": '{"perturbation": "A_B"}', "summary": "dup"}

    decision, _ = run_replan_step(
        _RecordingMockLLM(dup_planner_fn),
        spec=ProblemSpec(goal="Avoid duplicate replan propose"),
        graph_view=GraphView(),
        dep_outcomes={},
        duplicate_candidate_checker=lambda c: (
            "Duplicate candidate already tested" if canonical_candidate_key(c) == canonical_candidate_key({"perturbation": "A_B"}) else None
        ),
    )
    assert decision.action == "stop"
    assert "Duplicate candidate" in decision.summary
    assert len(replan_calls) == 2

    # 3. Mid-run CancelToken inside Verifier prunes siblings, skips IRQ, preserves best candidate/score
    run_dir = tmp_path / "run_mid_cancel"
    cancel_token = CancelToken()
    worker_seen: list[str] = []

    def planner_cancel_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (msgs, sys_p)
        if idx == 0:
            return {
                "summary": "Sequential waves to test mid-run cancel",
                "tasks": [
                    {"id": "p1", "title": "Probe 1", "instructions": "Try C1"},
                    {"id": "p2", "title": "Gated Sibling", "instructions": "Try C2", "depends_on": ["p1"]},
                ],
            }
        raise AssertionError("Replanner must NOT run after verifier triggers CancelToken")

    def worker_cancel_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        prompt = msgs[-1]["content"]
        if '"task_id": "p1"' in prompt:
            worker_seen.append("p1")
            return {"action": "propose", "candidate": '{"perturbation": "A_B"}'}
        worker_seen.append("other")
        return {"action": "propose", "candidate": "SHOULD_NOT_RUN"}

    def cancelling_verifier(cand: Any, _ctx: VerifyContext) -> VerificationResult:
        assert cand == {"perturbation": "A_B"}
        cancel_token.cancel("External problem budget exhausted")
        return VerificationResult(passed=False, score=0.75, diagnostics="Near miss before budget exhausted")

    res = Solver(
        planner_llm=_RecordingMockLLM(planner_cancel_fn),
        worker_llm=_RecordingMockLLM(worker_cancel_fn),
        config=SolverConfig(max_concurrent=2, max_replans=None, event_driven_replan=True),
    ).solve(
        ProblemSpec(goal="Halt cleanly on CancelToken inside verifier"),
        CallableVerifier(cancelling_verifier),
        run_dir=run_dir,
        cancel_token=cancel_token,
    )

    assert res.status == "budget_exceeded"
    assert "External problem budget exhausted" in res.summary
    assert res.best_candidate == {"perturbation": "A_B"}
    assert res.best_verification is not None and res.best_verification.score == 0.75
    assert res.stats.replans == 0
    assert res.stats.tasks_pruned >= 1
    assert worker_seen == ["p1"]


def test_frontier_first_snapshot_exposes_newest_frontier_and_wave_spine() -> None:
    from ares.ext.solver.protocol import run_replan_step
    from ares.types import DepOutcome, GraphView, TaskSnapshot

    tasks_map: dict[str, TaskSnapshot] = {}
    for i in range(1, 25):
        tasks_map[f"old_task_{i}"] = TaskSnapshot(
            id=f"old_task_{i}",
            state="execute_task",
            status="done",
            depth=1,
            has_output=True,
        )
    tasks_map["frontier_active_1"] = TaskSnapshot(
        id="frontier_active_1",
        state="execute_task",
        status="pending",
        depth=1,
    )
    tasks_map["frontier_verify_2"] = TaskSnapshot(
        id="frontier_verify_2",
        state="verify",
        status="done",
        depth=1,
        has_output=True,
    )

    seen_prompts: list[str] = []

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        seen_prompts.append(msgs[-1]["content"])
        return {"action": "stop", "summary": "Checked frontier"}

    decision, _ = run_replan_step(
        _RecordingMockLLM(planner_fn),
        spec=ProblemSpec(goal="Inspect newest frontier"),
        graph_view=GraphView(tasks_map),
        dep_outcomes={"frontier_verify_2": DepOutcome(task_id="frontier_verify_2", status="done", output="ok")},
        tested_candidate_keys=["KEY_A", "KEY_B"],
        proc_interface="guided",
    )
    assert decision.action == "stop"
    prompt = seen_prompts[0]
    assert "FrontierGraph" in prompt
    assert "frontier_active_1" in prompt
    assert "frontier_verify_2" in prompt
    assert "wave_spine" in prompt
    assert "TestedCandidates" in prompt
    assert "KEY_A" in prompt
    # Oldest Wave 1 task was archived out of active_frontier
    assert "old_task_1\"" not in prompt.split("wave_spine")[0]


def test_guided_and_fs_proc_introspection_with_proc_ask_role_billing(tmp_path: Path) -> None:
    import pytest

    from ares.store import ProcStore

    secret_in_think = "SECRET_THINK_739"
    secret_in_tool = "SECRET_SPILLED_918"

    class _LargeTool:
        name = "dump_big_blob"
        description = "Return a >1500-char payload to verify full ProcStore spilling."
        parameters_schema: dict[str, Any] = {"type": "object", "properties": {}}
        cacheable = False

        def execute(self, args: dict[str, Any], ctx: Any) -> Any:
            _ = (args, ctx)
            from ares.ext.tools.base import ToolResult

            return ToolResult(
                ok=True,
                output={"padding": "X" * 1700, "secret_code": secret_in_tool},
            )

    for mode in ("guided", "fs"):
        run_dir = tmp_path / f"run_proc_{mode}"
        recovered_secrets: dict[str, str] = {}

        def planner_fn(
            msgs: list[dict[str, str]],
            sys_p: str | None,
            idx: int,
            *,
            cur_mode: str = mode,
        ) -> dict[str, Any]:
            _ = sys_p
            prompt = msgs[-1]["content"]
            if idx == 0:
                return {
                    "summary": "Wave 1 probe",
                    "tasks": [{"id": "w1_probe", "title": "Probe 1", "instructions": "Run dump_big_blob"}],
                }
            if idx == 1:
                if cur_mode == "guided":
                    return {
                        "action": "tool_call",
                        "summary": "Search for secret in Wave 1 trace",
                        "tool_call": {"name": "proc_search", "args": {"query": secret_in_tool}},
                    }
                return {
                    "action": "tool_call",
                    "summary": "Grep /proc for secret",
                    "tool_call": {"name": "proc_grep", "args": {"pattern": secret_in_tool}},
                }
            if idx == 2:
                assert secret_in_tool in prompt
                if cur_mode == "guided":
                    return {
                        "action": "tool_call",
                        "summary": "Read spilled tool output directly",
                        "tool_call": {"name": "proc_read", "args": {"task_id": "w1_probe", "section": "summary"}},
                    }
                return {
                    "action": "tool_call",
                    "summary": "List /proc/w1_probe",
                    "tool_call": {"name": "proc_ls", "args": {"path": "w1_probe/files"}},
                }
            if idx == 3:
                return {
                    "action": "tool_call",
                    "summary": "Ask w1_probe communication agent about its <think> reasoning and spilled code",
                    "tool_call": {
                        "name": "proc_ask",
                        "args": {
                            "queries": [
                                {"task_id": "w1_probe", "question": "What secrets were in reasoning and tool output?"}
                            ]
                        },
                    },
                }
            recovered_secrets[cur_mode] = prompt
            return {"action": "propose", "summary": "Combine secrets", "candidate": f"{secret_in_think}+{secret_in_tool}"}

        def worker_or_comm_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> str | dict[str, Any]:
            prompt = msgs[-1]["content"]
            if sys_p and "Task Communication Agent" in sys_p:
                assert secret_in_think in prompt
                assert secret_in_tool in prompt
                return {
                    "answer": f"Found {secret_in_think} and {secret_in_tool}",
                    "evidence": [{"step": "llm_step_1", "quote": secret_in_think}],
                    "not_in_record": False,
                }
            if "ToolTrace" not in prompt:
                return (
                    f"<think>Hidden reasoning note: {secret_in_think}</think>\n"
                    + json.dumps({"action": "tool_call", "tool_call": {"name": "dump_big_blob", "args": {}}})
                )
            return json.dumps({"action": "propose", "candidate": "INITIAL_INCOMPLETE"})

        res = Solver(
            planner_llm=_RecordingMockLLM(planner_fn, tokens_per_call=20),
            worker_llm=_RecordingMockLLM(worker_or_comm_fn, tokens_per_call=14),
            tools=[_LargeTool()],
            config=SolverConfig(
                max_concurrent=1,
                max_replans=4,
                replan_max_tool_steps=5,
                proc_interface=mode,  # type: ignore[arg-type]
                worker_max_prompt_chars=900,  # forces tool output spilling into ProcStore files
            ),
        ).solve(
            ProblemSpec(goal="Recover hidden secrets via ProcStore introspection"),
            CallableVerifier(lambda c, _ctx: VerificationResult(passed=(c == f"{secret_in_think}+{secret_in_tool}"), score=1.0 if "+" in str(c) else 0.1)),
            run_dir=run_dir,
        )

        assert res.status == "verified"
        assert res.solution == f"{secret_in_think}+{secret_in_tool}"
        assert set(res.usage_by_role.keys()) == {"planner", "worker"}
        # Verify proc_ask billed at least one call onto worker role (w1_probe ran 2 LLM calls + proc_ask 1 call = 3)
        assert res.usage_by_role["worker"].llm_calls >= 3
        pstore = ProcStore(run_dir / "proc", reset=False)
        assert pstore.search_text(secret_in_think), "Raw <think> reasoning must be preserved in ProcStore"
        assert pstore.list_files("w1_probe"), "Spilled tool output and prompt files must exist"
        _ = pytest


def test_tool_memoization_single_flight_and_ok_only(tmp_path: Path) -> None:
    from ares.ext.tools.base import ToolResult

    class _CountingCacheTool:
        name = "slow_lookup"
        description = "Cacheable lookup that fails on query='bad' and succeeds on query='good'."
        parameters_schema: dict[str, Any] = {
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
        }
        cacheable = True

        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.calls_by_q: dict[str, int] = {}
            self.barrier = threading.Barrier(2, timeout=5.0)

        def execute(self, args: dict[str, Any], ctx: Any) -> ToolResult:
            _ = ctx
            q = str(args.get("q") or "")
            with self.lock:
                self.calls_by_q[q] = self.calls_by_q.get(q, 0) + 1
            if q == "bad":
                return ToolResult(ok=False, error="Transient error")
            return ToolResult(ok=True, output={"q": q, "answer": 42})

    class _UncachedTool:
        name = "mutating_probe"
        description = "Non-cacheable side-effect tool."
        parameters_schema: dict[str, Any] = {"type": "object", "properties": {"q": {"type": "string"}}}
        cacheable = False

        def __init__(self) -> None:
            self.calls = 0

        def execute(self, args: dict[str, Any], ctx: Any) -> ToolResult:
            _ = (args, ctx)
            self.calls += 1
            return ToolResult(ok=True, output={"call_num": self.calls})

    cached_tool = _CountingCacheTool()
    uncached_tool = _UncachedTool()

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (msgs, sys_p)
        if idx == 0:
            return {
                "summary": "Two parallel workers calling identical cacheable + uncached tools",
                "tasks": [
                    {"id": "w1", "title": "Worker 1", "instructions": "Query slow_lookup good"},
                    {"id": "w2", "title": "Worker 2", "instructions": "Query slow_lookup good too"},
                ],
            }
        return {"action": "propose", "candidate": "DONE"}

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        prompt = msgs[-1]["content"]
        if '"step": 1' not in prompt:
            # First step: call cacheable("bad") -> fail (must NOT cache!)
            return {"action": "tool_call", "tool_call": {"name": "slow_lookup", "args": {"q": "bad"}}}
        if '"step": 2' not in prompt:
            return {"action": "tool_call", "tool_call": {"name": "slow_lookup", "args": {"q": "good"}}}
        if '"step": 3' not in prompt:
            return {"action": "tool_call", "tool_call": {"name": "mutating_probe", "args": {"q": "x"}}}
        cand = "C1" if '"task_id": "w1"' in prompt else "DONE"
        return {"action": "propose", "candidate": cand}

    res = Solver(
        planner_llm=_RecordingMockLLM(planner_fn),
        worker_llm=_RecordingMockLLM(worker_fn),
        tools=[cached_tool, uncached_tool],
        config=SolverConfig(max_concurrent=1, enable_tool_cache=True, irq_on_verify_failure=False),
    ).solve(
        ProblemSpec(goal="Verify memoization and ok-only caching"),
        CallableVerifier(lambda c, _ctx: VerificationResult(passed=(c == "DONE"))),
        run_dir=tmp_path / "run_tool_cache",
    )

    assert res.status == "verified"
    assert cached_tool.calls_by_q["good"] == 1  # deduplicated across w1 & w2!
    assert cached_tool.calls_by_q["bad"] == 2  # ok=False was NOT cached!
    assert uncached_tool.calls == 2  # cacheable=False executed both times!


def test_worker_graceful_final_turn_handoff_preserves_evidence(tmp_path: Path) -> None:
    from ares.ext.solver.protocol import run_worker_tool_loop
    from ares.ext.tools.base import ToolResult

    class _SimpleTool:
        name = "ping"
        description = "Ping"
        parameters_schema: dict[str, Any] = {"type": "object", "properties": {}}

        def execute(self, args: dict[str, Any], ctx: Any) -> ToolResult:
            _ = (args, ctx)
            return ToolResult(ok=True, output={"signal": "EVIDENCE_OK"})

    # 1. Forced final turn honors terminal 'propose'
    def llm_recovers_on_handoff(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = sys_p
        if "FINAL TURN" in msgs[-1]["content"]:
            return {"action": "propose", "candidate": "FINAL_HANDOFF_WIN"}
        return {"action": "tool_call", "tool_call": {"name": "ping", "args": {}}}

    act1, trace1, _ = run_worker_tool_loop(
        _RecordingMockLLM(llm_recovers_on_handoff),
        spec=ProblemSpec(goal="Handoff test"),
        task_id="wh1",
        instructions="Inspect ping",
        tools=[_SimpleTool()],
        max_tool_steps=2,
        run_dir=tmp_path,
    )
    assert act1.action == "propose"
    assert act1.candidate == "FINAL_HANDOFF_WIN"
    assert len(trace1) == 2

    # 2. If worker STILL emits tool_call on final turn, falls back to graceful 'escalate' preserving trace
    def llm_keeps_calling_tool(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (msgs, sys_p, idx)
        return {"action": "tool_call", "tool_call": {"name": "ping", "args": {}}}

    act2, trace2, _ = run_worker_tool_loop(
        _RecordingMockLLM(llm_keeps_calling_tool),
        spec=ProblemSpec(goal="Graceful escalate test"),
        task_id="wh2",
        instructions="Inspect ping",
        tools=[_SimpleTool()],
        max_tool_steps=2,
        run_dir=tmp_path,
    )
    assert act2.action == "escalate"
    assert len(trace2) == 2
    assert act2.message is not None and "ping(ok=True)" in act2.message.summary


def test_action_steer_liveness_recovers_when_steered_worker_fails_or_empty(tmp_path: Path) -> None:
    # Case A: wave-end replan emits 'steer' while a pending sibling exists; sibling fails; safety-net replan wakes!
    def planner_wave_steer(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (msgs, sys_p)
        if idx == 0:
            return {
                "summary": "Initial wave",
                "tasks": [
                    {"id": "t_fast_fail", "title": "Fast probe", "instructions": "Escalate immediately"},
                    {"id": "t_sibling", "title": "Steered sibling", "instructions": "Later fail", "depends_on": ["t_fast_fail"]},
                ],
            }
        if idx == 1:
            # First replan sees interrupt/escalation and steers t_sibling WITHOUT spawning new tasks
            return {
                "action": "steer",
                "summary": "Steer t_sibling",
                "directives": [{"target_task_id": "t_sibling", "instruction_delta": "Proceed now"}],
            }
        # Wave continuation wakes up when t_sibling fails and recovers with winning candidate!
        return {"action": "propose", "summary": "Recovered after steered sibling failed", "candidate": "STEER_RECOVERED"}

    def worker_wave_steer(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        prompt = msgs[-1]["content"]
        if '"task_id": "t_fast_fail"' in prompt:
            return {"action": "escalate", "summary": "t_fast_fail hit dead end"}
        return {"action": "fail", "error": "t_sibling failed after steering"}

    res_a = Solver(
        planner_llm=_RecordingMockLLM(planner_wave_steer),
        worker_llm=_RecordingMockLLM(worker_wave_steer),
        config=SolverConfig(max_concurrent=2, max_replans=5, event_driven_replan=True),
    ).solve(
        ProblemSpec(goal="Survive steered sibling failure"),
        CallableVerifier(lambda c, _ctx: VerificationResult(passed=(c == "STEER_RECOVERED"))),
        run_dir=tmp_path / "steer_fail_sib",
    )
    assert res_a.status == "verified"
    assert res_a.solution == "STEER_RECOVERED"

    # Case B: empty steer (zero surviving workers) does NOT silently exit unverified; falls back to recovery worker
    def planner_empty_steer(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (msgs, sys_p)
        if idx == 0:
            return {"summary": "W1", "tasks": [{"id": "w1", "title": "W1", "instructions": "Try A"}]}
        if idx == 1:
            return {"action": "steer", "summary": "Empty steer fallback check"}
        return {"action": "propose", "candidate": "EMPTY_STEER_WIN"}

    def worker_empty_steer(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        if '"task_id": "w1"' in msgs[-1]["content"]:
            return {"action": "propose", "candidate": "BAD"}
        return {"action": "propose", "candidate": "EMPTY_STEER_WIN"}

    res_b = Solver(
        planner_llm=_RecordingMockLLM(planner_empty_steer),
        worker_llm=_RecordingMockLLM(worker_empty_steer),
        config=SolverConfig(max_concurrent=1, max_replans=4, irq_on_verify_failure=False),
    ).solve(
        ProblemSpec(goal="Recover on empty steer"),
        CallableVerifier(lambda c, _ctx: VerificationResult(passed=(c == "EMPTY_STEER_WIN"))),
        run_dir=tmp_path / "steer_empty",
    )
    assert res_b.status == "verified"
    assert res_b.solution == "EMPTY_STEER_WIN"


def test_custom_candidate_key_fn_dedup_and_midrun_crash_recovery(tmp_path: Path) -> None:
    def norm_pair_key(cand: Any) -> str:
        if isinstance(cand, dict) and "perturbation" in cand:
            toks = sorted(str(cand["perturbation"]).upper().split("_"))
            return "_".join(toks)
        return ""

    # 1. Equivalent permutation {"perturbation": "B_A"} caught as duplicate of {"perturbation": "A_B"}
    run_dir_dedup = tmp_path / "run_custom_dedup"
    saw_bounce: list[bool] = []

    def planner_dedup(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (msgs, sys_p)
        if idx == 0:
            return {
                "summary": "Two sequential probes",
                "tasks": [
                    {"id": "p1", "title": "Try A_B", "instructions": "Propose A_B"},
                    {"id": "p2", "title": "Try B_A", "instructions": "Propose B_A then recover", "depends_on": ["p1"]},
                ],
            }
        return {"action": "stop", "summary": "Done"}

    def worker_dedup(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        prompt = msgs[-1]["content"]
        if '"task_id": "p1"' in prompt:
            return {"action": "propose", "candidate": {"perturbation": "A_B"}}
        if "Duplicate candidate" in prompt:
            saw_bounce.append(True)
            return {"action": "propose", "candidate": {"perturbation": "WIN_PAIR"}}
        return {"action": "propose", "candidate": {"perturbation": "B_A"}}

    res_dedup = Solver(
        planner_llm=_RecordingMockLLM(planner_dedup),
        worker_llm=_RecordingMockLLM(worker_dedup),
        candidate_key_fn=norm_pair_key,
        config=SolverConfig(max_concurrent=1, irq_on_verify_failure=False),
    ).solve(
        ProblemSpec(goal="Custom canonical key dedup"),
        CallableVerifier(lambda c, _ctx: VerificationResult(passed=(isinstance(c, dict) and c.get("perturbation") == "WIN_PAIR"))),
        run_dir=run_dir_dedup,
    )
    assert res_dedup.status == "verified"
    assert saw_bounce == [True]

    # 2. Simulated mid-run crash: abort before _finalize_run(), remove result.json, and resume!
    crash_dir = tmp_path / "run_mid_crash"

    class _CrashAfterWave1(RuntimeError):
        pass

    def planner_crash(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (msgs, sys_p)
        if idx == 0:
            return {"summary": "W1", "tasks": [{"id": "c1", "title": "C1", "instructions": "Try C1"}]}
        return {"action": "propose", "candidate": "RECOVERED_AFTER_CRASH"}

    def worker_crash(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (msgs, sys_p, idx)
        raise _CrashAfterWave1("Simulated SIGKILL during Wave 1")

    def verifier_fn(c: Any, _ctx: VerifyContext) -> VerificationResult:
        return VerificationResult(passed=(c == "RECOVERED_AFTER_CRASH"))

    # Note: StateMachine catches exceptions inside _execute_task and marks task failed;
    # to simulate an abrupt process kill mid-run BEFORE _finalize_run, trigger crash inside verifier!
    crashed_once = {"flag": False}

    def crashing_verifier(c: Any, ctx: VerifyContext) -> VerificationResult:
        if not crashed_once["flag"]:
            crashed_once["flag"] = True
            # Write incremental checkpoint via Solve -> BaseException raised inside verifier aborts machine.run()
            raise KeyboardInterrupt("Simulated hard SIGINT before _finalize_run")
        return verifier_fn(c, ctx)

    solver_c = Solver(
        planner_llm=_RecordingMockLLM(planner_crash),
        worker_llm=_RecordingMockLLM(lambda m, s, i: {"action": "propose", "candidate": "BAD_W1"}),
        config=SolverConfig(max_concurrent=1, enable_tool_cache=True),
    )
    try:
        solver_c.solve(
            ProblemSpec(goal="Recover after mid-run SIGINT"),
            CallableVerifier(crashing_verifier),
            run_dir=crash_dir,
        )
    except KeyboardInterrupt:
        pass

    # Verify incremental checkpoint exists on disk BEFORE _finalize_run ran, and remove result.json to test fallback
    assert (crash_dir / ".solver_state.json").exists()
    assert (crash_dir / "state.json").exists()
    assert (crash_dir / "proc").exists()
    if (crash_dir / "result.json").exists():
        (crash_dir / "result.json").unlink()

    resumed_res = solver_c.resume(
        crash_dir,
        verifier=CallableVerifier(verifier_fn),
    )
    assert resumed_res.status == "verified"
    assert resumed_res.solution == "RECOVERED_AFTER_CRASH"


def test_context_length_exceeded_auto_compacts_and_recovers(tmp_path: Path) -> None:
    from ares.ext.llm.base import ContextLengthExceededError, LLMUsage
    from ares.ext.memory import NoteHit
    from ares.ext.solver.protocol import run_replan_step, run_worker_tool_loop
    from ares.types import DepOutcome, GraphView

    class _OverflowMockLLM:
        def __init__(self, limit_chars: int, payload: dict[str, Any]) -> None:
            self.limit_chars = limit_chars
            self.payload = payload
            self.seen_lens: list[int] = []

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
            total = sum(len(m.content) for m in messages)
            self.seen_lens.append(total)
            if total > self.limit_chars:
                raise ContextLengthExceededError("Prompt exceeds model context length")
            return LLMResponse(
                text=json.dumps(self.payload),
                usage=LLMUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

    long_note = NoteHit(
        note=Note(
            note_id="n1",
            title="Long background note",
            summary="DATA_" + ("X" * 5000),
            task_id="prev_1",
        ),
        score=1.0,
    )
    notes = JsonlNoteIndex(tmp_path / "notes.jsonl")
    notes.put(long_note.note)

    worker_llm = _OverflowMockLLM(2200, {"action": "propose", "candidate": "COMPACT_WIN"})
    act, _, _ = run_worker_tool_loop(
        worker_llm,
        spec=ProblemSpec(goal="Compact worker overflow", constraints=["C_" + ("Y" * 3500)]),
        task_id="w_ovf",
        instructions="Handle long input",
        deps_summary={"huge": "Z" * 4000},
        note_index=notes,
        max_prompt_chars=None,
    )
    assert act.action == "propose"
    assert act.candidate == "COMPACT_WIN"
    assert len(worker_llm.seen_lens) >= 2 and worker_llm.seen_lens[0] > 2200 and worker_llm.seen_lens[-1] <= 2200

    replan_llm = _OverflowMockLLM(2200, {"action": "propose", "candidate": "REPLAN_COMPACT_WIN"})
    dec, _ = run_replan_step(
        replan_llm,
        spec=ProblemSpec(goal="Compact replan overflow", constraints=["C_" + ("W" * 3500)]),
        graph_view=GraphView(),
        dep_outcomes={"d1": DepOutcome(task_id="d1", status="done", output={"blob": "Q" * 5000})},
        note_hits=[long_note],
        max_prompt_chars=None,
        proc_interface="off",
    )
    assert dec.action == "propose"
    assert dec.candidate == "REPLAN_COMPACT_WIN"
    assert len(replan_llm.seen_lens) >= 2 and replan_llm.seen_lens[0] > 2200 and replan_llm.seen_lens[-1] <= 2200


def test_worker_repeat_tool_call_nudge_and_compact_dep_outcomes(tmp_path: Path) -> None:
    from ares.ext.solver.protocol import run_replan_step, run_worker_tool_loop
    from ares.ext.tools.base import ToolResult
    from ares.types import DepOutcome, GraphView

    class _EchoTool:
        name = "inspect_x"
        description = "Inspect X"
        parameters_schema: dict[str, Any] = {"type": "object", "properties": {"id": {"type": "string"}}}

        def execute(self, args: dict[str, Any], ctx: Any) -> ToolResult:
            _ = ctx
            return ToolResult(ok=True, output={"id": args.get("id"), "ok": True})

    seen_worker_prompts: list[str] = []

    def repeat_worker(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = sys_p
        seen_worker_prompts.append(msgs[-1]["content"])
        if idx < 2:
            return {"action": "tool_call", "tool_call": {"name": "inspect_x", "args": {"id": "SAME"}}}
        return {"action": "propose", "candidate": "DONE_AFTER_NUDGE"}

    act, trace, _ = run_worker_tool_loop(
        _RecordingMockLLM(repeat_worker),
        spec=ProblemSpec(goal="Avoid duplicate same-worker calls"),
        task_id="w_rep",
        instructions="Inspect",
        tools=[_EchoTool()],
        max_tool_steps=4,
        run_dir=tmp_path,
    )
    assert act.action == "propose" and act.candidate == "DONE_AFTER_NUDGE"
    assert len(trace) == 2
    assert "repeat_warning" not in trace[0]
    assert "Duplicate of step 1" in str(trace[1].get("repeat_warning"))
    assert "ALREADY called inspect_x" in seen_worker_prompts[2]

    # DepOutcomes should compact verbose tool_evidence when ProcStore is enabled
    seen_replan_prompts: list[str] = []

    def check_compact_replan(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        seen_replan_prompts.append(msgs[-1]["content"])
        return {"action": "stop", "summary": "Checked compact DepOutcomes"}

    huge_dep = DepOutcome(
        task_id="w1",
        status="done",
        output={
            "verified": False,
            "tool_evidence": [{"tool": "inspect_x", "output": "Z" * 3000} for _ in range(4)],
        },
    )
    run_replan_step(
        _RecordingMockLLM(check_compact_replan),
        spec=ProblemSpec(goal="Compact DepOutcomes"),
        graph_view=GraphView(),
        dep_outcomes={"w1": huge_dep},
        max_prompt_chars=None,
        proc_interface="guided",
    )
    assert "in ProcStore; inspect via proc_read/proc_ask" in seen_replan_prompts[0]
    assert "ZZZZZZZZ" not in seen_replan_prompts[0]


def test_replan_and_worker_action_schema_coercion_and_rejection() -> None:
    import pytest
    from pydantic import ValidationError

    from ares.ext.solver.proc_tools import ProcReadTool
    from ares.ext.solver.protocol import ReplanDecision, WorkerAction, run_replan_step
    from ares.ext.tools.base import ToolContext
    from ares.store import ArtifactStore, ProcStore
    from ares.types import GraphView

    # 1. Bare PlannedTask emitted without action/tasks wraps into spawn_wave instead of defaulting to stop
    bare_task = ReplanDecision.model_validate(
        {
            "id": "w_t4",
            "title": "Validate pair",
            "instructions": "Run tool",
            "kind": "work",
            "depends_on": [],
        }
    )
    assert bare_task.action == "spawn_wave"
    assert len(bare_task.tasks) == 1 and bare_task.tasks[0].id == "w_t4"

    # 2. Missing action with clear action fields infers the right action
    assert ReplanDecision.model_validate({"tasks": [{"id": "t1", "title": "T1", "instructions": "Do"}]}).action == "spawn_wave"
    assert ReplanDecision.model_validate({"candidate": "X"}).action == "propose"
    assert ReplanDecision.model_validate({"prune_task_ids": ["t2"]}).action == "steer"
    assert ReplanDecision.model_validate({"tool_call": {"name": "proc_search", "args": {"query": "q"}}}).action == "tool_call"
    assert ReplanDecision.model_validate({"summary": "Replan"}).action == "stop"

    wa_tool = WorkerAction.model_validate({"tool_name": "inspect_x", "tool_args": {"id": "1"}})
    assert wa_tool.action == "tool_call" and wa_tool.tool_call is not None and wa_tool.tool_call.name == "inspect_x"
    assert WorkerAction.model_validate({"message": {"summary": "stuck"}}).action == "escalate"
    assert WorkerAction.model_validate({"candidate": "CAND"}).action == "propose"

    # 3. Unrecognized keys without action must fail validation and trigger repair loop
    with pytest.raises(ValidationError):
        ReplanDecision.model_validate({"foo": "bar"})
    with pytest.raises(ValidationError):
        WorkerAction.model_validate({"foo": "bar"})

    replan_calls: list[list[dict[str, str]]] = []

    def repair_replan_llm(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = sys_p
        replan_calls.append(msgs)
        if idx == 0:
            return {"unexpected_field": 123}
        return {"action": "propose", "candidate": "REPAIRED_CANDIDATE"}

    dec, _ = run_replan_step(
        _RecordingMockLLM(repair_replan_llm),
        spec=ProblemSpec(goal="Trigger repair on invalid ReplanDecision"),
        graph_view=GraphView(),
        dep_outcomes={},
    )
    assert len(replan_calls) == 2
    assert dec.action == "propose" and dec.candidate == "REPAIRED_CANDIDATE"

    # 4. ProcReadTool lists available files when file_name is missing
    ps = ProcStore(None)
    ps.record_meta("t1", state="work", status="done")
    ps.write_text("t1", "prompt_a1.md", "hi")
    ps.write_text("t1", "a1_step_01_tool.json", "{}")
    prt = ProcReadTool(ps)
    res_miss = prt.execute(
        {"task_id": "t1", "section": "file", "file_name": "tool_output.json"},
        ToolContext(store=ArtifactStore(), task_id="repl"),
    )
    assert res_miss.ok is False
    assert "prompt_a1.md" in (res_miss.error or "")
    assert "a1_step_01_tool.json" in (res_miss.error or "")



