"""Milestone 1 contract tests for L2 Solver, Verifiers, NoteIndex, Tool, Schemas, and CLI."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from ares.ext.llm.base import LLMClient, LLMMessage, LLMResponse, LLMUsage
from ares.ext.memory import JsonlNoteIndex, Note, NoteIndex
from ares.ext.solver import (
    CONTRACT_MODELS,
    CallableVerifier,
    CancelToken,
    CommandVerifier,
    DataSource,
    ProblemSpec,
    SolveResult,
    Solver,
    SolverConfig,
    SolverEvent,
    SpecValidationError,
    ValidationReport,
    VerificationResult,
    VerifyContext,
    export_contract_schemas,
    get_contract_schemas,
    validate,
)
from ares.ext.tools import Tool, ToolContext, ToolResult
from ares.store import ArtifactStore
from ares.types import RunBudget


class _ScriptedLLM:
    """Deterministic mock LLMClient recording all calls and returning scripted responses."""

    def __init__(self, responses: Sequence[dict[str, Any] | str], tokens_per_call: int = 10) -> None:
        self._responses = list(responses)
        self._tokens_per_call = tokens_per_call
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
        idx = len(self.calls)
        self.calls.append(
            {
                "messages": [m.model_dump() for m in messages],
                "system": system,
                "response_model": response_model,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        raw = self._responses[idx] if idx < len(self._responses) else self._responses[-1]
        text = json.dumps(raw) if isinstance(raw, dict) else str(raw)
        prompt_t = self._tokens_per_call // 2
        comp_t = self._tokens_per_call - prompt_t
        return LLMResponse(
            text=text,
            usage=LLMUsage(
                prompt_tokens=prompt_t,
                completion_tokens=comp_t,
                total_tokens=self._tokens_per_call,
            ),
        )


class _DummyTool:
    def __init__(
        self,
        name: str = "echo",
        parameters_schema: Any = None,
    ) -> None:
        self.name = name
        self.description = "Echo input"
        self.parameters_schema = (
            {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            }
            if parameters_schema is None
            else parameters_schema
        )

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult(ok=True, output={"task_id": ctx.task_id, "echo": args.get("text")})


def test_golden_json_schema_snapshots_match_frozen_contract(tmp_path: Path) -> None:
    golden_dir = Path(__file__).resolve().parent / "golden_schemas"
    live_schemas = get_contract_schemas()
    assert set(live_schemas.keys()) == set(CONTRACT_MODELS.keys())

    exported = export_contract_schemas(tmp_path / "schemas")
    assert set(exported.keys()) == set(CONTRACT_MODELS.keys())

    for name, model_cls in CONTRACT_MODELS.items():
        golden_file = golden_dir / f"{name}.schema.json"
        assert golden_file.exists(), f"Missing golden schema: {golden_file}"
        golden_data = json.loads(golden_file.read_text(encoding="utf-8"))
        assert model_cls.model_json_schema() == golden_data
        assert exported[name].read_text(encoding="utf-8") == golden_file.read_text(encoding="utf-8")


def test_jsonl_note_index_search_rollup_and_reload(tmp_path: Path) -> None:
    notes_path = tmp_path / "notes.jsonl"
    idx = JsonlNoteIndex(notes_path)
    assert isinstance(idx, NoteIndex)

    n1 = idx.put(
        Note(
            note_id="n1",
            title="Erythroid motif scan",
            summary="GATA1 binding at dist=0 increases expression",
            tags=["motif", "gata1"],
            task_id="work_1",
            artifact_refs=["art_111"],
        )
    )
    n2 = idx.put(
        Note(
            note_id="n2",
            title="KLF1 enhancer hit",
            summary="KLF1 motif cooperates with GATA1",
            tags=["motif", "klf1"],
            task_id="work_2",
            artifact_refs=["art_222"],
        )
    )
    idx.put(
        Note(
            note_id="n3",
            title="Unrelated liver note",
            summary="APOA1 promoter sequence",
            tags=["liver"],
            task_id="work_3",
        )
    )

    hits = idx.search("GATA1 motif", tags=["motif"], limit=5)
    assert [h.note.note_id for h in hits] == ["n1", "n2"]
    assert all(h.score > 0 for h in hits)

    summary = idx.rollup(
        [n1.note_id, n2.note_id],
        Note(
            note_id="sum_1",
            title="Wave 1 erythroid rollup",
            summary="Combined GATA1 and KLF1 findings",
            tags=["rollup", "motif"],
            artifact_refs=["art_111", "art_222"],
        ),
    )
    assert summary.note_id == "sum_1"

    reloaded = JsonlNoteIndex(notes_path)
    assert reloaded.count() == 4
    assert reloaded.get("n1").parent_note_id == "sum_1"
    assert reloaded.get("n2").parent_note_id == "sum_1"
    assert reloaded.get("n3").parent_note_id is None


def test_tool_protocol_and_context(tmp_path: Path) -> None:
    tool = _DummyTool()
    assert isinstance(tool, Tool)
    store = ArtifactStore(tmp_path / "artifacts")
    ctx = ToolContext(store=store, task_id="t1", run_dir=tmp_path)
    res = tool.execute({"text": "hello"}, ctx)
    assert res.ok is True
    assert res.output == {"task_id": "t1", "echo": "hello"}


def test_validate_catches_bad_specs_tools_and_verifiers(tmp_path: Path) -> None:
    valid_file = tmp_path / "data.txt"
    valid_file.write_text("ok", encoding="utf-8")
    valid_dir = tmp_path / "subdir"
    valid_dir.mkdir()

    ok_verifier = CallableVerifier(lambda c, ctx: VerificationResult(passed=True))

    r_schema = validate({"constraints": "not-a-list"}, ok_verifier)  # type: ignore[arg-type]
    assert not r_schema.ok
    assert any(i.code == "invalid_schema" for i in r_schema.issues)

    r_goal = validate(ProblemSpec(goal="   "), ok_verifier)
    assert not r_goal.ok
    assert any(i.code == "empty_goal" and i.path == "goal" for i in r_goal.issues)

    bad_sources_spec = ProblemSpec(
        goal="Inspect data",
        data_sources=[
            DataSource(name="missing_f", kind="file", uri=str(tmp_path / "nope.txt")),
            DataSource(name="missing_d", kind="dir", uri=str(tmp_path / "nope_dir")),
            DataSource(name="bad_k", kind="weird_kind", uri="foo"),
            DataSource(name="ok_f", kind="file", uri=str(valid_file)),
            DataSource(name="ok_d", kind="dir", uri=str(valid_dir)),
        ],
    )
    r_ds = validate(bad_sources_spec, ok_verifier)
    assert not r_ds.ok
    codes_by_path = {i.path: i.code for i in r_ds.issues}
    assert codes_by_path["data_sources[0].uri"] == "missing_data_source"
    assert codes_by_path["data_sources[1].uri"] == "missing_data_source"
    assert codes_by_path["data_sources[2].kind"] == "invalid_data_source_kind"

    valid_spec = ProblemSpec(goal="Check tools")
    dup_a = _DummyTool(name="dup")
    dup_b = _DummyTool(name="dup", parameters_schema={"type": "array"})
    r_tools = validate(valid_spec, ok_verifier, tools=[dup_a, dup_b])
    assert not r_tools.ok
    tool_codes = {i.code for i in r_tools.issues}
    assert "duplicate_tool_name" in tool_codes
    assert "invalid_tool_schema" in tool_codes

    r_missing_bin = validate(valid_spec, CommandVerifier(["/no/such/binary/ares_xyz"]))
    assert not r_missing_bin.ok
    assert any(i.code == "verifier_not_found" for i in r_missing_bin.issues)

    non_exec = tmp_path / "not_exec.sh"
    non_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(non_exec, stat.S_IRUSR | stat.S_IWUSR)
    r_non_exec = validate(valid_spec, CommandVerifier([str(non_exec)]))
    assert not r_non_exec.ok
    assert any(i.code == "verifier_not_executable" for i in r_non_exec.issues)

    r_missing_script = validate(valid_spec, CommandVerifier([sys.executable, str(tmp_path / "missing.py")]))
    assert not r_missing_script.ok
    assert any(i.code == "verifier_script_not_found" for i in r_missing_script.issues)

    def _broken_fn(c: Any, ctx: VerifyContext) -> Any:
        return "not-a-verification-result"

    r_smoke_call = validate(
        valid_spec,
        CallableVerifier(_broken_fn, smoke_candidate="probe"),
    )
    assert not r_smoke_call.ok
    assert any(i.code == "verifier_smoke_failed" for i in r_smoke_call.issues)

    bad_json_script = tmp_path / "bad_json_verifier.py"
    bad_json_script.write_text("print('not json')\n", encoding="utf-8")
    r_smoke_cmd = validate(
        valid_spec,
        CommandVerifier(
            [sys.executable, str(bad_json_script)],
            result_mode="json",
            smoke_candidate={"x": 1},
        ),
    )
    assert not r_smoke_cmd.ok
    assert any(i.code == "verifier_smoke_failed" for i in r_smoke_cmd.issues)


def test_solver_fail_fast_runs_zero_llm_calls_and_creates_no_run_dir(tmp_path: Path) -> None:
    llm = _ScriptedLLM([{"action": "propose", "candidate": "x"}])
    solver = Solver(planner_llm=llm)
    bad_spec = ProblemSpec(
        goal="Solve with missing file",
        data_sources=[DataSource(name="missing", kind="file", uri=str(tmp_path / "absent.csv"))],
    )
    run_dir = tmp_path / "should_not_exist"
    verifier = CallableVerifier(lambda c, ctx: VerificationResult(passed=True))

    with pytest.raises(SpecValidationError) as exc_info:
        solver.solve(bad_spec, verifier, run_dir=run_dir)

    assert not exc_info.value.report.ok
    assert any(i.code == "missing_data_source" for i in exc_info.value.report.issues)
    assert len(llm.calls) == 0
    assert not run_dir.exists()


def test_command_verifier_modes_timeout_and_artifact_handoff(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    problem = ProblemSpec(goal="Verify subprocess modes")
    ctx = VerifyContext(store=store, run_dir=tmp_path, problem=problem)

    exit_script = tmp_path / "exit_check.py"
    exit_script.write_text(
        "import json, sys\n"
        "data = json.load(sys.stdin)\n"
        "print('checked')\n"
        "sys.exit(0 if data == {'answer': 42} else 2)\n",
        encoding="utf-8",
    )
    cv_exit = CommandVerifier([sys.executable, str(exit_script)], result_mode="exit_code")
    assert validate(problem, cv_exit).ok
    assert cv_exit.verify({"answer": 42}, ctx).passed is True
    fail_res = cv_exit.verify({"answer": 0}, ctx)
    assert fail_res.passed is False
    assert "checked" in str(fail_res.diagnostics)

    json_script = tmp_path / "json_check.py"
    json_script.write_text(
        "import json, sys\n"
        "data = json.load(sys.stdin)\n"
        "ok = data.get('x', 0) > 5\n"
        "print(json.dumps({'passed': ok, 'score': 0.85 if ok else 0.25, 'diagnostics': {'x': data.get('x')}}))\n",
        encoding="utf-8",
    )
    cv_json = CommandVerifier([sys.executable, str(json_script)], result_mode="json")
    res_json = cv_json.verify({"x": 10}, ctx)
    assert res_json.passed is True
    assert res_json.score == 0.85
    assert res_json.diagnostics == {"x": 10}

    sleep_script = tmp_path / "slow_check.py"
    sleep_script.write_text("import time; time.sleep(2.0)\n", encoding="utf-8")
    cv_timeout = CommandVerifier([sys.executable, str(sleep_script)], timeout_s=0.15)
    res_to = cv_timeout.verify({"a": 1}, ctx)
    assert res_to.passed is False
    assert "timed out" in str(res_to.diagnostics).lower()

    large_script = tmp_path / "large_check.py"
    large_script.write_text(
        "import json, os, sys\n"
        "stdin_obj = json.load(sys.stdin)\n"
        "assert '__ares_ref__' in stdin_obj\n"
        "ref_id = os.environ['ARES_CANDIDATE_REF_ID']\n"
        "cand_path = os.environ['ARES_CANDIDATE_PATH']\n"
        "with open(cand_path, 'r', encoding='utf-8') as f:\n"
        "    full = json.load(f)\n"
        "ok = len(full['blob']) == 8000\n"
        "print(json.dumps({'passed': ok, 'score': 1.0, 'diagnostics': ref_id}))\n",
        encoding="utf-8",
    )
    cv_large = CommandVerifier(
        [sys.executable, str(large_script)],
        result_mode="exit_code_or_json",
        max_inline_bytes=256,
    )
    big_candidate = {"blob": "z" * 8000}
    res_large = cv_large.verify(big_candidate, ctx)
    assert res_large.passed is True
    assert str(res_large.diagnostics).startswith("art_")

    noisy_script = tmp_path / "noisy_check.py"
    noisy_script.write_text(
        "print('D' * 5000)\nimport sys; sys.exit(1)\n",
        encoding="utf-8",
    )
    cv_noisy = CommandVerifier(
        [sys.executable, str(noisy_script)],
        result_mode="exit_code",
        max_diagnostics_bytes=200,
    )
    res_noisy = cv_noisy.verify({"a": 1}, ctx)
    assert res_noisy.passed is False
    assert len(str(res_noisy.diagnostics).encode("utf-8")) <= 220
    assert len(res_noisy.artifacts) == 1
    assert len(store.get_text(res_noisy.artifacts[0].ref_id)) >= 5000


def test_stub_solver_all_five_statuses_and_l3_bundle_reconstruction(tmp_path: Path) -> None:
    spec = ProblemSpec(goal="Find verified payload")
    assert isinstance(_ScriptedLLM([]), LLMClient)

    def _verifier_fn(cand: Any, ctx: VerifyContext) -> VerificationResult:
        if isinstance(cand, dict) and cand.get("token") == "GOOD":
            return VerificationResult(passed=True, score=1.0, diagnostics="exact match")
        if hasattr(cand, "ref_id"):
            loaded = ctx.store.get_json(cand.ref_id)
            if isinstance(loaded, dict) and loaded.get("token") == "GOOD":
                return VerificationResult(passed=True, score=1.0, diagnostics="spilled match")
        return VerificationResult(passed=False, score=0.4, diagnostics="near miss")

    verifier = CallableVerifier(_verifier_fn)

    verified_dir = tmp_path / "run_verified"
    large_good = {"token": "GOOD", "payload": "A" * 500}
    llm_ok = _ScriptedLLM(
        [
            {"summary": "Plan 1"},
            {
                "action": "propose",
                "candidate": large_good,
                "note": {
                    "note_id": "note_good",
                    "title": "Found candidate",
                    "summary": "Large candidate prepared",
                    "tags": ["candidate"],
                },
            },
        ],
        tokens_per_call=20,
    )
    events_seen: list[SolverEvent] = []
    solver_ok = Solver(
        planner_llm=llm_ok,
        config=SolverConfig(budget=RunBudget(max_inline_bytes=128)),
    )
    res_ok = solver_ok.solve(spec, verifier, run_dir=verified_dir, on_event=events_seen.append)
    assert res_ok.status == "verified"
    assert ArtifactStore.is_artifact_handle(res_ok.solution)
    assert res_ok.verification is not None and res_ok.verification.passed is True
    assert set(res_ok.usage_by_role.keys()) == {"planner", "worker"}
    assert res_ok.usage.total_tokens == 40
    assert res_ok.stats.notes_written == 1
    assert [e.seq for e in events_seen] == list(range(1, len(events_seen) + 1))

    l3_consumer = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from ares.store import ArtifactStore\n"
        "assert 'ares.ext.solver' not in sys.modules\n"
        "rd = Path(sys.argv[1])\n"
        "result = json.loads((rd / 'result.json').read_text())\n"
        "graph = json.loads((rd / 'graph.json').read_text())\n"
        "events = [json.loads(l) for l in (rd / 'solver_events.jsonl').read_text().splitlines() if l.strip()]\n"
        "notes = [json.loads(l) for l in (rd / 'notes.jsonl').read_text().splitlines() if l.strip()]\n"
        "assert 'ares.ext.solver' not in sys.modules\n"
        "assert result['schema_version'] == '1.0' and result['status'] == 'verified'\n"
        "assert graph['schema_version'] == '1.0' and len(graph['nodes']) >= 3\n"
        "assert [e['seq'] for e in events] == list(range(1, len(events) + 1))\n"
        "assert events[-1]['event_type'] == 'finished'\n"
        "assert len(notes) == 1 and notes[0]['note_id'] == 'note_good'\n"
        "store = ArtifactStore(rd / 'artifacts')\n"
        "ref_id = result['solution']['__ares_ref__']\n"
        "decoded = store.get_json(ref_id)\n"
        "assert decoded['token'] == 'GOOD' and len(decoded['payload']) == 500\n"
    )
    subprocess.run(
        [sys.executable, "-c", l3_consumer, str(verified_dir)],
        check=True,
        capture_output=True,
        text=True,
    )

    unver_dir = tmp_path / "run_unverified"
    llm_unver = _ScriptedLLM(
        [
            {"summary": "Plan"},
            {"action": "propose", "candidate": {"token": "CLOSE"}},
            {"summary": "Replan"},
            {"action": "propose", "candidate": {"token": "GOOD"}},
        ]
    )
    solver_unver = Solver(planner_llm=llm_unver)
    res_unver = solver_unver.solve(spec, verifier, run_dir=unver_dir)
    assert res_unver.status == "unverified"
    assert res_unver.solution is None
    assert res_unver.best_candidate == {"token": "CLOSE"}
    assert res_unver.best_verification is not None and res_unver.best_verification.score == 0.4

    res_resumed_ok = solver_unver.resume(unver_dir, guidance="Use GOOD token", verifier=verifier)
    assert res_resumed_ok.status == "verified"
    assert res_resumed_ok.solution == {"token": "GOOD"}
    assert res_resumed_ok.stats.replans >= 1

    susp_dir = tmp_path / "run_suspended"
    llm_susp = _ScriptedLLM(
        [
            {"summary": "Plan"},
            {
                "action": "ask_user",
                "request_id": "req_token",
                "prompt": "Provide token",
                "kind": "text",
            },
            {"action": "propose", "candidate": {"token": "GOOD"}},
        ]
    )
    solver_susp = Solver(planner_llm=llm_susp)
    res_susp = solver_susp.solve(spec, verifier, run_dir=susp_dir)
    assert res_susp.status == "suspended"
    assert res_susp.solution is None
    assert len(res_susp.pending_inputs) == 1
    assert res_susp.pending_inputs[0].request_id == "req_token"

    res_woken = solver_susp.resume(
        susp_dir,
        resume_inputs={"req_token": "GOOD"},
        verifier=verifier,
    )
    assert res_woken.status == "verified"
    assert res_woken.pending_inputs == []
    assert res_woken.solution == {"token": "GOOD"}

    llm_sync_io = _ScriptedLLM(
        [
            {"summary": "Plan"},
            {"action": "ask_user", "request_id": "req_sync", "prompt": "Need value"},
            {"action": "propose", "candidate": {"token": "GOOD"}},
        ]
    )
    res_sync_io = Solver(planner_llm=llm_sync_io).solve(
        spec,
        verifier,
        on_input_request=lambda req: "sync_answer",
    )
    assert res_sync_io.status == "verified"

    fail_dir = tmp_path / "run_failed"
    llm_fail = _ScriptedLLM(
        [
            {"summary": "Plan"},
            {"action": "fail", "error": "Unrecoverable parse error"},
        ]
    )
    res_fail = Solver(planner_llm=llm_fail).solve(spec, verifier, run_dir=fail_dir)
    assert res_fail.status == "failed"
    assert res_fail.solution is None
    assert "Unrecoverable" in res_fail.summary

    budget_dir = tmp_path / "run_budget"
    llm_budget = _ScriptedLLM(
        [
            {"summary": "Plan"},
            {"action": "propose", "candidate": {"token": "NEAR"}},
            {"summary": "Replan"},
            {"action": "propose", "candidate": {"token": "GOOD"}},
        ],
        tokens_per_call=30,
    )
    solver_budget = Solver(
        planner_llm=llm_budget,
        config=SolverConfig(budget=RunBudget(max_tokens=50)),
    )
    res_budget = solver_budget.solve(spec, verifier, run_dir=budget_dir)
    assert res_budget.status == "budget_exceeded"
    assert res_budget.solution is None
    assert res_budget.best_candidate == {"token": "NEAR"}

    res_extended = solver_budget.resume(
        budget_dir,
        guidance="Budget extended",
        budget=RunBudget(max_tokens=500),
        verifier=verifier,
    )
    assert res_extended.status == "verified"
    assert res_extended.solution == {"token": "GOOD"}


def test_cancel_token_triggers_budget_exceeded() -> None:
    token = CancelToken()
    token.cancel("user_aborted")
    assert token.is_cancelled is True
    assert token.reason == "user_aborted"

    solver = Solver(planner_llm=_ScriptedLLM([{"action": "propose", "candidate": "x"}]))
    res = solver.solve(
        ProblemSpec(goal="Cancel test"),
        CallableVerifier(lambda c, ctx: VerificationResult(passed=True)),
        cancel_token=token,
    )
    assert res.status == "budget_exceeded"
    assert res.summary == "user_aborted"


def test_cli_validate_solve_resume_schema_json(tmp_path: Path) -> None:
    verifier_script = tmp_path / "cli_verifier.py"
    verifier_script.write_text(
        "import json, sys\n"
        "data = json.load(sys.stdin)\n"
        "ok = data == 'PASS_TOKEN'\n"
        "print(json.dumps({'passed': ok, 'score': 1.0 if ok else 0.0, 'diagnostics': 'cli_checked'}))\n",
        encoding="utf-8",
    )
    verifier_cmd = f"{sys.executable} {verifier_script}"

    data_file = tmp_path / "input.txt"
    data_file.write_text("hello", encoding="utf-8")

    valid_problem = tmp_path / "problem.json"
    valid_problem.write_text(
        json.dumps(
            ProblemSpec(
                goal="CLI solve test",
                data_sources=[DataSource(name="input", kind="file", uri=str(data_file))],
            ).model_dump()
        ),
        encoding="utf-8",
    )

    invalid_problem = tmp_path / "bad_problem.json"
    invalid_problem.write_text(
        json.dumps(
            ProblemSpec(
                goal="Broken spec",
                data_sources=[DataSource(name="missing", kind="file", uri=str(tmp_path / "missing.txt"))],
            ).model_dump()
        ),
        encoding="utf-8",
    )

    proc_val_ok = subprocess.run(
        [sys.executable, "-m", "ares.ext.solver", "validate", str(valid_problem), "--verifier-cmd", verifier_cmd, "--json"],
        capture_output=True,
        text=True,
    )
    assert proc_val_ok.returncode == 0
    val_ok_report = ValidationReport.model_validate_json(proc_val_ok.stdout)
    assert val_ok_report.ok is True

    proc_val_bad = subprocess.run(
        [sys.executable, "-m", "ares.ext.solver", "validate", str(invalid_problem), "--verifier-cmd", verifier_cmd, "--json"],
        capture_output=True,
        text=True,
    )
    assert proc_val_bad.returncode == 2
    val_bad_report = ValidationReport.model_validate_json(proc_val_bad.stdout)
    assert val_bad_report.ok is False
    assert any(i.code == "missing_data_source" for i in val_bad_report.issues)

    bad_run_dir = tmp_path / "cli_bad_run"
    proc_solve_bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "ares.ext.solver",
            "solve",
            str(invalid_problem),
            "--verifier-cmd",
            verifier_cmd,
            "--run-dir",
            str(bad_run_dir),
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_solve_bad.returncode == 2
    assert not bad_run_dir.exists()

    run_dir = tmp_path / "cli_run"
    ask_stub = json.dumps({"action": "ask_user", "request_id": "q1", "prompt": "Enter token"})
    proc_solve_susp = subprocess.run(
        [
            sys.executable,
            "-m",
            "ares.ext.solver",
            "solve",
            str(valid_problem),
            "--verifier-cmd",
            verifier_cmd,
            "--run-dir",
            str(run_dir),
            "--stub-response",
            ask_stub,
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_solve_susp.returncode == 0
    susp_res = SolveResult.model_validate_json(proc_solve_susp.stdout)
    assert susp_res.status == "suspended"
    assert susp_res.pending_inputs[0].request_id == "q1"

    pass_stub = json.dumps({"action": "propose", "candidate": "PASS_TOKEN"})
    proc_resume = subprocess.run(
        [
            sys.executable,
            "-m",
            "ares.ext.solver",
            "resume",
            str(run_dir),
            "--provide",
            'q1="PASS_TOKEN"',
            "--stub-response",
            pass_stub,
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_resume.returncode == 0
    resumed_res = SolveResult.model_validate_json(proc_resume.stdout)
    assert resumed_res.status == "verified"
    assert resumed_res.solution == "PASS_TOKEN"

    proc_schema = subprocess.run(
        [sys.executable, "-m", "ares.ext.solver", "schema", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    schema_map = json.loads(proc_schema.stdout)
    assert set(schema_map.keys()) == set(CONTRACT_MODELS.keys())

    schema_out = tmp_path / "exported_schemas"
    proc_schema_dir = subprocess.run(
        [sys.executable, "-m", "ares.ext.solver", "schema", "--out-dir", str(schema_out)],
        capture_output=True,
        text=True,
        check=True,
    )
    written_map = json.loads(proc_schema_dir.stdout)
    assert len(written_map) == 6
    assert (schema_out / "SolveResult.schema.json").exists()
