"""Core ProcStore, TaskProcHandle, ProcShellTool, and unbounded RunBudget tests."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from ares import (
    Done,
    Fail,
    PruneBranch,
    RemoveDep,
    RunBudget,
    Spawn,
    StateMachine,
    Suspend,
    Task,
    TaskContext,
    TaskSpec,
)
from ares.ext.tools import ProcShellTool, ToolContext
from ares.store import ArtifactStore, ProcStore, _validate_proc_filename


@pytest.mark.parametrize("use_disk", [False, True])
def test_proc_store_parity_and_queries(tmp_path: Path, use_disk: bool) -> None:
    root = (tmp_path / "proc") if use_disk else None
    store = ProcStore(root)

    store.record_meta(
        "t1",
        state="execute_task",
        status="running",
        depth=1,
        depends_on=["plan_1"],
        attempt=1,
        input_preview={"goal": "alpha"},
        event="started",
    )
    store.write_text("t1", "prompt_a1.md", "System + User prompt with MARKER_XYZ")
    store.write_json("t1", "tool_big.json", {"rows": [1, 2, 3], "note": "secret_value_42"})
    store.append_log("t1", "llm_step", {"step": 1, "raw_text": "<think>reason</think>hello"}, attempt=1)
    store.append_log("t1", "retry_step", {"step": 2, "raw_text": "attempt two detail"}, attempt=2)
    store.record_outcome("t1", status="done", attempt=2, output_preview={"ok": True})

    store.record_meta("t2", state="verify", status="failed", depth=1, attempt=1, event="failed")
    store.record_outcome("t2", status="failed", attempt=1, error="Verifier mismatch")

    all_tasks = store.list_tasks(newest_first=True)
    assert [t["task_id"] for t in all_tasks] == ["t2", "t1"]
    assert [t["task_id"] for t in store.list_tasks(status="running")] == ["t1"]
    assert [t["task_id"] for t in store.list_tasks(state="verify")] == ["t2"]

    logs_a1 = store.read_log("t1", attempt=1)
    assert len(logs_a1) == 1 and logs_a1[0]["kind"] == "llm_step"
    logs_a2 = store.read_log("t1", attempt=2)
    assert len(logs_a2) == 1 and logs_a2[0]["kind"] == "retry_step"

    files = store.list_files("t1")
    assert [f["name"] for f in files] == ["prompt_a1.md", "tool_big.json"]

    sl = store.read_file_slice("t1", "tool_big.json", offset=0, limit=25)
    assert sl["truncated"] is True
    assert len(sl["text"]) == 25

    hits_secret = store.search_text("secret_value_42")
    assert len(hits_secret) >= 1 and hits_secret[0]["task_id"] == "t1"
    hits_err = store.search_text("Verifier mismatch", state="verify")
    assert len(hits_err) == 1 and hits_err[0]["task_id"] == "t2"

    if use_disk:
        reloaded = ProcStore(root, reset=False)
        assert reloaded.read_meta("t1") is not None
        assert reloaded.read_outcome("t2")["error"] == "Verifier mismatch"
        assert reloaded.search_text("attempt two detail")[0]["attempt"] == 2
        reloaded.append_log("t1", "post_reload", {"k": "v"}, attempt=3)
        assert reloaded.read_log("t1", attempt=3)[0]["seq"] == 3


def test_proc_store_path_safety_and_collisions(tmp_path: Path) -> None:
    store = ProcStore(tmp_path / "proc")
    tids = ["../escape", "a/b:c", "a/b", "a_b"]
    dirs: set[Path] = set()
    for tid in tids:
        store.record_meta(tid, state="work", status="pending")
        d = store.task_dir(tid)
        assert d is not None
        assert d.resolve().is_relative_to((tmp_path / "proc" / "tasks").resolve())
        dirs.add(d)
    assert len(dirs) == len(tids)

    for bad_name in ("", "../x", "dir/file", "dir\\file", ".hidden", "bad\x00name"):
        with pytest.raises(ValueError):
            _validate_proc_filename(bad_name)


def test_proc_store_thread_safety(tmp_path: Path) -> None:
    store = ProcStore(tmp_path / "proc")
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            tid = f"worker_{idx}"
            handle = store.handle(tid, attempt=1)
            store.record_meta(tid, state="work", status="running", attempt=1)
            for s in range(5):
                handle.append("step", {"i": s})
            handle.write_text("trace.txt", f"trace-{idx}")
            store.record_outcome(tid, status="done", attempt=1)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(store.list_tasks()) == 10
    assert len(store.read_log("worker_3")) == 5


def test_state_machine_auto_records_proc_and_unbounded_budget(tmp_path: Path) -> None:
    run_dir = tmp_path / "sm_run"
    sm = StateMachine()

    @sm.state("root")
    def root_fn(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Any:
        _ = (task, deps, ctx)
        return Spawn(
            tasks=[
                TaskSpec(id="retry_task", state="flaky"),
                TaskSpec(id="ask_gate", state="susp"),
                TaskSpec(id="race_parent", state="race"),
            ],
            then=TaskSpec(id="finish", state="finish_st"),
        )

    @sm.state("flaky", max_retries=1)
    def flaky_fn(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Any:
        _ = deps
        ctx.proc.append("flaky_check", {"attempt": task.attempts})
        if task.attempts == 1:
            return Fail(error="transient", retryable=True)
        return Done(output="recovered")

    @sm.state("susp")
    def susp_fn(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Any:
        _ = (deps, ctx)
        if task.resume_data is None:
            return Suspend(reason="need input", resume_key="k1")
        return Done(output=task.resume_data)

    @sm.state("race")
    def race_fn(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Any:
        _ = (task, deps, ctx)
        return Spawn(
            tasks=[
                TaskSpec(id="fast", state="fast_win"),
                TaskSpec(id="slow_drop", state="slow_chain"),
                TaskSpec(id="orphan_leaf", state="orphan_st", depends_on=["slow_drop"]),
            ],
            join="any",
        )

    @sm.state("fast_win")
    def fast_win_fn(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Any:
        _ = (task, deps, ctx)
        return Done(output="fast_ok")

    @sm.state("slow_chain")
    def slow_chain_fn(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Any:
        _ = (task, deps, ctx)
        return Spawn(tasks=[TaskSpec(id="slow_sub", state="orphan_st")], then=TaskSpec(id="slow_end", state="orphan_st"))

    @sm.state("orphan_st")
    def orphan_fn(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Any:
        _ = (task, deps, ctx)
        return Done(output="orphan_ok")

    @sm.state("finish_st")
    def finish_fn(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Any:
        _ = (task, deps)
        ctx.proc.write_text("summary.txt", "finished cleanly")
        return Done(output={"all_done": True})

    res1 = sm.run(
        TaskSpec(id="root_1", state="root"),
        run_dir=run_dir,
        max_concurrent=1,
        budget=RunBudget(max_tasks=None, max_depth=None, max_wall_clock_s=None),
    )
    assert res1.status == "suspended"

    proc_after_susp = ProcStore(run_dir / "proc", reset=False)
    assert proc_after_susp.read_meta("ask_gate")["status"] == "suspended"
    flaky_logs = proc_after_susp.read_log("retry_task")
    assert any(e["kind"] == "flaky_check" and e["attempt"] == 1 for e in flaky_logs)
    assert any(e["kind"] == "flaky_check" and e["attempt"] == 2 for e in flaky_logs)
    assert proc_after_susp.read_outcome("retry_task")["status"] == "done"

    res2 = sm.resume(run_dir, resume_inputs={"k1": "input_ok"}, max_concurrent=1)
    assert res2.status == "done"

    proc_final = ProcStore(run_dir / "proc", reset=False)
    assert proc_final.read_outcome("finish")["status"] == "done"
    assert proc_final.read_file_slice("finish", "summary.txt")["text"] == "finished cleanly"
    # Cancelled race siblings should also be recorded in ProcStore
    assert proc_final.read_outcome("slow_drop")["status"] == "cancelled"


def test_proc_shell_tool_sandbox_and_rejection(tmp_path: Path) -> None:
    proc_dir = tmp_path / "proc"
    store = ProcStore(proc_dir)
    store.record_meta("task_a", state="work", status="done")
    store.write_text("task_a", "notes.txt", "alpha\nNEEDLE_TOKEN\nomega\n")

    shell_tool = ProcShellTool(proc_dir)
    ctx = ToolContext(store=ArtifactStore(), task_id="repl", run_dir=tmp_path)

    res_ls = shell_tool.execute({"command": "ls tasks"}, ctx)
    assert res_ls.ok is True
    assert "task_a" in res_ls.output["stdout"]

    res_grep = shell_tool.execute({"command": "grep -rn NEEDLE_TOKEN tasks"}, ctx)
    assert res_grep.ok is True
    assert "NEEDLE_TOKEN" in res_grep.output["stdout"]

    for bad_cmd in (
        "rm -rf tasks",
        "ls | head",
        "cat tasks/task_a/meta.json; echo pwn",
        "cat ../secret",
        "find . -delete",
        "sed -i s/a/b/ tasks/task_a/meta.json",
        "cat /etc/passwd",
    ):
        bad_res = shell_tool.execute({"command": bad_cmd}, ctx)
        assert bad_res.ok is False, f"Expected rejection for {bad_cmd!r}"
