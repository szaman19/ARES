"""Unit, security, and O(1) spill tests for ARES L2 built-in tools."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ares.ext.memory import JsonlNoteIndex, Note
from ares.ext.solver import CallableVerifier, ProblemSpec, VerificationResult, validate
from ares.ext.tools import (
    FunctionTool,
    ListDirTool,
    PythonExecTool,
    ReadArtifactTool,
    ReadFileTool,
    SearchNotesTool,
    SearchTextTool,
    Tool,
    ToolContext,
)
from ares.store import ArtifactStore


def test_filesystem_tools_block_traversal_symlink_escape_and_binary(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")

    inside = allowed / "notes.txt"
    inside.write_text("line1 alpha\nline2 beta\nline3 gamma\n", encoding="utf-8")

    binary_file = allowed / "blob.bin"
    binary_file.write_bytes(b"\x00\x01\x02\xff\xfe")

    symlink_escape = allowed / "link_to_secret.txt"
    symlink_escape.symlink_to(outside)

    store = ArtifactStore(tmp_path / "artifacts")
    ctx = ToolContext(store=store, task_id="t1", run_dir=tmp_path)

    read_tool = ReadFileTool([allowed], max_inline_bytes=4096)
    list_tool = ListDirTool([allowed])
    search_tool = SearchTextTool([allowed])

    r_ok = read_tool.execute({"path": "notes.txt", "start_line": 2, "max_lines": 1}, ctx)
    assert r_ok.ok is True
    assert r_ok.output["content"] == "line2 beta"

    l_ok = list_tool.execute({"path": "."}, ctx)
    assert l_ok.ok is True
    names = [e["name"] for e in l_ok.output["entries"]]
    assert "notes.txt" in names

    s_ok = search_tool.execute({"pattern": "beta"}, ctx)
    assert s_ok.ok is True
    assert s_ok.output["count"] == 1
    assert s_ok.output["matches"][0]["line"] == 2

    for bad_path in ("../secret.txt", str(outside), "link_to_secret.txt"):
        assert read_tool.execute({"path": bad_path}, ctx).ok is False
        assert search_tool.execute({"pattern": "TOP_SECRET", "path": bad_path}, ctx).ok is False
    assert list_tool.execute({"path": str(tmp_path)}, ctx).ok is False

    r_bin = read_tool.execute({"path": "blob.bin"}, ctx)
    assert r_bin.ok is False
    assert "binary" in (r_bin.error or "").lower()


def test_read_file_spills_large_output_and_read_artifact_roundtrips(tmp_path: Path) -> None:
    allowed = tmp_path / "data"
    allowed.mkdir()
    big_file = allowed / "big.txt"
    big_content = ("0123456789ABCDEF" * 400) + "\nNEEDLE_END\n"
    big_file.write_text(big_content, encoding="utf-8")

    store = ArtifactStore(tmp_path / "artifacts")
    ctx = ToolContext(store=store, task_id="t_spill", run_dir=tmp_path)

    read_tool = ReadFileTool([allowed], max_inline_bytes=256)
    art_tool = ReadArtifactTool(max_inline_bytes=512)

    res = read_tool.execute({"path": "big.txt", "start_line": 1, "max_lines": 50}, ctx)
    assert res.ok is True
    assert ArtifactStore.is_artifact_handle(res.output)
    assert len(res.artifacts) == 1
    ref_id = res.artifacts[0].ref_id

    list_res = art_tool.execute({"list_refs": True}, ctx)
    assert list_res.ok is True
    assert any(a["ref_id"] == ref_id for a in list_res.output["artifacts"])

    slice_res = art_tool.execute({"ref_id": ref_id, "offset": 0, "limit": 120}, ctx)
    assert slice_res.ok is True
    assert "0123456789ABCDEF" in slice_res.output["content"]
    assert slice_res.output["has_more"] is True

    missing_res = art_tool.execute({"ref_id": "art_missing"}, ctx)
    assert missing_res.ok is False


def test_python_exec_tool_isolation_timeout_and_spill(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("ARES_TEST_SECRET_KEY", "should_not_leak")
    store = ArtifactStore(tmp_path / "artifacts")
    ctx = ToolContext(store=store, task_id="t_py", run_dir=tmp_path)

    py_tool = PythonExecTool(timeout_s=0.3, allowed_read_roots=[tmp_path], max_inline_bytes=300)

    ok_res = py_tool.execute(
        {
            "code": (
                "import os\n"
                "assert 'ARES_TEST_SECRET_KEY' not in os.environ\n"
                "assert 'ARES_DATA_ROOTS' in os.environ\n"
                "print(sum(range(101)))\n"
            )
        },
        ctx,
    )
    assert ok_res.ok is True
    assert ok_res.output["stdout"].strip() == "5050"

    err_res = py_tool.execute({"code": "import sys; print('oops', file=sys.stderr); sys.exit(3)"}, ctx)
    assert err_res.ok is False
    assert err_res.output["returncode"] == 3
    assert "oops" in err_res.output["stderr"]

    to_res = py_tool.execute({"code": "import time; time.sleep(2.0)"}, ctx)
    assert to_res.ok is False
    assert "timed out" in (to_res.error or "").lower()

    big_res = py_tool.execute({"code": "print('X' * 2000)"}, ctx)
    assert big_res.ok is True
    assert len(big_res.artifacts) == 1
    assert len(store.get_text(big_res.artifacts[0].ref_id)) >= 2000


def test_function_tool_search_notes_and_validate_conformance(tmp_path: Path) -> None:
    notes = JsonlNoteIndex(tmp_path / "notes.jsonl")
    notes.put(
        Note(
            note_id="n1",
            title="APOA1 promoter",
            summary="Hepatic motif active in liver",
            tags=["liver", "apoa1"],
            artifact_refs=["art_abc"],
        )
    )

    store = ArtifactStore(tmp_path / "artifacts")
    ctx = ToolContext(store=store, task_id="t_fn", run_dir=tmp_path)

    fn_tool = FunctionTool(
        name="add_nums",
        description="Add two integers",
        parameters_schema={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
        fn=lambda args, _ctx: args["a"] + args["b"],
    )
    notes_tool = SearchNotesTool(notes)
    all_tools: list[Tool] = [
        fn_tool,
        notes_tool,
        ReadArtifactTool(),
        ReadFileTool([tmp_path]),
        ListDirTool([tmp_path]),
        SearchTextTool([tmp_path]),
        PythonExecTool(),
    ]

    assert fn_tool.execute({"a": 4, "b": 5}, ctx).output == 9
    n_res = notes_tool.execute({"query": "liver", "tags": ["apoa1"]}, ctx)
    assert n_res.ok is True
    assert n_res.output[0]["note_id"] == "n1"

    spec = ProblemSpec(goal="Check tool schemas")
    verifier = CallableVerifier(lambda c, _ctx: VerificationResult(passed=True))
    report = validate(spec, verifier, tools=all_tools)
    assert report.ok is True
