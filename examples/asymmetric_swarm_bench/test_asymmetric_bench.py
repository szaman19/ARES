"""Offline unit tests verifying all 12 trap tasks, verifiers, tools, and boundary hygiene."""

from __future__ import annotations

import pytest

from ares.ext.solver import VerifyContext, validate
from ares.store import ArtifactStore
from examples.asymmetric_swarm_bench.llm_client import extract_json_object
from examples.asymmetric_swarm_bench.tasks import ALL_TASK_IDS, build_task_bundle


@pytest.mark.parametrize("task_id", ALL_TASK_IDS)
def test_all_12_tasks_validate_accept_gold_and_reject_decoy(task_id: str) -> None:
    bundle = build_task_bundle(task_id)
    try:
        report = validate(bundle.spec, bundle.verifier, bundle.tools)
        assert report.ok, f"Spec validation failed for {task_id}: {report.issues}"

        ctx = VerifyContext(store=ArtifactStore(), run_dir=None, problem=bundle.spec)
        vr_gold = bundle.verifier.verify(bundle.gold_candidate, ctx)
        assert vr_gold.passed, f"Gold candidate failed for {task_id}: {vr_gold.diagnostics}"

        vr_decoy = bundle.verifier.verify(bundle.decoy_candidate, ctx)
        assert not vr_decoy.passed, f"Decoy trap candidate unexpectedly passed for {task_id}!"
    finally:
        bundle.cleanup()


def test_extract_json_object_handles_qwen3_think_blocks() -> None:
    raw = "<think>\nLet me analyze slot 30 and slot 72...\n</think>\n```json\n{\"action\": \"propose\", \"candidate\": 42}\n```"
    cleaned, reasoning = extract_json_object(raw)
    assert cleaned == "{\"action\": \"propose\", \"candidate\": 42}"
    assert reasoning is not None and "slot 30" in reasoning

    # Regression test: two back-to-back JSON objects emitted by a 4B worker must return the FIRST balanced object!
    double_raw = "{\"action\": \"tool_call\", \"tool_call\": {\"name\": \"x\", \"args\": {}}}\n{\"action\": \"propose\", \"candidate\": 1}"
    c2, _ = extract_json_object(double_raw)
    assert c2 == "{\"action\": \"tool_call\", \"tool_call\": {\"name\": \"x\", \"args\": {}}}"
