"""Offline end-to-end tests for Regime A (examples/alphagenome_reg_design)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from ares import ArtifactStore, CheckpointStore, RunBudget, TaskSpec
from ares.ext.llm import OpenAICompatClient
from examples.alphagenome_reg_design import (
    DEFAULT_MOTIFS,
    LOCUS_TASKS,
    DiskCacheOracle,
    MockBiophysicalOracle,
    apply_macro_action,
    build_machine,
    count_edits,
    run_evolutionary_ga,
    run_greedy_hill_climber,
    run_motif_beam_search,
    run_rolling_context_llm,
    scan_motif_slots,
)
from examples.alphagenome_reg_design.motifs import (
    EditBudgetExceededError,
    LockedOffsetError,
    find_splice_trap_offsets,
)
from examples.alphagenome_reg_design.oracle import EvalBudgetExceededError
from examples.alphagenome_reg_design.run import main as demo_main


def _unwrap(value: Any, store: ArtifactStore) -> Any:
    if ArtifactStore.is_artifact_handle(value):
        ref_id = ArtifactStore.extract_ref_id(value)
        if ref_id is not None:
            return store.get_json(ref_id)
    return value


def test_motif_library_and_macro_action_safety() -> None:
    expected_motifs = {
        "HNF4A",
        "FOXA1",
        "CEBPA",
        "GATA4",
        "MEF2",
        "NKX2_5",
        "GATA1",
        "KLF1",
        "REST",
        "SPLICE_DONOR",
        "SPLICE_ACCEPTOR",
    }
    assert expected_motifs.issubset(set(DEFAULT_MOTIFS))
    assert DEFAULT_MOTIFS["HNF4A"].consensus == "AGGTCAAAGGTCA"
    assert DEFAULT_MOTIFS["FOXA1"].consensus == "TGTTTAC"
    assert DEFAULT_MOTIFS["CEBPA"].consensus == "TTGCGCAA"
    assert DEFAULT_MOTIFS["REST"].consensus == "TTCAGCACCATGGACAGCGCC"

    rescue = LOCUS_TASKS["apoa1_rescue"]
    slots = scan_motif_slots(rescue.base_window_seq, max_hamming=3)
    assert len(slots) > 0

    # Complete HNF4A (2 edits) and revert it back cleanly.
    hnf_slot = next(s for s in slots if s.motif_name == "HNF4A" and s.offset == 32)
    res_complete = apply_macro_action(
        rescue.base_window_seq,
        rescue.base_window_seq,
        {"action_type": "complete_motif", "slot_id": hnf_slot.slot_id},
        edit_budget=rescue.edit_budget,
        locked_offsets=rescue.locked_offsets,
        slots=slots,
    )
    assert res_complete.applied is True
    assert res_complete.total_edits == 2
    assert res_complete.seq[32 : 32 + 13] == "AGGTCAAAGGTCA"

    res_revert = apply_macro_action(
        res_complete.seq,
        rescue.base_window_seq,
        {"action_type": "revert_edit", "slot_id": hnf_slot.slot_id},
        edit_budget=rescue.edit_budget,
        locked_offsets=rescue.locked_offsets,
        slots=slots,
    )
    assert res_revert.seq == rescue.base_window_seq.upper()
    assert res_revert.total_edits == 0

    # Disrupting active REST avoids introducing splice traps.
    rest_slot = next(s for s in slots if s.motif_name == "REST" and s.offset == 120)
    res_disrupt = apply_macro_action(
        rescue.base_window_seq,
        rescue.base_window_seq,
        {"action_type": "disrupt_motif", "slot_id": rest_slot.slot_id},
        edit_budget=rescue.edit_budget,
        locked_offsets=rescue.locked_offsets,
        slots=slots,
    )
    assert res_disrupt.total_edits <= 3
    assert len(find_splice_trap_offsets(res_disrupt.seq)) == len(
        find_splice_trap_offsets(rescue.base_window_seq)
    )

    # Locked offset 0 cannot be edited via complete_motif.
    locked_slot = next(s for s in slots if s.offset == 0)
    with pytest.raises(LockedOffsetError):
        apply_macro_action(
            rescue.base_window_seq,
            rescue.base_window_seq,
            {"action_type": "complete_motif", "slot_id": locked_slot.slot_id},
            edit_budget=rescue.edit_budget,
            locked_offsets=rescue.locked_offsets,
            slots=slots,
        )

    # Edit budget enforcement raises EditBudgetExceededError.
    with pytest.raises(EditBudgetExceededError):
        apply_macro_action(
            rescue.base_window_seq,
            rescue.base_window_seq,
            {"action_type": "complete_motif", "slot_id": hnf_slot.slot_id},
            edit_budget=1,
            locked_offsets=rescue.locked_offsets,
            slots=slots,
        )


def test_mock_oracle_epistasis_and_disk_cache_budget(tmp_path: Path) -> None:
    # Verify alphagenome and dotenv are NOT imported at module import time.
    assert "alphagenome" not in sys.modules
    assert "dotenv" not in sys.modules

    locus = LOCUS_TASKS["apoa1_liver_switch"]
    inner = MockBiophysicalOracle()
    base_card = inner.evaluate(locus, locus.base_window_seq)
    assert base_card.all_passed is False
    assert base_card.target_rna_log2fc == 0.0
    assert base_card.splice_max_delta == 0.0

    # Epistasis check: 1-bp change inside HNF4A (24) leaves activation at 0.0.
    one_bp_hnf = list(locus.base_window_seq)
    one_bp_hnf[26] = "G"
    card_1bp = inner.evaluate(locus, "".join(one_bp_hnf))
    assert card_1bp.target_rna_log2fc == 0.0

    # Completing both HNF4A + FOXA1 passes all 4 constraints + DNase concordance.
    slots = scan_motif_slots(locus.base_window_seq, max_hamming=3)
    hnf_slot = next(s for s in slots if s.motif_name == "HNF4A" and s.offset == 24)
    s1 = apply_macro_action(
        locus.base_window_seq,
        locus.base_window_seq,
        {"action_type": "complete_motif", "slot_id": hnf_slot.slot_id},
        locus.edit_budget,
        slots=slots,
    ).seq
    slots_s1 = scan_motif_slots(s1, max_hamming=3)
    fox_slot_s1 = next(s for s in slots_s1 if s.motif_name == "FOXA1" and s.offset == 64)
    s2 = apply_macro_action(
        s1,
        locus.base_window_seq,
        {"action_type": "complete_motif", "slot_id": fox_slot_s1.slot_id},
        locus.edit_budget,
        slots=slots_s1,
    ).seq
    pass_card = inner.evaluate(locus, s2)
    assert pass_card.all_passed is True
    assert pass_card.target_rna_log2fc >= 1.0
    assert pass_card.target_dnase_log2fc > 0.0
    assert all(abs(v) <= 0.20 for v in pass_card.offtarget_rna_log2fc.values())
    assert abs(pass_card.neighbor_rna_log2fc) <= 0.20
    assert pass_card.splice_max_delta <= 0.05

    # Cryptic GTAAGT splice trap triggers splice penalty.
    splice_seq = locus.base_window_seq[:200] + "GTAAGT" + locus.base_window_seq[206:]
    splice_card = inner.evaluate(locus, splice_seq)
    assert splice_card.passed_splice is False
    assert splice_card.splice_max_delta > 0.05

    # DiskCacheOracle: caches hits and enforces eval_budget.
    cache_dir = tmp_path / "oracle_cache"
    cached_oracle = DiskCacheOracle(inner, cache_dir=cache_dir, eval_budget=2)
    c1 = cached_oracle.evaluate(locus, locus.base_window_seq)
    c1_hit = cached_oracle.evaluate(locus, locus.base_window_seq)
    c2 = cached_oracle.evaluate(locus, s1)
    assert c1.cached is False
    assert c1_hit.cached is True
    assert cached_oracle.unique_evals == 2
    assert cached_oracle.cache_hits == 1

    # 3rd unique sequence exceeds eval_budget=2 gracefully without crashing.
    c3 = cached_oracle.evaluate(locus, s2)
    assert c3.all_passed is False
    assert "eval_budget_exceeded" in c3.diagnostics
    assert cached_oracle.unique_evals == 2

    # Separate DiskCacheOracle instance reads persisted JSON from disk.
    reloaded_oracle = DiskCacheOracle(inner, cache_dir=cache_dir, eval_budget=1)
    c1_reloaded = reloaded_oracle.evaluate(locus, locus.base_window_seq)
    assert c1_reloaded.cached is True
    assert reloaded_oracle.unique_evals == 0
    assert reloaded_oracle.cache_hits == 1

    # Strict raise_on_budget mode raises EvalBudgetExceededError.
    strict_oracle = DiskCacheOracle(
        inner, cache_dir=tmp_path / "strict_cache", eval_budget=1, raise_on_budget=True
    )
    strict_oracle.evaluate(locus, locus.base_window_seq)
    with pytest.raises(EvalBudgetExceededError):
        strict_oracle.evaluate(locus, s1)


@pytest.mark.parametrize("task_id", ["apoa1_liver_switch", "apoa1_rescue", "bcl11a_erythroid"])
def test_ares_machine_certifies_all_loci_and_persists_receipts(
    tmp_path: Path,
    task_id: str,
) -> None:
    locus = LOCUS_TASKS[task_id]
    # Verify blinded metadata leaks no real gene names.
    for forbidden_gene in ("APOA1", "APOC3", "BCL11A"):
        assert forbidden_gene not in locus.blinded_label
        assert forbidden_gene not in locus.objective_summary

    run_dir = tmp_path / f"run_{task_id}"
    oracle = DiskCacheOracle(MockBiophysicalOracle(), cache_dir=tmp_path / f"cache_{task_id}", eval_budget=40)
    machine = build_machine(oracle, llm=None, max_rounds=5, branches_per_run=3, race_mode=True)
    result = machine.run(
        TaskSpec(state="plan_locus", input={"task": task_id}),
        run_dir=run_dir,
        max_concurrent=3,
        budget=RunBudget(max_inline_bytes=512),
    )

    assert result.status == "done"
    store = ArtifactStore(run_dir / "artifacts")
    out = _unwrap(result.output, store)
    assert out["status"] == "certified"
    assert out["certified"] is True
    assert out["task"] == task_id
    assert out["peak_prompt_tokens"] < 1200
    assert out["eval_count"] <= 40

    sc = out["best_scorecard"]
    assert sc["all_passed"] is True
    assert sc["passed_target"] is True
    assert sc["passed_offtarget"] is True
    assert sc["passed_neighbor"] is True
    assert sc["passed_splice"] is True
    assert sc["passed_dnase"] is True

    best_seq = out["best_seq"]
    assert count_edits(best_seq, locus.base_window_seq) <= locus.edit_budget
    for locked_idx in locus.locked_offsets:
        assert best_seq[locked_idx].upper() == locus.base_window_seq[locked_idx].upper()

    receipt_ref = out["receipt_ref"]
    receipt = store.get_json(receipt_ref)
    assert receipt["certified"] is True
    assert receipt["task"] == task_id

    checkpoint = CheckpointStore(run_dir)
    assert checkpoint.load_state() is not None
    events = checkpoint.load_events()
    assert any(ev.event_type == "run_finished" for ev in events)


def test_ares_unverified_honesty_and_dedup_key(tmp_path: Path) -> None:
    # 1. Honest unverified output when max_rounds=1 and race_mode=False.
    oracle_unv = DiskCacheOracle(MockBiophysicalOracle(), cache_dir=tmp_path / "c_unv", eval_budget=30)
    machine_unv = build_machine(oracle_unv, llm=None, max_rounds=1, branches_per_run=3, race_mode=False)
    res_unv = machine_unv.run(
        TaskSpec(state="plan_locus", input={"task": "apoa1_liver_switch"}),
        run_dir=tmp_path / "run_unv",
        max_concurrent=3,
    )
    assert res_unv.status == "done"
    store_unv = ArtifactStore(tmp_path / "run_unv" / "artifacts")
    out_unv = _unwrap(res_unv.output, store_unv)
    assert out_unv["certified"] is False
    assert out_unv["status"] == "unverified"

    # 2. Verify dedup_key deduplication triggers task_deduped when branches propose identical sequences.
    def dup_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_content = body["messages"][-1]["content"]
        # All branches pick the exact same slot_id shown first in their prompt on round 1.
        slot_id = 0
        for line in user_content.splitlines():
            if line.startswith("slot "):
                slot_id = int(line.split()[1].rstrip(":"))
                break
        payload = {
            "action_type": "complete_motif",
            "slot_id": slot_id,
            "rationale": "pick first slot",
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(payload)}}]},
        )

    client = OpenAICompatClient(
        base_url="http://mock.local/v1",
        model="qwen2.5:3b",
        transport=httpx.MockTransport(dup_handler),
    )
    oracle_dup = DiskCacheOracle(MockBiophysicalOracle(), cache_dir=tmp_path / "c_dup", eval_budget=30)
    run_dir_dup = tmp_path / "run_dup"
    machine_dup = build_machine(oracle_dup, llm=client, max_rounds=1, branches_per_run=3, race_mode=False)
    res_dup = machine_dup.run(
        TaskSpec(state="plan_locus", input={"task": "apoa1_liver_switch"}),
        run_dir=run_dir_dup,
        max_concurrent=3,
    )
    assert res_dup.status == "done"
    events = CheckpointStore(run_dir_dup).load_events()
    assert any(ev.event_type == "task_deduped" for ev in events)


def test_traced_small_llm_resilient_parsing_and_blinding(tmp_path: Path) -> None:
    seen_prompts: list[str] = []

    def small_ollama_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        seen_prompts.append(user_msg)

        # Parse available slot lines from prompt; choose HNF4A on round 1, FOXA1 on round 2.
        chosen_slot = 0
        for line in user_msg.splitlines():
            if "HNF4A@" in line and "dist=2" in line:
                chosen_slot = int(line.split()[1].rstrip(":"))
                break
            if "FOXA1@" in line and "dist=2" in line:
                chosen_slot = int(line.split()[1].rstrip(":"))
                break

        # Simulate noisy small 1.5B-3B model output with <think> and markdown fence.
        content = (
            "<think>Checking top 8 slots...</think>\n"
            f'```json\n{{"action_type": "complete_motif", "slot_id": {chosen_slot}, '
            '"rationale": "complete liver motif"}\n```'
        )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 310, "completion_tokens": 35, "total_tokens": 345},
            },
        )

    client = OpenAICompatClient(
        base_url="http://mock.local/v1",
        model="qwen2.5:1.5b",
        transport=httpx.MockTransport(small_ollama_handler),
    )
    run_dir = tmp_path / "llm_traced"
    oracle = DiskCacheOracle(MockBiophysicalOracle(), cache_dir=tmp_path / "c_llm", eval_budget=30)
    machine = build_machine(oracle, llm=client, max_rounds=4, branches_per_run=3, race_mode=True)
    res = machine.run(
        TaskSpec(state="plan_locus", input={"task": "apoa1_rescue"}),
        run_dir=run_dir,
        max_concurrent=3,
    )

    assert res.status == "done"
    store = ArtifactStore(run_dir / "artifacts")
    out = _unwrap(res.output, store)
    assert out["certified"] is True
    assert out["peak_prompt_tokens"] < 1200
    assert res.usage.llm_calls >= 2
    assert res.usage.total_tokens > 0

    # Verify gene names are 100% blinded in every prompt and traced artifact.
    for prompt in seen_prompts:
        for forbidden in ("APOA1", "APOC3", "BCL11A"):
            assert forbidden not in prompt

    trace_refs = [ref for ref in store.list_refs() if "llm_call" in ref.preview or ref.mime_type == "application/json"]
    assert len(trace_refs) > 0


def test_benchmark_baselines_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    locus = LOCUS_TASKS["apoa1_liver_switch"]
    budget = 30
    inner = MockBiophysicalOracle()

    g_res = run_greedy_hill_climber(
        DiskCacheOracle(inner, tmp_path / "g", budget),
        locus,
        budget,
    )
    ga_res = run_evolutionary_ga(
        DiskCacheOracle(inner, tmp_path / "ga", budget),
        locus,
        budget,
    )
    beam_res = run_motif_beam_search(
        DiskCacheOracle(inner, tmp_path / "beam", budget),
        locus,
        budget,
    )
    roll_res = run_rolling_context_llm(
        DiskCacheOracle(inner, tmp_path / "roll", budget),
        locus,
        None,
        budget,
        max_rounds=5,
    )

    # Naive 1-bp greedy gets trapped on the epistatic GATA4 decoy plateau.
    assert g_res.passed is False
    assert g_res.evals_used <= budget
    assert ga_res.evals_used <= budget
    assert beam_res.passed is True
    assert roll_res.passed is True
    assert roll_res.evals_used <= budget

    rc = demo_main(
        [
            "--task",
            "apoa1_liver_switch",
            "--benchmark",
            "--eval-budget",
            "30",
            "--cache-dir",
            str(tmp_path / "cli_cache"),
            "--run-dir",
            str(tmp_path / "cli_run"),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "ares_pda_dag" in stdout
    assert "greedy_1bp" in stdout
    assert "rolling_llm" in stdout
