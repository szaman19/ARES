"""Offline unit & end-to-end tests for examples/norman_crispr_swarm."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ares.ext.llm.base import LLMMessage, LLMResponse, LLMUsage
from ares.ext.solver import Solver, SolverConfig, VerifyContext
from ares.ext.tools.base import ToolContext
from ares.ext.viz import write_visualizer_html
from ares.store import ArtifactStore
from ares.types import RunBudget
from examples.norman_crispr_swarm import (
    build_task_bundle,
    create_mock_cellgemma_oracle,
    create_mock_norman_dataset,
)


class _ScriptedMockLLM:
    """Thread-safe deterministic mock LLM for offline L2 Solver integration testing."""

    def __init__(
        self,
        responder: Callable[[list[dict[str, str]], str | None, int], dict[str, Any]],
        *,
        tokens_per_call: int = 40,
    ) -> None:
        self._responder = responder
        self._tokens_per_call = tokens_per_call
        self._lock = threading.Lock()
        self.calls = 0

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
        with self._lock:
            idx = self.calls
            self.calls += 1
        payload = self._responder(msg_dicts, system, idx)
        pt = self._tokens_per_call // 2
        ct = self._tokens_per_call - pt
        return LLMResponse(
            text=json.dumps(payload),
            usage=LLMUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=self._tokens_per_call),
        )


def test_dataset_canonicalization_and_tools(tmp_path: Path) -> None:
    ds = create_mock_norman_dataset()
    oracle = create_mock_cellgemma_oracle(ds)
    bundle = build_task_bundle("T2_Erythroid_ISG_Dual", ds, oracle, assay_budget=2)

    assert ds.canonicalize_pert("ikzf3_mapk1") == "MAPK1_IKZF3"
    assert ds.canonicalize_pert("MAPK1 + IKZF3") == "MAPK1_IKZF3"
    assert ds.canonicalize_pert(["IKZF3", "MAPK1"]) == "MAPK1_IKZF3"
    assert ds.canonicalize_pert("KLF1_FAKE") is None

    store = ArtifactStore(tmp_path / "artifacts")
    tctx = ToolContext(store=store, task_id="t1", run_dir=tmp_path)
    tool_map = {t.name: t for t in bundle.tools}

    # 1. Free search (marker-based CellGemma+KG ranking + fallback on non-HGNC English query) & KG inspection
    sr_markers = tool_map["search_library"].execute(
        {"markers": ["HBG1", "HBG2", "ALAS2"], "only_with_pairs": True},
        tctx,
    )
    assert sr_markers.ok
    top_genes = [m["gene"] for m in sr_markers.output["matches"]]
    assert "KLF1" in top_genes[:3]

    sr_fallback = tool_map["search_library"].execute({"query": "nonexistent_english_pathway"}, tctx)
    assert sr_fallback.ok and len(sr_fallback.output["matches"]) > 0
    assert "library_genes_with_pairs" in sr_fallback.output
    assert "hint" in sr_fallback.output

    kr = tool_map["inspect_gene_kg"].execute({"gene": "MAPK1"}, tctx)
    assert kr.ok
    assert "IKZF3" in kr.output["genes"]["MAPK1"]["valid_measurable_partners"]

    # 2. Free in-silico CellGemma screening (single & batch modes do NOT consume wet-lab budget)
    cgr = tool_map["screen_cellgemma"].execute({"perturbation": "MAPK1_IKZF3"}, tctx)
    assert cgr.ok
    assert cgr.output["source"] == "cellgemma_e4b_additive_composite"
    cgr_batch = tool_map["screen_cellgemma"].execute({"perturbations": ["KLF1", "MAPK1_IKZF3"]}, tctx)
    assert cgr_batch.ok and len(cgr_batch.output["results"]) == 2
    assert bundle.ledger.snapshot()["assays_used"] == 0

    # 3. Invalid pair hallucinations charge 0 wet-lab assays and return valid hints
    bad = tool_map["run_wetlab_assay"].execute({"perturbation": "KLF1_IRF1"}, tctx)
    assert not bad.ok
    assert "valid partners" in (bad.error or "").lower()
    assert bundle.ledger.snapshot()["assays_used"] == 0
    assert bundle.ledger.snapshot()["invalid_pair_hallucinations"] == 1

    # 4. Valid assay charges 1 & spills full profile to ArtifactStore; repeat costs 0
    a1 = tool_map["run_wetlab_assay"].execute({"perturbation": "KLF1"}, tctx)
    assert a1.ok and a1.output["assays_used"] == 1 and not a1.output["passed"]
    assert len(a1.artifacts) == 1

    a1_repeat = tool_map["run_wetlab_assay"].execute({"perturbation": "klf1"}, tctx)
    assert a1_repeat.ok and a1_repeat.output["from_cache"] is True
    assert a1_repeat.output["assays_used"] == 1

    # 5. Winning pair consumes slot 2/2; slot 3 fails budget exhaustion
    a2 = tool_map["run_wetlab_assay"].execute({"perturbation": "IKZF3_MAPK1"}, tctx)
    assert a2.ok and a2.output["passed"] is True and a2.output["assays_used"] == 2

    a3 = tool_map["run_wetlab_assay"].execute({"perturbation": "IRF1"}, tctx)
    assert not a3.ok and "budget exhausted" in (a3.error or "").lower()


def test_verifier_shares_assay_budget(tmp_path: Path) -> None:
    ds = create_mock_norman_dataset()
    oracle = create_mock_cellgemma_oracle(ds)
    bundle = build_task_bundle("T5_FEV_Ery_StressArrest_Synergy", ds, oracle, assay_budget=1)

    store = ArtifactStore(tmp_path / "artifacts")
    tctx = ToolContext(store=store, task_id="t_ver", run_dir=tmp_path)
    vctx = VerifyContext(store=store, run_dir=tmp_path, problem=bundle.spec)
    assay_tool = next(t for t in bundle.tools if t.name == "run_wetlab_assay")

    res = assay_tool.execute({"perturbation": "FEV"}, tctx)
    assert res.ok and bundle.ledger.snapshot()["assays_used"] == 1

    # Verifying already-assayed pert does not consume new budget
    vr_cached = bundle.verifier.verify({"perturbation": "FEV"}, vctx)
    assert not vr_cached.passed and bundle.ledger.snapshot()["assays_used"] == 1

    # Verifying unassayed pert when budget=1/1 fails cleanly
    vr_over = bundle.verifier.verify({"perturbation": "FEV_CBFA2T3"}, vctx)
    assert not vr_over.passed and "budget exhausted" in str(vr_over.diagnostics).lower()


def test_solver_cross_branch_synthesis_and_pruning(tmp_path: Path) -> None:
    ds = create_mock_norman_dataset()
    oracle = create_mock_cellgemma_oracle(ds)
    bundle = build_task_bundle("T2_Erythroid_ISG_Dual", ds, oracle, assay_budget=8)
    run_dir = tmp_path / "solver_run"

    def planner_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = sys_p
        if idx == 0:
            # Wave 1: two parallel discovery branches + gated decoy sibling branch + combine node
            return {
                "summary": "Explore Erythroid and ISG branches in parallel; combine leads.",
                "tasks": [
                    {
                        "id": "branch_ery",
                        "title": "Probe Erythroid regulators",
                        "instructions": "Inspect MAPK1 KG partners and assay MAPK1.",
                        "kind": "work",
                    },
                    {
                        "id": "branch_isg",
                        "title": "Probe ISG regulators",
                        "instructions": "Inspect IKZF3 KG partners and assay IKZF3.",
                        "kind": "work",
                    },
                    {
                        "id": "decoy_branch",
                        "title": "Low-priority decoy screen",
                        "instructions": "Assay DECOY1 after discovery branches.",
                        "kind": "work",
                        "depends_on": ["branch_ery", "branch_isg"],
                    },
                    {
                        "id": "combine_synth",
                        "title": "Synthesize cross-branch pair",
                        "instructions": "Read notes from branch_ery and branch_isg and propose winning pair.",
                        "kind": "combine",
                        "depends_on": ["branch_ery", "branch_isg", "decoy_branch"],
                    },
                ],
            }
        return {"action": "stop", "summary": "Completed."}

    def worker_fn(msgs: list[dict[str, str]], sys_p: str | None, idx: int) -> dict[str, Any]:
        _ = (sys_p, idx)
        prompt = msgs[-1]["content"]
        if '"task_id": "branch_ery"' in prompt:
            if "ToolTrace" not in prompt:
                return {
                    "action": "tool_call",
                    "tool_call": {"name": "inspect_gene_kg", "args": {"gene": "MAPK1"}},
                }
            if "run_wetlab_assay" not in prompt:
                return {
                    "action": "tool_call",
                    "tool_call": {"name": "run_wetlab_assay", "args": {"perturbation": "MAPK1"}},
                }
            # MAPK1 already pairs directly with IKZF3 -> drop unneeded decoy_branch cleanly
            return {
                "action": "drop_dep",
                "summary": "MAPK1 drives Erythroid markers and pairs with IKZF3; prune decoy_branch.",
                "remove_dep_id": "decoy_branch",
                "prune_orphans": True,
                "note": {
                    "title": "MAPK1 Erythroid Lead",
                    "summary": "MAPK1 activates Erythroid markers; valid partners=[IKZF3, IRF1].",
                    "tags": ["erythroid", "lead"],
                },
            }

        if '"task_id": "branch_isg"' in prompt:
            if "ToolTrace" not in prompt:
                return {
                    "action": "tool_call",
                    "tool_call": {"name": "run_wetlab_assay", "args": {"perturbation": "IKZF3"}},
                }
            return {
                "action": "note_only",
                "summary": "IKZF3 partially activates ISG; pairs with MAPK1.",
                "note": {
                    "title": "IKZF3 ISG Lead",
                    "summary": "IKZF3 has ISG partial hits and pairs with MAPK1 (valid pair MAPK1_IKZF3).",
                    "tags": ["isg", "lead"],
                },
            }

        if '"task_id": "combine_synth"' in prompt:
            assert "MAPK1" in prompt and "IKZF3" in prompt
            return {
                "action": "propose",
                "summary": "Combine Erythroid lead MAPK1 + ISG lead IKZF3 into valid pair MAPK1_IKZF3.",
                "candidate": {"perturbation": "MAPK1_IKZF3"},
            }

        return {"action": "fail", "error": f"Unexpected worker invocation (decoy_branch should be pruned): {prompt[:160]}"}

    solver = Solver(
        planner_llm=_ScriptedMockLLM(planner_fn, tokens_per_call=100),
        worker_llm=_ScriptedMockLLM(worker_fn, tokens_per_call=40),
        tools=bundle.tools,
        config=SolverConfig(
            budget=RunBudget(max_tasks=16, max_depth=8, max_wall_clock_s=60.0),
            max_concurrent=1,
            max_replans=2,
        ),
    )
    res = solver.solve(bundle.spec, bundle.verifier, run_dir=run_dir)
    assert res.status == "verified"
    assert res.solution == {"perturbation": "MAPK1_IKZF3"}
    assert res.stats.tasks_pruned >= 1
    assert res.usage_by_role["planner"].total_tokens > 0
    assert res.usage_by_role["worker"].total_tokens > 0

    snap = bundle.ledger.snapshot()
    assert snap["win_pert"] == "MAPK1_IKZF3"
    assert "DECOY1" not in snap["assayed_order"]

    viz_html = tmp_path / "viz.html"
    write_visualizer_html(viz_html, run_dir=run_dir, include_curated_stories=False)
    assert viz_html.exists() and "MAPK1_IKZF3" in viz_html.read_text(encoding="utf-8")
