"""4-way empirical comparison: Native qwen3.5:4b baselines vs. ARES (Regime C)."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ares import ArtifactStore, TaskSpec
from ares.ext.llm import LLMClient, LLMMessage, OpenAICompatClient
from examples.alphagenome_lit_audit.auditor import (
    AlphaGenomeAuditor,
    DiskCacheAuditor,
    LiveAlphaGenomeAuditor,
    MockAlphaGenomeAuditor,
)
from examples.alphagenome_lit_audit.corpus import (
    extract_variant_passages,
    get_benchmark_corpus,
    ground_claim,
)
from examples.alphagenome_lit_audit.machine import (
    _EXTRACT_SYSTEM_PROMPT,
    _MAX_PASSAGE_CHARS,
    _RECONCILE_SYSTEM_PROMPT,
    _StrictAuditVerdict,
    _StrictExtractedClaim,
    _complete_structured_usage,
    _estimate_tokens,
    _format_reconcile_prompt,
    _mock_extract_claim,
    _mock_reconcile_verdict,
    _unwrap_dep,
    build_machine,
    compute_benchmark_metrics,
    run_rolling_chat_baseline,
)
from examples.alphagenome_lit_audit.schemas import (
    AuditVerdict,
    AuditVerdictLabel,
    ClaimDirection,
    ClaimMechanism,
    ConfidenceLabel,
    ExtractedClaim,
    GroundedClaim,
    PaperRecord,
)

_ZERO_TOOL_RECONCILE_SYSTEM = (
    "You do NOT have access to AlphaGenome predictions. Based ONLY on the paper passages "
    "and extracted claim, predict the final audit verdict from: reproduced, mechanism_mismatch, "
    "tissue_mismatch, contradicted, model_limitation, unverified. Return JSON."
)

_BATCH_EXTRACT_SYSTEM = (
    "Extract one regulatory genetic variant claim for EACH paper below. "
    "Set has_verifiable_claim=true ONLY if a specific variant (rsID or chr:pos:ref>alt) "
    "is linked to a gene/tissue effect. Never invent a variant. "
    "Return JSON matching the BatchClaimList schema with one entry per paper_id."
)

_BATCH_RECONCILE_SYSTEM = (
    "Reconcile EACH grounded literature claim against its AlphaGenome scorecard below. "
    "Choose verdict from: reproduced, mechanism_mismatch, tissue_mismatch, "
    "contradicted, model_limitation, unverified. "
    "Rules: coding or ncRNA structural variants with tiny raw delta (<0.05) -> model_limitation; "
    "high splice_max_delta (>=0.25) when non-splicing claimed -> mechanism_mismatch; "
    "top_discovery_gene != claimed gene with stronger distal RNA signal -> mechanism_mismatch; "
    "strong signal in different top_discovery_tissue -> tissue_mismatch; "
    "weak or opposite-direction signal -> contradicted; "
    "matching gene, tissue, and direction -> reproduced. "
    "Return JSON matching BatchVerdictList with one entry per paper_id."
)


class _BatchClaimItem(BaseModel):
    paper_id: str
    has_verifiable_claim: bool
    variant_mention: str | None
    gene: str | None
    tissue: str | None
    claimed_direction: ClaimDirection
    claimed_mechanism: ClaimMechanism
    evidence_quote: str


class _BatchClaimList(BaseModel):
    items: list[_BatchClaimItem] = Field(default_factory=list)


class _BatchVerdictItem(BaseModel):
    paper_id: str
    verdict: AuditVerdictLabel
    confidence: ConfidenceLabel
    rationale: str


class _BatchVerdictList(BaseModel):
    items: list[_BatchVerdictItem] = Field(default_factory=list)


def _gt_map_from_papers(papers: Sequence[PaperRecord]) -> dict[str, dict[str, Any]]:
    return {p.paper_id: p.ground_truth for p in papers if p.ground_truth is not None}


def _mock_zero_tool_verdict(grounded: GroundedClaim) -> AuditVerdict:
    """Offline zero-tool baseline: without AlphaGenome, can only flag coding/ungrounded cases."""
    if not grounded.grounded or grounded.variant_id is None:
        return AuditVerdict(
            verdict="unverified",
            confidence="high",
            rationale="No verifiable variant coordinate grounded.",
        )
    if grounded.claim.claimed_mechanism == "coding_or_structure":
        return AuditVerdict(
            verdict="model_limitation",
            confidence="medium",
            rationale="Protein-coding or RNA structure variant outside regulatory model scope.",
        )
    return AuditVerdict(
        verdict="reproduced",
        confidence="low",
        rationale="Assumed paper claim holds without AlphaGenome verification.",
    )


def run_native_zero_tool(
    papers: Sequence[PaperRecord],
    llm: LLMClient | None = None,
) -> dict[str, Any]:
    """Method 1: Native model per paper WITHOUT AlphaGenome tool verification."""
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    peak_prompt_tokens = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    llm_calls = 0
    parse_errors = 0

    for paper in papers:
        passages = extract_variant_passages(paper.raw_xml_or_text, max_chars=_MAX_PASSAGE_CHARS)
        extract_prompt = f"Paper: {paper.title} ({paper.year})\nPassages:\n" + "\n\n".join(passages)
        est_extract_tokens = _estimate_tokens(_EXTRACT_SYSTEM_PROMPT + "\n" + extract_prompt)

        if llm is None:
            claim = _mock_extract_claim(paper.title, passages)
            prompt_toks = est_extract_tokens
            comp_toks = _estimate_tokens(claim.model_dump_json())
        else:
            try:
                parsed, prompt_toks, comp_toks = _complete_structured_usage(
                    llm,
                    [LLMMessage(role="user", content=extract_prompt)],
                    system=_EXTRACT_SYSTEM_PROMPT,
                    response_model=_StrictExtractedClaim,
                    max_tokens=1024,
                )
                claim = ExtractedClaim.model_validate(parsed.model_dump())
            except Exception:
                parse_errors += 1
                claim = ExtractedClaim(has_verifiable_claim=False)
                prompt_toks = est_extract_tokens
                comp_toks = 0
            llm_calls += 1

        peak_prompt_tokens = max(peak_prompt_tokens, prompt_toks)
        total_prompt_tokens += prompt_toks
        total_completion_tokens += comp_toks

        grounded = ground_claim(paper.paper_id, claim)
        if not grounded.grounded or grounded.variant_id is None:
            verdict = AuditVerdict(
                verdict="unverified",
                confidence="high",
                rationale=f"No verifiable variant coordinate grounded ({grounded.ungrounded_reason or 'none'}).",
            )
            results.append(
                {
                    "paper_id": paper.paper_id,
                    "grounded": grounded.model_dump(),
                    "scorecard": None,
                    "verdict": verdict.model_dump(),
                }
            )
            continue

        reconcile_prompt = (
            f"Paper: {paper.title} ({paper.year})\n"
            f"Extracted Claim: variant={grounded.variant_id}, gene={grounded.gene}, "
            f"tissue={grounded.biosample_name}, direction={grounded.claim.claimed_direction}, "
            f"mechanism={grounded.claim.claimed_mechanism}\n"
            f"Passages:\n" + "\n\n".join(passages)
        )
        est_rec_tokens = _estimate_tokens(_ZERO_TOOL_RECONCILE_SYSTEM + "\n" + reconcile_prompt)
        if llm is None:
            verdict = _mock_zero_tool_verdict(grounded)
            rec_p = est_rec_tokens
            rec_c = _estimate_tokens(verdict.model_dump_json())
        else:
            try:
                parsed_v, rec_p, rec_c = _complete_structured_usage(
                    llm,
                    [LLMMessage(role="user", content=reconcile_prompt)],
                    system=_ZERO_TOOL_RECONCILE_SYSTEM,
                    response_model=_StrictAuditVerdict,
                    max_tokens=1024,
                )
                verdict = AuditVerdict.model_validate(parsed_v.model_dump())
            except Exception:
                parse_errors += 1
                verdict = AuditVerdict(
                    verdict="unverified",
                    confidence="low",
                    rationale="Structured parse failure during zero-tool verdict.",
                )
                rec_p = est_rec_tokens
                rec_c = 0
            llm_calls += 1

        peak_prompt_tokens = max(peak_prompt_tokens, rec_p)
        total_prompt_tokens += rec_p
        total_completion_tokens += rec_c
        results.append(
            {
                "paper_id": paper.paper_id,
                "grounded": grounded.model_dump(),
                "scorecard": None,
                "verdict": verdict.model_dump(),
            }
        )

    wall_clock_s = time.perf_counter() - t0
    gt_map = _gt_map_from_papers(papers)
    metrics = compute_benchmark_metrics(gt_map, results) if gt_map else None
    return {
        "method": "native_zero_tool",
        "papers_processed": len(results),
        "total_papers": len(papers),
        "auditor_calls": 0,
        "peak_prompt_tokens": peak_prompt_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_prompt_tokens + total_completion_tokens,
        "llm_calls": llm_calls,
        "parse_errors": parse_errors,
        "wall_clock_s": round(wall_clock_s, 3),
        "benchmark_metrics": metrics,
        "results": results,
    }


def run_native_single_paper_with_tools(
    papers: Sequence[PaperRecord],
    auditor: AlphaGenomeAuditor,
    llm: LLMClient | None = None,
) -> dict[str, Any]:
    """Method 2: Isolated 1-paper-at-a-time loop with AlphaGenome tool calls (fresh context per paper)."""
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    peak_prompt_tokens = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    llm_calls = 0
    auditor_calls = 0
    parse_errors = 0

    for paper in papers:
        passages = extract_variant_passages(paper.raw_xml_or_text, max_chars=_MAX_PASSAGE_CHARS)
        extract_prompt = f"Paper: {paper.title} ({paper.year})\nPassages:\n" + "\n\n".join(passages)
        est_extract_tokens = _estimate_tokens(_EXTRACT_SYSTEM_PROMPT + "\n" + extract_prompt)

        if llm is None:
            claim = _mock_extract_claim(paper.title, passages)
            ext_p = est_extract_tokens
            ext_c = _estimate_tokens(claim.model_dump_json())
        else:
            try:
                parsed, ext_p, ext_c = _complete_structured_usage(
                    llm,
                    [LLMMessage(role="user", content=extract_prompt)],
                    system=_EXTRACT_SYSTEM_PROMPT,
                    response_model=_StrictExtractedClaim,
                    max_tokens=1024,
                )
                claim = ExtractedClaim.model_validate(parsed.model_dump())
            except Exception:
                parse_errors += 1
                claim = ExtractedClaim(has_verifiable_claim=False)
                ext_p = est_extract_tokens
                ext_c = 0
            llm_calls += 1

        peak_prompt_tokens = max(peak_prompt_tokens, ext_p)
        total_prompt_tokens += ext_p
        total_completion_tokens += ext_c

        grounded = ground_claim(paper.paper_id, claim)
        if not grounded.grounded or grounded.variant_id is None:
            verdict = AuditVerdict(
                verdict="unverified",
                confidence="high",
                rationale=f"No verifiable variant coordinate grounded ({grounded.ungrounded_reason or 'none'}).",
            )
            results.append(
                {
                    "paper_id": paper.paper_id,
                    "grounded": grounded.model_dump(),
                    "scorecard": None,
                    "verdict": verdict.model_dump(),
                }
            )
            continue

        auditor_calls += 1
        scorecard = auditor.audit_variant(
            variant_id=grounded.variant_id,
            gene=grounded.gene,
            ontology_curie=grounded.ontology_curie or "UBERON:0000479",
            biosample_name=grounded.biosample_name or "Tissue",
        )

        reconcile_prompt = _format_reconcile_prompt(grounded, scorecard)
        est_rec_tokens = _estimate_tokens(_RECONCILE_SYSTEM_PROMPT + "\n" + reconcile_prompt)
        if llm is None:
            verdict = _mock_reconcile_verdict(grounded, scorecard)
            rec_p = est_rec_tokens
            rec_c = _estimate_tokens(verdict.model_dump_json())
        else:
            try:
                parsed_v, rec_p, rec_c = _complete_structured_usage(
                    llm,
                    [LLMMessage(role="user", content=reconcile_prompt)],
                    system=_RECONCILE_SYSTEM_PROMPT,
                    response_model=_StrictAuditVerdict,
                    max_tokens=1024,
                )
                verdict = AuditVerdict.model_validate(parsed_v.model_dump())
            except Exception:
                parse_errors += 1
                verdict = AuditVerdict(
                    verdict="unverified",
                    confidence="low",
                    rationale="Structured parse failure during single-paper reconciliation.",
                )
                rec_p = est_rec_tokens
                rec_c = 0
            llm_calls += 1

        peak_prompt_tokens = max(peak_prompt_tokens, rec_p)
        total_prompt_tokens += rec_p
        total_completion_tokens += rec_c
        results.append(
            {
                "paper_id": paper.paper_id,
                "grounded": grounded.model_dump(),
                "scorecard": scorecard.model_dump(),
                "verdict": verdict.model_dump(),
            }
        )

    wall_clock_s = time.perf_counter() - t0
    gt_map = _gt_map_from_papers(papers)
    metrics = compute_benchmark_metrics(gt_map, results) if gt_map else None
    return {
        "method": "native_single_paper_with_tools",
        "papers_processed": len(results),
        "total_papers": len(papers),
        "auditor_calls": auditor_calls,
        "peak_prompt_tokens": peak_prompt_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_prompt_tokens + total_completion_tokens,
        "llm_calls": llm_calls,
        "parse_errors": parse_errors,
        "wall_clock_s": round(wall_clock_s, 3),
        "benchmark_metrics": metrics,
        "results": results,
    }


def run_native_batch_all(
    papers: Sequence[PaperRecord],
    auditor: AlphaGenomeAuditor,
    llm: LLMClient | None = None,
) -> dict[str, Any]:
    """Method 2: Native model given ALL 12 papers in one batch prompt + AlphaGenome."""
    t0 = time.perf_counter()
    peak_prompt_tokens = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    llm_calls = 0
    parse_errors = 0
    auditor_calls = 0

    paper_passages: dict[str, list[str]] = {
        p.paper_id: extract_variant_passages(p.raw_xml_or_text, max_chars=_MAX_PASSAGE_CHARS)
        for p in papers
    }
    batch_extract_prompt = "\n\n---\n\n".join(
        f"paper_id: {p.paper_id}\ntitle: {p.title} ({p.year})\npassages:\n"
        + "\n".join(paper_passages[p.paper_id])
        for p in papers
    )
    est_extract_tokens = _estimate_tokens(_BATCH_EXTRACT_SYSTEM + "\n" + batch_extract_prompt)

    claims_by_paper: dict[str, ExtractedClaim] = {}
    if llm is None:
        for p in papers:
            claims_by_paper[p.paper_id] = _mock_extract_claim(p.title, paper_passages[p.paper_id])
        prompt_toks = est_extract_tokens
        comp_toks = _estimate_tokens(
            json.dumps({pid: c.model_dump() for pid, c in claims_by_paper.items()})
        )
    else:
        try:
            parsed_batch, prompt_toks, comp_toks = _complete_structured_usage(
                llm,
                [LLMMessage(role="user", content=batch_extract_prompt)],
                system=_BATCH_EXTRACT_SYSTEM,
                response_model=_BatchClaimList,
                max_tokens=4096,
            )
            batch_list = _BatchClaimList.model_validate(parsed_batch.model_dump())
            for item in batch_list.items:
                claims_by_paper[item.paper_id] = ExtractedClaim(
                    has_verifiable_claim=item.has_verifiable_claim,
                    variant_mention=item.variant_mention,
                    gene=item.gene,
                    tissue=item.tissue,
                    claimed_direction=item.claimed_direction,
                    claimed_mechanism=item.claimed_mechanism,
                    evidence_quote=item.evidence_quote,
                )
        except Exception:
            parse_errors += 1
            prompt_toks = est_extract_tokens
            comp_toks = 0
        llm_calls += 1

    peak_prompt_tokens = max(peak_prompt_tokens, prompt_toks)
    total_prompt_tokens += prompt_toks
    total_completion_tokens += comp_toks

    grounded_items: list[tuple[PaperRecord, GroundedClaim, Any]] = []
    unverified_by_id: dict[str, dict[str, Any]] = {}
    for p in papers:
        claim = claims_by_paper.get(p.paper_id) or ExtractedClaim(has_verifiable_claim=False)
        grounded = ground_claim(p.paper_id, claim)
        if not grounded.grounded or grounded.variant_id is None:
            unverified_by_id[p.paper_id] = {
                "paper_id": p.paper_id,
                "grounded": grounded.model_dump(),
                "scorecard": None,
                "verdict": AuditVerdict(
                    verdict="unverified",
                    confidence="high",
                    rationale=f"No verifiable variant coordinate grounded ({grounded.ungrounded_reason or 'none'}).",
                ).model_dump(),
            }
            continue

        # Naive batch executes auditor per paper without ARES dedup_key.
        auditor_calls += 1
        scorecard = auditor.audit_variant(
            variant_id=grounded.variant_id,
            gene=grounded.gene,
            ontology_curie=grounded.ontology_curie,
            biosample_name=grounded.biosample_name,
        )
        grounded_items.append((p, grounded, scorecard))

    verdicts_by_paper: dict[str, AuditVerdict] = {}
    if grounded_items:
        batch_reconcile_prompt = "\n\n---\n\n".join(
            f"paper_id: {p.paper_id}\n" + _format_reconcile_prompt(g, sc)
            for p, g, sc in grounded_items
        )
        est_rec_tokens = _estimate_tokens(_BATCH_RECONCILE_SYSTEM + "\n" + batch_reconcile_prompt)

        if llm is None:
            from examples.alphagenome_lit_audit.machine import _mock_reconcile_verdict

            for p, g, sc in grounded_items:
                verdicts_by_paper[p.paper_id] = _mock_reconcile_verdict(g, sc)
            rec_p = est_rec_tokens
            rec_c = _estimate_tokens(
                json.dumps({pid: v.model_dump() for pid, v in verdicts_by_paper.items()})
            )
        else:
            try:
                parsed_vbatch, rec_p, rec_c = _complete_structured_usage(
                    llm,
                    [LLMMessage(role="user", content=batch_reconcile_prompt)],
                    system=_BATCH_RECONCILE_SYSTEM,
                    response_model=_BatchVerdictList,
                    max_tokens=4096,
                )
                vlist = _BatchVerdictList.model_validate(parsed_vbatch.model_dump())
                for vitem in vlist.items:
                    verdicts_by_paper[vitem.paper_id] = AuditVerdict(
                        verdict=vitem.verdict,
                        confidence=vitem.confidence,
                        rationale=vitem.rationale,
                    )
            except Exception:
                parse_errors += 1
                rec_p = est_rec_tokens
                rec_c = 0
            llm_calls += 1

        peak_prompt_tokens = max(peak_prompt_tokens, rec_p)
        total_prompt_tokens += rec_p
        total_completion_tokens += rec_c

    results: list[dict[str, Any]] = []
    grounded_lookup = {p.paper_id: (g, sc) for p, g, sc in grounded_items}
    for p in papers:
        if p.paper_id in unverified_by_id:
            results.append(unverified_by_id[p.paper_id])
        else:
            g, sc = grounded_lookup[p.paper_id]
            verdict = verdicts_by_paper.get(p.paper_id) or AuditVerdict(
                verdict="unverified",
                confidence="low",
                rationale="Missing or unparsed batch verdict entry.",
            )
            results.append(
                {
                    "paper_id": p.paper_id,
                    "grounded": g.model_dump(),
                    "scorecard": sc.model_dump(),
                    "verdict": verdict.model_dump(),
                }
            )

    wall_clock_s = time.perf_counter() - t0
    gt_map = _gt_map_from_papers(papers)
    metrics = compute_benchmark_metrics(gt_map, results) if gt_map else None
    return {
        "method": "native_batch_all",
        "papers_processed": len(results),
        "total_papers": len(papers),
        "auditor_calls": auditor_calls,
        "peak_prompt_tokens": peak_prompt_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_prompt_tokens + total_completion_tokens,
        "llm_calls": llm_calls,
        "parse_errors": parse_errors,
        "wall_clock_s": round(wall_clock_s, 3),
        "benchmark_metrics": metrics,
        "results": results,
    }


def _run_ares_method(
    papers: Sequence[PaperRecord],
    auditor: AlphaGenomeAuditor,
    *,
    run_dir: Path,
    llm: LLMClient | None,
    max_concurrent: int,
) -> dict[str, Any]:
    """Method 4: ARES PDA + DAG with isolated O(1) frames and dedup_key."""
    t0 = time.perf_counter()
    cache_auditor = DiskCacheAuditor(auditor, run_dir / "ag_cache")
    machine = build_machine(cache_auditor, llm=llm)
    res = machine.run(
        TaskSpec(state="ingest_corpus", input={"papers": [p.model_dump() for p in papers]}),
        run_dir=run_dir,
        max_concurrent=max_concurrent,
    )
    wall_clock_s = time.perf_counter() - t0
    store = ArtifactStore(run_dir / "artifacts")
    report = _unwrap_dep(res.output, store) or {}
    return {
        "method": "ares_pda_dag",
        "status": res.status,
        "run_id": res.run_id,
        "papers_processed": report.get("total_papers", len(papers)),
        "total_papers": len(papers),
        "auditor_calls": report.get("unique_variant_audits", cache_auditor.unique_calls),
        "deduped_citations": report.get("deduped_variant_audits", 0),
        "peak_prompt_tokens": report.get("peak_prompt_tokens", 0),
        "total_prompt_tokens": res.usage.prompt_tokens,
        "total_completion_tokens": res.usage.completion_tokens,
        "total_tokens": res.usage.total_tokens,
        "llm_calls": res.usage.llm_calls,
        "parse_errors": 0,
        "wall_clock_s": round(wall_clock_s, 3),
        "benchmark_metrics": report.get("benchmark_metrics"),
        "results": report.get("results", []),
    }


def _format_comparison_table(rows: Sequence[dict[str, Any]]) -> str:
    header = (
        f"{'Method':<30} | {'ExtrF1':>6} | {'DistFPR':>7} | {'VerdictAcc':>11} | "
        f"{'PeakTok':>7} | {'TotTok':>7} | {'LLM':>3} | {'AG':>2} | {'Err':>3} | {'Sec':>6}"
    )
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for row in rows:
        m = row.get("benchmark_metrics") or {}
        f1 = f"{m.get('extraction_f1', 0.0):.3f}"
        fpr = f"{m.get('distractor_false_positive_rate', 0.0):.3f}"
        vacc = (
            f"{m.get('verdict_accuracy', 0.0):.3f} "
            f"({m.get('verdict_correct', 0)}/{m.get('verdict_total', 0)})"
        )
        lines.append(
            f"{row['method']:<30} | {f1:>6} | {fpr:>7} | {vacc:>11} | "
            f"{int(row.get('peak_prompt_tokens', 0)):>7} | "
            f"{int(row.get('total_tokens', 0)):>7} | "
            f"{int(row.get('llm_calls', 0)):>3} | "
            f"{int(row.get('auditor_calls', 0)):>2} | "
            f"{int(row.get('parse_errors', 0)):>3} | "
            f"{float(row.get('wall_clock_s', 0.0)):>6.1f}"
        )
    lines.append(sep)
    return "\n".join(lines)


def _format_per_paper_diffs(
    papers: Sequence[PaperRecord],
    rows: Sequence[dict[str, Any]],
) -> str:
    by_method: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_method[row["method"]] = {
            str(item["paper_id"]): item for item in row.get("results", [])
        }
    lines = ["Per-Paper Verdict Comparison (GT vs. all 5 methods):"]
    for p in papers:
        gt_v = (p.ground_truth or {}).get("verdict", "-")
        cells = []
        all_match = True
        for row in rows:
            m = row["method"]
            rec = by_method[m].get(p.paper_id)
            pred_v = (rec.get("verdict") or {}).get("verdict", "missing") if rec else "missing"
            if pred_v != gt_v:
                all_match = False
            cells.append(f"{m}={pred_v}")
        marker = "OK  " if all_match else "DIFF"
        lines.append(f"  [{marker}] {p.paper_id:<28} | GT={gt_v:<18} | " + " | ".join(cells))
    return "\n".join(lines)


def run_four_way_comparison(
    *,
    llm: LLMClient | None = None,
    live_alphagenome: bool = False,
    run_dir: str | Path | None = None,
    output_path: str | Path | None = None,
    max_concurrent: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all 5 methods (4 native baselines + ARES) on the exact same 12-paper corpus."""
    papers = get_benchmark_corpus()
    eff_concurrent = max_concurrent if max_concurrent is not None else (2 if llm is not None else 4)

    def _make_auditor() -> AlphaGenomeAuditor:
        return LiveAlphaGenomeAuditor() if live_alphagenome else MockAlphaGenomeAuditor()

    def _run_all(base_dir: Path) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []

        if verbose:
            print("[1/5] Running native_zero_tool...", flush=True)
        r1 = run_native_zero_tool(papers, llm=llm)
        rows.append(r1)
        if verbose:
            m1 = r1["benchmark_metrics"] or {}
            print(
                f"  -> done in {r1['wall_clock_s']:.1f}s | F1={m1.get('extraction_f1', 0):.3f} | "
                f"VerdictAcc={m1.get('verdict_accuracy', 0):.3f} | PeakTok={r1['peak_prompt_tokens']}",
                flush=True,
            )

        if verbose:
            print("[2/5] Running native_single_paper_with_tools...", flush=True)
        r_single = run_native_single_paper_with_tools(papers, _make_auditor(), llm=llm)
        rows.append(r_single)
        if verbose:
            ms = r_single["benchmark_metrics"] or {}
            print(
                f"  -> done in {r_single['wall_clock_s']:.1f}s | F1={ms.get('extraction_f1', 0):.3f} | "
                f"VerdictAcc={ms.get('verdict_accuracy', 0):.3f} | PeakTok={r_single['peak_prompt_tokens']} | "
                f"AG={r_single['auditor_calls']}",
                flush=True,
            )

        if verbose:
            print("[3/5] Running native_batch_all...", flush=True)
        r2 = run_native_batch_all(papers, _make_auditor(), llm=llm)
        rows.append(r2)
        if verbose:
            m2 = r2["benchmark_metrics"] or {}
            print(
                f"  -> done in {r2['wall_clock_s']:.1f}s | F1={m2.get('extraction_f1', 0):.3f} | "
                f"VerdictAcc={m2.get('verdict_accuracy', 0):.3f} | PeakTok={r2['peak_prompt_tokens']} | "
                f"Err={r2['parse_errors']}",
                flush=True,
            )

        if verbose:
            print("[4/5] Running native_rolling_chat...", flush=True)
        r3 = run_rolling_chat_baseline(papers, _make_auditor(), llm=llm, context_window_tokens=4096)
        r3_norm = {"method": "native_rolling_chat", **r3}
        rows.append(r3_norm)
        if verbose:
            m3 = r3_norm["benchmark_metrics"] or {}
            print(
                f"  -> done in {r3_norm['wall_clock_s']:.1f}s | F1={m3.get('extraction_f1', 0):.3f} | "
                f"VerdictAcc={m3.get('verdict_accuracy', 0):.3f} | PeakTok={r3_norm['peak_prompt_tokens']} | "
                f"AG={r3_norm['auditor_calls']}",
                flush=True,
            )

        if verbose:
            print("[5/5] Running ares_pda_dag...", flush=True)
        r4 = _run_ares_method(
            papers,
            _make_auditor(),
            run_dir=base_dir / "ares_run",
            llm=llm,
            max_concurrent=eff_concurrent,
        )
        rows.append(r4)
        if verbose:
            m4 = r4["benchmark_metrics"] or {}
            print(
                f"  -> done in {r4['wall_clock_s']:.1f}s | F1={m4.get('extraction_f1', 0):.3f} | "
                f"VerdictAcc={m4.get('verdict_accuracy', 0):.3f} | PeakTok={r4['peak_prompt_tokens']} | "
                f"AG={r4['auditor_calls']}",
                flush=True,
            )

        table = _format_comparison_table(rows)
        diffs = _format_per_paper_diffs(papers, rows)
        if verbose:
            print("\n" + table + "\n\n" + diffs, flush=True)

        payload: dict[str, Any] = {
            "model": getattr(llm, "model", "mock") if llm is not None else "mock",
            "reasoning_effort": getattr(llm, "reasoning_effort", None) if llm is not None else None,
            "live_alphagenome": live_alphagenome,
            "total_papers": len(papers),
            "summary_rows": [
                {k: v for k, v in row.items() if k != "results"} for row in rows
            ],
            "methods": rows,
            "comparison_table": table,
            "per_paper_diffs": diffs,
        }
        if output_path is not None:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            if verbose:
                print(f"\nSaved comparison JSON to {out_file}", flush=True)
        return payload

    if run_dir is not None:
        resolved = Path(run_dir)
        resolved.mkdir(parents=True, exist_ok=True)
        return _run_all(resolved)

    with tempfile.TemporaryDirectory(prefix="ares_lit_compare_") as tmpdir:
        return _run_all(Path(tmpdir))


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for 4-way native-vs-ARES comparison."""
    parser = argparse.ArgumentParser(
        description="4-way empirical comparison: Native LLM baselines vs. ARES (Regime C).",
    )
    parser.add_argument(
        "--mock",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use deterministic offline mock mode (default: True unless --base-url is set).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL when running with --no-mock (default: http://localhost:11434/v1).",
    )
    parser.add_argument(
        "--model",
        default="qwen3.5:4b",
        help="Model name for OpenAICompatClient when running with --no-mock.",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help="Optional reasoning_effort passed to OpenAICompatClient (e.g., none, low).",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=None,
        help="Worker concurrency for ARES waves (defaults to 2 with live LLM, 4 with mock).",
    )
    parser.add_argument(
        "--live-alphagenome",
        action="store_true",
        help="Use LiveAlphaGenomeAuditor instead of MockAlphaGenomeAuditor.",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Optional persistent working directory for ARES run artifacts.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON output path for the full 4-way comparison payload.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for examples.alphagenome_lit_audit.compare."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    use_mock = (args.base_url is None) if args.mock is None else bool(args.mock)

    llm: OpenAICompatClient | None = None
    if not use_mock:
        llm = OpenAICompatClient(
            base_url=args.base_url or "http://localhost:11434/v1",
            model=args.model,
            api_key=os.environ.get("OPENAI_API_KEY"),
            timeout_s=240.0,
            reasoning_effort=args.reasoning_effort,
        )

    run_four_way_comparison(
        llm=llm,
        live_alphagenome=bool(args.live_alphagenome),
        run_dir=args.run_dir,
        output_path=args.output,
        max_concurrent=args.max_concurrent,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
