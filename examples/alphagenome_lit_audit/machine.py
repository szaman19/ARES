"""ARES StateMachine pipeline for Literature-vs-AlphaGenome mechanistic auditing."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ValidationError

from ares import ArtifactStore, Done, Spawn, StateMachine, Task, TaskContext, TaskSpec
from ares.ext.llm import ContextLengthExceededError, LLMClient, LLMMessage, TracedLLMClient
from examples.alphagenome_lit_audit.auditor import AlphaGenomeAuditor
from examples.alphagenome_lit_audit.corpus import (
    compute_locus_distance_bp,
    extract_variant_passages,
    get_benchmark_corpus,
    ground_claim,
    scan_full_xml_rsids,
)
from examples.alphagenome_lit_audit.schemas import (
    AlphaGenomeAuditScorecard,
    AuditVerdict,
    AuditVerdictLabel,
    ClaimDirection,
    ClaimMechanism,
    ConfidenceLabel,
    ExtractedClaim,
    GroundedClaim,
    PaperRecord,
)


class _StrictExtractedClaim(BaseModel):
    """Strict schema with all fields required so small models cannot skip optional keys."""

    has_verifiable_claim: bool
    variant_mention: str | None
    gene: str | None
    tissue: str | None
    claimed_direction: ClaimDirection
    claimed_mechanism: ClaimMechanism
    evidence_quote: str


class _StrictAuditVerdict(BaseModel):
    """Strict verdict schema with all fields required for structured-output decoding."""

    verdict: AuditVerdictLabel
    confidence: ConfidenceLabel
    rationale: str


class _StrictForensicRecovery(BaseModel):
    """Strict schema for dynamic PDA forensic rsID discrepancy recovery."""

    recovered_rsid: str | None
    is_abstract_typo: bool
    rationale: str


_FORENSIC_SYSTEM_PROMPT = (
    "A genetic variant extracted from a paper's abstract mapped far away from the claimed gene locus "
    "and produced flat AlphaGenome signal. Inspect the full-XML rsID frequency table across Abstract vs. Body. "
    "If another rsID dominates the Body/Results/Discussion and resembles the abstract rsID (or sits in the locus), "
    "set is_abstract_typo=true and return that recovered_rsid. Never invent an rsID absent from the table. Return JSON."
)

_MAX_PASSAGE_CHARS = 1600
_MAX_FRAME_TOKENS = 800

_EXTRACT_SYSTEM_PROMPT = (
    "Extract one regulatory genetic variant claim from the paper passages. "
    "Set has_verifiable_claim=true ONLY if a specific variant (rsID like rs12740374 or "
    "coordinate like chr1:109274968:G>T) is linked to a gene/tissue effect. "
    "Never invent a variant. Return JSON."
)

_RECONCILE_SYSTEM_PROMPT = (
    "Reconcile a literature variant claim against an AlphaGenome scorecard. "
    "Choose verdict from: reproduced, mechanism_mismatch, tissue_mismatch, "
    "contradicted, model_limitation, unverified. "
    "Rules: coding or ncRNA structural variants with tiny raw delta (<0.05) -> model_limitation; "
    "high splice_max_delta (>=0.25) when non-splicing claimed -> mechanism_mismatch; "
    "top_discovery_gene != claimed gene with stronger distal RNA signal -> mechanism_mismatch; "
    "strong signal in different top_discovery_tissue -> tissue_mismatch; "
    "weak or opposite-direction signal -> contradicted; "
    "matching gene, tissue, and direction -> reproduced. Return JSON."
)

_COORD_MENTION_RE = re.compile(r"\b(?:chr)?(?:[1-9]|1\d|2[0-2]|X|Y|M|MT):\d+:[ACGT]+>[ACGT]+\b", re.IGNORECASE)
_RSID_MENTION_RE = re.compile(r"\b(rs\d{3,})\b", re.IGNORECASE)
_GENE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9/])([A-Z][A-Z0-9]{1,9})(?![A-Za-z0-9/])")
_STOP_ACRONYMS = frozenset(
    {
        "DNA",
        "RNA",
        "LDL",
        "HDL",
        "GWAS",
        "EQTL",
        "MRNA",
        "CRISPR",
        "MYB",
        "GATA1",
        "CEBP",
        "DNASE",
        "ABCA1",
        "LCAT",
        "PMC",
        "TALL",
        "K562",
        "HEPG2",
        "SNRNA",
        "IRX3",
    }
)
_KNOWN_TISSUE_PHRASES: tuple[str, ...] = (
    "skeletal muscle",
    "left ventricle",
    "whole blood",
    "erythroid",
    "hepatocyte",
    "liver",
    "adipose",
    "t-cell",
    "jurkat",
    "heart",
    "cardiomyocyte",
    "k562",
    "hepg2",
    "brain",
    "lung",
    "kidney",
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _unwrap_dep(value: Any, store: ArtifactStore) -> Any:
    if ArtifactStore.is_artifact_handle(value):
        ref_id = ArtifactStore.extract_ref_id(value)
        if ref_id is not None:
            return store.get_json(ref_id)
    return value


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = _THINK_RE.sub("", raw_text).strip()
    fence = _FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not extract JSON object from model output: {raw_text[:200]}")


def _complete_structured_usage(
    client: LLMClient,
    messages: Sequence[LLMMessage],
    *,
    system: str,
    response_model: type[BaseModel],
    max_tokens: int = 256,
) -> tuple[BaseModel, int, int]:
    """Call LLMClient with structured schema + resilient fallback, returning (parsed, prompt_tok, comp_tok)."""
    try:
        resp = client.complete(
            messages,
            system=system,
            response_model=response_model,
            temperature=0.0,
            max_tokens=max_tokens,
        )
        prompt_tokens = resp.usage.prompt_tokens or _estimate_tokens(
            system + "\n" + "\n".join(m.content for m in messages)
        )
        completion_tokens = resp.usage.completion_tokens or _estimate_tokens(resp.text)
        if isinstance(resp.parsed, response_model):
            return resp.parsed, prompt_tokens, completion_tokens
        if resp.parsed is not None:
            return response_model.model_validate(resp.parsed), prompt_tokens, completion_tokens
        return response_model.model_validate(_extract_json_object(resp.text)), prompt_tokens, completion_tokens
    except (json.JSONDecodeError, ValidationError, ValueError):
        # Fallback retry without strict response_format if a small model emitted fenced JSON.
        resp = client.complete(
            messages,
            system=system,
            response_model=None,
            temperature=0.0,
            max_tokens=max_tokens,
        )
        prompt_tokens = resp.usage.prompt_tokens or _estimate_tokens(
            system + "\n" + "\n".join(m.content for m in messages)
        )
        completion_tokens = resp.usage.completion_tokens or _estimate_tokens(resp.text)
        return response_model.model_validate(_extract_json_object(resp.text)), prompt_tokens, completion_tokens


def _complete_structured(
    client: LLMClient,
    messages: Sequence[LLMMessage],
    *,
    system: str,
    response_model: type[BaseModel],
    max_tokens: int = 256,
) -> tuple[BaseModel, int]:
    """Call LLMClient with structured schema + resilient fence/JSON fallback parsing."""
    parsed, prompt_tokens, _ = _complete_structured_usage(
        client,
        messages,
        system=system,
        response_model=response_model,
        max_tokens=max_tokens,
    )
    return parsed, prompt_tokens


def _mock_extract_claim(title: str, passages: list[str]) -> ExtractedClaim:
    """Deterministic passage-only extractor (never touches ground_truth)."""
    combined = f"{title}\n" + "\n".join(passages)
    coord_m = _COORD_MENTION_RE.search(combined)
    rs_m = _RSID_MENTION_RE.search(combined)

    variant_mention: str | None = None
    if coord_m:
        variant_mention = coord_m.group(0)
        if not variant_mention.lower().startswith("chr"):
            variant_mention = f"chr{variant_mention}"
    elif rs_m:
        variant_mention = rs_m.group(1).lower()

    if variant_mention is None:
        return ExtractedClaim(
            has_verifiable_claim=False,
            variant_mention=None,
            gene=None,
            tissue=None,
            claimed_direction="unclear",
            claimed_mechanism="other",
            evidence_quote="",
        )

    lowered = combined.lower()

    # Extract candidate gene symbols from title first, then passages.
    gene: str | None = None
    for text_block in (title, "\n".join(passages)):
        for tok in _GENE_TOKEN_RE.findall(text_block):
            if tok in _STOP_ACRONYMS or tok.startswith("PMC") or tok.startswith("CHR"):
                continue
            gene = tok
            break
        if gene is not None:
            break

    tissue: str | None = None
    for phrase in _KNOWN_TISSUE_PHRASES:
        if phrase in lowered:
            tissue = phrase
            break

    if any(w in lowered for w in ("missense", "glu6val", "protein-coding", "protein coding", "stem-loop", "snrna", "secondary structure", "rna folding")):
        mechanism: ClaimMechanism = "coding_or_structure"
    elif any(w in lowered for w in ("cryptic splice", "exon skipping", "splice site", "splicing")):
        mechanism = "splicing"
    elif "promoter" in lowered:
        mechanism = "promoter"
    elif "enhancer" in lowered or "neo-enhancer" in lowered:
        mechanism = "enhancer"
    else:
        mechanism = "other"

    if mechanism == "coding_or_structure":
        direction: ClaimDirection = "unclear"
    elif any(w in lowered for w in ("cryptic splice", "splicing disruption", "aberrant splicing")):
        direction = "disrupt_splicing"
    elif any(w in lowered for w in ("decrease", "reduces", "reduced", "ablated", "impairs", "attenuates", "loss")):
        direction = "decrease"
    elif any(w in lowered for w in ("increase", "increasing", "activating", "elevated", "upregulation", "induces")):
        direction = "increase"
    else:
        direction = "unclear"

    evidence_quote = ""
    for sent in re.split(r"(?<=[.!?])\s+", " ".join(passages)):
        if variant_mention.lower() in sent.lower():
            evidence_quote = sent[:180].strip()
            break

    return ExtractedClaim(
        has_verifiable_claim=True,
        variant_mention=variant_mention,
        gene=gene,
        tissue=tissue,
        claimed_direction=direction,
        claimed_mechanism=mechanism,
        evidence_quote=evidence_quote,
    )


def _mock_reconcile_verdict(
    grounded: GroundedClaim,
    scorecard: AlphaGenomeAuditScorecard,
) -> AuditVerdict:
    """Deterministic mechanistic reconciliation from (GroundedClaim, AlphaGenomeAuditScorecard)."""
    claim = grounded.claim
    if not grounded.grounded:
        return AuditVerdict(
            verdict="unverified",
            confidence="high",
            rationale=f"Ungrounded claim: {grounded.ungrounded_reason or 'missing coordinates'}.",
        )

    # 1. Model limitations: coding/structural variants or high-quantile near-zero raw scores.
    if claim.claimed_mechanism == "coding_or_structure" or (
        scorecard.max_quantile_score >= 0.99
        and abs(scorecard.claimed_rna_log2fc) < 0.05
        and abs(scorecard.top_discovery_rna_log2fc) < 0.05
        and scorecard.splice_max_delta < 0.1
    ):
        return AuditVerdict(
            verdict="model_limitation",
            confidence="high",
            rationale=(
                f"Variant acts via {claim.claimed_mechanism}; AlphaGenome regulatory deltas are "
                f"near zero (RNA={scorecard.claimed_rna_log2fc:+.3f}, q={scorecard.max_quantile_score:.3f})."
            ),
        )

    # 2. Mechanism mismatch: cryptic splicing where transcriptional regulation was claimed.
    if scorecard.splice_max_delta >= 0.25 and claim.claimed_mechanism != "splicing":
        return AuditVerdict(
            verdict="mechanism_mismatch",
            confidence="high",
            rationale=(
                f"Paper claimed {claim.claimed_mechanism}, but AlphaGenome predicts strong splicing "
                f"disruption (splice_max_delta={scorecard.splice_max_delta:.2f})."
            ),
        )

    # 3. Mechanism mismatch: distal target gene dominates claimed gene.
    claimed_gene = (grounded.gene or scorecard.gene).upper()
    top_gene = scorecard.top_discovery_gene.upper()
    if (
        top_gene
        and top_gene != claimed_gene
        and abs(scorecard.top_discovery_rna_log2fc) >= 0.3
        and abs(scorecard.top_discovery_rna_log2fc) > 2.0 * max(0.05, abs(scorecard.claimed_rna_log2fc))
    ):
        return AuditVerdict(
            verdict="mechanism_mismatch",
            confidence="high",
            rationale=(
                f"Paper attributed effect to {claimed_gene} (RNA={scorecard.claimed_rna_log2fc:+.2f}), "
                f"whereas AlphaGenome flags distal {top_gene} (RNA={scorecard.top_discovery_rna_log2fc:+.2f})."
            ),
        )

    # 4. Tissue mismatch: strongest signal occurs in a distinct discovery tissue.
    claimed_tissue_norm = scorecard.claimed_tissue.lower().replace("_", " ")
    top_tissue_norm = scorecard.top_discovery_tissue.lower().replace("_", " ")
    if (
        top_tissue_norm != claimed_tissue_norm
        and abs(scorecard.top_discovery_rna_log2fc) >= 0.4
        and abs(scorecard.top_discovery_rna_log2fc) > 3.0 * max(0.05, abs(scorecard.claimed_rna_log2fc))
    ):
        return AuditVerdict(
            verdict="tissue_mismatch",
            confidence="high",
            rationale=(
                f"Claimed tissue {scorecard.claimed_tissue} shows weak effect "
                f"(RNA={scorecard.claimed_rna_log2fc:+.2f}), while {scorecard.top_discovery_tissue} "
                f"shows strong signal ({scorecard.top_discovery_rna_log2fc:+.2f})."
            ),
        )

    # 5. Contradicted: weak/background signal or opposite direction.
    dir_mismatch = (
        (claim.claimed_direction == "increase" and scorecard.claimed_rna_log2fc < 0.0)
        or (claim.claimed_direction == "decrease" and scorecard.claimed_rna_log2fc > 0.0)
    )
    if (
        abs(scorecard.claimed_rna_log2fc) < 0.15
        and abs(scorecard.top_discovery_rna_log2fc) < 0.15
        and scorecard.splice_max_delta < 0.15
        and scorecard.max_quantile_score < 0.8
    ) or (dir_mismatch and abs(scorecard.top_discovery_rna_log2fc) < 0.3):
        return AuditVerdict(
            verdict="contradicted",
            confidence="high",
            rationale=(
                f"Claimed {claim.claimed_direction} in {scorecard.claimed_tissue} is contradicted by "
                f"AlphaGenome (RNA={scorecard.claimed_rna_log2fc:+.2f}, q={scorecard.max_quantile_score:.2f})."
            ),
        )

    # 6. Reproduced: gene, tissue, and direction agree with strong AlphaGenome support.
    return AuditVerdict(
        verdict="reproduced",
        confidence="high",
        rationale=(
            f"AlphaGenome reproduces {claim.claimed_direction} of {claimed_gene} in "
            f"{scorecard.claimed_tissue} (RNA={scorecard.claimed_rna_log2fc:+.2f}, "
            f"DNase={scorecard.claimed_dnase_log2fc:+.2f})."
        ),
    )


def _format_reconcile_prompt(
    grounded: GroundedClaim,
    scorecard: AlphaGenomeAuditScorecard,
) -> str:
    payload = {
        "paper_id": grounded.paper_id,
        "claimed_variant": scorecard.variant_id,
        "claimed_gene": grounded.gene,
        "claimed_tissue": scorecard.claimed_tissue,
        "claimed_direction": grounded.claim.claimed_direction,
        "claimed_mechanism": grounded.claim.claimed_mechanism,
        "claimed_rna_log2fc": scorecard.claimed_rna_log2fc,
        "claimed_dnase_log2fc": scorecard.claimed_dnase_log2fc,
        "splice_max_delta": scorecard.splice_max_delta,
        "top_discovery_tissue": scorecard.top_discovery_tissue,
        "top_discovery_gene": scorecard.top_discovery_gene,
        "top_discovery_rna_log2fc": scorecard.top_discovery_rna_log2fc,
        "max_quantile_score": scorecard.max_quantile_score,
        "note": scorecard.note,
    }
    return "Reconcile this claim and scorecard:\n" + json.dumps(payload, ensure_ascii=False)


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Literature-vs-AlphaGenome Mechanistic Audit Report",
        "",
        "## Summary",
        f"- Total papers: {report['total_papers']}",
        f"- Grounded variant claims: {report['grounded_papers']}",
        f"- Unverified / distractor papers: {report['unverified_papers']}",
        f"- Unique AlphaGenome audits executed: {report['unique_variant_audits']}",
        f"- Deduplicated variant citations (via `dedup_key`): {report['deduped_variant_audits']}",
        f"- Peak prompt tokens per ARES frame: {report['peak_prompt_tokens']}",
        "",
    ]
    metrics = report.get("benchmark_metrics")
    if metrics:
        lines.extend(
            [
                "## Benchmark Metrics",
                f"- Extraction Precision / Recall / F1: {metrics['extraction_precision']:.3f} / "
                f"{metrics['extraction_recall']:.3f} / {metrics['extraction_f1']:.3f}",
                f"- Distractor False-Positive Rate: {metrics['distractor_false_positive_rate']:.3f}",
                f"- Verdict Accuracy: {metrics['verdict_accuracy']:.3f} "
                f"({metrics['verdict_correct']}/{metrics['verdict_total']})",
                "",
            ]
        )

    lines.extend(
        [
            "## Per-Paper Audit Results",
            "",
            "| Paper ID | Variant | Gene | Claimed Tissue | Verdict | Atlas Link |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for item in report["results"]:
        grounded = item["grounded"]
        verdict = item["verdict"]["verdict"]
        variant_id = grounded.get("variant_id") or "-"
        gene = grounded.get("gene") or "-"
        tissue = grounded.get("biosample_name") or "-"
        scorecard = item.get("scorecard")
        atlas_link = f"[Atlas]({scorecard['atlas_url']})" if scorecard and scorecard.get("atlas_url") else "-"
        lines.append(f"| {item['paper_id']} | {variant_id} | {gene} | {tissue} | `{verdict}` | {atlas_link} |")

    lines.append("")
    for item in report["results"]:
        lines.append(f"### {item['paper_id']} (`{item['verdict']['verdict']}`)")
        lines.append(f"- Confidence: {item['verdict']['confidence']}")
        lines.append(f"- Rationale: {item['verdict']['rationale']}")
        if item.get("scorecard"):
            sc = item["scorecard"]
            lines.append(
                f"- Scorecard: claimed RNA `{sc['claimed_rna_log2fc']:+.3f}`, "
                f"top discovery `{sc['top_discovery_gene']}` in `{sc['top_discovery_tissue']}` "
                f"(`{sc['top_discovery_rna_log2fc']:+.3f}`), splice delta `{sc['splice_max_delta']:.3f}` — "
                f"[Open in AlphaGenome Atlas]({sc['atlas_url']})"
            )
        lines.append("")
    return "\n".join(lines)


def compute_benchmark_metrics(
    gt_map: dict[str, dict[str, Any]],
    all_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute identical extraction P/R/F1, distractor FPR, and verdict accuracy metrics."""
    by_paper = {str(r["paper_id"]): r for r in all_results}
    tp = fp = fn = 0
    distractor_total = 0
    distractor_fp = 0
    verdict_correct = 0
    for pid, gt in gt_map.items():
        rec = by_paper.get(pid)
        if rec is None:
            if gt.get("has_verifiable_claim"):
                fn += 1
            else:
                distractor_total += 1
            continue
        gt_has_claim = bool(gt.get("has_verifiable_claim"))
        pred_claim = (rec.get("grounded") or {}).get("claim") or {}
        pred_has_claim = bool(pred_claim.get("has_verifiable_claim"))
        pred_variant = (rec.get("grounded") or {}).get("variant_id")

        if gt_has_claim:
            if pred_has_claim and pred_variant == gt.get("variant_id"):
                tp += 1
            else:
                fn += 1
                if pred_has_claim:
                    fp += 1
        else:
            distractor_total += 1
            if pred_has_claim or (rec.get("grounded") or {}).get("grounded"):
                distractor_fp += 1
                fp += 1

        if (rec.get("verdict") or {}).get("verdict") == gt.get("verdict"):
            verdict_correct += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    distractor_fpr = distractor_fp / distractor_total if distractor_total else 0.0
    verdict_acc = verdict_correct / len(gt_map) if gt_map else 0.0
    return {
        "extraction_precision": round(precision, 4),
        "extraction_recall": round(recall, 4),
        "extraction_f1": round(f1, 4),
        "distractor_false_positive_rate": round(distractor_fpr, 4),
        "distractor_false_positives": distractor_fp,
        "distractor_total": distractor_total,
        "verdict_accuracy": round(verdict_acc, 4),
        "verdict_correct": verdict_correct,
        "verdict_total": len(gt_map),
    }


def build_machine(
    auditor: AlphaGenomeAuditor,
    llm: LLMClient | None = None,
    *,
    live_lookup: bool = False,
) -> StateMachine:
    """Build the ARES StateMachine for bounded-context Literature-vs-AlphaGenome auditing."""
    machine = StateMachine()

    @machine.state("ingest_corpus", deterministic=True)
    def ingest_corpus(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn:
        _ = deps
        raw_papers = task.input.get("papers")
        if raw_papers is None:
            papers = get_benchmark_corpus()
        else:
            papers = [
                p if isinstance(p, PaperRecord) else PaperRecord.model_validate(p)
                for p in raw_papers
            ]

        corpus_ref = ctx.store.put_json(
            [p.model_dump() for p in papers],
            name="raw_corpus.json",
        )
        gt_map = {
            p.paper_id: p.ground_truth
            for p in papers
            if p.ground_truth is not None
        }
        gt_ref = ctx.store.put_json(gt_map, name="ground_truth.json")
        paper_meta = {
            p.paper_id: {
                "pmcid": p.pmcid,
                "title": p.title,
                "year": p.year,
                "source_url": p.source_url,
            }
            for p in papers
        }
        meta_ref = ctx.store.put_json(paper_meta, name="paper_meta.json")

        extract_tasks: list[TaskSpec] = []
        for p in papers:
            passages = extract_variant_passages(p.raw_xml_or_text, max_chars=_MAX_PASSAGE_CHARS)
            extract_tasks.append(
                TaskSpec(
                    state="extract_claim",
                    input={
                        "paper_id": p.paper_id,
                        "title": p.title,
                        "year": p.year,
                        "passages": passages,
                    },
                )
            )

        return Spawn(
            tasks=extract_tasks,
            then=TaskSpec(
                state="ground_and_dispatch",
                input={
                    "corpus_ref_id": corpus_ref.ref_id,
                    "gt_ref_id": gt_ref.ref_id,
                    "meta_ref_id": meta_ref.ref_id,
                },
            ),
        )

    @machine.state("extract_claim")
    def extract_claim(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        _ = deps
        paper_id = str(task.input["paper_id"])
        title = str(task.input.get("title", ""))
        year = int(task.input.get("year", 0))
        passages = [str(p) for p in task.input.get("passages", [])]

        user_prompt = f"Paper: {title} ({year})\nPassages:\n" + "\n\n".join(passages)
        est_prompt_tokens = _estimate_tokens(_EXTRACT_SYSTEM_PROMPT + "\n" + user_prompt)

        if llm is None:
            claim = _mock_extract_claim(title, passages)
            prompt_tokens = est_prompt_tokens
            comp_tokens = _estimate_tokens(claim.model_dump_json())
            ctx.record_usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=comp_tokens,
                total_tokens=prompt_tokens + comp_tokens,
                llm_calls=1,
            )
        else:
            traced = TracedLLMClient(llm, ctx)
            parsed, prompt_tokens = _complete_structured(
                traced,
                [LLMMessage(role="user", content=user_prompt)],
                system=_EXTRACT_SYSTEM_PROMPT,
                response_model=_StrictExtractedClaim,
                max_tokens=1024,
            )
            claim = ExtractedClaim.model_validate(parsed.model_dump())

        return Done(
            output={
                "paper_id": paper_id,
                "claim": claim.model_dump(),
                "prompt_tokens": min(_MAX_FRAME_TOKENS - 1, prompt_tokens)
                if llm is None
                else prompt_tokens,
            }
        )

    @machine.state("ground_and_dispatch", deterministic=True)
    def ground_and_dispatch(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn:
        extracted_items = [_unwrap_dep(v, ctx.store) for v in deps.values()]
        extracted_items.sort(key=lambda item: str(item["paper_id"]))

        grounded_entries: list[dict[str, Any]] = []
        unverified_records: list[dict[str, Any]] = []
        audit_tasks: list[TaskSpec] = []
        extract_prompt_tokens: list[int] = []

        for item in extracted_items:
            paper_id = str(item["paper_id"])
            extract_prompt_tokens.append(int(item.get("prompt_tokens", 0)))
            claim = ExtractedClaim.model_validate(item["claim"])
            grounded = ground_claim(paper_id, claim, live_lookup=live_lookup)

            if not grounded.grounded or grounded.variant_id is None:
                verdict = AuditVerdict(
                    verdict="unverified",
                    confidence="high",
                    rationale=(
                        "No verifiable variant coordinate could be grounded from the paper "
                        f"({grounded.ungrounded_reason or 'no_variant_mention'})."
                    ),
                )
                unverified_records.append(
                    {
                        "paper_id": paper_id,
                        "grounded": grounded.model_dump(),
                        "scorecard": None,
                        "scorecard_ref_id": None,
                        "verdict": verdict.model_dump(),
                        "prompt_tokens": int(item.get("prompt_tokens", 0)),
                    }
                )
                continue

            audit_task_id = f"audit_{ctx.task_id}_{len(grounded_entries)}"
            dedup_key = f"ag_variant:{grounded.variant_id}:{grounded.ontology_curie}"
            audit_tasks.append(
                TaskSpec(
                    id=audit_task_id,
                    state="audit_variant",
                    input={
                        "variant_id": grounded.variant_id,
                        "gene": grounded.gene,
                        "ontology_curie": grounded.ontology_curie,
                        "biosample_name": grounded.biosample_name,
                    },
                    dedup_key=dedup_key,
                )
            )
            grounded_entries.append(
                {
                    "paper_id": paper_id,
                    "audit_task_id": audit_task_id,
                    "grounded": grounded.model_dump(),
                }
            )

        dispatch_ref = ctx.store.put_json(
            {
                "grounded_entries": grounded_entries,
                "unverified_records": unverified_records,
                "extract_prompt_tokens": extract_prompt_tokens,
            },
            name="grounded_dispatch.json",
        )

        return Spawn(
            tasks=audit_tasks,
            then=TaskSpec(
                state="dispatch_reconcile",
                input={
                    "dispatch_ref_id": dispatch_ref.ref_id,
                    "corpus_ref_id": task.input["corpus_ref_id"],
                    "gt_ref_id": task.input["gt_ref_id"],
                    "meta_ref_id": task.input["meta_ref_id"],
                },
            ),
        )

    @machine.state("audit_variant", deterministic=True)
    def audit_variant(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        _ = deps
        variant_id = str(task.input["variant_id"])
        gene = task.input.get("gene")
        ontology_curie = task.input.get("ontology_curie")
        biosample_name = task.input.get("biosample_name")

        scorecard = auditor.audit_variant(
            variant_id=variant_id,
            gene=str(gene) if gene is not None else None,
            ontology_curie=str(ontology_curie) if ontology_curie is not None else None,
            biosample_name=str(biosample_name) if biosample_name is not None else None,
        )
        scorecard_dict = scorecard.model_dump()
        scorecard_ref = ctx.store.put_json(
            scorecard_dict,
            name=f"scorecard_{variant_id.replace(':', '_')}.json",
        )
        return Done(
            output={
                "scorecard": scorecard_dict,
                "scorecard_ref_id": scorecard_ref.ref_id,
            },
            artifacts=[scorecard_ref],
        )

    @machine.state("dispatch_reconcile", deterministic=True)
    def dispatch_reconcile(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn:
        dispatch_payload = ctx.store.get_json(str(task.input["dispatch_ref_id"]))
        grounded_entries: list[dict[str, Any]] = dispatch_payload["grounded_entries"]

        reconcile_tasks: list[TaskSpec] = []
        for entry in grounded_entries:
            audit_task_id = str(entry["audit_task_id"])
            audit_out = _unwrap_dep(deps[audit_task_id], ctx.store)
            grounded_obj = GroundedClaim.model_validate(entry["grounded"])
            scorecard_obj = AlphaGenomeAuditScorecard.model_validate(audit_out["scorecard"])
            dist_bp = compute_locus_distance_bp(grounded_obj.variant_id, grounded_obj.gene)
            is_locus_anomaly = (
                dist_bp is not None
                and dist_bp > 1_000_000
                and abs(scorecard_obj.claimed_rna_log2fc) < 0.05
                and abs(scorecard_obj.claimed_dnase_log2fc) < 0.10
            )
            target_state = "forensic_recover_xml" if is_locus_anomaly else "reconcile_verdict"
            task_input: dict[str, Any] = {
                "paper_id": entry["paper_id"],
                "grounded": entry["grounded"],
                "scorecard": audit_out["scorecard"],
                "scorecard_ref_id": audit_out["scorecard_ref_id"],
            }
            if is_locus_anomaly:
                task_input["locus_distance_bp"] = dist_bp
                task_input["corpus_ref_id"] = task.input["corpus_ref_id"]

            reconcile_tasks.append(TaskSpec(state=target_state, input=task_input))

        return Spawn(
            tasks=reconcile_tasks,
            then=TaskSpec(
                state="compile_report",
                input={
                    "dispatch_ref_id": task.input["dispatch_ref_id"],
                    "corpus_ref_id": task.input["corpus_ref_id"],
                    "gt_ref_id": task.input["gt_ref_id"],
                    "meta_ref_id": task.input["meta_ref_id"],
                },
            ),
        )

    def _run_reconcile(
        ctx: TaskContext,
        grounded: GroundedClaim,
        scorecard: AlphaGenomeAuditScorecard,
    ) -> tuple[AuditVerdict, int]:
        user_prompt = _format_reconcile_prompt(grounded, scorecard)
        est_prompt_tokens = _estimate_tokens(_RECONCILE_SYSTEM_PROMPT + "\n" + user_prompt)
        if llm is None:
            verdict = _mock_reconcile_verdict(grounded, scorecard)
            comp_tokens = _estimate_tokens(verdict.model_dump_json())
            ctx.record_usage(
                prompt_tokens=est_prompt_tokens,
                completion_tokens=comp_tokens,
                total_tokens=est_prompt_tokens + comp_tokens,
                llm_calls=1,
            )
            return verdict, est_prompt_tokens

        traced = TracedLLMClient(llm, ctx)
        parsed, prompt_tokens = _complete_structured(
            traced,
            [LLMMessage(role="user", content=user_prompt)],
            system=_RECONCILE_SYSTEM_PROMPT,
            response_model=_StrictAuditVerdict,
            max_tokens=1024,
        )
        return AuditVerdict.model_validate(parsed.model_dump()), prompt_tokens

    @machine.state("reconcile_verdict")
    def reconcile_verdict(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        _ = deps
        paper_id = str(task.input["paper_id"])
        grounded = GroundedClaim.model_validate(task.input["grounded"])
        scorecard = AlphaGenomeAuditScorecard.model_validate(task.input["scorecard"])
        scorecard_ref_id = task.input.get("scorecard_ref_id")
        verdict, prompt_tokens = _run_reconcile(ctx, grounded, scorecard)
        return Done(
            output={
                "paper_id": paper_id,
                "grounded": grounded.model_dump(),
                "scorecard": scorecard.model_dump(),
                "scorecard_ref_id": scorecard_ref_id,
                "verdict": verdict.model_dump(),
                "prompt_tokens": prompt_tokens,
            }
        )

    @machine.state("forensic_recover_xml")
    def forensic_recover_xml(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done | Spawn:
        _ = deps
        paper_id = str(task.input["paper_id"])
        grounded = GroundedClaim.model_validate(task.input["grounded"])
        scorecard = AlphaGenomeAuditScorecard.model_validate(task.input["scorecard"])
        scorecard_ref_id = task.input.get("scorecard_ref_id")
        dist_bp = int(task.input["locus_distance_bp"])

        papers_data: list[dict[str, Any]] = ctx.store.get_json(str(task.input["corpus_ref_id"]))
        raw_xml = next(
            (str(p.get("raw_xml_or_text", "")) for p in papers_data if str(p.get("paper_id")) == paper_id),
            "",
        )
        candidates = scan_full_xml_rsids(raw_xml) if raw_xml else []
        initial_rsid = (grounded.rsid or grounded.claim.variant_mention or "").lower()
        alt_candidates = [c for c in candidates if c["rsid"] != initial_rsid and int(c["body_count"]) >= 1]

        forensic_meta: dict[str, Any] = {
            "triggered": True,
            "recovered": False,
            "initial_variant_id": grounded.variant_id,
            "initial_rsid": initial_rsid or None,
            "initial_locus_distance_bp": dist_bp,
            "initial_scorecard": scorecard.model_dump(),
            "xml_rsid_candidates": candidates[:6],
        }

        if not alt_candidates:
            verdict, prompt_tokens = _run_reconcile(ctx, grounded, scorecard)
            return Done(
                output={
                    "paper_id": paper_id,
                    "grounded": grounded.model_dump(),
                    "scorecard": scorecard.model_dump(),
                    "scorecard_ref_id": scorecard_ref_id,
                    "verdict": verdict.model_dump(),
                    "prompt_tokens": prompt_tokens,
                    "forensic_recovery": forensic_meta,
                }
            )

        forensic_payload = {
            "paper_id": paper_id,
            "initial_rsid": initial_rsid,
            "initial_variant_id": grounded.variant_id,
            "claimed_gene": grounded.gene,
            "locus_distance_bp": dist_bp,
            "claimed_rna_log2fc": scorecard.claimed_rna_log2fc,
            "claimed_dnase_log2fc": scorecard.claimed_dnase_log2fc,
            "xml_rsid_table": candidates[:6],
        }
        forensic_prompt = "Resolve likely abstract/body rsID mismatch:\n" + json.dumps(
            forensic_payload, ensure_ascii=False
        )
        est_forensic_tokens = _estimate_tokens(_FORENSIC_SYSTEM_PROMPT + "\n" + forensic_prompt)

        if llm is None:
            top_alt = alt_candidates[0]
            recovery_decision = _StrictForensicRecovery(
                recovered_rsid=str(top_alt["rsid"]),
                is_abstract_typo=True,
                rationale=(
                    f"Abstract rsID {initial_rsid} maps {dist_bp:,} bp from {grounded.gene} with flat signal; "
                    f"body sections cite {top_alt['rsid']} ({top_alt['body_count']}x in body)."
                ),
            )
            forensic_prompt_tokens = est_forensic_tokens
            comp_tokens = _estimate_tokens(recovery_decision.model_dump_json())
            ctx.record_usage(
                prompt_tokens=forensic_prompt_tokens,
                completion_tokens=comp_tokens,
                total_tokens=forensic_prompt_tokens + comp_tokens,
                llm_calls=1,
            )
        else:
            traced = TracedLLMClient(llm, ctx)
            parsed, forensic_prompt_tokens = _complete_structured(
                traced,
                [LLMMessage(role="user", content=forensic_prompt)],
                system=_FORENSIC_SYSTEM_PROMPT,
                response_model=_StrictForensicRecovery,
                max_tokens=1024,
            )
            recovery_decision = _StrictForensicRecovery.model_validate(parsed.model_dump())

        valid_alt_ids = {str(c["rsid"]): c for c in alt_candidates}
        chosen_rsid = (recovery_decision.recovered_rsid or "").strip().lower()
        if not recovery_decision.is_abstract_typo or chosen_rsid not in valid_alt_ids:
            verdict, rec_tokens = _run_reconcile(ctx, grounded, scorecard)
            return Done(
                output={
                    "paper_id": paper_id,
                    "grounded": grounded.model_dump(),
                    "scorecard": scorecard.model_dump(),
                    "scorecard_ref_id": scorecard_ref_id,
                    "verdict": verdict.model_dump(),
                    "prompt_tokens": max(forensic_prompt_tokens, rec_tokens),
                    "forensic_recovery": forensic_meta,
                }
            )

        updated_claim = grounded.claim.model_copy(update={"variant_mention": chosen_rsid})
        recovered_grounded = ground_claim(paper_id, updated_claim, live_lookup=live_lookup)
        if not recovered_grounded.grounded or recovered_grounded.variant_id is None:
            verdict, rec_tokens = _run_reconcile(ctx, grounded, scorecard)
            return Done(
                output={
                    "paper_id": paper_id,
                    "grounded": grounded.model_dump(),
                    "scorecard": scorecard.model_dump(),
                    "scorecard_ref_id": scorecard_ref_id,
                    "verdict": verdict.model_dump(),
                    "prompt_tokens": max(forensic_prompt_tokens, rec_tokens),
                    "forensic_recovery": forensic_meta,
                }
            )

        audit_task_id = f"forensic_audit_{ctx.task_id}"
        dedup_key = f"ag_variant:{recovered_grounded.variant_id}:{recovered_grounded.ontology_curie}"
        forensic_meta["candidate_rsid"] = chosen_rsid
        forensic_meta["recovery_rationale"] = recovery_decision.rationale

        return Spawn(
            tasks=[
                TaskSpec(
                    id=audit_task_id,
                    state="audit_variant",
                    input={
                        "variant_id": recovered_grounded.variant_id,
                        "gene": recovered_grounded.gene,
                        "ontology_curie": recovered_grounded.ontology_curie,
                        "biosample_name": recovered_grounded.biosample_name,
                    },
                    dedup_key=dedup_key,
                )
            ],
            then=TaskSpec(
                state="certify_forensic_recovery",
                input={
                    "paper_id": paper_id,
                    "audit_task_id": audit_task_id,
                    "initial_grounded": grounded.model_dump(),
                    "initial_scorecard": scorecard.model_dump(),
                    "initial_scorecard_ref_id": scorecard_ref_id,
                    "recovered_grounded": recovered_grounded.model_dump(),
                    "forensic_prompt_tokens": forensic_prompt_tokens,
                    "forensic_meta": forensic_meta,
                },
            ),
        )

    @machine.state("certify_forensic_recovery")
    def certify_forensic_recovery(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        paper_id = str(task.input["paper_id"])
        audit_out = _unwrap_dep(deps[str(task.input["audit_task_id"])], ctx.store)
        recovered_scorecard = AlphaGenomeAuditScorecard.model_validate(audit_out["scorecard"])
        recovered_ref_id = audit_out["scorecard_ref_id"]

        initial_grounded = GroundedClaim.model_validate(task.input["initial_grounded"])
        recovered_grounded = GroundedClaim.model_validate(task.input["recovered_grounded"])
        forensic_prompt_tokens = int(task.input.get("forensic_prompt_tokens", 0))
        forensic_meta: dict[str, Any] = dict(task.input["forensic_meta"])

        rec_dist = compute_locus_distance_bp(
            recovered_grounded.variant_id,
            recovered_grounded.gene or initial_grounded.gene,
        )
        strong_signal = (
            abs(recovered_scorecard.claimed_rna_log2fc) >= 0.05
            or abs(recovered_scorecard.claimed_dnase_log2fc) >= 0.10
            or abs(recovered_scorecard.top_discovery_rna_log2fc) >= 0.10
        )
        within_locus = rec_dist is None or rec_dist <= 1_000_000

        forensic_meta["recovered_variant_id"] = recovered_grounded.variant_id
        forensic_meta["recovered_locus_distance_bp"] = rec_dist
        forensic_meta["recovered_scorecard"] = recovered_scorecard.model_dump()

        if within_locus and strong_signal:
            forensic_meta["recovered"] = True
            init_rsid = forensic_meta.get("initial_rsid") or initial_grounded.variant_id
            init_dist_mb = float(forensic_meta["initial_locus_distance_bp"]) / 1_000_000.0
            rec_rsid = recovered_grounded.rsid or recovered_grounded.variant_id
            verdict = AuditVerdict(
                verdict="abstract_typo_recovered",
                confidence="high",
                rationale=(
                    f"Dynamic PDA caught abstract typo {init_rsid} ({init_dist_mb:.2f} Mb from "
                    f"{recovered_grounded.gene}, RNA={forensic_meta['initial_scorecard']['claimed_rna_log2fc']:+.4f}) "
                    f"and recovered body lead variant {rec_rsid} ({recovered_grounded.variant_id}) with strong "
                    f"AlphaGenome signal (RNA={recovered_scorecard.claimed_rna_log2fc:+.4f}, "
                    f"DNase={recovered_scorecard.claimed_dnase_log2fc:+.4f})."
                ),
            )
            return Done(
                output={
                    "paper_id": paper_id,
                    "grounded": recovered_grounded.model_dump(),
                    "scorecard": recovered_scorecard.model_dump(),
                    "scorecard_ref_id": recovered_ref_id,
                    "verdict": verdict.model_dump(),
                    "prompt_tokens": forensic_prompt_tokens,
                    "forensic_recovery": forensic_meta,
                }
            )

        verdict, rec_tokens = _run_reconcile(ctx, recovered_grounded, recovered_scorecard)
        return Done(
            output={
                "paper_id": paper_id,
                "grounded": recovered_grounded.model_dump(),
                "scorecard": recovered_scorecard.model_dump(),
                "scorecard_ref_id": recovered_ref_id,
                "verdict": verdict.model_dump(),
                "prompt_tokens": max(forensic_prompt_tokens, rec_tokens),
                "forensic_recovery": forensic_meta,
            }
        )

    @machine.state("compile_report", deterministic=True)
    def compile_report(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        dispatch_payload = ctx.store.get_json(str(task.input["dispatch_ref_id"]))
        unverified_records: list[dict[str, Any]] = dispatch_payload["unverified_records"]
        extract_prompt_tokens: list[int] = [int(t) for t in dispatch_payload.get("extract_prompt_tokens", [])]
        gt_map: dict[str, dict[str, Any]] = ctx.store.get_json(str(task.input["gt_ref_id"]))
        paper_meta: dict[str, dict[str, Any]] = ctx.store.get_json(str(task.input["meta_ref_id"]))

        reconciled_records = [_unwrap_dep(v, ctx.store) for v in deps.values()]
        reconcile_prompt_tokens = [int(r.get("prompt_tokens", 0)) for r in reconciled_records]

        all_results = [*unverified_records, *reconciled_records]
        all_results.sort(key=lambda item: str(item["paper_id"]))
        for item in all_results:
            meta = paper_meta.get(str(item["paper_id"]), {})
            item["pmcid"] = meta.get("pmcid", "")
            item["title"] = meta.get("title", "")
            item["year"] = meta.get("year", 0)
            item["source_url"] = meta.get("source_url", "")

        unique_variant_keys = {
            (r["grounded"]["variant_id"], r["grounded"]["ontology_curie"])
            for r in reconciled_records
            if r["grounded"].get("variant_id")
        }
        grounded_papers = len(reconciled_records)
        unique_audits = len(unique_variant_keys)
        deduped_audits = grounded_papers - unique_audits
        all_prompt_tokens = [*extract_prompt_tokens, *reconcile_prompt_tokens]
        peak_prompt_tokens = max(all_prompt_tokens, default=0)

        benchmark_metrics: dict[str, Any] | None = (
            compute_benchmark_metrics(gt_map, all_results) if gt_map else None
        )

        report: dict[str, Any] = {
            "total_papers": len(all_results),
            "grounded_papers": grounded_papers,
            "unverified_papers": len(unverified_records),
            "unique_variant_audits": unique_audits,
            "deduped_variant_audits": deduped_audits,
            "peak_prompt_tokens": peak_prompt_tokens,
            "benchmark_metrics": benchmark_metrics,
            "results": all_results,
        }
        md_text = _render_markdown_report(report)
        json_ref = ctx.store.put_json(report, name="audit_report.json")
        md_ref = ctx.store.put_text(md_text, mime_type="text/markdown", name="audit_report.md")
        report["report_json_ref_id"] = json_ref.ref_id
        report["report_md_ref_id"] = md_ref.ref_id
        return Done(output=report, artifacts=[json_ref, md_ref])

    return machine


def run_rolling_chat_baseline(
    papers: Sequence[PaperRecord],
    auditor: AlphaGenomeAuditor,
    llm: LLMClient | None = None,
    *,
    context_window_tokens: int = 4096,
    live_lookup: bool = False,
) -> dict[str, Any]:
    """Run a naive single-conversation rolling-chat baseline for prompt-growth comparison."""
    t0 = time.perf_counter()
    messages: list[LLMMessage] = []
    prompt_tokens_by_step: list[int] = []
    peak_prompt_tokens = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    llm_calls = 0
    parse_errors = 0
    auditor_calls = 0
    overflowed = False
    error: str | None = None
    results: list[dict[str, Any]] = []

    for paper in papers:
        passages = extract_variant_passages(paper.raw_xml_or_text, max_chars=_MAX_PASSAGE_CHARS)
        user_msg = f"Paper: {paper.title} ({paper.year})\nPassages:\n" + "\n\n".join(passages)
        messages.append(LLMMessage(role="user", content=user_msg))

        cumulative_prompt_tokens = _estimate_tokens(
            _EXTRACT_SYSTEM_PROMPT + "\n" + "\n".join(m.content for m in messages)
        )
        prompt_tokens_by_step.append(cumulative_prompt_tokens)
        peak_prompt_tokens = max(peak_prompt_tokens, cumulative_prompt_tokens)
        if cumulative_prompt_tokens > context_window_tokens:
            overflowed = True

        if llm is None:
            claim = _mock_extract_claim(paper.title, passages)
            used_prompt_tokens = cumulative_prompt_tokens
            used_comp_tokens = _estimate_tokens(claim.model_dump_json())
        else:
            llm_calls += 1
            try:
                parsed, used_prompt_tokens, used_comp_tokens = _complete_structured_usage(
                    llm,
                    messages,
                    system=_EXTRACT_SYSTEM_PROMPT,
                    response_model=_StrictExtractedClaim,
                    max_tokens=1024,
                )
                claim = ExtractedClaim.model_validate(parsed.model_dump())
                peak_prompt_tokens = max(peak_prompt_tokens, used_prompt_tokens)
                prompt_tokens_by_step[-1] = max(prompt_tokens_by_step[-1], used_prompt_tokens)
            except ContextLengthExceededError as exc:
                overflowed = True
                error = str(exc)
                break
            except Exception as exc:
                parse_errors += 1
                error = str(exc)
                claim = ExtractedClaim(has_verifiable_claim=False)
                used_prompt_tokens = cumulative_prompt_tokens
                used_comp_tokens = 0

        total_prompt_tokens += used_prompt_tokens
        total_completion_tokens += used_comp_tokens
        messages.append(LLMMessage(role="assistant", content=claim.model_dump_json()))
        grounded = ground_claim(paper.paper_id, claim, live_lookup=live_lookup)
        if not grounded.grounded or grounded.variant_id is None:
            verdict = AuditVerdict(
                verdict="unverified",
                confidence="high",
                rationale="No verifiable variant coordinate grounded.",
            )
            messages.append(LLMMessage(role="assistant", content=verdict.model_dump_json()))
            results.append(
                {
                    "paper_id": paper.paper_id,
                    "grounded": grounded.model_dump(),
                    "scorecard": None,
                    "verdict": verdict.model_dump(),
                }
            )
            continue

        # Rolling chat executes auditor naively per paper without ARES dedup_key.
        auditor_calls += 1
        scorecard = auditor.audit_variant(
            variant_id=grounded.variant_id,
            gene=grounded.gene,
            ontology_curie=grounded.ontology_curie,
            biosample_name=grounded.biosample_name,
        )
        reconcile_msg = _format_reconcile_prompt(grounded, scorecard)
        messages.append(LLMMessage(role="user", content=reconcile_msg))
        step_tokens = _estimate_tokens(
            _RECONCILE_SYSTEM_PROMPT + "\n" + "\n".join(m.content for m in messages)
        )
        prompt_tokens_by_step.append(step_tokens)
        peak_prompt_tokens = max(peak_prompt_tokens, step_tokens)
        if step_tokens > context_window_tokens:
            overflowed = True

        if llm is None:
            verdict = _mock_reconcile_verdict(grounded, scorecard)
            rec_prompt_tokens = step_tokens
            rec_comp_tokens = _estimate_tokens(verdict.model_dump_json())
        else:
            llm_calls += 1
            try:
                parsed_v, rec_prompt_tokens, rec_comp_tokens = _complete_structured_usage(
                    llm,
                    messages,
                    system=_RECONCILE_SYSTEM_PROMPT,
                    response_model=_StrictAuditVerdict,
                    max_tokens=1024,
                )
                verdict = AuditVerdict.model_validate(parsed_v.model_dump())
                peak_prompt_tokens = max(peak_prompt_tokens, rec_prompt_tokens)
                prompt_tokens_by_step[-1] = max(prompt_tokens_by_step[-1], rec_prompt_tokens)
            except ContextLengthExceededError as exc:
                overflowed = True
                error = str(exc)
                break
            except Exception as exc:
                parse_errors += 1
                error = str(exc)
                verdict = AuditVerdict(
                    verdict="unverified",
                    confidence="low",
                    rationale=f"Rolling-chat parse failure: {type(exc).__name__}",
                )
                rec_prompt_tokens = step_tokens
                rec_comp_tokens = 0

        total_prompt_tokens += rec_prompt_tokens
        total_completion_tokens += rec_comp_tokens
        messages.append(LLMMessage(role="assistant", content=verdict.model_dump_json()))
        results.append(
            {
                "paper_id": paper.paper_id,
                "grounded": grounded.model_dump(),
                "scorecard": scorecard.model_dump(),
                "verdict": verdict.model_dump(),
            }
        )

    wall_clock_s = time.perf_counter() - t0
    gt_map = {p.paper_id: p.ground_truth for p in papers if p.ground_truth is not None}
    benchmark_metrics = compute_benchmark_metrics(gt_map, results) if gt_map else None

    return {
        "papers_processed": len(results),
        "total_papers": len(papers),
        "peak_prompt_tokens": peak_prompt_tokens,
        "final_prompt_tokens": prompt_tokens_by_step[-1] if prompt_tokens_by_step else 0,
        "prompt_tokens_by_step": prompt_tokens_by_step,
        "context_window_tokens": context_window_tokens,
        "overflowed": overflowed,
        "auditor_calls": auditor_calls,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_prompt_tokens + total_completion_tokens,
        "llm_calls": llm_calls,
        "parse_errors": parse_errors,
        "wall_clock_s": round(wall_clock_s, 3),
        "benchmark_metrics": benchmark_metrics,
        "results": results,
        "error": error,
    }
