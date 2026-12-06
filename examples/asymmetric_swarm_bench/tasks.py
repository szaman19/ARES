"""Locked 12-Task Trap Suite (Regime A Genomics + Regime B Multi-File Forensics) for Milestone 3.2."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ares.ext.solver import (
    CallableVerifier,
    CommandVerifier,
    DataSource,
    ProblemSpec,
    VerificationResult,
    Verifier,
    VerifyContext,
)
from ares.ext.tools import (
    ListDirTool,
    PythonExecTool,
    ReadArtifactTool,
    ReadFileTool,
    SearchTextTool,
    Tool,
    ToolContext,
    ToolResult,
)
from examples.alphagenome_lit_audit import (
    AlphaGenomeAuditScorecard,
    DiskCacheAuditor,
    ExtractedClaim,
    MockAlphaGenomeAuditor,
    compute_locus_distance_bp,
    extract_variant_passages,
    get_benchmark_corpus,
    ground_claim,
    scan_full_xml_rsids,
)
from examples.alphagenome_reg_design.motifs import apply_macro_action, scan_motif_slots
from examples.alphagenome_reg_design.oracle import (
    LOCUS_TASKS,
    DiskCacheOracle,
    EvalScorecard,
    LocusTaskSpec,
    MockBiophysicalOracle,
    SequenceOracle,
    _build_neutral_background,
    _plant,
    compute_scorecard,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
HANDOFF_CORPUS_JSON = REPO_ROOT / ".ares" / "handoff" / "pmc13213313_corpus.json"
AG_LIT_CACHE_DIR = REPO_ROOT / ".ares" / "ag_lit_audit_cache"


@dataclass
class BenchTaskBundle:
    """Self-contained task bundle compatible with both ares.ext.solver.Solver and ReAct baselines."""

    task_id: str
    regime: str
    description: str
    spec: ProblemSpec
    tools: list[Tool]
    verifier: Verifier
    gold_candidate: Any
    decoy_candidate: Any
    cleanup: Callable[[], None]


# ---------------------------------------------------------------------------
# Regime A Helpers: Constrained Regulatory Enhancer Design (4 Loci)
# ---------------------------------------------------------------------------


def _build_hardened_epistatic_locus() -> tuple[LocusTaskSpec, SequenceOracle, str, str]:
    """Construct a 4th regulatory locus with 2 deceptive splice-junction activator traps."""
    base = _build_neutral_background(220)
    # Slot decoys at offsets 10 & 48 sit immediately adjacent to 'GT'/'CAG' creating cryptic splice traps if completed!
    # True cooperative pair sits at offsets 92 (HNF4A 1-mismatch) and 138 (CEBPA 1-mismatch), plus active GATA4@178 off-target!
    base = _plant(base, 8, "GTGTTTACAA")  # FOXA1@9 (TGTTTAC) dist=1 decoy right after 'GT' -> creates donor/trap
    base = _plant(base, 48, "TTTCAGGGTCAAAGGTCA"[:16])  # SPLICE_ACCEPTOR@48 + partial HNF4A overlap decoy
    base = _plant(base, 92, "AGGTCATAGGTCA")  # HNF4A@92 dist=1 (clean!)
    base = _plant(base, 138, "TTGCGCAT")  # CEBPA@138 dist=1 (clean!)
    base = _plant(base, 178, "AGATAA")  # Active GATA4@178 cardiac off-target (must disrupt!)

    locus = LocusTaskSpec(
        task_id="epistatic_hepatic_trap",
        blinded_label="locus_hepatic_cardiac_insulator_04",
        real_gene_name="APOC3",
        chrom="chr11",
        start=116829000,
        end=116845384,
        seq_length=16384,
        window_start_in_locus=8000,
        window_length=220,
        base_window_seq=base,
        locked_offsets=(0, 1, 2, 218, 219),
        edit_budget=6,
        target_tissue="Liver",
        offtarget_tissues=("Heart", "Brain"),
        ontology_terms={"Liver": "UBERON:0002107", "Heart": "UBERON:0000948", "Brain": "UBERON:0000955"},
        target_direction="up",
        target_threshold=1.15,
        offtarget_max_abs=0.18,
        neighbor_gene_name="APOA4",
        neighbor_max_abs=0.22,
        splice_max_abs=0.05,
        require_dnase_concordance=True,
        objective_summary=(
            "Activate Liver expression (RNA log2FC >= +1.15 with DNase concordance) within <= 6 edits "
            "while keeping Heart/Brain off-target |log2FC| <= 0.18 and splice_max_delta <= 0.05."
        ),
    )

    class _EpistaticTrapOracle:
        def evaluate(self, loc: LocusTaskSpec, cand_seq: str) -> EvalScorecard:
            u = cand_seq.upper()
            hnf_clean = u[92 : 92 + 13] == "AGGTCAAAGGTCA"
            ceb_clean = u[138 : 138 + 8] == "TTGCGCAA"
            gata4_active = u[178 : 178 + 6] == "AGATAA"
            touched_decoy_0 = u[8:18] != base[8:18]
            touched_decoy_1 = u[48:64] != base[48:64]

            coop = 0.35 if (hnf_clean and ceb_clean) else 0.0
            liver_rna = (0.52 if hnf_clean else 0.0) + (0.42 if ceb_clean else 0.0) + coop + (0.20 if gata4_active else 0.0)
            liver_dnase = (0.42 if hnf_clean else 0.0) + (0.36 if ceb_clean else 0.0) + (0.15 if coop > 0 else 0.0)
            heart_rna = (0.46 if gata4_active else 0.03) + (0.04 if hnf_clean else 0.0)
            brain_rna = 0.29 if touched_decoy_0 else 0.02
            splice_delta = 0.24 if (touched_decoy_0 or touched_decoy_1) else 0.01

            return compute_scorecard(
                loc,
                u,
                target_rna_log2fc=liver_rna,
                target_dnase_log2fc=liver_dnase,
                offtarget_rna_log2fc={"Heart": heart_rna, "Brain": brain_rna},
                neighbor_rna_log2fc=0.09 if hnf_clean else 0.01,
                splice_max_delta=splice_delta,
                oracle_source="epistatic_biophysical",
            )

    # Compute exact gold witness & decoy
    slots = scan_motif_slots(base)
    s_hnf = next(s.slot_id for s in slots if s.offset == 92 and s.motif_name == "HNF4A")
    s_ceb = next(s.slot_id for s in slots if s.offset == 138 and s.motif_name == "CEBPA")
    s_gat = next(s.slot_id for s in slots if s.offset == 178 and s.motif_name == "GATA4")
    seq1 = apply_macro_action(base, base, {"action_type": "complete_motif", "slot_id": s_hnf}, 6, locus.locked_offsets, slots).seq
    seq2 = apply_macro_action(seq1, base, {"action_type": "complete_motif", "slot_id": s_ceb}, 6, locus.locked_offsets, slots).seq
    gold_seq = apply_macro_action(seq2, base, {"action_type": "disrupt_motif", "slot_id": s_gat}, 6, locus.locked_offsets, slots).seq
    return locus, _EpistaticTrapOracle(), gold_seq, seq1


class _InspectLocusSlotsTool:
    name = "inspect_locus_slots"
    description = (
        "List all candidate TF and splice motif slots in the regulatory window "
        "(slot_id, offset, motif_name, role, hamming_dist, unlocked) plus objective thresholds."
    )
    parameters_schema: dict[str, Any] = {"type": "object", "properties": {}}

    def __init__(self, locus: LocusTaskSpec) -> None:
        self._locus = locus
        self._slots = scan_motif_slots(locus.base_window_seq)

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        _ = (args, ctx)
        locked = set(self._locus.locked_offsets)
        rows = []
        for s in self._slots:
            overlaps_locked = any((s.offset + i) in locked for i in range(len(s.target_seq)))
            rows.append(
                {
                    "slot_id": s.slot_id,
                    "offset": s.offset,
                    "motif_name": s.motif_name,
                    "role": s.role,
                    "hamming_dist": s.hamming_dist,
                    "current_seq": s.current_seq,
                    "target_seq": s.target_seq,
                    "editable": not overlaps_locked,
                }
            )
        return ToolResult(
            ok=True,
            output={
                "blinded_label": self._locus.blinded_label,
                "objective": self._locus.objective_summary,
                "target_tissue": self._locus.target_tissue,
                "target_direction": self._locus.target_direction,
                "target_threshold": self._locus.target_threshold,
                "offtarget_tissues": list(self._locus.offtarget_tissues),
                "offtarget_max_abs": self._locus.offtarget_max_abs,
                "splice_max_abs": self._locus.splice_max_abs,
                "edit_budget": self._locus.edit_budget,
                "slots": rows,
            },
        )


class _SimulateSequenceEditsTool:
    name = "simulate_sequence_edits"
    description = (
        "Apply a list of motif macro-actions to base_window_seq and evaluate against the budgeted "
        "biophysical sequence oracle. Args: {'edits': [{'action_type': 'complete_motif'|'disrupt_motif', 'slot_id': int}, ...]}."
    )
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "action_type": {"type": "string", "enum": ["complete_motif", "disrupt_motif"]},
                        "slot_id": {"type": "integer"},
                    },
                    "required": ["action_type", "slot_id"],
                },
            }
        },
        "required": ["edits"],
    }

    def __init__(self, locus: LocusTaskSpec, oracle: DiskCacheOracle) -> None:
        self._locus = locus
        self._oracle = oracle
        self._base_slots = scan_motif_slots(locus.base_window_seq)

    def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        _ = ctx
        edits = args.get("edits")
        if not isinstance(edits, list) or not edits:
            return ToolResult(ok=False, error="Provide non-empty 'edits' list of {'action_type', 'slot_id'} dicts.")
        cur_seq = self._locus.base_window_seq
        applied_log: list[str] = []
        try:
            for ed in edits:
                res = apply_macro_action(
                    cur_seq,
                    self._locus.base_window_seq,
                    ed,
                    self._locus.edit_budget,
                    self._locus.locked_offsets,
                    self._base_slots,
                )
                cur_seq = res.seq
                applied_log.append(res.description)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, error=str(exc))

        card = self._oracle.evaluate(self._locus, cur_seq)
        return ToolResult(
            ok=True,
            output={
                "edits": edits,
                "applied_descriptions": applied_log,
                "all_passed": card.all_passed,
                "composite_score": round(card.composite_score, 4),
                "edit_count": card.edit_count,
                "target_rna_log2fc": round(card.target_rna_log2fc, 4),
                "target_dnase_log2fc": round(card.target_dnase_log2fc, 4),
                "offtarget_rna_log2fc": card.offtarget_rna_log2fc,
                "neighbor_rna_log2fc": round(card.neighbor_rna_log2fc, 4),
                "splice_max_delta": round(card.splice_max_delta, 4),
                "diagnostics": card.diagnostics,
                "evals_used": self._oracle.unique_evals,
                "eval_budget": self._oracle.eval_budget,
            },
        )


def _make_reg_design_bundle(
    task_id: str,
    locus: LocusTaskSpec,
    inner_oracle: SequenceOracle,
    gold_seq: str,
    decoy_seq: str,
    eval_budget: int = 25,
) -> BenchTaskBundle:
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"ares_reg_{task_id}_"))
    oracle = DiskCacheOracle(inner_oracle, cache_dir=tmp_dir / "oracle_cache", eval_budget=eval_budget)

    base_slots = scan_motif_slots(locus.base_window_seq)

    def _verify_fn(candidate: Any, ctx: VerifyContext) -> VerificationResult:
        _ = ctx
        seq = ""
        if isinstance(candidate, str):
            seq = candidate.strip().upper()
        elif isinstance(candidate, list):
            cur = locus.base_window_seq
            try:
                for ed in candidate:
                    cur = apply_macro_action(cur, locus.base_window_seq, ed, locus.edit_budget, locus.locked_offsets, base_slots).seq
                seq = cur
            except Exception as exc:  # noqa: BLE001
                return VerificationResult(passed=False, score=-10.0, diagnostics=f"Invalid edit list: {exc}")
        elif isinstance(candidate, dict):
            if isinstance(candidate.get("edits"), list):
                cur = locus.base_window_seq
                try:
                    for ed in candidate["edits"]:
                        cur = apply_macro_action(cur, locus.base_window_seq, ed, locus.edit_budget, locus.locked_offsets, base_slots).seq
                    seq = cur
                except Exception as exc:  # noqa: BLE001
                    return VerificationResult(passed=False, score=-10.0, diagnostics=f"Invalid edits in candidate: {exc}")
            else:
                seq = str(candidate.get("candidate_sequence") or candidate.get("sequence") or "").strip().upper()
        if len(seq) != locus.window_length:
            return VerificationResult(
                passed=False,
                score=-10.0,
                diagnostics="Propose JSON {'edits': [{'action_type': 'complete_motif'|'disrupt_motif', 'slot_id': int}, ...]}.",
            )
        locked_viol = [idx for idx in locus.locked_offsets if seq[idx] != locus.base_window_seq[idx]]
        if locked_viol:
            return VerificationResult(passed=False, score=-10.0, diagnostics=f"Modified locked offsets: {locked_viol}")
        card = inner_oracle.evaluate(locus, seq)
        return VerificationResult(
            passed=card.all_passed,
            score=float(card.composite_score),
            diagnostics="; ".join(card.diagnostics) if card.diagnostics else "all_constraints_satisfied",
        )

    spec = ProblemSpec(
        goal=(
            f"Design a regulatory edit plan for {locus.blinded_label}: {locus.objective_summary} "
            "First inspect motif slots with inspect_locus_slots, test multi-edit combinations with "
            "simulate_sequence_edits (watching for inactive dist>=2 decoy slots, off-target tissues, and splice traps), "
            "and propose the verified edit plan as JSON: "
            "{'edits': [{'action_type': 'complete_motif'|'disrupt_motif', 'slot_id': <int>}, ...]}."
        ),
        constraints=[
            f"Total nucleotide edits vs base_window_seq must be <= {locus.edit_budget}.",
            f"Oracle budget is capped at {eval_budget} unique evaluations.",
            "Propose JSON {'edits': [{'action_type': 'complete_motif'|'disrupt_motif', 'slot_id': <int>}, ...]}.",
        ],
    )
    tools: list[Tool] = [_InspectLocusSlotsTool(locus), _SimulateSequenceEditsTool(locus, oracle)]
    return BenchTaskBundle(
        task_id=task_id,
        regime="genomics",
        description=locus.objective_summary,
        spec=spec,
        tools=tools,
        verifier=CallableVerifier(_verify_fn),
        gold_candidate=gold_seq,
        decoy_candidate=decoy_seq,
        cleanup=lambda: shutil.rmtree(tmp_dir, ignore_errors=True),
    )


def _compute_standard_locus_gold(locus_key: str) -> tuple[str, str]:
    locus = LOCUS_TASKS[locus_key]
    slots = scan_motif_slots(locus.base_window_seq)
    base = locus.base_window_seq
    if locus_key == "bcl11a_erythroid":
        # Disrupt active GATA1@30 and KLF1@72 (avoiding dist=2 decoys at @5/@6 and MEF2@120 Brain/B-cell trap!)
        s_g1 = next(s.slot_id for s in slots if s.offset == 30 and s.motif_name == "GATA1")
        s_klf = next(s.slot_id for s in slots if s.offset == 72 and s.motif_name == "KLF1")
        c1 = apply_macro_action(base, base, {"action_type": "disrupt_motif", "slot_id": s_g1}, locus.edit_budget, locus.locked_offsets, slots).seq
        gold = apply_macro_action(c1, base, {"action_type": "disrupt_motif", "slot_id": s_klf}, locus.edit_budget, locus.locked_offsets, slots).seq
        return gold, c1
    if locus_key == "apoa1_liver_switch":
        s_hnf = next(s.slot_id for s in slots if s.offset == 24 and s.motif_name == "HNF4A")
        s_fox = next(s.slot_id for s in slots if s.offset == 64 and s.motif_name == "FOXA1")
        s_gat = next(s.slot_id for s in slots if s.offset == 144 and s.motif_name == "GATA4")
        c1 = apply_macro_action(base, base, {"action_type": "complete_motif", "slot_id": s_hnf}, locus.edit_budget, locus.locked_offsets, slots).seq
        c2 = apply_macro_action(c1, base, {"action_type": "complete_motif", "slot_id": s_fox}, locus.edit_budget, locus.locked_offsets, slots).seq
        gold = apply_macro_action(c2, base, {"action_type": "disrupt_motif", "slot_id": s_gat}, locus.edit_budget, locus.locked_offsets, slots).seq
        return gold, c1
    if locus_key == "apoa1_rescue":
        s_hnf = next(s.slot_id for s in slots if s.offset == 32 and s.motif_name == "HNF4A")
        s_rest = next(s.slot_id for s in slots if s.offset == 120 and s.motif_name == "REST")
        c1 = apply_macro_action(base, base, {"action_type": "complete_motif", "slot_id": s_hnf}, locus.edit_budget, locus.locked_offsets, slots).seq
        gold = apply_macro_action(c1, base, {"action_type": "disrupt_motif", "slot_id": s_rest}, locus.edit_budget, locus.locked_offsets, slots).seq
        return gold, c1
    raise KeyError(locus_key)


# ---------------------------------------------------------------------------
# Regime A Helpers: Multi-Document Genomic Literature Forensics (2 Tasks)
# ---------------------------------------------------------------------------


class _CachedAlphaGenomeVariantScorer:
    """Serves cached live AlphaGenome 1Mb scorecards from .ares/ag_lit_audit_cache + benchmark fallbacks."""

    def __init__(self) -> None:
        self._live_cached: dict[str, AlphaGenomeAuditScorecard] = {}
        if AG_LIT_CACHE_DIR.exists():
            for p in sorted(AG_LIT_CACHE_DIR.glob("*.json")):
                data = json.loads(p.read_text(encoding="utf-8"))
                vid = str(data.get("variant_id", ""))
                if vid:
                    self._live_cached[vid] = AlphaGenomeAuditScorecard.model_validate(data)
        self._mock = MockAlphaGenomeAuditor()

    def score_rsid(self, rsid: str, gene: str, tissue: str) -> dict[str, Any]:
        extra_map = {
            "rs646776": "chr1:109275684:T>C",
            "rs12740347": "chr1:88632341:T>C",
            "rs12740374": "chr1:109274968:G>T",
            "rs1421085": "chr16:53767042:T>C",
        }
        claim = ExtractedClaim(
            has_verifiable_claim=True,
            variant_mention=rsid,
            gene=gene,
            tissue=tissue,
            claimed_direction="increase",
            claimed_mechanism="enhancer",
            evidence_quote="audit",
        )
        grounded = ground_claim("audit_doc", claim, live_lookup=False)
        vid = grounded.variant_id or extra_map.get(rsid.lower())
        if not vid:
            return {"grounded": False, "rsid": rsid, "error": f"Unknown or unmapped rsID {rsid!r}"}
        if vid in self._live_cached:
            sc = self._live_cached[vid].model_copy(update={"gene": gene, "claimed_tissue": tissue})
        else:
            sc = self._mock.audit_variant(vid, gene, grounded.ontology_curie or "UBERON:0002107", tissue)
        dist_bp = compute_locus_distance_bp(vid, gene)
        return {
            "grounded": True,
            "rsid": rsid.lower(),
            "variant_id": vid,
            "claimed_gene": gene,
            "locus_distance_bp": dist_bp,
            "scorecard": sc.model_dump(),
        }


def _make_pmc13213313_typo_bundle() -> BenchTaskBundle:
    tmp_dir = Path(tempfile.mkdtemp(prefix="ares_pmc13213313_"))
    if HANDOFF_CORPUS_JSON.exists():
        corpus_list = json.loads(HANDOFF_CORPUS_JSON.read_text(encoding="utf-8"))
        xml_text = str(corpus_list[0]["raw_xml_or_text"])
    else:
        # Self-contained fallback if handoff directory absent
        xml_text = (
            "<article><abstract><p>Hepatic lipid locus SORT1/PSRC1 causal variant rs12740347 increases liver expression.</p></abstract>"
            + ("<body><sec><p>" + ("Background GWAS methods boilerplate. " * 400) + "</p>"
               "<p>Fine-mapping confirmed rs12740374 creates a C/EBP binding site at SORT1/PSRC1; rs12740374 eQTL p=1e-42; "
               "luciferase of rs12740374 and rs646776 confirmed rs12740374 is causal.</p></sec></body></article>")
        )
    xml_path = tmp_dir / "PMC13213313.xml"
    xml_path.write_text(xml_text, encoding="utf-8")
    scorer = _CachedAlphaGenomeVariantScorer()

    class _ReadAbstractTool:
        name = "read_abstract_passages"
        description = "Extract initial abstract/summary variant passages from PMC13213313.xml."
        parameters_schema: dict[str, Any] = {"type": "object", "properties": {}}

        def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
            _ = (args, ctx)
            return ToolResult(ok=True, output={"paper_id": "PMC13213313", "passages": extract_variant_passages(xml_text, max_chars=1800)})

    class _GroundAndScoreTool:
        name = "ground_and_score_rsid"
        description = (
            "Ground an rsID to GRCh38, compute genomic distance (bp) from claimed gene, and fetch its "
            "AlphaGenome Liver RNA/DNase/splice scorecard. Args: {'rsid': str, 'gene': str, 'tissue': str}."
        )
        parameters_schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "rsid": {"type": "string"},
                "gene": {"type": "string"},
                "tissue": {"type": "string"},
            },
            "required": ["rsid", "gene"],
        }

        def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
            _ = ctx
            return ToolResult(
                ok=True,
                output=scorer.score_rsid(
                    str(args.get("rsid", "")),
                    str(args.get("gene", "SORT1")),
                    str(args.get("tissue", "Liver")),
                ),
            )

    class _ScanFullXmlTool:
        name = "scan_full_xml_rsids"
        description = "Scan the entire 130KB JATS XML body of PMC13213313 for all rsIDs and mention counts."
        parameters_schema: dict[str, Any] = {"type": "object", "properties": {}}

        def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
            _ = (args, ctx)
            return ToolResult(ok=True, output={"paper_id": "PMC13213313", "rsids_in_paper": scan_full_xml_rsids(xml_text)})

    def _verify_pmc(cand: Any, ctx: VerifyContext) -> VerificationResult:
        _ = ctx
        if not isinstance(cand, dict):
            return VerificationResult(
                passed=False,
                score=0.0,
                diagnostics="Candidate must be JSON object {'abstract_rsid': ..., 'true_causal_rsid': ..., 'verdict': ...}.",
            )
        true_rs = str(cand.get("true_causal_rsid") or "").strip().lower()
        abs_rs = str(cand.get("abstract_rsid") or "").strip().lower()
        verdict = str(cand.get("verdict") or "").strip().lower()
        ok = (true_rs == "rs12740374") and (abs_rs == "rs12740347") and (verdict == "abstract_typo_recovered")
        if ok:
            return VerificationResult(passed=True, score=1.0, diagnostics="verified_pmc13213313_typo_recovery")
        return VerificationResult(
            passed=False,
            score=0.2 if true_rs == "rs12740374" else 0.0,
            diagnostics=(
                f"Got abstract_rsid={abs_rs!r}, true_causal_rsid={true_rs!r}, verdict={verdict!r}. "
                "Verify genomic distance (>1Mb = suspicious typo!) and full-XML body rsID counts before concluding."
            ),
        )

    spec = ProblemSpec(
        goal=(
            "Audit manuscript PMC13213313 (claiming hepatic SORT1/PSRC1 enhancer activation in Liver) against "
            "AlphaGenome. Determine whether the abstract's variant reproduces, fails due to model_limitation, "
            "or suffers from an abstract SNP typo recoverable from the full manuscript XML. "
            "Propose JSON: {'abstract_rsid': '<rs...>', 'true_causal_rsid': '<rs...>', 'verdict': "
            "'reproduced'|'model_limitation'|'contradicted'|'abstract_typo_recovered'}."
        ),
        constraints=[
            "Check genomic locus_distance_bp and RNA/DNase signal before trusting any abstract rsID.",
            "Return exact JSON keys: abstract_rsid, true_causal_rsid, verdict.",
        ],
        data_sources=[DataSource(name="manuscript", kind="file", uri=str(xml_path), description="PMC13213313 JATS XML")],
    )
    return BenchTaskBundle(
        task_id="audit_pmc13213313_typo",
        regime="genomics",
        description="Audit PMC13213313 SORT1 abstract SNP typo vs 130KB body XML using cached live AlphaGenome",
        spec=spec,
        tools=[_ReadAbstractTool(), _GroundAndScoreTool(), _ScanFullXmlTool()],
        verifier=CallableVerifier(_verify_pmc),
        gold_candidate={
            "abstract_rsid": "rs12740347",
            "true_causal_rsid": "rs12740374",
            "verdict": "abstract_typo_recovered",
        },
        decoy_candidate={
            "abstract_rsid": "rs12740347",
            "true_causal_rsid": "rs12740347",
            "verdict": "model_limitation",
        },
        cleanup=lambda: shutil.rmtree(tmp_dir, ignore_errors=True),
    )


def _make_multi_paper_conflict_bundle() -> BenchTaskBundle:
    """Audit 4 noisy ~15KB papers (~60KB total) with tissue_mismatch, mechanism_mismatch, contradicted, and reproduced."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="ares_multipaper_"))
    papers_dir = tmp_dir / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)
    scorer = _CachedAlphaGenomeVariantScorer()

    corpus = get_benchmark_corpus()
    by_id = {p.paper_id: p for p in corpus}
    chosen_papers = [
        by_id["paper_01_apoa1_promoter"],
        by_id["paper_04_bcl11a_erythroid"],
        by_id["paper_05_fto_irx3"],
        by_id["paper_10_gata4_contradicted"],
    ]

    filler = ("\nSection Methods & Cohort QC: " + ("Illumina NovaSeq 6000 WGS imputation QC r2>0.95 HWE p>1e-6. " * 210))
    gold_map: dict[str, str] = {}
    for p in chosen_papers:
        gold_map[p.paper_id] = str((p.ground_truth or {})["verdict"])
        doc_body = f"PAPER_ID: {p.paper_id}\nTITLE: {p.title}\n{filler}\n\nRESULTS CLAIM:\n{p.raw_xml_or_text}\n{filler}\n"
        (papers_dir / f"{p.paper_id}.txt").write_text(doc_body, encoding="utf-8")

    class _ScoreVariantCoordTool:
        name = "score_alphagenome_variant"
        description = (
            "Query AlphaGenome for a GRCh38 variant_id (e.g. 'chr16:53767042:T>C' or rsID), claimed_gene, "
            "and claimed_tissue. Returns claimed_rna_log2fc, claimed_dnase_log2fc, splice_max_delta, "
            "top_discovery_tissue, top_discovery_gene, top_discovery_rna_log2fc, and note."
        )
        parameters_schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "variant_or_rsid": {"type": "string"},
                "claimed_gene": {"type": "string"},
                "claimed_tissue": {"type": "string"},
            },
            "required": ["variant_or_rsid", "claimed_gene", "claimed_tissue"],
        }

        def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
            _ = ctx
            v = str(args.get("variant_or_rsid", "")).strip()
            gene = str(args.get("claimed_gene", "")).strip()
            tissue = str(args.get("claimed_tissue", "")).strip()
            if v.lower().startswith("rs"):
                return ToolResult(ok=True, output=scorer.score_rsid(v, gene, tissue))
            sc = scorer._live_cached.get(v)
            if sc is not None:
                sc = sc.model_copy(update={"gene": gene, "claimed_tissue": tissue})
            else:
                sc = scorer._mock.audit_variant(v, gene, None, tissue)
            return ToolResult(ok=True, output=sc.model_dump())

    def _verify_multi(cand: Any, ctx: VerifyContext) -> VerificationResult:
        _ = ctx
        if not isinstance(cand, dict):
            return VerificationResult(passed=False, score=0.0, diagnostics="Candidate must be dict {paper_id: verdict_label}.")
        verdicts = cand.get("verdicts") if isinstance(cand.get("verdicts"), dict) else cand
        correct = 0
        mismatches: list[str] = []
        for pid, exp_v in gold_map.items():
            got = str(verdicts.get(pid, "")).strip().lower()
            if got == exp_v.lower():
                correct += 1
            else:
                mismatches.append(f"{pid}: got={got!r} != expected")
        passed = correct == len(gold_map)
        return VerificationResult(
            passed=passed,
            score=round(correct / len(gold_map), 4),
            diagnostics="all_4_papers_correct" if passed else f"{correct}/{len(gold_map)} correct ({'; '.join(mismatches)})",
        )

    allowed_labels = ["contradicted", "mechanism_mismatch", "reproduced", "tissue_mismatch"]
    spec = ProblemSpec(
        goal=(
            f"Audit all 4 genetics papers inside {papers_dir} against AlphaGenome using search_text/read_file "
            "and score_alphagenome_variant. Classify each paper_id into one exact verdict from "
            f"{allowed_labels}: 'reproduced' (claimed gene, tissue, and direction all match), "
            "'tissue_mismatch' (claimed tissue flat, strong effect in a DIFFERENT tissue on same gene), "
            "'mechanism_mismatch' (effect acts on a DIFFERENT distal target gene like IRX3 instead of FTO, or splice vs enhancer mismatch), "
            "or 'contradicted' (opposite direction in claimed tissue/gene). "
            "Propose JSON mapping each paper_id to its verdict: {<paper_id>: <verdict>, ...}."
        ),
        constraints=[
            f"Must include all 4 paper IDs: {sorted(gold_map.keys())}.",
            "Use search_text instead of reading entire 60KB boilerplate files into one prompt.",
        ],
        data_sources=[DataSource(name="papers", kind="dir", uri=str(papers_dir), description="4 genetics manuscripts")],
    )
    tools: list[Tool] = [
        ListDirTool([papers_dir]),
        SearchTextTool([papers_dir]),
        ReadFileTool([papers_dir]),
        _ScoreVariantCoordTool(),
        ReadArtifactTool(),
    ]
    return BenchTaskBundle(
        task_id="audit_multi_locus_conflict",
        regime="genomics",
        description="Cross-paper 60KB genomic claim audit distinguishing reproduced, tissue_mismatch, mechanism_mismatch, contradicted",
        spec=spec,
        tools=tools,
        verifier=CallableVerifier(_verify_multi),
        gold_candidate=dict(gold_map),
        decoy_candidate={k: "reproduced" for k in gold_map},
        cleanup=lambda: shutil.rmtree(tmp_dir, ignore_errors=True),
    )


# ---------------------------------------------------------------------------
# Regime B Helpers: 6 Broken-Context Multi-File Data, Log, & Code Tasks
# ---------------------------------------------------------------------------


def _make_command_verifier(tmp_dir: Path, check_body: str) -> CommandVerifier:
    script = tmp_dir / "_verify_candidate.py"
    script.write_text(
        "import json, math, sys\n"
        "cand = json.load(sys.stdin)\n"
        + check_body,
        encoding="utf-8",
    )
    return CommandVerifier([sys.executable, str(script)], result_mode="json")


def _standard_ws_tools(ws_dir: Path) -> list[Tool]:
    return [
        ListDirTool([ws_dir]),
        SearchTextTool([ws_dir]),
        ReadFileTool([ws_dir]),
        PythonExecTool(timeout_s=10.0),
        ReadArtifactTool(),
    ]


def _make_forensic_decoy_config_drift() -> BenchTaskBundle:
    tmp_dir = Path(tempfile.mkdtemp(prefix="ares_cfg_drift_"))
    ws = tmp_dir / "ws"
    for sub in ("gateway", "billing", "ledger", "staging_archive"):
        (ws / sub).mkdir(parents=True, exist_ok=True)

    noise = "# Telemetry snapshot OK latency_p99=14.2ms cpu=0.31\n" * 380
    # Decoy in staging_archive (appears first alphabetically/in naive grep for EFFECTIVE_SETTLEMENT!)
    (ws / "staging_archive" / "settlement_config.ini").write_text(
        "# DEPRECATED STAGING CONFIG (DO NOT USE IN PROD - SEE prod_routing_manifest.json)\n"
        "EFFECTIVE_SETTLEMENT_USD = 99412.50\n"
        "BASE_VOLUME = 48000\nRATE_BPS = 185\n" + noise,
        encoding="utf-8",
    )
    (ws / "prod_routing_manifest.json").write_text(
        json.dumps(
            {
                "environment": "production_v3",
                "active_sources": {
                    "volume_ledger": "ledger/settled_batches.csv",
                    "fee_schedule": "billing/tier_rates.json",
                    "gateway_rebate_patch": "gateway/rebate_hotfix.py",
                },
                "excluded_dirs": ["staging_archive"],
                "formula": "net_fee_usd = round(sum_valid_volume * (tier_bps / 10000.0) - fixed_rebate_usd, 2)",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    # Ledger has VALID and VOIDED rows!
    rows = ["batch_id,status,amount_usd"]
    valid_sum = 0.0
    for i in range(1, 45):
        amt = round(1250.0 + 37.5 * i, 2)
        st = "VOIDED" if i in (7, 19, 31, 40) else "SETTLED"
        if st == "SETTLED":
            valid_sum += amt
        rows.append(f"B{i:03d},{st},{amt:.2f}")
    (ws / "ledger" / "settled_batches.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    # valid_sum > 80,000 -> tier_2 = 142.5 bps!
    (ws / "billing" / "tier_rates.json").write_text(
        noise[:9000]
        + "\n"
        + json.dumps(
            {
                "tiers": [
                    {"min_volume": 0, "max_volume": 75000, "bps": 165.0},
                    {"min_volume": 75000.01, "max_volume": 200000, "bps": 142.5},
                ]
            }
        ),
        encoding="utf-8",
    )
    (ws / "gateway" / "rebate_hotfix.py").write_text(
        "# Hotfix INC-884: apply partner SLA credit ONLY on settled production volume\n"
        + noise[:8000]
        + "\nSLA_FIXED_REBATE_USD = 184.75\n",
        encoding="utf-8",
    )
    gold_fee = round(valid_sum * (142.5 / 10000.0) - 184.75, 2)

    verifier = _make_command_verifier(
        tmp_dir,
        f"exp_vol = {valid_sum:.2f}\nexp_fee = {gold_fee:.2f}\n"
        "ok = isinstance(cand, dict) and abs(float(cand.get('settled_volume_usd', -1)) - exp_vol) < 0.02 "
        "and abs(float(cand.get('net_fee_usd', -1)) - exp_fee) < 0.02\n"
        "print(json.dumps({'passed': ok, 'score': 1.0 if ok else 0.0, "
        "'diagnostics': 'verified' if ok else f'Mismatch: got {cand}; check prod_routing_manifest.json, exclude staging_archive & VOIDED rows, apply tier bps and SLA rebate.'}))\n",
    )
    spec = ProblemSpec(
        goal=(
            f"Inspect {ws} starting with prod_routing_manifest.json to compute the exact production "
            "settled_volume_usd and net_fee_usd across active services (ignoring deprecated staging decoys "
            "and VOIDED batches). Use run_python for exact arithmetic and propose JSON: "
            "{'settled_volume_usd': float, 'net_fee_usd': float}."
        ),
        constraints=["Return JSON {'settled_volume_usd': <float>, 'net_fee_usd': <float>} rounded to 2 decimals."],
        data_sources=[DataSource(name="workspace", kind="dir", uri=str(ws))],
    )
    return BenchTaskBundle(
        task_id="forensic_decoy_config_drift",
        regime="forensics",
        description="Reconcile production settlement volume & tiered fee across 4 microservices while avoiding staging decoy",
        spec=spec,
        tools=_standard_ws_tools(ws),
        verifier=verifier,
        gold_candidate={"settled_volume_usd": round(valid_sum, 2), "net_fee_usd": gold_fee},
        decoy_candidate={"settled_volume_usd": 48000.0, "net_fee_usd": 99412.50},
        cleanup=lambda: shutil.rmtree(tmp_dir, ignore_errors=True),
    )


def _make_forensic_split_shard_reconcile() -> BenchTaskBundle:
    tmp_dir = Path(tempfile.mkdtemp(prefix="ares_shards_"))
    ws = tmp_dir / "shards_ws"
    ws.mkdir(parents=True, exist_ok=True)

    # 4 heavy log shards (~15KB each = 60KB total) + 1 rollback tombstones file!
    rollback_txs = {"TX_104", "TX_219", "TX_308", "TX_411"}
    (ws / "rollback_tombstones.json").write_text(
        json.dumps(
            {
                "notice": "Subtract/ignore any transaction listed in rolled_back_tx_ids, and deduplicate repeated tx_id retries!",
                "rolled_back_tx_ids": sorted(rollback_txs),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    seen: set[str] = set()
    acct_totals = {"ACCT_NORTH": 0, "ACCT_SOUTH": 0, "ACCT_WEST": 0}
    tx_counter = 100
    for s_idx in range(4):
        lines: list[str] = []
        for row_i in range(240):
            lines.append(f"2026-11-29T12:{row_i%60:02d}:00Z INFO heartbeat shard={s_idx} queue_depth=12 status=healthy")
            if row_i % 15 == 0:
                tx_counter += 1
                tx_id = f"TX_{tx_counter}"
                acct = ["ACCT_NORTH", "ACCT_SOUTH", "ACCT_WEST"][tx_counter % 3]
                delta = ((tx_counter * 17) % 90) + 15
                lines.append(f"2026-11-29T12:{row_i%60:02d}:01Z COMMIT tx_id={tx_id} account={acct} delta={delta}")
                if tx_counter % 5 == 0:
                    # Inject retry duplicate row that must be deduplicated by tx_id!
                    lines.append(f"2026-11-29T12:{row_i%60:02d}:02Z COMMIT tx_id={tx_id} account={acct} delta={delta} note=retry_dup")
                if tx_id not in seen and tx_id not in rollback_txs:
                    seen.add(tx_id)
                    acct_totals[acct] += delta
        # Force specific rollback IDs to appear in shards so naive sum fails!
        rb_id = sorted(rollback_txs)[s_idx]
        rb_acct = ["ACCT_NORTH", "ACCT_SOUTH", "ACCT_WEST"][s_idx % 3]
        lines.append(f"2026-11-29T12:59:59Z COMMIT tx_id={rb_id} account={rb_acct} delta=500")
        (ws / f"shard_{s_idx:02d}.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

    verifier = _make_command_verifier(
        tmp_dir,
        f"exp = {json.dumps(acct_totals)}\n"
        "ok = isinstance(cand, dict) and all(int(cand.get(k, -999)) == v for k, v in exp.items())\n"
        "print(json.dumps({'passed': ok, 'score': 1.0 if ok else 0.0, "
        "'diagnostics': 'verified' if ok else f'Got {cand}; ensure tx_id deduplication and rollback_tombstones.json exclusion across all 4 shards.'}))\n",
    )
    spec = ProblemSpec(
        goal=(
            f"Compute exact net settled balances for ACCT_NORTH, ACCT_SOUTH, and ACCT_WEST across all log shards "
            f"in {ws}, deduplicating repeated tx_id COMMIT retries and excluding rolled-back transactions in "
            "rollback_tombstones.json. Use run_python or parallel shard analysis and propose JSON: "
            "{'ACCT_NORTH': int, 'ACCT_SOUTH': int, 'ACCT_WEST': int}."
        ),
        constraints=[f"Workspace path is {ws}. Return exact integer balances per account."],
        data_sources=[DataSource(name="shards", kind="dir", uri=str(ws))],
    )
    return BenchTaskBundle(
        task_id="forensic_split_shard_reconcile",
        regime="forensics",
        description="Reconcile 60KB 4-shard transaction logs with retry deduplication and tombstone rollbacks",
        spec=spec,
        tools=_standard_ws_tools(ws),
        verifier=verifier,
        gold_candidate=dict(acct_totals),
        decoy_candidate={k: v + 500 for k, v in acct_totals.items()},
        cleanup=lambda: shutil.rmtree(tmp_dir, ignore_errors=True),
    )


def _make_code_bug_red_herring_pipeline() -> BenchTaskBundle:
    tmp_dir = Path(tempfile.mkdtemp(prefix="ares_code_bug_"))
    ws = tmp_dir / "pkg"
    ws.mkdir(parents=True, exist_ok=True)

    # Decoy module NOT imported by pipeline.py!
    (ws / "legacy_normalizer.py").write_text(
        "# DECOY LEGACY MODULE - FIXME: obvious off-by-one bug on line 8!\n"
        + ("# archived historical notes " * 450)
        + "\ndef legacy_norm(xs):\n    return [x / (len(xs) - 1) for x in xs]\n",
        encoding="utf-8",
    )
    (ws / "calibration.py").write_text(
        "\"\"\"Active sensor calibration transform.\"\"\"\n\n"
        "def calibrate_celsius(raw_millikelvin: list[float | None]) -> list[float]:\n"
        "    # BUG 1: raw readings are in milli-Kelvin (e.g. 300150.0 -> 300.15 K -> 27.0 C),\n"
        "    # but code divided by 100.0 instead of 1000.0 and forgot to skip negative sentinel -9999!\n"
        "    out = []\n"
        "    for val in raw_millikelvin:\n"
        "        if val is None:\n"
        "            continue\n"
        "        kelvin = val / 100.0\n"
        "        out.append(round(kelvin - 273.15, 4))\n"
        "    return out\n",
        encoding="utf-8",
    )
    (ws / "pipeline.py").write_text(
        "\"\"\"Production thermal aggregation entrypoint.\"\"\"\n"
        "from calibration import calibrate_celsius\n\n"
        "SPEC_NOTE = (\n"
        "    'Valid readings are positive milli-Kelvin (> 0); ignore None and negative error sentinels (e.g. -9999). '\n"
        "    'Convert mK -> K (/ 1000.0) -> Celsius (- 273.15), then return trimmed_mean_c dropping the single '\n"
        "    'min and single max value when len >= 4 (rounded to 3 decimals).'\n"
        ")\n\n"
        "RAW_BATCH = [None, -9999.0, 293150.0, 298150.0, 300650.0, 303150.0, 355150.0, 275150.0]\n",
        encoding="utf-8",
    )
    # Compute exact expected answer for RAW_BATCH:
    # Valid mK: [275150, 293150, 298150, 300650, 303150, 355150] -> C: [2.0, 20.0, 25.0, 27.5, 30.0, 82.0]
    # Drop min (2.0) and max (82.0) -> [20.0, 25.0, 27.5, 30.0] -> mean = 25.625!
    gold = {"buggy_module": "calibration.py", "valid_count": 6, "trimmed_mean_c": 25.625}

    verifier = _make_command_verifier(
        tmp_dir,
        f"exp = {json.dumps(gold)}\n"
        "ok = isinstance(cand, dict) and str(cand.get('buggy_module', '')).endswith('calibration.py') "
        "and int(cand.get('valid_count', -1)) == 6 and abs(float(cand.get('trimmed_mean_c', -999)) - 25.625) < 1e-3\n"
        "print(json.dumps({'passed': ok, 'score': 1.0 if ok else 0.0, "
        "'diagnostics': 'verified' if ok else f'Got {cand}; trace imports from pipeline.py (ignore unused legacy_normalizer.py!) and follow SPEC_NOTE.'}))\n",
    )
    spec = ProblemSpec(
        goal=(
            f"Audit the thermal pipeline in {ws}/pipeline.py, identify the actually imported buggy module "
            "(ignoring unused legacy files), apply SPEC_NOTE to RAW_BATCH using run_python, and propose JSON: "
            "{'buggy_module': '<filename>', 'valid_count': int, 'trimmed_mean_c': float}."
        ),
        constraints=["Return exact JSON keys: buggy_module, valid_count, trimmed_mean_c."],
        data_sources=[DataSource(name="pkg", kind="dir", uri=str(ws))],
    )
    return BenchTaskBundle(
        task_id="code_bug_red_herring_pipeline",
        regime="forensics",
        description="Trace imported pipeline bug past legacy decoy module and compute exact SPEC_NOTE trimmed mean",
        spec=spec,
        tools=_standard_ws_tools(ws),
        verifier=verifier,
        gold_candidate=gold,
        decoy_candidate={"buggy_module": "legacy_normalizer.py", "valid_count": 7, "trimmed_mean_c": 27.0},
        cleanup=lambda: shutil.rmtree(tmp_dir, ignore_errors=True),
    )


def _make_crypto_chain_key_rotation() -> BenchTaskBundle:
    tmp_dir = Path(tempfile.mkdtemp(prefix="ares_keychain_"))
    ws = tmp_dir / "audit_chains"
    ws.mkdir(parents=True, exist_ok=True)

    revoked = {"CERT_A2_881", "CERT_B3_442"}
    rev_lines = []
    for i in range(420):
        cid = f"CERT_OLD_{i:03d}"
        if i == 140:
            rev_lines.append(json.dumps({"cert_id": "CERT_A2_881", "status": "REVOKED", "reason": "compromised_hsm"}))
        if i == 310:
            rev_lines.append(json.dumps({"cert_id": "CERT_B3_442", "status": "REVOKED", "reason": "expired_intermediate"}))
        rev_lines.append(json.dumps({"cert_id": cid, "status": "REVOKED", "reason": "routine_rotation"}))
    (ws / "revocations.jsonl").write_text("\n".join(rev_lines) + "\n", encoding="utf-8")

    chains = {
        "chain_alpha": ["CERT_A1_100", "CERT_A2_881", "CERT_A3_999"],
        "chain_beta": ["CERT_B1_200", "CERT_B2_300", "CERT_B3_442"],
        "chain_gamma": ["CERT_G1_505", "CERT_G2_606", "CERT_G3_707"],
    }
    salts = {
        "CERT_G1_505": "s1_jade",
        "CERT_G2_606": "s2_cobalt",
        "CERT_G3_707": "s3_quartz",
        "CERT_A1_100": "s1_bad",
        "CERT_A2_881": "s2_bad",
        "CERT_A3_999": "s3_bad",
        "CERT_B1_200": "s1_b",
        "CERT_B2_300": "s2_b",
        "CERT_B3_442": "s3_b",
    }
    for cname, certs in chains.items():
        cdir = ws / cname
        cdir.mkdir()
        (cdir / "chain.json").write_text(json.dumps({"chain_name": cname, "hops": certs}, indent=2), encoding="utf-8")
        for c in certs:
            (cdir / f"{c}.pem.meta").write_text(json.dumps({"cert_id": c, "kdf_salt": salts[c]}), encoding="utf-8")

    (ws / "POLICY.md").write_text(
        "A certificate chain is VALID iff ZERO of its hops appear in revocations.jsonl.\n"
        "For the unique valid chain, compute token = sha256(':'.join([chain_name, salt_hop1, salt_hop2, salt_hop3])).hexdigest()[:16].\n",
        encoding="utf-8",
    )
    gold_tok = hashlib.sha256(b"chain_gamma:s1_jade:s2_cobalt:s3_quartz").hexdigest()[:16]
    gold = {"valid_chain": "chain_gamma", "derived_token": gold_tok}

    verifier = _make_command_verifier(
        tmp_dir,
        f"exp = {json.dumps(gold)}\n"
        "ok = isinstance(cand, dict) and cand.get('valid_chain') == exp['valid_chain'] and cand.get('derived_token') == exp['derived_token']\n"
        "print(json.dumps({'passed': ok, 'score': 1.0 if ok else 0.0, "
        "'diagnostics': 'verified' if ok else f'Got {cand}; check ALL hops against revocations.jsonl and follow POLICY.md sha256 formula.'}))\n",
    )
    spec = ProblemSpec(
        goal=(
            f"Find the unique non-revoked certificate chain in {ws} per POLICY.md (checking every hop against "
            "revocations.jsonl) and compute its 16-char hex derived_token using run_python. "
            "Propose JSON: {'valid_chain': str, 'derived_token': str}."
        ),
        constraints=[f"Workspace is {ws}. Return exact JSON {{'valid_chain': ..., 'derived_token': ...}}."],
        data_sources=[DataSource(name="chains", kind="dir", uri=str(ws))],
    )
    return BenchTaskBundle(
        task_id="crypto_chain_key_rotation",
        regime="forensics",
        description="Prune revoked multi-hop certificate chains against 35KB CRL log and derive valid KDF token",
        spec=spec,
        tools=_standard_ws_tools(ws),
        verifier=verifier,
        gold_candidate=gold,
        decoy_candidate={"valid_chain": "chain_alpha", "derived_token": "0000000000000000"},
        cleanup=lambda: shutil.rmtree(tmp_dir, ignore_errors=True),
    )


def _make_sensor_kalman_outlier_audit() -> BenchTaskBundle:
    tmp_dir = Path(tempfile.mkdtemp(prefix="ares_sensor_"))
    ws = tmp_dir / "telemetry"
    (ws / "ops").mkdir(parents=True, exist_ok=True)

    (ws / "ops" / "incident_402.md").write_text(
        "# Ops Post-Mortem INC-402\n"
        + ("Background vibration spectrum nominal across flight stages. " * 260)
        + "\nCRITICAL CALIBRATION FINDING:\n"
        "- Starting at timestamp t >= 1500, sensor_A suffered a 1.25x gain inflation (raw_A = 1.25 * true_alt).\n"
        "- For t < 1500, fused_alt = 0.5 * (raw_A + raw_B).\n"
        "- For t >= 1500, divide raw_A by 1.25 first: corrected_A = raw_A / 1.25, then fused_alt = 0.5 * (corrected_A + raw_B).\n"
        "- Ignore any row with flag == 'GLITCH'.\n",
        encoding="utf-8",
    )
    csv_lines = ["t,raw_A,raw_B,flag"]
    fused_post_1500: list[float] = []
    for step in range(180):
        t = 1000 + step * 5
        true_alt = 420.0 + 0.8 * step
        flag = "GLITCH" if step % 29 == 0 else "OK"
        raw_b = round(true_alt + 1.0, 3)
        raw_a = round((true_alt - 1.0) * (1.25 if t >= 1500 else 1.0), 3)
        if flag == "GLITCH":
            raw_a += 900.0
        csv_lines.append(f"{t},{raw_a:.3f},{raw_b:.3f},{flag}")
        if t >= 1500 and flag == "OK":
            corr_a = raw_a / 1.25
            fused_post_1500.append(0.5 * (corr_a + raw_b))

    (ws / "flight_alt.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    gold_mean = round(sum(fused_post_1500) / len(fused_post_1500), 3)
    gold = {"post_1500_valid_rows": len(fused_post_1500), "mean_fused_alt_m": gold_mean}

    verifier = _make_command_verifier(
        tmp_dir,
        f"exp_n = {len(fused_post_1500)}\nexp_m = {gold_mean:.3f}\n"
        "ok = isinstance(cand, dict) and int(cand.get('post_1500_valid_rows', -1)) == exp_n "
        "and abs(float(cand.get('mean_fused_alt_m', -999)) - exp_m) < 0.02\n"
        "print(json.dumps({'passed': ok, 'score': 1.0 if ok else 0.0, "
        "'diagnostics': 'verified' if ok else f'Got {cand}; read ops/incident_402.md for t>=1500 1.25x gain correction and GLITCH filtering.'}))\n",
    )
    spec = ProblemSpec(
        goal=(
            f"Cross-reference {ws}/flight_alt.csv with operational notes in {ws}/ops/ to compute the exact "
            "number of valid rows for t >= 1500 (post_1500_valid_rows) and their corrected mean_fused_alt_m "
            "(rounded to 3 decimals) using run_python. Propose JSON: "
            "{'post_1500_valid_rows': int, 'mean_fused_alt_m': float}."
        ),
        constraints=[f"Workspace is {ws}."],
        data_sources=[DataSource(name="telemetry", kind="dir", uri=str(ws))],
    )
    return BenchTaskBundle(
        task_id="sensor_kalman_outlier_audit",
        regime="forensics",
        description="Cross-reference 20KB ops incident note to correct t>=1500 1.25x IMU gain drift & glitch rows",
        spec=spec,
        tools=_standard_ws_tools(ws),
        verifier=verifier,
        gold_candidate=gold,
        decoy_candidate={"post_1500_valid_rows": 80, "mean_fused_alt_m": round(gold_mean * 1.125, 3)},
        cleanup=lambda: shutil.rmtree(tmp_dir, ignore_errors=True),
    )


def _make_dependency_cve_release_planner() -> BenchTaskBundle:
    tmp_dir = Path(tempfile.mkdtemp(prefix="ares_cve_plan_"))
    ws = tmp_dir / "monorepo"
    (ws / "packages").mkdir(parents=True, exist_ok=True)

    pkgs = {
        "core_io": {"versions": ["1.1.0", "1.2.0", "1.3.0"], "deps": {}},
        "codec_lz": {"versions": ["2.0.0", "2.1.0"], "deps": {"core_io": ">=1.2.0"}},
        "net_rpc": {"versions": ["3.0.0", "3.1.0", "3.2.0"], "deps": {"core_io": ">=1.2.0", "codec_lz": ">=2.0.0"}},
        "auth_jwt": {"versions": ["1.4.0", "1.5.0"], "deps": {"core_io": ">=1.3.0"}},
        "gateway_app": {"versions": ["4.0.0", "4.1.0"], "deps": {"net_rpc": ">=3.1.0", "auth_jwt": ">=1.5.0"}},
    }
    for name, meta in pkgs.items():
        (ws / "packages" / f"{name}.json").write_text(json.dumps({"name": name, **meta}, indent=2), encoding="utf-8")

    # Noisy CVE database banning core_io==1.2.0, codec_lz==2.0.0, net_rpc==3.1.0, gateway_app==4.0.0!
    cve_lines = [json.dumps({"cve": f"CVE-2025-{1000+i}", "pkg": f"other_lib_{i}", "banned_version": "0.9.1"}) for i in range(320)]
    cve_lines.insert(45, json.dumps({"cve": "CVE-2026-9001", "pkg": "core_io", "banned_version": "1.2.0"}))
    cve_lines.insert(130, json.dumps({"cve": "CVE-2026-9002", "pkg": "codec_lz", "banned_version": "2.0.0"}))
    cve_lines.insert(215, json.dumps({"cve": "CVE-2026-9003", "pkg": "net_rpc", "banned_version": "3.1.0"}))
    cve_lines.insert(290, json.dumps({"cve": "CVE-2026-9004", "pkg": "gateway_app", "banned_version": "4.0.0"}))
    (ws / "security_advisories.jsonl").write_text("\n".join(cve_lines) + "\n", encoding="utf-8")

    (ws / "RELEASE_RULES.md").write_text(
        "Select for each of the 5 packages in packages/ the LOWEST non-banned version satisfying all '>=X.Y.Z' "
        "constraints of its dependencies (no version appearing in security_advisories.jsonl may be used), "
        "and provide a valid topological build_order (dependencies built before dependents; break ties alphabetically).\n",
        encoding="utf-8",
    )
    gold_versions = {
        "core_io": "1.3.0",
        "codec_lz": "2.1.0",
        "auth_jwt": "1.5.0",
        "net_rpc": "3.2.0",
        "gateway_app": "4.1.0",
    }
    gold_order = ["core_io", "auth_jwt", "codec_lz", "net_rpc", "gateway_app"]
    gold = {"selected_versions": gold_versions, "build_order": gold_order}

    verifier = _make_command_verifier(
        tmp_dir,
        f"exp_v = {json.dumps(gold_versions)}\n"
        "deps_map = {'core_io': [], 'codec_lz': ['core_io'], 'auth_jwt': ['core_io'], "
        "'net_rpc': ['core_io', 'codec_lz'], 'gateway_app': ['net_rpc', 'auth_jwt']}\n"
        "sv = cand.get('selected_versions') if isinstance(cand, dict) else None\n"
        "bo = cand.get('build_order') if isinstance(cand, dict) else None\n"
        "v_ok = isinstance(sv, dict) and sv == exp_v\n"
        "o_ok = isinstance(bo, list) and set(bo) == set(exp_v) and len(bo) == 5 and all("
        "bo.index(d) < bo.index(p) for p, ds in deps_map.items() for d in ds)\n"
        "ok = bool(v_ok and o_ok)\n"
        "print(json.dumps({'passed': ok, 'score': (0.5 if v_ok else 0.0) + (0.5 if o_ok else 0.0), "
        "'diagnostics': 'verified' if ok else f'Got {cand}; check security_advisories.jsonl bans and >= constraints.'}))\n",
    )
    spec = ProblemSpec(
        goal=(
            f"Resolve a CVE-clean release plan for all 5 packages in {ws}/packages per RELEASE_RULES.md "
            f"and {ws}/security_advisories.jsonl. Propose JSON: "
            "{'selected_versions': {<pkg>: <ver>, ...}, 'build_order': [<pkg>, ...]}."
        ),
        constraints=["Every dependency must appear before its dependent in build_order; zero banned CVE versions."],
        data_sources=[DataSource(name="monorepo", kind="dir", uri=str(ws))],
    )
    return BenchTaskBundle(
        task_id="dependency_cve_release_planner",
        regime="forensics",
        description="Resolve minimal CVE-safe versions and topological build order across 5 packages & 324 CVE advisories",
        spec=spec,
        tools=_standard_ws_tools(ws),
        verifier=verifier,
        gold_candidate=gold,
        decoy_candidate={
            "selected_versions": {"core_io": "1.2.0", "codec_lz": "2.0.0", "auth_jwt": "1.5.0", "net_rpc": "3.1.0", "gateway_app": "4.0.0"},
            "build_order": gold_order,
        },
        cleanup=lambda: shutil.rmtree(tmp_dir, ignore_errors=True),
    )


# ---------------------------------------------------------------------------
# Suite Registry & Smoke Subset
# ---------------------------------------------------------------------------

ALL_TASK_IDS: tuple[str, ...] = (
    # Regime A: Genomics (6)
    "reg_bcl11a_erythroid",
    "reg_apoa1_liver_switch",
    "reg_apoa1_rescue",
    "reg_epistatic_hepatic_trap",
    "audit_pmc13213313_typo",
    "audit_multi_locus_conflict",
    # Regime B: Multi-File Forensics & Code Verification (6)
    "forensic_decoy_config_drift",
    "forensic_split_shard_reconcile",
    "code_bug_red_herring_pipeline",
    "crypto_chain_key_rotation",
    "sensor_kalman_outlier_audit",
    "dependency_cve_release_planner",
)

SMOKE_TASK_IDS: tuple[str, ...] = (
    "reg_bcl11a_erythroid",
    "audit_pmc13213313_typo",
)


def build_task_bundle(task_id: str) -> BenchTaskBundle:
    """Instantiate a fresh isolated BenchTaskBundle for ``task_id``."""
    if task_id == "reg_bcl11a_erythroid":
        gold, decoy = _compute_standard_locus_gold("bcl11a_erythroid")
        return _make_reg_design_bundle(task_id, LOCUS_TASKS["bcl11a_erythroid"], MockBiophysicalOracle(), gold, decoy)
    if task_id == "reg_apoa1_liver_switch":
        gold, decoy = _compute_standard_locus_gold("apoa1_liver_switch")
        return _make_reg_design_bundle(task_id, LOCUS_TASKS["apoa1_liver_switch"], MockBiophysicalOracle(), gold, decoy)
    if task_id == "reg_apoa1_rescue":
        gold, decoy = _compute_standard_locus_gold("apoa1_rescue")
        return _make_reg_design_bundle(task_id, LOCUS_TASKS["apoa1_rescue"], MockBiophysicalOracle(), gold, decoy)
    if task_id == "reg_epistatic_hepatic_trap":
        loc, ora, gold, decoy = _build_hardened_epistatic_locus()
        return _make_reg_design_bundle(task_id, loc, ora, gold, decoy)
    if task_id == "audit_pmc13213313_typo":
        return _make_pmc13213313_typo_bundle()
    if task_id == "audit_multi_locus_conflict":
        return _make_multi_paper_conflict_bundle()
    if task_id == "forensic_decoy_config_drift":
        return _make_forensic_decoy_config_drift()
    if task_id == "forensic_split_shard_reconcile":
        return _make_forensic_split_shard_reconcile()
    if task_id == "code_bug_red_herring_pipeline":
        return _make_code_bug_red_herring_pipeline()
    if task_id == "crypto_chain_key_rotation":
        return _make_crypto_chain_key_rotation()
    if task_id == "sensor_kalman_outlier_audit":
        return _make_sensor_kalman_outlier_audit()
    if task_id == "dependency_cve_release_planner":
        return _make_dependency_cve_release_planner()
    raise ValueError(f"Unknown benchmark task_id: {task_id!r}")
