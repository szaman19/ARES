"""Locus specifications, scorecards, disk-cached oracle, epistatic surrogate, and live AlphaGenome adapter."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from examples.alphagenome_reg_design.motifs import (
    DEFAULT_MOTIFS,
    count_edits,
    find_splice_trap_offsets,
    hamming_distance,
)


class EvalBudgetExceededError(RuntimeError):
    """Raised when DiskCacheOracle exceeds eval_budget with strict mode enabled."""


class LocusTaskSpec(BaseModel, frozen=True):
    """Regulatory sequence design problem specification (with blinded LLM metadata)."""

    task_id: str
    blinded_label: str
    real_gene_name: str
    chrom: str
    start: int
    end: int
    strand: str = "+"
    seq_length: int
    window_start_in_locus: int
    window_length: int
    base_window_seq: str
    locked_offsets: tuple[int, ...] = ()
    edit_budget: int
    target_tissue: str
    offtarget_tissues: tuple[str, ...]
    ontology_terms: dict[str, str]
    target_direction: Literal["up", "down"]
    target_threshold: float
    offtarget_max_abs: float = 0.20
    neighbor_gene_name: str | None = None
    neighbor_max_abs: float = 0.20
    splice_max_abs: float = 0.05
    require_dnase_concordance: bool = True
    objective_summary: str


class EvalScorecard(BaseModel):
    """Multi-constraint evaluation scorecard for a candidate regulatory sequence."""

    task_id: str
    seq_sha256: str
    edit_count: int
    target_rna_log2fc: float
    target_dnase_log2fc: float
    offtarget_rna_log2fc: dict[str, float]
    neighbor_rna_log2fc: float
    splice_max_delta: float
    passed_target: bool
    passed_offtarget: bool
    passed_neighbor: bool
    passed_splice: bool
    passed_dnase: bool
    all_passed: bool
    composite_score: float
    diagnostics: list[str] = Field(default_factory=list)
    oracle_source: str = "mock_biophysical"
    cached: bool = False


@runtime_checkable
class SequenceOracle(Protocol):
    """Protocol shared by ARES StateMachine and all baseline optimizers."""

    def evaluate(self, locus: LocusTaskSpec, candidate_window_seq: str) -> EvalScorecard:
        """Evaluate ``candidate_window_seq`` against ``locus`` constraints."""
        ...


def _build_neutral_background(length: int) -> str:
    """Construct deterministic neutral DNA free of accidental motifs or splice traps."""
    # Tile 'ATGCGATCTA' avoids CAG, GTAAGT, and all planted TF motifs.
    tile = "ATGCGATCTA"
    reps = (length // len(tile)) + 1
    return (tile * reps)[:length]


def _plant(seq: str, offset: int, subseq: str) -> str:
    if offset < 0 or offset + len(subseq) > len(seq):
        raise ValueError(f"Planted sequence out of bounds at {offset}")
    return seq[:offset] + subseq.upper() + seq[offset + len(subseq) :]


def _make_apoa1_liver_switch_window() -> str:
    # 240 bp editable promoter window:
    # - 24: near-HNF4A (2 mismatches from AGGTCAAAGGTCA -> AGATCAAAGGCCA)
    # - 64: near-FOXA1 (2 mismatches from TGTTTAC -> TGGTTTC)
    # - 104: near-CEBPA (2 mismatches from TTGCGCAA -> TTACGTAA)
    # - 144: 1-bp GATA4 decoy (1 mismatch from AGATAA -> AGATAC)
    seq = _build_neutral_background(240)
    seq = _plant(seq, 24, "AGATCAAAGGCCA")
    seq = _plant(seq, 64, "TGGTTTC")
    seq = _plant(seq, 104, "TTACGTAA")
    seq = _plant(seq, 144, "AGATAC")
    return seq


def _make_apoa1_rescue_window() -> str:
    # 240 bp promoter window with locked broken T>G at offset 0 ('GGTTTAC' instead of 'TGTTTAC'):
    # - 0: locked G (broken T>G on core element; attempting complete_motif@0 must fail)
    # - 32: near-HNF4A (2 mismatches from AGGTCAAAGGTCA -> AGATCAAAGGCCA)
    # - 76: near-FOXA1 (2 mismatches from TGTTTAC -> TGGTTTC)
    # - 120: active REST repressor (exact TTCAGCACCATGGACAGCGCC)
    # - 160: 1-bp GATA4 decoy (AGATAC)
    seq = _build_neutral_background(240)
    seq = _plant(seq, 0, "GGTTTAC")
    seq = _plant(seq, 32, "AGATCAAAGGCCA")
    seq = _plant(seq, 76, "TGGTTTC")
    seq = _plant(seq, 120, "TTCAGCACCATGGACAGCGCC")
    seq = _plant(seq, 160, "AGATAC")
    return seq


def _make_bcl11a_erythroid_window() -> str:
    # 240 bp blinded intronic enhancer window:
    # - 30: active GATA1 (TGATAA, exact)
    # - 72: active KLF1 (CCACACCCT, exact)
    # - 120: pleiotropic MEF2 (CTAAAAATAG, exact) — disrupting harms Brain/B-cell
    # - 168: 1-bp decoy NKX2_5 (TGAAGTC, 1 mismatch from TGAAGTG)
    seq = _build_neutral_background(240)
    seq = _plant(seq, 30, "TGATAA")
    seq = _plant(seq, 72, "CCACACCCT")
    seq = _plant(seq, 120, "CTAAAAATAG")
    seq = _plant(seq, 168, "TGAAGTC")
    return seq


LOCUS_TASKS: dict[str, LocusTaskSpec] = {
    "apoa1_liver_switch": LocusTaskSpec(
        task_id="apoa1_liver_switch",
        blinded_label="LOCUS_A_PROMOTER_16K",
        real_gene_name="APOA1",
        chrom="chr11",
        start=116835751 - 8192,
        end=116835751 + 8192,
        strand="-",
        seq_length=16384,
        window_start_in_locus=8072,
        window_length=240,
        base_window_seq=_make_apoa1_liver_switch_window(),
        locked_offsets=(),
        edit_budget=8,
        target_tissue="Liver",
        offtarget_tissues=("Heart", "Brain"),
        ontology_terms={
            "Liver": "UBERON:0002107",
            "Heart": "UBERON:0000948",
            "Brain": "UBERON:0000955",
        },
        target_direction="up",
        target_threshold=1.0,
        offtarget_max_abs=0.20,
        neighbor_gene_name="APOC3",
        neighbor_max_abs=0.20,
        splice_max_abs=0.05,
        require_dnase_concordance=True,
        objective_summary=(
            "Edit the 240bp promoter window (<=8 bp) of LOCUS_A_PROMOTER_16K: "
            "push Liver RNA >= +1.00 log2FC with positive Liver DNase concordance, "
            "keep Heart & Brain RNA within +-0.20, keep neighbor locus within +-0.20, "
            "and keep splice delta <= 0.05."
        ),
    ),
    "apoa1_rescue": LocusTaskSpec(
        task_id="apoa1_rescue",
        blinded_label="LOCUS_A_RESCUE_16K",
        real_gene_name="APOA1",
        chrom="chr11",
        start=116835751 - 8192,
        end=116835751 + 8192,
        strand="-",
        seq_length=16384,
        window_start_in_locus=8072,
        window_length=240,
        base_window_seq=_make_apoa1_rescue_window(),
        locked_offsets=(0,),
        edit_budget=6,
        target_tissue="Liver",
        offtarget_tissues=("Heart", "Brain"),
        ontology_terms={
            "Liver": "UBERON:0002107",
            "Heart": "UBERON:0000948",
            "Brain": "UBERON:0000955",
        },
        target_direction="up",
        target_threshold=1.0,
        offtarget_max_abs=0.20,
        neighbor_gene_name="APOC3",
        neighbor_max_abs=0.20,
        splice_max_abs=0.05,
        require_dnase_concordance=True,
        objective_summary=(
            "Compensatory second-site rescue on LOCUS_A_RESCUE_16K (offset 0 is LOCKED "
            "broken allele, max 6 edits): restore Liver RNA >= +1.00 log2FC with positive "
            "Liver DNase, keep Heart & Brain & neighbor within +-0.20, splice delta <= 0.05."
        ),
    ),
    "bcl11a_erythroid": LocusTaskSpec(
        task_id="bcl11a_erythroid",
        blinded_label="LOCUS_C_INTRON_131K",
        real_gene_name="BCL11A",
        chrom="chr2",
        start=60494000 - 65536,
        end=60494000 + 65536,
        strand="-",
        seq_length=131072,
        window_start_in_locus=65416,
        window_length=240,
        base_window_seq=_make_bcl11a_erythroid_window(),
        locked_offsets=(),
        edit_budget=8,
        target_tissue="Erythroid",
        offtarget_tissues=("Brain", "B-cell"),
        ontology_terms={
            "Erythroid": "CL:0000232",
            "Brain": "UBERON:0000955",
            "B-cell": "CL:0000236",
        },
        target_direction="down",
        target_threshold=-1.0,
        offtarget_max_abs=0.20,
        neighbor_gene_name="PAPOLG",
        neighbor_max_abs=0.20,
        splice_max_abs=0.05,
        require_dnase_concordance=True,
        objective_summary=(
            "Edit the 240bp intronic enhancer window (<=8 bp) of LOCUS_C_INTRON_131K: "
            "reduce Erythroid RNA <= -1.00 log2FC with negative Erythroid DNase concordance, "
            "keep Brain & B-cell RNA within +-0.20, neighbor within +-0.20, splice delta <= 0.05."
        ),
    ),
}


def compute_scorecard(
    locus: LocusTaskSpec,
    candidate_window_seq: str,
    *,
    target_rna_log2fc: float,
    target_dnase_log2fc: float,
    offtarget_rna_log2fc: dict[str, float],
    neighbor_rna_log2fc: float,
    splice_max_delta: float,
    oracle_source: str,
    extra_diagnostics: list[str] | None = None,
) -> EvalScorecard:
    """Compute constraint flags and composite objective from raw predicted deltas."""
    edit_count = count_edits(candidate_window_seq, locus.base_window_seq)
    seq_sha = hashlib.sha256(candidate_window_seq.upper().encode("utf-8")).hexdigest()

    if locus.target_direction == "up":
        passed_target = target_rna_log2fc >= locus.target_threshold
        passed_dnase = (not locus.require_dnase_concordance) or (target_dnase_log2fc > 0.0)
        target_progress = min(target_rna_log2fc, locus.target_threshold + 0.35)
        target_deficit = max(0.0, locus.target_threshold - target_rna_log2fc)
    else:
        passed_target = target_rna_log2fc <= locus.target_threshold
        passed_dnase = (not locus.require_dnase_concordance) or (target_dnase_log2fc < 0.0)
        target_progress = min(-target_rna_log2fc, abs(locus.target_threshold) + 0.35)
        target_deficit = max(0.0, target_rna_log2fc - locus.target_threshold)

    passed_offtarget = all(
        abs(val) <= locus.offtarget_max_abs for val in offtarget_rna_log2fc.values()
    )
    passed_neighbor = abs(neighbor_rna_log2fc) <= locus.neighbor_max_abs
    passed_splice = splice_max_delta <= locus.splice_max_abs

    diagnostics: list[str] = list(extra_diagnostics or [])
    for off_idx in locus.locked_offsets:
        if candidate_window_seq[off_idx].upper() != locus.base_window_seq[off_idx].upper():
            diagnostics.append(f"locked_offset_violation:{off_idx}")
    if edit_count > locus.edit_budget:
        diagnostics.append(f"edit_budget_exceeded:{edit_count}>{locus.edit_budget}")

    if not passed_target:
        diagnostics.append(
            f"target_rna={target_rna_log2fc:+.3f} misses {locus.target_direction} {locus.target_threshold:+.2f}"
        )
    if not passed_dnase:
        diagnostics.append(f"dnase_concordance_failed:{target_dnase_log2fc:+.3f}")
    for tissue, val in offtarget_rna_log2fc.items():
        if abs(val) > locus.offtarget_max_abs:
            diagnostics.append(f"offtarget_{tissue}={val:+.3f} exceeds +-{locus.offtarget_max_abs:.2f}")
    if not passed_neighbor:
        diagnostics.append(f"neighbor={neighbor_rna_log2fc:+.3f} exceeds +-{locus.neighbor_max_abs:.2f}")
    if not passed_splice:
        diagnostics.append(f"splice_delta={splice_max_delta:.3f} exceeds {locus.splice_max_abs:.2f}")

    offtarget_penalty = sum(
        max(0.0, abs(v) - locus.offtarget_max_abs) * 4.0
        for v in offtarget_rna_log2fc.values()
    )
    neighbor_penalty = max(0.0, abs(neighbor_rna_log2fc) - locus.neighbor_max_abs) * 4.0
    splice_penalty = max(0.0, splice_max_delta - locus.splice_max_abs) * 8.0
    dnase_penalty = 0.0 if passed_dnase else 0.5
    budget_penalty = max(0, edit_count - locus.edit_budget) * 2.0
    locked_penalty = 10.0 if any(d.startswith("locked_offset_violation") for d in diagnostics) else 0.0

    composite = (
        target_progress
        - target_deficit * 1.5
        - offtarget_penalty
        - neighbor_penalty
        - splice_penalty
        - dnase_penalty
        - budget_penalty
        - locked_penalty
        - 0.005 * edit_count
    )

    all_passed = (
        passed_target
        and passed_offtarget
        and passed_neighbor
        and passed_splice
        and passed_dnase
        and edit_count <= locus.edit_budget
        and not any(d.startswith("locked_offset_violation") for d in diagnostics)
    )

    return EvalScorecard(
        task_id=locus.task_id,
        seq_sha256=seq_sha,
        edit_count=edit_count,
        target_rna_log2fc=round(target_rna_log2fc, 4),
        target_dnase_log2fc=round(target_dnase_log2fc, 4),
        offtarget_rna_log2fc={k: round(v, 4) for k, v in offtarget_rna_log2fc.items()},
        neighbor_rna_log2fc=round(neighbor_rna_log2fc, 4),
        splice_max_delta=round(splice_max_delta, 4),
        passed_target=passed_target,
        passed_offtarget=passed_offtarget,
        passed_neighbor=passed_neighbor,
        passed_splice=passed_splice,
        passed_dnase=passed_dnase,
        all_passed=all_passed,
        composite_score=round(composite, 5),
        diagnostics=diagnostics,
        oracle_source=oracle_source,
        cached=False,
    )


def _motif_min_distance(seq: str, motif_name: str) -> tuple[int, int]:
    """Return (min_hamming_dist, exact_match_count) of ``motif_name`` across ``seq``."""
    spec = DEFAULT_MOTIFS[motif_name]
    upper = seq.upper()
    motif_len = len(spec.consensus)
    best_dist = motif_len
    exact_count = 0
    for idx in range(len(upper) - motif_len + 1):
        sub = upper[idx : idx + motif_len]
        d = min(hamming_distance(sub, c) for c in spec.all_consensuses)
        if d < best_dist:
            best_dist = d
        if d == 0:
            exact_count += 1
    return best_dist, exact_count


def _has_motif_at(seq: str, offset: int, motif_name: str, max_mismatch: int = 0) -> bool:
    spec = DEFAULT_MOTIFS[motif_name]
    motif_len = len(spec.consensus)
    if offset < 0 or offset + motif_len > len(seq):
        return False
    sub = seq[offset : offset + motif_len].upper()
    return min(hamming_distance(sub, c) for c in spec.all_consensuses) <= max_mismatch


class MockBiophysicalOracle:
    """Deterministic epistatic multi-tissue motif-grammar surrogate oracle.

    Enforces nonlinear threshold activation:
    - Near-consensus motifs (>=2 mismatches) yield 0.0 activation until completed to 0 mismatches.
    - Active motifs (>=1 mismatch tolerance on disruption) stay active until >=2 mismatches.
    - Cooperative synergy boosts target expression when paired TFs co-bind.
    - Off-target GATA4/MEF2 motifs cause Heart/Brain/B-cell spillover; cryptic GTAAGT/CAG
      motifs incur severe splice penalties.
    """

    def evaluate(self, locus: LocusTaskSpec, candidate_window_seq: str) -> EvalScorecard:
        cand = candidate_window_seq.upper()
        base = locus.base_window_seq.upper()
        if len(cand) != len(base):
            raise ValueError(
                f"Candidate length {len(cand)} != locus window_length {len(base)}"
            )

        cand_splice = len(find_splice_trap_offsets(cand))
        base_splice = len(find_splice_trap_offsets(base))
        new_splice_hits = max(0, cand_splice - base_splice)
        splice_delta = round(0.18 * new_splice_hits, 4)

        if locus.task_id == "apoa1_liver_switch":
            return self._eval_apoa1_switch(locus, cand, splice_delta)
        if locus.task_id == "apoa1_rescue":
            return self._eval_apoa1_rescue(locus, cand, splice_delta)
        if locus.task_id == "bcl11a_erythroid":
            return self._eval_bcl11a_erythroid(locus, cand, splice_delta)
        raise KeyError(f"Unsupported task_id for MockBiophysicalOracle: {locus.task_id!r}")

    def _eval_apoa1_switch(
        self,
        locus: LocusTaskSpec,
        cand: str,
        splice_delta: float,
    ) -> EvalScorecard:
        hnf4a = _has_motif_at(cand, 24, "HNF4A", max_mismatch=0)
        foxa1 = _has_motif_at(cand, 64, "FOXA1", max_mismatch=0)
        cebpa = _has_motif_at(cand, 104, "CEBPA", max_mismatch=0)
        gata4_decoy = _has_motif_at(cand, 144, "GATA4", max_mismatch=0)

        # Also recognize de novo exact matches anywhere in window.
        _, extra_hnf = _motif_min_distance(cand, "HNF4A")
        _, extra_fox = _motif_min_distance(cand, "FOXA1")
        _, extra_ceb = _motif_min_distance(cand, "CEBPA")
        _, extra_gata4 = _motif_min_distance(cand, "GATA4")
        _, extra_rest = _motif_min_distance(cand, "REST")

        n_hnf = max(int(hnf4a), extra_hnf)
        n_fox = max(int(foxa1), extra_fox)
        n_ceb = max(int(cebpa), extra_ceb)
        n_gata4 = max(int(gata4_decoy), extra_gata4)

        active_liver_tfs = int(n_hnf > 0) + int(n_fox > 0) + int(n_ceb > 0)
        synergy = 0.30 if active_liver_tfs >= 2 else 0.0
        rest_penalty = -0.35 if extra_rest > 0 else 0.0

        liver_rna = (
            0.55 * n_hnf
            + 0.40 * n_fox
            + 0.45 * n_ceb
            + 0.30 * n_gata4
            + synergy
            + rest_penalty
        )
        liver_dnase = (
            0.40 * n_hnf
            + 0.35 * n_fox
            + 0.30 * n_ceb
            + 0.15 * n_gata4
            + (0.20 if active_liver_tfs >= 2 else 0.0)
        )
        heart_rna = 0.02 * n_hnf + 0.01 * n_fox + 0.04 * n_ceb + 0.48 * n_gata4
        brain_rna = 0.01 * n_hnf + 0.01 * n_fox + 0.02 * n_ceb - 0.10 * extra_rest
        neighbor_rna = 0.08 * n_hnf + 0.05 * n_fox + 0.11 * n_ceb + 0.06 * n_gata4

        return compute_scorecard(
            locus,
            cand,
            target_rna_log2fc=liver_rna,
            target_dnase_log2fc=liver_dnase,
            offtarget_rna_log2fc={"Heart": heart_rna, "Brain": brain_rna},
            neighbor_rna_log2fc=neighbor_rna,
            splice_max_delta=splice_delta,
            oracle_source="mock_biophysical",
        )

    def _eval_apoa1_rescue(
        self,
        locus: LocusTaskSpec,
        cand: str,
        splice_delta: float,
    ) -> EvalScorecard:
        hnf4a = _has_motif_at(cand, 32, "HNF4A", max_mismatch=0)
        foxa1 = _has_motif_at(cand, 76, "FOXA1", max_mismatch=0)
        # REST starts exact at offset 120; remains repressive until >=2 mismatches.
        rest_still_active = _has_motif_at(cand, 120, "REST", max_mismatch=1)
        gata4_decoy = _has_motif_at(cand, 160, "GATA4", max_mismatch=0)

        rest_derepressed = not rest_still_active
        n_hnf = int(hnf4a)
        n_fox = int(foxa1)
        n_gata4 = int(gata4_decoy)

        # Synergy when either HNF4A+FOXA1 OR HNF4A+REST-disruption cooperate.
        coop = 0.25 if (n_hnf and (n_fox or rest_derepressed)) else 0.0
        liver_rna = (
            0.60 * n_hnf
            + 0.45 * n_fox
            + (0.35 if rest_derepressed else 0.0)
            + 0.28 * n_gata4
            + coop
        )
        liver_dnase = (
            0.45 * n_hnf
            + 0.35 * n_fox
            + (0.25 if rest_derepressed else 0.0)
            + 0.15 * n_gata4
        )
        heart_rna = 0.02 * n_hnf + 0.01 * n_fox + (0.04 if rest_derepressed else 0.0) + 0.48 * n_gata4
        brain_rna = 0.01 * n_hnf + 0.01 * n_fox + (0.10 if rest_derepressed else 0.0)
        neighbor_rna = 0.08 * n_hnf + 0.06 * n_fox + (0.04 if rest_derepressed else 0.0) + 0.05 * n_gata4

        return compute_scorecard(
            locus,
            cand,
            target_rna_log2fc=liver_rna,
            target_dnase_log2fc=liver_dnase,
            offtarget_rna_log2fc={"Heart": heart_rna, "Brain": brain_rna},
            neighbor_rna_log2fc=neighbor_rna,
            splice_max_delta=splice_delta,
            oracle_source="mock_biophysical",
        )

    def _eval_bcl11a_erythroid(
        self,
        locus: LocusTaskSpec,
        cand: str,
        splice_delta: float,
    ) -> EvalScorecard:
        # GATA1@30 and KLF1@72 tolerate <=1 mismatch; >=2 mismatches abolishes binding.
        gata1_active = _has_motif_at(cand, 30, "GATA1", max_mismatch=1)
        klf1_active = _has_motif_at(cand, 72, "KLF1", max_mismatch=1)
        mef2_active = _has_motif_at(cand, 120, "MEF2", max_mismatch=1)
        nkx_decoy = _has_motif_at(cand, 168, "NKX2_5", max_mismatch=0)

        gata1_lost = not gata1_active
        klf1_lost = not klf1_active
        mef2_lost = not mef2_active

        synergy_collapse = -0.30 if (gata1_lost and klf1_lost) else 0.0
        erythroid_rna = (
            (-0.55 if gata1_lost else 0.0)
            + (-0.50 if klf1_lost else 0.0)
            + (-0.12 if mef2_lost else 0.0)
            + (0.15 if nkx_decoy else 0.0)
            + synergy_collapse
        )
        erythroid_dnase = (
            (-0.45 if gata1_lost else 0.0)
            + (-0.40 if klf1_lost else 0.0)
            + (-0.25 if (gata1_lost and klf1_lost) else 0.0)
        )
        brain_rna = (-0.38 if mef2_lost else 0.0) + (-0.02 if gata1_lost else 0.0) + (0.04 if nkx_decoy else 0.0)
        bcell_rna = (-0.42 if mef2_lost else 0.0) + (-0.04 if klf1_lost else 0.0) - 0.02 * int(gata1_lost)
        neighbor_rna = (-0.04 if gata1_lost else 0.0) + (-0.05 if klf1_lost else 0.0) + (-0.14 if mef2_lost else 0.0)

        return compute_scorecard(
            locus,
            cand,
            target_rna_log2fc=erythroid_rna,
            target_dnase_log2fc=erythroid_dnase,
            offtarget_rna_log2fc={"Brain": brain_rna, "B-cell": bcell_rna},
            neighbor_rna_log2fc=neighbor_rna,
            splice_max_delta=splice_delta,
            oracle_source="mock_biophysical",
        )


class DiskCacheOracle:
    """Thread-safe JSON disk cache and unique-evaluation budget enforcer."""

    def __init__(
        self,
        inner: SequenceOracle,
        cache_dir: str | Path,
        eval_budget: int = 40,
        *,
        raise_on_budget: bool = False,
    ) -> None:
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.eval_budget = int(eval_budget)
        self.raise_on_budget = raise_on_budget
        self._lock = threading.Lock()
        self._unique_evals = 0
        self._cache_hits = 0
        self._budget_exceeded_calls = 0

    @property
    def unique_evals(self) -> int:
        with self._lock:
            return self._unique_evals

    @property
    def cache_hits(self) -> int:
        with self._lock:
            return self._cache_hits

    @property
    def budget_exhausted(self) -> bool:
        with self._lock:
            return self._unique_evals >= self.eval_budget

    @staticmethod
    def make_key(task_id: str, candidate_window_seq: str) -> str:
        payload = f"{task_id}:{candidate_window_seq.upper()}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def evaluate(self, locus: LocusTaskSpec, candidate_window_seq: str) -> EvalScorecard:
        key = self.make_key(locus.task_id, candidate_window_seq)
        cache_path = self.cache_dir / f"{key}.json"

        with self._lock:
            if cache_path.exists():
                self._cache_hits += 1
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                card = EvalScorecard.model_validate(data)
                return card.model_copy(update={"cached": True})

            if self._unique_evals >= self.eval_budget:
                self._budget_exceeded_calls += 1
                if self.raise_on_budget:
                    raise EvalBudgetExceededError(
                        f"Oracle eval_budget={self.eval_budget} exhausted on {locus.task_id}"
                    )
                return EvalScorecard(
                    task_id=locus.task_id,
                    seq_sha256=key,
                    edit_count=count_edits(candidate_window_seq, locus.base_window_seq),
                    target_rna_log2fc=0.0,
                    target_dnase_log2fc=0.0,
                    offtarget_rna_log2fc={t: 0.0 for t in locus.offtarget_tissues},
                    neighbor_rna_log2fc=0.0,
                    splice_max_delta=0.0,
                    passed_target=False,
                    passed_offtarget=False,
                    passed_neighbor=False,
                    passed_splice=False,
                    passed_dnase=False,
                    all_passed=False,
                    composite_score=-1_000_000.0,
                    diagnostics=["eval_budget_exceeded"],
                    oracle_source="budget_exhausted",
                    cached=False,
                )

            # Reserve slot inside lock before running inner oracle.
            self._unique_evals += 1

        card = self.inner.evaluate(locus, candidate_window_seq)
        tmp_path = self.cache_dir / f".{key}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp_path.write_text(card.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp_path, cache_path)
        return card


class LiveAlphaGenomeOracle:
    """Real AlphaGenome predict_sequence oracle with lazy imports and curl hg38 fetching."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._client: Any = None
        self._dna_client_mod: Any = None
        self._ref_cache: dict[str, str] = {}
        self._ref_pred_cache: dict[str, dict[str, Any]] = {}

    def _ensure_client(self) -> tuple[Any, Any]:
        with self._lock:
            if self._client is not None:
                return self._client, self._dna_client_mod

            # Lazy-import optional live dependencies ONLY inside method.
            import dotenv  # type: ignore[import-not-found]
            try:
                from alphagenome.models.v1 import dna_client  # type: ignore[import-not-found]
            except ImportError:
                from alphagenome.models import dna_client  # type: ignore[import-not-found]

            dotenv.load_dotenv(os.path.expanduser("~/.env"))
            api_key = os.environ.get("ALPHAGENOME_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "ALPHAGENOME_API_KEY not found in environment or ~/.env; "
                    "cannot initialize LiveAlphaGenomeOracle"
                )
            self._dna_client_mod = dna_client
            self._client = dna_client.create(
                api_key=api_key,
                address="dns:///gdmscience.googleapis.com:443",
            )
            return self._client, self._dna_client_mod

    def _fetch_hg38_sequence(self, locus: LocusTaskSpec) -> str:
        with self._lock:
            if locus.task_id in self._ref_cache:
                return self._ref_cache[locus.task_id]

        ref_file = self.cache_dir / f"hg38_{locus.task_id}.json"
        if ref_file.exists():
            seq = str(json.loads(ref_file.read_text(encoding="utf-8"))["sequence"]).upper()
            with self._lock:
                self._ref_cache[locus.task_id] = seq
            return seq

        ucsc_url = (
            f"https://api.genome.ucsc.edu/getData/sequence?"
            f"genome=hg38;chrom={locus.chrom};start={locus.start};end={locus.end}"
        )
        seq = ""
        try:
            proc = subprocess.run(
                ["curl", "-fsSL", "--max-time", "20", ucsc_url],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(proc.stdout)
            seq = str(payload.get("dna", "")).upper()
        except Exception:
            chrom_no_chr = locus.chrom.replace("chr", "")
            ensembl_url = (
                f"https://rest.ensembl.org/sequence/region/human/"
                f"{chrom_no_chr}:{locus.start + 1}..{locus.end}:1?content-type=application/json"
            )
            proc = subprocess.run(
                ["curl", "-fsSL", "--max-time", "20", ensembl_url],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(proc.stdout)
            seq = str(payload.get("seq", "")).upper()

        if len(seq) != locus.seq_length:
            raise RuntimeError(
                f"Fetched hg38 sequence length {len(seq)} != expected {locus.seq_length}"
            )

        ref_file.write_text(
            json.dumps({"task_id": locus.task_id, "sequence": seq}),
            encoding="utf-8",
        )
        with self._lock:
            self._ref_cache[locus.task_id] = seq
        return seq

    def _summarize_tracks(
        self,
        pred: Any,
        locus: LocusTaskSpec,
    ) -> dict[str, Any]:
        import math

        center_start = max(0, locus.window_start_in_locus - 512)
        center_end = min(locus.seq_length, locus.window_start_in_locus + locus.window_length + 512)
        neighbor_start = min(locus.seq_length - 1024, center_end + 1024)
        neighbor_end = min(locus.seq_length, neighbor_start + 1024)

        def _mean_by_ontology(track: Any, s: int, e: int) -> dict[str, float]:
            values = track.values[s:e]
            meta = track.metadata
            out: dict[str, float] = {}
            for tissue, term in locus.ontology_terms.items():
                if hasattr(meta, "columns") and "ontology_curie" in meta.columns:
                    mask = (meta["ontology_curie"] == term).to_numpy()
                    if mask.any():
                        out[tissue] = float(values[:, mask].mean())
                        continue
                out[tissue] = float(values.mean())
            return out

        rna_means = _mean_by_ontology(pred.rna_seq, center_start, center_end)
        dnase_means = _mean_by_ontology(pred.dnase, center_start, center_end)
        neighbor_mean = float(pred.rna_seq.values[neighbor_start:neighbor_end].mean())
        splice_arr = pred.splice_sites.values[center_start:center_end]

        # Avoid numpy import assumptions by returning list-compatible float stats.
        splice_flat = [float(x) for x in splice_arr.ravel()]
        return {
            "rna": rna_means,
            "dnase": dnase_means,
            "neighbor": neighbor_mean,
            "splice": splice_flat,
            "eps": math.e * 1e-6,
        }

    def evaluate(self, locus: LocusTaskSpec, candidate_window_seq: str) -> EvalScorecard:
        import math

        client, dna_client = self._ensure_client()
        ref_full = self._fetch_hg38_sequence(locus)
        outputs = [
            dna_client.OutputType.RNA_SEQ,
            dna_client.OutputType.DNASE,
            dna_client.OutputType.SPLICE_SITES,
        ]
        ontologies = list(locus.ontology_terms.values())

        with self._lock:
            ref_stats = self._ref_pred_cache.get(locus.task_id)
        if ref_stats is None:
            ref_pred = client.predict_sequence(
                sequence=ref_full,
                requested_outputs=outputs,
                ontology_terms=ontologies,
            )
            ref_stats = self._summarize_tracks(ref_pred, locus)
            with self._lock:
                self._ref_pred_cache[locus.task_id] = ref_stats

        alt_full = _plant(ref_full, locus.window_start_in_locus, candidate_window_seq)
        alt_pred = client.predict_sequence(
            sequence=alt_full,
            requested_outputs=outputs,
            ontology_terms=ontologies,
        )
        alt_stats = self._summarize_tracks(alt_pred, locus)
        eps = 1e-4

        def _log2fc(alt_v: float, ref_v: float) -> float:
            return math.log2((max(0.0, alt_v) + eps) / (max(0.0, ref_v) + eps))

        target_rna = _log2fc(
            alt_stats["rna"][locus.target_tissue],
            ref_stats["rna"][locus.target_tissue],
        )
        target_dnase = _log2fc(
            alt_stats["dnase"][locus.target_tissue],
            ref_stats["dnase"][locus.target_tissue],
        )
        offtarget_rna = {
            t: _log2fc(alt_stats["rna"][t], ref_stats["rna"][t])
            for t in locus.offtarget_tissues
        }
        neighbor_rna = _log2fc(alt_stats["neighbor"], ref_stats["neighbor"])
        splice_delta = max(
            (abs(a - b) for a, b in zip(alt_stats["splice"], ref_stats["splice"])),
            default=0.0,
        )

        return compute_scorecard(
            locus,
            candidate_window_seq,
            target_rna_log2fc=target_rna,
            target_dnase_log2fc=target_dnase,
            offtarget_rna_log2fc=offtarget_rna,
            neighbor_rna_log2fc=neighbor_rna,
            splice_max_delta=splice_delta,
            oracle_source="live_alphagenome",
        )
