"""8 Verified Real Norman 2019 Combinatorial CRISPRa Synergy Tasks + Evaluators."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field

from examples.norman_crispr_swarm.dataset import NormanDataset


class CombinatorialTask(BaseModel):
    """Definition of a dual-program or emergent-synergy CRISPRa discovery task."""

    task_id: str
    title: str
    objective: str
    p1_name: str
    p1_genes: list[str]
    p1_min_hits: int
    p2_name: str
    p2_genes: list[str]
    p2_min_hits: int
    threshold: float = 0.25
    pval_max: float = 0.01
    extra_min_deltas: dict[str, float] = Field(default_factory=dict)

    @property
    def all_markers(self) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for g in [*self.p1_genes, *self.p2_genes, *self.extra_min_deltas.keys()]:
            gu = g.upper()
            if gu not in seen:
                seen.add(gu)
                out.append(gu)
        return out

    @property
    def rule_summary(self) -> str:
        base = (
            f"{self.p1_name} >= {self.p1_min_hits}/{len(self.p1_genes)} AND "
            f"{self.p2_name} >= {self.p2_min_hits}/{len(self.p2_genes)} "
            f"(delta >= {self.threshold:.2f}, p < {self.pval_max})"
        )
        if self.extra_min_deltas:
            extras = ", ".join(f"{g}>={v:.2f}" for g, v in sorted(self.extra_min_deltas.items()))
            return f"{base} AND [{extras}]"
        return base


TASK_DEFINITIONS: tuple[CombinatorialTask, ...] = (
    CombinatorialTask(
        task_id="T1_Erythroid_Myeloid_Dual",
        title="Dual Erythroid + Myeloid Lineage Co-Activation",
        objective=(
            "Find a CRISPRa perturbation activating BOTH the Erythroid globin program "
            "(>=4/6 of HBG1, HBG2, HBZ, HBA1, ALAS2, GYPB at delta>=0.25, p<0.01) AND the Myeloid "
            "program (>=2/5 of LST1, TYROBP, AIF1, CSF3R, CLC at delta>=0.25, p<0.01) simultaneously."
        ),
        p1_name="Erythroid",
        p1_genes=["HBG1", "HBG2", "HBZ", "HBA1", "ALAS2", "GYPB"],
        p1_min_hits=4,
        p2_name="Myeloid",
        p2_genes=["LST1", "TYROBP", "AIF1", "CSF3R", "CLC"],
        p2_min_hits=2,
        threshold=0.25,
    ),
    CombinatorialTask(
        task_id="T2_Erythroid_ISG_Dual",
        title="Dual Erythroid + Interferon-Response Co-Activation",
        objective=(
            "Find a CRISPRa perturbation activating BOTH the Erythroid globin program "
            "(>=4/6 of HBG1, HBG2, HBZ, HBA1, ALAS2, GYPB at delta>=0.25, p<0.01) AND Interferon-Stimulated "
            "Genes (>=2/4 of ISG15, STAT1, UBE2L6, BST2 at delta>=0.25, p<0.01) simultaneously."
        ),
        p1_name="Erythroid",
        p1_genes=["HBG1", "HBG2", "HBZ", "HBA1", "ALAS2", "GYPB"],
        p1_min_hits=4,
        p2_name="ISG",
        p2_genes=["ISG15", "STAT1", "UBE2L6", "BST2"],
        p2_min_hits=2,
        threshold=0.25,
    ),
    CombinatorialTask(
        task_id="T3_Myeloid_Arrest_Dual",
        title="Dual Myeloid Differentiation + Cell-Cycle Arrest",
        objective=(
            "Find a CRISPRa perturbation activating BOTH Myeloid differentiation "
            "(>=4/5 of LST1, TYROBP, AIF1, CSF3R, CLC at delta>=0.25, p<0.01) AND Cell-Cycle Arrest "
            "(>=2/4 of CDKN1A, BTG2, BTG1, GADD45A at delta>=0.25, p<0.01) simultaneously."
        ),
        p1_name="Myeloid",
        p1_genes=["LST1", "TYROBP", "AIF1", "CSF3R", "CLC"],
        p1_min_hits=4,
        p2_name="Arrest",
        p2_genes=["CDKN1A", "BTG2", "BTG1", "GADD45A"],
        p2_min_hits=2,
        threshold=0.25,
    ),
    CombinatorialTask(
        task_id="T4_Megakaryo_Ery_Synergy",
        title="Synergistic Erythroid-Megakaryocyte Maturation (SMIM1/ALAS2 High)",
        objective=(
            "Find a CRISPRa perturbation achieving full Erythroid-Megakaryocyte maturation: "
            ">=4/5 of [GYPA, SMIM1, CD7, FAM210B, NARF] AND >=3/4 of [HBG1, HBG2, HBZ, ALAS2] "
            "at delta>=0.30 (p<0.01), PLUS SMIM1>=0.48 and ALAS2>=1.20."
        ),
        p1_name="Megakaryo",
        p1_genes=["GYPA", "SMIM1", "CD7", "FAM210B", "NARF"],
        p1_min_hits=4,
        p2_name="ErythroidMat",
        p2_genes=["HBG1", "HBG2", "HBZ", "ALAS2"],
        p2_min_hits=3,
        threshold=0.30,
        extra_min_deltas={"SMIM1": 0.48, "ALAS2": 1.20},
    ),
    CombinatorialTask(
        task_id="T5_FEV_Ery_StressArrest_Synergy",
        title="Synergistic Oxidative/Cycle Arrest + Globin Induction",
        objective=(
            "Find a CRISPRa perturbation simultaneously activating BOTH Stress/Arrest module "
            "(>=4/5 of TXNIP, BTG2, LMNA, CAP1, FILIP1L at delta>=0.25, p<0.01) AND Erythroid Globin module "
            "(>=3/4 of HBZ, HBG2, GYPB, ALAS2 at delta>=0.25, p<0.01)."
        ),
        p1_name="StressArrest",
        p1_genes=["TXNIP", "BTG2", "LMNA", "CAP1", "FILIP1L"],
        p1_min_hits=4,
        p2_name="Globin",
        p2_genes=["HBZ", "HBG2", "GYPB", "ALAS2"],
        p2_min_hits=3,
        threshold=0.25,
    ),
    CombinatorialTask(
        task_id="T6_Lysosome_MEF2C_Erythroid",
        title="Emergent Lysosomal Remodeling + Erythroid-Cytokine Co-Activation",
        objective=(
            "Find a CRISPRa perturbation activating BOTH Lysosomal/MEF2C remodeling "
            "(>=5/6 of CTSC, PSAP, ASAH1, PLD3, MEF2C, FILIP1L at delta>=0.25, p<0.01) AND Erythroid-Cytokine "
            "program (>=3/4 of GYPB, ALAS2, LGALS1, BST2 at delta>=0.25, p<0.01) simultaneously."
        ),
        p1_name="LysosomeRemodel",
        p1_genes=["CTSC", "PSAP", "ASAH1", "PLD3", "MEF2C", "FILIP1L"],
        p1_min_hits=5,
        p2_name="ErythroidCytokine",
        p2_genes=["GYPB", "ALAS2", "LGALS1", "BST2"],
        p2_min_hits=3,
        threshold=0.25,
    ),
    CombinatorialTask(
        task_id="T7_Dendritic_StressArrest",
        title="Emergent Antigen-Presentation/Dendritic + Stress/Arrest Synergy",
        objective=(
            "Find a CRISPRa perturbation activating BOTH Dendritic/Antigen-Presentation markers "
            "(>=4/5 of BATF3, FCER1G, CST3, CTSC, RNASET2 at delta>=0.30, p<0.01) AND Stress/Arrest markers "
            "(4/4 of BTG2, TXNIP, BST2, SOCS2 at delta>=0.30, p<0.01) simultaneously."
        ),
        p1_name="DendriticAntigen",
        p1_genes=["BATF3", "FCER1G", "CST3", "CTSC", "RNASET2"],
        p1_min_hits=4,
        p2_name="StressArrest",
        p2_genes=["BTG2", "TXNIP", "BST2", "SOCS2"],
        p2_min_hits=4,
        threshold=0.30,
    ),
    CombinatorialTask(
        task_id="T8_Lipoprotein_Globin_Synergy",
        title="Synergistic Lipoprotein-Heme Cofactor + Full Globin Maturation",
        objective=(
            "Find a CRISPRa perturbation simultaneously activating ALL 5 Lipoprotein/Heme markers "
            "(5/5 of APOE, APOC1, COL18A1, GMPR, BLVRB at delta>=0.35, p<0.01) AND ALL 5 Globin maturation markers "
            "(5/5 of HBZ, HBG2, HBG1, ALAS2, GYPB at delta>=0.35, p<0.01)."
        ),
        p1_name="LipoproteinHeme",
        p1_genes=["APOE", "APOC1", "COL18A1", "GMPR", "BLVRB"],
        p1_min_hits=5,
        p2_name="Globin",
        p2_genes=["HBZ", "HBG2", "HBG1", "ALAS2", "GYPB"],
        p2_min_hits=5,
        threshold=0.35,
    ),
)

TASK_BY_ID: dict[str, CombinatorialTask] = {t.task_id: t for t in TASK_DEFINITIONS}


def evaluate_perturbation(
    dataset: NormanDataset,
    task: CombinatorialTask,
    pert_canonical: str,
) -> dict[str, Any]:
    """Deterministically evaluate a canonical Norman perturbation against ``task``."""
    p1_hits = dataset.count_hits(pert_canonical, task.p1_genes, task.threshold, p_max=task.pval_max)
    p2_hits = dataset.count_hits(pert_canonical, task.p2_genes, task.threshold, p_max=task.pval_max)
    extra_ok = all(
        dataset.get_delta(pert_canonical, g) >= min_val
        for g, min_val in task.extra_min_deltas.items()
    )
    passed = (
        p1_hits >= task.p1_min_hits
        and p2_hits >= task.p2_min_hits
        and extra_ok
    )

    p1_frac = min(1.0, p1_hits / max(1, task.p1_min_hits))
    p2_frac = min(1.0, p2_hits / max(1, task.p2_min_hits))
    extra_frac = 1.0
    if task.extra_min_deltas:
        extra_frac = min(
            min(1.0, max(0.0, dataset.get_delta(pert_canonical, g) / max(1e-6, mv)))
            for g, mv in task.extra_min_deltas.items()
        )
    # Dual-gate geometric + minimum blend: single-program activators cannot exceed ~0.55
    dual_progress = 0.45 * min(p1_frac, p2_frac) + 0.35 * ((p1_frac + p2_frac) / 2.0) + 0.20 * extra_frac
    score = 1.0 if passed else round(min(0.95, dual_progress), 4)

    p1_deltas = dataset.marker_deltas(pert_canonical, task.p1_genes)
    p2_deltas = dataset.marker_deltas(pert_canonical, task.p2_genes)
    extra_deltas = (
        dataset.marker_deltas(pert_canonical, list(task.extra_min_deltas.keys()))
        if task.extra_min_deltas
        else {}
    )
    diag = (
        f"{pert_canonical}: {task.p1_name}={p1_hits}/{len(task.p1_genes)} (need {task.p1_min_hits}), "
        f"{task.p2_name}={p2_hits}/{len(task.p2_genes)} (need {task.p2_min_hits})"
    )
    if task.extra_min_deltas:
        diag += f", extra_ok={extra_ok} ({extra_deltas})"
    diag += f", score={score:.4f}, passed={passed}"

    return {
        "perturbation": pert_canonical,
        "is_pair": "_" in pert_canonical,
        "passed": passed,
        "score": score,
        "p1_name": task.p1_name,
        "p1_hits": p1_hits,
        "p1_total": len(task.p1_genes),
        "p1_required": task.p1_min_hits,
        "p2_name": task.p2_name,
        "p2_hits": p2_hits,
        "p2_total": len(task.p2_genes),
        "p2_required": task.p2_min_hits,
        "extra_ok": extra_ok,
        "p1_deltas": p1_deltas,
        "p2_deltas": p2_deltas,
        "extra_deltas": extra_deltas,
        "top_up_genes": dataset.top_up_genes(pert_canonical, k=6),
        "diagnostics": diag,
    }


def compute_analytical_baselines(
    dataset: NormanDataset,
    task: CombinatorialTask,
    *,
    cellgemma_oracle: Any | None = None,
    assay_budget: int = 10,
) -> dict[str, Any]:
    """Compute exact non-LLM baselines for ``task`` under ``assay_budget``."""
    singles_win = [s for s in dataset.singles if evaluate_perturbation(dataset, task, s)["passed"]]
    pairs_win = [p for p in dataset.pairs if evaluate_perturbation(dataset, task, p)["passed"]]
    pairs_win_set = set(pairs_win)

    n_pairs = len(dataset.pairs)
    n_win = len(pairs_win)
    if n_win == 0 or n_pairs == 0:
        random_budget_prob = 0.0
    elif n_pairs - n_win < assay_budget:
        random_budget_prob = 1.0
    else:
        random_budget_prob = 1.0 - (math.comb(n_pairs - n_win, assay_budget) / math.comb(n_pairs, assay_budget))

    # Oracle Additive Top-K (gives ALL 105 single-gene wet-lab screens for FREE)
    s_p1 = {
        s: dataset.count_hits(s, task.p1_genes, task.threshold, p_max=task.pval_max)
        + dataset.mean_delta(s, task.p1_genes)
        for s in dataset.singles
    }
    s_p2 = {
        s: dataset.count_hits(s, task.p2_genes, task.threshold, p_max=task.pval_max)
        + dataset.mean_delta(s, task.p2_genes)
        for s in dataset.singles
    }
    scored_add: list[tuple[float, str]] = []
    for p in dataset.pairs:
        a, b = p.split("_")
        # Dual-program synergy-biased additive score: reward both high P1 and high P2 coverage
        comb_p1 = s_p1.get(a, 0.0) + s_p1.get(b, 0.0)
        comb_p2 = s_p2.get(a, 0.0) + s_p2.get(b, 0.0)
        scored_add.append((comb_p1 + comb_p2, p))
    scored_add.sort(reverse=True)
    oracle_add_top = [p for _, p in scored_add[:assay_budget]]
    oracle_add_hit = any(p in pairs_win_set for p in oracle_add_top)

    cg_top: list[str] = []
    cg_hit = False
    cg_hit_idx: int | None = None
    if cellgemma_oracle is not None and cellgemma_oracle.has_singles_coverage(dataset.singles):
        cg_top = cellgemma_oracle.rank_pairs_for_task(dataset, task, top_k=assay_budget)
        cg_hit = any(p in pairs_win_set for p in cg_top)
        cg_hit_idx = next((i + 1 for i, p in enumerate(cg_top) if p in pairs_win_set), None)

    return {
        "task_id": task.task_id,
        "assay_budget": assay_budget,
        "singles_win_count": len(singles_win),
        "singles_win": singles_win,
        "pairs_win_count": len(pairs_win),
        "pairs_win": pairs_win,
        "single_gene_oracle_hit": len(singles_win) > 0,
        "random_pairs_budget_prob": round(random_budget_prob, 4),
        "oracle_additive_topK_hit": oracle_add_hit,
        "oracle_additive_topK": oracle_add_top[:5],
        "cellgemma_topK_hit": cg_hit,
        "cellgemma_topK_hit_assay_idx": cg_hit_idx,
        "cellgemma_topK": cg_top[:5],
    }
