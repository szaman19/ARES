"""Norman 2019 Combinatorial CRISPRa Dataset & Knowledge Graph Loader (plus Mock Fixture)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_STORY_B_DIR = Path("/home/szaman5/ARES/.ares/cellgemma_feasibility/story_b")
DEFAULT_MODEL_INFO_DIR = Path("/home/szaman5/ARES/.ares/cellgemma_feasibility/model_info")

# Static biological stopwords excluded when extracting partner symbols from kg_sentences.json
_KG_STOPWORDS = frozenset(
    {
        "FUNCTIONAL",
        "INHIBITION",
        "ACTIVATION",
        "EXPRESSION",
        "BINDING",
        "CATALYSIS",
        "REACTION",
        "PTMOD",
        "PROTEIN",
        "GENE",
        "WITH",
        "FROM",
        "AND",
        "THE",
    }
)


def extract_kg_neighbors(
    kg_upper: dict[str, str],
    kg_resolved: dict[str, str],
    all_singles_set: set[str],
    *,
    max_neighbors: int = 6,
) -> dict[str, list[str]]:
    """Extract compact functional KG neighbor gene symbols for every single-gene perturbation."""
    out: dict[str, list[str]] = {}
    for g in sorted(all_singles_set):
        kg_key = kg_resolved.get(g, g.upper())
        txt = kg_upper.get(kg_key, "")
        neighbors: list[str] = []
        for line in txt.splitlines()[1:30]:
            for tok in line.strip().split():
                tu = re.sub(r"[^A-Z0-9\-]", "", tok.upper())
                if (
                    tu
                    and len(tu) >= 2
                    and tu != g.upper()
                    and tu not in _KG_STOPWORDS
                    and any(ch.isalpha() for ch in tu)
                ):
                    if tu not in neighbors:
                        neighbors.append(tu)
                if len(neighbors) >= max_neighbors * 2:
                    break
            if len(neighbors) >= max_neighbors * 2:
                break
        in_lib = [n for n in neighbors if n in all_singles_set]
        ext = [n for n in neighbors if n not in all_singles_set]
        out[g] = (in_lib + ext)[:max_neighbors]
    return out


@dataclass
class NormanDataset:
    """In-memory Norman 2019 pseudobulk expression deltas + p-values + CellGemma KG.

    Supports both NumPy arrays (real dataset inside `.ares/venv-gpu` or `.ares/venv-cellgemma`)
    and pure-Python nested lists (lightweight mock fixture inside `.venv` without NumPy).
    """

    genes: list[str]
    gene_to_idx: dict[str, int]
    perts: list[str]
    pert_to_idx: dict[str, int]
    singles: list[str]
    pairs: list[str]
    delta_log1p: Any
    pval: Any
    kg_text: dict[str, str]
    kg_neighbors: dict[str, list[str]]
    valid_partners: dict[str, list[str]]
    kg_resolved: dict[str, str]

    def canonicalize_pert(self, raw: str | list[str] | tuple[str, ...]) -> str | None:
        """Normalize ``'A_B'``, ``'B_A'``, ``'A+B'``, or ``['A', 'B']`` into a library pert key."""
        if isinstance(raw, (list, tuple)):
            tokens = [str(x).strip().upper() for x in raw if str(x).strip()]
        else:
            s = str(raw).strip().upper()
            if not s:
                return None
            for sep in ("+", "/", ",", " ", "|"):
                if sep in s:
                    tokens = [t.strip() for t in s.replace("_", sep).split(sep) if t.strip()]
                    break
            else:
                tokens = [t.strip() for t in s.split("_") if t.strip()]

        if len(tokens) == 1:
            g = tokens[0]
            return g if g in self.pert_to_idx else None
        if len(tokens) == 2:
            a, b = tokens[0], tokens[1]
            for cand in (f"{a}_{b}", f"{b}_{a}"):
                if cand in self.pert_to_idx:
                    return cand
        return None

    def get_delta(self, pert_canonical: str, gene: str) -> float:
        ri = self.pert_to_idx.get(pert_canonical)
        gi = self.gene_to_idx.get(gene.upper())
        if ri is None or gi is None:
            return 0.0
        return float(self.delta_log1p[ri][gi])

    def get_pval(self, pert_canonical: str, gene: str) -> float:
        ri = self.pert_to_idx.get(pert_canonical)
        gi = self.gene_to_idx.get(gene.upper())
        if ri is None or gi is None:
            return 1.0
        return float(self.pval[ri][gi])

    def count_hits(
        self,
        pert_canonical: str,
        marker_genes: list[str],
        threshold: float,
        p_max: float = 0.01,
    ) -> int:
        ri = self.pert_to_idx.get(pert_canonical)
        if ri is None:
            return 0
        row_d = self.delta_log1p[ri]
        row_p = self.pval[ri]
        hits = 0
        for g in marker_genes:
            gi = self.gene_to_idx.get(g.upper())
            if gi is not None and float(row_d[gi]) >= threshold and float(row_p[gi]) < p_max:
                hits += 1
        return hits

    def mean_delta(self, pert_canonical: str, marker_genes: list[str]) -> float:
        ri = self.pert_to_idx.get(pert_canonical)
        if ri is None:
            return 0.0
        row_d = self.delta_log1p[ri]
        vals = [float(row_d[self.gene_to_idx[g.upper()]]) for g in marker_genes if g.upper() in self.gene_to_idx]
        return sum(vals) / len(vals) if vals else 0.0

    def marker_deltas(self, pert_canonical: str, marker_genes: list[str]) -> dict[str, float]:
        return {g: round(self.get_delta(pert_canonical, g), 3) for g in marker_genes}

    def top_up_genes(self, pert_canonical: str, k: int = 8, p_max: float = 0.01) -> list[tuple[str, float]]:
        ri = self.pert_to_idx.get(pert_canonical)
        if ri is None:
            return []
        row_d = self.delta_log1p[ri]
        row_p = self.pval[ri]
        scored = [
            (float(row_d[i]), self.genes[i])
            for i in range(len(self.genes))
            if float(row_p[i]) < p_max and float(row_d[i]) > 0.0
        ]
        scored.sort(reverse=True)
        return [(g, round(val, 3)) for val, g in scored[:k]]

    def top_degs_payload(self, pert_canonical: str, k: int = 120) -> dict[str, Any]:
        ri = self.pert_to_idx.get(pert_canonical)
        if ri is None:
            return {"perturbation": pert_canonical, "degs": []}
        row_d = self.delta_log1p[ri]
        row_p = self.pval[ri]
        scored = sorted(
            range(len(self.genes)),
            key=lambda i: abs(float(row_d[i])),
            reverse=True,
        )[:k]
        return {
            "perturbation": pert_canonical,
            "is_pair": "_" in pert_canonical,
            "top_degs": [
                {
                    "gene": self.genes[i],
                    "delta_log1p": round(float(row_d[i]), 4),
                    "pval": float(f"{float(row_p[i]):.3e}"),
                }
                for i in scored
            ],
        }


def build_valid_partners_map(singles: list[str], pairs: list[str]) -> dict[str, list[str]]:
    partners: dict[str, set[str]] = {g: set() for g in singles}
    for p in pairs:
        parts = p.split("_")
        if len(parts) != 2:
            continue
        a, b = parts
        partners.setdefault(a, set()).add(b)
        partners.setdefault(b, set()).add(a)
    return {g: sorted(ps) for g, ps in partners.items()}


def load_real_norman_dataset(
    story_b_dir: Path = DEFAULT_STORY_B_DIR,
    model_info_dir: Path = DEFAULT_MODEL_INFO_DIR,
) -> NormanDataset:
    """Load preprocessed Norman 2019 Perturb-seq pseudobulk ground truth and KG sentences."""
    import numpy as np  # lazy import so pure-Python `.venv` can import mock fixtures cleanly

    meta_path = story_b_dir / "norman_meta.json"
    npz_path = story_b_dir / "norman_pseudobulk.npz"
    kg_path = model_info_dir / "kg_sentences.json"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    npz = np.load(npz_path, allow_pickle=False)
    genes = [str(g).upper() for g in npz["genes"]]
    perts = [str(p).upper() for p in npz["perts"]]
    delta_mat = npz["delta_log1p"]
    pval_mat = npz["pval"]

    singles = [str(s).upper() for s in meta["singles"]]
    pairs = [str(p).upper() for p in meta["pairs"]]
    kg_resolved = {str(k).upper(): str(v).upper() for k, v in meta.get("kg_resolved", {}).items()}

    kg_raw = json.loads(kg_path.read_text(encoding="utf-8"))
    kg_upper = {str(k).upper(): str(v) for k, v in kg_raw.items()}
    kg_text: dict[str, str] = {}
    for g in singles:
        kg_key = kg_resolved.get(g, g)
        if kg_key in kg_upper:
            kg_text[g] = kg_upper[kg_key]

    singles_set = set(singles)
    kg_neighbors = extract_kg_neighbors(kg_upper, kg_resolved, singles_set)
    valid_partners = build_valid_partners_map(singles, pairs)

    return NormanDataset(
        genes=genes,
        gene_to_idx={g: i for i, g in enumerate(genes)},
        perts=perts,
        pert_to_idx={p: i for i, p in enumerate(perts)},
        singles=singles,
        pairs=pairs,
        delta_log1p=delta_mat,
        pval=pval_mat,
        kg_text=kg_text,
        kg_neighbors=kg_neighbors,
        valid_partners=valid_partners,
        kg_resolved=kg_resolved,
    )


def create_mock_norman_dataset() -> NormanDataset:
    """Create a pure-Python offline fixture matching Story B synergy structure (0 single winners)."""
    genes = [
        "HBG1",
        "HBG2",
        "HBZ",
        "HBA1",
        "ALAS2",
        "GYPB",
        "ISG15",
        "STAT1",
        "UBE2L6",
        "BST2",
        "TXNIP",
        "BTG2",
        "LMNA",
        "CAP1",
        "FILIP1L",
        "LST1",
        "TYROBP",
        "AIF1",
        "CSF3R",
        "CLC",
        "CDKN1A",
        "BTG1",
        "GADD45A",
    ]
    singles = ["KLF1", "MAPK1", "IKZF3", "IRF1", "FEV", "CBFA2T3", "CEBPE", "CEBPA", "DECOY1", "DECOY2"]
    pairs = [
        "KLF1_CEBPA",
        "KLF1_FEV",
        "MAPK1_IKZF3",
        "MAPK1_IRF1",
        "FEV_CBFA2T3",
        "CEBPE_CEBPA",
        "DECOY1_DECOY2",
        "IKZF3_IRF1",
    ]
    perts = singles + pairs
    gidx = {g: i for i, g in enumerate(genes)}

    delta_mat = [[0.02 for _ in genes] for _ in perts]
    pval_mat = [[0.5 for _ in genes] for _ in perts]

    def set_vals(pert: str, updates: dict[str, float]) -> None:
        ri = perts.index(pert)
        for g, v in updates.items():
            gi = gidx[g]
            delta_mat[ri][gi] = v
            pval_mat[ri][gi] = 1e-6 if abs(v) >= 0.20 else 0.4

    # Singles activate at most ONE program (0 single winners)
    set_vals("KLF1", {"HBG1": 0.9, "HBG2": 0.8, "HBZ": 0.7, "ALAS2": 0.6, "GYPB": 0.5})
    set_vals("MAPK1", {"HBG1": 0.35, "HBG2": 0.32, "ALAS2": 0.30})
    set_vals("IKZF3", {"ISG15": 0.22, "STAT1": 0.21, "HBG1": 0.15})
    set_vals("IRF1", {"ISG15": 1.1, "STAT1": 0.9, "UBE2L6": 0.8, "BST2": 0.7})
    set_vals("FEV", {"TXNIP": 0.40, "BTG2": 0.35, "HBG2": 0.28})
    set_vals("CBFA2T3", {"HBZ": 0.42, "ALAS2": 0.36, "LMNA": 0.18})
    set_vals("CEBPE", {"LST1": 1.2, "TYROBP": 0.8, "AIF1": 0.9, "CSF3R": 0.5})
    set_vals("CEBPA", {"CDKN1A": 0.7, "BTG2": 0.5, "LST1": 0.4})
    set_vals("DECOY1", {"CAP1": 0.1})
    set_vals("DECOY2", {"CLC": 0.1})

    # Pairs: MAPK1_IKZF3 wins T2 (emergent synergy!), FEV_CBFA2T3 wins T5, CEBPE_CEBPA wins T3
    set_vals(
        "MAPK1_IKZF3",
        {"HBG1": 0.85, "HBG2": 0.80, "HBZ": 0.65, "ALAS2": 0.70, "GYPB": 0.55, "ISG15": 0.60, "STAT1": 0.52, "BST2": 0.45},
    )
    set_vals(
        "FEV_CBFA2T3",
        {"TXNIP": 0.75, "BTG2": 0.68, "LMNA": 0.45, "CAP1": 0.42, "FILIP1L": 0.38, "HBZ": 0.92, "HBG2": 0.88, "GYPB": 0.61, "ALAS2": 0.84},
    )
    set_vals(
        "CEBPE_CEBPA",
        {"LST1": 1.4, "TYROBP": 0.95, "AIF1": 1.1, "CSF3R": 0.65, "CDKN1A": 0.85, "BTG2": 0.6, "GADD45A": 0.4},
    )
    set_vals("KLF1_CEBPA", {"HBG1": 0.6, "HBG2": 0.5, "CDKN1A": 0.4})

    kg_text = {
        "KLF1": "KLF1 is an erythroid transcription factor driving globin HBG1/HBG2 expression.\nfunctional GATA1\nactivation HBG1",
        "MAPK1": "MAPK1 (ERK2) signaling regulates erythroid and hematopoietic differentiation.\nfunctional IKZF3\nactivation HBG1",
        "IKZF3": "IKZF3 (Aiolos) lymphoid/hematopoietic transcription factor interacting with MAPK1 and interferon pathways.\nfunctional MAPK1\nactivation STAT1",
        "IRF1": "IRF1 drives interferon-stimulated genes ISG15, STAT1, UBE2L6, BST2.\nfunctional STAT1\nactivation ISG15",
        "FEV": "FEV ETS transcription factor regulating erythroid stress/arrest genes TXNIP and BTG2.\nfunctional CBFA2T3\nactivation TXNIP",
        "CBFA2T3": "CBFA2T3 (ETO2) erythroid transcriptional cofactor Partnering with FEV to induce globin and stress response.\nfunctional FEV\nactivation HBZ",
        "CEBPE": "CEBPE myeloid transcription factor inducing LST1, TYROBP, AIF1, CSF3R.\nfunctional CEBPA\nactivation LST1",
        "CEBPA": "CEBPA CCAAT/enhancer-binding factor promoting myeloid differentiation and CDKN1A cell-cycle arrest.\nfunctional CEBPE\nactivation CDKN1A",
        "DECOY1": "DECOY1 control factor with minimal effect.\nfunctional DECOY2",
        "DECOY2": "DECOY2 uncharacterized control factor.\nfunctional DECOY1",
    }
    kg_upper = {k: v for k, v in kg_text.items()}
    kg_resolved = {g: g for g in singles}
    kg_neighbors = extract_kg_neighbors(kg_upper, kg_resolved, set(singles))
    valid_partners = build_valid_partners_map(singles, pairs)

    return NormanDataset(
        genes=genes,
        gene_to_idx=gidx,
        perts=perts,
        pert_to_idx={p: i for i, p in enumerate(perts)},
        singles=singles,
        pairs=pairs,
        delta_log1p=delta_mat,
        pval=pval_mat,
        kg_text=kg_text,
        kg_neighbors=kg_neighbors,
        valid_partners=valid_partners,
        kg_resolved=kg_resolved,
    )
