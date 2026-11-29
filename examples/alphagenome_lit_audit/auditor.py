"""Deterministic AlphaGenome auditor interfaces, disk cache, mock oracle, and live SDK client."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import urllib.parse
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from examples.alphagenome_lit_audit.schemas import AlphaGenomeAuditScorecard


def build_atlas_url(variant_id: str, biosample_name: str | None = None) -> str:
    """Construct a clickable AlphaGenome Atlas deep-link for a 1-based VCF variant."""
    params: dict[str, str] = {
        "q": variant_id,
        "m": "variant",
        "lItems": "avi,section:RNA_SEQ,section:DNASE,section:SPLICE_SITES",
    }
    if biosample_name:
        params["f"] = f"BIOSAMPLE_NAME:{biosample_name}"
    query = urllib.parse.urlencode(params, safe=":,")
    return f"https://deepmind.google.com/science/alphagenome/atlas?{query}"


@runtime_checkable
class AlphaGenomeAuditor(Protocol):
    """Protocol for blind deterministic AlphaGenome variant verification."""

    def audit_variant(
        self,
        variant_id: str,
        gene: str | None,
        ontology_curie: str | None,
        biosample_name: str | None,
    ) -> AlphaGenomeAuditScorecard:
        """Score a variant and return a compact AlphaGenomeAuditScorecard."""
        ...


class DiskCacheAuditor:
    """Thread-safe JSON disk cache wrapping an AlphaGenomeAuditor."""

    def __init__(self, inner: AlphaGenomeAuditor, cache_dir: str | Path) -> None:
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.unique_calls = 0
        self.cache_hits = 0

    def _cache_path(
        self,
        variant_id: str,
        gene: str | None,
        ontology_curie: str | None,
        biosample_name: str | None,
    ) -> Path:
        raw_key = json.dumps(
            {
                "variant_id": variant_id,
                "gene": gene or "",
                "ontology_curie": ontology_curie or "",
                "biosample_name": biosample_name or "",
            },
            sort_keys=True,
        ).encode("utf-8")
        digest = hashlib.sha256(raw_key).hexdigest()[:24]
        return self.cache_dir / f"{digest}.json"

    def audit_variant(
        self,
        variant_id: str,
        gene: str | None,
        ontology_curie: str | None,
        biosample_name: str | None,
    ) -> AlphaGenomeAuditScorecard:
        path = self._cache_path(variant_id, gene, ontology_curie, biosample_name)
        with self._lock:
            if path.exists():
                self.cache_hits += 1
                data = json.loads(path.read_text(encoding="utf-8"))
                return AlphaGenomeAuditScorecard.model_validate(data)

        # Call inner outside lock only if cache miss, or synchronize per key?
        # Synchronizing inside lock guarantees exact single call per unique key even under races.
        with self._lock:
            if path.exists():
                self.cache_hits += 1
                data = json.loads(path.read_text(encoding="utf-8"))
                return AlphaGenomeAuditScorecard.model_validate(data)
            self.unique_calls += 1
            scorecard = self.inner.audit_variant(variant_id, gene, ontology_curie, biosample_name)
            path.write_text(scorecard.model_dump_json(indent=2), encoding="utf-8")
            return scorecard


# Pre-calibrated realistic AlphaGenome scorecards for the 12-paper benchmark variants.
_BENCHMARK_SCORECARDS: dict[str, dict[str, Any]] = {
    "chr11:116837649:T>G": {
        "gene": "APOA1",
        "claimed_rna_log2fc": -0.04,
        "claimed_dnase_log2fc": 0.05,
        "splice_max_delta": 0.01,
        "top_discovery_tissue": "Heart_Left_Ventricle",
        "top_discovery_gene": "APOA1",
        "top_discovery_rna_log2fc": -0.82,
        "max_quantile_score": 0.996,
        "note": "Strongest predicted regulatory loss is in Heart_Left_Ventricle (-0.82 log2FC), not Liver gain.",
    },
    "chr1:109274968:G>T": {
        "gene": "SORT1",
        "claimed_rna_log2fc": 1.18,
        "claimed_dnase_log2fc": 0.94,
        "splice_max_delta": 0.01,
        "top_discovery_tissue": "Liver",
        "top_discovery_gene": "SORT1",
        "top_discovery_rna_log2fc": 1.18,
        "max_quantile_score": 0.999,
        "note": "rs12740374 creates a hepatic C/EBP enhancer strongly upregulating SORT1 in Liver.",
    },
    "chr2:60495265:G>A": {
        "gene": "BCL11A",
        "claimed_rna_log2fc": -0.95,
        "claimed_dnase_log2fc": -0.88,
        "splice_max_delta": 0.01,
        "top_discovery_tissue": "Erythroid_Progenitor",
        "top_discovery_gene": "BCL11A",
        "top_discovery_rna_log2fc": -0.95,
        "max_quantile_score": 0.998,
        "note": "+58kb erythroid enhancer disruption reduces BCL11A expression and chromatin accessibility.",
    },
    "chr16:53767042:T>C": {
        "gene": "FTO",
        "claimed_rna_log2fc": 0.03,
        "claimed_dnase_log2fc": 0.31,
        "splice_max_delta": 0.01,
        "top_discovery_tissue": "Adipose_Tissue",
        "top_discovery_gene": "IRX3",
        "top_discovery_rna_log2fc": 0.91,
        "max_quantile_score": 0.997,
        "note": "rs1421085 acts via long-range enhancer looping to distal IRX3 (+0.91 log2FC), not FTO (+0.03).",
    },
    "chr1:47239296:C>T": {
        "gene": "TAL1",
        "claimed_rna_log2fc": 1.42,
        "claimed_dnase_log2fc": 1.05,
        "splice_max_delta": 0.01,
        "top_discovery_tissue": "T_Cell",
        "top_discovery_gene": "TAL1",
        "top_discovery_rna_log2fc": 1.42,
        "max_quantile_score": 0.999,
        "note": "De novo MYB neo-enhancer activation drives strong TAL1 upregulation in T_Cell.",
    },
    "chr15:42387805:C>G": {
        "gene": "CAPN3",
        "claimed_rna_log2fc": -0.18,
        "claimed_dnase_log2fc": -0.02,
        "splice_max_delta": 0.78,
        "top_discovery_tissue": "Muscle_Skeletal",
        "top_discovery_gene": "CAPN3",
        "top_discovery_rna_log2fc": -0.18,
        "max_quantile_score": 0.999,
        "note": "Cryptic splice donor/acceptor activation (splice_max_delta=0.78) rather than enhancer loss.",
    },
    "chr2:121530927:G>A": {
        "gene": "RNU4ATAC",
        "claimed_rna_log2fc": 0.004,
        "claimed_dnase_log2fc": 0.002,
        "splice_max_delta": 0.005,
        "top_discovery_tissue": "Whole_Blood",
        "top_discovery_gene": "RNU4ATAC",
        "top_discovery_rna_log2fc": 0.004,
        "max_quantile_score": 0.998,
        "note": "Model limitation: structural snRNA variant yields high quantile (0.998) on near-zero raw score (0.004).",
    },
    "chr11:5227002:T>A": {
        "gene": "HBB",
        "claimed_rna_log2fc": 0.01,
        "claimed_dnase_log2fc": 0.01,
        "splice_max_delta": 0.02,
        "top_discovery_tissue": "Erythroid_Progenitor",
        "top_discovery_gene": "HBB",
        "top_discovery_rna_log2fc": 0.01,
        "max_quantile_score": 0.31,
        "note": "Model limitation: protein-coding Glu6Val missense substitution has negligible transcriptional delta.",
    },
    "chr8:11703100:C>T": {
        "gene": "GATA4",
        "claimed_rna_log2fc": -0.04,
        "claimed_dnase_log2fc": -0.02,
        "splice_max_delta": 0.01,
        "top_discovery_tissue": "Heart_Left_Ventricle",
        "top_discovery_gene": "GATA4",
        "top_discovery_rna_log2fc": -0.04,
        "max_quantile_score": 0.28,
        "note": "Contradicted: negligible/slightly negative predicted signal (-0.04 log2FC, quantile 0.28) vs claimed activation.",
    },
}


class MockAlphaGenomeAuditor:
    """Deterministic offline AlphaGenome oracle for the 12-paper benchmark and tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.call_count = 0
        self.calls: list[tuple[str, str | None, str | None]] = []

    def audit_variant(
        self,
        variant_id: str,
        gene: str | None,
        ontology_curie: str | None,
        biosample_name: str | None,
    ) -> AlphaGenomeAuditScorecard:
        with self._lock:
            self.call_count += 1
            self.calls.append((variant_id, gene, ontology_curie))

        claimed_tissue = biosample_name or ontology_curie or "Tissue_Unspecified"
        spec = _BENCHMARK_SCORECARDS.get(variant_id)
        if spec is not None:
            resolved_gene = gene or spec["gene"]
            return AlphaGenomeAuditScorecard(
                variant_id=variant_id,
                gene=resolved_gene,
                claimed_tissue=claimed_tissue,
                claimed_rna_log2fc=float(spec["claimed_rna_log2fc"]),
                claimed_dnase_log2fc=float(spec["claimed_dnase_log2fc"]),
                splice_max_delta=float(spec["splice_max_delta"]),
                top_discovery_tissue=str(spec["top_discovery_tissue"]),
                top_discovery_gene=str(spec["top_discovery_gene"]),
                top_discovery_rna_log2fc=float(spec["top_discovery_rna_log2fc"]),
                max_quantile_score=float(spec["max_quantile_score"]),
                atlas_url=build_atlas_url(variant_id, claimed_tissue),
                note=str(spec["note"]),
            )

        resolved_gene = gene or "UNKNOWN"
        return AlphaGenomeAuditScorecard(
            variant_id=variant_id,
            gene=resolved_gene,
            claimed_tissue=claimed_tissue,
            claimed_rna_log2fc=0.02,
            claimed_dnase_log2fc=0.01,
            splice_max_delta=0.01,
            top_discovery_tissue=claimed_tissue,
            top_discovery_gene=resolved_gene,
            top_discovery_rna_log2fc=0.02,
            max_quantile_score=0.35,
            atlas_url=build_atlas_url(variant_id, claimed_tissue),
            note="Default deterministic fallback scorecard for out-of-benchmark variant.",
        )


class LiveAlphaGenomeAuditor:
    """Live AlphaGenome gRPC client with strictly lazy imports and hard call-cap guardrail."""

    def __init__(self, api_key: str | None = None, *, max_live_calls: int = 3) -> None:
        if max_live_calls < 0:
            raise ValueError("max_live_calls must be >= 0")
        self._explicit_api_key = api_key
        self.max_live_calls = int(max_live_calls)
        self._lock = threading.Lock()
        self.live_calls = 0
        self._dna_model: Any = None

    def _load_api_key(self) -> str:
        if self._explicit_api_key:
            return self._explicit_api_key
        import dotenv  # lazy import

        dotenv.load_dotenv(os.path.expanduser("~/.env"))
        key = os.environ.get("ALPHAGENOME_API_KEY", "").strip()
        if not key:
            raise RuntimeError(
                "ALPHAGENOME_API_KEY is not set in environment or ~/.env; cannot run --live-alphagenome."
            )
        return key

    def audit_variant(
        self,
        variant_id: str,
        gene: str | None,
        ontology_curie: str | None,
        biosample_name: str | None,
    ) -> AlphaGenomeAuditScorecard:
        # Enforce hard live-API call limit BEFORE importing SDK or opening a gRPC call.
        with self._lock:
            if self.live_calls >= self.max_live_calls:
                raise RuntimeError(
                    f"Hard live AlphaGenome call limit reached ({self.live_calls}/{self.max_live_calls})."
                )
            self.live_calls += 1

        # Lazy imports so offline tests and module loads never require alphagenome or dotenv.
        try:
            from alphagenome.models.v1 import dna_client, variant_scorers  # type: ignore[import-not-found]
        except ImportError:
            from alphagenome.models import dna_client, variant_scorers  # type: ignore[import-not-found]
        from alphagenome.data import genome  # type: ignore[import-not-found]
        import pandas as pd

        api_key = self._load_api_key()
        chrom, pos_str, ref_alt = variant_id.split(":", 2)
        ref, alt = ref_alt.split(">", 1)
        pos = int(pos_str)
        seq_length = 2**20
        interval = genome.Interval(chrom, max(1, pos - seq_length // 2), pos + seq_length // 2)
        variant = genome.Variant(chrom, pos, ref, alt)

        with self._lock:
            if self._dna_model is None:
                self._dna_model = dna_client.create(
                    api_key=api_key,
                    address="dns:///gdmscience.googleapis.com:443",
                )
            dna_model = self._dna_model

        target_modalities = ("RNA_SEQ", "DNASE", "SPLICE_SITES", "SPLICE_SITE_USAGE")
        scorers = [
            variant_scorers.RECOMMENDED_VARIANT_SCORERS[m]
            for m in variant_scorers.RECOMMENDED_VARIANT_SCORERS
            if any(tok in m for tok in target_modalities)
            and "ACTIVE" not in m
            and "CAGE" not in m
            and "PROCAP" not in m
        ]
        if not scorers:
            scorers = list(variant_scorers.RECOMMENDED_VARIANT_SCORERS.values())

        scores_list = dna_model.score_variant(
            interval=interval,
            variant=variant,
            variant_scorers=scorers,
        )
        dfs = []
        for adata in scores_list:
            tidy = variant_scorers.tidy_scores([adata], match_gene_strand=True)
            if tidy is not None and not tidy.empty:
                dfs.append(tidy)

        claimed_tissue = biosample_name or ontology_curie or "Tissue_Unspecified"
        resolved_gene = gene or "UNKNOWN"
        if not dfs:
            return AlphaGenomeAuditScorecard(
                variant_id=variant_id,
                gene=resolved_gene,
                claimed_tissue=claimed_tissue,
                claimed_rna_log2fc=0.0,
                claimed_dnase_log2fc=0.0,
                splice_max_delta=0.0,
                top_discovery_tissue=claimed_tissue,
                top_discovery_gene=resolved_gene,
                top_discovery_rna_log2fc=0.0,
                max_quantile_score=0.0,
                atlas_url=build_atlas_url(variant_id, claimed_tissue),
                note="AlphaGenome returned empty score tables.",
            )

        df = pd.concat(dfs, ignore_index=True)
        for col in ("raw_score", "quantile_score"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        # Prefer exact ontology_curie match when available; otherwise fall back to biosample keywords.
        tissue_df = df.iloc[0:0]
        if ontology_curie and "ontology_curie" in df.columns:
            curie_mask = df["ontology_curie"].fillna("").astype(str) == ontology_curie
            if bool(curie_mask.any()):
                tissue_df = df[curie_mask]

        if (
            tissue_df.empty
            and "biosample_name" in df.columns
            and biosample_name
            and biosample_name != "Tissue_Unspecified"
        ):
            tissue_kw = [kw for kw in biosample_name.replace("_", " ").lower().split() if len(kw) > 2]
            if tissue_kw:
                tissue_mask = df["biosample_name"].fillna("").astype(str).str.lower().apply(
                    lambda name: bool(name) and any(kw in name for kw in tissue_kw)
                )
                tissue_df = df[tissue_mask]

        def _max_abs_raw(sub_df: Any, modality_prefix: str, target_gene: str | None = None) -> float:
            if sub_df.empty or "output_type" not in sub_df.columns:
                return 0.0
            m_df = sub_df[sub_df["output_type"].fillna("").astype(str).str.upper().str.contains(modality_prefix)]
            if m_df.empty:
                return 0.0
            if target_gene and target_gene != "UNKNOWN" and "gene_name" in m_df.columns:
                g_df = m_df[m_df["gene_name"].fillna("").astype(str).str.upper() == target_gene.upper()]
                if not g_df.empty:
                    m_df = g_df
            idx = m_df["raw_score"].abs().idxmax()
            return round(float(m_df.loc[idx, "raw_score"]), 4)

        scope_df = tissue_df if not tissue_df.empty else df
        claimed_rna = _max_abs_raw(scope_df, "RNA", resolved_gene)
        claimed_dnase = _max_abs_raw(scope_df, "DNASE")
        splice_delta = abs(_max_abs_raw(df, "SPLICE"))

        rna_df = (
            df[df["output_type"].fillna("").astype(str).str.upper().str.contains("RNA")]
            if "output_type" in df.columns
            else df
        )
        top_row = rna_df.loc[rna_df["raw_score"].abs().idxmax()] if not rna_df.empty else df.loc[df["raw_score"].abs().idxmax()]
        raw_top_tissue = top_row.get("biosample_name")
        raw_top_gene = top_row.get("gene_name")
        top_tissue = (
            claimed_tissue
            if raw_top_tissue is None or bool(pd.isna(raw_top_tissue)) or not str(raw_top_tissue).strip()
            else str(raw_top_tissue)
        )
        top_gene = (
            resolved_gene
            if raw_top_gene is None or bool(pd.isna(raw_top_gene)) or not str(raw_top_gene).strip()
            else str(raw_top_gene)
        )
        top_rna = round(float(top_row.get("raw_score", 0.0)), 4)
        max_q = round(float(df["quantile_score"].abs().max()), 4) if "quantile_score" in df.columns else 0.0

        return AlphaGenomeAuditScorecard(
            variant_id=variant_id,
            gene=resolved_gene,
            claimed_tissue=claimed_tissue,
            claimed_rna_log2fc=claimed_rna,
            claimed_dnase_log2fc=claimed_dnase,
            splice_max_delta=round(splice_delta, 4),
            top_discovery_tissue=top_tissue,
            top_discovery_gene=top_gene,
            top_discovery_rna_log2fc=top_rna,
            max_quantile_score=max_q,
            atlas_url=build_atlas_url(variant_id, claimed_tissue),
            note=(
                f"Live AlphaGenome 1MB score_variant: top_gene={top_gene} in {top_tissue} "
                f"({top_rna:+.4f}), splice_max_delta={splice_delta:.4f}, max_quantile={max_q:.4f}."
            ),
        )
