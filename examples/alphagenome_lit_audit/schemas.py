"""Flat, small-LLM-friendly Pydantic schemas for Literature-vs-AlphaGenome auditing."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ClaimDirection = Literal["increase", "decrease", "disrupt_splicing", "unclear"]
ClaimMechanism = Literal["promoter", "enhancer", "splicing", "coding_or_structure", "other"]
AuditVerdictLabel = Literal[
    "reproduced",
    "mechanism_mismatch",
    "tissue_mismatch",
    "contradicted",
    "model_limitation",
    "unverified",
    "abstract_typo_recovered",
]
ConfidenceLabel = Literal["high", "medium", "low"]


class PaperRecord(BaseModel):
    """Structured open-access paper record (JATS XML or plain text; zero PDFs)."""

    paper_id: str
    pmcid: str
    title: str
    year: int
    source_url: str
    raw_xml_or_text: str
    ground_truth: dict[str, Any] | None = None


class ExtractedClaim(BaseModel):
    """Structured regulatory variant claim extracted from bounded paper passages."""

    has_verifiable_claim: bool
    variant_mention: str | None = None
    gene: str | None = None
    tissue: str | None = None
    claimed_direction: ClaimDirection = "unclear"
    claimed_mechanism: ClaimMechanism = "other"
    evidence_quote: str = ""


class GroundedClaim(BaseModel):
    """Deterministically resolved genomic coordinate and tissue ontology claim."""

    paper_id: str
    grounded: bool
    variant_id: str | None = None
    rsid: str | None = None
    gene: str | None = None
    ontology_curie: str | None = None
    biosample_name: str | None = None
    ungrounded_reason: str | None = None
    claim: ExtractedClaim


class AlphaGenomeAuditScorecard(BaseModel):
    """Compact deterministic AlphaGenome verification scorecard for one variant."""

    variant_id: str
    gene: str
    claimed_tissue: str
    claimed_rna_log2fc: float
    claimed_dnase_log2fc: float
    splice_max_delta: float
    top_discovery_tissue: str
    top_discovery_gene: str
    top_discovery_rna_log2fc: float
    max_quantile_score: float
    atlas_url: str
    note: str = ""


class AuditVerdict(BaseModel):
    """Final mechanistic reconciliation verdict comparing claim vs AlphaGenome."""

    verdict: AuditVerdictLabel
    confidence: ConfidenceLabel
    rationale: str = Field(default="")
