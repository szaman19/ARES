"""ARES Regime C example: Literature-vs-AlphaGenome Mechanistic Auditing."""

from examples.alphagenome_lit_audit.auditor import (
    AlphaGenomeAuditor,
    DiskCacheAuditor,
    LiveAlphaGenomeAuditor,
    MockAlphaGenomeAuditor,
    build_atlas_url,
)
from examples.alphagenome_lit_audit.corpus import (
    compute_locus_distance_bp,
    extract_variant_passages,
    fetch_europepmc_open_access,
    get_benchmark_corpus,
    ground_claim,
    resolve_tissue_ontology,
    scan_full_xml_rsids,
)
from examples.alphagenome_lit_audit.machine import (
    build_machine,
    compute_benchmark_metrics,
    run_rolling_chat_baseline,
)
from examples.alphagenome_lit_audit.schemas import (
    AlphaGenomeAuditScorecard,
    AuditVerdict,
    ExtractedClaim,
    GroundedClaim,
    PaperRecord,
)

__all__ = [
    "AlphaGenomeAuditScorecard",
    "AlphaGenomeAuditor",
    "AuditVerdict",
    "DiskCacheAuditor",
    "ExtractedClaim",
    "GroundedClaim",
    "LiveAlphaGenomeAuditor",
    "MockAlphaGenomeAuditor",
    "PaperRecord",
    "build_atlas_url",
    "build_machine",
    "compute_benchmark_metrics",
    "compute_locus_distance_bp",
    "extract_variant_passages",
    "fetch_europepmc_open_access",
    "get_benchmark_corpus",
    "ground_claim",
    "resolve_tissue_ontology",
    "run_rolling_chat_baseline",
    "scan_full_xml_rsids",
]
