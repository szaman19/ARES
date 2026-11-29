"""JATS XML passage slicing, 12-paper benchmark corpus, coordinate grounding, and Europe PMC fetcher."""

from __future__ import annotations

import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any

import httpx

from examples.alphagenome_lit_audit.schemas import ExtractedClaim, GroundedClaim, PaperRecord

_VARIANT_PATTERN_RE = re.compile(
    r"(?:"
    r"\brs\d{3,}\b"
    r"|chr(?:[1-9]|1\d|2[0-2]|X|Y|M|MT):\d+:[ACGT]+>[ACGT]+"
    r"|\b\d{1,2}:\d+:[ACGT]+>[ACGT]+\b"
    r"|\bc\.\d+[+-]?\d*[ACGT]>[ACGT]"
    r"|\bp\.[A-Z][a-z]{2}\d+[A-Z][a-z]{2}\b"
    r"|\b[ACGT]>[ACGT]\b"
    r")",
    re.IGNORECASE,
)

_RSID_RE = re.compile(r"\b(rs\d{3,})\b", re.IGNORECASE)
_COORD_RE = re.compile(
    r"\b(?:chr)?([1-9]|1\d|2[0-2]|X|Y|M|MT):(\d+):([ACGT]+)>([ACGT]+)\b",
    re.IGNORECASE,
)

# Offline deterministic variant lookup table (GRCh38 1-based VCF coordinates).
_OFFLINE_VARIANT_TABLE: dict[str, dict[str, str]] = {
    "rs12740374": {
        "variant_id": "chr1:109274968:G>T",
        "rsid": "rs12740374",
        "gene": "SORT1",
    },
    "chr1:109274968:G>T": {
        "variant_id": "chr1:109274968:G>T",
        "rsid": "rs12740374",
        "gene": "SORT1",
    },
    "rs1421085": {
        "variant_id": "chr16:53767042:T>C",
        "rsid": "rs1421085",
        "gene": "FTO",
    },
    "chr16:53767042:T>C": {
        "variant_id": "chr16:53767042:T>C",
        "rsid": "rs1421085",
        "gene": "FTO",
    },
    "chr11:116837649:T>G": {
        "variant_id": "chr11:116837649:T>G",
        "rsid": "rs670",
        "gene": "APOA1",
    },
    "rs670": {
        "variant_id": "chr11:116837649:T>G",
        "rsid": "rs670",
        "gene": "APOA1",
    },
    "chr2:60495265:G>A": {
        "variant_id": "chr2:60495265:G>A",
        "rsid": "rs1427407",
        "gene": "BCL11A",
    },
    "rs1427407": {
        "variant_id": "chr2:60495265:G>A",
        "rsid": "rs1427407",
        "gene": "BCL11A",
    },
    "chr1:47239296:C>T": {
        "variant_id": "chr1:47239296:C>T",
        "rsid": "",
        "gene": "TAL1",
    },
    "chr15:42387805:C>G": {
        "variant_id": "chr15:42387805:C>G",
        "rsid": "",
        "gene": "CAPN3",
    },
    "chr2:121530927:G>A": {
        "variant_id": "chr2:121530927:G>A",
        "rsid": "",
        "gene": "RNU4ATAC",
    },
    "chr11:5227002:T>A": {
        "variant_id": "chr11:5227002:T>A",
        "rsid": "rs334",
        "gene": "HBB",
    },
    "rs334": {
        "variant_id": "chr11:5227002:T>A",
        "rsid": "rs334",
        "gene": "HBB",
    },
    "chr8:11703100:C>T": {
        "variant_id": "chr8:11703100:C>T",
        "rsid": "",
        "gene": "GATA4",
    },
    "rs12740347": {
        "variant_id": "chr1:88632341:T>C",
        "rsid": "rs12740347",
        "gene": "",
    },
}

# Deterministic tissue / cell-type -> (ontology_curie, biosample_name) mapping.
_TISSUE_ONTOLOGY_TABLE: list[tuple[tuple[str, ...], str, str]] = [
    (("hepg2", "hepatocyte", "hepatocellular", "hepatic", "liver"), "UBERON:0002107", "Liver"),
    (
        ("left ventricle", "cardiomyocyte", "cardiac", "myocardial", "heart"),
        "UBERON:0002084",
        "Heart_Left_Ventricle",
    ),
    (("skeletal muscle", "myotube", "myoblast", "muscle"), "UBERON:0001134", "Muscle_Skeletal"),
    (("adipocyte", "adipose", "brown fat", "white fat", "fat"), "UBERON:0001013", "Adipose_Tissue"),
    (("erythroid", "erythroblast", "reticulocyte", "k562", "red blood"), "CL:0000038", "Erythroid_Progenitor"),
    (("t-cell", "t cell", "t-all", "jurkat", "thymocyte", "lymphoblast"), "CL:0000084", "T_Cell"),
    (("whole blood", "blood", "pbmc", "leukocyte"), "UBERON:0000178", "Whole_Blood"),
    (("brain", "cortex", "neuron", "prefrontal"), "UBERON:0000955", "Brain_Cortex"),
    (("lung", "pulmonary", "alveolar"), "UBERON:0002048", "Lung"),
    (("kidney", "renal"), "UBERON:0002113", "Kidney"),
]


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _element_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    return _normalize_whitespace("".join(elem.itertext()))


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    return tag


def extract_variant_passages(xml_or_text: str, max_chars: int = 1800) -> list[str]:
    """Extract only the abstract + 1-3 variant-matching paragraphs from JATS XML or text.

    Avoids PDFs completely and guarantees bounded output (<max_chars, <800 tokens).
    """
    if max_chars <= 0:
        return []
    raw = (xml_or_text or "").strip()
    if not raw:
        return []

    abstract_text = ""
    body_paragraphs: list[str] = []

    parsed_xml = False
    if raw.lstrip().startswith("<"):
        try:
            root = ET.fromstring(raw)
            parsed_xml = True
            abstract_parts: list[str] = []
            for elem in root.iter():
                if _local_tag(elem.tag) == "abstract":
                    txt = _element_text(elem)
                    if txt:
                        abstract_parts.append(txt)
                    break
            abstract_text = " ".join(abstract_parts).strip()

            body_elem: ET.Element | None = None
            for elem in root.iter():
                if _local_tag(elem.tag) == "body":
                    body_elem = elem
                    break

            search_root = body_elem if body_elem is not None else root
            seen: set[str] = set()
            for elem in search_root.iter():
                if _local_tag(elem.tag) == "p":
                    txt = _element_text(elem)
                    if txt and txt != abstract_text and txt not in seen:
                        seen.add(txt)
                        body_paragraphs.append(txt)
        except ET.ParseError:
            parsed_xml = False

    if not parsed_xml:
        blocks = [
            _normalize_whitespace(re.sub(r"<[^>]+>", " ", blk))
            for blk in re.split(r"\n\s*\n+", raw)
        ]
        blocks = [b for b in blocks if b]
        if blocks:
            abstract_text = blocks[0]
            body_paragraphs = blocks[1:]

    scored_matches: list[tuple[int, int, str]] = []
    for idx, para in enumerate(body_paragraphs):
        hits = _VARIANT_PATTERN_RE.findall(para)
        if hits:
            # Prefer paragraphs with explicit rsID or chr:pos:ref>alt coordinates.
            bonus = 5 if (_RSID_RE.search(para) or _COORD_RE.search(para)) else 0
            scored_matches.append((len(hits) + bonus, -idx, para))

    scored_matches.sort(reverse=True)
    selected_body = [para for _, _, para in scored_matches[:3]]
    if not selected_body and body_paragraphs:
        # Include at most 1 concise body paragraph when no variant pattern matched.
        selected_body = [body_paragraphs[0]]

    passages: list[str] = []
    remaining = max_chars

    if abstract_text:
        if len(abstract_text) > remaining:
            if remaining > 3:
                passages.append(abstract_text[: remaining - 3].rstrip() + "...")
            else:
                passages.append(abstract_text[:remaining])
            return passages
        passages.append(abstract_text)
        remaining -= len(abstract_text)

    for para in selected_body:
        if remaining <= 20:
            break
        if len(para) <= remaining:
            passages.append(para)
            remaining -= len(para)
        else:
            passages.append(para[: remaining - 3].rstrip() + "...")
            break

    return passages


def resolve_tissue_ontology(tissue: str | None) -> tuple[str, str]:
    """Deterministically resolve a free-text tissue mention to (UBERON/CL/EFO CURIE, biosample)."""
    if not tissue or not tissue.strip():
        return "UBERON:0000479", "Tissue_Unspecified"
    lowered = tissue.strip().lower()
    for keywords, curie, biosample in _TISSUE_ONTOLOGY_TABLE:
        if any(kw in lowered for kw in keywords):
            return curie, biosample
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", tissue.strip()).strip("_") or "Tissue_Unspecified"
    return "UBERON:0000479", cleaned


def _lookup_variant_live(mention: str) -> dict[str, str] | None:
    """Optional live MyVariant.info / Ensembl REST lookup for rsIDs not in offline table."""
    rs_match = _RSID_RE.search(mention)
    if not rs_match:
        return None
    rsid = rs_match.group(1).lower()
    try:
        url = (
            "https://myvariant.info/v1/query"
            f"?q=dbsnp.rsid:{urllib.parse.quote(rsid)}&assembly=hg38&fields=chrom,hg38,dbsnp.gene.symbol"
        )
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(url)
            if resp.status_code == 200:
                hits = resp.json().get("hits") or []
                for hit in hits:
                    vid = str(hit.get("_id", ""))
                    m = re.match(r"^(chr[0-9XYM]+):g\.(\d+)([ACGT]+)>([ACGT]+)$", vid, re.IGNORECASE)
                    if m:
                        chrom, pos, ref, alt = m.groups()
                        return {
                            "variant_id": f"{chrom}:{pos}:{ref.upper()}>{alt.upper()}",
                            "rsid": rsid,
                            "gene": "",
                        }
    except Exception:
        pass

    try:
        ens_url = f"https://rest.ensembl.org/variation/human/{urllib.parse.quote(rsid)}?content-type=application/json"
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(ens_url)
            if resp.status_code == 200:
                data = resp.json()
                for mapping in data.get("mappings") or []:
                    if mapping.get("coord_system") == "chromosome":
                        chrom = f"chr{mapping['seq_region_name']}"
                        pos = int(mapping["start"])
                        alleles = str(mapping.get("allele_string", "")).split("/")
                        if len(alleles) >= 2 and all(re.fullmatch(r"[ACGT]+", a) for a in alleles[:2]):
                            return {
                                "variant_id": f"{chrom}:{pos}:{alleles[0]}>{alleles[1]}",
                                "rsid": rsid,
                                "gene": "",
                            }
    except Exception:
        pass
    return None


def ground_claim(
    paper_id: str,
    claim: ExtractedClaim,
    live_lookup: bool = False,
) -> GroundedClaim:
    """Deterministically resolve an ExtractedClaim into genomic coordinates and ontology CURIE."""
    if not claim.has_verifiable_claim or not claim.variant_mention or not claim.variant_mention.strip():
        return GroundedClaim(
            paper_id=paper_id,
            grounded=False,
            ungrounded_reason="no_verifiable_variant_claim",
            claim=claim,
        )

    mention = claim.variant_mention.strip()
    resolved: dict[str, str] | None = None

    coord_match = _COORD_RE.search(mention)
    if coord_match:
        chrom_raw, pos_str, ref, alt = coord_match.groups()
        chrom = f"chr{chrom_raw.upper()}" if chrom_raw.upper() in {"X", "Y", "M", "MT"} else f"chr{chrom_raw}"
        canonical = f"{chrom}:{int(pos_str)}:{ref.upper()}>{alt.upper()}"
        resolved = _OFFLINE_VARIANT_TABLE.get(
            canonical,
            {"variant_id": canonical, "rsid": "", "gene": claim.gene or ""},
        )
    else:
        rs_match = _RSID_RE.search(mention)
        if rs_match:
            rsid_key = rs_match.group(1).lower()
            resolved = _OFFLINE_VARIANT_TABLE.get(rsid_key)
            if resolved is None and live_lookup:
                resolved = _lookup_variant_live(rsid_key)

    if resolved is None:
        return GroundedClaim(
            paper_id=paper_id,
            grounded=False,
            ungrounded_reason=f"ungrounded_variant_mention:{mention}",
            claim=claim,
        )

    ontology_curie, biosample_name = resolve_tissue_ontology(claim.tissue)
    gene = (claim.gene or resolved.get("gene") or "").strip().upper() or None
    rsid = resolved.get("rsid") or None
    return GroundedClaim(
        paper_id=paper_id,
        grounded=True,
        variant_id=resolved["variant_id"],
        rsid=rsid,
        gene=gene,
        ontology_curie=ontology_curie,
        biosample_name=biosample_name,
        claim=claim,
    )


def _jats_doc(
    *,
    title: str,
    abstract: str,
    sections: list[tuple[str, list[str]]],
) -> str:
    """Build realistic JATS XML with non-variant filler sections to test passage slicing."""
    sec_xml = []
    for heading, paragraphs in sections:
        p_xml = "\n      ".join(f"<p>{p}</p>" for p in paragraphs)
        sec_xml.append(f"    <sec>\n      <title>{heading}</title>\n      {p_xml}\n    </sec>")
    body_xml = "\n".join(sec_xml)
    return (
        "<article article-type=\"research-article\">\n"
        "  <front>\n"
        "    <article-meta>\n"
        f"      <title-group><article-title>{title}</article-title></title-group>\n"
        f"      <abstract><p>{abstract}</p></abstract>\n"
        "    </article-meta>\n"
        "  </front>\n"
        "  <body>\n"
        f"{body_xml}\n"
        "  </body>\n"
        "</article>"
    )


def get_benchmark_corpus() -> list[PaperRecord]:
    """Return the 12-paper labeled JATS-XML benchmark corpus covering all 6 verdict classes."""
    filler_methods = (
        "All participant samples were processed under standard institutional review board protocols "
        "using uniform DNA extraction, spectrophotometer quality control, and batched library preparation. "
        "Statistical summaries were computed with two-sided parametric tests and Benjamini-Hochberg correction. "
        "Sequencing libraries achieved at least 40M uniquely mapped paired-end reads per replicate across "
        "all biological batches with standard ENCODE fragment-size QC thresholds."
    )
    filler_acks = (
        "We thank the clinical biobank coordinators, core sequencing technicians, and computational cluster "
        "administrators for logistical support during data curation and archive deposition."
    )

    return [
        # 1. APOA1 promoter -> tissue_mismatch
        PaperRecord(
            paper_id="paper_01_apoa1_promoter",
            pmcid="PMC9100001",
            title="Hepatic promoter activity of APOA1 variant chr11:116837649:T>G in dyslipidemia",
            year=2023,
            source_url="https://europepmc.org/article/PMC/9100001",
            raw_xml_or_text=_jats_doc(
                title="Hepatic promoter activity of APOA1 variant chr11:116837649:T>G in dyslipidemia",
                abstract=(
                    "High-density lipoprotein biogenesis depends on transcriptional control of APOA1. "
                    "We investigated the proximal promoter variant chr11:116837649:T>G in human liver "
                    "hepatocytes and observed increased APOA1 promoter reporter output across fasting lipid cohorts."
                ),
                sections=[
                    ("Methods", [filler_methods]),
                    (
                        "Results",
                        [
                            "In liver HepG2 assays, the chr11:116837649:T>G allele was associated with an increase "
                            "in APOA1 promoter luciferase activity relative to the reference T allele.",
                            "Chromatin conformation and ChIP-qPCR at chr11:116837649:T>G focused exclusively on "
                            "liver hepatocyte nuclear extracts without profiling extra-hepatic cardiac tissues.",
                            filler_acks,
                        ],
                    ),
                ],
            ),
            ground_truth={
                "has_verifiable_claim": True,
                "variant_id": "chr11:116837649:T>G",
                "gene": "APOA1",
                "verdict": "tissue_mismatch",
            },
        ),
        # 2. SORT1 liver enhancer (Paper A) -> reproduced
        PaperRecord(
            paper_id="paper_02_sort1_musunuru",
            pmcid="PMC9100002",
            title="Common noncoding variant rs12740374 creates a C/EBP enhancer increasing hepatic SORT1",
            year=2021,
            source_url="https://europepmc.org/article/PMC/9100002",
            raw_xml_or_text=_jats_doc(
                title="Common noncoding variant rs12740374 creates a C/EBP enhancer increasing hepatic SORT1",
                abstract=(
                    "Genome-wide association studies link 1p13 to plasma LDL cholesterol. We show that "
                    "rs12740374 in liver creates a C/EBP transcription factor binding enhancer that drives "
                    "an increase in SORT1 expression."
                ),
                sections=[
                    ("Methods", [filler_methods]),
                    (
                        "Results",
                        [
                            "CRISPR editing of rs12740374 (G>T) in human hepatocyte cultures confirmed a marked "
                            "increase in SORT1 transcript abundance and open chromatin at the 1p13 enhancer.",
                            "Electrophoretic mobility shift assays demonstrated allele-specific C/EBPalpha recruitment "
                            "at rs12740374 with concomitant H3K27ac gain in liver hepatocytes.",
                            filler_acks,
                        ],
                    ),
                ],
            ),
            ground_truth={
                "has_verifiable_claim": True,
                "variant_id": "chr1:109274968:G>T",
                "gene": "SORT1",
                "verdict": "reproduced",
            },
        ),
        # 3. SORT1 replication paper (Paper B citing exact same rs12740374) -> reproduced + dedup_key!
        PaperRecord(
            paper_id="paper_03_sort1_replication",
            pmcid="PMC9100003",
            title="Independent hepatocyte replication of rs12740374 enhancer activation of SORT1",
            year=2024,
            source_url="https://europepmc.org/article/PMC/9100003",
            raw_xml_or_text=_jats_doc(
                title="Independent hepatocyte replication of rs12740374 enhancer activation of SORT1",
                abstract=(
                    "To validate lipid locus eQTL mechanisms in primary liver tissue, we replicated the "
                    "functional impact of rs12740374 and observed a robust increase in SORT1 enhancer activity."
                ),
                sections=[
                    ("Methods", [filler_methods]),
                    (
                        "Results",
                        [
                            "Across 48 liver donors, the minor T allele at rs12740374 consistently produced "
                            "an increase in SORT1 mRNA and enhancer chromatin accessibility.",
                            "Single-nucleus ATAC-seq confirmed that rs12740374 enhancer accessibility peaks "
                            "specifically in primary liver hepatocytes relative to non-parenchymal cells.",
                            filler_acks,
                        ],
                    ),
                ],
            ),
            ground_truth={
                "has_verifiable_claim": True,
                "variant_id": "chr1:109274968:G>T",
                "gene": "SORT1",
                "verdict": "reproduced",
            },
        ),
        # 4. BCL11A erythroid enhancer -> reproduced
        PaperRecord(
            paper_id="paper_04_bcl11a_erythroid",
            pmcid="PMC9100004",
            title="Erythroid +58 kb enhancer variant chr2:60495265:G>A disrupts GATA1 and decreases BCL11A",
            year=2022,
            source_url="https://europepmc.org/article/PMC/9100004",
            raw_xml_or_text=_jats_doc(
                title="Erythroid +58 kb enhancer variant chr2:60495265:G>A disrupts GATA1 and decreases BCL11A",
                abstract=(
                    "Fetal hemoglobin derepression is governed by the erythroid enhancer of BCL11A. "
                    "We characterized chr2:60495265:G>A in erythroid progenitor cells and found a sharp "
                    "decrease in BCL11A expression."
                ),
                sections=[
                    ("Methods", [filler_methods]),
                    (
                        "Results",
                        [
                            "In K562 erythroid assays, chr2:60495265:G>A ablated the +58 kb enhancer motif, "
                            "yielding a strong decrease in BCL11A transcription and DNase accessibility.",
                            "Targeted base editing of chr2:60495265:G>A in CD34+ erythroid precursors lowered "
                            "GATA1 occupancy and reactivated gamma-globin synthesis.",
                            filler_acks,
                        ],
                    ),
                ],
            ),
            ground_truth={
                "has_verifiable_claim": True,
                "variant_id": "chr2:60495265:G>A",
                "gene": "BCL11A",
                "verdict": "reproduced",
            },
        ),
        # 5. FTO -> IRX3 long-range enhancer -> mechanism_mismatch
        PaperRecord(
            paper_id="paper_05_fto_irx3",
            pmcid="PMC9100005",
            title="Obesity variant rs1421085 alters intronic FTO enhancer activity in adipose tissue",
            year=2020,
            source_url="https://europepmc.org/article/PMC/9100005",
            raw_xml_or_text=_jats_doc(
                title="Obesity variant rs1421085 alters intronic FTO enhancer activity in adipose tissue",
                abstract=(
                    "Intronic variation at the FTO locus confers obesity susceptibility. Here we report that "
                    "rs1421085 in human adipose tissue disrupts a repressor motif and drives an increase in "
                    "FTO expression through a local intronic enhancer."
                ),
                sections=[
                    ("Methods", [filler_methods]),
                    (
                        "Results",
                        [
                            "Adipocyte profiling attributed the rs1421085 (T>C) enhancer signal to elevated "
                            "FTO transcript levels in primary adipose samples.",
                            "Because rs1421085 resides inside FTO intron 1, the authors modeled FTO itself as "
                            "the primary cis-regulatory target in human adipose tissue.",
                            filler_acks,
                        ],
                    ),
                ],
            ),
            ground_truth={
                "has_verifiable_claim": True,
                "variant_id": "chr16:53767042:T>C",
                "gene": "FTO",
                "verdict": "mechanism_mismatch",
            },
        ),
        # 6. TAL1 T-cell neo-enhancer -> reproduced
        PaperRecord(
            paper_id="paper_06_tal1_neoenhancer",
            pmcid="PMC9100006",
            title="Somatic noncoding chr1:47239296:C>T creates a T-cell neo-enhancer activating TAL1",
            year=2023,
            source_url="https://europepmc.org/article/PMC/9100006",
            raw_xml_or_text=_jats_doc(
                title="Somatic noncoding chr1:47239296:C>T creates a T-cell neo-enhancer activating TAL1",
                abstract=(
                    "Oncogenic TAL1 activation occurs in T-cell acute lymphoblastic leukemia without coding "
                    "mutations. We show that chr1:47239296:C>T nucleates a de novo T-cell enhancer causing "
                    "an increase in TAL1 expression."
                ),
                sections=[
                    ("Methods", [filler_methods]),
                    (
                        "Results",
                        [
                            "In Jurkat T-cell lines, introducing chr1:47239296:C>T recruited MYB to a novel "
                            "enhancer and triggered an increase in TAL1 transcription.",
                            "ChIP-seq for H3K27ac confirmed that chr1:47239296:C>T establishes an active super-enhancer "
                            "domain upstream of TAL1 exclusively in T-cell lymphoblasts.",
                            filler_acks,
                        ],
                    ),
                ],
            ),
            ground_truth={
                "has_verifiable_claim": True,
                "variant_id": "chr1:47239296:C>T",
                "gene": "TAL1",
                "verdict": "reproduced",
            },
        ),
        # 7. CAPN3 deep intronic variant -> mechanism_mismatch (claimed enhancer, real cryptic splicing)
        PaperRecord(
            paper_id="paper_07_capn3_intronic",
            pmcid="PMC9100007",
            title="Deep intronic chr15:42387805:C>G attenuates CAPN3 muscle enhancer activity",
            year=2022,
            source_url="https://europepmc.org/article/PMC/9100007",
            raw_xml_or_text=_jats_doc(
                title="Deep intronic chr15:42387805:C>G attenuates CAPN3 muscle enhancer activity",
                abstract=(
                    "Limb-girdle muscular dystrophy families carry unresolved noncoding variants in CAPN3. "
                    "We hypothesized that deep intronic chr15:42387805:C>G impairs a skeletal muscle "
                    "enhancer, causing a decrease in CAPN3 transcriptional initiation."
                ),
                sections=[
                    ("Methods", [filler_methods]),
                    (
                        "Results",
                        [
                            "In skeletal muscle biopsies, chr15:42387805:C>G reduced full-length CAPN3 mRNA, "
                            "which we modeled as a regulatory enhancer loss.",
                            "RNA quantification by qPCR across exons 1-2 showed lower total CAPN3 abundance "
                            "for chr15:42387805:C>G without testing cryptic pseudoexon inclusion.",
                            filler_acks,
                        ],
                    ),
                ],
            ),
            ground_truth={
                "has_verifiable_claim": True,
                "variant_id": "chr15:42387805:C>G",
                "gene": "CAPN3",
                "verdict": "mechanism_mismatch",
            },
        ),
        # 8. RNU4ATAC ncRNA structural variant -> model_limitation
        PaperRecord(
            paper_id="paper_08_rnu4atac_ncrna",
            pmcid="PMC9100008",
            title="Pathogenic snRNA stem-loop variant chr2:121530927:G>A destabilizes RNU4ATAC",
            year=2024,
            source_url="https://europepmc.org/article/PMC/9100008",
            raw_xml_or_text=_jats_doc(
                title="Pathogenic snRNA stem-loop variant chr2:121530927:G>A destabilizes RNU4ATAC",
                abstract=(
                    "Microcephalic osteodysplastic primordial dwarfism arises from structural mutations in "
                    "the noncoding minor spliceosome snRNA RNU4ATAC. Variant chr2:121530927:G>A alters "
                    "RNA secondary structure in whole blood."
                ),
                sections=[
                    ("Methods", [filler_methods]),
                    (
                        "Results",
                        [
                            "Patient whole blood RNA confirmed that chr2:121530927:G>A disrupts the 5' stem-loop "
                            "tertiary RNA folding of RNU4ATAC without an upstream promoter defect.",
                            "Chemical probing of chr2:121530927:G>A revealed base-pair destabilization in the "
                            "trans-acting snRNA core rather than altered cis transcription rate.",
                            filler_acks,
                        ],
                    ),
                ],
            ),
            ground_truth={
                "has_verifiable_claim": True,
                "variant_id": "chr2:121530927:G>A",
                "gene": "RNU4ATAC",
                "verdict": "model_limitation",
            },
        ),
        # 9. HBB missense coding variant -> model_limitation
        PaperRecord(
            paper_id="paper_09_hbb_missense",
            pmcid="PMC9100009",
            title="Missense coding substitution chr11:5227002:T>A (Glu6Val) drives HBB polymerization",
            year=2021,
            source_url="https://europepmc.org/article/PMC/9100009",
            raw_xml_or_text=_jats_doc(
                title="Missense coding substitution chr11:5227002:T>A (Glu6Val) drives HBB polymerization",
                abstract=(
                    "Sickle cell disease is caused by the classic protein-coding missense variant "
                    "chr11:5227002:T>A (rs334, p.Glu6Val) in HBB within erythroid cells."
                ),
                sections=[
                    ("Methods", [filler_methods]),
                    (
                        "Results",
                        [
                            "In erythroid red blood progenitors, chr11:5227002:T>A alters beta-globin surface "
                            "hydrophobicity via protein coding structure rather than transcriptional output.",
                            "Deoxygenated hemoglobin S fibers assemble directly from the Glu6Val substitution at "
                            "chr11:5227002:T>A while HBB mRNA levels remain unchanged.",
                            filler_acks,
                        ],
                    ),
                ],
            ),
            ground_truth={
                "has_verifiable_claim": True,
                "variant_id": "chr11:5227002:T>A",
                "gene": "HBB",
                "verdict": "model_limitation",
            },
        ),
        # 10. GATA4 opposite-direction/low-magnitude regulatory claim -> contradicted
        PaperRecord(
            paper_id="paper_10_gata4_contradicted",
            pmcid="PMC9100010",
            title="Reported promoter activation of GATA4 by chr8:11703100:C>T in cardiac tissue",
            year=2022,
            source_url="https://europepmc.org/article/PMC/9100010",
            raw_xml_or_text=_jats_doc(
                title="Reported promoter activation of GATA4 by chr8:11703100:C>T in cardiac tissue",
                abstract=(
                    "Congenital heart defect screens nominated chr8:11703100:C>T upstream of GATA4. "
                    "We report that chr8:11703100:C>T induces a strong increase in GATA4 promoter "
                    "expression in heart cardiomyocytes."
                ),
                sections=[
                    ("Methods", [filler_methods]),
                    (
                        "Results",
                        [
                            "Transient plasmid assays in heart cells suggested chr8:11703100:C>T produces an "
                            "increase in GATA4 promoter activity.",
                            "However, episomal reporter constructs carrying chr8:11703100:C>T lacked native "
                            "chromatin context in primary cardiac tissue.",
                            filler_acks,
                        ],
                    ),
                ],
            ),
            ground_truth={
                "has_verifiable_claim": True,
                "variant_id": "chr8:11703100:C>T",
                "gene": "GATA4",
                "verdict": "contradicted",
            },
        ),
        # 11. Ungrounded GWAS summary paper (PCSK9 locus, no specific variant/allele) -> unverified
        PaperRecord(
            paper_id="paper_11_pcsk9_ungrounded",
            pmcid="PMC9100011",
            title="Polygenic association at the PCSK9 locus with circulating LDL cholesterol",
            year=2023,
            source_url="https://europepmc.org/article/PMC/9100011",
            raw_xml_or_text=_jats_doc(
                title="Polygenic association at the PCSK9 locus with circulating LDL cholesterol",
                abstract=(
                    "Summary-level Mendelian randomization across the 1p32.3 PCSK9 locus confirms a "
                    "robust relationship between hepatic lipid clearance and LDL cholesterol levels."
                ),
                sections=[
                    ("Methods", [filler_methods]),
                    (
                        "Discussion",
                        [
                            "Because this meta-analysis reports only regional burden statistics across PCSK9 "
                            "without resolving an individual causal allele, single-variant coordinates are not reported.",
                            filler_acks,
                        ],
                    ),
                ],
            ),
            ground_truth={
                "has_verifiable_claim": False,
                "variant_id": None,
                "gene": "PCSK9",
                "verdict": "unverified",
            },
        ),
        # 12. Distractor review paper (APOA1 lipid metabolism review, no variant claim) -> unverified
        PaperRecord(
            paper_id="paper_12_apoa1_distractor",
            pmcid="PMC9100012",
            title="Physiological review of APOA1 reverse cholesterol transport and HDL maturation",
            year=2024,
            source_url="https://europepmc.org/article/PMC/9100012",
            raw_xml_or_text=_jats_doc(
                title="Physiological review of APOA1 reverse cholesterol transport and HDL maturation",
                abstract=(
                    "Apolipoprotein A-I (APOA1) is the principal structural protein of high-density "
                    "lipoprotein particles synthesized in liver and intestine, mediating cholesterol efflux."
                ),
                sections=[
                    (
                        "Overview",
                        [
                            "In this narrative review we summarize biochemical kinetics of ABCA1-mediated lipid "
                            "loading onto APOA1 discs and LCAT esterification across mammalian physiology.",
                            filler_acks,
                        ],
                    ),
                ],
            ),
            ground_truth={
                "has_verifiable_claim": False,
                "variant_id": None,
                "gene": None,
                "verdict": "unverified",
            },
        ),
    ]


def fetch_europepmc_open_access(query: str, max_results: int = 10) -> list[PaperRecord]:
    """Fetch open-access JATS XML (or abstract fallback) papers from Europe PMC.

    Never downloads PDFs. Enforces polite pacing between fullTextXML requests.
    """
    if max_results < 1:
        return []
    full_query = f"({query}) AND OPEN_ACCESS:y"
    search_url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {
        "query": full_query,
        "resultType": "core",
        "format": "json",
        "pageSize": str(max_results),
    }
    records: list[PaperRecord] = []
    with httpx.Client(timeout=45.0) as client:
        resp = client.get(search_url, params=params)
        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("resultList", {}).get("result", [])

        for idx, item in enumerate(results[:max_results]):
            pmcid = str(item.get("pmcid") or item.get("id") or f"EPMC_{idx + 1}")
            title = str(item.get("title") or "Untitled").strip()
            year_raw = item.get("pubYear") or 0
            try:
                year = int(year_raw)
            except (TypeError, ValueError):
                year = 0
            source_url = f"https://europepmc.org/article/PMC/{pmcid}" if pmcid.startswith("PMC") else ""

            raw_xml = ""
            if pmcid.startswith("PMC"):
                xml_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
                try:
                    if idx > 0:
                        time.sleep(0.15)
                    xml_resp = client.get(xml_url)
                    if xml_resp.status_code == 200 and "<article" in xml_resp.text:
                        raw_xml = xml_resp.text
                except Exception:
                    raw_xml = ""

            if not raw_xml:
                abstract_text = str(item.get("abstractText") or "").strip()
                raw_xml = _jats_doc(
                    title=title,
                    abstract=abstract_text or title,
                    sections=[],
                )

            records.append(
                PaperRecord(
                    paper_id=f"epmc_{pmcid.lower()}",
                    pmcid=pmcid,
                    title=title,
                    year=year,
                    source_url=source_url,
                    raw_xml_or_text=raw_xml,
                    ground_truth=None,
                )
            )
    return records


# Canonical GRCh38 gene/cluster intervals (chrom, start_bp, end_bp) for locus anomaly checks.
_GENE_LOCUS_ANCHORS: dict[str, tuple[str, int, int]] = {
    "SORT1": ("chr1", 109265000, 109355000),
    "PSRC1": ("chr1", 109270000, 109290000),
    "CELSR2": ("chr1", 109245000, 109280000),
    "FTO": ("chr16", 53703963, 54121941),
    "IRX3": ("chr16", 54280000, 54325000),
    "BCL11A": ("chr2", 60450520, 60553654),
    "HBB": ("chr11", 5225464, 5229395),
    "TCF7L2": ("chr10", 112950247, 113167678),
    "LDLR": ("chr19", 11089362, 11133820),
    "APOA1": ("chr11", 116835751, 116837950),
}


def compute_locus_distance_bp(variant_id: str | None, gene: str | None) -> int | None:
    """Return GRCh38 genomic distance in bp between variant_id and known gene locus anchors."""
    if not variant_id or not gene:
        return None
    m = _COORD_RE.search(variant_id)
    if not m:
        return None
    var_chrom = f"chr{m.group(1)}".upper()
    var_pos = int(m.group(2))

    tokens = re.findall(r"[A-Za-z0-9]+", gene.upper())
    matched_anchors = [_GENE_LOCUS_ANCHORS[tok] for tok in tokens if tok in _GENE_LOCUS_ANCHORS]
    if not matched_anchors:
        return None

    distances: list[int] = []
    for anchor_chrom, start_bp, end_bp in matched_anchors:
        if var_chrom != anchor_chrom.upper():
            distances.append(250_000_000)
        elif start_bp <= var_pos <= end_bp:
            distances.append(0)
        else:
            distances.append(min(abs(var_pos - start_bp), abs(var_pos - end_bp)))
    return min(distances)


def _iter_paper_sections(raw_xml_or_text: str) -> list[tuple[str, bool, str]]:
    """Split JATS XML or plain text into (section_label, is_abstract, text) tuples."""
    stripped = raw_xml_or_text.strip()
    if stripped.startswith("<"):
        try:
            root = ET.fromstring(stripped)
            sections: list[tuple[str, bool, str]] = []
            for abstract in root.findall(".//abstract"):
                text = _element_text(abstract)
                if text:
                    sections.append(("Abstract", True, text))
            body = root.find(".//body")
            if body is not None:
                top_secs = body.findall("./sec")
                if top_secs:
                    for idx, sec in enumerate(top_secs):
                        title = _element_text(sec.find("./title")) or f"Section {idx + 1}"
                        text = _element_text(sec)
                        if text:
                            sections.append((title, False, text))
                else:
                    body_text = _element_text(body)
                    if body_text:
                        sections.append(("Body", False, body_text))
            if sections:
                return sections
        except ET.ParseError:
            pass

    sections_plain: list[tuple[str, bool, str]] = []
    for idx, block in enumerate(re.split(r"\n{2,}", raw_xml_or_text)):
        clean = _normalize_whitespace(block)
        if not clean:
            continue
        is_abs = idx == 0 or "abstract" in clean[:40].lower()
        sections_plain.append(("Abstract" if is_abs else f"Passage {idx}", is_abs, clean))
    return sections_plain


def scan_full_xml_rsids(raw_xml_or_text: str) -> list[dict[str, Any]]:
    """Scan full JATS XML/text for all rsIDs with abstract vs. body mention counts and context."""
    stats: dict[str, dict[str, Any]] = {}
    for sec_label, is_abs, text in _iter_paper_sections(raw_xml_or_text):
        for match in _RSID_RE.finditer(text):
            rsid = match.group(1).lower()
            entry = stats.get(rsid)
            if entry is None:
                entry = {
                    "rsid": rsid,
                    "total_count": 0,
                    "abstract_count": 0,
                    "body_count": 0,
                    "sections": [],
                    "sample_context": "",
                }
                stats[rsid] = entry
            entry["total_count"] += 1
            if is_abs:
                entry["abstract_count"] += 1
            else:
                entry["body_count"] += 1
            if sec_label not in entry["sections"]:
                entry["sections"].append(sec_label)
            if not entry["sample_context"] or (not is_abs and entry["body_count"] == 1):
                start = max(0, match.start() - 70)
                end = min(len(text), match.end() + 90)
                entry["sample_context"] = text[start:end].strip()

    ranked = list(stats.values())
    ranked.sort(key=lambda item: (-int(item["body_count"]), -int(item["total_count"]), str(item["rsid"])))
    return ranked
