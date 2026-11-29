"""Comprehensive offline tests for examples/alphagenome_lit_audit (Regime C)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from ares import ArtifactStore, CheckpointStore, Event, TaskSpec
from ares.ext.llm import OpenAICompatClient
from examples.alphagenome_lit_audit import (
    DiskCacheAuditor,
    ExtractedClaim,
    MockAlphaGenomeAuditor,
    build_machine,
    extract_variant_passages,
    get_benchmark_corpus,
    ground_claim,
    run_rolling_chat_baseline,
)
from examples.alphagenome_lit_audit.run import main as cli_main


def _unwrap(value: Any, store: ArtifactStore) -> Any:
    if ArtifactStore.is_artifact_handle(value):
        ref_id = ArtifactStore.extract_ref_id(value)
        if ref_id is not None:
            return store.get_json(ref_id)
    return value


def test_extract_variant_passages_strips_jats_xml_and_stays_bounded() -> None:
    xml = """
    <article>
      <front>
        <article-meta>
          <abstract>
            <p>We studied <italic>SORT1</italic> regulation in human liver hepatocytes.</p>
          </abstract>
        </article-meta>
      </front>
      <body>
        <sec>
          <title>Methods</title>
          <p>Standard RNA sequencing and chromatin immunoprecipitation buffers were prepared cleanly.</p>
          <p>Quality control metrics met ENCODE guidelines for all donors.</p>
        </sec>
        <sec>
          <title>Results</title>
          <p>The variant <bold>rs12740374</bold> (chr1:109274968:G&gt;T) creates a C/EBP enhancer increasing SORT1.</p>
          <p>Additional unrelated discussion of sample storage temperatures and consent forms.</p>
        </sec>
      </body>
    </article>
    """
    passages = extract_variant_passages(xml, max_chars=500)
    assert len(passages) >= 2
    joined = "\n".join(passages)
    assert "<" not in joined and ">" not in joined.replace("G>T", "")
    assert "rs12740374" in joined
    assert sum(len(p) for p in passages) <= 500

    # Plain-text fallback also works and remains bounded.
    plain = "Abstract summary about CAPN3.\n\nUnrelated methods paragraph.\n\nDeep intronic chr15:42387805:C>G disrupts splicing."
    plain_passages = extract_variant_passages(plain, max_chars=250)
    assert any("chr15:42387805:C>G" in p for p in plain_passages)
    assert sum(len(p) for p in plain_passages) <= 250


def test_ground_claim_offline_and_ungrounded_controls() -> None:
    g_sort1 = ground_claim(
        "p_sort1",
        ExtractedClaim(
            has_verifiable_claim=True,
            variant_mention="rs12740374",
            gene="SORT1",
            tissue="hepatocyte",
            claimed_direction="increase",
            claimed_mechanism="enhancer",
        ),
    )
    assert g_sort1.grounded is True
    assert g_sort1.variant_id == "chr1:109274968:G>T"
    assert g_sort1.ontology_curie == "UBERON:0002107"

    g_none = ground_claim(
        "p_none",
        ExtractedClaim(
            has_verifiable_claim=False,
            variant_mention=None,
            gene="PCSK9",
            tissue="liver",
        ),
    )
    assert g_none.grounded is False
    assert g_none.variant_id is None


def test_benchmark_12_papers_end_to_end_dedup_and_artifacts(tmp_path: Path) -> None:
    run_dir = tmp_path / "bench_run"
    cache_dir = tmp_path / "ag_cache"
    mock_auditor = MockAlphaGenomeAuditor()
    cached_auditor = DiskCacheAuditor(mock_auditor, cache_dir)
    machine = build_machine(cached_auditor)

    events: list[Event] = []
    papers = get_benchmark_corpus()
    assert len(papers) == 12

    result = machine.run(
        TaskSpec(state="ingest_corpus", input={"papers": [p.model_dump() for p in papers]}),
        run_dir=run_dir,
        max_concurrent=4,
        on_event=events.append,
    )
    assert result.status == "done"

    store = ArtifactStore(run_dir / "artifacts")
    report = _unwrap(result.output, store)

    # All 12 papers processed cleanly.
    assert report["total_papers"] == 12
    assert report["grounded_papers"] == 10
    assert report["unverified_papers"] == 2
    assert report["peak_prompt_tokens"] < 800

    # Cross-paper SORT1 rs12740374 deduplication via ARES dedup_key:
    # 10 grounded papers -> strictly 9 unique AlphaGenome auditor calls!
    assert report["unique_variant_audits"] == 9
    assert report["deduped_variant_audits"] == 1
    assert mock_auditor.call_count == 9
    sort1_calls = [c for c in mock_auditor.calls if c[0] == "chr1:109274968:G>T"]
    assert len(sort1_calls) == 1

    dedup_events = [ev for ev in events if ev.event_type == "task_deduped"]
    assert len(dedup_events) == 1
    assert dedup_events[0].payload["dedup_key"] == "ag_variant:chr1:109274968:G>T:UBERON:0002107"

    # All 6 verdict categories accurately produced across the 12 papers.
    verdicts_by_paper = {item["paper_id"]: item["verdict"]["verdict"] for item in report["results"]}
    observed_verdict_set = set(verdicts_by_paper.values())
    assert observed_verdict_set == {
        "reproduced",
        "mechanism_mismatch",
        "tissue_mismatch",
        "contradicted",
        "model_limitation",
        "unverified",
    }

    # Distractor & ungrounded papers produce unverified with 0 hallucinated variants.
    by_paper = {item["paper_id"]: item for item in report["results"]}
    for p in papers:
        if p.ground_truth and p.ground_truth.get("gene") and p.ground_truth.get("has_verifiable_claim"):
            assert by_paper[p.paper_id]["grounded"]["gene"] == p.ground_truth["gene"]
    for pid in ("paper_11_pcsk9_ungrounded", "paper_12_apoa1_distractor"):
        assert by_paper[pid]["verdict"]["verdict"] == "unverified"
        assert by_paper[pid]["grounded"]["grounded"] is False
        assert by_paper[pid]["grounded"]["variant_id"] is None
        assert by_paper[pid]["grounded"]["claim"]["has_verifiable_claim"] is False

    # Benchmark metrics are 100% accurate on the labeled 12-paper corpus.
    metrics = report["benchmark_metrics"]
    assert metrics["extraction_precision"] == 1.0
    assert metrics["extraction_recall"] == 1.0
    assert metrics["extraction_f1"] == 1.0
    assert metrics["distractor_false_positive_rate"] == 0.0
    assert metrics["verdict_accuracy"] == 1.0
    assert metrics["verdict_correct"] == 12
    assert metrics["verdict_total"] == 12

    # ArtifactStore reports and CheckpointStore files written cleanly.
    json_ref_id = report["report_json_ref_id"]
    md_ref_id = report["report_md_ref_id"]
    saved_json = store.get_json(json_ref_id)
    saved_md = store.get_text(md_ref_id)
    assert saved_json["total_papers"] == 12
    assert "https://deepmind.google.com/science/alphagenome/atlas" in saved_md

    checkpoint = CheckpointStore(run_dir)
    assert checkpoint.load_state() is not None
    assert len(checkpoint.load_events()) > 0

    # Second run with same DiskCacheAuditor directory serves all 9 variants from disk cache.
    second_inner = MockAlphaGenomeAuditor()
    second_cache = DiskCacheAuditor(second_inner, cache_dir)
    second_machine = build_machine(second_cache)
    res2 = second_machine.run(
        TaskSpec(state="ingest_corpus", input={"papers": [p.model_dump() for p in papers]}),
        run_dir=tmp_path / "bench_run_2",
    )
    assert res2.status == "done"
    assert second_inner.call_count == 0
    assert second_cache.cache_hits == 9


def test_rolling_chat_comparison_shows_o1_vs_growing_prompt(tmp_path: Path) -> None:
    papers = get_benchmark_corpus()
    ares_auditor = MockAlphaGenomeAuditor()
    ares_machine = build_machine(ares_auditor)
    ares_res = ares_machine.run(
        TaskSpec(state="ingest_corpus", input={"papers": [p.model_dump() for p in papers]}),
        run_dir=tmp_path / "ares_cmp",
    )
    assert ares_res.status == "done"
    ares_report = _unwrap(ares_res.output, ArtifactStore(tmp_path / "ares_cmp" / "artifacts"))

    rolling_auditor = MockAlphaGenomeAuditor()
    rolling = run_rolling_chat_baseline(papers, rolling_auditor, context_window_tokens=4096)

    assert ares_report["peak_prompt_tokens"] < 800
    assert rolling["peak_prompt_tokens"] > 4096
    assert rolling["overflowed"] is True
    assert rolling["peak_prompt_tokens"] > ares_report["peak_prompt_tokens"] * 4
    # Rolling chat lacks ARES dedup_key so it executes 10 calls vs ARES's 9.
    assert rolling["auditor_calls"] == 10
    assert ares_auditor.call_count == 9


def test_traced_llm_client_integration_with_mock_http_transport(tmp_path: Path) -> None:
    """Verify TracedLLMClient writes trace artifacts and accumulates usage for extract & reconcile."""
    papers = get_benchmark_corpus()[:2]  # paper_01 (APOA1) and paper_02 (SORT1)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_content = body["messages"][-1]["content"]
        if "Reconcile this claim and scorecard" in user_content:
            if "APOA1" in user_content:
                payload = {
                    "verdict": "tissue_mismatch",
                    "confidence": "high",
                    "rationale": "Strongest signal is in Heart_Left_Ventricle rather than Liver.",
                }
            else:
                payload = {
                    "verdict": "reproduced",
                    "confidence": "high",
                    "rationale": "Hepatic SORT1 activation matches AlphaGenome.",
                }
        elif "chr11:116837649:T>G" in user_content:
            payload = {
                "has_verifiable_claim": True,
                "variant_mention": "chr11:116837649:T>G",
                "gene": "APOA1",
                "tissue": "liver",
                "claimed_direction": "increase",
                "claimed_mechanism": "promoter",
                "evidence_quote": "chr11:116837649:T>G increased APOA1 promoter activity.",
            }
        else:
            payload = {
                "has_verifiable_claim": True,
                "variant_mention": "rs12740374",
                "gene": "SORT1",
                "tissue": "liver",
                "claimed_direction": "increase",
                "claimed_mechanism": "enhancer",
                "evidence_quote": "rs12740374 creates a C/EBP enhancer increasing SORT1.",
            }

        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 310, "completion_tokens": 55, "total_tokens": 365},
            },
        )

    client = OpenAICompatClient(
        model="mock-qwen2.5:3b",
        transport=httpx.MockTransport(handler),
    )
    with client:
        machine = build_machine(MockAlphaGenomeAuditor(), llm=client)
        res = machine.run(
            TaskSpec(state="ingest_corpus", input={"papers": [p.model_dump() for p in papers]}),
            run_dir=tmp_path / "llm_trace_run",
        )

    assert res.status == "done"
    assert res.usage.llm_calls == 4  # 2 extract + 2 reconcile
    assert res.usage.total_tokens == 4 * 365
    store = ArtifactStore(tmp_path / "llm_trace_run" / "artifacts")
    report = _unwrap(res.output, store)
    assert report["benchmark_metrics"]["verdict_accuracy"] == 1.0


def test_cli_benchmark_compare_rolling_chat_exits_zero(tmp_path: Path) -> None:
    run_dir = tmp_path / "cli_run"
    rc = cli_main(
        [
            "--mode",
            "benchmark",
            "--compare-rolling-chat",
            "--run-dir",
            str(run_dir),
        ]
    )
    assert rc == 0
    assert (run_dir / "state.json").exists()
    assert (run_dir / "events.jsonl").exists()


def test_four_way_comparison_offline_metrics_and_schema(tmp_path: Path) -> None:
    from examples.alphagenome_lit_audit.compare import main as compare_main

    out_json = tmp_path / "four_way.json"
    run_dir = tmp_path / "cmp_run"
    rc = compare_main(["--mock", "--run-dir", str(run_dir), "--output", str(out_json)])
    assert rc == 0
    assert out_json.exists()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["total_papers"] == 12
    methods = {row["method"]: row for row in payload["methods"]}
    assert set(methods) == {
        "native_zero_tool",
        "native_single_paper_with_tools",
        "native_batch_all",
        "native_rolling_chat",
        "ares_pda_dag",
    }

    required_metric_keys = {
        "extraction_precision",
        "extraction_recall",
        "extraction_f1",
        "distractor_false_positive_rate",
        "verdict_accuracy",
        "verdict_correct",
        "verdict_total",
    }
    for row in methods.values():
        assert row["benchmark_metrics"] is not None
        assert required_metric_keys.issubset(row["benchmark_metrics"])

    # In offline mock mode, ARES matches single-paper/rolling on accuracy with O(1) prompt and dedup=9.
    assert methods["ares_pda_dag"]["benchmark_metrics"]["verdict_accuracy"] == 1.0
    assert methods["ares_pda_dag"]["auditor_calls"] == 9
    assert methods["native_single_paper_with_tools"]["benchmark_metrics"]["verdict_accuracy"] == 1.0
    assert methods["native_single_paper_with_tools"]["auditor_calls"] == 10
    assert methods["native_single_paper_with_tools"]["peak_prompt_tokens"] < 800
    assert methods["native_rolling_chat"]["auditor_calls"] == 10
    assert methods["ares_pda_dag"]["peak_prompt_tokens"] < 800
    assert methods["native_rolling_chat"]["peak_prompt_tokens"] > 4096
    assert methods["native_zero_tool"]["benchmark_metrics"]["verdict_accuracy"] < 1.0


def test_live_alphagenome_auditor_enforces_hard_call_cap() -> None:
    import pytest
    from examples.alphagenome_lit_audit import LiveAlphaGenomeAuditor

    auditor = LiveAlphaGenomeAuditor(max_live_calls=0)
    with pytest.raises(RuntimeError, match="Hard live AlphaGenome call limit reached"):
        auditor.audit_variant("chr1:109274968:G>T", "SORT1", "UBERON:0002107", "Liver")


def test_dynamic_pda_recovers_abstract_rsid_typo(tmp_path: Path) -> None:
    from examples.alphagenome_lit_audit import (
        AlphaGenomeAuditScorecard,
        AlphaGenomeAuditor,
        PaperRecord,
        build_machine,
        compute_locus_distance_bp,
        scan_full_xml_rsids,
    )

    jats_xml = """<?xml version="1.0" encoding="UTF-8"?>
<article>
  <front>
    <article-meta>
      <article-title>Noncoding enhancer regulation of SORT1 in human hepatocytes</article-title>
      <abstract>
        <p>The lipid-associated variant rs12740347 alters hepatic SORT1 expression in liver hepatocytes.</p>
      </abstract>
    </article-meta>
  </front>
  <body>
    <sec>
      <title>Results</title>
      <p>Fine-mapping at 1p13.3 established rs12740374 as the causal allele regulating SORT1 in hepatocytes.</p>
      <p>Luciferase assays confirmed rs12740374 creates a C/EBP binding site boosting SORT1 transcription.</p>
    </sec>
    <sec>
      <title>Discussion</title>
      <p>Collectively, rs12740374 explains LDL cholesterol variation via hepatic SORT1 activation.</p>
    </sec>
  </body>
</article>
"""

    class _TypoDemoAuditor(AlphaGenomeAuditor):
        def __init__(self) -> None:
            self.calls: list[str] = []

        def audit_variant(
            self,
            variant_id: str,
            gene: str | None,
            ontology_curie: str,
            biosample_name: str,
        ) -> AlphaGenomeAuditScorecard:
            self.calls.append(variant_id)
            if variant_id == "chr1:88632341:T>C":
                return AlphaGenomeAuditScorecard(
                    variant_id=variant_id,
                    gene=(gene or "SORT1").upper(),
                    claimed_tissue=biosample_name,
                    claimed_rna_log2fc=0.0069,
                    claimed_dnase_log2fc=0.0248,
                    splice_max_delta=0.0,
                    top_discovery_tissue="IgD-negative memory B cell",
                    top_discovery_gene="Y_RNA",
                    top_discovery_rna_log2fc=0.0107,
                    max_quantile_score=0.9966,
                    atlas_url=f"https://alphagenome.org/?variant={variant_id}",
                    note="flat signal 20.6 Mb away",
                )
            return AlphaGenomeAuditScorecard(
                variant_id=variant_id,
                gene=(gene or "SORT1").upper(),
                claimed_tissue=biosample_name,
                claimed_rna_log2fc=0.84,
                claimed_dnase_log2fc=0.61,
                splice_max_delta=0.02,
                top_discovery_tissue="Liver",
                top_discovery_gene="SORT1",
                top_discovery_rna_log2fc=0.84,
                max_quantile_score=0.999,
                atlas_url=f"https://alphagenome.org/?variant={variant_id}",
                note="strong SORT1 hepatic enhancer",
            )

    dist_typo = compute_locus_distance_bp("chr1:88632341:T>C", "PSRC1-CELSR2-SORT1 CLUSTER")
    assert dist_typo is not None and dist_typo > 20_000_000
    assert compute_locus_distance_bp("chr1:109274968:G>T", "SORT1") == 0

    rsid_table = scan_full_xml_rsids(jats_xml)
    assert rsid_table[0]["rsid"] == "rs12740374"
    assert rsid_table[0]["body_count"] == 3
    assert rsid_table[1]["rsid"] == "rs12740347"
    assert rsid_table[1]["abstract_count"] == 1

    paper = PaperRecord(
        paper_id="epmc_pmc13213313_test",
        pmcid="PMC13213313",
        title="Noncoding enhancer regulation of SORT1 in human hepatocytes",
        year=2026,
        source_url="https://europepmc.org/article/PMC/PMC13213313",
        raw_xml_or_text=jats_xml,
        ground_truth=None,
    )
    auditor = _TypoDemoAuditor()
    run_dir = tmp_path / "dyn_pda"
    machine = build_machine(auditor=auditor, llm=None)
    result = machine.run(
        TaskSpec(state="ingest_corpus", input={"papers": [paper.model_dump()]}),
        run_dir=run_dir,
        max_concurrent=4,
    )

    assert result.status == "done"
    store = ArtifactStore(run_dir / "artifacts")
    report = _unwrap(result.output, store)
    assert report["total_papers"] == 1
    assert auditor.calls == ["chr1:88632341:T>C", "chr1:109274968:G>T"]
    res = report["results"][0]
    assert res["verdict"]["verdict"] == "abstract_typo_recovered"
    assert res["grounded"]["variant_id"] == "chr1:109274968:G>T"
    assert res["forensic_recovery"]["recovered"] is True
    assert res["forensic_recovery"]["initial_variant_id"] == "chr1:88632341:T>C"
    assert res["forensic_recovery"]["recovered_variant_id"] == "chr1:109274968:G>T"


