"""CLI runner for the ARES Literature-vs-AlphaGenome Mechanistic Audit pipeline."""

from __future__ import annotations

import argparse
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ares import ArtifactStore, RunResult, TaskSpec
from ares.ext.llm import LLMClient, OpenAICompatClient
from examples.alphagenome_lit_audit.auditor import (
    AlphaGenomeAuditor,
    DiskCacheAuditor,
    LiveAlphaGenomeAuditor,
    MockAlphaGenomeAuditor,
)
from examples.alphagenome_lit_audit.corpus import (
    fetch_europepmc_open_access,
    get_benchmark_corpus,
)
from examples.alphagenome_lit_audit.machine import build_machine, run_rolling_chat_baseline
from examples.alphagenome_lit_audit.schemas import PaperRecord


def _unwrap_output(value: Any, store: ArtifactStore) -> Any:
    if ArtifactStore.is_artifact_handle(value):
        ref_id = ArtifactStore.extract_ref_id(value)
        if ref_id is not None:
            return store.get_json(ref_id)
    return value


def _print_report(
    result: RunResult,
    store: ArtifactStore,
    *,
    cache_auditor: DiskCacheAuditor | None = None,
    rolling_cmp: dict[str, Any] | None = None,
) -> None:
    report = _unwrap_output(result.output, store) or {}
    print(
        f"Run {result.run_id} | status={result.status} | "
        f"papers={report.get('total_papers')} | wall_clock_ms={result.wall_clock_ms:.1f}"
    )
    print(
        f"Grounded={report.get('grounded_papers')} | "
        f"Unverified={report.get('unverified_papers')} | "
        f"UniqueAlphaGenomeCalls={report.get('unique_variant_audits')} | "
        f"DedupedCitations={report.get('deduped_variant_audits')} | "
        f"ARESPeakPromptTokens={report.get('peak_prompt_tokens')}"
    )
    if cache_auditor is not None:
        print(
            f"DiskCache: unique_calls={cache_auditor.unique_calls}, "
            f"cache_hits={cache_auditor.cache_hits}"
        )

    metrics = report.get("benchmark_metrics")
    if metrics:
        print(
            "Benchmark Metrics: "
            f"P/R/F1={metrics['extraction_precision']:.3f}/"
            f"{metrics['extraction_recall']:.3f}/{metrics['extraction_f1']:.3f} | "
            f"DistractorFPR={metrics['distractor_false_positive_rate']:.3f} | "
            f"VerdictAcc={metrics['verdict_accuracy']:.3f} "
            f"({metrics['verdict_correct']}/{metrics['verdict_total']})"
        )

    print("\nPaper Verdicts:")
    for item in report.get("results", []):
        grounded = item.get("grounded") or {}
        verdict = (item.get("verdict") or {}).get("verdict", "unknown")
        variant_id = grounded.get("variant_id") or "-"
        gene = grounded.get("gene") or "-"
        tissue = grounded.get("biosample_name") or "-"
        print(f"  {item['paper_id']:<28} | {variant_id:<22} | {gene:<10} | {tissue:<20} | {verdict}")

    if rolling_cmp is not None:
        print("\nRolling-Chat Comparison:")
        print(
            f"  ARES peak prompt tokens:         {report.get('peak_prompt_tokens')} (O(1) bounded)"
        )
        print(
            f"  Rolling-Chat peak prompt tokens: {rolling_cmp['peak_prompt_tokens']} "
            f"(O(N) growing across {rolling_cmp['papers_processed']} papers, "
            f"overflowed_{rolling_cmp['context_window_tokens']}={rolling_cmp['overflowed']})"
        )
        print(
            f"  Auditor calls: ARES={report.get('unique_variant_audits')} vs "
            f"Rolling-Chat={rolling_cmp['auditor_calls']}"
        )

    md_ref_id = report.get("report_md_ref_id")
    if md_ref_id:
        print(f"\nArtifactStore reports: json={report.get('report_json_ref_id')}, md={md_ref_id}")


def run_audit(
    *,
    mode: str = "benchmark",
    query: str = "enhancer variant expression",
    max_papers: int = 12,
    live_alphagenome: bool = False,
    max_live_calls: int = 3,
    cache_dir: str | Path | None = None,
    run_dir: str | Path | None = None,
    compare_rolling_chat: bool = False,
    max_concurrent: int | None = None,
    llm: LLMClient | None = None,
) -> tuple[RunResult, dict[str, Any] | None]:
    """Execute the Literature-vs-AlphaGenome ARES audit pipeline."""
    if mode == "benchmark":
        papers: list[PaperRecord] = get_benchmark_corpus()[:max_papers]
        live_lookup = False
    elif mode == "live_search":
        papers = fetch_europepmc_open_access(query=query, max_results=max_papers)
        live_lookup = True
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    base_auditor: AlphaGenomeAuditor = (
        LiveAlphaGenomeAuditor(max_live_calls=max_live_calls)
        if live_alphagenome
        else MockAlphaGenomeAuditor()
    )

    def _exec(resolved_run_dir: Path) -> tuple[RunResult, dict[str, Any] | None]:
        default_cache = (
            Path(".ares/ag_lit_audit_cache")
            if live_alphagenome
            else (resolved_run_dir / "ag_cache")
        )
        resolved_cache_dir = Path(cache_dir) if cache_dir is not None else default_cache
        cached_auditor = DiskCacheAuditor(base_auditor, resolved_cache_dir)
        machine = build_machine(cached_auditor, llm=llm, live_lookup=live_lookup)
        root = TaskSpec(
            state="ingest_corpus",
            input={"papers": [p.model_dump() for p in papers]},
        )
        eff_concurrent = max_concurrent if max_concurrent is not None else (2 if llm is not None else 4)
        result = machine.run(root, run_dir=resolved_run_dir, max_concurrent=eff_concurrent)
        rolling_cmp: dict[str, Any] | None = None
        if compare_rolling_chat:
            # Measure rolling-chat baseline with a fresh uncached mock/live auditor so call counts are fair.
            baseline_auditor: AlphaGenomeAuditor = (
                LiveAlphaGenomeAuditor() if live_alphagenome else MockAlphaGenomeAuditor()
            )
            rolling_cmp = run_rolling_chat_baseline(papers, baseline_auditor, llm=llm)
        _print_report(
            result,
            ArtifactStore(resolved_run_dir / "artifacts"),
            cache_auditor=cached_auditor,
            rolling_cmp=rolling_cmp,
        )
        return result, rolling_cmp

    if run_dir is not None:
        return _exec(Path(run_dir))

    with tempfile.TemporaryDirectory(prefix="ares_lit_audit_") as tmpdir:
        return _exec(Path(tmpdir))


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Run ARES Regime C Literature-vs-AlphaGenome Mechanistic Auditing.",
    )
    parser.add_argument(
        "--mode",
        choices=["benchmark", "live_search"],
        default="benchmark",
        help="Run offline 12-paper benchmark or live Europe PMC open-access search.",
    )
    parser.add_argument(
        "--query",
        default="enhancer variant expression",
        help="Europe PMC search query when --mode live_search is selected.",
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=12,
        help="Maximum papers to audit (default: 12).",
    )
    parser.add_argument(
        "--live-alphagenome",
        action="store_true",
        help="Use LiveAlphaGenomeAuditor instead of MockAlphaGenomeAuditor.",
    )
    parser.add_argument(
        "--max-live-calls",
        type=int,
        default=3,
        help="Hard cap on live AlphaGenome API calls per run (default: 3).",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional directory for DiskCacheAuditor JSON cache.",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Optional persistent ARES run directory (uses temporary dir if omitted).",
    )
    parser.add_argument(
        "--compare-rolling-chat",
        action="store_true",
        help="Also run the rolling-chat baseline and compare prompt token growth.",
    )
    parser.add_argument(
        "--mock",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use deterministic offline extractor/reconciler (default: True unless --base-url is set).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL when running with --no-mock (default: http://localhost:11434/v1).",
    )
    parser.add_argument(
        "--model",
        default="qwen2.5:3b",
        help="Model name for OpenAICompatClient when running with --no-mock.",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help="Optional reasoning_effort passed to OpenAICompatClient (e.g., none, low).",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=None,
        help="Worker concurrency for ARES waves (defaults to 2 with live LLM, 4 with mock).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for examples.alphagenome_lit_audit.run."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    use_mock = (args.base_url is None) if args.mock is None else bool(args.mock)

    llm: OpenAICompatClient | None = None
    if not use_mock:
        llm = OpenAICompatClient(
            base_url=args.base_url or "http://localhost:11434/v1",
            model=args.model,
            api_key=os.environ.get("OPENAI_API_KEY"),
            timeout_s=180.0,
            reasoning_effort=args.reasoning_effort,
        )

    result, _ = run_audit(
        mode=args.mode,
        query=args.query,
        max_papers=args.max_papers,
        live_alphagenome=bool(args.live_alphagenome),
        max_live_calls=args.max_live_calls,
        cache_dir=args.cache_dir,
        run_dir=args.run_dir,
        compare_rolling_chat=bool(args.compare_rolling_chat),
        max_concurrent=args.max_concurrent,
        llm=llm,
    )
    return 0 if result.status == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
