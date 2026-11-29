"""CLI runner & benchmark harness for Regime A multi-tissue regulatory design."""

from __future__ import annotations

import argparse
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ares import ArtifactStore, RunResult, TaskSpec
from ares.ext.llm import LLMClient, OpenAICompatClient
from examples.alphagenome_reg_design.baselines import (
    BaselineResult,
    run_evolutionary_ga,
    run_greedy_hill_climber,
    run_motif_beam_search,
    run_rolling_context_llm,
)
from examples.alphagenome_reg_design.machine import build_machine
from examples.alphagenome_reg_design.oracle import (
    LOCUS_TASKS,
    DiskCacheOracle,
    LiveAlphaGenomeOracle,
    MockBiophysicalOracle,
    SequenceOracle,
)


def _unwrap_output(value: Any, store: ArtifactStore) -> Any:
    if ArtifactStore.is_artifact_handle(value):
        ref_id = ArtifactStore.extract_ref_id(value)
        if ref_id is not None:
            return store.get_json(ref_id)
    return value


def _make_inner_oracle(live_alphagenome: bool, cache_dir: Path) -> SequenceOracle:
    if live_alphagenome:
        return LiveAlphaGenomeOracle(cache_dir=cache_dir)
    return MockBiophysicalOracle()


def run_ares_reg_design(
    *,
    task_id: str = "apoa1_liver_switch",
    eval_budget: int = 40,
    max_rounds: int = 5,
    race_mode: bool = True,
    live_alphagenome: bool = False,
    max_concurrent: int | None = None,
    cache_dir: Path,
    run_dir: Path,
    llm: LLMClient | None = None,
) -> tuple[RunResult, dict[str, Any], DiskCacheOracle]:
    """Run the ARES PDA regulatory design state machine under a DiskCacheOracle."""
    inner = _make_inner_oracle(live_alphagenome, cache_dir)
    oracle = DiskCacheOracle(inner, cache_dir=cache_dir, eval_budget=eval_budget)
    machine = build_machine(
        oracle,
        llm=llm,
        max_rounds=max_rounds,
        branches_per_run=3,
        race_mode=race_mode,
    )
    eff_concurrent = max_concurrent if max_concurrent is not None else (2 if llm is not None else 3)
    result = machine.run(
        TaskSpec(
            state="plan_locus",
            input={"task": task_id, "max_rounds": max_rounds, "race_mode": race_mode},
        ),
        run_dir=run_dir,
        max_concurrent=eff_concurrent,
    )
    store = ArtifactStore(run_dir / "artifacts")
    output = _unwrap_output(result.output, store) or {}
    return result, output, oracle


def _format_benchmark_table(
    task_id: str,
    eval_budget: int,
    rows: list[BaselineResult],
) -> str:
    locus = LOCUS_TASKS[task_id]
    header = (
        f"ARES Regime A Benchmark | task={task_id} ({locus.blinded_label}) | "
        f"eval_budget={eval_budget}"
    )
    cols = (
        f"{'Method':<18} | {'Pass':<5} | {'TargetRNA':>9} | {'Splice':>6} | "
        f"{'Edits':>5} | {'Evals':>5} | {'Hits':>4} | {'PeakPrompt':>10} | {'TotTok':>7} | {'Sec':>6} | {'Notes'}"
    )
    sep = "-" * len(cols)
    lines = [header, sep, cols, sep]
    for r in rows:
        sc = r.best_scorecard
        rna = f"{sc.target_rna_log2fc:+.3f}" if sc else "  n/a "
        splice = f"{sc.splice_max_delta:.3f}" if sc else " n/a "
        edits = f"{sc.edit_count:>5}" if sc else "  n/a"
        passed = "PASS" if r.passed else "FAIL"
        sec = r.wall_clock_ms / 1000.0
        lines.append(
            f"{r.method:<18} | {passed:<5} | {rna:>9} | {splice:>6} | "
            f"{edits} | {r.evals_used:>5} | {r.cache_hits:>4} | "
            f"{r.peak_prompt_tokens:>10} | {r.total_tokens:>7} | {sec:>6.1f} | {r.notes}"
        )
    lines.append(sep)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for Regime A regulatory design."""
    parser = argparse.ArgumentParser(
        description="Run ARES Regime A constrained multi-tissue regulatory sequence design.",
    )
    parser.add_argument(
        "--task",
        default="apoa1_liver_switch",
        choices=sorted(LOCUS_TASKS),
        help="Built-in regulatory design locus task.",
    )
    parser.add_argument(
        "--eval-budget",
        type=int,
        default=40,
        help="Maximum unique oracle evaluations per method.",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=5,
        help="Maximum refinement rounds per parallel ARES branch.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run all baselines (greedy, ga, motif_beam, rolling_llm) + ARES under identical eval_budget.",
    )
    parser.add_argument(
        "--live-alphagenome",
        action="store_true",
        help="Use LiveAlphaGenomeOracle (requires ALPHAGENOME_API_KEY in ~/.env & alphagenome package).",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional persistent oracle disk-cache directory.",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Optional persistent ARES run directory.",
    )
    parser.add_argument(
        "--mock",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use deterministic offline mock proposer (default: True unless --base-url is set).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL when running with --no-mock.",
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
        help="Worker concurrency for ARES waves (defaults to 2 with live LLM, 3 with mock).",
    )
    parser.add_argument(
        "--race",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use join='any' race mode across parallel branches (default: True).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Regime A regulatory design and benchmarking."""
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

    with tempfile.TemporaryDirectory(prefix="ares_reg_design_") as tmpdir:
        tmp_path = Path(tmpdir)
        run_dir = Path(args.run_dir) if args.run_dir else tmp_path / "ares_run"
        cache_dir = Path(args.cache_dir) if args.cache_dir else tmp_path / "cache"
        ares_cache_dir = cache_dir / "ares"

        result, output, oracle = run_ares_reg_design(
            task_id=args.task,
            eval_budget=args.eval_budget,
            max_rounds=args.max_rounds,
            race_mode=bool(args.race),
            live_alphagenome=bool(args.live_alphagenome),
            max_concurrent=args.max_concurrent,
            cache_dir=ares_cache_dir,
            run_dir=run_dir,
            llm=llm,
        )

        if not args.benchmark:
            sc = output.get("best_scorecard") or {}
            print(
                f"Run {result.run_id} | task={args.task} | status={output.get('status')} | "
                f"certified={output.get('certified')} | branch={output.get('selected_branch')} "
                f"({output.get('strategy')}) | evals={oracle.unique_evals} "
                f"(hits={oracle.cache_hits}) | peak_prompt_tokens={output.get('peak_prompt_tokens')} | "
                f"receipt={output.get('receipt_ref')}"
            )
            if sc:
                print(
                    f"  target_rna={sc.get('target_rna_log2fc', 0.0):+.3f} "
                    f"dnase={sc.get('target_dnase_log2fc', 0.0):+.3f} "
                    f"offtarget={sc.get('offtarget_rna_log2fc')} "
                    f"neighbor={sc.get('neighbor_rna_log2fc', 0.0):+.3f} "
                    f"splice={sc.get('splice_max_delta', 0.0):.3f} "
                    f"edits={sc.get('edit_count')}"
                )
            return 0 if output.get("certified") else 1

        locus = LOCUS_TASKS[args.task]
        inner = _make_inner_oracle(bool(args.live_alphagenome), cache_dir)
        # Each baseline gets an isolated DiskCacheOracle with identical eval_budget.
        g_res = run_greedy_hill_climber(
            DiskCacheOracle(inner, cache_dir / "greedy", args.eval_budget),
            locus,
            args.eval_budget,
        )
        ga_res = run_evolutionary_ga(
            DiskCacheOracle(inner, cache_dir / "ga", args.eval_budget),
            locus,
            args.eval_budget,
        )
        beam_res = run_motif_beam_search(
            DiskCacheOracle(inner, cache_dir / "beam", args.eval_budget),
            locus,
            args.eval_budget,
        )
        roll_res = run_rolling_context_llm(
            DiskCacheOracle(inner, cache_dir / "rolling", args.eval_budget),
            locus,
            llm,
            args.eval_budget,
            max_rounds=args.max_rounds,
        )

        sc_dict = output.get("best_scorecard")
        ares_card = None
        if isinstance(sc_dict, dict):
            from examples.alphagenome_reg_design.oracle import EvalScorecard

            ares_card = EvalScorecard.model_validate(sc_dict)
        dedup_count = sum(
            1
            for ev_task in result.tasks.values()
            if ev_task.state == "eval_candidate" and ev_task.status == "done"
        )
        fallbacks = int(output.get("parse_fallbacks", 0))
        fb_note = f", fallbacks={fallbacks}" if fallbacks else ""
        ares_row = BaselineResult(
            method="ares_pda_dag",
            task_id=args.task,
            passed=bool(output.get("certified", False)),
            best_scorecard=ares_card,
            best_seq=str(output.get("best_seq", locus.base_window_seq)),
            evals_used=oracle.unique_evals,
            cache_hits=oracle.cache_hits,
            peak_prompt_tokens=int(output.get("peak_prompt_tokens", 0)),
            total_tokens=result.usage.total_tokens,
            wall_clock_ms=round(result.wall_clock_ms, 2),
            notes=(
                f"winner={output.get('selected_branch')} "
                f"({output.get('strategy')}, eval_tasks={dedup_count}{fb_note})"
            ),
        )

        table = _format_benchmark_table(
            args.task,
            args.eval_budget,
            [g_res, ga_res, beam_res, roll_res, ares_row],
        )
        print(table)
        return 0 if ares_row.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
