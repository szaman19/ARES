"""CLI Benchmark Runner & Markdown/Viz Report Generator for Norman 2019 CRISPRa Swarm."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from ares.ext.viz import write_visualizer_html
from examples.asymmetric_swarm_bench.llm_client import DualVLLMManager, VLLMSolverClient
from examples.norman_crispr_swarm.arms import ARM_NAMES, NormanArmMetrics, run_single_arm_on_task
from examples.norman_crispr_swarm.cellgemma_oracle import (
    DEFAULT_CELLGEMMA_CACHE,
    CellGemmaNormanOracle,
)
from examples.norman_crispr_swarm.dataset import NormanDataset, load_real_norman_dataset
from examples.norman_crispr_swarm.tasks import (
    TASK_BY_ID,
    TASK_DEFINITIONS,
    compute_analytical_baselines,
)
from examples.norman_crispr_swarm.tools import build_task_bundle

DEFAULT_WORK_DIR = Path("/home/szaman5/ARES/.ares/norman_crispr_swarm_out")


def summarize_arm(runs: list[NormanArmMetrics]) -> dict[str, Any]:
    if not runs:
        return {"runs": 0, "pass_rate": 0.0}
    n = len(runs)
    won_runs = [r for r in runs if r.passed]
    win_assays = [float(r.assays_to_win) for r in won_runs if r.assays_to_win is not None]
    total_assays = sum(r.assays_used for r in runs)
    total_halluc = sum(r.invalid_pair_hallucinations for r in runs)

    return {
        "runs": n,
        "passed": len(won_runs),
        "pass_rate": round(len(won_runs) / n, 4),
        "mean_best_score": round(sum(r.best_score for r in runs) / n, 4),
        "mean_assays_used": round(total_assays / n, 2),
        "mean_assays_to_win": round(sum(win_assays) / len(win_assays), 2) if win_assays else None,
        "total_invalid_pair_hallucinations": total_halluc,
        "total_cellgemma_calls": sum(r.cellgemma_calls for r in runs),
        "total_kg_calls": sum(r.kg_calls for r in runs),
        "total_32b_tokens": sum(r.planner_32b_tokens for r in runs),
        "mean_32b_tokens": round(sum(r.planner_32b_tokens for r in runs) / n, 1),
        "total_4b_tokens": sum(r.worker_4b_tokens for r in runs),
        "mean_4b_tokens": round(sum(r.worker_4b_tokens for r in runs) / n, 1),
        "max_peak_prompt_tokens": max((r.peak_prompt_tokens for r in runs), default=0),
        "median_peak_prompt_tokens": (
            round(float(statistics.median([r.peak_prompt_tokens for r in runs])), 1) if runs else 0.0
        ),
        "mean_wall_clock_s": round(sum(r.wall_clock_s for r in runs) / n, 2),
        "total_tasks_pruned": sum(r.tasks_pruned for r in runs),
        "total_replans_used": sum(r.replans_used for r in runs),
        "total_context_overflows": sum(r.context_overflows for r in runs),
        "solved_task_ids": sorted(r.task_id for r in won_runs),
    }


def compute_suite_baselines(
    dataset: NormanDataset,
    oracle: CellGemmaNormanOracle,
    task_ids: tuple[str, ...],
    *,
    assay_budget: int = 10,
) -> dict[str, Any]:
    per_task = [
        compute_analytical_baselines(
            dataset,
            TASK_BY_ID[tid],
            cellgemma_oracle=oracle,
            assay_budget=assay_budget,
        )
        for tid in task_ids
    ]
    n = max(1, len(per_task))
    cg_hits = [t for t in per_task if t["cellgemma_topK_hit"] and t["cellgemma_topK_hit_assay_idx"] is not None]
    return {
        "task_count": len(per_task),
        "assay_budget": assay_budget,
        "cellgemma_cache_count": len(oracle.cached_perts),
        "single_gene_oracle_rate": round(sum(1 for t in per_task if t["single_gene_oracle_hit"]) / n, 4),
        "random_pairs_budget_rate": round(sum(t["random_pairs_budget_prob"] for t in per_task) / n, 4),
        "oracle_additive_topK_rate": round(sum(1 for t in per_task if t["oracle_additive_topK_hit"]) / n, 4),
        "cellgemma_topK_rate": round(sum(1 for t in per_task if t["cellgemma_topK_hit"]) / n, 4),
        "cellgemma_topK_mean_assays_to_win": (
            round(sum(int(t["cellgemma_topK_hit_assay_idx"]) for t in cg_hits) / len(cg_hits), 2)
            if cg_hits
            else None
        ),
        "per_task": per_task,
    }


def format_scoreboard_markdown(
    baselines: dict[str, Any],
    by_arm: dict[str, dict[str, Any]],
    runs: list[NormanArmMetrics],
    task_ids: tuple[str, ...],
) -> str:
    budget = baselines.get("assay_budget", 10)
    lines: list[str] = [
        f"# Norman 2019 Combinatorial CRISPRa ARES Showcase ({len(task_ids)} Tasks, Budget={budget} Assays)",
        "",
        "## Analytical & Virtual-Screening Baselines (Non-LLM)",
        "",
        "| Baseline | Pass Rate | Mean Assays to Win | Notes |",
        "| --- | ---: | ---: | --- |",
        f"| Single-Gene Oracle (all 105 singles) | {baselines['single_gene_oracle_rate']*100:.1f}% | — | Proves 0/105 single genes solve any task |",
        f"| Random-{budget} Pairs (exact hypergeometric) | {baselines['random_pairs_budget_rate']*100:.1f}% | — | Blind combinatorial chance across 131 pairs |",
        f"| CellGemma-E4B Top-{budget} Virtual Screen | {baselines['cellgemma_topK_rate']*100:.1f}% | {baselines['cellgemma_topK_mean_assays_to_win'] or '—'} | Uses 105 free in-silico CellGemma singles (no epistasis) |",
        f"| Oracle Additive Top-{budget} (105 free singles!) | {baselines['oracle_additive_topK_rate']*100:.1f}% | — | Unfair upper bound: 105 wet-lab singles free |",
        "",
        "## Controlled LLM Arms",
        "",
        "| Arm | Pass | Pass Rate | Mean Assays->Win | Hallucinated Pairs | Pruned | Replans | Total 32B Tok | Total 4B Tok | Max Peak Prompt | Mean Wall (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm_name, st in by_arm.items():
        if st.get("runs", 0) == 0:
            continue
        m_win = f"{st['mean_assays_to_win']:.2f}" if st.get("mean_assays_to_win") is not None else "—"
        lines.append(
            f"| `{arm_name}` | {st['passed']}/{st['runs']} | {st['pass_rate']*100:.1f}% | {m_win} | "
            f"{st['total_invalid_pair_hallucinations']} | {st['total_tasks_pruned']} | {st['total_replans_used']} | "
            f"{st['total_32b_tokens']:,} | {st['total_4b_tokens']:,} | {st['max_peak_prompt_tokens']:,} | {st['mean_wall_clock_s']:.1f} |"
        )

    lines.extend(["", "## Per-Task Outcome Matrix", ""])
    arms_present = [a for a in by_arm if by_arm[a].get("runs", 0) > 0]
    header = "| Task | CellGemma Top-K | " + " | ".join(f"`{a}`" for a in arms_present) + " |"
    sep = "| --- | --- | " + " | ".join("---" for _ in arms_present) + " |"
    lines.extend([header, sep])

    by_key = {(r.arm, r.task_id): r for r in runs}
    base_map = {t["task_id"]: t for t in baselines["per_task"]}
    for tid in task_ids:
        bt = base_map[tid]
        cg_cell = f"PASS @{bt['cellgemma_topK_hit_assay_idx']}" if bt["cellgemma_topK_hit"] else "FAIL"
        row_cells = [tid, cg_cell]
        for arm in arms_present:
            r = by_key.get((arm, tid))
            if r is None:
                row_cells.append("—")
            elif r.passed:
                row_cells.append(f"PASS `{r.winning_perturbation}` ({r.assays_to_win}/{r.assays_used})")
            else:
                row_cells.append(f"FAIL (s={r.best_score:.2f}, {r.assays_used}a)")
        lines.append("| " + " | ".join(row_cells) + " |")

    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    *,
    work_dir: Path,
    task_ids: tuple[str, ...],
    arms: tuple[str, ...],
    assay_budget: int = 10,
    planner_model: str = "Qwen/Qwen3-32B-AWQ",
    worker_model: str = "Qwen/Qwen3-4B",
    planner_port: int = 8765,
    worker_port: int = 8766,
    cache_path: Path = DEFAULT_CELLGEMMA_CACHE,
    export_viz: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    results_dir = work_dir / "arm_task_metrics"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = work_dir / "benchmark_summary.json"
    scoreboard_path = work_dir / "scoreboard.md"

    dataset = load_real_norman_dataset()
    oracle = CellGemmaNormanOracle.from_jsonl(cache_path)
    baselines = compute_suite_baselines(dataset, oracle, task_ids, assay_budget=assay_budget)

    servers = DualVLLMManager(
        python_bin=Path(sys.executable),
        log_dir=work_dir / "vllm_logs",
        planner_model=planner_model,
        worker_model=worker_model,
        planner_port=planner_port,
        worker_port=worker_port,
    )

    all_metrics: list[NormanArmMetrics] = []
    viz_paths: dict[str, str] = {}
    try:
        servers.start_both()
        planner_client = VLLMSolverClient(
            base_url=servers.planner.base_url,
            model="planner32b",
            enable_thinking=True,
            default_max_tokens=2048,
            timeout_s=150.0,
        )
        worker_client = VLLMSolverClient(
            base_url=servers.worker.base_url,
            model="worker4b",
            enable_thinking=False,
            default_max_tokens=1280,
            timeout_s=90.0,
        )
        try:
            for tid in task_ids:
                for arm in arms:
                    cache_file = results_dir / f"{arm}__{tid}.json"
                    run_dir = work_dir / "runs" / arm / tid
                    if cache_file.exists():
                        m = NormanArmMetrics.model_validate_json(cache_file.read_text(encoding="utf-8"))
                        all_metrics.append(m)
                        print(
                            f"[Cached] {arm:18s} | {tid:32s} | pass={str(m.passed):5s} | "
                            f"pert={str(m.winning_perturbation or '-'):15s} | assays={m.assays_used:2d} | "
                            f"32B={m.planner_32b_tokens:6d} | 4B={m.worker_4b_tokens:6d}",
                            flush=True,
                        )
                    else:
                        bundle = build_task_bundle(tid, dataset, oracle, assay_budget=assay_budget)
                        m = run_single_arm_on_task(
                            arm,
                            bundle,
                            planner32b=planner_client,
                            worker4b=worker_client,
                            run_dir=run_dir,
                        )
                        cache_file.write_text(m.model_dump_json(indent=2), encoding="utf-8")
                        all_metrics.append(m)
                        print(
                            f"[Done]   {arm:18s} | {tid:32s} | pass={str(m.passed):5s} | "
                            f"pert={str(m.winning_perturbation or '-'):15s} | assays={m.assays_used:2d} | "
                            f"prune={m.tasks_pruned} | halluc={m.invalid_pair_hallucinations} | "
                            f"32B={m.planner_32b_tokens:6d} | 4B={m.worker_4b_tokens:6d} | {m.wall_clock_s:5.1f}s",
                            flush=True,
                        )

                    if export_viz and arm == "asymmetric_ares" and (run_dir / "state.json").exists():
                        viz_out = work_dir / "viz" / f"{arm}__{tid}.html"
                        write_visualizer_html(
                            viz_out,
                            run_dir=run_dir,
                            include_curated_stories=False,
                            title=f"ARES Norman CRISPRa Showcase — {tid} ({arm})",
                        )
                        viz_paths[tid] = str(viz_out)

                    partial_by_arm = {a: summarize_arm([x for x in all_metrics if x.arm == a]) for a in arms}
                    scoreboard_path.write_text(
                        format_scoreboard_markdown(baselines, partial_by_arm, all_metrics, task_ids),
                        encoding="utf-8",
                    )
                    summary_path.write_text(
                        json.dumps(
                            {
                                "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
                                "completed_runs": len(all_metrics),
                                "total_planned_runs": len(task_ids) * len(arms),
                                "baselines": baselines,
                                "arms": partial_by_arm,
                                "viz_paths": viz_paths,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
        finally:
            planner_client.close()
            worker_client.close()
    finally:
        servers.stop_all()

    by_arm_final = {a: summarize_arm([x for x in all_metrics if x.arm == a]) for a in arms}
    scoreboard_md = format_scoreboard_markdown(baselines, by_arm_final, all_metrics, task_ids)
    scoreboard_path.write_text(scoreboard_md, encoding="utf-8")

    payload = {
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "task_ids": list(task_ids),
        "assay_budget": assay_budget,
        "baselines": baselines,
        "arms": by_arm_final,
        "viz_paths": viz_paths,
        "runs": [x.model_dump() for x in all_metrics],
    }
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Norman 2019 Combinatorial CRISPRa ARES Showcase.")
    parser.add_argument(
        "--tasks",
        default=",".join(t.task_id for t in TASK_DEFINITIONS),
        help="Comma-separated task IDs.",
    )
    parser.add_argument(
        "--arms",
        default=",".join(ARM_NAMES),
        help="Comma-separated arm names.",
    )
    parser.add_argument("--assay-budget", type=int, default=10)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CELLGEMMA_CACHE)
    parser.add_argument("--planner-model", default="Qwen/Qwen3-32B-AWQ")
    parser.add_argument("--worker-model", default="Qwen/Qwen3-4B")
    parser.add_argument("--export-viz", action="store_true")
    parser.add_argument("--baselines-only", action="store_true")
    args = parser.parse_args()

    task_ids = tuple(x.strip() for x in args.tasks.split(",") if x.strip())
    arms = tuple(x.strip() for x in args.arms.split(",") if x.strip())

    if args.baselines_only:
        dataset = load_real_norman_dataset()
        oracle = CellGemmaNormanOracle.from_jsonl(args.cache_path)
        baselines = compute_suite_baselines(dataset, oracle, task_ids, assay_budget=args.assay_budget)
        print(json.dumps(baselines, indent=2))
        return 0

    payload = run_benchmark(
        work_dir=args.work_dir,
        task_ids=task_ids,
        arms=arms,
        assay_budget=args.assay_budget,
        planner_model=args.planner_model,
        worker_model=args.worker_model,
        cache_path=args.cache_path,
        export_viz=args.export_viz,
    )
    print("\n=== BENCHMARK COMPLETE ===", flush=True)
    print((args.work_dir / "scoreboard.md").read_text(encoding="utf-8"), flush=True)
    _ = payload
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
