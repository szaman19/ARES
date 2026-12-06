"""Crash-resumable CLI runner & Kill-Criteria evaluator for Milestone 3.2 Asymmetric Benchmark."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from examples.asymmetric_swarm_bench.arms import (
    ARM_NAMES,
    ArmRunMetrics,
    run_single_arm_on_task,
)
from examples.asymmetric_swarm_bench.llm_client import DualVLLMManager, VLLMSolverClient
from examples.asymmetric_swarm_bench.tasks import (
    ALL_TASK_IDS,
    SMOKE_TASK_IDS,
    build_task_bundle,
)


def summarize_arm(runs: list[ArmRunMetrics]) -> dict[str, Any]:
    n = max(1, len(runs))
    passed = sum(1 for r in runs if r.passed)
    gen = [r for r in runs if r.regime == "genomics"]
    for_ = [r for r in runs if r.regime == "forensics"]
    return {
        "tasks": len(runs),
        "passed": passed,
        "pass_rate": round(passed / n, 4),
        "genomics_pass_rate": round(sum(1 for r in gen if r.passed) / max(1, len(gen)), 4),
        "forensics_pass_rate": round(sum(1 for r in for_ if r.passed) / max(1, len(for_)), 4),
        "mean_32b_tokens": round(sum(r.planner_32b_tokens for r in runs) / n, 1),
        "total_32b_tokens": sum(r.planner_32b_tokens for r in runs),
        "mean_4b_tokens": round(sum(r.worker_4b_tokens for r in runs) / n, 1),
        "max_peak_prompt_tokens": max((r.peak_prompt_tokens for r in runs), default=0),
        "median_peak_prompt_tokens": round(float(statistics.median([r.peak_prompt_tokens for r in runs])), 1) if runs else 0.0,
        "mean_wall_clock_s": round(sum(r.wall_clock_s for r in runs) / n, 2),
        "total_tasks_pruned": sum(r.tasks_pruned for r in runs),
        "total_replans_used": sum(r.replans_used for r in runs),
        "total_context_overflows": sum(r.context_overflows for r in runs),
        "solved_task_ids": sorted(r.task_id for r in runs if r.passed),
    }


def evaluate_kill_criteria(by_arm: dict[str, dict[str, Any]], raw_runs: list[ArmRunMetrics]) -> dict[str, Any]:
    asym = by_arm.get("asymmetric_ares", {})
    r4b = by_arm.get("4b_rolling_react", {})
    s4b = by_arm.get("4b_static_solver", {})
    r32b = by_arm.get("32b_rolling_react", {})

    asym_solved = set(asym.get("solved_task_ids", []))
    must_solve_traps = {"reg_bcl11a_erythroid", "audit_pmc13213313_typo"}.issubset(asym_solved)
    gain_over_4b_react = asym.get("pass_rate", 0.0) - r4b.get("pass_rate", 0.0)
    gain_over_4b_static = asym.get("pass_rate", 0.0) - s4b.get("pass_rate", 0.0)
    crit_a = bool(must_solve_traps and gain_over_4b_react >= 0.25 and gain_over_4b_static >= 0.25)

    r32_tok = max(1, int(r32b.get("total_32b_tokens", 1)))
    asym_32_tok = int(asym.get("total_32b_tokens", 0))
    tok_32b_savings = 1.0 - (asym_32_tok / r32_tok)
    matches_or_beats_32b = asym.get("pass_rate", 0.0) >= r32b.get("pass_rate", 0.0)
    bounded_o1 = int(asym.get("max_peak_prompt_tokens", 99999)) <= 3500
    crit_b = bool(matches_or_beats_32b and tok_32b_savings >= 0.50 and bounded_o1)

    _ = raw_runs
    return {
        "overall_go": bool(crit_a and crit_b),
        "criterion_a_escape_stalls_and_beat_4b_by_25pct": {
            "passed": crit_a,
            "solved_bcl11a_and_pmc13213313": must_solve_traps,
            "gain_over_4b_rolling_react": round(gain_over_4b_react, 4),
            "gain_over_4b_static_solver": round(gain_over_4b_static, 4),
        },
        "criterion_b_pareto_beat_32b_single_chain": {
            "passed": crit_b,
            "asymmetric_pass_rate": asym.get("pass_rate", 0.0),
            "react_32b_pass_rate": r32b.get("pass_rate", 0.0),
            "32b_token_reduction_fraction": round(tok_32b_savings, 4),
            "asymmetric_max_peak_prompt_tokens": asym.get("max_peak_prompt_tokens", 0),
            "react_32b_max_peak_prompt_tokens": r32b.get("max_peak_prompt_tokens", 0),
        },
    }


def run_benchmark(
    *,
    work_dir: Path,
    task_ids: tuple[str, ...],
    arms: tuple[str, ...] = ARM_NAMES,
    planner_model: str = "Qwen/Qwen3-32B-AWQ",
    worker_model: str = "Qwen/Qwen3-4B",
    planner_port: int = 8765,
    worker_port: int = 8766,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    results_dir = work_dir / "arm_task_metrics"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = work_dir / "benchmark_summary.json"

    servers = DualVLLMManager(
        python_bin=Path(sys.executable),
        log_dir=work_dir / "vllm_logs",
        planner_model=planner_model,
        worker_model=worker_model,
        planner_port=planner_port,
        worker_port=worker_port,
    )

    all_metrics: list[ArmRunMetrics] = []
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
            default_max_tokens=1536,
            timeout_s=90.0,
        )
        try:
            for tid in task_ids:
                for arm in arms:
                    cache_file = results_dir / f"{arm}__{tid}.json"
                    if cache_file.exists():
                        m = ArmRunMetrics.model_validate_json(cache_file.read_text(encoding="utf-8"))
                        all_metrics.append(m)
                        print(
                            f"[Cached] {arm:20s} | {tid:30s} | pass={str(m.passed):5s} | "
                            f"32B_tok={m.planner_32b_tokens:6d} | 4B_tok={m.worker_4b_tokens:6d} | "
                            f"peak={m.peak_prompt_tokens:5d} | {m.wall_clock_s:5.1f}s",
                            flush=True,
                        )
                        continue

                    bundle = build_task_bundle(tid)
                    run_dir = work_dir / "runs" / arm / tid
                    try:
                        m = run_single_arm_on_task(
                            arm,
                            bundle,
                            planner32b=planner_client,
                            worker4b=worker_client,
                            run_dir=run_dir,
                        )
                    finally:
                        bundle.cleanup()

                    cache_file.write_text(m.model_dump_json(indent=2), encoding="utf-8")
                    all_metrics.append(m)
                    print(
                        f"[Done]   {arm:20s} | {tid:30s} | pass={str(m.passed):5s} | "
                        f"32B_tok={m.planner_32b_tokens:6d} | 4B_tok={m.worker_4b_tokens:6d} | "
                        f"peak={m.peak_prompt_tokens:5d} | prune={m.tasks_pruned} | {m.wall_clock_s:5.1f}s",
                        flush=True,
                    )

                    # Live checkpoint summary after every single run
                    partial_by_arm = {
                        a: summarize_arm([x for x in all_metrics if x.arm == a])
                        for a in arms
                    }
                    summary_path.write_text(
                        json.dumps(
                            {
                                "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
                                "completed_runs": len(all_metrics),
                                "total_planned_runs": len(task_ids) * len(arms),
                                "arms": partial_by_arm,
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
    verdict = evaluate_kill_criteria(by_arm_final, all_metrics)
    final_payload = {
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "task_ids": list(task_ids),
        "arms": by_arm_final,
        "kill_criteria_verdict": verdict,
        "runs": [x.model_dump() for x in all_metrics],
    }
    summary_path.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    return final_payload


def certify_winners_live_alphagenome(work_dir: Path, max_live_calls: int = 3) -> dict[str, Any]:
    """Strictly budgeted post-benchmark live AlphaGenome certification (<= max_live_calls API calls)."""
    from examples.alphagenome_reg_design.oracle import (
        LOCUS_TASKS,
        DiskCacheOracle,
        LiveAlphaGenomeOracle,
    )

    env_file = Path(os.path.expanduser("~/.env"))
    if not os.environ.get("ALPHAGENOME_API_KEY") and not env_file.exists():
        raise RuntimeError(
            "ALPHAGENOME_API_KEY not set. Add `ALPHAGENOME_API_KEY=...` to ~/.env (chmod 600 ~/.env) before --certify-live."
        )

    cache_dir = work_dir / "live_alphagenome_cert_cache"
    live_oracle = DiskCacheOracle(
        LiveAlphaGenomeOracle(cache_dir=cache_dir),
        cache_dir=cache_dir,
        eval_budget=max_live_calls,
        raise_on_budget=True,
    )
    cert_out: dict[str, Any] = {}
    for task_id, locus_key in (
        ("reg_bcl11a_erythroid", "bcl11a_erythroid"),
        ("reg_apoa1_liver_switch", "apoa1_liver_switch"),
        ("reg_apoa1_rescue", "apoa1_rescue"),
    ):
        if live_oracle.unique_evals >= max_live_calls:
            break
        res_file = work_dir / "runs" / "asymmetric_ares" / task_id / "result.json"
        if not res_file.exists():
            continue
        sol_data = json.loads(res_file.read_text(encoding="utf-8"))
        cand = sol_data.get("solution")
        locus = LOCUS_TASKS[locus_key]
        seq = ""
        if isinstance(cand, str):
            seq = cand
        elif isinstance(cand, dict) and isinstance(cand.get("edits"), list):
            from examples.alphagenome_reg_design.motifs import apply_macro_action, scan_motif_slots

            slots = scan_motif_slots(locus.base_window_seq)
            cur = locus.base_window_seq
            for ed in cand["edits"]:
                cur = apply_macro_action(cur, locus.base_window_seq, ed, locus.edit_budget, locus.locked_offsets, slots).seq
            seq = cur
        if len(seq) == locus.window_length:
            card = live_oracle.evaluate(locus, seq)
            cert_out[task_id] = card.model_dump()
    out_file = work_dir / "live_alphagenome_certification.json"
    out_file.write_text(json.dumps(cert_out, indent=2), encoding="utf-8")
    return {"live_api_calls_used": live_oracle.unique_evals, "certified": cert_out}


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 3.2 Asymmetric Planner + Swarm Fail-Fast Benchmark")
    parser.add_argument("--work-dir", type=Path, default=Path(".ares/asymmetric_swarm_m32"))
    parser.add_argument("--mode", choices=["smoke", "full", "certify_live"], default="smoke")
    parser.add_argument("--arms", nargs="*", default=list(ARM_NAMES))
    parser.add_argument("--max-live-calls", type=int, default=3)
    args = parser.parse_args()

    if args.mode == "certify_live":
        out = certify_winners_live_alphagenome(args.work_dir, max_live_calls=args.max_live_calls)
        print(json.dumps(out, indent=2))
        return

    t_ids = SMOKE_TASK_IDS if args.mode == "smoke" else ALL_TASK_IDS
    summary = run_benchmark(
        work_dir=args.work_dir,
        task_ids=t_ids,
        arms=tuple(args.arms),
    )
    print("\n=== BENCHMARK SUMMARY ===")
    for arm, stats in summary["arms"].items():
        print(
            f"{arm:20s}: pass={stats['passed']}/{stats['tasks']} ({stats['pass_rate']:.1%}) | "
            f"32B_tok={stats['total_32b_tokens']:7d} | 4B_tok={int(stats['mean_4b_tokens']*stats['tasks']):7d} | "
            f"max_peak={stats['max_peak_prompt_tokens']:5d} | mean_s={stats['mean_wall_clock_s']:5.1f}s"
        )
    print("\n=== KILL CRITERIA VERDICT ===")
    print(json.dumps(summary["kill_criteria_verdict"], indent=2))


if __name__ == "__main__":
    main()
