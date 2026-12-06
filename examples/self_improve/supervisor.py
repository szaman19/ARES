"""Cold-Swap Supervisor, Gate-0 Validator, and 5-Way Mechanistic Ablation Runner for ARES Self-Improvement."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from ares.ext.memory import JsonlNoteIndex
from examples.self_improve.ares_wake import (
    EpisodeSummary,
    VLLMCodeClient,
    evaluate_pass_at_1,
    run_ares_wake_episode,
)
from examples.self_improve.benchmark import build_relflow_suite
from examples.self_improve.sleep_compiler import compile_sleep_dataset
from examples.self_improve.sleep_trainer import resolve_local_hf_snapshot
from examples.self_improve.verifier import (
    RelFlowTask,
    compile_learned_library,
    compute_code_hash,
)


def _gpu_used_mib() -> int:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return int(proc.stdout.strip().splitlines()[0].strip())
    except (IndexError, ValueError):
        return 0


class VLLMServer:
    """Clean subprocess manager for `vllm serve` with verified VRAM teardown."""

    def __init__(
        self,
        *,
        python_bin: Path,
        base_model: str = "Qwen/Qwen3-4B",
        port: int = 8769,
        log_dir: Path,
    ) -> None:
        self.python_bin = python_bin
        self.vllm_bin = python_bin.parent / "vllm"
        self.base_model = resolve_local_hf_snapshot(base_model)
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._proc: subprocess.Popen[str] | None = None

    def start(self, adapters: dict[str, Path] | None = None, tag: str = "vllm") -> None:
        self.stop()
        cmd = [
            str(self.vllm_bin),
            "serve",
            self.base_model,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--served-model-name",
            "base",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "4096",
            "--gpu-memory-utilization",
            "0.78",
        ]
        if adapters:
            cmd.extend(["--enable-lora", "--max-lora-rank", "32", "--lora-modules"])
            for name, path in adapters.items():
                cmd.append(f"{name}={path}")

        log_path = self.log_dir / f"{tag}.log"
        fh = log_path.open("w", encoding="utf-8")
        env = dict(os.environ)
        env["VLLM_LOGGING_LEVEL"] = "INFO"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        self._proc = subprocess.Popen(
            cmd,
            stdout=fh,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )

        deadline = time.time() + 240.0
        while time.time() < deadline:
            if self._proc.poll() is not None:
                tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
                raise RuntimeError(f"vLLM exited prematurely ({self._proc.returncode}):\n{tail}")
            try:
                r = httpx.get(f"{self.base_url}/models", timeout=2.0)
                if r.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(1.5)
        self.stop()
        raise TimeoutError(f"Timed out waiting for vLLM at {self.base_url}")

    def stop(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self._proc.wait(timeout=20.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            self._proc = None

        deadline = time.time() + 30.0
        while time.time() < deadline:
            if _gpu_used_mib() < 900:
                return
            time.sleep(1.0)


def summarize_episodes(
    episodes: list[EpisodeSummary],
    *,
    eval_budget: int,
    train_solution_hashes: set[str],
) -> dict[str, Any]:
    def _agg(sub: list[EpisodeSummary]) -> dict[str, Any]:
        if not sub:
            return {"count": 0, "passed": 0, "pass_rate": 0.0}
        passed_eps = [e for e in sub if e.passed]
        capped_evals = [float(e.evals_to_pass) if e.passed and e.evals_to_pass else float(eval_budget) for e in sub]
        return {
            "count": len(sub),
            "passed": len(passed_eps),
            "pass_rate": round(len(passed_eps) / len(sub), 4),
            "mean_trace_acc": round(sum(e.traces_passed / max(1, e.traces_total) for e in sub) / len(sub), 4),
            "mean_evals_used": round(sum(e.evals_used for e in sub) / len(sub), 2),
            "mean_evals_when_solved": round(
                sum(float(e.evals_to_pass or 1) for e in passed_eps) / len(passed_eps), 2
            )
            if passed_eps
            else None,
            "median_budget_capped_evals": round(float(statistics.median(capped_evals)), 2),
            "learned_lib_usage_rate": round(sum(1 for e in sub if e.used_learned_lib) / len(sub), 4),
        }

    total_props = sum(len(e.code_hashes) for e in episodes)
    uniq_props = sum(len(set(e.code_hashes)) for e in episodes)
    all_sigs = {s for e in episodes for s in e.distinct_op_signatures if s and s != "syntax_error"}
    train_copies = sum(1 for e in episodes for h in e.code_hashes if h in train_solution_hashes)
    rep_steps = sum(e.repair_steps for e in episodes)
    rep_imps = sum(e.repair_improvements for e in episodes)

    by_family: dict[str, list[EpisodeSummary]] = {}
    for e in episodes:
        by_family.setdefault(e.family, []).append(e)

    return {
        "all": _agg(episodes),
        "val_id": _agg([e for e in episodes if e.split == "val_id"]),
        "val_ood": _agg([e for e in episodes if e.split == "val_ood"]),
        "mechanistic": {
            "unique_candidate_ratio": round(uniq_props / max(1, total_props), 4),
            "distinct_operator_topologies": len(all_sigs),
            "verbatim_train_copy_rate": round(train_copies / max(1, total_props), 4),
            "repair_improvement_rate": round(rep_imps / max(1, rep_steps), 4) if rep_steps > 0 else 0.0,
            "solved_task_ids": sorted(e.task_id for e in episodes if e.passed),
            "by_family": {
                fam: {
                    "count": len(items),
                    "passed": sum(1 for x in items if x.passed),
                    "pass_rate": round(sum(1 for x in items if x.passed) / len(items), 4),
                }
                for fam, items in sorted(by_family.items())
            },
        },
    }


def evaluate_condition(
    held_out: list[RelFlowTask],
    client: VLLMCodeClient,
    *,
    out_dir: Path,
    model_name: str,
    explorer_model: str | None = None,
    eval_budget: int = 12,
    max_waves: int = 2,
    max_rounds_per_wave: int = 3,
    learned_lib_source: str = "",
    learned_helpers: dict[str, Callable[..., Any]] | None = None,
    playbook: JsonlNoteIndex | None = None,
    train_solution_hashes: set[str],
    concurrency: int = 6,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pass@1 across all held-out tasks
    p1_results: list[EpisodeSummary] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                evaluate_pass_at_1,
                t,
                client,
                model=model_name,
                learned_lib_source=learned_lib_source,
                learned_helpers=learned_helpers,
                playbook=playbook,
                temperature=0.0,
            )
            for t in held_out
        ]
        for f in concurrent.futures.as_completed(futs):
            p1_results.append(f.result())
    p1_results.sort(key=lambda e: e.task_id)

    # 2. ARES Search across all held-out tasks
    ares_results: list[EpisodeSummary] = []
    search_root = out_dir / "ares_episodes"
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                run_ares_wake_episode,
                t,
                client,
                run_dir=search_root / t.task_id,
                eval_budget=eval_budget,
                policy_model=model_name,
                explorer_model=explorer_model,
                learned_lib_source=learned_lib_source,
                learned_helpers=learned_helpers,
                playbook=playbook,
                max_waves=max_waves,
                max_rounds_per_wave=max_rounds_per_wave,
            )
            for t in held_out
        ]
        for f in concurrent.futures.as_completed(futs):
            ares_results.append(f.result())
    ares_results.sort(key=lambda e: e.task_id)

    summary = {
        "model": model_name,
        "eval_budget": eval_budget,
        "has_learned_lib": bool(learned_lib_source.strip()),
        "has_playbook": playbook is not None,
        "pass_at_1": summarize_episodes(p1_results, eval_budget=1, train_solution_hashes=train_solution_hashes),
        "ares_search": summarize_episodes(
            ares_results,
            eval_budget=eval_budget,
            train_solution_hashes=train_solution_hashes,
        ),
        "wall_clock_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "condition_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_wake_train_pass(
    train_tasks: list[RelFlowTask],
    client: VLLMCodeClient,
    *,
    wake_dir: Path,
    policy_model: str,
    explorer_model: str | None,
    eval_budget: int = 12,
    learned_lib_source: str = "",
    learned_helpers: dict[str, Callable[..., Any]] | None = None,
    playbook: JsonlNoteIndex | None = None,
    concurrency: int = 6,
) -> tuple[list[Path], list[EpisodeSummary]]:
    wake_dir.mkdir(parents=True, exist_ok=True)
    ep_dirs: list[Path] = []
    summaries: list[EpisodeSummary] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        fut_map = {}
        for t in train_tasks:
            if t.split != "train":
                raise ValueError(f"Non-train task {t.task_id} passed to Wake!")
            rdir = wake_dir / t.task_id
            ep_dirs.append(rdir)
            fut = pool.submit(
                run_ares_wake_episode,
                t,
                client,
                run_dir=rdir,
                eval_budget=eval_budget,
                policy_model=policy_model,
                explorer_model=explorer_model,
                learned_lib_source=learned_lib_source,
                learned_helpers=learned_helpers,
                playbook=playbook,
            )
            fut_map[fut] = t.task_id
        for fut in concurrent.futures.as_completed(fut_map):
            summaries.append(fut.result())

    summaries.sort(key=lambda e: e.task_id)
    return sorted(ep_dirs), summaries


def run_sleep_subprocess(
    *,
    python_bin: Path,
    repo_root: Path,
    base_model: str,
    pairs_jsonl: Path,
    output_dir: Path,
    seed: int,
) -> dict[str, Any]:
    cmd = [
        str(python_bin),
        "-m",
        "examples.self_improve.sleep_trainer",
        "--base-model",
        base_model,
        "--pairs-jsonl",
        str(pairs_jsonl),
        "--output-dir",
        str(output_dir),
        "--seed",
        str(seed),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"sleep_trainer failed (code={proc.returncode}):\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    return json.loads((output_dir / "sleep_metrics.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="ARES Self-Improvement Experiment Supervisor")
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--python-bin", default=Path("/home/szaman5/ARES/.ares/venv-gpu/bin/python"), type=Path)
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B")
    parser.add_argument("--port", default=8769, type=int)
    parser.add_argument("--cycles", default=2, type=int)
    parser.add_argument("--eval-budget", default=12, type=int)
    parser.add_argument("--gate0-only", action="store_true")
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    t_global = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[2]
    work_dir: Path = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    suite = build_relflow_suite()
    train_tasks = [t for t in suite.values() if t.split == "train"]
    held_out = [t for t in suite.values() if t.split in ("val_id", "val_ood")]

    server = VLLMServer(
        python_bin=args.python_bin,
        base_model=args.base_model,
        port=args.port,
        log_dir=work_dir / "vllm_logs",
    )

    live_report: dict[str, Any] = {
        "benchmark": "relflow_70_compositional_stream_algebra",
        "base_model": args.base_model,
        "splits": {"train": len(train_tasks), "val_id": 15, "val_ood": 15},
        "eval_budget": args.eval_budget,
        "conditions": {},
        "cycles": [],
    }
    summary_path = work_dir / "summary_live.json"

    def _flush_summary() -> None:
        live_report["elapsed_min"] = round((time.perf_counter() - t_global) / 60.0, 2)
        summary_path.write_text(json.dumps(live_report, indent=2), encoding="utf-8")

    try:
        print("[Epoch 0] Starting vLLM (frozen base)...", flush=True)
        server.start(adapters=None, tag="vllm_epoch_0")
        client = VLLMCodeClient(base_url=server.base_url, default_model="base")

        ep0 = evaluate_condition(
            held_out,
            client,
            out_dir=work_dir / "eval_epoch_0_base",
            model_name="base",
            eval_budget=args.eval_budget,
            train_solution_hashes=set(),
        )
        live_report["conditions"]["epoch_0_base"] = ep0
        _flush_summary()
        p1_0 = ep0["pass_at_1"]["all"]["pass_rate"]
        ar_0 = ep0["ares_search"]["all"]["pass_rate"]
        print(
            f"[Gate 0] Frozen Base Held-Out (N=30): Pass@1 = {p1_0*100:.1f}% "
            f"(ID={ep0['pass_at_1']['val_id']['pass_rate']*100:.1f}%, OOD={ep0['pass_at_1']['val_ood']['pass_rate']*100:.1f}%) | "
            f"ARES Search(B={args.eval_budget}) = {ar_0*100:.1f}% "
            f"(ID={ep0['ares_search']['val_id']['pass_rate']*100:.1f}%, OOD={ep0['ares_search']['val_ood']['pass_rate']*100:.1f}%)",
            flush=True,
        )

        if args.gate0_only:
            client.close()
            server.stop()
            return

        all_wake_dirs: list[Path] = []
        train_solution_hashes: set[str] = set()
        playbook_path = work_dir / "playbook.jsonl"
        lib_path = work_dir / "learned_lib.py"
        adapters_active: dict[str, Path] = {}
        current_policy = "base"

        for cycle in range(1, args.cycles + 1):
            t_cyc = time.perf_counter()
            pb_curr = JsonlNoteIndex(playbook_path) if playbook_path.exists() else None
            lib_src_curr = lib_path.read_text(encoding="utf-8") if lib_path.exists() else ""
            lib_helpers_curr, _ = compile_learned_library(lib_src_curr)

            print(f"\n[Cycle {cycle}] Running ARES Wake over 40 train tasks (policy={current_policy})...", flush=True)
            wake_dirs_c, wake_eps = run_wake_train_pass(
                train_tasks,
                client,
                wake_dir=work_dir / f"wake_cycle_{cycle}",
                policy_model=current_policy,
                explorer_model="base" if current_policy != "base" else None,
                eval_budget=args.eval_budget,
                learned_lib_source=lib_src_curr,
                learned_helpers=lib_helpers_curr,
                playbook=pb_curr,
            )
            all_wake_dirs.extend(wake_dirs_c)
            for wep in wake_eps:
                if wep.passed and wep.best_code:
                    train_solution_hashes.add(compute_code_hash(wep.best_code))
            wake_solved_now = sum(1 for x in wake_eps if x.passed)
            print(f"[Cycle {cycle}] Wake solved {wake_solved_now}/40 train tasks.", flush=True)

            pairs_path = work_dir / f"sleep_cycle_{cycle}" / "pairs.jsonl"
            print(f"[Cycle {cycle}] Compiling Autonomous Playbook, Verified Library, Dream Rollouts & RPO Pairs...", flush=True)
            comp_report = compile_sleep_dataset(
                all_wake_dirs,
                suite,
                client,
                policy_model=current_policy,
                playbook_path=playbook_path,
                lib_path=lib_path,
                output_pairs_jsonl=pairs_path,
            )
            print(f"[Cycle {cycle}] Compilation: {comp_report.model_dump_json()}", flush=True)

            # After Cycle 1 compilation (while `base` is still warm in vLLM!), evaluate Non-Parametric Self-Improvement Only!
            if cycle == 1:
                pb_after = JsonlNoteIndex(playbook_path) if playbook_path.exists() else None
                lib_src_after = lib_path.read_text(encoding="utf-8") if lib_path.exists() else ""
                lib_helpers_after, _ = compile_learned_library(lib_src_after)
                print("[Ablation] Evaluating Non-Parametric Self-Improvement Only (Frozen Base + Autonomous Library & Playbook)...", flush=True)
                non_param = evaluate_condition(
                    held_out,
                    client,
                    out_dir=work_dir / "eval_ablation_non_parametric_only",
                    model_name="base",
                    eval_budget=args.eval_budget,
                    learned_lib_source=lib_src_after,
                    learned_helpers=lib_helpers_after,
                    playbook=pb_after,
                    train_solution_hashes=train_solution_hashes,
                )
                live_report["conditions"]["ablation_non_parametric_only"] = non_param
                _flush_summary()
                print(
                    f"[Ablation Non-Parametric] Frozen Base + Library/Playbook: "
                    f"Pass@1 = {non_param['pass_at_1']['all']['pass_rate']*100:.1f}% | "
                    f"ARES Search = {non_param['ares_search']['all']['pass_rate']*100:.1f}%",
                    flush=True,
                )

            # Cold-swap vLLM down -> Run ReST-RPO LoRA Sleep Training anchored from `base` on cumulative dataset!
            client.close()
            server.stop()

            lora_dir = work_dir / f"lora_sleep_{cycle}"
            print(f"[Cycle {cycle}] Training ReST-RPO LoRA `{lora_dir.name}` from `base` on cumulative pairs...", flush=True)
            sleep_metrics = run_sleep_subprocess(
                python_bin=args.python_bin,
                repo_root=repo_root,
                base_model=args.base_model,
                pairs_jsonl=pairs_path,
                output_dir=lora_dir,
                seed=args.seed + cycle,
            )
            print(f"[Cycle {cycle}] Sleep LoRA metrics: {json.dumps(sleep_metrics)}", flush=True)

            model_tag = f"sleep_{cycle}"
            adapters_active = {model_tag: lora_dir}
            current_policy = model_tag

            print(f"[Cycle {cycle}] Restarting vLLM with `{model_tag}`...", flush=True)
            server.start(adapters=adapters_active, tag=f"vllm_cycle_{cycle}")
            client = VLLMCodeClient(base_url=server.base_url, default_model=model_tag)

            # Evaluate (A) BARE Weight-Only Self-Improvement (ZERO library, ZERO playbook notes!)
            print(f"[Cycle {cycle}] Evaluating BARE Weight-Only `{model_tag}` (no library, no playbook)...", flush=True)
            bare_eval = evaluate_condition(
                held_out,
                client,
                out_dir=work_dir / f"eval_cycle_{cycle}_weight_only_bare",
                model_name=model_tag,
                explorer_model="base",
                eval_budget=args.eval_budget,
                learned_lib_source="",
                learned_helpers=None,
                playbook=None,
                train_solution_hashes=train_solution_hashes,
            )
            live_report["conditions"][f"cycle_{cycle}_weight_only_bare"] = bare_eval

            # Evaluate (B) FULL Self-Improved ARES (`sleep_k` weights + Autonomous Library + Playbook)
            pb_after = JsonlNoteIndex(playbook_path) if playbook_path.exists() else None
            lib_src_after = lib_path.read_text(encoding="utf-8") if lib_path.exists() else ""
            lib_helpers_after, _ = compile_learned_library(lib_src_after)
            print(f"[Cycle {cycle}] Evaluating FULL Self-Improved `{model_tag}` (Weights + Library + Playbook)...", flush=True)
            full_eval = evaluate_condition(
                held_out,
                client,
                out_dir=work_dir / f"eval_cycle_{cycle}_full_self_improved",
                model_name=model_tag,
                explorer_model="base",
                eval_budget=args.eval_budget,
                learned_lib_source=lib_src_after,
                learned_helpers=lib_helpers_after,
                playbook=pb_after,
                train_solution_hashes=train_solution_hashes,
            )
            live_report["conditions"][f"cycle_{cycle}_full_self_improved"] = full_eval

            live_report["cycles"].append(
                {
                    "cycle": cycle,
                    "wake_train_solved_this_pass": wake_solved_now,
                    "compilation": comp_report.model_dump(),
                    "sleep_training": sleep_metrics,
                    "cycle_wall_clock_s": round(time.perf_counter() - t_cyc, 2),
                }
            )
            _flush_summary()
            print(
                f"[Cycle {cycle} Results (N=30 Held-Out)]\n"
                f"  Weight-Only BARE `{model_tag}`: Pass@1 = {bare_eval['pass_at_1']['all']['pass_rate']*100:.1f}% "
                f"(ID={bare_eval['pass_at_1']['val_id']['pass_rate']*100:.1f}%, OOD={bare_eval['pass_at_1']['val_ood']['pass_rate']*100:.1f}%) | "
                f"ARES Search = {bare_eval['ares_search']['all']['pass_rate']*100:.1f}%\n"
                f"  FULL `{model_tag}` (+Lib/Notes): Pass@1 = {full_eval['pass_at_1']['all']['pass_rate']*100:.1f}% "
                f"(ID={full_eval['pass_at_1']['val_id']['pass_rate']*100:.1f}%, OOD={full_eval['pass_at_1']['val_ood']['pass_rate']*100:.1f}%) | "
                f"ARES Search = {full_eval['ares_search']['all']['pass_rate']*100:.1f}%",
                flush=True,
            )

        # Final Compute-Matched Baseline: Frozen `base` given 2x verifier budget (budget = 24)!
        print(f"\n[Ablation] Evaluating Compute-Matched Frozen `base` at 2x budget ({args.eval_budget * 2})...", flush=True)
        cm_base = evaluate_condition(
            held_out,
            client,
            out_dir=work_dir / "eval_ablation_frozen_base_2x_budget",
            model_name="base",
            eval_budget=args.eval_budget * 2,
            max_waves=3,
            max_rounds_per_wave=4,
            learned_lib_source="",
            learned_helpers=None,
            playbook=None,
            train_solution_hashes=train_solution_hashes,
        )
        live_report["conditions"]["ablation_frozen_base_2x_budget"] = cm_base
        _flush_summary()
        print(
            f"[Compute-Matched Frozen Base (B={args.eval_budget * 2})] "
            f"ARES Search = {cm_base['ares_search']['all']['pass_rate']*100:.1f}% "
            f"(ID={cm_base['ares_search']['val_id']['pass_rate']*100:.1f}%, OOD={cm_base['ares_search']['val_ood']['pass_rate']*100:.1f}%)",
            flush=True,
        )

        client.close()
        server.stop()
    finally:
        server.stop()


if __name__ == "__main__":
    main()
