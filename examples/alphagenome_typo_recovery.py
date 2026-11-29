"""Minimal public ARES example: Dynamic PDA recovery of an abstract rsID typo (PMC13213313)."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
import json
from pathlib import Path
import re
from typing import Any

from pydantic import BaseModel

from ares import Done, Event, Spawn, StateMachine, Task, TaskContext, TaskSpec, Transition
from ares.ext.llm import LLMClient, LLMMessage, OpenAICompatClient, TracedLLMClient

PMC13213313_PAPER: dict[str, Any] = {
    "pmcid": "PMC13213313",
    "gene": "SORT1",
    "locus_bp": 109_274_968,
    "abstract": (
        "Colocalization identified shared signals at the PSRC1-CELSR2-SORT1 locus "
        "in liver hepatocytes, citing lead variants rs12740347 and rs646776."
    ),
    "body": (
        "Results: S-VLDL-C colocalized with rs12740374 (Fig. 3A) and rs646776 (6x in text). "
        "In liver, rs12740374 drives PSRC1/SORT1 expression; UKB confirmed rs12740374 (5x total): "
        "rs12740374, rs12740374, rs12740374; rs646776, rs646776, rs646776, rs646776, rs646776."
    ),
}

# Measured live AlphaGenome 1MB scores (offline snapshot; rs12740347 is a digit swap 20.6 Mb away).
VARIANT_DATA: dict[str, dict[str, Any]] = {
    "rs12740347": {"variant_id": "chr1:88632341:T>C", "pos": 88_632_341, "rna": 0.0069, "dnase": 0.0248, "top_gene": "Y_RNA"},
    "rs12740374": {"variant_id": "chr1:109274968:G>T", "pos": 109_274_968, "rna": 0.7223, "dnase": 0.7896, "top_gene": "PSRC1"},
    "rs646776": {"variant_id": "chr1:109275908:T>C", "pos": 109_275_908, "rna": 0.0200, "dnase": 0.0300, "top_gene": "SORT1"},
}


class _RecoveryPick(BaseModel):
    recovered_rsid: str
    rationale: str


def _pick_body_rsid(rsid: str, dist_bp: int, counts: dict[str, int], llm: LLMClient | None, ctx: TaskContext) -> tuple[str, str]:
    cands = [k for k in counts if k != rsid]
    if llm is not None:
        msg = f"Abstract rsID {rsid} mapped {dist_bp:,} bp away with flat signal. Body counts: {json.dumps(counts)}"
        resp = TracedLLMClient(llm, ctx).complete(
            [LLMMessage(role="user", content=msg)],
            system="Pick the body rsID correcting the abstract typo (likely digit swap). Return JSON.",
            response_model=_RecoveryPick,
            temperature=0.0,
            max_tokens=256,
        )
        pick = resp.parsed or _RecoveryPick.model_validate_json(resp.text)
        return pick.recovered_rsid.lower(), pick.rationale

    def _rank(cand: str) -> tuple[int, int]:
        diff = sum(a != b for a, b in zip(rsid, cand)) if len(rsid) == len(cand) else 99
        return (diff, -counts[cand])

    best = min(cands, key=_rank)
    return best, f"Nearest body candidate ({counts[best]}x in body) correcting abstract digit swap {rsid} -> {best}."


def build_machine(llm: LLMClient | None = None, scorer: Callable[[str], dict[str, Any]] | None = None) -> StateMachine:
    """Build a 4-state dynamic PDA that spawns a recovery branch only on locus anomalies."""
    score_fn = scorer or (lambda rs: dict(VARIANT_DATA[rs]))
    machine = StateMachine()

    @machine.state("extract")
    def extract(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Transition:
        _ = deps
        match = re.search(r"\brs\d+\b", str(task.input["abstract"]), re.IGNORECASE)
        rsid = match.group(0).lower() if match else "unverified"
        body_ref = ctx.store.put_text(str(task.input["body"]), name="paper_body.txt")
        return Spawn(
            tasks=[TaskSpec(state="score_variant", input={"rsid": rsid}, dedup_key=f"ag:{rsid}")],
            then=TaskSpec(
                state="inspect_or_recover",
                input={"rsid": rsid, "gene": task.input["gene"], "locus_bp": task.input["locus_bp"], "body_ref": body_ref.ref_id},
            ),
        )

    @machine.state("score_variant", deterministic=True)
    def score_variant(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        _ = deps, ctx
        return Done(output=score_fn(str(task.input["rsid"])))

    @machine.state("inspect_or_recover")
    def inspect_or_recover(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Transition:
        sc = next(iter(deps.values()))
        rsid, locus_bp = str(task.input["rsid"]), int(task.input["locus_bp"])
        dist_bp = abs(int(sc["pos"]) - locus_bp)
        if dist_bp <= 1_000_000 or abs(sc["rna"]) >= 0.05 or abs(sc["dnase"]) >= 0.10:
            return Done(output={"verdict": "verified", "rsid": rsid, "distance_bp": dist_bp, "scorecard": sc})

        body = ctx.store.get_text(str(task.input["body_ref"]))
        counts = dict(Counter(m.lower() for m in re.findall(r"\brs\d+\b", body, re.IGNORECASE)))
        recovered, rationale = _pick_body_rsid(rsid, dist_bp, counts, llm, ctx)
        return Spawn(
            tasks=[TaskSpec(state="score_variant", input={"rsid": recovered}, dedup_key=f"ag:{recovered}")],
            then=TaskSpec(
                state="certify",
                input={"initial_rsid": rsid, "initial_scorecard": sc, "initial_distance_bp": dist_bp, "recovered_rsid": recovered, "locus_bp": locus_bp, "rationale": rationale},
            ),
        )

    @machine.state("certify", deterministic=True)
    def certify(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        _ = ctx
        rec_sc = next(iter(deps.values()))
        rec_dist = abs(int(rec_sc["pos"]) - int(task.input["locus_bp"]))
        verdict = "abstract_typo_recovered" if rec_dist <= 1_000_000 and abs(rec_sc["rna"]) >= 0.05 else "unverified"
        return Done(
            output={
                "verdict": verdict,
                "initial_rsid": task.input["initial_rsid"],
                "recovered_rsid": task.input["recovered_rsid"],
                "initial_distance_bp": task.input["initial_distance_bp"],
                "recovered_distance_bp": rec_dist,
                "initial_scorecard": task.input["initial_scorecard"],
                "recovered_scorecard": rec_sc,
                "rationale": task.input["rationale"],
            }
        )

    return machine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Minimal ARES dynamic PDA typo recovery demo")
    parser.add_argument("--base-url", default=None, help="Optional OpenAI-compatible URL (e.g. http://localhost:11434/v1)")
    parser.add_argument("--model", default="qwen3.5:4b", help="Model name when --base-url is supplied")
    parser.add_argument("--run-dir", default="/tmp/ares_minimal_typo_recovery", help="ARES run directory")
    args = parser.parse_args(argv)

    llm = OpenAICompatClient(base_url=args.base_url, model=args.model, reasoning_effort="none") if args.base_url else None

    def _trace(ev: Event) -> None:
        if ev.event_type in {"task_enqueued", "task_spawned", "task_done"}:
            print(f"[{ev.event_type:<13}] {ev.task_id:<8} {json.dumps(ev.payload)}")

    res = build_machine(llm=llm).run(TaskSpec(state="extract", input=PMC13213313_PAPER), run_dir=Path(args.run_dir), on_event=_trace)
    print("\nResult:\n" + json.dumps(res.output, indent=2))
    return 0 if res.status == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
