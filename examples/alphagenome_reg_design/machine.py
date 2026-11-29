"""ARES v2 PDA + DAG StateMachine for constrained multi-tissue regulatory design."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel

from ares import ArtifactStore, Done, Fail, Spawn, StateMachine, Task, TaskContext, TaskSpec
from ares.ext.llm import LLMClient, LLMMessage, LLMResponse, TracedLLMClient
from examples.alphagenome_reg_design.motifs import (
    MotifSlot,
    apply_macro_action,
    count_edits,
    scan_motif_slots,
)
from examples.alphagenome_reg_design.oracle import (
    LOCUS_TASKS,
    LocusTaskSpec,
    MockBiophysicalOracle,
    SequenceOracle,
)

STRATEGIES: tuple[str, ...] = (
    "activate_target",
    "disrupt_offtarget",
    "balanced_switch",
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
MAX_BOUNDED_PROMPT_TOKENS = 1200


class ProposedMacroAction(BaseModel):
    """Flat structured macro-action schema tailored for small 1.5B-4B models."""

    action_type: Literal["complete_motif", "disrupt_motif", "revert_edit"]
    slot_id: int
    rationale: str


def _unwrap_dep(value: Any, store: ArtifactStore) -> Any:
    """Safely resolve an ArtifactStore spill handle if a dependency output was spilled."""
    if ArtifactStore.is_artifact_handle(value):
        ref_id = ArtifactStore.extract_ref_id(value)
        if ref_id is not None:
            return store.get_json(ref_id)
    return value


def _seq_hash(task_id: str, seq: str) -> str:
    return hashlib.sha256(f"{task_id}:{seq.upper()}".encode("utf-8")).hexdigest()


def _slot_overlaps_locked(slot: MotifSlot, locked_offsets: tuple[int, ...]) -> bool:
    locked = set(locked_offsets)
    return any((slot.offset + i) in locked for i in range(len(slot.target_seq)))


def _parse_proposed_action(resp: LLMResponse) -> ProposedMacroAction:
    """Resiliently parse ProposedMacroAction from structured or raw small-LLM output."""
    if isinstance(resp.parsed, ProposedMacroAction):
        return resp.parsed
    if isinstance(resp.parsed, dict):
        payload = dict(resp.parsed)
        if "action_type" not in payload and "action" in payload:
            payload["action_type"] = payload["action"]
        return ProposedMacroAction.model_validate(payload)

    cleaned = _THINK_RE.sub("", resp.text).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = _JSON_OBJ_RE.search(cleaned)
    raw = match.group(0) if match else cleaned
    data = json.loads(raw)
    if "action_type" not in data and "action" in data:
        data["action_type"] = data["action"]
    return ProposedMacroAction.model_validate(data)


def _rank_slots_for_strategy(
    slots: list[MotifSlot],
    locus: LocusTaskSpec,
    strategy: str,
) -> list[MotifSlot]:
    """Select and order top candidate slots for a branch strategy without locked overlaps."""
    unlocked = [s for s in slots if not _slot_overlaps_locked(s, locus.locked_offsets)]
    target_role = (
        "liver_activator" if locus.target_tissue.lower() == "liver" else "erythroid_activator"
    )

    def _score_slot(s: MotifSlot) -> tuple[int, int, int]:
        if strategy == "activate_target":
            if locus.target_direction == "up":
                prio = 0 if (s.role == target_role and s.hamming_dist > 0) else 2
                if s.role == "heart_activator":
                    prio = 4
            else:
                prio = 0 if (s.role == target_role and s.hamming_dist <= 1) else 2
                if s.role == "heart_activator":
                    prio = 4
        elif strategy == "disrupt_offtarget":
            if locus.target_direction == "up":
                if s.role == "brain_repressor" and s.hamming_dist <= 1:
                    prio = 0
                elif s.role == "splice_trap" and s.hamming_dist <= 1:
                    prio = 1
                elif s.role == target_role and s.hamming_dist > 0:
                    prio = 2
                else:
                    prio = 4
            else:
                if s.role == target_role and s.hamming_dist <= 1:
                    prio = 0
                elif s.role == "splice_trap" and s.hamming_dist <= 1:
                    prio = 1
                else:
                    prio = 4
        else:  # balanced_switch
            if locus.target_direction == "up":
                if s.role == target_role and s.hamming_dist > 0:
                    prio = 0
                elif s.role == "brain_repressor" and s.hamming_dist <= 1:
                    prio = 1
                elif s.role == "heart_activator":
                    prio = 5
                else:
                    prio = 3
            else:
                if s.role == target_role and s.hamming_dist <= 1:
                    prio = 0
                elif s.role == "heart_activator":
                    prio = 5
                else:
                    prio = 3
        return (prio, s.hamming_dist, s.offset)

    ranked = sorted(unlocked, key=_score_slot)
    return ranked[:8]


def _format_bounded_prompt(
    locus: LocusTaskSpec,
    strategy: str,
    round_idx: int,
    max_rounds: int,
    scorecard: dict[str, Any],
    top_slots: list[MotifSlot],
    recent_history: list[dict[str, Any]],
) -> str:
    """Build a strictly bounded (<1,200 token), gene-name-blinded prompt."""
    slot_lines = "\n".join(
        f"slot {s.slot_id}: {s.motif_name}@{s.offset} ({s.role}) dist={s.hamming_dist} "
        f"{s.current_seq}->{s.target_seq}"
        for s in top_slots[:8]
    )
    hist_lines = (
        "\n".join(
            f"- r{h['round']}: {h['action']} -> score={h['score']:.3f} ({h['note']})"
            for h in recent_history[-2:]
        )
        or "- none yet"
    )
    off_str = ", ".join(f"{k}:{v:+.2f}" for k, v in scorecard.get("offtarget_rna_log2fc", {}).items())
    return (
        f"Locus: {locus.blinded_label} | Strategy: {strategy} | Round {round_idx}/{max_rounds}\n"
        f"Goal: {locus.objective_summary}\n"
        f"Scorecard: target_rna={scorecard.get('target_rna_log2fc', 0.0):+.2f} "
        f"(pass={scorecard.get('passed_target')}), "
        f"dnase={scorecard.get('target_dnase_log2fc', 0.0):+.2f} "
        f"(pass={scorecard.get('passed_dnase')}), "
        f"offtarget=[{off_str}] (pass={scorecard.get('passed_offtarget')}), "
        f"neighbor={scorecard.get('neighbor_rna_log2fc', 0.0):+.2f} "
        f"(pass={scorecard.get('passed_neighbor')}), "
        f"splice={scorecard.get('splice_max_delta', 0.0):.3f} "
        f"(pass={scorecard.get('passed_splice')}), "
        f"edits={scorecard.get('edit_count', 0)}/{locus.edit_budget}\n"
        f"Top 8 Candidate Motif Slots:\n{slot_lines}\n"
        f"Recent Attempts (max 2):\n{hist_lines}\n"
        'Return JSON: {"action_type":"complete_motif|disrupt_motif|revert_edit","slot_id":int,"rationale":"..."}'
    )


def _mock_propose_action(
    locus: LocusTaskSpec,
    strategy: str,
    top_slots: list[MotifSlot],
    recent_history: list[dict[str, Any]],
) -> ProposedMacroAction:
    """Deterministic strategy-specific offline proposer simulating competing branches."""
    tried_slots = {
        (h.get("action_type"), h.get("slot_id"))
        for h in recent_history
    }
    target_role = (
        "liver_activator" if locus.target_tissue.lower() == "liver" else "erythroid_activator"
    )

    if locus.target_direction == "up":
        if strategy == "activate_target":
            candidates = [
                (s, "complete_motif")
                for s in top_slots
                if s.role == target_role and s.hamming_dist > 0
            ]
        elif strategy == "disrupt_offtarget":
            # Disrupt repressor first if present, then activate one liver TF (slower/different path).
            candidates = [
                (s, "disrupt_motif")
                for s in top_slots
                if s.role == "brain_repressor" and s.hamming_dist <= 1
            ] + [
                (s, "complete_motif")
                for s in top_slots
                if s.role == target_role and s.hamming_dist > 0
            ]
        else:  # balanced_switch
            # Prefer second liver activator first or repressor + activator for synergy.
            activators = [
                (s, "complete_motif")
                for s in top_slots
                if s.role == target_role and s.hamming_dist > 0
            ]
            candidates = list(reversed(activators)) if len(activators) > 1 else activators
    else:
        if strategy == "activate_target":
            # Intentional decoy/wrong direction strategy on knockdown tasks to contrast branches.
            candidates = [
                (s, "complete_motif")
                for s in top_slots
                if s.hamming_dist > 0
            ]
        else:
            candidates = [
                (s, "disrupt_motif")
                for s in top_slots
                if s.role == target_role and s.hamming_dist <= 1
            ]

    for slot, act_type in candidates:
        if (act_type, slot.slot_id) not in tried_slots:
            return ProposedMacroAction(
                action_type=act_type,  # type: ignore[arg-type]
                slot_id=slot.slot_id,
                rationale=f"{strategy}: {act_type} {slot.motif_name}@{slot.offset}",
            )

    fallback = top_slots[0]
    act = "disrupt_motif" if fallback.hamming_dist <= 1 else "complete_motif"
    return ProposedMacroAction(
        action_type=act,  # type: ignore[arg-type]
        slot_id=fallback.slot_id,
        rationale=f"{strategy}: fallback on {fallback.motif_name}@{fallback.offset}",
    )


def build_machine(
    oracle: SequenceOracle | None = None,
    llm: LLMClient | None = None,
    *,
    max_rounds: int = 5,
    branches_per_run: int = 3,
    race_mode: bool = True,
) -> StateMachine:
    """Construct the ARES v2 PDA + DAG StateMachine for constrained regulatory design.

    When ``race_mode=True``, ``plan_locus`` spawns competing branches with ``join="any"``
    so the first certified branch cancels slower branches immediately.
    """
    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1")
    if branches_per_run < 1:
        raise ValueError("branches_per_run must be >= 1")

    resolved_oracle: SequenceOracle = oracle if oracle is not None else MockBiophysicalOracle()
    machine = StateMachine()

    @machine.state("plan_locus", deterministic=True)
    def plan_locus(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn | Fail:
        _ = deps
        task_id = str(task.input.get("task", "apoa1_liver_switch"))
        if task_id not in LOCUS_TASKS:
            return Fail(error=f"Unknown locus task {task_id!r}; expected {sorted(LOCUS_TASKS)}")
        locus = LOCUS_TASKS[task_id]
        eff_max_rounds = int(task.input.get("max_rounds", max_rounds))
        eff_branches = int(task.input.get("branches_per_run", branches_per_run))
        eff_race = bool(task.input.get("race_mode", race_mode))

        baseline_card = resolved_oracle.evaluate(locus, locus.base_window_seq)
        baseline_ref = ctx.store.put_json(
            baseline_card.model_dump(mode="json"),
            name=f"baseline_{task_id}.json",
        )
        slots = scan_motif_slots(locus.base_window_seq, max_hamming=3)
        slots_ref = ctx.store.put_json(
            [s.model_dump(mode="json") for s in slots],
            name=f"slots_{task_id}.json",
        )

        baseline_summary = baseline_card.model_dump(mode="json")
        branch_specs = [
            TaskSpec(
                state="propose_edits",
                input={
                    "task": task_id,
                    "branch_id": f"branch_{idx}",
                    "strategy": STRATEGIES[idx % len(STRATEGIES)],
                    "round_idx": 1,
                    "max_rounds": eff_max_rounds,
                    "race_mode": eff_race,
                    "current_seq": locus.base_window_seq.upper(),
                    "slots_ref_id": slots_ref.ref_id,
                    "last_scorecard": baseline_summary,
                    "best_seq": locus.base_window_seq.upper(),
                    "best_scorecard": baseline_summary,
                    "recent_history": [],
                    "peak_prompt_tokens": 0,
                    "parse_fallbacks": 0,
                },
            )
            for idx in range(eff_branches)
        ]

        return Spawn(
            tasks=branch_specs,
            then=TaskSpec(
                state="finalize",
                input={
                    "task": task_id,
                    "baseline_ref_id": baseline_ref.ref_id,
                    "slots_ref_id": slots_ref.ref_id,
                },
            ),
            join="any" if eff_race else "all",
        )

    @machine.state("propose_edits")
    def propose_edits(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Spawn | Fail:
        _ = deps
        task_id = str(task.input["task"])
        locus = LOCUS_TASKS[task_id]
        branch_id = str(task.input["branch_id"])
        strategy = str(task.input["strategy"])
        round_idx = int(task.input["round_idx"])
        eff_max_rounds = int(task.input.get("max_rounds", max_rounds))
        eff_race = bool(task.input.get("race_mode", race_mode))
        current_seq = str(task.input["current_seq"]).upper()
        last_scorecard = _unwrap_dep(task.input["last_scorecard"], ctx.store)
        best_seq = str(task.input.get("best_seq", current_seq)).upper()
        best_scorecard = _unwrap_dep(task.input.get("best_scorecard", last_scorecard), ctx.store)
        recent_history: list[dict[str, Any]] = list(task.input.get("recent_history", []))[-2:]
        prev_peak_tokens = int(task.input.get("peak_prompt_tokens", 0))
        parse_fallbacks = int(task.input.get("parse_fallbacks", 0))

        # Re-scan current sequence so Hamming distances and slot IDs stay accurate across rounds.
        live_slots = scan_motif_slots(current_seq, max_hamming=3)
        live_slots_ref = ctx.store.put_json(
            [s.model_dump(mode="json") for s in live_slots],
            name=f"slots_{branch_id}_r{round_idx}.json",
        )
        top_slots = _rank_slots_for_strategy(live_slots, locus, strategy)

        system_prompt = (
            "You are a regulatory genomics designer. Propose ONE motif macro-action "
            "using only the provided slot_id numbers. Never violate locked offsets or edit budget."
        )
        user_prompt = _format_bounded_prompt(
            locus,
            strategy,
            round_idx,
            eff_max_rounds,
            last_scorecard,
            top_slots,
            recent_history,
        )
        est_prompt_tokens = max(1, (len(system_prompt) + len(user_prompt)) // 4)

        if llm is None:
            proposed = _mock_propose_action(locus, strategy, top_slots, recent_history)
            completion_tokens = max(1, len(proposed.model_dump_json()) // 4)
            prompt_tokens = est_prompt_tokens
            ctx.record_usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                llm_calls=1,
            )
            action_note = proposed.rationale
        else:
            traced_llm = TracedLLMClient(llm, ctx)
            resp = traced_llm.complete(
                [LLMMessage(role="user", content=user_prompt)],
                system=system_prompt,
                response_model=ProposedMacroAction,
                temperature=0.1 if strategy == "activate_target" else 0.2,
                max_tokens=1024,
            )
            prompt_tokens = resp.usage.prompt_tokens or est_prompt_tokens
            try:
                proposed = _parse_proposed_action(resp)
                action_note = proposed.rationale
            except Exception as exc:
                # Safe fallback to top ranked slot if small local model returns unparseable text.
                parse_fallbacks += 1
                proposed = _mock_propose_action(locus, strategy, top_slots, recent_history)
                action_note = f"parse_fallback({type(exc).__name__}): {proposed.rationale}"

        peak_prompt_tokens = max(prev_peak_tokens, prompt_tokens)

        action_error: str | None = None
        try:
            action_res = apply_macro_action(
                current_seq,
                locus.base_window_seq,
                proposed,
                locus.edit_budget,
                locked_offsets=locus.locked_offsets,
                slots=live_slots,
            )
            candidate_seq = action_res.seq
            action_desc = action_res.description
        except ValueError as exc:
            candidate_seq = current_seq
            action_error = str(exc)
            action_desc = f"REJECTED({proposed.action_type} slot={proposed.slot_id}): {exc}"

        cand_hash = _seq_hash(task_id, candidate_seq)
        return Spawn(
            tasks=[
                TaskSpec(
                    state="eval_candidate",
                    input={
                        "task": task_id,
                        "candidate_seq": candidate_seq,
                        "action_desc": action_desc,
                    },
                    dedup_key=f"seq:{task_id}:{cand_hash[:16]}",
                )
            ],
            then=TaskSpec(
                state="decide_next",
                input={
                    "task": task_id,
                    "branch_id": branch_id,
                    "strategy": strategy,
                    "round_idx": round_idx,
                    "max_rounds": eff_max_rounds,
                    "race_mode": eff_race,
                    "candidate_seq": candidate_seq,
                    "prev_seq": current_seq,
                    "best_seq": best_seq,
                    "best_scorecard": best_scorecard,
                    "slots_ref_id": live_slots_ref.ref_id,
                    "recent_history": recent_history,
                    "action_type": proposed.action_type,
                    "slot_id": proposed.slot_id,
                    "action_desc": action_desc,
                    "action_note": action_note,
                    "action_error": action_error,
                    "prompt_tokens": prompt_tokens,
                    "peak_prompt_tokens": peak_prompt_tokens,
                    "parse_fallbacks": parse_fallbacks,
                },
            ),
        )

    @machine.state("eval_candidate", deterministic=True)
    def eval_candidate(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        _ = deps
        task_id = str(task.input["task"])
        locus = LOCUS_TASKS[task_id]
        candidate_seq = str(task.input["candidate_seq"]).upper()

        scorecard = resolved_oracle.evaluate(locus, candidate_seq)
        scorecard_ref = ctx.store.put_json(
            scorecard.model_dump(mode="json"),
            name=f"scorecard_{task_id}_{scorecard.seq_sha256[:12]}.json",
        )
        return Done(
            output={
                "task_id": scorecard.task_id,
                "seq_sha256": scorecard.seq_sha256,
                "edit_count": scorecard.edit_count,
                "target_rna_log2fc": scorecard.target_rna_log2fc,
                "target_dnase_log2fc": scorecard.target_dnase_log2fc,
                "offtarget_rna_log2fc": scorecard.offtarget_rna_log2fc,
                "neighbor_rna_log2fc": scorecard.neighbor_rna_log2fc,
                "splice_max_delta": scorecard.splice_max_delta,
                "passed_target": scorecard.passed_target,
                "passed_offtarget": scorecard.passed_offtarget,
                "passed_neighbor": scorecard.passed_neighbor,
                "passed_splice": scorecard.passed_splice,
                "passed_dnase": scorecard.passed_dnase,
                "all_passed": scorecard.all_passed,
                "composite_score": scorecard.composite_score,
                "diagnostics": scorecard.diagnostics[:4],
                "oracle_source": scorecard.oracle_source,
                "cached": scorecard.cached,
                "scorecard_ref_id": scorecard_ref.ref_id,
            }
        )

    @machine.state("decide_next", deterministic=True)
    def decide_next(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done | Spawn | Fail:
        task_id = str(task.input["task"])
        branch_id = str(task.input["branch_id"])
        strategy = str(task.input["strategy"])
        round_idx = int(task.input["round_idx"])
        eff_max_rounds = int(task.input["max_rounds"])
        eff_race = bool(task.input["race_mode"])
        candidate_seq = str(task.input["candidate_seq"]).upper()
        prev_seq = str(task.input["prev_seq"]).upper()
        best_seq = str(task.input["best_seq"]).upper()
        best_scorecard = _unwrap_dep(task.input["best_scorecard"], ctx.store)
        slots_ref_id = str(task.input["slots_ref_id"])
        recent_history: list[dict[str, Any]] = list(task.input.get("recent_history", []))
        peak_prompt_tokens = int(task.input.get("peak_prompt_tokens", 0))
        parse_fallbacks = int(task.input.get("parse_fallbacks", 0))
        action_error = task.input.get("action_error")

        eval_out = _unwrap_dep(next(iter(deps.values())), ctx.store)
        score = float(eval_out.get("composite_score", -1e6))
        best_score = float(best_scorecard.get("composite_score", -1e6))

        if bool(eval_out.get("all_passed")) or score >= best_score:
            next_seq = candidate_seq
            next_scorecard = eval_out
            if score >= best_score or bool(eval_out.get("all_passed")):
                best_seq = candidate_seq
                best_scorecard = eval_out
        else:
            next_seq = prev_seq
            next_scorecard = best_scorecard

        note = str(action_error or ("; ".join(eval_out.get("diagnostics", [])[:2]) or "PASS"))
        recent_history.append(
            {
                "round": round_idx,
                "action": str(task.input.get("action_desc", "")),
                "action_type": task.input.get("action_type"),
                "slot_id": task.input.get("slot_id"),
                "score": score,
                "note": note,
            }
        )
        bounded_history = recent_history[-2:]

        if bool(eval_out.get("all_passed")):
            return Done(
                output={
                    "certified": True,
                    "status": "certified",
                    "branch_id": branch_id,
                    "strategy": strategy,
                    "round_idx": round_idx,
                    "rounds_used": round_idx,
                    "best_seq": candidate_seq,
                    "best_scorecard": eval_out,
                    "scorecard_ref_id": eval_out.get("scorecard_ref_id"),
                    "peak_prompt_tokens": peak_prompt_tokens,
                    "parse_fallbacks": parse_fallbacks,
                }
            )

        if round_idx < eff_max_rounds:
            return Spawn(
                tasks=[],
                then=TaskSpec(
                    state="propose_edits",
                    input={
                        "task": task_id,
                        "branch_id": branch_id,
                        "strategy": strategy,
                        "round_idx": round_idx + 1,
                        "max_rounds": eff_max_rounds,
                        "race_mode": eff_race,
                        "current_seq": next_seq,
                        "slots_ref_id": slots_ref_id,
                        "last_scorecard": next_scorecard,
                        "best_seq": best_seq,
                        "best_scorecard": best_scorecard,
                        "recent_history": bounded_history,
                        "peak_prompt_tokens": peak_prompt_tokens,
                        "parse_fallbacks": parse_fallbacks,
                    },
                ),
            )

        if eff_race:
            return Fail(
                error=f"{branch_id} ({strategy}) exhausted {eff_max_rounds} rounds without passing"
            )

        return Done(
            output={
                "certified": False,
                "status": "unverified",
                "branch_id": branch_id,
                "strategy": strategy,
                "round_idx": round_idx,
                "rounds_used": round_idx,
                "best_seq": best_seq,
                "best_scorecard": best_scorecard,
                "scorecard_ref_id": best_scorecard.get("scorecard_ref_id"),
                "peak_prompt_tokens": peak_prompt_tokens,
                "parse_fallbacks": parse_fallbacks,
            }
        )

    @machine.state("finalize", deterministic=True)
    def finalize(task: Task, deps: dict[str, Any], ctx: TaskContext) -> Done:
        task_id = str(task.input["task"])
        locus = LOCUS_TASKS[task_id]
        baseline_ref_id = str(task.input["baseline_ref_id"])
        slots_ref_id = str(task.input["slots_ref_id"])

        branch_results = [_unwrap_dep(v, ctx.store) for v in deps.values()]
        branch_results.sort(key=lambda b: str(b.get("branch_id", "")))

        certified_branches = [b for b in branch_results if b.get("certified") is True]
        peak_prompt_tokens = max(
            (int(b.get("peak_prompt_tokens", 0)) for b in branch_results),
            default=0,
        )
        total_parse_fallbacks = sum(int(b.get("parse_fallbacks", 0)) for b in branch_results)

        if certified_branches:
            winner = min(
                certified_branches,
                key=lambda b: (
                    int(b.get("round_idx", 10**9)),
                    -float(b.get("best_scorecard", {}).get("composite_score", -1e6)),
                    str(b.get("branch_id", "")),
                ),
            )
            status = "certified"
            certified = True
        else:
            winner = max(
                branch_results,
                key=lambda b: float(b.get("best_scorecard", {}).get("composite_score", -1e6)),
            )
            status = "unverified"
            certified = False

        unique_evals = getattr(resolved_oracle, "unique_evals", None)
        cache_hits = getattr(resolved_oracle, "cache_hits", 0)
        eval_count = int(unique_evals) if unique_evals is not None else len(branch_results)

        best_seq = str(winner.get("best_seq", locus.base_window_seq))
        receipt_payload = {
            "task": task_id,
            "blinded_label": locus.blinded_label,
            "real_gene_name": locus.real_gene_name,
            "status": status,
            "certified": certified,
            "selected_branch": winner.get("branch_id"),
            "strategy": winner.get("strategy"),
            "rounds_used": winner.get("rounds_used"),
            "edit_count": count_edits(best_seq, locus.base_window_seq),
            "eval_count": eval_count,
            "cache_hits": cache_hits,
            "peak_prompt_tokens": peak_prompt_tokens,
            "parse_fallbacks": total_parse_fallbacks,
            "baseline_ref_id": baseline_ref_id,
            "slots_ref_id": slots_ref_id,
            "scorecard_ref_id": winner.get("scorecard_ref_id"),
            "best_scorecard": winner.get("best_scorecard"),
            "best_seq": best_seq,
            "branches": branch_results,
        }
        receipt_ref = ctx.store.put_json(
            receipt_payload,
            name=f"reg_design_receipt_{task_id}.json",
        )

        return Done(
            output={
                "status": status,
                "certified": certified,
                "task": task_id,
                "blinded_label": locus.blinded_label,
                "selected_branch": winner.get("branch_id"),
                "strategy": winner.get("strategy"),
                "rounds_used": winner.get("rounds_used"),
                "best_scorecard": winner.get("best_scorecard"),
                "scorecard_ref_id": winner.get("scorecard_ref_id"),
                "receipt_ref": receipt_ref.ref_id,
                "eval_count": eval_count,
                "cache_hits": cache_hits,
                "peak_prompt_tokens": peak_prompt_tokens,
                "parse_fallbacks": total_parse_fallbacks,
                "best_seq": best_seq,
                "branches": branch_results,
            }
        )

    return machine
