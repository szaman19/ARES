"""Deterministic and rolling-context LLM baselines sharing SequenceOracle and eval_budget."""

from __future__ import annotations

import json
import random
import re
import time
from typing import Any, Literal

from pydantic import BaseModel

from ares.ext.llm import ContextLengthExceededError, LLMClient, LLMMessage
from examples.alphagenome_reg_design.motifs import (
    DNA_ALPHABET,
    MotifSlot,
    apply_macro_action,
    count_edits,
    scan_motif_slots,
)
from examples.alphagenome_reg_design.oracle import (
    DiskCacheOracle,
    EvalScorecard,
    LocusTaskSpec,
    SequenceOracle,
)

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class _RollingMacroAction(BaseModel):
    """Flat structured macro-action schema matching ARES ProposedMacroAction."""

    action_type: Literal["complete_motif", "disrupt_motif", "revert_edit"]
    slot_id: int
    rationale: str


class BaselineResult(BaseModel):
    """Unified benchmark output for baseline methods and ARES comparison."""

    method: str
    task_id: str
    passed: bool
    best_scorecard: EvalScorecard | None = None
    best_seq: str
    evals_used: int
    cache_hits: int = 0
    peak_prompt_tokens: int = 0
    total_tokens: int = 0
    wall_clock_ms: float = 0.0
    notes: str = ""


class _BudgetCounterOracle:
    """Internal fallback wrapper when caller passes a raw SequenceOracle without DiskCacheOracle."""

    def __init__(self, inner: SequenceOracle, eval_budget: int) -> None:
        self._inner = inner
        self._budget = eval_budget
        self._cache: dict[str, EvalScorecard] = {}
        self.unique_evals = 0
        self.cache_hits = 0

    @property
    def budget_exhausted(self) -> bool:
        return self.unique_evals >= self._budget

    def evaluate(self, locus: LocusTaskSpec, candidate_window_seq: str) -> EvalScorecard:
        key = f"{locus.task_id}:{candidate_window_seq.upper()}"
        if key in self._cache:
            self.cache_hits += 1
            return self._cache[key].model_copy(update={"cached": True})
        if self.unique_evals >= self._budget:
            return EvalScorecard(
                task_id=locus.task_id,
                seq_sha256="budget_exhausted",
                edit_count=count_edits(candidate_window_seq, locus.base_window_seq),
                target_rna_log2fc=0.0,
                target_dnase_log2fc=0.0,
                offtarget_rna_log2fc={t: 0.0 for t in locus.offtarget_tissues},
                neighbor_rna_log2fc=0.0,
                splice_max_delta=0.0,
                passed_target=False,
                passed_offtarget=False,
                passed_neighbor=False,
                passed_splice=False,
                passed_dnase=False,
                all_passed=False,
                composite_score=-1_000_000.0,
                diagnostics=["eval_budget_exceeded"],
                oracle_source="budget_exhausted",
                cached=False,
            )
        self.unique_evals += 1
        card = self._inner.evaluate(locus, candidate_window_seq)
        self._cache[key] = card
        return card


def _wrap_oracle(oracle: SequenceOracle, eval_budget: int) -> tuple[Any, bool]:
    if isinstance(oracle, DiskCacheOracle):
        return oracle, False
    return _BudgetCounterOracle(oracle, eval_budget), True


def _eval_stats(wrapped: Any) -> tuple[int, int, bool]:
    unique_evals = int(getattr(wrapped, "unique_evals", 0))
    cache_hits = int(getattr(wrapped, "cache_hits", 0))
    exhausted = bool(getattr(wrapped, "budget_exhausted", False))
    return unique_evals, cache_hits, exhausted


def _mutable_offsets(locus: LocusTaskSpec) -> list[int]:
    locked = set(locus.locked_offsets)
    return [i for i in range(locus.window_length) if i not in locked]


def run_greedy_hill_climber(
    oracle: SequenceOracle,
    locus: LocusTaskSpec,
    eval_budget: int,
    seed: int = 0,
) -> BaselineResult:
    """Single-nucleotide greedy hill climber (gets trapped on epistatic multi-bp plateaus)."""
    t0 = time.perf_counter()
    wrapped, _ = _wrap_oracle(oracle, eval_budget)
    rng = random.Random(seed)
    base_seq = locus.base_window_seq.upper()
    cur_seq = base_seq
    best_card = wrapped.evaluate(locus, cur_seq)
    best_seq = cur_seq
    mutable = _mutable_offsets(locus)

    while not best_card.all_passed:
        _, _, exhausted = _eval_stats(wrapped)
        if exhausted:
            break
        candidates: list[str] = []
        offsets = list(mutable)
        rng.shuffle(offsets)
        for off in offsets:
            cur_base = cur_seq[off]
            alts = [b for b in DNA_ALPHABET if b != cur_base]
            rng.shuffle(alts)
            for alt in alts:
                cand = cur_seq[:off] + alt + cur_seq[off + 1 :]
                if count_edits(cand, base_seq) <= locus.edit_budget:
                    candidates.append(cand)

        improved = False
        for cand in candidates:
            _, _, exhausted = _eval_stats(wrapped)
            if exhausted:
                break
            card = wrapped.evaluate(locus, cand)
            if "eval_budget_exceeded" in card.diagnostics:
                break
            if card.composite_score > best_card.composite_score:
                best_card = card
                best_seq = cand
                cur_seq = cand
                improved = True
                if best_card.all_passed:
                    break
        if not improved:
            break

    evals_used, cache_hits, _ = _eval_stats(wrapped)
    return BaselineResult(
        method="greedy_1bp",
        task_id=locus.task_id,
        passed=best_card.all_passed,
        best_scorecard=best_card,
        best_seq=best_seq,
        evals_used=evals_used,
        cache_hits=cache_hits,
        wall_clock_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        notes="1-bp greedy hill climber",
    )


def _random_1bp_neighbor(
    seq: str,
    base_seq: str,
    mutable: list[int],
    edit_budget: int,
    rng: random.Random,
) -> str:
    chars = list(seq)
    for _ in range(8):
        off = rng.choice(mutable)
        if count_edits("".join(chars), base_seq) >= edit_budget and chars[off] == base_seq[off]:
            # Revert an edited site back toward base_seq first.
            edited = [i for i in mutable if chars[i] != base_seq[i]]
            if edited:
                rev = rng.choice(edited)
                chars[rev] = base_seq[rev]
                return "".join(chars)
        alts = [b for b in DNA_ALPHABET if b != chars[off]]
        chars[off] = rng.choice(alts)
        cand = "".join(chars)
        if count_edits(cand, base_seq) <= edit_budget:
            return cand
        chars[off] = seq[off]
    return seq


def _crossover(
    parent_a: str,
    parent_b: str,
    base_seq: str,
    edit_budget: int,
    rng: random.Random,
) -> str:
    cut = rng.randint(1, len(base_seq) - 1)
    child = list(parent_a[:cut] + parent_b[cut:])
    # Repair edit budget if crossover exceeded limit.
    edited = [i for i, (c, b) in enumerate(zip(child, base_seq, strict=True)) if c != b]
    rng.shuffle(edited)
    while len(edited) > edit_budget:
        idx = edited.pop()
        child[idx] = base_seq[idx]
    return "".join(child)


def run_evolutionary_ga(
    oracle: SequenceOracle,
    locus: LocusTaskSpec,
    eval_budget: int,
    seed: int = 0,
) -> BaselineResult:
    """Population genetic algorithm with 1-bp point mutations and crossover."""
    t0 = time.perf_counter()
    wrapped, _ = _wrap_oracle(oracle, eval_budget)
    rng = random.Random(seed)
    base_seq = locus.base_window_seq.upper()
    mutable = _mutable_offsets(locus)

    base_card = wrapped.evaluate(locus, base_seq)
    best_card = base_card
    best_seq = base_seq
    population: list[tuple[str, EvalScorecard]] = [(base_seq, base_card)]

    pop_size = 6
    for _ in range(pop_size - 1):
        _, _, exhausted = _eval_stats(wrapped)
        if exhausted or best_card.all_passed:
            break
        seq = base_seq
        for _ in range(rng.randint(1, min(3, locus.edit_budget))):
            seq = _random_1bp_neighbor(seq, base_seq, mutable, locus.edit_budget, rng)
        card = wrapped.evaluate(locus, seq)
        if "eval_budget_exceeded" in card.diagnostics:
            break
        population.append((seq, card))
        if card.composite_score > best_card.composite_score:
            best_card = card
            best_seq = seq

    while not best_card.all_passed:
        _, _, exhausted = _eval_stats(wrapped)
        if exhausted:
            break
        population.sort(key=lambda item: item[1].composite_score, reverse=True)
        elites = population[:2]
        next_pop = list(elites)
        while len(next_pop) < pop_size:
            _, _, exhausted = _eval_stats(wrapped)
            if exhausted or best_card.all_passed:
                break
            p1 = rng.choice(elites)[0]
            p2 = rng.choice(population[: max(2, len(population) // 2)])[0]
            child = _crossover(p1, p2, base_seq, locus.edit_budget, rng)
            child = _random_1bp_neighbor(child, base_seq, mutable, locus.edit_budget, rng)
            card = wrapped.evaluate(locus, child)
            if "eval_budget_exceeded" in card.diagnostics:
                break
            next_pop.append((child, card))
            if card.composite_score > best_card.composite_score:
                best_card = card
                best_seq = child
        if len(next_pop) <= len(elites):
            break
        population = next_pop

    evals_used, cache_hits, _ = _eval_stats(wrapped)
    return BaselineResult(
        method="evolutionary_ga",
        task_id=locus.task_id,
        passed=best_card.all_passed,
        best_scorecard=best_card,
        best_seq=best_seq,
        evals_used=evals_used,
        cache_hits=cache_hits,
        wall_clock_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        notes="1-bp mutation + crossover GA",
    )


def _slot_overlaps_locked(slot: MotifSlot, locked_offsets: tuple[int, ...]) -> bool:
    locked = set(locked_offsets)
    return any((slot.offset + i) in locked for i in range(len(slot.target_seq)))


def run_motif_beam_search(
    oracle: SequenceOracle,
    locus: LocusTaskSpec,
    eval_budget: int,
    seed: int = 0,
    beam_width: int = 3,
) -> BaselineResult:
    """Deterministic beam search over regulatory motif macro-actions."""
    _ = seed
    t0 = time.perf_counter()
    wrapped, _ = _wrap_oracle(oracle, eval_budget)
    base_seq = locus.base_window_seq.upper()
    base_card = wrapped.evaluate(locus, base_seq)
    best_card = base_card
    best_seq = base_seq

    beam: list[tuple[str, EvalScorecard]] = [(base_seq, base_card)]
    seen_seqs: set[str] = {base_seq}

    while beam and not best_card.all_passed:
        _, _, exhausted = _eval_stats(wrapped)
        if exhausted:
            break
        expansions: list[tuple[str, EvalScorecard]] = []
        for seq, _ in beam:
            slots = [
                s
                for s in scan_motif_slots(seq, max_hamming=2)
                if not _slot_overlaps_locked(s, locus.locked_offsets)
            ]
            if not slots:
                slots = [
                    s
                    for s in scan_motif_slots(seq, max_hamming=3)
                    if not _slot_overlaps_locked(s, locus.locked_offsets)
                ]
            target_role = (
                "liver_activator"
                if locus.target_tissue.lower() == "liver"
                else "erythroid_activator"
            )
            candidate_slots = [
                s for s in slots if not (s.role == "splice_trap" and s.hamming_dist > 0)
            ]

            def _beam_prio(s: MotifSlot) -> tuple[int, int, int]:
                if locus.target_direction == "up":
                    if s.role == target_role and s.hamming_dist > 0:
                        p = 0
                    elif s.role == "brain_repressor" and s.hamming_dist <= 1:
                        p = 1
                    else:
                        p = 3
                else:
                    if s.role == target_role and s.hamming_dist <= 1:
                        p = 0
                    else:
                        p = 3
                return (p, s.hamming_dist, s.offset)

            candidate_slots.sort(key=_beam_prio)
            # Limit branching factor per beam element to top candidate macro-actions.
            for slot in candidate_slots[:6]:
                action_type = "disrupt_motif" if slot.hamming_dist <= 1 else "complete_motif"
                try:
                    res = apply_macro_action(
                        seq,
                        base_seq,
                        {"action_type": action_type, "slot_id": slot.slot_id},
                        locus.edit_budget,
                        locked_offsets=locus.locked_offsets,
                        slots=slots,
                    )
                except ValueError:
                    continue
                if res.seq in seen_seqs:
                    continue
                seen_seqs.add(res.seq)
                _, _, exhausted = _eval_stats(wrapped)
                if exhausted:
                    break
                card = wrapped.evaluate(locus, res.seq)
                if "eval_budget_exceeded" in card.diagnostics:
                    break
                expansions.append((res.seq, card))
                if card.composite_score > best_card.composite_score:
                    best_card = card
                    best_seq = res.seq
                if best_card.all_passed:
                    break
            if best_card.all_passed:
                break
        if not expansions:
            break
        expansions.sort(key=lambda item: item[1].composite_score, reverse=True)
        beam = expansions[:beam_width]

    evals_used, cache_hits, _ = _eval_stats(wrapped)
    return BaselineResult(
        method="motif_beam",
        task_id=locus.task_id,
        passed=best_card.all_passed,
        best_scorecard=best_card,
        best_seq=best_seq,
        evals_used=evals_used,
        cache_hits=cache_hits,
        wall_clock_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        notes=f"Motif macro-action beam search (width={beam_width})",
    )


def _format_slots_block(slots: list[MotifSlot], limit: int = 10) -> str:
    lines = []
    for s in slots[:limit]:
        lines.append(
            f"  [{s.slot_id}] {s.motif_name}@{s.offset} ({s.role}) "
            f"cur={s.current_seq} -> {s.target_seq} (dist={s.hamming_dist})"
        )
    return "\n".join(lines)


def _parse_action_json(text: str) -> dict[str, Any]:
    cleaned = _THINK_RE.sub("", text).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = _JSON_OBJ_RE.search(cleaned)
    raw = match.group(0) if match else cleaned
    data = json.loads(raw)
    if "action_type" not in data and "action" in data:
        data["action_type"] = data["action"]
    return {
        "action_type": str(data["action_type"]),
        "slot_id": int(data["slot_id"]),
        "rationale": str(data.get("rationale", "")),
    }


def _mock_rolling_pick(
    locus: LocusTaskSpec,
    slots: list[MotifSlot],
    tried_keys: set[tuple[str, int]],
) -> dict[str, Any]:
    """Deterministic mock fallback for rolling-context LLM baseline."""
    unlocked = [s for s in slots if not _slot_overlaps_locked(s, locus.locked_offsets)]
    if locus.target_direction == "up":
        preferred = [
            s
            for s in unlocked
            if s.role == "liver_activator" and s.hamming_dist > 0
        ] + [s for s in unlocked if s.role == "brain_repressor" and s.hamming_dist <= 1]
    else:
        preferred = [
            s
            for s in unlocked
            if s.role == "erythroid_activator" and s.hamming_dist <= 1
        ]
    for slot in preferred + unlocked:
        action_type = "disrupt_motif" if slot.hamming_dist <= 1 else "complete_motif"
        key = (action_type, slot.slot_id)
        if key not in tried_keys:
            tried_keys.add(key)
            return {
                "action_type": action_type,
                "slot_id": slot.slot_id,
                "rationale": f"rolling mock {action_type} on {slot.motif_name}@{slot.offset}",
            }
    fallback = unlocked[0] if unlocked else slots[0]
    return {
        "action_type": "complete_motif" if fallback.hamming_dist > 0 else "disrupt_motif",
        "slot_id": fallback.slot_id,
        "rationale": "fallback",
    }


def run_rolling_context_llm(
    oracle: SequenceOracle,
    locus: LocusTaskSpec,
    llm: LLMClient | None,
    eval_budget: int,
    max_rounds: int = 8,
) -> BaselineResult:
    """Rolling-context LLM baseline accumulating full message history across rounds."""
    t0 = time.perf_counter()
    wrapped, _ = _wrap_oracle(oracle, eval_budget)
    base_seq = locus.base_window_seq.upper()
    cur_seq = base_seq
    best_card = wrapped.evaluate(locus, cur_seq)
    best_seq = cur_seq

    system_prompt = (
        f"You are optimizing regulatory window {locus.blinded_label}. "
        f"Objective: {locus.objective_summary} "
        "Reply ONLY with JSON: {\"action_type\": ..., \"slot_id\": int, \"rationale\": str}."
    )
    messages: list[LLMMessage] = []
    peak_prompt_tokens = 0
    total_tokens = 0
    tried_keys: set[tuple[str, int]] = set()
    overflowed = False
    parse_errors = 0

    for round_idx in range(1, max_rounds + 1):
        _, _, exhausted = _eval_stats(wrapped)
        if exhausted or best_card.all_passed:
            break

        slots = scan_motif_slots(cur_seq, max_hamming=3)
        obs = (
            f"Round {round_idx}: score={best_card.composite_score:.3f}, "
            f"target_rna={best_card.target_rna_log2fc:+.3f}, "
            f"dnase={best_card.target_dnase_log2fc:+.3f}, "
            f"offtarget={best_card.offtarget_rna_log2fc}, "
            f"neighbor={best_card.neighbor_rna_log2fc:+.3f}, "
            f"splice={best_card.splice_max_delta:.3f}, "
            f"edits={best_card.edit_count}/{locus.edit_budget}\n"
            f"Diagnostics: {best_card.diagnostics}\n"
            f"Full Motif Slots:\n{_format_slots_block(slots, limit=12)}"
        )
        messages.append(LLMMessage(role="user", content=obs))
        est_prompt_tokens = max(
            1,
            (len(system_prompt) + sum(len(m.content) for m in messages)) // 4,
        )

        if llm is None:
            action = _mock_rolling_pick(locus, slots, tried_keys)
            reply_text = json.dumps(action)
            prompt_toks = est_prompt_tokens
            completion_toks = max(1, len(reply_text) // 4)
            peak_prompt_tokens = max(peak_prompt_tokens, prompt_toks)
            total_tokens += prompt_toks + completion_toks
            messages.append(LLMMessage(role="assistant", content=reply_text))
        else:
            try:
                resp = llm.complete(
                    messages,
                    system=system_prompt,
                    response_model=_RollingMacroAction,
                    temperature=0.1,
                    max_tokens=1024,
                )
            except ContextLengthExceededError:
                overflowed = True
                break
            except Exception as exc:
                parse_errors += 1
                messages.append(
                    LLMMessage(role="user", content=f"Error ({type(exc).__name__}); retry with valid JSON.")
                )
                continue
            prompt_toks = resp.usage.prompt_tokens or est_prompt_tokens
            completion_toks = resp.usage.completion_tokens or max(1, len(resp.text) // 4)
            peak_prompt_tokens = max(peak_prompt_tokens, prompt_toks)
            total_tokens += resp.usage.total_tokens or (prompt_toks + completion_toks)
            if isinstance(resp.parsed, _RollingMacroAction):
                action = resp.parsed.model_dump()
                messages.append(LLMMessage(role="assistant", content=resp.parsed.model_dump_json()))
            else:
                messages.append(LLMMessage(role="assistant", content=resp.text))
                try:
                    action = _parse_action_json(resp.text)
                except Exception as exc:
                    parse_errors += 1
                    messages.append(
                        LLMMessage(role="user", content=f"Invalid JSON ({exc}); retry with valid JSON.")
                    )
                    continue

        try:
            res = apply_macro_action(
                cur_seq,
                base_seq,
                action,
                locus.edit_budget,
                locked_offsets=locus.locked_offsets,
                slots=slots,
            )
        except ValueError as exc:
            messages.append(LLMMessage(role="user", content=f"Action rejected: {exc}"))
            continue

        card = wrapped.evaluate(locus, res.seq)
        if "eval_budget_exceeded" in card.diagnostics:
            break
        if card.composite_score >= best_card.composite_score:
            cur_seq = res.seq
            best_card = card
            best_seq = res.seq

    evals_used, cache_hits, _ = _eval_stats(wrapped)
    notes = "ContextLengthExceededError" if overflowed else "Rolling-context LLM baseline"
    if parse_errors:
        notes += f" (parse_errors={parse_errors})"
    return BaselineResult(
        method="rolling_llm",
        task_id=locus.task_id,
        passed=best_card.all_passed,
        best_scorecard=best_card,
        best_seq=best_seq,
        evals_used=evals_used,
        cache_hits=cache_hits,
        peak_prompt_tokens=peak_prompt_tokens,
        total_tokens=total_tokens,
        wall_clock_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        notes=notes,
    )
