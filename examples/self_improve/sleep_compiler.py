"""Autonomous Sleep Compiler: Hindsight Search-to-Intuition + Counterfactual Repair + Verified Library/Playbook."""

from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ares.ext.memory import JsonlNoteIndex, Note
from examples.self_improve.ares_wake import (
    WORKER_SYSTEM_PROMPT,
    VLLMCodeClient,
    extract_python_code,
    format_canonical_completion,
    format_task_prompt,
    retrieve_playbook_notes,
)
from examples.self_improve.relflow_engine import RELFLOW_API_STUB, EventStream
from examples.self_improve.verifier import (
    BudgetedRelFlowVerifier,
    RelFlowTask,
    compile_learned_library,
    evaluate_code_unbudgeted,
    validate_ast_safety,
)


class SleepTrainingPair(BaseModel):
    """Unified RFT + DPO training record (`rejected == ''` means pure RFT positive)."""

    pair_id: str
    kind: str  # "hindsight_bare" | "hindsight_aug" | "repair_pair" | "dream_solved"
    task_id: str
    family: str
    system: str
    prompt: str
    chosen: str
    rejected: str = ""
    weight: float = 1.0


class SleepCompilationReport(BaseModel):
    wake_episodes_scanned: int
    solved_train_tasks_cumulative: int
    dream_newly_solved: int
    hindsight_bare_pairs: int
    hindsight_aug_pairs: int
    repair_pairs: int
    total_training_items: int
    playbook_notes_count: int
    learned_helpers_count: int
    learned_helper_names: list[str]


def _uses_external_helper(code: str, helper_names: set[str]) -> bool:
    if "learned_lib." in code:
        return True
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in helper_names:
                return True
    return False


def _calls_specific_helper_ast(code: str, fn_name: str) -> bool:
    """Return True iff `code` contains an actual AST `Call` to `fn_name(...)` or `learned_lib.<fn_name>(...)`."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == fn_name:
                return True
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == fn_name
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "learned_lib"
            ):
                return True
    return False


def ast_simplicity_key(code: str) -> tuple[int, int, int]:
    """Rank verified solutions by `(num_calls, num_ast_nodes, canonical_char_len)` so concise idioms beat multi-step workarounds."""
    from examples.self_improve.verifier import canonicalize_code

    norm = canonicalize_code(code)
    try:
        tree = ast.parse(norm)
    except SyntaxError:
        return (9999, 9999, len(norm))
    num_calls = sum(1 for n in ast.walk(tree) if isinstance(n, ast.Call))
    num_nodes = sum(1 for _ in ast.walk(tree))
    return (num_calls, num_nodes, len(norm))


def pick_simpler_verified_code(existing_code: str | None, candidate_code: str) -> str:
    """Keep whichever verified solution has the smaller AST call/node footprint."""
    if not existing_code:
        return candidate_code
    if ast_simplicity_key(candidate_code) < ast_simplicity_key(existing_code):
        return candidate_code
    return existing_code


def _assert_train_only(task_id: str, suite: dict[str, RelFlowTask], context: str) -> RelFlowTask:
    if task_id not in suite:
        raise ValueError(f"Unknown task_id {task_id!r} in {context}")
    task = suite[task_id]
    if task.split != "train":
        raise ValueError(f"CRITICAL DATA LEAKAGE GUARD: {task_id!r} (split={task.split!r}) encountered in {context}!")
    return task


def synthesize_autonomous_playbook(
    wake_dirs: list[Path],
    suite: dict[str, RelFlowTask],
    client: VLLMCodeClient,
    playbook_path: Path,
    *,
    model: str = "base",
    max_new_notes: int = 8,
) -> JsonlNoteIndex:
    """Ask the model itself to distill generalizable EventStream contract rules from its own repair transitions."""
    pb = JsonlNoteIndex(playbook_path)
    existing_ids = {h.note.note_id for h in pb.search("EventStream stream", limit=50)}

    # Collect repair transitions where broken code failed with an error/mismatch and child code PASSED 8/8
    repair_Transitions: list[dict[str, Any]] = []
    seen_err_sigs: set[str] = set()

    for rdir in reversed(wake_dirs):
        trace_path = rdir / "episode_trace.json"
        if not trace_path.exists():
            continue
        ep = json.loads(trace_path.read_text(encoding="utf-8"))
        task = _assert_train_only(str(ep["task_id"]), suite, "synthesize_autonomous_playbook")
        if not ep.get("passed") or not ep.get("best_code"):
            continue
        best_code = str(ep["best_code"])

        # Pair failed initial attempt -> verified final solution
        for init_att in ep.get("initial_attempts", []):
            if not init_att.get("passed") and init_att.get("counterexample"):
                sig = f"{task.family}:{init_att.get('error_kind', 'Mismatch')}"
                if sig not in seen_err_sigs:
                    seen_err_sigs.add(sig)
                    repair_Transitions.append(
                        {
                            "family": task.family,
                            "error_kind": str(init_att.get("error_kind") or "OutputMismatch"),
                            "broken_code": str(init_att["code"]),
                            "counterexample": str(init_att["counterexample"])[:450],
                            "fixed_code": best_code,
                        }
                    )
                    break
        if len(repair_Transitions) >= max_new_notes:
            break

    sys_prompt = (
        "You extract concise, generalizable API contract rules from verified bug-fix pairs on `EventStream`. "
        "Write ONE single-sentence rule (<= 35 words) describing the general `EventStream` operator contract, "
        "argument syntax, ordering requirement, or output schema learned from the fix. "
        "Do NOT mention domain-specific column values like 'merchant_id' or 'settled'; state the general API rule only."
    )

    for idx, tr in enumerate(repair_Transitions):
        note_id = hashlib.sha256(f"{tr['family']}:{tr['error_kind']}:{tr['fixed_code'][:80]}".encode("utf-8")).hexdigest()[:12]
        if f"auto_{note_id}" in existing_ids:
            continue
        user_msg = (
            f"{RELFLOW_API_STUB.strip()}\n\n"
            f"Broken Attempt ({tr['error_kind']}):\n```python\n{tr['broken_code']}\n```\n\n"
            f"Verifier Counterexample:\n{tr['counterexample']}\n\n"
            f"Verified Passing Fix:\n```python\n{tr['fixed_code']}\n```\n\n"
            "Output ONLY a single concise general rule sentence (no bullets, no markdown fences):"
        )
        raw, _ = client.complete_text(
            system=sys_prompt,
            user=user_msg,
            model=model,
            temperature=0.1,
            max_tokens=96,
        )
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        cleaned = cleaned.splitlines()[0].lstrip("-*•0123456789. ").strip()
        if 15 <= len(cleaned) <= 280 and ("EventStream" in cleaned or "." in cleaned or "(" in cleaned):
            pb.put(
                Note(
                    note_id=f"auto_{note_id}",
                    title=f"{tr['family']}_{tr['error_kind']}_{idx}",
                    summary=cleaned,
                    tags=["EventStream", tr["family"], tr["error_kind"], "canonicalize", "asof_join", "sessionize"],
                    task_id="autonomous_sleep",
                )
            )
            existing_ids.add(f"auto_{note_id}")

    return pb


import re  # noqa: E402


def synthesize_autonomous_library(
    wake_dirs: list[Path],
    suite: dict[str, RelFlowTask],
    client: VLLMCodeClient,
    lib_path: Path,
    *,
    model: str = "base",
) -> tuple[str, dict[str, Any]]:
    """Ask the model to abstract recurring verified operator chains into reusable Python helpers, gated by execution tests."""
    existing_src = lib_path.read_text(encoding="utf-8") if lib_path.exists() else ""
    existing_helpers, _ = compile_learned_library(existing_src)

    # Group verified solutions by family
    by_family: dict[str, list[tuple[RelFlowTask, str]]] = {}
    for rdir in wake_dirs:
        trace_path = rdir / "episode_trace.json"
        if not trace_path.exists():
            continue
        ep = json.loads(trace_path.read_text(encoding="utf-8"))
        task = _assert_train_only(str(ep["task_id"]), suite, "synthesize_autonomous_library")
        if ep.get("passed") and ep.get("best_code"):
            code = str(ep["best_code"])
            if "learned_lib" not in code:
                by_family.setdefault(task.family, []).append((task, code))

    accepted_blocks: list[str] = [existing_src.strip()] if existing_src.strip() else []
    known_fn_names = set(existing_helpers.keys())

    sys_prompt = (
        "You are an autonomous library-learning compiler (DreamCoder style) for `EventStream`. "
        "Given 2 verified task solutions sharing a recurring operator pattern, synthesize ONE clean, "
        "reusable, parameterized helper function taking `(stream, ...)` and returning an `EventStream` "
        "(do NOT call `.select_sort` inside the helper so callers can keep chaining operators!). "
        "Include a 1-line docstring showing exact parameter semantics. Output ONLY one ```python``` block."
    )

    for fam, solved_items in sorted(by_family.items()):
        if len(solved_items) < 2 or len(known_fn_names) >= 6:
            continue
        ex1_task, ex1_code = solved_items[0]
        ex2_task, ex2_code = solved_items[1]
        if ex1_code == ex2_code and len(solved_items) > 2:
            ex2_task, ex2_code = solved_items[2]

        user_msg = (
            f"{RELFLOW_API_STUB.strip()}\n\n"
            f"Already defined helper names (do NOT redefine): {sorted(known_fn_names)}\n\n"
            f"Verified Solution 1 ({fam}):\n```python\n{ex1_code}\n```\n\n"
            f"Verified Solution 2 ({fam}):\n```python\n{ex2_code}\n```\n\n"
            "Write ONE general, domain-agnostic helper function `def <descriptive_name>(stream, ...):` "
            "returning an `EventStream` that captures the shared multi-operator prefix/idiom:"
        )
        raw, _ = client.complete_text(
            system=sys_prompt,
            user=user_msg,
            model=model,
            temperature=0.15,
            max_tokens=320,
        )
        cand_fn_src = extract_python_code(raw)
        tree, err = validate_ast_safety(cand_fn_src, allow_helper_defs=True)
        if err is not None or tree is None:
            continue
        fn_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name != "solve" and not n.name.startswith("_")]
        if len(fn_defs) != 1:
            continue
        fn_name = fn_defs[0].name
        if fn_name in known_fn_names:
            continue
        # Ensure helper does not terminate with select_sort (must stay composable EventStream -> EventStream)
        if ".select_sort(" in cand_fn_src:
            continue

        merged_src = "\n\n".join([*accepted_blocks, cand_fn_src.strip()]).strip()
        compiled_map, comp_err = compile_learned_library(merged_src)
        if comp_err is not None or fn_name not in compiled_map:
            continue

        # Dual-Task Refactoring Execution Gate:
        # Candidate helper is ONLY admitted if refactoring BOTH ex1_task AND ex2_task to call
        # `learned_lib.<fn_name>(...)` passes all 8/8 adversarial micro-traces on BOTH tasks!
        refactor_sys = (
            "Rewrite the verified `def solve(stream, refs):` solution so that it calls the provided "
            f"`learned_lib.{fn_name}(...)` helper instead of repeating those steps inline. "
            "Preserve exact behavior on all edge cases. Output ONLY one ```python``` block."
        )
        both_refactored_ok = True
        for ex_task, ex_orig_code in ((ex1_task, ex1_code), (ex2_task, ex2_code)):
            ref_user = (
                f"{RELFLOW_API_STUB.strip()}\n\n"
                f"Candidate Helper `{fn_name}`:\n```python\n{cand_fn_src.strip()}\n```\n\n"
                f"{ex_task.spec_text.strip()}\n\n"
                f"Original Verified Solution:\n```python\n{ex_orig_code}\n```\n\n"
                f"Rewrite `def solve(stream, refs):` calling `learned_lib.{fn_name}(...)`:"
            )
            ref_raw, _ = client.complete_text(
                system=refactor_sys,
                user=ref_user,
                model=model,
                temperature=0.05,
                max_tokens=512,
            )
            ref_code = extract_python_code(ref_raw)
            if not _calls_specific_helper_ast(ref_code, fn_name):
                both_refactored_ok = False
                break
            ref_eval = evaluate_code_unbudgeted(ex_task, ref_code, learned_helpers=compiled_map)
            if not ref_eval.passed:
                both_refactored_ok = False
                break

        if not both_refactored_ok:
            continue

        accepted_blocks.append(cand_fn_src.strip())
        known_fn_names.add(fn_name)

    final_src = "\n\n".join(b for b in accepted_blocks if b).strip()
    lib_path.write_text(final_src + ("\n" if final_src else ""), encoding="utf-8")
    final_helpers, _ = compile_learned_library(final_src)
    return final_src, final_helpers


def run_unsolved_dream_rollouts(
    unsolved_train_tasks: list[RelFlowTask],
    client: VLLMCodeClient,
    *,
    model: str,
    learned_lib_source: str,
    learned_helpers: dict[str, Any],
    playbook: JsonlNoteIndex,
    rollouts_per_task: int = 4,
    concurrency: int = 6,
) -> list[tuple[RelFlowTask, str, list[str]]]:
    """Sample diverse counterfactual rollouts on unsolved `train` tasks armed with consolidated Playbook + Library."""
    newly_solved: list[tuple[RelFlowTask, str, list[str]]] = []

    def _probe_task(task: RelFlowTask) -> tuple[RelFlowTask, str, list[str]] | None:
        if task.split != "train":
            raise ValueError(f"Dream leakage guard triggered on {task.task_id}")
        notes = retrieve_playbook_notes(playbook, f"{task.family} {task.spec_text[:240]}", limit=5)
        prompt = format_task_prompt(task, learned_lib_source=learned_lib_source, playbook_notes=notes)
        verifier = BudgetedRelFlowVerifier(eval_budget=rollouts_per_task + 2, learned_helpers=learned_helpers)

        winner_code: str | None = None
        failed_codes: list[str] = []
        best_failed: tuple[float, str, Any] | None = None

        for k in range(rollouts_per_task):
            temp = 0.15 + 0.10 * k
            raw, _ = client.complete_text(
                system=WORKER_SYSTEM_PROMPT,
                user=prompt,
                model=model,
                temperature=min(0.48, temp),
                max_tokens=768,
            )
            code = extract_python_code(raw)
            res = verifier.evaluate(task, code)
            if res.passed and winner_code is None:
                winner_code = code
            elif not res.passed and not res.cached:
                failed_codes.append(code)
                if best_failed is None or res.score > best_failed[0]:
                    best_failed = (res.score, code, res)

        # One targeted repair shot on best near-miss if still unsolved!
        if winner_code is None and best_failed is not None and best_failed[0] >= 0.25:
            from examples.self_improve.ares_wake import format_repair_prompt

            rep_prompt = format_repair_prompt(
                task,
                best_failed[1],
                best_failed[2],
                learned_lib_source=learned_lib_source,
                playbook_notes=notes,
            )
            for temp in (0.15, 0.35):
                raw_r, _ = client.complete_text(
                    system=WORKER_SYSTEM_PROMPT,
                    user=rep_prompt,
                    model=model,
                    temperature=temp,
                    max_tokens=768,
                )
                code_r = extract_python_code(raw_r)
                res_r = verifier.evaluate(task, code_r)
                if res_r.passed:
                    winner_code = code_r
                    break

        if winner_code is not None:
            return (task, winner_code, failed_codes[:2])
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_probe_task, t) for t in unsolved_train_tasks]
        for f in concurrent.futures.as_completed(futs):
            ans = f.result()
            if ans is not None:
                newly_solved.append(ans)

    return newly_solved


def compile_sleep_dataset(
    all_wake_dirs: list[Path],
    suite: dict[str, RelFlowTask],
    client: VLLMCodeClient,
    *,
    policy_model: str,
    playbook_path: Path,
    lib_path: Path,
    output_pairs_jsonl: Path,
) -> SleepCompilationReport:
    """Run full autonomous Sleep consolidation: Playbook + Verified Library + Dream Rollouts + Hindsight/Repair Pairs."""
    # 1. Consolidate autonomous Playbook & verified Helper Library strictly from train Wake runs
    playbook = synthesize_autonomous_playbook(
        all_wake_dirs,
        suite,
        client,
        playbook_path,
        model=policy_model,
    )
    lib_src, lib_helpers = synthesize_autonomous_library(
        all_wake_dirs,
        suite,
        client,
        lib_path,
        model=policy_model,
    )
    helper_names = set(lib_helpers.keys())

    # 2. Scan all Wake episodes (strictly `train`) to collect verified solutions, failed Round-0 attempts, and repair pairs
    solved_best_pure: dict[str, str] = {}
    solved_best_any: dict[str, str] = {}
    failed_initials_by_task: dict[str, list[str]] = {}
    repair_pairs: list[SleepTrainingPair] = []
    seen_pair_ids: set[str] = set()
    scanned = 0

    for rdir in all_wake_dirs:
        trace_path = rdir / "episode_trace.json"
        if not trace_path.exists():
            continue
        scanned += 1
        ep = json.loads(trace_path.read_text(encoding="utf-8"))
        tid = str(ep["task_id"])
        task = _assert_train_only(tid, suite, f"compile_sleep_dataset({rdir})")

        for init_att in ep.get("initial_attempts", []):
            if not init_att.get("passed") and init_att.get("code"):
                c_str = str(init_att["code"])
                lst = failed_initials_by_task.setdefault(tid, [])
                if c_str not in lst:
                    lst.append(c_str)

        if ep.get("passed") and ep.get("best_code"):
            b_code = str(ep["best_code"])
            solved_best_any[tid] = pick_simpler_verified_code(solved_best_any.get(tid), b_code)
            if not _uses_external_helper(b_code, helper_names):
                solved_best_pure[tid] = pick_simpler_verified_code(solved_best_pure.get(tid), b_code)

        # Extract on-policy counterfactual repair pairs
        for rg in ep.get("repair_groups", []):
            anc_score = float(rg["anchor_res"]["score"])
            anc_code = str(rg["anchor_code"])
            cands = rg.get("candidates") or []
            winners = [
                c for c in cands
                if (not c.get("cached")) and (bool(c.get("passed")) or float(c.get("score", -1.0)) > anc_score + 0.12)
            ]
            if not winners:
                continue
            best_w = max(
                winners,
                key=lambda c: (
                    1 if c["passed"] else 0,
                    float(c["score"]),
                    tuple(-v for v in ast_simplicity_key(str(c["code"]))),
                ),
            )
            losers = [
                c for c in cands
                if (not c.get("passed")) and float(c.get("score", -1.0)) <= anc_score + 1e-4
            ]
            lose_code = str(losers[0]["code"]) if losers else anc_code
            if lose_code.strip() == str(best_w["code"]).strip():
                continue

            pid = hashlib.sha256(f"rep:{tid}:{rg['prompt'][:120]}:{best_w['code'][:80]}".encode("utf-8")).hexdigest()[:16]
            if pid in seen_pair_ids:
                continue
            seen_pair_ids.add(pid)
            repair_pairs.append(
                SleepTrainingPair(
                    pair_id=f"rep_{pid}",
                    kind="repair_pair",
                    task_id=tid,
                    family=task.family,
                    system=WORKER_SYSTEM_PROMPT,
                    prompt=str(rg["prompt"]),
                    chosen=format_canonical_completion(str(best_w["code"])),
                    rejected=format_canonical_completion(lose_code),
                    weight=1.15 if best_w["passed"] else 0.75,
                )
            )

    # 3. Run Dream counterfactual exploration on remaining unsolved `train` tasks!
    unsolved_train = [
        t for t in suite.values()
        if t.split == "train" and t.task_id not in solved_best_any
    ]
    dream_hits = run_unsolved_dream_rollouts(
        unsolved_train,
        client,
        model=policy_model,
        learned_lib_source=lib_src,
        learned_helpers=lib_helpers,
        playbook=playbook,
    )
    for d_task, d_win_code, d_fails in dream_hits:
        solved_best_any[d_task.task_id] = pick_simpler_verified_code(solved_best_any.get(d_task.task_id), d_win_code)
        if not _uses_external_helper(d_win_code, helper_names):
            solved_best_pure[d_task.task_id] = pick_simpler_verified_code(solved_best_pure.get(d_task.task_id), d_win_code)
        for df in d_fails:
            lst = failed_initials_by_task.setdefault(d_task.task_id, [])
            if df not in lst:
                lst.append(df)

    # 4. Build Hindsight System-2 -> System-1 Distillation Pairs (Bare + Augmented prompts!)
    hindsight_bare: list[SleepTrainingPair] = []
    hindsight_aug: list[SleepTrainingPair] = []

    for tid, win_code_any in sorted(solved_best_any.items()):
        task = suite[tid]
        fails = failed_initials_by_task.get(tid, [])

        # (a) Bare Prompt (zero library, zero notes -> directly trains bare neural weights for Pass@1!)
        if tid in solved_best_pure:
            pure_win = solved_best_pure[tid]
            bare_prompt = format_task_prompt(task)
            pure_fails = [f for f in fails if not _uses_external_helper(f, helper_names)]
            if pure_fails:
                for f_idx, f_code in enumerate(pure_fails[:2]):
                    hindsight_bare.append(
                        SleepTrainingPair(
                            pair_id=f"hb_{tid}_{f_idx}",
                            kind="hindsight_bare",
                            task_id=tid,
                            family=task.family,
                            system=WORKER_SYSTEM_PROMPT,
                            prompt=bare_prompt,
                            chosen=format_canonical_completion(pure_win),
                            rejected=format_canonical_completion(f_code),
                            weight=1.35,
                        )
                    )
            else:
                # Solved on Round 0: retain verified skill via positive RFT anchor!
                hindsight_bare.append(
                    SleepTrainingPair(
                        pair_id=f"hb_rft_{tid}",
                        kind="hindsight_bare",
                        task_id=tid,
                        family=task.family,
                        system=WORKER_SYSTEM_PROMPT,
                        prompt=bare_prompt,
                        chosen=format_canonical_completion(pure_win),
                        rejected="",
                        weight=0.85,
                    )
                )

        # (b) Augmented Prompt (with Playbook + Learned Library -> trains joint tool+note+weight fluency!)
        pb_notes = retrieve_playbook_notes(playbook, f"{task.family} {task.spec_text[:240]}", limit=5)
        aug_prompt = format_task_prompt(task, learned_lib_source=lib_src, playbook_notes=pb_notes)
        rej_aug = format_canonical_completion(fails[0]) if fails else ""
        hindsight_aug.append(
            SleepTrainingPair(
                pair_id=f"ha_{tid}",
                kind="hindsight_aug",
                task_id=tid,
                family=task.family,
                system=WORKER_SYSTEM_PROMPT,
                prompt=aug_prompt,
                chosen=format_canonical_completion(win_code_any),
                rejected=rej_aug,
                weight=1.0,
            )
        )

    all_items = [*hindsight_bare, *hindsight_aug, *repair_pairs[:64]]
    output_pairs_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_pairs_jsonl.open("w", encoding="utf-8") as fh:
        for item in all_items:
            fh.write(item.model_dump_json() + "\n")

    all_pb_notes = playbook.search("EventStream stream canonicalize asof_join sessionize", limit=100)
    return SleepCompilationReport(
        wake_episodes_scanned=scanned,
        solved_train_tasks_cumulative=len(solved_best_any),
        dream_newly_solved=len(dream_hits),
        hindsight_bare_pairs=len(hindsight_bare),
        hindsight_aug_pairs=len(hindsight_aug),
        repair_pairs=len(repair_pairs[:64]),
        total_training_items=len(all_items),
        playbook_notes_count=len(all_pb_notes),
        learned_helpers_count=len(helper_names),
        learned_helper_names=sorted(helper_names),
    )
