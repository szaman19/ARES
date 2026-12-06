"""Unit tests for the 70-task RelFlow benchmark, AST sandbox, and counterexample discriminativeness."""

from __future__ import annotations

from examples.self_improve.benchmark import build_relflow_suite, verify_all_oracles
from examples.self_improve.verifier import (
    BudgetedRelFlowVerifier,
    compile_learned_library,
    evaluate_code_unbudgeted,
)


def test_all_70_oracles_pass_and_splits_are_disjoint() -> None:
    suite = build_relflow_suite()
    assert len(suite) == 70
    splits = {"train": 0, "val_id": 0, "val_ood": 0}
    train_families: set[str] = set()
    ood_families: set[str] = set()
    for t in suite.values():
        splits[t.split] += 1
        assert len(t.traces) == 8
        if t.split == "train":
            train_families.add(t.family)
        elif t.split == "val_ood":
            ood_families.add(t.family)
    assert splits == {"train": 40, "val_id": 15, "val_ood": 15}
    assert train_families.isdisjoint(ood_families)
    verify_all_oracles()


def test_adversarial_mutations_are_caught_by_micro_traces() -> None:
    suite = build_relflow_suite()

    # 1. Swapping canonicalize BEFORE drop_late must fail out_of_order_arrival / late watermark traces!
    t1 = suite["train_late_dedup_win_00"]
    bug_order = t1.oracle_code.replace(
        ".drop_late(max_lateness=10)\n        .canonicalize()",
        ".canonicalize()\n        .drop_late(max_lateness=10)",
    )
    r_order = evaluate_code_unbudgeted(t1, bug_order)
    assert not r_order.passed
    assert r_order.error_kind == "StreamOrderError"

    # 2. Filtering BEFORE dedup_within must fail filter_after_dedup_order_trap!
    bug_dedup = t1.oracle_code.replace(
        '.dedup_within(key=[\'merchant_id\', "event_id"], horizon=5, keep=\'first\')\n        .filter_rows(lambda r: r[\'state\'] == \'settled\')',
        '.filter_rows(lambda r: r[\'state\'] == \'settled\')\n        .dedup_within(key=[\'merchant_id\', "event_id"], horizon=5, keep=\'first\')',
    )
    assert bug_dedup != t1.oracle_code
    r_dedup = evaluate_code_unbudgeted(t1, bug_dedup)
    assert not r_dedup.passed

    # 3. Omitting max_span in sessionize must fail max_span_hard_split_despite_small_gap!
    t2 = suite["train_locf_session_00"]
    bug_span = t2.oracle_code.replace("max_span=14,", "max_span=None,")
    assert not evaluate_code_unbudgeted(t2, bug_span).passed

    # 4. Flipping allow_exact=False -> True in causal asof_join must fail exact_timestamp_causality_trap!
    t3 = suite["train_causal_asof_rank_00"]
    bug_exact = t3.oracle_code.replace("allow_exact=False", "allow_exact=True")
    assert not evaluate_code_unbudgeted(t3, bug_exact).passed

    # 5. Flipping contiguous=True -> False in CEP must fail intervening_noise_contiguous_test!
    t4 = suite["train_cep_pattern_01"]
    bug_contig = t4.oracle_code.replace("contiguous=True", "contiguous=False")
    assert not evaluate_code_unbudgeted(t4, bug_contig).passed

    # 6. Flipping rank mode competition -> dense must fail tie_breaking_rank_modes!
    t5 = suite["val_id_win_cohort_rank_08"]
    bug_rank = t5.oracle_code.replace("mode='competition'", "mode='dense'")
    assert not evaluate_code_unbudgeted(t5, bug_rank).passed

    # 7. Private attribute escape `stream._rows` is blocked by AST sandbox!
    escape = "def solve(stream, refs):\n    return stream._rows\n"
    r_esc = evaluate_code_unbudgeted(t1, escape)
    assert not r_esc.passed
    assert r_esc.error_kind == "SecurityError"


def test_learned_helper_library_and_budgeted_dedup() -> None:
    suite = build_relflow_suite()
    t1 = suite["val_id_late_dedup_win_08"]

    lib_code = """\
def ingest_clean(stream, max_lateness, key, horizon, keep="first"):
    return (
        stream
        .drop_late(max_lateness=max_lateness)
        .canonicalize()
        .dedup_within(key=key, horizon=horizon, keep=keep)
    )
"""
    helpers, err = compile_learned_library(lib_code)
    assert err is None
    assert "ingest_clean" in helpers

    cand = """\
def solve(stream, refs):
    return (
        learned_lib.ingest_clean(stream, 11, ["gateway_id", "event_id"], 4, keep="first")
        .filter_rows(lambda r: r["disposition"] == "forwarded")
        .tumbling_window(size=35, key="gateway_id", anchor=5, aggs={"egress_bytes": ("sum", "bytes_out")})
        .select_sort(
            columns=["window_start", "window_end", "gateway_id", "event_count", "egress_bytes"],
            sort_by=[("window_start", "asc"), ("gateway_id", "asc")],
        )
    )
"""
    verifier = BudgetedRelFlowVerifier(eval_budget=2, learned_helpers=helpers)
    res1 = verifier.evaluate(t1, cand)
    assert res1.passed
    assert verifier.unique_evals == 1

    # Whitespace/comment duplicate does NOT consume eval budget!
    res_dup = verifier.evaluate(t1, "# comment\n" + cand)
    assert res_dup.cached
    assert verifier.unique_evals == 1


def test_ares_wake_and_sleep_compiler_offline_with_leakage_guard(tmp_path) -> None:
    import pytest
    from ares import Usage
    from examples.self_improve.ares_wake import run_ares_wake_episode
    from examples.self_improve.sleep_compiler import compile_sleep_dataset

    suite = build_relflow_suite()
    t_train_1 = suite["train_late_dedup_win_00"]
    t_train_2 = suite["train_late_dedup_win_01"]

    class _MockClient:
        def __init__(self) -> None:
            self.calls = 0

        def complete_text(self, *, system: str, user: str, model: str | None = None, temperature: float = 0.3, max_tokens: int = 512, enable_thinking: bool = False):
            self.calls += 1
            if "concise, generalizable API contract rules" in system:
                return "Always call `.drop_late(...)` before `.canonicalize()` so watermarks track arrival order.", Usage(prompt_tokens=50, completion_tokens=20, llm_calls=1)
            if "library-learning compiler" in system:
                fn = (
                    "```python\n"
                    "def clean_dedup_stream(stream, max_lateness, key, horizon, keep='first'):\n"
                    "    \"\"\"Drop late arrivals, canonicalize, and deduplicate within horizon.\"\"\"\n"
                    "    return stream.drop_late(max_lateness=max_lateness).canonicalize().dedup_within(key=key, horizon=horizon, keep=keep)\n"
                    "```"
                )
                return fn, Usage(prompt_tokens=80, completion_tokens=45, llm_calls=1)
            if "calls the provided `learned_lib.clean_dedup_stream" in system:
                if t_train_1.task_id in user:
                    ref1 = (
                        "```python\n"
                        "def solve(stream, refs):\n"
                        "    return (\n"
                        "        learned_lib.clean_dedup_stream(stream, 10, ['merchant_id', 'event_id'], 5, keep='first')\n"
                        "        .filter_rows(lambda r: r['state'] == 'settled')\n"
                        "        .tumbling_window(size=30, key='merchant_id', anchor=0, aggs={'net_vol': ('sum', 'amount')})\n"
                        "        .select_sort(columns=['window_start', 'window_end', 'merchant_id', 'event_count', 'net_vol'], sort_by=[('window_start', 'asc'), ('merchant_id', 'asc')])\n"
                        "    )\n"
                        "```"
                    )
                    return ref1, Usage(prompt_tokens=90, completion_tokens=50, llm_calls=1)
                ref2 = (
                    "```python\n"
                    "def solve(stream, refs):\n"
                    "    return (\n"
                    "        learned_lib.clean_dedup_stream(stream, 8, ['sensor_id', 'event_id'], 4, keep='last')\n"
                    "        .filter_rows(lambda r: r['quality'] == 'ok')\n"
                    "        .tumbling_window(size=20, key='sensor_id', anchor=5, aggs={'avg_reading': ('mean', 'reading')})\n"
                    "        .select_sort(columns=['window_start', 'window_end', 'sensor_id', 'event_count', 'avg_reading'], sort_by=[('window_start', 'asc'), ('sensor_id', 'asc')])\n"
                    "    )\n"
                    "```"
                )
                return ref2, Usage(prompt_tokens=90, completion_tokens=50, llm_calls=1)
            # On initial prompt, fail with missing canonicalize; on repair prompt (with Counterexample), return oracle!
            if "Deterministic Verifier Counterexample" in user:
                target = t_train_1 if t_train_1.task_id in user else t_train_2
                return f"```python\n{target.oracle_code}\n```", Usage(prompt_tokens=100, completion_tokens=60, llm_calls=1)
            return "```python\ndef solve(stream, refs):\n    return stream.dedup_within(key='x', horizon=1).select_sort(columns=['ts'])\n```", Usage(prompt_tokens=90, completion_tokens=30, llm_calls=1)

    mock_client = _MockClient()
    ep1 = run_ares_wake_episode(t_train_1, mock_client, run_dir=tmp_path / "w1", eval_budget=6)  # type: ignore[arg-type]
    ep2 = run_ares_wake_episode(t_train_2, mock_client, run_dir=tmp_path / "w2", eval_budget=6)  # type: ignore[arg-type]
    assert ep1.passed and ep1.evals_to_pass is not None and ep1.evals_to_pass >= 2
    assert ep2.passed

    mini_suite = {t_train_1.task_id: t_train_1, t_train_2.task_id: t_train_2}
    report = compile_sleep_dataset(
        [tmp_path / "w1", tmp_path / "w2"],
        mini_suite,
        mock_client,  # type: ignore[arg-type]
        policy_model="base",
        playbook_path=tmp_path / "pb.jsonl",
        lib_path=tmp_path / "lib.py",
        output_pairs_jsonl=tmp_path / "pairs.jsonl",
    )
    assert report.solved_train_tasks_cumulative == 2
    assert report.hindsight_bare_pairs >= 2
    assert report.repair_pairs >= 2
    assert report.playbook_notes_count >= 1
    assert "clean_dedup_stream" in report.learned_helper_names

    # Verify leakage guard blocks val_ood!
    t_ood = suite["val_ood_session_asof_rank_00"]
    _ = run_ares_wake_episode(t_ood, mock_client, run_dir=tmp_path / "w_leak", eval_budget=2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="LEAKAGE GUARD"):
        compile_sleep_dataset(
            [tmp_path / "w_leak"],
            suite,
            mock_client,  # type: ignore[arg-type]
            policy_model="base",
            playbook_path=tmp_path / "pb2.jsonl",
            lib_path=tmp_path / "lib2.py",
            output_pairs_jsonl=tmp_path / "pairs2.jsonl",
        )


def test_dual_task_refactoring_gate_rejects_buggy_and_hardcoded_helpers(tmp_path) -> None:
    import json
    from ares import Usage
    from examples.self_improve.sleep_compiler import synthesize_autonomous_library

    suite = build_relflow_suite()
    t1 = suite["train_late_dedup_win_00"]
    t2 = suite["train_late_dedup_win_01"]

    for idx, t in enumerate((t1, t2)):
        d = tmp_path / f"ep_{idx}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "episode_trace.json").write_text(
            json.dumps({"task_id": t.task_id, "passed": True, "best_code": t.oracle_code}),
            encoding="utf-8",
        )

    # Case A: Helper hardcodes t1's column `'state' == 'settled'` -> passes t1 but fails t2 -> REJECTED!
    class _HardcodedHelperClient:
        def complete_text(self, *, system: str, user: str, **kwargs):
            if "library-learning compiler" in system:
                bad_fn = (
                    "```python\n"
                    "def hardcoded_helper(stream, max_lateness, key, horizon, keep='first'):\n"
                    "    return stream.drop_late(max_lateness=max_lateness).canonicalize().dedup_within(key=key, horizon=horizon, keep=keep).filter_rows(lambda r: r.get('state') == 'settled')\n"
                    "```"
                )
                return bad_fn, Usage()
            # Refactors call hardcoded_helper
            if t1.task_id in user:
                c1 = (
                    "```python\n"
                    "def solve(stream, refs):\n"
                    "    return learned_lib.hardcoded_helper(stream, 10, ['merchant_id', 'event_id'], 5, 'first').tumbling_window(size=30, key='merchant_id', anchor=0, aggs={'net_vol': ('sum', 'amount')}).select_sort(columns=['window_start', 'window_end', 'merchant_id', 'event_count', 'net_vol'], sort_by=[('window_start', 'asc'), ('merchant_id', 'asc')])\n"
                    "```"
                )
                return c1, Usage()
            c2 = (
                "```python\n"
                "def solve(stream, refs):\n"
                "    return learned_lib.hardcoded_helper(stream, 8, ['sensor_id', 'event_id'], 4, 'last').tumbling_window(size=20, key='sensor_id', anchor=5, aggs={'avg_reading': ('mean', 'reading')}).select_sort(columns=['window_start', 'window_end', 'sensor_id', 'event_count', 'avg_reading'], sort_by=[('window_start', 'asc'), ('sensor_id', 'asc')])\n"
                "```"
            )
            return c2, Usage()

    src_a, helpers_a = synthesize_autonomous_library(
        [tmp_path / "ep_0", tmp_path / "ep_1"],
        {t1.task_id: t1, t2.task_id: t2},
        _HardcodedHelperClient(),  # type: ignore[arg-type]
        tmp_path / "lib_a.py",
    )
    assert src_a == ""
    assert helpers_a == {}

    # Case B: Refactoring omits calling the helper (returns original inline code) -> REJECTED!
    class _NoCallRefactorClient:
        def complete_text(self, *, system: str, user: str, **kwargs):
            if "library-learning compiler" in system:
                fn = (
                    "```python\n"
                    "def unused_helper(stream):\n"
                    "    return stream.canonicalize()\n"
                    "```"
                )
                return fn, Usage()
            target = t1 if t1.task_id in user else t2
            return f"```python\n{target.oracle_code}\n```", Usage()

    src_b, helpers_b = synthesize_autonomous_library(
        [tmp_path / "ep_0", tmp_path / "ep_1"],
        {t1.task_id: t1, t2.task_id: t2},
        _NoCallRefactorClient(),  # type: ignore[arg-type]
        tmp_path / "lib_b.py",
    )
    assert src_b == ""
    assert helpers_b == {}


def test_shortest_ast_tie_breaker_prefers_clean_rename_over_derive_workaround() -> None:
    from examples.self_improve.sleep_compiler import pick_simpler_verified_code

    suite = build_relflow_suite()
    t_asof = suite["train_causal_asof_rank_00"]
    clean_one_step = t_asof.oracle_code
    clunky_workaround = clean_one_step.replace(
        "fields={'bench_px': 'mid_px'}",
        "fields=['mid_px']",
    ).replace(
        ".derive(net_score=",
        ".derive(bench_px=lambda r: r['mid_px']).derive(net_score=",
    )
    assert evaluate_code_unbudgeted(t_asof, clean_one_step).passed
    assert evaluate_code_unbudgeted(t_asof, clunky_workaround).passed

    # Regardless of arrival order, pick_simpler_verified_code selects the clean 1-step solution!
    assert pick_simpler_verified_code(clunky_workaround, clean_one_step) == clean_one_step
    assert pick_simpler_verified_code(clean_one_step, clunky_workaround) == clean_one_step


