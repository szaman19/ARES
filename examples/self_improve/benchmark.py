"""Deterministic 70-Task Compositional `RelFlow` Benchmark Suite.

Splits (strict zero-leakage):
  - `train`   (40 tasks = 5 two-stage compositional families x 8 domain specs)
  - `val_id`  (15 tasks = 5 two-stage compositional families x 3 held-out domain specs)
  - `val_ood` (15 tasks = 3 UNSEEN higher-order 3-to-4-stage compositional families x 5 specs)

Every task generates 8 adversarial micro-traces (out-of-order arrivals, exact watermark /
window / staleness / TTL / span boundaries, tie-breakers, unmatched keys, empty stream)
and stores a verified reference `oracle_code` used strictly by unit tests to prove feasibility.
"""

from __future__ import annotations

from typing import Any

from examples.self_improve.relflow_engine import EventStream
from examples.self_improve.verifier import MicroTrace, RelFlowTask, evaluate_code_unbudgeted


def _eval_oracle(oracle_code: str, events: list[dict[str, Any]], refs: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    env: dict[str, Any] = {"EventStream": EventStream}
    exec(compile(oracle_code, "<oracle>", "exec"), env, env)  # noqa: S102
    fn = env["solve"]
    s = EventStream.from_records(events)
    r = {k: EventStream.from_records(v) for k, v in refs.items()}
    out = fn(s, r)
    assert isinstance(out, list)
    return out


def _build_f1_late_dedup_window(
    idx: int,
    split: str,
    *,
    entity: str,
    metric: str,
    status_col: str,
    valid_status: str,
    max_lateness: int,
    horizon: int,
    keep: str,
    win_size: int,
    anchor: int,
    agg_op: str,
    out_metric: str,
) -> RelFlowTask:
    tid = f"{split}_late_dedup_win_{idx:02d}"
    oracle = f"""\
def solve(stream, refs):
    return (
        stream
        .drop_late(max_lateness={max_lateness})
        .canonicalize()
        .dedup_within(key=[{entity!r}, "event_id"], horizon={horizon}, keep={keep!r})
        .filter_rows(lambda r: r[{status_col!r}] == {valid_status!r})
        .tumbling_window(
            size={win_size},
            key={entity!r},
            anchor={anchor},
            aggs={{{out_metric!r}: ({agg_op!r}, {metric!r})}},
        )
        .select_sort(
            columns=["window_start", "window_end", {entity!r}, "event_count", {out_metric!r}],
            sort_by=[("window_start", "asc"), ({entity!r}, "asc")],
        )
    )
"""
    spec = (
        f"Task `{tid}` (Late-Arrival Deduped Window Rollup):\n"
        f"Input `stream` schema: `ts` (int), `seq` (int), `ingest_ts` (int), `{entity}` (str), "
        f"`event_id` (str), `{status_col}` (str), `{metric}` (int|float). `refs` is unused.\n"
        f"Requirements:\n"
        f"1. Drop late arrivals in `ingest_ts` arrival order with `max_lateness={max_lateness}` BEFORE canonicalizing.\n"
        f"2. Canonicalize stream order by `(ts, seq)`.\n"
        f"3. Suppress duplicate `({entity!r}, 'event_id')` bursts within `horizon={horizon}` keeping the `{keep}` occurrence.\n"
        f"4. Keep only rows where `{status_col} == {valid_status!r}` (apply AFTER deduplication so invalid retries within the horizon still participate in dedup!).\n"
        f"5. Aggregate into half-open tumbling windows of `size={win_size}` anchored at `anchor={anchor}` grouped by `{entity!r}`, "
        f"computing `{out_metric}` as `{agg_op}` over `{metric!r}`.\n"
        f"6. Return records with exact columns `['window_start', 'window_end', {entity!r}, 'event_count', {out_metric!r}]` "
        f"sorted by `('window_start', 'asc'), ({entity!r}, 'asc')`."
    )

    b0 = anchor + win_size
    raw_traces: list[tuple[str, list[dict[str, Any]]]] = [
        (
            "basic",
            [
                {"ts": anchor + 2, "seq": 1, "ingest_ts": 10, entity: "a1", "event_id": "e1", status_col: valid_status, metric: 12},
                {"ts": anchor + 5, "seq": 2, "ingest_ts": 11, entity: "a1", "event_id": "e2", status_col: valid_status, metric: 8},
                {"ts": b0 + 3, "seq": 3, "ingest_ts": 12, entity: "b2", "event_id": "e3", status_col: valid_status, metric: 20},
            ],
        ),
        (
            "out_of_order_arrival",
            [
                # Arrives first with high ts, setting watermark = (anchor + 2 + max_lateness + 5) - max_lateness = anchor + 7
                {"ts": anchor + max_lateness + 7, "seq": 2, "ingest_ts": 1, entity: "a1", "event_id": "e9", status_col: valid_status, metric: 30},
                # On-time out-of-order (ts == anchor + 7 >= watermark -> KEPT!)
                {"ts": anchor + 7, "seq": 1, "ingest_ts": 2, entity: "a1", "event_id": "e1", status_col: valid_status, metric: 14},
                # Strictly late (ts == anchor + 6 < watermark -> DROPPED!)
                {"ts": anchor + 6, "seq": 0, "ingest_ts": 3, entity: "a1", "event_id": "e0", status_col: valid_status, metric: 99},
            ],
        ),
        (
            "exact_window_and_horizon_boundary",
            [
                {"ts": anchor + 1, "seq": 1, "ingest_ts": 1, entity: "a1", "event_id": "dup1", status_col: valid_status, metric: 10},
                # Exact horizon boundary: ts - (anchor+1) == horizon -> suppressed (or replaces if keep=='last')!
                {"ts": anchor + 1 + horizon, "seq": 2, "ingest_ts": 2, entity: "a1", "event_id": "dup1", status_col: valid_status, metric: 40},
                # Beyond horizon by +1 -> distinct event!
                {"ts": anchor + 2 + 2 * horizon, "seq": 3, "ingest_ts": 3, entity: "a1", "event_id": "dup1", status_col: valid_status, metric: 15},
                # Exact window_end boundary b0 -> belongs to NEXT window [b0, b0 + win_size)!
                {"ts": b0, "seq": 4, "ingest_ts": 4, entity: "a1", "event_id": "edge", status_col: valid_status, metric: 22},
            ],
        ),
        (
            "filter_after_dedup_order_trap",
            [
                # First event is invalid, second within horizon is valid (or vice versa): tests dedup BEFORE filter!
                {"ts": anchor + 2, "seq": 1, "ingest_ts": 1, entity: "x1", "event_id": "k1", status_col: "rejected", metric: 50},
                {"ts": anchor + 2 + max(1, horizon // 2), "seq": 2, "ingest_ts": 2, entity: "x1", "event_id": "k1", status_col: valid_status, metric: 25},
                {"ts": anchor + 3, "seq": 3, "ingest_ts": 3, entity: "x1", "event_id": "k2", status_col: valid_status, metric: 18},
            ],
        ),
        (
            "late_event_does_not_poison_dedup",
            [
                {"ts": anchor + max_lateness + 10, "seq": 1, "ingest_ts": 1, entity: "m1", "event_id": "z9", status_col: valid_status, metric: 11},
                # Late event with id 'd1' at ts=anchor+2 is dropped by drop_late, so it MUST NOT suppress valid 'd1' at anchor+10!
                {"ts": anchor + 2, "seq": 2, "ingest_ts": 2, entity: "m1", "event_id": "d1", status_col: valid_status, metric: 77},
                {"ts": anchor + 10, "seq": 3, "ingest_ts": 3, entity: "m1", "event_id": "d1", status_col: valid_status, metric: 33},
            ],
        ),
        (
            "negative_and_pre_anchor_timestamps",
            [
                {"ts": anchor - 1, "seq": 1, "ingest_ts": 1, entity: "p1", "event_id": "n1", status_col: valid_status, metric: 9},
                {"ts": anchor, "seq": 2, "ingest_ts": 2, entity: "p1", "event_id": "n2", status_col: valid_status, metric: 13},
            ],
        ),
        (
            "multi_entity_interleave",
            [
                {"ts": anchor + 4, "seq": 2, "ingest_ts": 1, entity: "z_ent", "event_id": "i1", status_col: valid_status, metric: 7},
                {"ts": anchor + 1, "seq": 1, "ingest_ts": 2, entity: "a_ent", "event_id": "i1", status_col: valid_status, metric: 19},
                {"ts": anchor + 3, "seq": 3, "ingest_ts": 3, entity: "z_ent", "event_id": "i1", status_col: valid_status, metric: 29},
            ],
        ),
        ("empty_stream", []),
    ]

    traces = [
        MicroTrace(name=nm, events=evs, refs={}, expected=_eval_oracle(oracle, evs, {}))
        for nm, evs in raw_traces
    ]
    return RelFlowTask(
        task_id=tid,
        split=split,
        family="late_dedup_window",
        title=f"Late-filtered dedup ({keep}) + tumbling {agg_op}",
        spec_text=spec,
        traces=traces,
        oracle_code=oracle,
    )


def _build_f2_locf_session(
    idx: int,
    split: str,
    *,
    entity: str,
    state_col: str,
    val_col: str,
    reset_kind: str,
    work_kind: str,
    ttl: int,
    gap: int,
    max_span: int,
    agg_op: str,
    out_col: str,
) -> RelFlowTask:
    tid = f"{split}_locf_session_{idx:02d}"
    oracle = f"""\
def solve(stream, refs):
    return (
        stream
        .canonicalize()
        .impute_locf(
            key={entity!r},
            fields=[{state_col!r}],
            ttl={ttl},
            reset_on=lambda r: r["kind"] == {reset_kind!r},
        )
        .filter_rows(lambda r: r["kind"] == {work_kind!r} and r[{state_col!r}] is not None)
        .derive(weighted=lambda r: r[{val_col!r}] * r[{state_col!r}])
        .sessionize(
            key={entity!r},
            gap={gap},
            max_span={max_span},
            aggs={{{out_col!r}: ({agg_op!r}, "weighted")}},
        )
        .select_sort(
            columns=[{entity!r}, "session_id", "start_ts", "end_ts", "duration", "event_count", {out_col!r}],
            sort_by=[({entity!r}, "asc"), ("session_id", "asc")],
        )
    )
"""
    spec = (
        f"Task `{tid}` (Bounded-LOCF Stateful Session Rollup):\n"
        f"Input `stream` schema: `ts` (int), `seq` (int), `{entity}` (str), `kind` (str), "
        f"`{state_col}` (int|float|None), `{val_col}` (int|float). `refs` is unused.\n"
        f"Requirements:\n"
        f"1. Canonicalize stream order by `(ts, seq)`.\n"
        f"2. Carry forward `{state_col}` per `{entity!r}` via `impute_locf` with `ttl={ttl}` and "
        f"`reset_on` clearing state whenever `row['kind'] == {reset_kind!r}` (MUST impute BEFORE filtering `kind`, "
        f"since beacon/reset events carry `{state_col}` updates!).\n"
        f"3. Filter to rows where `row['kind'] == {work_kind!r}` AND `{state_col}` is not `None`.\n"
        f"4. Compute `weighted = row[{val_col!r}] * row[{state_col!r}]`.\n"
        f"5. Sessionize per `{entity!r}` with inactivity `gap={gap}` and hard session cap `max_span={max_span}`, "
        f"aggregating `{out_col}` as `{agg_op}` over `'weighted'`.\n"
        f"6. Return columns `[{entity!r}, 'session_id', 'start_ts', 'end_ts', 'duration', 'event_count', {out_col!r}]` "
        f"sorted by `({entity!r}, 'asc'), ('session_id', 'asc')`."
    )

    raw_traces: list[tuple[str, list[dict[str, Any]]]] = [
        (
            "basic_beacon_carry",
            [
                {"ts": 10, "seq": 1, entity: "u1", "kind": "beacon", state_col: 3, val_col: 0},
                {"ts": 14, "seq": 2, entity: "u1", "kind": work_kind, state_col: None, val_col: 5},
                {"ts": 14 + gap, "seq": 3, entity: "u1", "kind": work_kind, state_col: None, val_col: 7},
            ],
        ),
        (
            "out_of_order_beacon_and_work",
            [
                {"ts": 15, "seq": 2, entity: "u1", "kind": work_kind, state_col: None, val_col: 4},
                {"ts": 12, "seq": 1, entity: "u1", "kind": "beacon", state_col: 2, val_col: 0},
            ],
        ),
        (
            "ttl_expiry_boundary",
            [
                {"ts": 100, "seq": 1, entity: "u1", "kind": "beacon", state_col: 5, val_col: 0},
                # Exact TTL boundary: ts == 100 + ttl -> still valid!
                {"ts": 100 + ttl, "seq": 2, entity: "u1", "kind": work_kind, state_col: None, val_col: 2},
                # Expired by +1: ts == 100 + ttl + 1 -> None -> filtered out!
                {"ts": 100 + ttl + 1, "seq": 3, entity: "u1", "kind": work_kind, state_col: None, val_col: 99},
            ],
        ),
        (
            "reset_clears_prior_state",
            [
                {"ts": 10, "seq": 1, entity: "u2", "kind": "beacon", state_col: 4, val_col: 0},
                {"ts": 12, "seq": 2, entity: "u2", "kind": work_kind, state_col: None, val_col: 3},
                {"ts": 13, "seq": 3, entity: "u2", "kind": reset_kind, state_col: None, val_col: 0},
                # After reset with None state_col, work row at ts=14 has state_col=None -> excluded!
                {"ts": 14, "seq": 4, entity: "u2", "kind": work_kind, state_col: None, val_col: 50},
                {"ts": 16, "seq": 5, entity: "u2", "kind": "beacon", state_col: 2, val_col: 0},
                {"ts": 18, "seq": 6, entity: "u2", "kind": work_kind, state_col: None, val_col: 6},
            ],
        ),
        (
            "max_span_hard_split_despite_small_gap",
            [
                {"ts": 0, "seq": 1, entity: "u1", "kind": "beacon", state_col: 2, val_col: 0},
                {"ts": 1, "seq": 2, entity: "u1", "kind": work_kind, state_col: 2, val_col: 10},
                {"ts": 1 + gap, "seq": 3, entity: "u1", "kind": work_kind, state_col: 2, val_col: 11},
                # Force span > max_span while consecutive steps stay <= gap
                {"ts": 1 + min(2 * gap, max_span), "seq": 4, entity: "u1", "kind": work_kind, state_col: 2, val_col: 12},
                {"ts": 1 + max_span + 1, "seq": 5, entity: "u1", "kind": work_kind, state_col: 2, val_col: 15},
            ],
        ),
        (
            "gap_strict_inequality",
            [
                {"ts": 20, "seq": 1, entity: "k1", "kind": work_kind, state_col: 3, val_col: 4},
                # delta == gap -> stays in SAME session!
                {"ts": 20 + gap, "seq": 2, entity: "k1", "kind": work_kind, state_col: 3, val_col: 6},
                # delta == gap + 1 -> starts NEW session (session_id=1)!
                {"ts": 20 + 2 * gap + 1, "seq": 3, entity: "k1", "kind": work_kind, state_col: 3, val_col: 8},
            ],
        ),
        (
            "multi_key_isolation",
            [
                {"ts": 5, "seq": 1, entity: "b_user", "kind": "beacon", state_col: 10, val_col: 0},
                {"ts": 6, "seq": 2, entity: "a_user", "kind": work_kind, state_col: None, val_col: 9},
                {"ts": 7, "seq": 3, entity: "b_user", "kind": work_kind, state_col: None, val_col: 3},
            ],
        ),
        ("empty_stream", []),
    ]

    traces = [
        MicroTrace(name=nm, events=evs, refs={}, expected=_eval_oracle(oracle, evs, {}))
        for nm, evs in raw_traces
    ]
    return RelFlowTask(
        task_id=tid,
        split=split,
        family="locf_session_metrics",
        title=f"TTL-LOCF + sessionize ({agg_op})",
        spec_text=spec,
        traces=traces,
        oracle_code=oracle,
    )


def _build_f3_causal_asof_rank(
    idx: int,
    split: str,
    *,
    key_col: str,
    group_col: str,
    left_val: str,
    ref_name: str,
    ref_val: str,
    joined_col: str,
    max_staleness: int,
    allow_exact: bool,
    default_ref: float | None,
    drop_unmatched: bool,
    rank_mode: str,
    top_k: int,
) -> RelFlowTask:
    tid = f"{split}_causal_asof_rank_{idx:02d}"
    defs_expr = "{}" if drop_unmatched else f"{{{joined_col!r}: {default_ref!r}}}"
    causality_desc = (
        "inclusive causal match (`right_ts <= left_ts`, `allow_exact=True`)"
        if allow_exact
        else "STRICT prior causal match (`right_ts < left_ts`, `allow_exact=False` — same-timestamp ref rows MUST NOT match)"
    )
    unmatched_desc = (
        "drop unmatched events (`drop_unmatched=True`)"
        if drop_unmatched
        else f"keep unmatched events using fallback `{joined_col}={default_ref!r}` (`drop_unmatched=False`)"
    )

    oracle = f"""\
def solve(stream, refs):
    return (
        stream
        .canonicalize()
        .asof_join(
            refs[{ref_name!r}],
            key={key_col!r},
            fields={{{joined_col!r}: {ref_val!r}}},
            max_staleness={max_staleness},
            allow_exact={allow_exact!r},
            defaults={defs_expr},
            drop_unmatched={drop_unmatched!r},
        )
        .derive(net_score=lambda r: round(r[{left_val!r}] - r[{joined_col!r}], 4))
        .rank_per_key(
            key={group_col!r},
            order_by="net_score",
            descending=True,
            mode={rank_mode!r},
            rank_field="rk",
            top_k={top_k},
        )
        .select_sort(
            columns=[{group_col!r}, "rk", "ts", {key_col!r}, "net_score"],
            sort_by=[({group_col!r}, "asc"), ("rk", "asc"), ("ts", "asc"), ({key_col!r}, "asc")],
        )
    )
"""
    spec = (
        f"Task `{tid}` (Causal Point-in-Time Enrichment & Partition Ranking):\n"
        f"Input `stream` schema: `ts` (int), `seq` (int), `{key_col}` (str), `{group_col}` (str), `{left_val}` (float).\n"
        f"Reference `refs[{ref_name!r}]` schema: `ts` (int), `seq` (int), `{key_col}` (str), `{ref_val}` (float).\n"
        f"Requirements:\n"
        f"1. Canonicalize `stream` by `(ts, seq)`.\n"
        f"2. Enrich from `refs[{ref_name!r}]` on `{key_col!r}` copying `{ref_val!r}` into `{joined_col!r}` with "
        f"{causality_desc} and `max_staleness={max_staleness}`; {unmatched_desc}.\n"
        f"3. Derive `net_score = round(row[{left_val!r}] - row[{joined_col!r}], 4)`.\n"
        f"4. Rank within `{group_col!r}` by `'net_score'` descending using `mode={rank_mode!r}` into `'rk'`, keeping `top_k={top_k}`.\n"
        f"5. Return columns `[{group_col!r}, 'rk', 'ts', {key_col!r}, 'net_score']` sorted by "
        f"`({group_col!r}, 'asc'), ('rk', 'asc'), ('ts', 'asc'), ({key_col!r}, 'asc')`."
    )

    raw_traces: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]] = [
        (
            "exact_timestamp_causality_trap",
            [
                {"ts": 20, "seq": 1, key_col: "symA", group_col: "desk1", left_val: 105.0},
                {"ts": 25, "seq": 2, key_col: "symB", group_col: "desk1", left_val: 55.0},
            ],
            [
                {"ts": 15, "seq": 1, key_col: "symA", ref_val: 100.0},
                # Exact timestamp ts=20: matches ONLY if allow_exact=True!
                {"ts": 20, "seq": 2, key_col: "symA", ref_val: 103.0},
                {"ts": 24, "seq": 3, key_col: "symB", ref_val: 50.0},
            ],
        ),
        (
            "staleness_boundary_and_unmatched",
            [
                # age == max_staleness -> valid!
                {"ts": 10 + max_staleness, "seq": 1, key_col: "symA", group_col: "desk1", left_val: 40.0},
                # age == max_staleness + 1 -> stale/unmatched!
                {"ts": 10 + max_staleness + 1, "seq": 2, key_col: "symA", group_col: "desk1", left_val: 45.0},
                {"ts": 12, "seq": 3, key_col: "sym_missing", group_col: "desk1", left_val: 30.0},
            ],
            [
                {"ts": 10, "seq": 1, key_col: "symA", ref_val: 20.0},
            ],
        ),
        (
            "tie_breaking_rank_modes",
            [
                # Two tied net_scores = 10.0, followed by net_score = 8.0 -> tests dense (1,1,2) vs competition (1,1,3) vs row_number (1,2,3)!
                {"ts": 30, "seq": 2, key_col: "symB", group_col: "g1", left_val: 20.0},
                {"ts": 20, "seq": 1, key_col: "symA", group_col: "g1", left_val: 20.0},
                {"ts": 35, "seq": 3, key_col: "symC", group_col: "g1", left_val: 18.0},
                {"ts": 40, "seq": 4, key_col: "symD", group_col: "g1", left_val: 15.0},
            ],
            [
                {"ts": 10, "seq": 1, key_col: "symA", ref_val: 10.0},
                {"ts": 10, "seq": 2, key_col: "symB", ref_val: 10.0},
                {"ts": 10, "seq": 3, key_col: "symC", ref_val: 10.0},
                {"ts": 10, "seq": 4, key_col: "symD", ref_val: 10.0},
            ],
        ),
        (
            "out_of_order_both_sides",
            [
                {"ts": 50, "seq": 2, key_col: "symA", group_col: "g2", left_val: 80.0},
                {"ts": 42, "seq": 1, key_col: "symA", group_col: "g2", left_val: 75.0},
            ],
            [
                {"ts": 48, "seq": 2, key_col: "symA", ref_val: 70.0},
                {"ts": 40, "seq": 1, key_col: "symA", ref_val: 60.0},
            ],
        ),
        (
            "future_ref_must_not_leak",
            [
                {"ts": 15, "seq": 1, key_col: "symA", group_col: "g1", left_val: 50.0},
            ],
            [
                {"ts": 16, "seq": 1, key_col: "symA", ref_val: 49.0},
            ],
        ),
        (
            "same_ts_seq_tie_on_ref",
            [
                {"ts": 25, "seq": 1, key_col: "symA", group_col: "g1", left_val: 30.0},
            ],
            [
                {"ts": 20, "seq": 1, key_col: "symA", ref_val: 10.0},
                {"ts": 20, "seq": 2, key_col: "symA", ref_val: 15.0},
            ],
        ),
        (
            "multi_partition_groups",
            [
                {"ts": 20, "seq": 1, key_col: "symA", group_col: "alpha", left_val: 25.0},
                {"ts": 21, "seq": 2, key_col: "symA", group_col: "beta", left_val: 22.0},
                {"ts": 22, "seq": 3, key_col: "symA", group_col: "alpha", left_val: 29.0},
            ],
            [{"ts": 15, "seq": 1, key_col: "symA", ref_val: 20.0}],
        ),
        ("empty_stream", [], [{"ts": 10, "seq": 1, key_col: "symA", ref_val: 5.0}]),
    ]

    traces = [
        MicroTrace(
            name=nm,
            events=evs,
            refs={ref_name: r_evs},
            expected=_eval_oracle(oracle, evs, {ref_name: r_evs}),
        )
        for nm, evs, r_evs in raw_traces
    ]
    return RelFlowTask(
        task_id=tid,
        split=split,
        family="causal_asof_enrichment",
        title=f"Causal asof ({'<= ' if allow_exact else '<'}) + {rank_mode} top-{top_k}",
        spec_text=spec,
        traces=traces,
        oracle_code=oracle,
    )


def _build_f4_cep_pattern(
    idx: int,
    split: str,
    *,
    key_col: str,
    stage_col: str,
    s1_tag: str,
    s2_tag: str,
    abort_tag: str,
    amt_col: str,
    max_span: int,
    contiguous: bool,
    min_s2_amt: int,
) -> RelFlowTask:
    tid = f"{split}_cep_pattern_{idx:02d}"
    oracle = f"""\
def solve(stream, refs):
    return (
        stream
        .canonicalize()
        .cep_sequence(
            key={key_col!r},
            steps=[
                ("init", lambda r: r[{stage_col!r}] == {s1_tag!r}),
                ("confirm", lambda r: r[{stage_col!r}] == {s2_tag!r} and r[{amt_col!r}] >= {min_s2_amt}),
            ],
            max_span={max_span},
            contiguous={contiguous!r},
            abort_on=lambda r: r[{stage_col!r}] == {abort_tag!r},
        )
        .derive(
            init_amt=lambda r: r["step_rows"]["init"][{amt_col!r}],
            confirm_amt=lambda r: r["step_rows"]["confirm"][{amt_col!r}],
            delta_amt=lambda r: r["step_rows"]["confirm"][{amt_col!r}] - r["step_rows"]["init"][{amt_col!r}],
        )
        .select_sort(
            columns=[{key_col!r}, "start_ts", "match_ts", "span", "init_amt", "confirm_amt", "delta_amt"],
            sort_by=[("match_ts", "asc"), ({key_col!r}, "asc")],
        )
    )
"""
    contig_desc = (
        "strictly contiguous per key (`contiguous=True` — any intervening non-matching event for that key invalidates the open attempt)"
        if contiguous
        else "skip-past-irrelevant events (`contiguous=False` — unrelated intermediate events do not break an open attempt unless they trigger `abort_on`)"
    )
    spec = (
        f"Task `{tid}` (CEP Two-Step Sequence Detection with Abort):\n"
        f"Input `stream` schema: `ts` (int), `seq` (int), `{key_col}` (str), `{stage_col}` (str), `{amt_col}` (int). `refs` is unused.\n"
        f"Requirements:\n"
        f"1. Canonicalize `stream` by `(ts, seq)`.\n"
        f"2. Run `cep_sequence` per `{key_col!r}` with `max_span={max_span}`, {contig_desc}, and `abort_on` clearing open matches when `{stage_col} == {abort_tag!r}`:\n"
        f"   - Step `'init'`: `row[{stage_col!r}] == {s1_tag!r}`\n"
        f"   - Step `'confirm'`: `row[{stage_col!r}] == {s2_tag!r} and row[{amt_col!r}] >= {min_s2_amt}`\n"
        f"3. From each match's `step_rows`, derive `init_amt`, `confirm_amt`, and `delta_amt = confirm_amt - init_amt`.\n"
        f"4. Return columns `[{key_col!r}, 'start_ts', 'match_ts', 'span', 'init_amt', 'confirm_amt', 'delta_amt']` "
        f"sorted by `('match_ts', 'asc'), ({key_col!r}, 'asc')`."
    )

    raw_traces: list[tuple[str, list[dict[str, Any]]]] = [
        (
            "basic_match",
            [
                {"ts": 10, "seq": 1, key_col: "acct1", stage_col: s1_tag, amt_col: 20},
                {"ts": 10 + max_span // 2, "seq": 2, key_col: "acct1", stage_col: s2_tag, amt_col: min_s2_amt + 15},
            ],
        ),
        (
            "intervening_noise_contiguous_test",
            [
                {"ts": 10, "seq": 1, key_col: "acct1", stage_col: s1_tag, amt_col: 10},
                {"ts": 12, "seq": 2, key_col: "acct1", stage_col: "heartbeat", amt_col: 0},
                {"ts": 14, "seq": 3, key_col: "acct1", stage_col: s2_tag, amt_col: min_s2_amt + 5},
            ],
        ),
        (
            "abort_cancels_open_sequence",
            [
                {"ts": 10, "seq": 1, key_col: "acct1", stage_col: s1_tag, amt_col: 15},
                {"ts": 11, "seq": 2, key_col: "acct1", stage_col: abort_tag, amt_col: 0},
                {"ts": 12, "seq": 3, key_col: "acct1", stage_col: s2_tag, amt_col: min_s2_amt + 20},
                # Fresh sequence after abort succeeds!
                {"ts": 20, "seq": 4, key_col: "acct1", stage_col: s1_tag, amt_col: 30},
                {"ts": 22, "seq": 5, key_col: "acct1", stage_col: s2_tag, amt_col: min_s2_amt + 40},
            ],
        ),
        (
            "max_span_boundary",
            [
                {"ts": 100, "seq": 1, key_col: "k1", stage_col: s1_tag, amt_col: 5},
                # Exceeds max_span by +1 -> does NOT match!
                {"ts": 100 + max_span + 1, "seq": 2, key_col: "k1", stage_col: s2_tag, amt_col: min_s2_amt + 10},
                {"ts": 200, "seq": 3, key_col: "k1", stage_col: s1_tag, amt_col: 8},
                # Exact max_span -> matches!
                {"ts": 200 + max_span, "seq": 4, key_col: "k1", stage_col: s2_tag, amt_col: min_s2_amt + 10},
            ],
        ),
        (
            "non_overlapping_consumption",
            [
                {"ts": 10, "seq": 1, key_col: "k1", stage_col: s1_tag, amt_col: 10},
                {"ts": 11, "seq": 2, key_col: "k1", stage_col: s1_tag, amt_col: 12},
                # Consumes earliest s1 (ts=10) and clears ts=11 partial match!
                {"ts": 12, "seq": 3, key_col: "k1", stage_col: s2_tag, amt_col: min_s2_amt + 5},
                # Second s2 at ts=13 has no open s1 left!
                {"ts": 13, "seq": 4, key_col: "k1", stage_col: s2_tag, amt_col: min_s2_amt + 9},
            ],
        ),
        (
            "out_of_order_and_below_threshold_s2",
            [
                {"ts": 15, "seq": 2, key_col: "k2", stage_col: s2_tag, amt_col: min_s2_amt - 1},
                {"ts": 12, "seq": 1, key_col: "k2", stage_col: s1_tag, amt_col: 10},
                {"ts": 16, "seq": 3, key_col: "k2", stage_col: s2_tag, amt_col: min_s2_amt},
            ],
        ),
        (
            "interleaved_keys_do_not_interfere",
            [
                {"ts": 10, "seq": 1, key_col: "kA", stage_col: s1_tag, amt_col: 11},
                {"ts": 11, "seq": 2, key_col: "kB", stage_col: abort_tag, amt_col: 0},
                {"ts": 12, "seq": 3, key_col: "kA", stage_col: s2_tag, amt_col: min_s2_amt + 3},
            ],
        ),
        ("empty_stream", []),
    ]

    traces = [
        MicroTrace(name=nm, events=evs, refs={}, expected=_eval_oracle(oracle, evs, {}))
        for nm, evs in raw_traces
    ]
    return RelFlowTask(
        task_id=tid,
        split=split,
        family="cep_pattern_analytics",
        title=f"CEP ({'contiguous' if contiguous else 'relaxed'}) + step delta",
        spec_text=spec,
        traces=traces,
        oracle_code=oracle,
    )


def _build_f5_window_cohort_rank(
    idx: int,
    split: str,
    *,
    cohort_col: str,
    member_col: str,
    val_col: str,
    flag_col: str,
    win_size: int,
    anchor: int,
    agg_op: str,
    metric_out: str,
    rank_mode: str,
    top_k: int,
    descending: bool,
) -> RelFlowTask:
    tid = f"{split}_win_cohort_rank_{idx:02d}"
    oracle = f"""\
def solve(stream, refs):
    return (
        stream
        .canonicalize()
        .filter_rows(lambda r: not r[{flag_col!r}])
        .tumbling_window(
            size={win_size},
            key=[{cohort_col!r}, {member_col!r}],
            anchor={anchor},
            aggs={{{metric_out!r}: ({agg_op!r}, {val_col!r})}},
        )
        .rank_per_key(
            key=["window_start", {cohort_col!r}],
            order_by={metric_out!r},
            descending={descending!r},
            mode={rank_mode!r},
            rank_field="cohort_rank",
            top_k={top_k},
        )
        .select_sort(
            columns=["window_start", {cohort_col!r}, "cohort_rank", {member_col!r}, {metric_out!r}],
            sort_by=[("window_start", "asc"), ({cohort_col!r}, "asc"), ("cohort_rank", "asc"), ({member_col!r}, "asc")],
        )
    )
"""
    dir_str = "descending (highest first)" if descending else "ascending (lowest first)"
    spec = (
        f"Task `{tid}` (Windowed Multi-Key Cohort Leaderboard):\n"
        f"Input `stream` schema: `ts` (int), `seq` (int), `{cohort_col}` (str), `{member_col}` (str), "
        f"`{val_col}` (int|float), `{flag_col}` (bool). `refs` is unused.\n"
        f"Requirements:\n"
        f"1. Canonicalize `stream` by `(ts, seq)` and filter out rows where `{flag_col}` is truthy.\n"
        f"2. Aggregate into tumbling windows of `size={win_size}`, `anchor={anchor}` grouped by `[{cohort_col!r}, {member_col!r}]`, "
        f"computing `{metric_out}` as `{agg_op}` of `{val_col!r}`.\n"
        f"3. Within each `['window_start', {cohort_col!r}]` partition, rank members by `{metric_out!r}` {dir_str} "
        f"using `mode={rank_mode!r}` into `'cohort_rank'`, keeping `top_k={top_k}`.\n"
        f"4. Return columns `['window_start', {cohort_col!r}, 'cohort_rank', {member_col!r}, {metric_out!r}]` "
        f"sorted by `('window_start', 'asc'), ({cohort_col!r}, 'asc'), ('cohort_rank', 'asc'), ({member_col!r}, 'asc')`."
    )

    b0 = anchor + win_size
    raw_traces: list[tuple[str, list[dict[str, Any]]]] = [
        (
            "basic_leaderboard",
            [
                {"ts": anchor + 1, "seq": 1, cohort_col: "us", member_col: "m1", val_col: 10, flag_col: False},
                {"ts": anchor + 3, "seq": 2, cohort_col: "us", member_col: "m1", val_col: 20, flag_col: False},
                {"ts": anchor + 2, "seq": 3, cohort_col: "us", member_col: "m2", val_col: 25, flag_col: False},
                {"ts": anchor + 4, "seq": 4, cohort_col: "us", member_col: "m3", val_col: 15, flag_col: False},
            ],
        ),
        (
            "ties_and_rank_mode",
            [
                {"ts": anchor + 2, "seq": 1, cohort_col: "eu", member_col: "b_mem", val_col: 50, flag_col: False},
                {"ts": anchor + 5, "seq": 2, cohort_col: "eu", member_col: "a_mem", val_col: 50, flag_col: False},
                {"ts": anchor + 6, "seq": 3, cohort_col: "eu", member_col: "c_mem", val_col: 30, flag_col: False},
                {"ts": anchor + 7, "seq": 4, cohort_col: "eu", member_col: "d_mem", val_col: 10, flag_col: False},
            ],
        ),
        (
            "flagged_rows_excluded",
            [
                {"ts": anchor + 1, "seq": 1, cohort_col: "us", member_col: "m1", val_col: 999, flag_col: True},
                {"ts": anchor + 2, "seq": 2, cohort_col: "us", member_col: "m2", val_col: 12, flag_col: False},
            ],
        ),
        (
            "window_boundary_partition_independence",
            [
                # Ranking must partition by ['window_start', cohort_col], NOT just cohort_col across all windows!
                {"ts": anchor + win_size - 1, "seq": 1, cohort_col: "us", member_col: "m1", val_col: 100, flag_col: False},
                {"ts": b0, "seq": 2, cohort_col: "us", member_col: "m2", val_col: 5, flag_col: False},
                {"ts": b0 + 1, "seq": 3, cohort_col: "us", member_col: "m3", val_col: 8, flag_col: False},
            ],
        ),
        (
            "multi_cohort_same_window",
            [
                {"ts": anchor + 2, "seq": 1, cohort_col: "apac", member_col: "x1", val_col: 11, flag_col: False},
                {"ts": anchor + 2, "seq": 2, cohort_col: "emea", member_col: "y1", val_col: 99, flag_col: False},
                {"ts": anchor + 3, "seq": 3, cohort_col: "apac", member_col: "x2", val_col: 22, flag_col: False},
            ],
        ),
        (
            "out_of_order_first_last_agg",
            [
                {"ts": anchor + 8, "seq": 2, cohort_col: "us", member_col: "m1", val_col: 40, flag_col: False},
                {"ts": anchor + 1, "seq": 1, cohort_col: "us", member_col: "m1", val_col: 10, flag_col: False},
                {"ts": anchor + 4, "seq": 3, cohort_col: "us", member_col: "m2", val_col: 25, flag_col: False},
            ],
        ),
        (
            "pre_anchor_window",
            [
                {"ts": anchor - 2, "seq": 1, cohort_col: "us", member_col: "m9", val_col: 17, flag_col: False},
            ],
        ),
        ("empty_stream", []),
    ]

    traces = [
        MicroTrace(name=nm, events=evs, refs={}, expected=_eval_oracle(oracle, evs, {}))
        for nm, evs in raw_traces
    ]
    return RelFlowTask(
        task_id=tid,
        split=split,
        family="windowed_cohort_ranking",
        title=f"Window ({agg_op}) + per-window {rank_mode} rank",
        spec_text=spec,
        traces=traces,
        oracle_code=oracle,
    )


# ============================================================================
# OOD Higher-Order 3-to-4 Stage Compositional Families (NEVER in `train`!)
# ============================================================================


def _build_ood1_session_asof_rank(
    idx: int,
    *,
    entity: str,
    region_col: str,
    amt_col: str,
    max_lateness: int,
    dedup_h: int,
    gap: int,
    max_span: int,
    ref_name: str,
    rate_col: str,
    allow_exact: bool,
    staleness: int,
    top_k: int,
) -> RelFlowTask:
    """OOD Family 1 (4-stage): drop_late -> canonicalize -> dedup -> sessionize -> asof_join(at start_ts!) -> rank."""
    tid = f"val_ood_session_asof_rank_{idx:02d}"
    oracle = f"""\
def solve(stream, refs):
    return (
        stream
        .drop_late(max_lateness={max_lateness})
        .canonicalize()
        .dedup_within(key=[{entity!r}, "tx_id"], horizon={dedup_h}, keep="first")
        .sessionize(
            key={entity!r},
            gap={gap},
            max_span={max_span},
            aggs={{"gross": ("sum", {amt_col!r}), {region_col!r}: ("first", {region_col!r})}},
        )
        .asof_join(
            refs[{ref_name!r}],
            key={entity!r},
            fields={{"mult": {rate_col!r}}},
            max_staleness={staleness},
            allow_exact={allow_exact!r},
            defaults={{"mult": 1.0}},
            drop_unmatched=False,
        )
        .derive(billed=lambda r: round(r["gross"] * r["mult"], 4))
        .rank_per_key(
            key={region_col!r},
            order_by="billed",
            descending=True,
            mode="dense",
            rank_field="rk",
            top_k={top_k},
        )
        .select_sort(
            columns=[{region_col!r}, "rk", {entity!r}, "session_id", "start_ts", "billed"],
            sort_by=[({region_col!r}, "asc"), ("rk", "asc"), ("start_ts", "asc"), ({entity!r}, "asc")],
        )
    )
"""
    causality = "inclusive (`allow_exact=True`)" if allow_exact else "strictly prior (`allow_exact=False`)"
    spec = (
        f"Task `{tid}` (End-to-End Sessionized Point-in-Time Billing Leaderboard):\n"
        f"Input `stream`: `ts` (int), `seq` (int), `ingest_ts` (int), `{entity}` (str), `tx_id` (str), `{region_col}` (str), `{amt_col}` (float).\n"
        f"Reference `refs[{ref_name!r}]`: `ts` (int), `seq` (int), `{entity}` (str), `{rate_col}` (float).\n"
        f"Requirements:\n"
        f"1. Drop late events (`max_lateness={max_lateness}`), canonicalize, and deduplicate `[{entity!r}, 'tx_id']` within `horizon={dedup_h}` (`keep='first'`).\n"
        f"2. Sessionize per `{entity!r}` (`gap={gap}`, `max_span={max_span}`), aggregating `'gross'` = `('sum', {amt_col!r})` and `{region_col!r}` = `('first', {region_col!r})`.\n"
        f"3. Enrich each session AT ITS `start_ts` via `asof_join` against `refs[{ref_name!r}]` on `{entity!r}`, mapping `{rate_col!r}` -> `'mult'` "
        f"with {causality}, `max_staleness={staleness}`, and fallback `defaults={{'mult': 1.0}}`.\n"
        f"4. Derive `billed = round(row['gross'] * row['mult'], 4)` and rank sessions per `{region_col!r}` (`order_by='billed'`, descending, `mode='dense'`, `rank_field='rk'`, `top_k={top_k}`).\n"
        f"5. Return `[{region_col!r}, 'rk', {entity!r}, 'session_id', 'start_ts', 'billed']` sorted by `({region_col!r}, 'asc'), ('rk', 'asc'), ('start_ts', 'asc'), ({entity!r}, 'asc')`."
    )

    raw_traces: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]] = [
        (
            "session_start_asof_causality",
            [
                {"ts": 20, "seq": 1, "ingest_ts": 1, entity: "c1", "tx_id": "t1", region_col: "na", amt_col: 10.0},
                {"ts": 20 + gap - 1, "seq": 2, "ingest_ts": 2, entity: "c1", "tx_id": "t2", region_col: "na", amt_col: 15.0},
                {"ts": 20 + 2 * gap + 5, "seq": 3, "ingest_ts": 3, entity: "c1", "tx_id": "t3", region_col: "na", amt_col: 20.0},
            ],
            [
                {"ts": 18, "seq": 1, entity: "c1", rate_col: 1.5},
                # Exact match at session 0 start_ts=20: tests allow_exact! Also mid-session ts=21 MUST NOT apply to session 0 (which joins at start_ts=20), only session 1!
                {"ts": 20, "seq": 2, entity: "c1", rate_col: 2.0},
                {"ts": 21, "seq": 3, entity: "c1", rate_col: 3.0},
            ],
        ),
        (
            "late_and_dup_before_session",
            [
                {"ts": 50 + max_lateness, "seq": 1, "ingest_ts": 1, entity: "c1", "tx_id": "t9", region_col: "eu", amt_col: 10.0},
                # Late -> dropped!
                {"ts": 40, "seq": 2, "ingest_ts": 2, entity: "c1", "tx_id": "t0", region_col: "eu", amt_col: 99.0},
                # On time + duplicate tx_id within dedup_h
                {"ts": 51, "seq": 3, "ingest_ts": 3, entity: "c1", "tx_id": "t9", region_col: "eu", amt_col: 10.0},
                {"ts": 50 + max_lateness + 1, "seq": 4, "ingest_ts": 4, entity: "c1", "tx_id": "t9", region_col: "eu", amt_col: 10.0},
            ],
            [{"ts": 48, "seq": 1, entity: "c1", rate_col: 2.0}],
        ),
        (
            "stale_rate_falls_back_to_default",
            [
                {"ts": 100, "seq": 1, "ingest_ts": 1, entity: "c2", "tx_id": "x1", region_col: "na", amt_col: 30.0},
            ],
            [{"ts": 100 - staleness - 1, "seq": 1, entity: "c2", rate_col: 5.0}],
        ),
        (
            "max_span_splits_session_changing_rate",
            [
                {"ts": 10, "seq": 1, "ingest_ts": 1, entity: "c1", "tx_id": "a", region_col: "na", amt_col: 10.0},
                {"ts": 10 + gap, "seq": 2, "ingest_ts": 2, entity: "c1", "tx_id": "b", region_col: "na", amt_col: 10.0},
                {"ts": 10 + max_span + 1, "seq": 3, "ingest_ts": 3, entity: "c1", "tx_id": "c", region_col: "na", amt_col: 10.0},
            ],
            [
                {"ts": 9, "seq": 1, entity: "c1", rate_col: 1.2},
                {"ts": 10 + max_span, "seq": 2, entity: "c1", rate_col: 2.5},
            ],
        ),
        (
            "multi_region_dense_rank",
            [
                {"ts": 10, "seq": 1, "ingest_ts": 1, entity: "c1", "tx_id": "1", region_col: "apac", amt_col: 20.0},
                {"ts": 11, "seq": 2, "ingest_ts": 2, entity: "c2", "tx_id": "2", region_col: "apac", amt_col: 20.0},
                {"ts": 12, "seq": 3, "ingest_ts": 3, entity: "c3", "tx_id": "3", region_col: "apac", amt_col: 10.0},
                {"ts": 13, "seq": 4, "ingest_ts": 4, entity: "c4", "tx_id": "4", region_col: "eu", amt_col: 5.0},
            ],
            [],
        ),
        ("out_of_order_events", [
            {"ts": 22, "seq": 2, "ingest_ts": 1, entity: "c1", "tx_id": "b", region_col: "na", amt_col: 8.0},
            {"ts": 20, "seq": 1, "ingest_ts": 2, entity: "c1", "tx_id": "a", region_col: "na", amt_col: 12.0},
        ], [{"ts": 19, "seq": 1, entity: "c1", rate_col: 1.5}]),
        ("unmatched_entity", [
            {"ts": 15, "seq": 1, "ingest_ts": 1, entity: "unknown", "tx_id": "u1", region_col: "na", amt_col: 14.0},
        ], [{"ts": 10, "seq": 1, entity: "other", rate_col: 9.0}]),
        ("empty_stream", [], [{"ts": 1, "seq": 1, entity: "c1", rate_col: 2.0}]),
    ]

    traces = [
        MicroTrace(name=nm, events=evs, refs={ref_name: r_evs}, expected=_eval_oracle(oracle, evs, {ref_name: r_evs}))
        for nm, evs, r_evs in raw_traces
    ]
    return RelFlowTask(
        task_id=tid,
        split="val_ood",
        family="ood_session_asof_rank",
        title="OOD 4-stage: Late+Dedup -> Sessionize -> AsOf(start_ts) -> Rank",
        spec_text=spec,
        traces=traces,
        oracle_code=oracle,
    )


def _build_ood2_locf_cep_window(
    idx: int,
    *,
    dev_col: str,
    zone_col: str,
    mode_col: str,
    active_mode: str,
    ttl: int,
    reset_ev: str,
    trig_ev: str,
    fault_ev: str,
    cep_span: int,
    win_size: int,
    anchor: int,
) -> RelFlowTask:
    """OOD Family 2 (3-stage): canonicalize -> impute_locf -> cep_sequence(predicates use LOCF state!) -> tumbling_window."""
    tid = f"val_ood_locf_cep_win_{idx:02d}"
    oracle = f"""\
def solve(stream, refs):
    return (
        stream
        .canonicalize()
        .impute_locf(
            key={dev_col!r},
            fields=[{mode_col!r}, {zone_col!r}],
            ttl={ttl},
            reset_on=lambda r: r["ev"] == {reset_ev!r},
        )
        .cep_sequence(
            key={dev_col!r},
            steps=[
                ("arm", lambda r: r["ev"] == {trig_ev!r} and r[{mode_col!r}] == {active_mode!r}),
                ("trip", lambda r: r["ev"] == {fault_ev!r} and r[{mode_col!r}] == {active_mode!r}),
            ],
            max_span={cep_span},
            contiguous=False,
            abort_on=lambda r: r["ev"] == {reset_ev!r},
        )
        .derive(
            {zone_col}=lambda r: r["step_rows"]["trip"][{zone_col!r}],
            severity=lambda r: r["step_rows"]["trip"]["val"] - r["step_rows"]["arm"]["val"],
        )
        .tumbling_window(
            size={win_size},
            key={zone_col!r},
            anchor={anchor},
            aggs={{"max_severity": ("max", "severity"), "total_span": ("sum", "span")}},
        )
        .select_sort(
            columns=["window_start", "window_end", {zone_col!r}, "event_count", "max_severity", "total_span"],
            sort_by=[("window_start", "asc"), ({zone_col!r}, "asc")],
        )
    )
"""
    spec = (
        f"Task `{tid}` (Stateful LOCF-Gated CEP Incident Windowing):\n"
        f"Input `stream`: `ts` (int), `seq` (int), `{dev_col}` (str), `ev` (str), `{mode_col}` (str|None), `{zone_col}` (str|None), `val` (int). `refs` unused.\n"
        f"Requirements:\n"
        f"1. Canonicalize `stream` and run `impute_locf` per `{dev_col!r}` over `[{mode_col!r}, {zone_col!r}]` with `ttl={ttl}` and `reset_on=lambda r: r['ev'] == {reset_ev!r}`.\n"
        f"2. Detect non-overlapping 2-step `cep_sequence` per `{dev_col!r}` (`max_span={cep_span}`, `contiguous=False`, `abort_on=lambda r: r['ev'] == {reset_ev!r}`):\n"
        f"   - `'arm'`: `r['ev'] == {trig_ev!r} and r[{mode_col!r}] == {active_mode!r}`\n"
        f"   - `'trip'`: `r['ev'] == {fault_ev!r} and r[{mode_col!r}] == {active_mode!r}`\n"
        f"3. Derive `{zone_col}` from `step_rows['trip'][{zone_col!r}]` and `severity = step_rows['trip']['val'] - step_rows['arm']['val']`.\n"
        f"4. Roll up matches into tumbling windows (note: `cep_sequence` sets stream timestamp to `'match_ts'`!) of `size={win_size}`, `anchor={anchor}` grouped by `{zone_col!r}`, "
        f"computing `'max_severity': ('max', 'severity')` and `'total_span': ('sum', 'span')`.\n"
        f"5. Return `['window_start', 'window_end', {zone_col!r}, 'event_count', 'max_severity', 'total_span']` sorted by `('window_start', 'asc'), ({zone_col!r}, 'asc')`."
    )

    raw_traces: list[tuple[str, list[dict[str, Any]]]] = [
        (
            "imputed_state_enables_cep",
            [
                {"ts": anchor + 1, "seq": 1, dev_col: "d1", "ev": "cfg", mode_col: active_mode, zone_col: "zA", "val": 0},
                {"ts": anchor + 3, "seq": 2, dev_col: "d1", "ev": trig_ev, mode_col: None, zone_col: None, "val": 10},
                {"ts": anchor + 6, "seq": 3, dev_col: "d1", "ev": fault_ev, mode_col: None, zone_col: None, "val": 28},
            ],
        ),
        (
            "ttl_expiry_blocks_trip",
            [
                {"ts": anchor + 1, "seq": 1, dev_col: "d1", "ev": "cfg", mode_col: active_mode, zone_col: "zA", "val": 0},
                {"ts": anchor + 2, "seq": 2, dev_col: "d1", "ev": trig_ev, mode_col: None, zone_col: None, "val": 5},
                # TTL expired before fault_ev -> mode_col is None != active_mode!
                {"ts": anchor + 2 + ttl, "seq": 3, dev_col: "d1", "ev": fault_ev, mode_col: None, zone_col: None, "val": 50},
            ],
        ),
        (
            "reset_aborts_both_locf_and_cep",
            [
                {"ts": anchor + 1, "seq": 1, dev_col: "d1", "ev": "cfg", mode_col: active_mode, zone_col: "zA", "val": 0},
                {"ts": anchor + 2, "seq": 2, dev_col: "d1", "ev": trig_ev, mode_col: None, zone_col: None, "val": 5},
                {"ts": anchor + 3, "seq": 3, dev_col: "d1", "ev": reset_ev, mode_col: None, zone_col: None, "val": 0},
                {"ts": anchor + 4, "seq": 4, dev_col: "d1", "ev": fault_ev, mode_col: active_mode, zone_col: "zA", "val": 40},
            ],
        ),
        (
            "windowed_by_match_ts_not_start_ts",
            [
                # arm in window 0, trip in window 1 (within cep_span): match belongs to window 1 because cep_sequence ts_field is match_ts!
                {"ts": anchor + win_size - 2, "seq": 1, dev_col: "d1", "ev": trig_ev, mode_col: active_mode, zone_col: "zB", "val": 10},
                {"ts": anchor + win_size + 1, "seq": 2, dev_col: "d1", "ev": fault_ev, mode_col: None, zone_col: None, "val": 25},
            ],
        ),
        (
            "multi_device_same_zone_aggregation",
            [
                {"ts": anchor + 2, "seq": 1, dev_col: "d1", "ev": trig_ev, mode_col: active_mode, zone_col: "zA", "val": 10},
                {"ts": anchor + 5, "seq": 2, dev_col: "d1", "ev": fault_ev, mode_col: None, zone_col: None, "val": 22},
                {"ts": anchor + 3, "seq": 3, dev_col: "d2", "ev": trig_ev, mode_col: active_mode, zone_col: "zA", "val": 4},
                {"ts": anchor + 7, "seq": 4, dev_col: "d2", "ev": fault_ev, mode_col: None, zone_col: None, "val": 30},
            ],
        ),
        (
            "inactive_mode_ignored",
            [
                {"ts": anchor + 1, "seq": 1, dev_col: "d1", "ev": "cfg", mode_col: "maintenance", zone_col: "zA", "val": 0},
                {"ts": anchor + 2, "seq": 2, dev_col: "d1", "ev": trig_ev, mode_col: None, zone_col: None, "val": 10},
                {"ts": anchor + 3, "seq": 3, dev_col: "d1", "ev": fault_ev, mode_col: None, zone_col: None, "val": 20},
            ],
        ),
        (
            "out_of_order_cfg_and_events",
            [
                {"ts": anchor + 4, "seq": 2, dev_col: "d9", "ev": fault_ev, mode_col: None, zone_col: None, "val": 19},
                {"ts": anchor + 1, "seq": 1, dev_col: "d9", "ev": trig_ev, mode_col: active_mode, zone_col: "zC", "val": 7},
            ],
        ),
        ("empty_stream", []),
    ]

    traces = [
        MicroTrace(name=nm, events=evs, refs={}, expected=_eval_oracle(oracle, evs, {}))
        for nm, evs in raw_traces
    ]
    return RelFlowTask(
        task_id=tid,
        split="val_ood",
        family="ood_locf_cep_window",
        title="OOD 3-stage: LOCF -> CEP(stateful) -> TumblingWindow(match_ts)",
        spec_text=spec,
        traces=traces,
        oracle_code=oracle,
    )


def _build_ood3_dual_asof_breach_sessions(
    idx: int,
    *,
    acct_col: str,
    desk_col: str,
    qty_col: str,
    price_ref: str,
    limit_ref: str,
    price_staleness: int,
    gap: int,
    max_span: int,
    rank_mode: str,
) -> RelFlowTask:
    """OOD Family 3 (4-stage): canonicalize -> strict asof(quotes) -> inclusive asof(limits) -> breach filter -> sessionize -> rank."""
    tid = f"val_ood_dual_asof_breach_{idx:02d}"
    oracle = f"""\
def solve(stream, refs):
    return (
        stream
        .canonicalize()
        .asof_join(
            refs[{price_ref!r}],
            key="symbol",
            fields={{"px": "mid"}},
            max_staleness={price_staleness},
            allow_exact=False,
            drop_unmatched=True,
        )
        .asof_join(
            refs[{limit_ref!r}],
            key={acct_col!r},
            fields={{"cap": "max_notional"}},
            allow_exact=True,
            defaults={{"cap": 1000.0}},
            drop_unmatched=False,
        )
        .derive(
            notional=lambda r: round(r[{qty_col!r}] * r["px"], 4),
            excess=lambda r: round(r[{qty_col!r}] * r["px"] - r["cap"], 4),
        )
        .filter_rows(lambda r: r["excess"] > 0)
        .sessionize(
            key=[{desk_col!r}, {acct_col!r}],
            gap={gap},
            max_span={max_span},
            aggs={{"peak_excess": ("max", "excess"), "total_excess": ("sum", "excess")}},
        )
        .rank_per_key(
            key={desk_col!r},
            order_by="total_excess",
            descending=True,
            mode={rank_mode!r},
            rank_field="breach_rank",
            top_k=2,
        )
        .select_sort(
            columns=[{desk_col!r}, "breach_rank", {acct_col!r}, "session_id", "start_ts", "event_count", "total_excess", "peak_excess"],
            sort_by=[({desk_col!r}, "asc"), ("breach_rank", "asc"), ("start_ts", "asc"), ({acct_col!r}, "asc")],
        )
    )
"""
    spec = (
        f"Task `{tid}` (Dual As-Of Risk Breach Sessionizer & Desk Triage):\n"
        f"Input `stream`: `ts` (int), `seq` (int), `{desk_col}` (str), `{acct_col}` (str), `symbol` (str), `{qty_col}` (float).\n"
        f"References:\n"
        f"  - `refs[{price_ref!r}]`: `ts` (int), `seq` (int), `symbol` (str), `mid` (float)\n"
        f"  - `refs[{limit_ref!r}]`: `ts` (int), `seq` (int), `{acct_col}` (str), `max_notional` (float)\n"
        f"Requirements:\n"
        f"1. Canonicalize `stream`.\n"
        f"2. First `asof_join` against `refs[{price_ref!r}]` on `'symbol'` (`fields={{'px': 'mid'}}`) with STRICT prior causality "
        f"(`allow_exact=False`), `max_staleness={price_staleness}`, and `drop_unmatched=True`.\n"
        f"3. Second `asof_join` against `refs[{limit_ref!r}]` on `{acct_col!r}` (`fields={{'cap': 'max_notional'}}`) with INCLUSIVE causality "
        f"(`allow_exact=True`), unlimited staleness (`max_staleness=None`), and `defaults={{'cap': 1000.0}}`.\n"
        f"4. Derive `notional = round(row[{qty_col!r}] * row['px'], 4)` and `excess = round(notional - row['cap'], 4)`, keeping strictly breaching orders (`excess > 0`).\n"
        f"5. Sessionize breaches per `[{desk_col!r}, {acct_col!r}]` (`gap={gap}`, `max_span={max_span}`), computing `'peak_excess': ('max', 'excess')` and `'total_excess': ('sum', 'excess')`.\n"
        f"6. Rank breach sessions per `{desk_col!r}` by `'total_excess'` descending (`mode={rank_mode!r}`, `rank_field='breach_rank'`, `top_k=2`).\n"
        f"7. Return `[{desk_col!r}, 'breach_rank', {acct_col!r}, 'session_id', 'start_ts', 'event_count', 'total_excess', 'peak_excess']` "
        f"sorted by `({desk_col!r}, 'asc'), ('breach_rank', 'asc'), ('start_ts', 'asc'), ({acct_col!r}, 'asc')`."
    )

    raw_traces: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]] = [
        (
            "dual_causality_strict_vs_inclusive",
            [
                {"ts": 20, "seq": 1, desk_col: "fx", acct_col: "a1", "symbol": "EUR", qty_col: 100.0},
                {"ts": 22, "seq": 2, desk_col: "fx", acct_col: "a1", "symbol": "EUR", qty_col: 120.0},
            ],
            [
                {"ts": 15, "seq": 1, "symbol": "EUR", "mid": 10.0},
                # Same-tick quote at ts=20 MUST NOT match ts=20 order (allow_exact=False), but DOES match ts=22!
                {"ts": 20, "seq": 2, "symbol": "EUR", "mid": 12.0},
            ],
            [
                # Same-tick limit at ts=20 DOES match ts=20 order (allow_exact=True)!
                {"ts": 20, "seq": 1, acct_col: "a1", "max_notional": 900.0},
            ],
        ),
        (
            "default_cap_and_non_breach_filtered",
            [
                # Uses default cap=1000.0: 50 * 15 = 750 <= 1000 (filtered), 80 * 15 = 1200 > 1000 (excess=200!)
                {"ts": 30, "seq": 1, desk_col: "eq", acct_col: "unlisted", "symbol": "AAPL", qty_col: 50.0},
                {"ts": 32, "seq": 2, desk_col: "eq", acct_col: "unlisted", "symbol": "AAPL", qty_col: 80.0},
            ],
            [{"ts": 25, "seq": 1, "symbol": "AAPL", "mid": 15.0}],
            [],
        ),
        (
            "stale_quote_dropped",
            [
                {"ts": 10 + price_staleness + 2, "seq": 1, desk_col: "eq", acct_col: "a1", "symbol": "NVDA", qty_col: 200.0},
            ],
            [{"ts": 10, "seq": 1, "symbol": "NVDA", "mid": 50.0}],
            [{"ts": 5, "seq": 1, acct_col: "a1", "max_notional": 100.0}],
        ),
        (
            "breach_session_split_and_ties",
            [
                {"ts": 20, "seq": 1, desk_col: "fx", acct_col: "a1", "symbol": "GBP", qty_col: 30.0},
                {"ts": 20 + gap + 2, "seq": 2, desk_col: "fx", acct_col: "a2", "symbol": "GBP", qty_col: 30.0},
                {"ts": 20 + 2 * gap + 5, "seq": 3, desk_col: "fx", acct_col: "a3", "symbol": "GBP", qty_col: 25.0},
            ],
            [{"ts": 15, "seq": 1, "symbol": "GBP", "mid": 20.0}, {"ts": 20 + 2 * gap, "seq": 2, "symbol": "GBP", "mid": 20.0}],
            [
                {"ts": 1, "seq": 1, acct_col: "a1", "max_notional": 400.0},
                {"ts": 1, "seq": 2, acct_col: "a2", "max_notional": 400.0},
                {"ts": 1, "seq": 3, acct_col: "a3", "max_notional": 400.0},
            ],
        ),
        (
            "max_span_splits_continuous_breaches",
            [
                {"ts": 10, "seq": 1, desk_col: "rates", acct_col: "a1", "symbol": "UST", qty_col: 60.0},
                {"ts": 10 + gap, "seq": 2, desk_col: "rates", acct_col: "a1", "symbol": "UST", qty_col: 60.0},
                {"ts": 10 + max_span + 1, "seq": 3, desk_col: "rates", acct_col: "a1", "symbol": "UST", qty_col: 70.0},
            ],
            [{"ts": 5, "seq": 1, "symbol": "UST", "mid": 10.0}, {"ts": 10 + max_span, "seq": 2, "symbol": "UST", "mid": 10.0}],
            [{"ts": 1, "seq": 1, acct_col: "a1", "max_notional": 500.0}],
        ),
        (
            "out_of_order_orders",
            [
                {"ts": 24, "seq": 2, desk_col: "fx", acct_col: "a1", "symbol": "JPY", qty_col: 150.0},
                {"ts": 21, "seq": 1, desk_col: "fx", acct_col: "a1", "symbol": "JPY", qty_col: 120.0},
            ],
            [{"ts": 18, "seq": 1, "symbol": "JPY", "mid": 10.0}],
            [{"ts": 10, "seq": 1, acct_col: "a1", "max_notional": 1000.0}],
        ),
        (
            "exact_zero_excess_not_breach",
            [
                {"ts": 20, "seq": 1, desk_col: "fx", acct_col: "a1", "symbol": "CHF", qty_col: 50.0},
            ],
            [{"ts": 15, "seq": 1, "symbol": "CHF", "mid": 10.0}],
            [{"ts": 10, "seq": 1, acct_col: "a1", "max_notional": 500.0}],
        ),
        ("empty_stream", [], [{"ts": 1, "seq": 1, "symbol": "EUR", "mid": 10.0}], []),
    ]

    traces = [
        MicroTrace(
            name=nm,
            events=evs,
            refs={price_ref: p_evs, limit_ref: l_evs},
            expected=_eval_oracle(oracle, evs, {price_ref: p_evs, limit_ref: l_evs}),
        )
        for nm, evs, p_evs, l_evs in raw_traces
    ]
    return RelFlowTask(
        task_id=tid,
        split="val_ood",
        family="ood_dual_asof_breach",
        title=f"OOD 4-stage: Dual AsOf (< & <=) -> Breach Sessionize -> {rank_mode} Rank",
        spec_text=spec,
        traces=traces,
        oracle_code=oracle,
    )


def build_relflow_suite() -> dict[str, RelFlowTask]:
    """Build deterministic 70-task suite: 40 `train`, 15 `val_id`, 15 `val_ood`."""
    tasks: list[RelFlowTask] = []

    # --- Family 1: 8 train + 3 val_id ---
    f1_cfgs = [
        ("train", "merchant_id", "amount", "state", "settled", 10, 5, "first", 30, 0, "sum", "net_vol"),
        ("train", "sensor_id", "reading", "quality", "ok", 8, 4, "last", 20, 5, "mean", "avg_reading"),
        ("train", "tenant_id", "tokens", "status", "billed", 15, 6, "first", 60, 0, "sum", "total_tokens"),
        ("train", "device_id", "watts", "health", "valid", 12, 3, "last", 25, 10, "max", "peak_watts"),
        ("train", "courier_id", "km", "trip_state", "completed", 20, 8, "first", 50, 0, "sum", "total_km"),
        ("train", "node_id", "latency_ms", "probe", "ack", 6, 4, "last", 15, 3, "max", "max_latency"),
        ("train", "store_id", "units", "scan_flag", "verified", 14, 5, "first", 40, 0, "sum", "units_sold"),
        ("train", "player_id", "xp", "verdict", "clean", 9, 3, "last", 30, 6, "sum", "xp_gained"),
        # val_id
        ("val_id", "gateway_id", "bytes_out", "disposition", "forwarded", 11, 4, "first", 35, 5, "sum", "egress_bytes"),
        ("val_id", "turbine_id", "rpm", "diag", "nominal", 7, 5, "last", 24, 4, "mean", "mean_rpm"),
        ("val_id", "clinic_id", "doses", "audit", "approved", 16, 6, "first", 45, 0, "max", "max_batch"),
    ]
    for i, cfg in enumerate(f1_cfgs):
        sp, ent, met, st_col, val_st, lat, hor, kp, wsz, anc, aop, out_m = cfg
        tasks.append(
            _build_f1_late_dedup_window(
                i,
                sp,
                entity=ent,
                metric=met,
                status_col=st_col,
                valid_status=val_st,
                max_lateness=lat,
                horizon=hor,
                keep=kp,
                win_size=wsz,
                anchor=anc,
                agg_op=aop,
                out_metric=out_m,
            )
        )

    # --- Family 2: 8 train + 3 val_id ---
    f2_cfgs = [
        ("train", "worker_id", "tier_mult", "units", "logout", "task_done", 15, 6, 14, "sum", "session_pts"),
        ("train", "vehicle_id", "gear_ratio", "torque", "ignition_off", "sample", 12, 5, 12, "max", "peak_load"),
        ("train", "session_key", "boost", "clicks", "reset_ctx", "impression", 20, 8, 18, "sum", "weighted_clicks"),
        ("train", "rig_id", "cal_factor", "flow_rate", "recalibrate", "pulse", 10, 4, 10, "mean", "mean_flow"),
        ("train", "bot_id", "weight", "reward", "episode_end", "step", 18, 7, 16, "sum", "ep_return"),
        ("train", "meter_id", "tariff", "kwh", "cycle_reset", "tick", 25, 10, 22, "sum", "cost_units"),
        ("train", "drone_id", "wind_scale", "thrust", "landed", "telemetry", 9, 4, 9, "max", "max_effort"),
        ("train", "line_id", "yield_rate", "wafers", "lot_clear", "stage_out", 16, 6, 15, "sum", "good_equiv"),
        # val_id
        ("val_id", "pump_id", "viscosity_idx", "liters", "flush", "dispense", 14, 5, 12, "sum", "adj_liters"),
        ("val_id", "agent_id", "prio_weight", "tickets", "shift_end", "resolve", 22, 8, 18, "mean", "mean_impact"),
        ("val_id", "cell_id", "gain", "current_ma", "fault_clear", "readout", 11, 4, 10, "max", "peak_power"),
    ]
    for i, cfg in enumerate(f2_cfgs):
        sp, ent, scol, vcol, rkind, wkind, ttl, gap, mspan, aop, ocol = cfg
        tasks.append(
            _build_f2_locf_session(
                i,
                sp,
                entity=ent,
                state_col=scol,
                val_col=vcol,
                reset_kind=rkind,
                work_kind=wkind,
                ttl=ttl,
                gap=gap,
                max_span=mspan,
                agg_op=aop,
                out_col=ocol,
            )
        )

    # --- Family 3: 8 train + 3 val_id ---
    f3_cfgs = [
        ("train", "ticker", "desk", "fill_px", "quotes", "mid_px", "bench_px", 12, False, None, True, "dense", 2),
        ("train", "sku", "region", "sale_px", "costs", "unit_cost", "cost_basis", 20, True, 0.0, False, "competition", 2),
        ("train", "pair", "book", "exec_rate", "fixings", "spot", "ref_spot", 15, False, None, True, "row_number", 3),
        ("train", "host_id", "cluster", "cpu_pct", "baselines", "expected_cpu", "base_cpu", 18, True, 50.0, False, "dense", 2),
        ("train", "route_id", "hub", "fare", "tariffs", "base_fare", "std_fare", 10, False, None, True, "competition", 2),
        ("train", "ad_group", "campaign", "bid", "floors", "floor_px", "min_bid", 25, True, 1.0, False, "dense", 3),
        ("train", "bond_id", "portfolio", "yield_bp", "curves", "par_bp", "curve_bp", 14, False, None, True, "row_number", 2),
        ("train", "well_id", "basin", "pressure", "targets", "setpoint", "target_p", 16, True, 10.0, False, "competition", 2),
        # val_id
        ("val_id", "contract", "strategy", "mark_px", "index_feed", "idx_px", "fair_px", 13, False, None, True, "competition", 2),
        ("val_id", "item_id", "warehouse", "order_qty", "par_levels", "reorder_pt", "par_qty", 19, True, 5.0, False, "dense", 2),
        ("val_id", "link_id", "pop", "rtt_ms", "slas", "sla_ms", "budget_ms", 11, False, None, True, "row_number", 3),
    ]
    for i, cfg in enumerate(f3_cfgs):
        sp, kcol, gcol, lval, rname, rval, jcol, stale, exact, defv, drop_u, rmode, tk = cfg
        tasks.append(
            _build_f3_causal_asof_rank(
                i,
                sp,
                key_col=kcol,
                group_col=gcol,
                left_val=lval,
                ref_name=rname,
                ref_val=rval,
                joined_col=jcol,
                max_staleness=stale,
                allow_exact=exact,
                default_ref=defv,
                drop_unmatched=drop_u,
                rank_mode=rmode,
                top_k=tk,
            )
        )

    # --- Family 4: 8 train + 3 val_id ---
    f4_cfgs = [
        ("train", "card_id", "step_type", "auth_req", "high_capture", "void", "usd", 12, False, 100),
        ("train", "user_id", "action", "cart_open", "checkout", "logout", "cents", 10, True, 50),
        ("train", "conn_id", "pkt", "syn", "established", "rst", "bytes", 8, True, 64),
        ("train", "job_id", "phase", "queued", "oom_kill", "cancelled", "mem_mb", 20, False, 512),
        ("train", "loan_id", "event", "drawdown", "delinquent", "repaid", "principal", 16, False, 200),
        ("train", "pod_id", "lifecycle", "probe_fail", "evicted", "ready", "restarts", 9, True, 3),
        ("train", "order_id", "state", "submitted", "amended_up", "filled", "lots", 14, False, 25),
        ("train", "lock_id", "op", "acquire", "escalate", "release", "wait_ms", 6, True, 10),
        # val_id
        ("val_id", "session_tok", "ev_kind", "mfa_prompt", "priv_exec", "revoke", "risk_pts", 11, False, 40),
        ("val_id", "batch_id", "transition", "staged", "committed", "rolled_back", "rows", 7, True, 100),
        ("val_id", "patient_id", "marker", "triage", "icu_admit", "discharged", "lactate", 15, False, 4),
    ]
    for i, cfg in enumerate(f4_cfgs):
        sp, kcol, scol, s1, s2, abt, acol, mspan, contig, min_amt = cfg
        tasks.append(
            _build_f4_cep_pattern(
                i,
                sp,
                key_col=kcol,
                stage_col=scol,
                s1_tag=s1,
                s2_tag=s2,
                abort_tag=abt,
                amt_col=acol,
                max_span=mspan,
                contiguous=contig,
                min_s2_amt=min_amt,
            )
        )

    # --- Family 5: 8 train + 3 val_id ---
    f5_cfgs = [
        ("train", "tier", "account_id", "spend", "is_refund", 30, 0, "sum", "win_spend", "dense", 2, True),
        ("train", "region", "server_id", "err_cnt", "maintenance", 20, 5, "sum", "total_errs", "competition", 2, True),
        ("train", "league", "gamer_id", "lap_ms", "disqualified", 40, 0, "min", "best_lap", "dense", 2, False),
        ("train", "dept", "rep_id", "arr_booked", "clawback", 50, 10, "sum", "net_arr", "row_number", 3, True),
        ("train", "zone", "charger_id", "kw_peak", "offline", 25, 0, "max", "max_kw", "competition", 2, True),
        ("train", "pool", "validator_id", "slash_bp", "jailed", 30, 5, "last", "end_slash", "dense", 2, False),
        ("train", "market", "courier_id", "deliveries", "canceled", 60, 0, "sum", "dropoffs", "competition", 2, True),
        ("train", "ward", "bed_id", "spo2", "artifact", 15, 0, "min", "min_spo2", "row_number", 2, False),
        # val_id
        ("val_id", "segment", "org_id", "api_calls", "internal_test", 35, 5, "sum", "call_vol", "competition", 2, True),
        ("val_id", "track", "car_id", "pit_sec", "dnf", 45, 0, "min", "fastest_pit", "dense", 2, False),
        ("val_id", "shard", "table_id", "write_iops", "readonly", 20, 4, "max", "peak_iops", "row_number", 2, True),
    ]
    for i, cfg in enumerate(f5_cfgs):
        sp, ccol, mcol, vcol, fcol, wsz, anc, aop, mout, rmode, tk, desc = cfg
        tasks.append(
            _build_f5_window_cohort_rank(
                i,
                sp,
                cohort_col=ccol,
                member_col=mcol,
                val_col=vcol,
                flag_col=fcol,
                win_size=wsz,
                anchor=anc,
                agg_op=aop,
                metric_out=mout,
                rank_mode=rmode,
                top_k=tk,
                descending=desc,
            )
        )

    # --- OOD Family 1: 5 tasks ---
    ood1_cfgs = [
        ("cust_id", "country", "charge", 8, 4, 6, 15, "fx_rates", "usd_rate", False, 25, 2),
        ("org_id", "cloud_reg", "vcpu_sec", 10, 5, 8, 20, "spot_mult", "mult_val", True, 30, 2),
        ("shipper_id", "lane", "ton_km", 12, 3, 5, 12, "fuel_idx", "surcharge", False, 20, 3),
        ("pub_id", "geo", "ad_rev", 6, 4, 7, 16, "rev_share", "take_rate", True, 18, 2),
        ("miner_id", "subnet", "hash_units", 9, 5, 6, 14, "difficulty", "reward_scale", False, 22, 2),
    ]
    for i, cfg in enumerate(ood1_cfgs):
        ent, reg, amt, lat, dh, gap, mspan, rname, rcol, exact, stale, tk = cfg
        tasks.append(
            _build_ood1_session_asof_rank(
                i,
                entity=ent,
                region_col=reg,
                amt_col=amt,
                max_lateness=lat,
                dedup_h=dh,
                gap=gap,
                max_span=mspan,
                ref_name=rname,
                rate_col=rcol,
                allow_exact=exact,
                staleness=stale,
                top_k=tk,
            )
        )

    # --- OOD Family 2: 5 tasks ---
    ood2_cfgs = [
        ("sensor_id", "bay", "op_mode", "armed", 10, "disarm", "spike_start", "thermal_trip", 8, 25, 0),
        ("valve_id", "plant", "ctrl_state", "auto", 12, "manual_override", "pressure_warn", "relief_open", 10, 30, 5),
        ("breaker_id", "substation", "grid_profile", "islanded", 15, "resync", "freq_dip", "load_shed", 9, 20, 0),
        ("laser_id", "chamber", "interlock", "engaged", 8, "abort_beam", "power_sag", "arc_fault", 7, 24, 4),
        ("robot_id", "cell_zone", "safety_tier", "collab", 14, "estop", "prox_alert", "torque_fault", 11, 40, 0),
    ]
    for i, cfg in enumerate(ood2_cfgs):
        dev, zn, mcol, amode, ttl, rev, tev, fev, cspan, wsz, anc = cfg
        tasks.append(
            _build_ood2_locf_cep_window(
                i,
                dev_col=dev,
                zone_col=zn,
                mode_col=mcol,
                active_mode=amode,
                ttl=ttl,
                reset_ev=rev,
                trig_ev=tev,
                fault_ev=fev,
                cep_span=cspan,
                win_size=wsz,
                anchor=anc,
            )
        )

    # --- OOD Family 3: 5 tasks ---
    ood3_cfgs = [
        ("trader_id", "desk", "shares", "nbbo", "risk_caps", 12, 5, 14, "dense"),
        ("fund_id", "prime_pod", "contracts", "marks", "margin_caps", 15, 6, 16, "competition"),
        ("algo_id", "venue_grp", "lots", "bbo_feed", "clip_limits", 10, 4, 10, "row_number"),
        ("subacct_id", "region_desk", "units", "oracle_px", "exposure_caps", 18, 7, 18, "dense"),
        ("wallet_id", "vault_tier", "coins", "twap_feed", "credit_lines", 14, 5, 12, "competition"),
    ]
    for i, cfg in enumerate(ood3_cfgs):
        acct, dsk, qcol, pref, lref, pstale, gap, mspan, rmode = cfg
        tasks.append(
            _build_ood3_dual_asof_breach_sessions(
                i,
                acct_col=acct,
                desk_col=dsk,
                qty_col=qcol,
                price_ref=pref,
                limit_ref=lref,
                price_staleness=pstale,
                gap=gap,
                max_span=mspan,
                rank_mode=rmode,
            )
        )

    suite = {t.task_id: t for t in tasks}
    assert len(suite) == 70, f"Expected 70 tasks, got {len(suite)}"
    return suite


def verify_all_oracles() -> None:
    """Assert every task in the 70-task suite passes 8/8 micro-traces with its oracle."""
    suite = build_relflow_suite()
    for tid, task in suite.items():
        res = evaluate_code_unbudgeted(task, task.oracle_code)
        if not res.passed:
            raise AssertionError(f"Oracle failed on {tid}: {res.counterexample}")
