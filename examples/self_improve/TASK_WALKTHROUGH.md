# Illustrative Task Walkthrough: Prompts, Test Data & Real Model Trajectories

This document walks through **one concrete held-out task from all 8 problem groups** (`5 In-Distribution` + `3 Unseen Out-of-Distribution`) from our `Qwen/Qwen3-4B` self-improvement run.

Every prompt, test input, expected output, Epoch-0 failure traceback, ARES repair step, and post-Sleep 1-shot solution below is **verbatim data recorded during the run** (`.ares/self_improve_run_s0/`).

---

## Shared System Prompt & API Header (Shown on Every Task)

On every closed-book evaluation (`Epoch 0 Base`, `Cycle 1 LoRA`, `Cycle 2 LoRA`), the model receives **only** this system instruction and 15-line method header—no worked examples, no prose documentation of edge cases:

**System Prompt:**
```text
You are an expert Python stream-algebra synthesis engine. Output ONLY one ```python ... ``` code block defining `def solve(stream, refs):` (no prose before or after the code fence; keep comments brief and end with `return ...select_sort(...)`).
```

**API Header Prepended to Every Task Prompt:**
```python
# `relflow_engine` Stream Algebra Methods (receiver `stream` and `refs[name]` are `EventStream` objects):
# Required function: `def solve(stream, refs):` returning `list[dict]` via `return ...select_sort(...)`.
# Methods on `EventStream`:
#   .canonicalize() -> EventStream
#   .drop_late(*, max_lateness, ingest_field="ingest_ts") -> EventStream
#   .filter_rows(predicate) -> EventStream
#   .derive(**col_fns) -> EventStream
#   .dedup_within(*, key, horizon, keep="first") -> EventStream
#   .impute_locf(*, key, fields, ttl=None, reset_on=None) -> EventStream
#   .asof_join(right, *, key, fields, max_staleness=None, allow_exact=True, defaults=None, drop_unmatched=False) -> EventStream
#   .sessionize(*, key, gap, max_span=None, aggs=None) -> EventStream
#   .tumbling_window(*, size, key=None, anchor=0, aggs=None) -> EventStream
#   .cep_sequence(*, key, steps, max_span, contiguous=False, abort_on=None) -> EventStream
#   .rank_per_key(*, key, order_by, descending=True, mode="dense", rank_field="rank", top_k=None) -> EventStream
#   .select_sort(*, columns, sort_by=None) -> list[dict]
```

*(To avoid repeating those 15 header lines 8 times below, each example shows the task-specific prompt body that immediately follows the header.)*

---

## 1. Task Group 1 (Held-Out ID): Delayed Network Packets, Retry Bursts & Time Buckets

**Task ID:** `val_id_late_dedup_win_08` (`split = 'val_id'`)

### Plain-English Goal
Servers receive network gateway telemetry packets that may arrive **out of order** over the network. Before summarizing traffic into fixed 35-second windows, the pipeline must: (1) watch packets in *arrival* order (`ingest_ts`) and drop any packet whose event timestamp `ts` lags more than 11 seconds behind the newest `ts` seen so far, (2) sort remaining packets into chronological `(ts, seq)` order, (3) collapse duplicate `(gateway_id, event_id)` retry bursts within 4 seconds keeping the first copy, and (4) filter to `'forwarded'` packets *after* deduplication so rejected retries inside a 4s burst are not ignored during dedup.

### Exact Task Prompt Sent to the Model
```text
Task `val_id_late_dedup_win_08` (Late-Arrival Deduped Window Rollup):
Input `stream` schema: `ts` (int), `seq` (int), `ingest_ts` (int), `gateway_id` (str), `event_id` (str), `disposition` (str), `bytes_out` (int|float). `refs` is unused.
Requirements:
1. Drop late arrivals in `ingest_ts` arrival order with `max_lateness=11` BEFORE canonicalizing.
2. Canonicalize stream order by `(ts, seq)`.
3. Suppress duplicate `('gateway_id', 'event_id')` bursts within `horizon=4` keeping the `first` occurrence.
4. Keep only rows where `disposition == 'forwarded'` (apply AFTER deduplication so invalid retries within the horizon still participate in dedup!).
5. Aggregate into half-open tumbling windows of `size=35` anchored at `anchor=5` grouped by `'gateway_id'`, computing `egress_bytes` as `sum` over `'bytes_out'`.
6. Return records with exact columns `['window_start', 'window_end', 'gateway_id', 'event_count', 'egress_bytes']` sorted by `('window_start', 'asc'), ('gateway_id', 'asc')`.

Write `def solve(stream, refs):` inside a ```python``` block.
```

### Concrete Edge-Case Test Trace (`out_of_order_arrival` — 1 of 8 Hidden Tests)
**Input `stream` rows:**
```json
[
  {
    "ts": 23,
    "seq": 2,
    "ingest_ts": 1,
    "gateway_id": "a1",
    "event_id": "e9",
    "disposition": "forwarded",
    "bytes_out": 30
  },
  {
    "ts": 12,
    "seq": 1,
    "ingest_ts": 2,
    "gateway_id": "a1",
    "event_id": "e1",
    "disposition": "forwarded",
    "bytes_out": 14
  },
  {
    "ts": 11,
    "seq": 0,
    "ingest_ts": 3,
    "gateway_id": "a1",
    "event_id": "e0",
    "disposition": "forwarded",
    "bytes_out": 99
  }
]
```
**Expected Output (`solve(stream, refs)` must return this exact list):**
```json
[
  {
    "window_start": 5,
    "window_end": 40,
    "gateway_id": "a1",
    "event_count": 2,
    "egress_bytes": 44
  }
]
```

### Actual Model Trajectory: Before vs. During vs. After Self-Improvement

#### Step A — Epoch 0 Frozen Base (`Pass@1` Attempt -> `0/8` traces passed, **FAILED**)
```python
def solve(stream, refs):
    stream = stream.drop_late(max_lateness=11, ingest_field='ingest_ts')
    stream = stream.canonicalize()
    stream = stream.dedup_within(key=('gateway_id', 'event_id'), horizon=4, keep='first')
    stream = stream.filter_rows(lambda row: row['disposition'] == 'forwarded')
    stream = stream.tumbling_window(size=35, key='gateway_id', anchor=5, aggs={'egress_bytes': 'sum(bytes_out)', 'event_count': 'count(*)'})
    return stream.select_sort(columns=['window_start', 'window_end', 'gateway_id', 'event_count', 'egress_bytes'], sort_by=('window_start', 'gateway_id'))
```
**Verifier Counterexample Returned:**
```text
Trace `basic` raised RelFlowError: tumbling_window(): `aggs['egress_bytes']` must be a 2-tuple `(agg_op, field_name)`, e.g. `('sum', 'amount')`; got 'sum(bytes_out)'
  Sample input events (3 rows): [{'ts': 7, 'seq': 1, 'ingest_ts': 10, 'gateway_id': 'a1', 'event_id': 'e1', 'disposition': 'forwarded', 'bytes_out': 12}, {'ts': 10, 'seq': 2, 'ingest_ts': 11, 'gateway_id': 'a1', 'event_id': 'e2', 'disposition': 'forwarded', 'bytes_out': 8}, {'ts': 43, 'seq': 3, 'ingest_ts': 12, 'gateway_id': 'b2', '
```

#### Step B — How ARES Learned This Pattern During Wake (Sister Train Task `train_late_dedup_win_00`)
Epoch-0 Base failed all 12 search attempts on `val_id_late_dedup_win_08`. During training Wake on `train_late_dedup_win_00`, ARES hit the same class of bug, repaired it in `2` step(s), and Sleep compiled `(Clean Prompt -> Verified Fix)` into LoRA weights:
- *Training Round-0 error caught by verifier:* `Trace `basic` raised RelFlowError: select_sort(): column 'net_vol' missing from record keys ['window_start', 'window_end', 'merchant_id', 'event_count', 'amount', 'seq']`
```python
def solve(stream, refs):
    stream = stream.drop_late(max_lateness=10, ingest_field='ingest_ts')
    stream = stream.canonicalize()
    stream = stream.dedup_within(key=('merchant_id', 'event_id'), horizon=5, keep='first')
    stream = stream.filter_rows(lambda row: row['state'] == 'settled')
    stream = stream.tumbling_window(size=30, key='merchant_id', anchor=0, aggs={'net_vol': ('sum', 'amount')})
    return stream.select_sort(columns=['window_start', 'window_end', 'merchant_id', 'event_count', 'net_vol'], sort_by=[('window_start', 'asc'), ('merchant_id', 'asc')])
```

#### Step C — Post-Sleep Self-Improved Output: Cycle 2 `LoRA` (1-Shot `Pass@1`, Closed-Book) (`8/8` Traces **PASSED** on Shot 1)
```python
def solve(stream, refs):
    stream = stream.drop_late(max_lateness=11, ingest_field='ingest_ts')
    stream = stream.canonicalize()
    stream = stream.dedup_within(key=('gateway_id', 'event_id'), horizon=4, keep='first')
    stream = stream.filter_rows(lambda row: row['disposition'] == 'forwarded')
    stream = stream.tumbling_window(size=35, key='gateway_id', anchor=5, aggs={'egress_bytes': ('sum', 'bytes_out')})
    return stream.select_sort(columns=['window_start', 'window_end', 'gateway_id', 'event_count', 'egress_bytes'], sort_by=[('window_start', 'asc'), ('gateway_id', 'asc')])
```

> **What improved:** Epoch-0 Base guessed SQL-style string aggregations (`'sum(bytes_out)'`, `'count(*)'`) and flat `sort_by` strings. After Sleep distilled verified Wake trajectories, `sleep_2` knew natively that `event_count` is emitted automatically, `aggs` takes `('sum', 'bytes_out')` 2-tuples, and `sort_by` takes `[(col, 'asc')]` pairs.

---

## 2. Task Group 2 (Held-Out ID): Carrying Forward Sensor Settings (LOCF) & Activity Sessions

**Task ID:** `val_id_locf_session_08` (`split = 'val_id'`)

### Plain-English Goal
Industrial fuel pumps emit mixed event logs: `'beacon'` rows record a `viscosity_idx` calibration number, `'flush'` rows wipe the calibration state, and `'dispense'` rows record `liters` pumped while leaving `viscosity_idx` blank (`None`). The code must carry the latest `viscosity_idx` forward onto subsequent `'dispense'` rows (expiring after 14 seconds or resetting on `'flush'`), compute `liters * viscosity_idx`, and group consecutive dispenses into sessions that split on either `> 5s` of inactivity OR `> 12s` total duration since session start.

### Exact Task Prompt Sent to the Model
```text
Task `val_id_locf_session_08` (Bounded-LOCF Stateful Session Rollup):
Input `stream` schema: `ts` (int), `seq` (int), `pump_id` (str), `kind` (str), `viscosity_idx` (int|float|None), `liters` (int|float). `refs` is unused.
Requirements:
1. Canonicalize stream order by `(ts, seq)`.
2. Carry forward `viscosity_idx` per `'pump_id'` via `impute_locf` with `ttl=14` and `reset_on` clearing state whenever `row['kind'] == 'flush'` (MUST impute BEFORE filtering `kind`, since beacon/reset events carry `viscosity_idx` updates!).
3. Filter to rows where `row['kind'] == 'dispense'` AND `viscosity_idx` is not `None`.
4. Compute `weighted = row['liters'] * row['viscosity_idx']`.
5. Sessionize per `'pump_id'` with inactivity `gap=5` and hard session cap `max_span=12`, aggregating `adj_liters` as `sum` over `'weighted'`.
6. Return columns `['pump_id', 'session_id', 'start_ts', 'end_ts', 'duration', 'event_count', 'adj_liters']` sorted by `('pump_id', 'asc'), ('session_id', 'asc')`.

Write `def solve(stream, refs):` inside a ```python``` block.
```

### Concrete Edge-Case Test Trace (`reset_clears_prior_state` — 1 of 8 Hidden Tests)
**Input `stream` rows:**
```json
[
  {
    "ts": 10,
    "seq": 1,
    "pump_id": "u2",
    "kind": "beacon",
    "viscosity_idx": 4,
    "liters": 0
  },
  {
    "ts": 12,
    "seq": 2,
    "pump_id": "u2",
    "kind": "dispense",
    "viscosity_idx": null,
    "liters": 3
  },
  {
    "ts": 13,
    "seq": 3,
    "pump_id": "u2",
    "kind": "flush",
    "viscosity_idx": null,
    "liters": 0
  },
  {
    "ts": 14,
    "seq": 4,
    "pump_id": "u2",
    "kind": "dispense",
    "viscosity_idx": null,
    "liters": 50
  },
  {
    "ts": 16,
    "seq": 5,
    "pump_id": "u2",
    "kind": "beacon",
    "viscosity_idx": 2,
    "liters": 0
  },
  {
    "ts": 18,
    "seq": 6,
    "pump_id": "u2",
    "kind": "dispense",
    "viscosity_idx": null,
    "liters": 6
  }
]
```
**Expected Output (`solve(stream, refs)` must return this exact list):**
```json
[
  {
    "pump_id": "u2",
    "session_id": 0,
    "start_ts": 12,
    "end_ts": 12,
    "duration": 0,
    "event_count": 1,
    "adj_liters": 12
  },
  {
    "pump_id": "u2",
    "session_id": 1,
    "start_ts": 18,
    "end_ts": 18,
    "duration": 0,
    "event_count": 1,
    "adj_liters": 12
  }
]
```

### Actual Model Trajectory: Before vs. During vs. After Self-Improvement

#### Step A — Epoch 0 Frozen Base (`Pass@1` Attempt -> `0/8` traces passed, **FAILED**)
```python
def solve(stream, refs):
    stream = stream.canonicalize()
    stream = stream.impute_locf(key='pump_id', fields=['viscosity_idx'], ttl=14, reset_on=lambda row: row['kind'] == 'flush')
    stream = stream.filter_rows(lambda row: row['kind'] == 'dispense' and row['viscosity_idx'] is not None)
    stream = stream.derive(weighted=lambda row: row['liters'] * row['viscosity_idx'])
    stream = stream.sessionize(key='pump_id', gap=5, max_span=12, aggs={'weighted': 'sum'})
    return stream.select_sort(columns=['pump_id', 'session_id', 'start_ts', 'end_ts', 'duration', 'event_count', 'weighted'], sort_by=('pump_id', 'session_id'))
```
**Verifier Counterexample Returned:**
```text
Trace `basic_beacon_carry` raised RelFlowError: sessionize(): `aggs['weighted']` must be a 2-tuple `(agg_op, field_name)`, e.g. `('sum', 'amount')`; got 'sum'
  Sample input events (3 rows): [{'ts': 10, 'seq': 1, 'pump_id': 'u1', 'kind': 'beacon', 'viscosity_idx': 3, 'liters': 0}, {'ts': 14, 'seq': 2, 'pump_id': 'u1', 'kind': 'dispense', 'viscosity_idx': None, 'liters': 5}, {'ts': 19, 'seq': 3, 'pump_id': 'u1', 'kind': 'dispense', 'viscosity_idx': None, 'liters': 7}]
```

#### Step B — How ARES Learned This Pattern During Wake (Sister Train Task `train_locf_session_00`)
Epoch-0 Base failed all 12 search attempts on `val_id_locf_session_08`. During training Wake on `train_locf_session_00`, ARES hit the same class of bug, repaired it in `2` step(s), and Sleep compiled `(Clean Prompt -> Verified Fix)` into LoRA weights:
- *Training Round-0 error caught by verifier:* `Trace `basic_beacon_carry` raised RelFlowError: derive(): 'weighted' value must be a callable lambda row: ..., got str`
```python
def solve(stream, refs):
    stream = stream.canonicalize()
    stream = stream.impute_locf(key='worker_id', fields=['tier_mult'], ttl=15, reset_on=lambda row: row['kind'] == 'logout')
    stream = stream.filter_rows(lambda row: row['kind'] == 'task_done' and row['tier_mult'] is not None)
    stream = stream.derive(weighted=lambda row: row['units'] * row['tier_mult'])
    stream = stream.sessionize(key='worker_id', gap=6, max_span=14, aggs={'session_pts': ('sum', 'weighted')})
    return stream.select_sort(columns=['worker_id', 'session_id', 'start_ts', 'end_ts', 'duration', 'event_count', 'session_pts'], sort_by=(('worker_id', 'asc'), ('session_id', 'asc')))
```

#### Step C — Post-Sleep Self-Improved Output: Cycle 2 `LoRA` (1-Shot `Pass@1`, Closed-Book) (`8/8` Traces **PASSED** on Shot 1)
```python
def solve(stream, refs):
    stream = stream.canonicalize()
    stream = stream.impute_locf(key='pump_id', fields=['viscosity_idx'], ttl=14, reset_on=lambda row: row['kind'] == 'flush')
    stream = stream.filter_rows(lambda row: row['kind'] == 'dispense' and row['viscosity_idx'] is not None)
    stream = stream.derive(weighted=lambda row: row['liters'] * row['viscosity_idx'])
    stream = stream.sessionize(key='pump_id', gap=5, max_span=12, aggs={'adj_liters': ('sum', 'weighted')})
    return stream.select_sort(columns=['pump_id', 'session_id', 'start_ts', 'end_ts', 'duration', 'event_count', 'adj_liters'], sort_by=(('pump_id', 'asc'), ('session_id', 'asc')))
```

> **What improved:** In our test trace above, notice how the `'flush'` event at `ts=13` wipes out the `viscosity_idx=4` beacon from `ts=10`, so the `50`-liter dispense at `ts=14` is correctly excluded (`null`), leaving two clean sessions (`adj_liters = 12` each). Epoch-0 Base crashed on `aggs={'weighted': 'sum'}` and output column naming; `sleep_2` nailed both on Shot 1.

---

## 3. Task Group 3 (Held-Out ID): Strict Historical Price Lookup (No Future Leakage) & Tie Ranking

**Task ID:** `val_id_causal_asof_rank_08` (`split = 'val_id'`)

### Plain-English Goal
Financial futures trades (`mark_px`) must be benchmarked against an index price feed (`idx_px`). For a trade at timestamp `ts`, the pipeline looks up the most recent index price for that contract from **strictly before** `ts` (`index_ts < trade_ts`, ignoring same-millisecond quotes so future summary ticks cannot leak, and dropping trades if no quote exists within 13 seconds). It then computes `mark_px - fair_px` and ranks the top 2 trades per strategy using Olympic/competition tie-breaking (`1, 1, 3`).

### Exact Task Prompt Sent to the Model
```text
Task `val_id_causal_asof_rank_08` (Causal Point-in-Time Enrichment & Partition Ranking):
Input `stream` schema: `ts` (int), `seq` (int), `contract` (str), `strategy` (str), `mark_px` (float).
Reference `refs['index_feed']` schema: `ts` (int), `seq` (int), `contract` (str), `idx_px` (float).
Requirements:
1. Canonicalize `stream` by `(ts, seq)`.
2. Enrich from `refs['index_feed']` on `'contract'` copying `'idx_px'` into `'fair_px'` with STRICT prior causal match (`right_ts < left_ts`, `allow_exact=False` — same-timestamp ref rows MUST NOT match) and `max_staleness=13`; drop unmatched events (`drop_unmatched=True`).
3. Derive `net_score = round(row['mark_px'] - row['fair_px'], 4)`.
4. Rank within `'strategy'` by `'net_score'` descending using `mode='competition'` into `'rk'`, keeping `top_k=2`.
5. Return columns `['strategy', 'rk', 'ts', 'contract', 'net_score']` sorted by `('strategy', 'asc'), ('rk', 'asc'), ('ts', 'asc'), ('contract', 'asc')`.

Write `def solve(stream, refs):` inside a ```python``` block.
```

### Concrete Edge-Case Test Trace (`exact_timestamp_causality_trap` — 1 of 8 Hidden Tests)
**Input `stream` rows:**
```json
[
  {
    "ts": 20,
    "seq": 1,
    "contract": "symA",
    "strategy": "desk1",
    "mark_px": 105.0
  },
  {
    "ts": 25,
    "seq": 2,
    "contract": "symB",
    "strategy": "desk1",
    "mark_px": 55.0
  }
]
```
**Input `refs` streams:**
```json
{
  "index_feed": [
    {
      "ts": 15,
      "seq": 1,
      "contract": "symA",
      "idx_px": 100.0
    },
    {
      "ts": 20,
      "seq": 2,
      "contract": "symA",
      "idx_px": 103.0
    },
    {
      "ts": 24,
      "seq": 3,
      "contract": "symB",
      "idx_px": 50.0
    }
  ]
}
```
**Expected Output (`solve(stream, refs)` must return this exact list):**
```json
[
  {
    "strategy": "desk1",
    "rk": 1,
    "ts": 20,
    "contract": "symA",
    "net_score": 5.0
  },
  {
    "strategy": "desk1",
    "rk": 1,
    "ts": 25,
    "contract": "symB",
    "net_score": 5.0
  }
]
```

### Actual Model Trajectory: Before vs. During vs. After Self-Improvement

#### Step A — Epoch 0 Frozen Base (`Pass@1` Attempt -> `2/8` traces passed, **FAILED**)
```python
def solve(stream, refs):
    stream = stream.canonicalize()
    stream = stream.asof_join(right=refs['index_feed'], key='contract', fields=['idx_px'], max_staleness=13, allow_exact=False, drop_unmatched=True).derive(fair_px='idx_px')
    stream = stream.derive(net_score=lambda row: round(row['mark_px'] - row['fair_px'], 4))
    stream = stream.rank_per_key(key='strategy', order_by='net_score', descending=True, mode='competition', rank_field='rk', top_k=2)
    return stream.select_sort(columns=['strategy', 'rk', 'ts', 'contract', 'net_score'], sort_by=[('strategy', 'asc'), ('rk', 'asc'), ('ts', 'asc'), ('contract', 'asc')])
```
**Verifier Counterexample Returned:**
```text
Trace `exact_timestamp_causality_trap` raised RelFlowError: derive(): 'fair_px' value must be a callable lambda row: ..., got str
  Sample input events (2 rows): [{'ts': 20, 'seq': 1, 'contract': 'symA', 'strategy': 'desk1', 'mark_px': 105.0}, {'ts': 25, 'seq': 2, 'contract': 'symB', 'strategy': 'desk1', 'mark_px': 55.0}]
```

#### Step B — How ARES Multi-Branch Search Solved It (`6` verifier evaluations)
Using the counterexample above inside a bounded repair prompt, ARES branched and repaired the bug during search:
```python
def solve(stream, refs):
    stream = stream.canonicalize()
    stream = stream.asof_join(right=refs['index_feed'], key='contract', fields=['idx_px'], max_staleness=13, allow_exact=False, drop_unmatched=True)
    stream = stream.derive(fair_px=lambda row: row['idx_px'])
    stream = stream.derive(net_score=lambda row: round(row['mark_px'] - row['fair_px'], 4))
    stream = stream.rank_per_key(key='strategy', order_by='net_score', descending=True, mode='competition', rank_field='rk', top_k=2)
    return stream.select_sort(columns=['strategy', 'rk', 'ts', 'contract', 'net_score'], sort_by=[('strategy', 'asc'), ('rk', 'asc'), ('ts', 'asc'), ('contract', 'asc')])
```

#### Step C — Post-Sleep Self-Improved Output: Cycle 2 `LoRA` (1-Shot `Pass@1`, Closed-Book) (`8/8` Traces **PASSED** on Shot 1)
```python
def solve(stream, refs):
    stream = stream.canonicalize()
    stream = stream.asof_join(right=refs['index_feed'], key='contract', fields=['idx_px'], max_staleness=13, allow_exact=False, drop_unmatched=True).derive(fair_px=lambda row: row['idx_px'])
    stream = stream.derive(fair_px=lambda row: row.get('idx_px', 0.0)).derive(net_score=lambda row: round(row['mark_px'] - row['fair_px'], 4))
    stream = stream.rank_per_key(key='strategy', order_by='net_score', descending=True, mode='competition', rank_field='rk', top_k=2)
    return stream.select_sort(columns=['strategy', 'rk', 'ts', 'contract', 'net_score'], sort_by=[('strategy', 'asc'), ('rk', 'asc'), ('ts', 'asc'), ('contract', 'asc')])
```

> **What improved:** Notice the causality test trace: `'symA'` trades at `ts=20`, while `index_feed` has quotes at `ts=15 (100.0)` and `ts=20 (103.0)`. Because `allow_exact=False` enforces strict `<`, the `ts=20` quote is ignored and `105.0 - 100.0 = 5.0` ties `'symB'` at rank `1`. Epoch-0 Base crashed passing a string to `.derive(fair_px='idx_px')`; ARES fixed it in 6 evals, and `sleep_2` one-shot it.

---

## 4. Task Group 4 (Held-Out ID): Two-Step Security Alarm Sequence With Cancellation (CEP)

**Task ID:** `val_id_cep_pattern_08` (`split = 'val_id'`)

### Plain-English Goal
Security logs track user session actions (`mfa_prompt`, `priv_exec`, `revoke`, `heartbeat`). The pipeline scans each `session_tok` timeline for a two-step pattern: an `'mfa_prompt'` event followed within 11 seconds by a `'priv_exec'` event with `risk_pts >= 40`. Harmless intermediate events (like `'heartbeat'`) are allowed, **unless** a `'revoke'` event occurs in between—which immediately cancels the open match. For each completed match, the code computes how much `risk_pts` increased from the prompt step to the execution step.

### Exact Task Prompt Sent to the Model
```text
Task `val_id_cep_pattern_08` (CEP Two-Step Sequence Detection with Abort):
Input `stream` schema: `ts` (int), `seq` (int), `session_tok` (str), `ev_kind` (str), `risk_pts` (int). `refs` is unused.
Requirements:
1. Canonicalize `stream` by `(ts, seq)`.
2. Run `cep_sequence` per `'session_tok'` with `max_span=11`, skip-past-irrelevant events (`contiguous=False` — unrelated intermediate events do not break an open attempt unless they trigger `abort_on`), and `abort_on` clearing open matches when `ev_kind == 'revoke'`:
   - Step `'init'`: `row['ev_kind'] == 'mfa_prompt'`
   - Step `'confirm'`: `row['ev_kind'] == 'priv_exec' and row['risk_pts'] >= 40`
3. From each match's `step_rows`, derive `init_amt`, `confirm_amt`, and `delta_amt = confirm_amt - init_amt`.
4. Return columns `['session_tok', 'start_ts', 'match_ts', 'span', 'init_amt', 'confirm_amt', 'delta_amt']` sorted by `('match_ts', 'asc'), ('session_tok', 'asc')`.

Write `def solve(stream, refs):` inside a ```python``` block.
```

### Concrete Edge-Case Test Trace (`abort_cancels_open_sequence` — 1 of 8 Hidden Tests)
**Input `stream` rows:**
```json
[
  {
    "ts": 10,
    "seq": 1,
    "session_tok": "acct1",
    "ev_kind": "mfa_prompt",
    "risk_pts": 15
  },
  {
    "ts": 11,
    "seq": 2,
    "session_tok": "acct1",
    "ev_kind": "revoke",
    "risk_pts": 0
  },
  {
    "ts": 12,
    "seq": 3,
    "session_tok": "acct1",
    "ev_kind": "priv_exec",
    "risk_pts": 60
  },
  {
    "ts": 20,
    "seq": 4,
    "session_tok": "acct1",
    "ev_kind": "mfa_prompt",
    "risk_pts": 30
  },
  {
    "ts": 22,
    "seq": 5,
    "session_tok": "acct1",
    "ev_kind": "priv_exec",
    "risk_pts": 80
  }
]
```
**Expected Output (`solve(stream, refs)` must return this exact list):**
```json
[
  {
    "session_tok": "acct1",
    "start_ts": 20,
    "match_ts": 22,
    "span": 2,
    "init_amt": 30,
    "confirm_amt": 80,
    "delta_amt": 50
  }
]
```

### Actual Model Trajectory: Before vs. During vs. After Self-Improvement

#### Step A — Epoch 0 Frozen Base (`Pass@1` Attempt -> `0/8` traces passed, **FAILED**)
```python
def solve(stream, refs):
    canonicalized = stream.canonicalize()
    cep_result = canonicalized.cep_sequence(
        key='session_tok',
        steps=['init', 'confirm'],
        max_span=11,
        contiguous=False,
        abort_on=lambda row: row['ev_kind'] == 'revoke'
    )
    derived = cep_result.derive(
        init_amt=lambda row: row['init']['amt'],
        confirm_amt=lambda row: row['confirm']['amt'],
        delta_amt=lambda row: row['confirm']['amt'] - row['init']['amt']
    )
    return derived.select_sort(
        columns=['session_tok', 'start_ts', 'match_ts', 'span', 'init_amt', 'confirm_amt', 'delta_amt'],
        sort_by=('match_ts', 'asc'), ('session_tok', 'asc')
    )
```
**Verifier Counterexample Returned:**
```text
SyntaxError at line 18: positional argument follows keyword argument
```

#### Step B — Intermediate Milestone: Cycle 1 ARES Search Repaired It in `9` Evaluations
At Epoch 0, Base failed all 12 evaluations (`0/8` traces). After Cycle 1 Sleep, ARES search solved it via iterative counterexample repair, and Cycle 2 Wake+Sleep distilled that pattern into 1-shot `Pass@1`:
```python
def solve(stream, refs):
    stream = stream.canonicalize()
    stream = stream.cep_sequence(key='session_tok', steps=[('init', lambda row: row['ev_kind'] == 'mfa_prompt'), ('confirm', lambda row: row['ev_kind'] == 'priv_exec' and row['risk_pts'] >= 40)], max_span=11, contiguous=False, abort_on=lambda row: row['ev_kind'] == 'revoke')
    stream = stream.derive(step_rows=lambda row: row['step_rows'], init_amt=lambda row: row['step_rows']['init']['risk_pts'], confirm_amt=lambda row: row['step_rows']['confirm']['risk_pts'], delta_amt=lambda row: row['confirm_amt'] - row['init_amt'])
    return stream.select_sort(columns=['session_tok', 'start_ts', 'match_ts', 'span', 'init_amt', 'confirm_amt', 'delta_amt'], sort_by=[('match_ts', 'asc'), ('session_tok', 'asc')])
```

#### Step C — Post-Sleep Self-Improved Output: Cycle 2 `LoRA` (1-Shot `Pass@1`, Closed-Book) (`8/8` Traces **PASSED** on Shot 1)
```python
def solve(stream, refs):
    stream = stream.canonicalize()
    stream = stream.cep_sequence(key='session_tok', steps=[('init', lambda r: r['ev_kind'] == 'mfa_prompt'), ('confirm', lambda r: r['ev_kind'] == 'priv_exec' and r['risk_pts'] >= 40)], max_span=11, contiguous=False, abort_on=lambda row: row['ev_kind'] == 'revoke')
    stream = stream.derive(init_amt=lambda row: row.get('step_rows', {}).get('init', {}).get('risk_pts', 0), confirm_amt=lambda row: row.get('step_rows', {}).get('confirm', {}).get('risk_pts', 0), delta_amt=lambda row: row.get('confirm_amt', 0) - row.get('init_amt', 0))
    return stream.select_sort(columns=['session_tok', 'start_ts', 'match_ts', 'span', 'init_amt', 'confirm_amt', 'delta_amt'], sort_by=[('match_ts', 'asc'), ('session_tok', 'asc')])
```

> **What improved:** In the test trace, the first `'mfa_prompt'` (`ts=10`) is canceled by `'revoke'` (`ts=11`), so `'priv_exec'` (`ts=12`) does NOT fire; only the second sequence (`ts=20 -> 22`, delta `80 - 30 = 50`) emits an alert. Epoch-0 Base failed all 12 tries (`steps=['init', 'confirm']`, wrong `row['init']` lookup, broken `sort_by`); by Cycle 2, `sleep_2` one-shot the entire contract.

---

## 5. Task Group 5 (Held-Out ID): Per-Window Multi-Group Leaderboards

**Task ID:** `val_id_win_cohort_rank_08` (`split = 'val_id'`)

### Plain-English Goal
API gateway logs record `api_calls` per `(segment, org_id)` alongside an `internal_test` boolean flag. After excluding `internal_test` traffic, events are summed into fixed 35-second windows anchored at `t = 5` (`[5, 40)`, `[40, 75)`). Within **each `(window_start, segment)` pair independently**, organizations are ranked highest-to-lowest using competition ranking (`1, 1, 3`) keeping the top 2.

### Exact Task Prompt Sent to the Model
```text
Task `val_id_win_cohort_rank_08` (Windowed Multi-Key Cohort Leaderboard):
Input `stream` schema: `ts` (int), `seq` (int), `segment` (str), `org_id` (str), `api_calls` (int|float), `internal_test` (bool). `refs` is unused.
Requirements:
1. Canonicalize `stream` by `(ts, seq)` and filter out rows where `internal_test` is truthy.
2. Aggregate into tumbling windows of `size=35`, `anchor=5` grouped by `['segment', 'org_id']`, computing `call_vol` as `sum` of `'api_calls'`.
3. Within each `['window_start', 'segment']` partition, rank members by `'call_vol'` descending (highest first) using `mode='competition'` into `'cohort_rank'`, keeping `top_k=2`.
4. Return columns `['window_start', 'segment', 'cohort_rank', 'org_id', 'call_vol']` sorted by `('window_start', 'asc'), ('segment', 'asc'), ('cohort_rank', 'asc'), ('org_id', 'asc')`.

Write `def solve(stream, refs):` inside a ```python``` block.
```

### Concrete Edge-Case Test Trace (`window_boundary_partition_independence` — 1 of 8 Hidden Tests)
**Input `stream` rows:**
```json
[
  {
    "ts": 39,
    "seq": 1,
    "segment": "us",
    "org_id": "m1",
    "api_calls": 100,
    "internal_test": false
  },
  {
    "ts": 40,
    "seq": 2,
    "segment": "us",
    "org_id": "m2",
    "api_calls": 5,
    "internal_test": false
  },
  {
    "ts": 41,
    "seq": 3,
    "segment": "us",
    "org_id": "m3",
    "api_calls": 8,
    "internal_test": false
  }
]
```
**Expected Output (`solve(stream, refs)` must return this exact list):**
```json
[
  {
    "window_start": 5,
    "segment": "us",
    "cohort_rank": 1,
    "org_id": "m1",
    "call_vol": 100
  },
  {
    "window_start": 40,
    "segment": "us",
    "cohort_rank": 1,
    "org_id": "m3",
    "call_vol": 8
  },
  {
    "window_start": 40,
    "segment": "us",
    "cohort_rank": 2,
    "org_id": "m2",
    "call_vol": 5
  }
]
```

### Actual Model Trajectory: Before vs. During vs. After Self-Improvement

#### Step A — Epoch 0 Frozen Base (`Pass@1` Attempt -> `0/8` traces passed, **FAILED**)
```python
def solve(stream, refs):
    stream = stream.canonicalize().filter_rows(lambda row: not row['internal_test'])
    stream = stream.tumbling_window(size=35, anchor=5, key=['segment', 'org_id'], aggs={'call_vol': 'sum'})
    stream = stream.rank_per_key(key=['window_start', 'segment'], order_by='call_vol', descending=True, mode='competition', rank_field='cohort_rank', top_k=2)
    return stream.select_sort(columns=['window_start', 'segment', 'cohort_rank', 'org_id', 'call_vol'], sort_by=[('window_start', 'asc'), ('segment', 'asc'), ('cohort_rank', 'asc'), ('org_id', 'asc')])
```
**Verifier Counterexample Returned:**
```text
Trace `basic_leaderboard` raised RelFlowError: tumbling_window(): `aggs['call_vol']` must be a 2-tuple `(agg_op, field_name)`, e.g. `('sum', 'amount')`; got 'sum'
  Sample input events (4 rows): [{'ts': 6, 'seq': 1, 'segment': 'us', 'org_id': 'm1', 'api_calls': 10, 'internal_test': False}, {'ts': 8, 'seq': 2, 'segment': 'us', 'org_id': 'm1', 'api_calls': 20, 'internal_test': False}, {'ts': 7, 'seq': 3, 'segment': 'us', 'org_id': 'm2', 'api_calls': 25, 'internal_test': False}, {'ts': 9, 'seq': 4,
```

#### Step B — How ARES Multi-Branch Search Solved It (`6` verifier evaluations)
Using the counterexample above inside a bounded repair prompt, ARES branched and repaired the bug during search:
```python
def solve(stream, refs):
    stream = stream.canonicalize().filter_rows(lambda row: not row['internal_test'])
    stream = stream.tumbling_window(size=35, anchor=5, key=['segment', 'org_id'], aggs={'call_vol': ('sum', 'api_calls')})
    stream = stream.rank_per_key(key=['window_start', 'segment'], order_by='call_vol', descending=True, mode='competition', rank_field='cohort_rank', top_k=2)
    return stream.select_sort(columns=['window_start', 'segment', 'cohort_rank', 'org_id', 'call_vol'], sort_by=[('window_start', 'asc'), ('segment', 'asc'), ('cohort_rank', 'asc'), ('org_id', 'asc')])
```

#### Step C — Post-Sleep Self-Improved Output: Cycle 2 `LoRA` (1-Shot `Pass@1`, Closed-Book) (`8/8` Traces **PASSED** on Shot 1)
```python
def solve(stream, refs):
    stream = stream.canonicalize().filter_rows(lambda row: not row.get('internal_test'))
    stream = stream.tumbling_window(size=35, key=['segment', 'org_id'], anchor=5, aggs={'call_vol': ('sum', 'api_calls')})
    stream = stream.rank_per_key(key=['window_start', 'segment'], order_by='call_vol', descending=True, mode='competition', rank_field='cohort_rank', top_k=2)
    return stream.select_sort(columns=['window_start', 'segment', 'cohort_rank', 'org_id', 'call_vol'], sort_by=[('window_start', 'asc'), ('segment', 'asc'), ('cohort_rank', 'asc'), ('org_id', 'asc')])
```

> **What improved:** Notice the boundary test trace: `ts=39` lands in window `[5, 40)` (`org_id='m1'` ranks #1 with `100`), while exact boundary `ts=40` starts the new window `[40, 75)` where `'m3'` (`8`) and `'m2'` (`5`) get their own independent rank #1 and #2. Cycle 1 hadn't mastered this family on `Pass@1` (`0/3`), Cycle 2 Wake solved the training leaderboards, and `sleep_2` hit `3/3 (100%)` on Shot 1.

---

## 6. Unseen OOD Group 6 (3-Stage Composition): Sensor State Carry-Forward -> Stateful Fault Sequence -> Plant Windowing

**Task ID:** `val_ood_locf_cep_win_01` (`split = 'val_ood'`)

### Plain-English Goal
**Never seen in training:** Combines sensor state carry-forward, two-step sequence detection, and time-window rollups in one pipeline. Chemical plant valves emit sporadic configuration rows setting `ctrl_state` (`'auto'` vs `'manual'`) and `plant`, plus `'manual_override'` resets. The pipeline must carry `(ctrl_state, plant)` forward (12s TTL), detect `'pressure_warn'` -> `'relief_open'` sequences within 10s **only when both steps occur while `ctrl_state == 'auto'`**, and aggregate the resulting incidents into 30-second windows per `plant`.

### Exact Task Prompt Sent to the Model
```text
Task `val_ood_locf_cep_win_01` (Stateful LOCF-Gated CEP Incident Windowing):
Input `stream`: `ts` (int), `seq` (int), `valve_id` (str), `ev` (str), `ctrl_state` (str|None), `plant` (str|None), `val` (int). `refs` unused.
Requirements:
1. Canonicalize `stream` and run `impute_locf` per `'valve_id'` over `['ctrl_state', 'plant']` with `ttl=12` and `reset_on=lambda r: r['ev'] == 'manual_override'`.
2. Detect non-overlapping 2-step `cep_sequence` per `'valve_id'` (`max_span=10`, `contiguous=False`, `abort_on=lambda r: r['ev'] == 'manual_override'`):
   - `'arm'`: `r['ev'] == 'pressure_warn' and r['ctrl_state'] == 'auto'`
   - `'trip'`: `r['ev'] == 'relief_open' and r['ctrl_state'] == 'auto'`
3. Derive `plant` from `step_rows['trip']['plant']` and `severity = step_rows['trip']['val'] - step_rows['arm']['val']`.
4. Roll up matches into tumbling windows (note: `cep_sequence` sets stream timestamp to `'match_ts'`!) of `size=30`, `anchor=5` grouped by `'plant'`, computing `'max_severity': ('max', 'severity')` and `'total_span': ('sum', 'span')`.
5. Return `['window_start', 'window_end', 'plant', 'event_count', 'max_severity', 'total_span']` sorted by `('window_start', 'asc'), ('plant', 'asc')`.

Write `def solve(stream, refs):` inside a ```python``` block.
```

### Concrete Edge-Case Test Trace (`imputed_state_enables_cep` — 1 of 8 Hidden Tests)
**Input `stream` rows:**
```json
[
  {
    "ts": 6,
    "seq": 1,
    "valve_id": "d1",
    "ev": "cfg",
    "ctrl_state": "auto",
    "plant": "zA",
    "val": 0
  },
  {
    "ts": 8,
    "seq": 2,
    "valve_id": "d1",
    "ev": "pressure_warn",
    "ctrl_state": null,
    "plant": null,
    "val": 10
  },
  {
    "ts": 11,
    "seq": 3,
    "valve_id": "d1",
    "ev": "relief_open",
    "ctrl_state": null,
    "plant": null,
    "val": 28
  }
]
```
**Expected Output (`solve(stream, refs)` must return this exact list):**
```json
[
  {
    "window_start": 5,
    "window_end": 35,
    "plant": "zA",
    "event_count": 1,
    "max_severity": 18,
    "total_span": 3
  }
]
```

### Actual Model Trajectory: Before vs. During vs. After Self-Improvement

#### Step A — Epoch 0 Frozen Base (`Pass@1` Attempt -> `0/8` traces passed, **FAILED**)
```python
def solve(stream, refs):
    stream = stream.canonicalize()
    stream = stream.impute_locf(key='valve_id', fields=['ctrl_state', 'plant'], ttl=12, reset_on=lambda r: r['ev'] == 'manual_override')
    arm_seq = stream.cep_sequence(key='valve_id', steps={'arm': lambda r: r['ev'] == 'pressure_warn' and r['ctrl_state'] == 'auto'}, max_span=10, contiguous=False, abort_on=lambda r: r['ev'] == 'manual_override')
    trip_seq = stream.cep_sequence(key='valve_id', steps={'trip': lambda r: r['ev'] == 'relief_open' and r['ctrl_state'] == 'auto'}, max_span=10, contiguous=False, abort_on=lambda r: r['ev'] == 'manual_override')
    joined = arm_seq.asof_join(trip_seq, key='valve_id', fields=['val'], max_staleness=10, allow_exact=True, defaults=None, drop_unmatched=False)
    joined = joined_stream.filter_rows(derived_cols)
```
**Verifier Counterexample Returned:**
```text
Trace `imputed_state_enables_cep` raised RelFlowError: cep_sequence(): `steps` must be a list of >=2 `(step_alias, predicate_fn)` 2-tuples
  Sample input events (3 rows): [{'ts': 6, 'seq': 1, 'valve_id': 'd1', 'ev': 'cfg', 'ctrl_state': 'auto', 'plant': 'zA', 'val': 0}, {'ts': 8, 'seq': 2, 'valve_id': 'd1', 'ev': 'pressure_warn', 'ctrl_state': None, 'plant': None, 'val': 10}, {'ts': 11, 'seq': 3, 'valve_id': 'd1', 'ev': 'relief_open', 'ctrl_state': None, 'plant': None, 'val': 28}]
```

#### Step C — Post-Sleep Self-Improved Output: Cycle 1 `LoRA + Notes` (1-Shot `Pass@1` on Unseen 3-Stage OOD) (`8/8` Traces **PASSED** on Shot 1)
```python
def solve(stream, refs):
    stream = stream.canonicalize().impute_locf(key='valve_id', fields=['ctrl_state', 'plant'], ttl=12, reset_on=lambda r: r['ev'] == 'manual_override')
    stream = stream.cep_sequence(key='valve_id', steps=[('arm', lambda r: r['ev'] == 'pressure_warn' and r['ctrl_state'] == 'auto'), ('trip', lambda r: r['ev'] == 'relief_open' and r['ctrl_state'] == 'auto')], max_span=10, contiguous=False, abort_on=lambda r: r['ev'] == 'manual_override')
    stream = stream.derive(plant=lambda row: row.get('step_rows', {}).get('trip', {}).get('plant'), severity=lambda row: row.get('step_rows', {}).get('trip', {}).get('val') - row.get('step_rows', {}).get('arm', {}).get('val'))
    stream = stream.tumbling_window(size=30, key='plant', anchor=5, aggs={'max_severity': ('max', 'severity'), 'total_span': ('sum', 'span')})
    return stream.select_sort(columns=['window_start', 'window_end', 'plant', 'event_count', 'max_severity', 'total_span'], sort_by=[('window_start', 'asc'), ('plant', 'asc')])
```

> **What improved:** Even though `'impute_locf -> cep_sequence -> tumbling_window'` NEVER appeared together in training, learning each operator's individual contract in Cycle 1 let `sleep_1` compose all 3 stages cleanly on the first try (`8/8` traces), whereas Epoch-0 Base tried calling `cep_sequence` twice with single-step dicts and joining them.

---

## 7. Unseen OOD Group 7 (4-Stage Composition): Dual Historical Joins (< & <=) -> Risk-Breach Sessions -> Desk Triage

**Task ID:** `val_ood_dual_asof_breach_03` (`split = 'val_ood'`)

### Plain-English Goal
**Never seen in training:** Chains **two different historical joins** with sessionization and ranking. Incoming trading orders (`units`) are first priced against `'oracle_px'` using a **strict `<` join** (max 18s old, dropping unpriced orders), and second matched against `'exposure_caps'` using an **inclusive `<=` join** (defaulting to `$1000.0` when an account has no cap entry). Orders breaching their cap (`units * px > cap`) are grouped into consecutive breach sessions (`gap=7, max_span=18`) and ranked top-2 per regional desk.

### Exact Task Prompt Sent to the Model
```text
Task `val_ood_dual_asof_breach_03` (Dual As-Of Risk Breach Sessionizer & Desk Triage):
Input `stream`: `ts` (int), `seq` (int), `region_desk` (str), `subacct_id` (str), `symbol` (str), `units` (float).
References:
  - `refs['oracle_px']`: `ts` (int), `seq` (int), `symbol` (str), `mid` (float)
  - `refs['exposure_caps']`: `ts` (int), `seq` (int), `subacct_id` (str), `max_notional` (float)
Requirements:
1. Canonicalize `stream`.
2. First `asof_join` against `refs['oracle_px']` on `'symbol'` (`fields={'px': 'mid'}`) with STRICT prior causality (`allow_exact=False`), `max_staleness=18`, and `drop_unmatched=True`.
3. Second `asof_join` against `refs['exposure_caps']` on `'subacct_id'` (`fields={'cap': 'max_notional'}`) with INCLUSIVE causality (`allow_exact=True`), unlimited staleness (`max_staleness=None`), and `defaults={'cap': 1000.0}`.
4. Derive `notional = round(row['units'] * row['px'], 4)` and `excess = round(notional - row['cap'], 4)`, keeping strictly breaching orders (`excess > 0`).
5. Sessionize breaches per `['region_desk', 'subacct_id']` (`gap=7`, `max_span=18`), computing `'peak_excess': ('max', 'excess')` and `'total_excess': ('sum', 'excess')`.
6. Rank breach sessions per `'region_desk'` by `'total_excess'` descending (`mode='dense'`, `rank_field='breach_rank'`, `top_k=2`).
7. Return `['region_desk', 'breach_rank', 'subacct_id', 'session_id', 'start_ts', 'event_count', 'total_excess', 'peak_excess']` sorted by `('region_desk', 'asc'), ('breach_rank', 'asc'), ('start_ts', 'asc'), ('subacct_id', 'asc')`.

Write `def solve(stream, refs):` inside a ```python``` block.
```

### Concrete Edge-Case Test Trace (`dual_causality_strict_vs_inclusive` — 1 of 8 Hidden Tests)
**Input `stream` rows:**
```json
[
  {
    "ts": 20,
    "seq": 1,
    "region_desk": "fx",
    "subacct_id": "a1",
    "symbol": "EUR",
    "units": 100.0
  },
  {
    "ts": 22,
    "seq": 2,
    "region_desk": "fx",
    "subacct_id": "a1",
    "symbol": "EUR",
    "units": 120.0
  }
]
```
**Input `refs` streams:**
```json
{
  "oracle_px": [
    {
      "ts": 15,
      "seq": 1,
      "symbol": "EUR",
      "mid": 10.0
    },
    {
      "ts": 20,
      "seq": 2,
      "symbol": "EUR",
      "mid": 12.0
    }
  ],
  "exposure_caps": [
    {
      "ts": 20,
      "seq": 1,
      "subacct_id": "a1",
      "max_notional": 900.0
    }
  ]
}
```
**Expected Output (`solve(stream, refs)` must return this exact list):**
```json
[
  {
    "region_desk": "fx",
    "breach_rank": 1,
    "subacct_id": "a1",
    "session_id": 0,
    "start_ts": 20,
    "event_count": 2,
    "total_excess": 640.0,
    "peak_excess": 540.0
  }
]
```

### Actual Model Trajectory: Before vs. During vs. After Self-Improvement

#### Step A — Epoch 0 Frozen Base (`Pass@1` Attempt -> `7/8` traces passed, **FAILED**)
```python
def solve(stream, refs):
    stream = stream.canonicalize()
    stream = stream.asof_join(right=refs['oracle_px'], key='symbol', fields={'px': 'mid'}, allow_exact=False, max_staleness=18, drop_unmatched=True)
    stream = stream.asof_join(right=refs['exposure_caps'], key='subacct_id', fields={'cap': 'max_notional'}, allow_exact=True, max_staleness=None, defaults={'cap': 1000.0}, drop_unmatched=True)
    stream = stream.derive(notional=lambda row: round(row['units'] * row['px'], 4), excess=lambda row: round(row['notional'] - row['cap'], 4))
    stream = stream.filter_rows(lambda row: row['excess'] > 0)
    stream = stream.sessionize(key=['region_desk', 'subacct_id'], gap=7, max_span=18, aggs={'peak_excess': ('max', 'excess'), 'total_excess': ('sum', 'excess')})
    stream = stream.rank_per_key(key='region_desk', order_by='total_excess', descending=True, mode='dense', rank_field='breach_rank', top_k=2)
    return stream.select_sort(columns=['region_desk', 'breach_rank', 'subacct_id', 'session_id', 'start_ts', 'event_count', 'total_excess', 'peak_excess'], sort_by=[('region_desk', 'asc'), ('breach_rank', 'asc'), ('start_ts', 'asc'), ('subacct_id', 'asc')])
```
**Verifier Counterexample Returned:**
```text
Trace `default_cap_and_non_breach_filtered` output mismatch:
  Input events: [{'ts': 30, 'seq': 1, 'region_desk': 'eq', 'subacct_id': 'unlisted', 'symbol': 'AAPL', 'units': 50.0}, {'ts': 32, 'seq': 2, 'region_desk': 'eq', 'subacct_id': 'unlisted', 'symbol': 'AAPL', 'units': 80.0}]
  Input refs: {'oracle_px': [{'ts': 25, 'seq': 1, 'symbol': 'AAPL', 'mid': 15.0}], 'exposure_caps': []}
  Expected (1 rows): [{'region_desk': 'eq', 'breach_rank': 1, 'subacct_id': 'unlisted', 'session_id': 0, 'start_ts
```

#### Step B — How ARES Multi-Branch Search Solved It (`2` verifier evaluations)
Using the counterexample above inside a bounded repair prompt, ARES branched and repaired the bug during search:
```python
def solve(stream, refs):
    stream = stream.canonicalize()
    stream = stream.asof_join(right=refs['oracle_px'], key='symbol', fields={'px': 'mid'}, allow_exact=False, max_staleness=18, drop_unmatched=True)
    stream = stream.asof_join(right=refs['exposure_caps'], key='subacct_id', fields={'cap': 'max_notional'}, allow_exact=True, max_staleness=None, defaults={'cap': 1000.0})
    stream = stream.derive(notional=lambda row: round(row['units'] * row['px'], 4), excess=lambda row: round(row['notional'] - row['cap'], 4))
    stream = stream.filter_rows(lambda row: row['excess'] > 0)
    stream = stream.sessionize(key=['region_desk', 'subacct_id'], gap=7, max_span=18, aggs={'peak_excess': ('max', 'excess'), 'total_excess': ('sum', 'excess')})
    stream = stream.rank_per_key(key='region_desk', order_by='total_excess', descending=True, mode='dense', rank_field='breach_rank', top_k=2)
    return stream.select_sort(columns=['region_desk', 'breach_rank', 'subacct_id', 'session_id', 'start_ts', 'event_count', 'total_excess', 'peak_excess'], sort_by=[('region_desk', 'asc'), ('breach_rank', 'asc'), ('start_ts', 'asc'), ('subacct_id', 'asc')])
```

#### Step C — Post-Sleep Self-Improved Output: Cycle 2 `LoRA` (1-Shot `Pass@1` on Unseen 4-Stage OOD) (`8/8` Traces **PASSED** on Shot 1)
```python
def solve(stream, refs):
    stream = stream.canonicalize()
    stream = stream.asof_join(right=refs['oracle_px'], key='symbol', fields={'px': 'mid'}, allow_exact=False, max_staleness=18, drop_unmatched=True)
    stream = stream.asof_join(right=refs['exposure_caps'], key='subacct_id', fields={'cap': 'max_notional'}, allow_exact=True, max_staleness=None, defaults={'cap': 1000.0})
    stream = stream.derive(notional=lambda row: round(row['units'] * row['px'], 4), excess=lambda row: round(row['notional'] - row['cap'], 4))
    stream = stream.filter_rows(lambda row: row['excess'] > 0)
    stream = stream.sessionize(key=['region_desk', 'subacct_id'], gap=7, max_span=18, aggs={'peak_excess': ('max', 'excess'), 'total_excess': ('sum', 'excess')})
    stream = stream.rank_per_key(key='region_desk', order_by='total_excess', descending=True, mode='dense', rank_field='breach_rank', top_k=2)
    return stream.select_sort(columns=['region_desk', 'breach_rank', 'subacct_id', 'session_id', 'start_ts', 'event_count', 'total_excess', 'peak_excess'], sort_by=[('region_desk', 'asc'), ('breach_rank', 'asc'), ('start_ts', 'asc'), ('subacct_id', 'asc')])
```

> **What improved:** Look closely at why Epoch-0 Base scored `7/8` (**FAILED**): on the second `asof_join` (`exposure_caps`), it copied `drop_unmatched=True` from the first join—accidentally dropping unlisted accounts instead of applying `defaults={'cap': 1000.0}`! ARES caught that exact 1-trace counterexample in 2 steps, and `sleep_2` got all `8/8` traces right on Shot 1.

---

## 8. Unseen OOD Group 8 (4-Stage Composition): Late Packet Cleaning -> Customer Sessions -> Session-Start FX Lookup -> Country Ranking

**Task ID:** `val_ood_session_asof_rank_00` (`split = 'val_ood'`)

### Plain-English Goal
**Never seen in training:** Cleans out-of-order late arrivals (`max_lateness=8`) and duplicate transaction IDs (`horizon=4`), groups charges into customer sessions (`gap=6, max_span=15`)—which shifts each emitted session record's timestamp to `start_ts`—then performs a **strictly prior `<` foreign-exchange lookup at each session's `start_ts`** (fallback rate `1.0`), computes billed USD, and ranks the top 2 sessions per country.

### Exact Task Prompt Sent to the Model
```text
Task `val_ood_session_asof_rank_00` (End-to-End Sessionized Point-in-Time Billing Leaderboard):
Input `stream`: `ts` (int), `seq` (int), `ingest_ts` (int), `cust_id` (str), `tx_id` (str), `country` (str), `charge` (float).
Reference `refs['fx_rates']`: `ts` (int), `seq` (int), `cust_id` (str), `usd_rate` (float).
Requirements:
1. Drop late events (`max_lateness=8`), canonicalize, and deduplicate `['cust_id', 'tx_id']` within `horizon=4` (`keep='first'`).
2. Sessionize per `'cust_id'` (`gap=6`, `max_span=15`), aggregating `'gross'` = `('sum', 'charge')` and `'country'` = `('first', 'country')`.
3. Enrich each session AT ITS `start_ts` via `asof_join` against `refs['fx_rates']` on `'cust_id'`, mapping `'usd_rate'` -> `'mult'` with strictly prior (`allow_exact=False`), `max_staleness=25`, and fallback `defaults={'mult': 1.0}`.
4. Derive `billed = round(row['gross'] * row['mult'], 4)` and rank sessions per `'country'` (`order_by='billed'`, descending, `mode='dense'`, `rank_field='rk'`, `top_k=2`).
5. Return `['country', 'rk', 'cust_id', 'session_id', 'start_ts', 'billed']` sorted by `('country', 'asc'), ('rk', 'asc'), ('start_ts', 'asc'), ('cust_id', 'asc')`.

Write `def solve(stream, refs):` inside a ```python``` block.
```

### Concrete Edge-Case Test Trace (`session_start_asof_causality` — 1 of 8 Hidden Tests)
**Input `stream` rows:**
```json
[
  {
    "ts": 20,
    "seq": 1,
    "ingest_ts": 1,
    "cust_id": "c1",
    "tx_id": "t1",
    "country": "na",
    "charge": 10.0
  },
  {
    "ts": 25,
    "seq": 2,
    "ingest_ts": 2,
    "cust_id": "c1",
    "tx_id": "t2",
    "country": "na",
    "charge": 15.0
  },
  {
    "ts": 37,
    "seq": 3,
    "ingest_ts": 3,
    "cust_id": "c1",
    "tx_id": "t3",
    "country": "na",
    "charge": 20.0
  }
]
```
**Input `refs` streams:**
```json
{
  "fx_rates": [
    {
      "ts": 18,
      "seq": 1,
      "cust_id": "c1",
      "usd_rate": 1.5
    },
    {
      "ts": 20,
      "seq": 2,
      "cust_id": "c1",
      "usd_rate": 2.0
    },
    {
      "ts": 21,
      "seq": 3,
      "cust_id": "c1",
      "usd_rate": 3.0
    }
  ]
}
```
**Expected Output (`solve(stream, refs)` must return this exact list):**
```json
[
  {
    "country": "na",
    "rk": 1,
    "cust_id": "c1",
    "session_id": 1,
    "start_ts": 37,
    "billed": 60.0
  },
  {
    "country": "na",
    "rk": 2,
    "cust_id": "c1",
    "session_id": 0,
    "start_ts": 20,
    "billed": 37.5
  }
]
```

### Actual Model Trajectory: Before vs. During vs. After Self-Improvement

#### Step A — Epoch 0 Frozen Base (`Pass@1` Attempt -> `0/8` traces passed, **FAILED**)
```python
def solve(stream, refs):
    stream = stream.drop_late(max_lateness=8).canonicalize().dedup_within(key=['cust_id', 'tx_id'], horizon=4, keep='first')
    stream = stream.sessionize(key='cust_id', gap=6, max_span=15, aggs={'gross': ('sum', 'charge'), 'country': ('first', 'country')})
    stream = stream.asof_join(right=refs['fx_rates'], key='cust_id', fields=['usd_rate'], max_staleness=25, allow_exact=False, defaults={'mult': 1.0})
    stream = stream.derive(billed=round(row['gross'] * row['mult'], 4)).rank_per_key(key='cust_id', order_by='billed', descending=True, mode='dense', rank_field='rk', top_k=2)
    return stream.select_sort(columns=['country', 'rk', 'cust_id', 'session_id', 'start_ts', 'billed'], sort_by=[('country', 'asc'), ('rk', 'asc'), ('start_ts', 'asc'), ('cust_id', 'asc')])
```
**Verifier Counterexample Returned:**
```text
Trace `session_start_asof_causality` raised NameError: name 'row' is not defined
```

#### Step C — Post-Sleep Self-Improved Output: Cycle 1 `LoRA + Notes` (1-Shot `Pass@1` on Unseen 4-Stage OOD) (`8/8` Traces **PASSED** on Shot 1)
```python
def solve(stream, refs):
    stream = stream.drop_late(max_lateness=8, ingest_field='ingest_ts')
    stream = stream.canonicalize()
    stream = stream.dedup_within(key=('cust_id', 'tx_id'), horizon=4, keep='first')
    stream = stream.sessionize(key='cust_id', gap=6, max_span=15, aggs={'gross': ('sum', 'charge'), 'country': ('first', 'country')})
    stream = stream.asof_join(right=refs['fx_rates'], key='cust_id', fields=['usd_rate'], max_staleness=25, allow_exact=False, defaults={'usd_rate': 1.0}).derive(usd_rate=lambda row: row['usd_rate'], mult=lambda row: row['usd_rate'])
    stream = stream.derive(billed=lambda row: round(row['gross'] * row['mult'], 4))
    stream = stream.rank_per_key(key='country', order_by='billed', descending=True, mode='dense', rank_field='rk', top_k=2)
    return stream.select_sort(columns=['country', 'rk', 'cust_id', 'session_id', 'start_ts', 'billed'], sort_by=[('country', 'asc'), ('rk', 'asc'), ('start_ts', 'asc'), ('cust_id', 'asc')])
```

> **What improved:** Epoch-0 Base made **three simultaneous bugs** on Shot 1: (1) mismatched `fields=['usd_rate']` with `defaults={'mult': 1.0}`, (2) wrote `derive(billed=round(row[...]))` without `lambda row:` (`NameError`), and (3) ranked per `'cust_id'` instead of `'country'`. After Cycle 1 Sleep, `sleep_1` resolved all three bugs simultaneously on a 4-stage pipeline never seen in training.

---
