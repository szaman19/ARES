"""Deterministic Temporal-Relational Event Stream Algebra Engine (`RelFlow`).

Designed as a clean, realistic systems/query formalism where:
  - Primitives are orthogonal, immutable stream operators over event dicts.
  - Stateful temporal operators enforce strict ordering, watermark causality,
    half-open window alignment, bounded-TTL carry-forward, and point-in-time joins.
  - Candidate programs are pure Python functions `solve(events, refs) -> list[dict]`
    verified in <2ms against adversarial micro-traces (out-of-order arrivals,
    exact boundary timestamps, future-leakage traps, TTL/span caps, empty streams).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable


class RelFlowError(Exception):
    """Base error raised for RelFlow contract or schema violations."""


class StreamOrderError(RelFlowError):
    """Raised when a stateful temporal operator receives a non-canonicalized stream."""


def _clone_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


class EventStream:
    """Immutable temporal event stream with algebraic relational & window operators."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        ts_field: str = "ts",
        seq_field: str = "seq",
        is_canonical: bool = False,
    ) -> None:
        self._rows: list[dict[str, Any]] = _clone_rows(rows)
        self.ts_field = ts_field
        self.seq_field = seq_field
        self.is_canonical = is_canonical

    @classmethod
    def from_records(
        cls,
        rows: list[dict[str, Any]],
        *,
        ts_field: str = "ts",
        seq_field: str = "seq",
    ) -> EventStream:
        return cls(rows, ts_field=ts_field, seq_field=seq_field, is_canonical=False)

    def _internal_records(self) -> list[dict[str, Any]]:
        return _clone_rows(self._rows)

    def _require_canonical(self, op_name: str) -> None:
        if not self.is_canonical:
            raise StreamOrderError(
                f"{op_name}() requires a canonicalized stream; call .canonicalize() "
                f"before stateful temporal operators (order by ({self.ts_field!r}, {self.seq_field!r}))."
            )
        # Also verify monotonic (ts, seq) in case derive() mutated ts
        prev: tuple[float, int] | None = None
        for r in self._rows:
            if self.ts_field not in r:
                raise RelFlowError(f"{op_name}(): missing timestamp field {self.ts_field!r} in row {r}")
            cur = (float(r[self.ts_field]), int(r.get(self.seq_field, 0)))
            if prev is not None and cur < prev:
                raise StreamOrderError(
                    f"{op_name}(): stream order violated at {cur} < {prev}; re-run .canonicalize()."
                )
            prev = cur

    def canonicalize(self) -> EventStream:
        """Sort records deterministically by `(ts_field, seq_field)` ascending and mark canonical."""
        for idx, r in enumerate(self._rows):
            if self.ts_field not in r:
                raise RelFlowError(f"canonicalize(): row {idx} missing {self.ts_field!r}")
        ordered = sorted(
            enumerate(self._rows),
            key=lambda item: (float(item[1][self.ts_field]), int(item[1].get(self.seq_field, item[0])), item[0]),
        )
        return EventStream(
            [r for _, r in ordered],
            ts_field=self.ts_field,
            seq_field=self.seq_field,
            is_canonical=True,
        )

    def drop_late(
        self,
        *,
        max_lateness: int | float,
        ingest_field: str = "ingest_ts",
    ) -> EventStream:
        """Drop late-arriving events using a running watermark tracked on ARRIVAL order (`ingest_field`).

        Semantics:
          - Iterates events in arrival order sorted by `(ingest_field, seq_field)`.
          - Running `max_event_ts` tracks the maximum `ts_field` observed so far.
          - Watermark BEFORE accepting the current event is `wm = max_event_ts_so_far - max_lateness`.
          - An event with `event_ts < wm` is strictly late and dropped (it does NOT advance `max_event_ts`).
          - Preserves `is_canonical=False` because output is in ingest order; call `.canonicalize()` next!
        """
        if max_lateness < 0:
            raise RelFlowError("drop_late(): max_lateness must be >= 0")
        ordered_arrival = sorted(
            enumerate(self._rows),
            key=lambda item: (
                float(item[1][ingest_field]) if ingest_field in item[1] else float(item[1][self.ts_field]),
                int(item[1].get(self.seq_field, item[0])),
                item[0],
            ),
        )
        kept: list[dict[str, Any]] = []
        max_seen_ts: float | None = None
        for _, r in ordered_arrival:
            ev_ts = float(r[self.ts_field])
            if max_seen_ts is not None and ev_ts < (max_seen_ts - float(max_lateness)):
                continue
            kept.append(dict(r))
            if max_seen_ts is None or ev_ts > max_seen_ts:
                max_seen_ts = ev_ts
        return EventStream(kept, ts_field=self.ts_field, seq_field=self.seq_field, is_canonical=False)

    def filter_rows(self, predicate: Callable[[dict[str, Any]], bool]) -> EventStream:
        """Keep rows where `predicate(row)` returns truthy. Preserves canonical order."""
        if not callable(predicate):
            raise RelFlowError("filter_rows(): predicate must be callable")
        kept: list[dict[str, Any]] = []
        for r in self._rows:
            try:
                ok = bool(predicate(dict(r)))
            except KeyError as exc:
                raise RelFlowError(f"filter_rows(): missing column {exc}; available row keys: {list(r.keys())}") from exc
            if ok:
                kept.append(dict(r))
        return EventStream(
            kept,
            ts_field=self.ts_field,
            seq_field=self.seq_field,
            is_canonical=self.is_canonical,
        )

    def derive(self, **computed: Callable[[dict[str, Any]], Any]) -> EventStream:
        """Compute new or updated fields `field=fn(row)` in argument order."""
        out: list[dict[str, Any]] = []
        mutates_order = (self.ts_field in computed) or (self.seq_field in computed)
        for r in self._rows:
            nr = dict(r)
            for col, fn in computed.items():
                if not callable(fn):
                    raise RelFlowError(f"derive(): {col!r} value must be a callable lambda row: ..., got {type(fn).__name__}")
                try:
                    nr[col] = fn(dict(nr))
                except KeyError as exc:
                    raise RelFlowError(f"derive({col!r}): missing column {exc}; available row keys: {list(nr.keys())}") from exc
            out.append(nr)
        return EventStream(
            out,
            ts_field=self.ts_field,
            seq_field=self.seq_field,
            is_canonical=(self.is_canonical and not mutates_order),
        )

    def dedup_within(
        self,
        *,
        key: str | tuple[str, ...] | list[str],
        horizon: int | float,
        keep: str = "first",
    ) -> EventStream:
        """Suppress duplicate keys within `horizon` time units on a canonical stream.

        Semantics:
          - `keep="first"`: emit the first occurrence at `t0`; suppress subsequent occurrences
            of the same key with `t - t0 <= horizon` (measured from the LAST KEPT event `t0`, NOT sliding!).
          - `keep="last"`: partition same-key bursts where consecutive gap `<= horizon`? No:
            within each cluster where `t_next - cluster_start_ts <= horizon`, emit ONLY the last event
            of that `[cluster_start_ts, cluster_start_ts + horizon]` suppression window, preserving overall canonical order.
        """
        self._require_canonical("dedup_within")
        if horizon < 0:
            raise RelFlowError("dedup_within(): horizon must be >= 0")
        if keep not in ("first", "last"):
            raise RelFlowError("dedup_within(): keep must be 'first' or 'last'")
        keys = (key,) if isinstance(key, str) else tuple(key)

        if keep == "first":
            last_kept_ts: dict[tuple[Any, ...], float] = {}
            out: list[dict[str, Any]] = []
            for r in self._rows:
                k = tuple(r[c] for c in keys)
                t = float(r[self.ts_field])
                if k in last_kept_ts and (t - last_kept_ts[k]) <= float(horizon):
                    continue
                last_kept_ts[k] = t
                out.append(dict(r))
            return EventStream(out, ts_field=self.ts_field, seq_field=self.seq_field, is_canonical=True)

        # keep == "last": anchor window at cluster_start_ts; replace candidate while t - anchor <= horizon
        clusters: dict[tuple[Any, ...], tuple[float, int, dict[str, Any]]] = {}
        emitted_indexed: list[tuple[int, dict[str, Any]]] = []
        for idx, r in enumerate(self._rows):
            k = tuple(r[c] for c in keys)
            t = float(r[self.ts_field])
            if k not in clusters:
                clusters[k] = (t, idx, dict(r))
            else:
                anchor_t, _prev_idx, prev_row = clusters[k]
                if (t - anchor_t) <= float(horizon):
                    clusters[k] = (anchor_t, idx, dict(r))
                else:
                    emitted_indexed.append((_prev_idx, prev_row))
                    clusters[k] = (t, idx, dict(r))
        for _anchor_t, idx, row in clusters.values():
            emitted_indexed.append((idx, row))
        emitted_indexed.sort(key=lambda pair: pair[0])
        return EventStream(
            [row for _, row in emitted_indexed],
            ts_field=self.ts_field,
            seq_field=self.seq_field,
            is_canonical=True,
        )

    def impute_locf(
        self,
        *,
        key: str | tuple[str, ...] | list[str],
        fields: list[str] | tuple[str, ...],
        ttl: int | float | None = None,
        reset_on: Callable[[dict[str, Any]], bool] | None = None,
    ) -> EventStream:
        """Last-Observation-Carried-Forward per `key` on a canonical stream.

        Semantics:
          - If `reset_on(row)` is provided and truthy for `row`, cached state for `key` is cleared
            BEFORE imputing `row` (though non-None values present on `row` itself still seed state
            UNLESS those fields are None on `row`).
          - Any field in `fields` whose value is `None` (or missing) is filled from the most recent
            non-None observation for `key`, PROVIDED `ttl is None or (row_ts - obs_ts) <= ttl`.
          - Whenever `row` originally carries a non-None value for field `f`, `obs_ts[f]` updates to `row_ts`.
        """
        self._require_canonical("impute_locf")
        keys = (key,) if isinstance(key, str) else tuple(key)
        state: dict[tuple[Any, ...], dict[str, tuple[float, Any]]] = {}
        out: list[dict[str, Any]] = []

        for r in self._rows:
            k = tuple(r[c] for c in keys)
            t = float(r[self.ts_field])
            if reset_on is not None and bool(reset_on(dict(r))):
                state.pop(k, None)
            mem = state.setdefault(k, {})
            nr = dict(r)
            for f in fields:
                val = nr.get(f, None)
                if val is not None:
                    mem[f] = (t, val)
                else:
                    if f in mem:
                        obs_t, obs_val = mem[f]
                        if ttl is None or (t - obs_t) <= float(ttl):
                            nr[f] = obs_val
                        else:
                            nr[f] = None
                    else:
                        nr[f] = None
            out.append(nr)
        return EventStream(out, ts_field=self.ts_field, seq_field=self.seq_field, is_canonical=True)

    def asof_join(
        self,
        right: EventStream | list[dict[str, Any]],
        *,
        key: str | tuple[str, ...] | list[str],
        fields: list[str] | dict[str, str],
        max_staleness: int | float | None = None,
        allow_exact: bool = True,
        defaults: dict[str, Any] | None = None,
        drop_unmatched: bool = False,
    ) -> EventStream:
        """Causal point-in-time backward join against `right` (`right_ts <= left_ts` or `<` if `allow_exact=False`).

        Semantics:
          - Left stream MUST be canonicalized. `right` is canonicalized internally by `(right_ts, right_seq)`.
          - Matches the latest `right` record for `key` with:
              * `right_ts <= left_ts` when `allow_exact=True`
              * `right_ts < left_ts` when `allow_exact=False` (strict causal past — prevents same-tick leakage)
            and `max_staleness is None or (left_ts - right_ts) <= max_staleness`.
          - Ties on identical `right_ts` pick the record with largest `seq`.
          - `fields`: list of right columns to copy under same name, OR `{out_col: right_col}` mapping.
          - If unmatched: drops row when `drop_unmatched=True`, else populates `defaults.get(out_col, None)`.
        """
        self._require_canonical("asof_join")
        keys = (key,) if isinstance(key, str) else tuple(key)
        right_stream = (
            right.canonicalize()
            if isinstance(right, EventStream)
            else EventStream.from_records(right, ts_field=self.ts_field, seq_field=self.seq_field).canonicalize()
        )
        if isinstance(fields, (list, tuple)):
            field_map = {str(f): str(f) for f in fields}
        else:
            field_map = {}
            for out_col, r_col in dict(fields).items():
                field_map[str(out_col)] = str(r_col)
        defs = defaults or {}

        if right_stream._rows:
            sample_r_keys = set(right_stream._rows[0].keys())
            for out_col, r_col in field_map.items():
                if r_col not in sample_r_keys:
                    raise RelFlowError(
                        f"asof_join(): right column {r_col!r} (mapped to {out_col!r}) not in right stream keys {sorted(sample_r_keys)}. "
                        f"Note: `fields={{out_col: right_col}}` maps output name -> right stream column name."
                    )

        by_key: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for rr in right_stream._internal_records():
            rk = tuple(rr[c] for c in keys)
            by_key.setdefault(rk, []).append(rr)

        out: list[dict[str, Any]] = []
        for lr in self._rows:
            lk = tuple(lr[c] for c in keys)
            lt = float(lr[self.ts_field])
            candidates = by_key.get(lk, [])
            matched: dict[str, Any] | None = None
            for rr in candidates:
                rt = float(rr[right_stream.ts_field])
                if (rt <= lt) if allow_exact else (rt < lt):
                    if max_staleness is None or (lt - rt) <= float(max_staleness):
                        matched = rr
                else:
                    break
            if matched is None:
                if drop_unmatched:
                    continue
                nr = dict(lr)
                for out_col in field_map:
                    nr[out_col] = defs.get(out_col, None)
                out.append(nr)
            else:
                nr = dict(lr)
                for out_col, r_col in field_map.items():
                    nr[out_col] = matched.get(r_col, defs.get(out_col, None))
                out.append(nr)

        return EventStream(out, ts_field=self.ts_field, seq_field=self.seq_field, is_canonical=True)

    def sessionize(
        self,
        *,
        key: str | tuple[str, ...] | list[str],
        gap: int | float,
        max_span: int | float | None = None,
        aggs: dict[str, tuple[str, str | None]] | None = None,
    ) -> EventStream:
        """Group canonical events per `key` into sessions and emit one summary record per session.

        Session split rule (CRITICAL):
          - A new session starts when `(ev_ts - prev_ev_ts) > gap` (strictly greater than `gap`), OR
          - `max_span is not None and (ev_ts - session_start_ts) > max_span` (hard duration cap from session start!).

        Output record per session (ordered canonically by `(session_start_ts, first_seq)`):
          - Key column(s)
          - `session_id`: 0-based integer index per `key` (`0, 1, 2, ...`)
          - `start_ts`: timestamp of first event in session (`ts_field` is set to `"start_ts"` on returned stream!)
          - `end_ts`: timestamp of last event in session
          - `duration`: `end_ts - start_ts`
          - `event_count`: number of events in session
          - Custom `aggs`: `{out_col: (agg_op, field_name)}` supporting:
              `"sum"`, `"min"`, `"max"`, `"mean"`, `"first"`, `"last"`, `"count_distinct"`, `"collect"`
        """
        self._require_canonical("sessionize")
        if gap < 0:
            raise RelFlowError("sessionize(): gap must be >= 0")
        keys = (key,) if isinstance(key, str) else tuple(key)
        agg_spec = _validate_aggs("sessionize", aggs)

        active: dict[tuple[Any, ...], list[tuple[int, dict[str, Any]]]] = {}
        session_counter: dict[tuple[Any, ...], int] = {}
        completed: list[tuple[float, int, dict[str, Any]]] = []

        def _flush(k: tuple[Any, ...], items: list[tuple[int, dict[str, Any]]]) -> None:
            sid = session_counter.get(k, 0)
            session_counter[k] = sid + 1
            rows_s = [r for _, r in items]
            first_idx = items[0][0]
            s_ts = int(rows_s[0][self.ts_field]) if isinstance(rows_s[0][self.ts_field], int) else rows_s[0][self.ts_field]
            e_ts = int(rows_s[-1][self.ts_field]) if isinstance(rows_s[-1][self.ts_field], int) else rows_s[-1][self.ts_field]
            rec: dict[str, Any] = {}
            for c, kv in zip(keys, k, strict=True):
                rec[c] = kv
            rec["session_id"] = sid
            rec["start_ts"] = s_ts
            rec["end_ts"] = e_ts
            rec["duration"] = e_ts - s_ts
            rec["event_count"] = len(rows_s)
            for out_col, (op, col) in agg_spec.items():
                rec[out_col] = _compute_agg(op, col, rows_s)
            completed.append((float(s_ts), first_idx, rec))

        for idx, r in enumerate(self._rows):
            k = tuple(r[c] for c in keys)
            t = float(r[self.ts_field])
            if k not in active:
                active[k] = [(idx, r)]
            else:
                cur_items = active[k]
                prev_t = float(cur_items[-1][1][self.ts_field])
                start_t = float(cur_items[0][1][self.ts_field])
                gap_exceeded = (t - prev_t) > float(gap)
                span_exceeded = (max_span is not None) and ((t - start_t) > float(max_span))
                if gap_exceeded or span_exceeded:
                    _flush(k, cur_items)
                    active[k] = [(idx, r)]
                else:
                    cur_items.append((idx, r))

        for k, cur_items in active.items():
            if cur_items:
                _flush(k, cur_items)

        completed.sort(key=lambda item: (item[0], item[1]))
        out_rows = []
        for pos, (_, _, rec) in enumerate(completed):
            rec["seq"] = pos
            out_rows.append(rec)
        return EventStream(out_rows, ts_field="start_ts", seq_field="seq", is_canonical=True)

    def tumbling_window(
        self,
        *,
        size: int | float,
        key: str | tuple[str, ...] | list[str] | None = None,
        anchor: int | float = 0,
        aggs: dict[str, tuple[str, str | None]] | None = None,
    ) -> EventStream:
        """Half-open `[window_start, window_end)` tumbling aggregation on a canonical stream.

        Alignment formula:
          `window_start = math.floor((ts - anchor) / size) * size + anchor`
          `window_end = window_start + size`
          (So an event with `ts == window_end` belongs to the NEXT window `[window_end, window_end + size)`!)

        Output record per non-empty `(window_start, key)`:
          - `window_start`, `window_end` (`ts_field` on returned stream is `"window_start"`)
          - Key column(s) (if `key` is specified)
          - `event_count`
          - Custom `aggs`: `{out_col: (agg_op, field_name)}`
        """
        self._require_canonical("tumbling_window")
        if size <= 0:
            raise RelFlowError("tumbling_window(): size must be > 0")
        keys: tuple[str, ...] = () if key is None else ((key,) if isinstance(key, str) else tuple(key))
        agg_spec = _validate_aggs("tumbling_window", aggs)
        use_int = isinstance(size, int) and isinstance(anchor, int)

        buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        first_seen_order: dict[tuple[Any, ...], int] = {}

        for idx, r in enumerate(self._rows):
            raw_t = r[self.ts_field]
            if use_int and isinstance(raw_t, int):
                w_start: int | float = ((raw_t - int(anchor)) // int(size)) * int(size) + int(anchor)
                w_end: int | float = w_start + int(size)
            else:
                w_idx = math.floor((float(raw_t) - float(anchor)) / float(size))
                w_start = w_idx * float(size) + float(anchor)
                w_end = w_start + float(size)
            k_vals = tuple(r[c] for c in keys)
            b_key = (w_start, w_end, *k_vals)
            if b_key not in buckets:
                buckets[b_key] = []
                first_seen_order[b_key] = idx
            buckets[b_key].append(r)

        ordered_bkeys = sorted(
            buckets.keys(),
            key=lambda bk: (float(bk[0]), bk[2:], first_seen_order[bk]),
        )
        out_rows: list[dict[str, Any]] = []
        for pos, bk in enumerate(ordered_bkeys):
            w_start, w_end = bk[0], bk[1]
            k_vals = bk[2:]
            rows_b = buckets[bk]
            rec: dict[str, Any] = {"window_start": w_start, "window_end": w_end}
            for c, kv in zip(keys, k_vals, strict=True):
                rec[c] = kv
            rec["event_count"] = len(rows_b)
            for out_col, (op, col) in agg_spec.items():
                rec[out_col] = _compute_agg(op, col, rows_b)
            rec["seq"] = pos
            out_rows.append(rec)

        return EventStream(out_rows, ts_field="window_start", seq_field="seq", is_canonical=True)

    def cep_sequence(
        self,
        *,
        key: str | tuple[str, ...] | list[str],
        steps: list[tuple[str, Callable[[dict[str, Any]], bool]]],
        max_span: int | float,
        contiguous: bool = False,
        abort_on: Callable[[dict[str, Any]], bool] | None = None,
    ) -> EventStream:
        """Complex Event Processing (CEP) non-overlapping sequence detector per `key`.

        Semantics:
          - `steps`: `[(step_alias, predicate_fn), ...]` with `len(steps) >= 2`.
          - Per `key`, tracks partial match attempts anchored at step-0 candidates:
              * Pick the EARLIEST step-0 event `e0` that can complete `e0 -> e1 -> ... -> e_{m-1}`
                with strictly non-decreasing timestamps (`e_i.ts >= e_{i-1}.ts` in canonical stream order)
                and `(e_{m-1}.ts - e0.ts) <= max_span`.
              * If `contiguous=True`, NO intervening event for the same `key` is permitted between matched steps
                (any non-matching event immediately invalidates the active partial match).
              * If `abort_on` is given and `abort_on(row)` is truthy for an intervening event of `key`,
                all currently open partial matches for `key` are aborted immediately.
              * Once a match completes at `e_{m-1}`, emit one match record and clear ALL open partial matches
                for `key` (non-overlapping consumption: next match can only start AFTER `e_{m-1}`).
          - Emitted match record fields (`ts_field` = `"match_ts"`):
              * Key column(s)
              * `start_ts` (`e0.ts`), `match_ts` (`e_{m-1}.ts`), `span` (`match_ts - start_ts`)
              * `step_rows`: `{alias: matched_row_dict}` for every `(alias, _)` in `steps`!
        """
        self._require_canonical("cep_sequence")
        if not isinstance(steps, (list, tuple)) or len(steps) < 2:
            raise RelFlowError("cep_sequence(): `steps` must be a list of >=2 `(step_alias, predicate_fn)` 2-tuples")
        validated_steps: list[tuple[str, Callable[[dict[str, Any]], bool]]] = []
        for idx_s, st_item in enumerate(steps):
            if not isinstance(st_item, (tuple, list)) or len(st_item) != 2 or not isinstance(st_item[0], str) or not callable(st_item[1]):
                raise RelFlowError(
                    f"cep_sequence(): `steps[{idx_s}]` must be `(step_alias_str, predicate_callable)`, "
                    f"e.g. `('init', lambda r: r['ev'] == 'start')`; got {st_item!r}. "
                    "Matched step dicts are emitted under `row['step_rows'][step_alias]`."
                )
            validated_steps.append((st_item[0], st_item[1]))
        steps = validated_steps
        if max_span < 0:
            raise RelFlowError("cep_sequence(): max_span must be >= 0")
        keys = (key,) if isinstance(key, str) else tuple(key)

        # Open partial states per key: list of dict(alias -> row, next_idx -> int, start_ts -> float, first_ord -> int)
        partials: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        matches: list[tuple[float, int, dict[str, Any]]] = []

        for ord_idx, r in enumerate(self._rows):
            k = tuple(r[c] for c in keys)
            t = float(r[self.ts_field])
            open_list = partials.get(k, [])

            # Prune expired partial matches first
            open_list = [p for p in open_list if (t - p["start_ts"]) <= float(max_span)]

            if abort_on is not None and bool(abort_on(dict(r))):
                partials[k] = []
                # Note: an abort event cannot itself advance prior partials; check if it also matches step 0? No, abort clears!
                continue

            completed_state: dict[str, Any] | None = None
            updated_list: list[dict[str, Any]] = []

            for p in open_list:
                nxt = int(p["next_idx"])
                alias, pred = steps[nxt]
                if bool(pred(dict(r))):
                    advanced = {
                        "start_ts": p["start_ts"],
                        "first_ord": p["first_ord"],
                        "next_idx": nxt + 1,
                        "captured": {**p["captured"], alias: dict(r)},
                    }
                    if advanced["next_idx"] == len(steps):
                        # Earliest start_ts wins because open_list is ordered by first_ord!
                        if completed_state is None:
                            completed_state = advanced
                            break
                    else:
                        if not contiguous:
                            # Keep waiting state too in case a later event satisfies nxt, plus advanced state
                            updated_list.append(p)
                        updated_list.append(advanced)
                else:
                    if not contiguous:
                        updated_list.append(p)

            if completed_state is not None:
                # Non-overlapping consumption: emit match and clear all open partial matches for key
                partials[k] = []
                s0_alias = steps[0][0]
                e_last_alias = steps[-1][0]
                s_ts = completed_state["captured"][s0_alias][self.ts_field]
                m_ts = completed_state["captured"][e_last_alias][self.ts_field]
                rec: dict[str, Any] = {}
                for c, kv in zip(keys, k, strict=True):
                    rec[c] = kv
                rec["start_ts"] = s_ts
                rec["match_ts"] = m_ts
                rec["span"] = m_ts - s_ts
                rec["step_rows"] = copy.deepcopy(completed_state["captured"])
                matches.append((float(m_ts), int(completed_state["first_ord"]), rec))
                continue

            # Can current row also start a new step-0 partial match?
            s0_alias, s0_pred = steps[0]
            if bool(s0_pred(dict(r))):
                updated_list.append(
                    {
                        "start_ts": t,
                        "first_ord": ord_idx,
                        "next_idx": 1,
                        "captured": {s0_alias: dict(r)},
                    }
                )
            # Keep open_list bounded & ordered by earliest start
            updated_list.sort(key=lambda item: int(item["first_ord"]))
            partials[k] = updated_list

        matches.sort(key=lambda item: (item[0], item[1]))
        out_rows = []
        for pos, (_, _, rec) in enumerate(matches):
            rec["seq"] = pos
            out_rows.append(rec)
        return EventStream(out_rows, ts_field="match_ts", seq_field="seq", is_canonical=True)

    def rank_per_key(
        self,
        *,
        key: str | tuple[str, ...] | list[str] | None,
        order_by: str,
        descending: bool = True,
        mode: str = "dense",
        rank_field: str = "rank",
        top_k: int | None = None,
    ) -> EventStream:
        """Compute per-partition rank (1-indexed) and optionally filter `rank <= top_k`.

        Modes:
          - `"dense"`: `1, 1, 2` on ties (no gaps).
          - `"competition"`: `1, 1, 3` on ties (standard competition rank).
          - `"row_number"`: `1, 2, 3` breaking ties deterministically by `(ts_field, seq_field)` ascending!
        `None` values in `order_by` ALWAYS sort LAST regardless of `descending`.
        """
        if mode not in ("dense", "competition", "row_number"):
            raise RelFlowError("rank_per_key(): mode must be 'dense', 'competition', or 'row_number'")
        keys: tuple[str, ...] = () if key is None else ((key,) if isinstance(key, str) else tuple(key))

        groups: dict[tuple[Any, ...], list[tuple[int, dict[str, Any]]]] = {}
        for idx, r in enumerate(self._rows):
            gk = tuple(r[c] for c in keys)
            groups.setdefault(gk, []).append((idx, dict(r)))

        ranked_by_orig_idx: list[tuple[int, dict[str, Any]]] = []
        for _gk, items in groups.items():
            def _sort_key(pair: tuple[int, dict[str, Any]]) -> tuple[int, float, float, int, int]:
                orig_i, row = pair
                val = row.get(order_by, None)
                if val is None:
                    return (1, 0.0, float(row.get(self.ts_field, 0)), int(row.get(self.seq_field, orig_i)), orig_i)
                num = float(val)
                primary = -num if descending else num
                return (0, primary, float(row.get(self.ts_field, 0)), int(row.get(self.seq_field, orig_i)), orig_i)

            sorted_items = sorted(items, key=_sort_key)
            prev_val: Any = object()
            dense_r = 0
            comp_r = 1
            for pos, (orig_i, row) in enumerate(sorted_items):
                cur_val = row.get(order_by, None)
                if mode == "row_number":
                    rk = pos + 1
                elif mode == "dense":
                    if pos == 0 or cur_val != prev_val:
                        dense_r += 1
                    rk = dense_r
                else:  # competition
                    if pos == 0:
                        comp_r = 1
                    elif cur_val != prev_val:
                        comp_r = pos + 1
                    rk = comp_r
                prev_val = cur_val
                if top_k is None or rk <= int(top_k):
                    nr = dict(row)
                    nr[rank_field] = rk
                    ranked_by_orig_idx.append((orig_i, nr))

        ranked_by_orig_idx.sort(key=lambda pair: pair[0])
        return EventStream(
            [r for _, r in ranked_by_orig_idx],
            ts_field=self.ts_field,
            seq_field=self.seq_field,
            is_canonical=self.is_canonical,
        )

    def select_sort(
        self,
        *,
        columns: list[str],
        sort_by: list[str | tuple[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        """Project exact `columns` and return a canonically sorted `list[dict]` terminal output.

        `sort_by`: list of `"col"` (ascending) or `("col", "asc" | "desc")`.
        `None` values always sort LAST.
        """
        rows = _clone_rows(self._rows)
        if sort_by:
            specs: list[tuple[str, bool]] = []
            for item in sort_by:
                if isinstance(item, str):
                    specs.append((item, False))
                else:
                    col_name, direction = item
                    if direction not in ("asc", "desc"):
                        raise RelFlowError("select_sort(): sort direction must be 'asc' or 'desc'")
                    specs.append((col_name, direction == "desc"))
            # Python sort is stable: apply from least-significant key to most-significant key!
            for col_name, is_desc in reversed(specs):
                non_null = [r for r in rows if r.get(col_name, None) is not None]
                nulls = [r for r in rows if r.get(col_name, None) is None]
                non_null.sort(key=lambda r, c=col_name: r[c], reverse=is_desc)
                rows = non_null + nulls

        projected: list[dict[str, Any]] = []
        for r in rows:
            proj = {}
            for col in columns:
                if col not in r:
                    raise RelFlowError(f"select_sort(): column {col!r} missing from record keys {list(r.keys())}")
                val = r[col]
                proj[col] = round(val, 4) if isinstance(val, float) else val
            projected.append(proj)
        return projected


def _validate_aggs(op_name: str, aggs: dict[str, Any] | None) -> dict[str, tuple[str, str | None]]:
    if not aggs:
        return {}
    if not isinstance(aggs, dict):
        raise RelFlowError(f"{op_name}(): `aggs` must be a dict mapping `out_col -> (agg_op, field_name)`")
    validated: dict[str, tuple[str, str | None]] = {}
    for out_col, spec in aggs.items():
        if not isinstance(spec, (tuple, list)) or len(spec) != 2:
            raise RelFlowError(
                f"{op_name}(): `aggs[{out_col!r}]` must be a 2-tuple `(agg_op, field_name)`, e.g. `('sum', 'amount')`; got {spec!r}"
            )
        validated[str(out_col)] = (str(spec[0]), None if spec[1] is None else str(spec[1]))
    return validated


def _compute_agg(op: str, col: str | None, rows: list[dict[str, Any]]) -> Any:
    if op == "count":
        if col is None:
            return len(rows)
        return sum(1 for r in rows if r.get(col, None) is not None)
    if col is None:
        raise RelFlowError(f"Aggregation {op!r} requires a non-None field name")
    vals = [r.get(col, None) for r in rows if r.get(col, None) is not None]
    if op == "sum":
        return round(sum(vals), 4) if any(isinstance(v, float) for v in vals) else sum(vals)
    if op == "min":
        return min(vals) if vals else None
    if op == "max":
        return max(vals) if vals else None
    if op == "mean":
        return round(sum(float(v) for v in vals) / len(vals), 4) if vals else None
    if op == "first":
        return vals[0] if vals else None
    if op == "last":
        return vals[-1] if vals else None
    if op == "count_distinct":
        return len(set(vals))
    if op == "collect":
        return list(vals)
    raise RelFlowError(f"Unsupported aggregation operator {op!r}")


RELFLOW_API_STUB = """\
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
"""
