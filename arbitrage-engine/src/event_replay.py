"""Full-resolution, causal replay of captured top-of-book changes.

Batching is purely computational: every unique arrival timestamp is evaluated.
Quote expirations under the selected age policy are included so that state
durations are exact within the replay model. No orders or fills are simulated.
"""
from collections import Counter
from dataclasses import dataclass
from time import perf_counter
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EventReplayResult:
    summary: pd.Series
    states: pd.DataFrame
    opportunities: pd.DataFrame
    routes: pd.DataFrame


class EventDrivenReplay:

    def __init__(
        self, market, instruments, start, end, fee_rate=0.0,
        tolerance=1e-12, batch_size=8192, progress_every=250_000,
        start_node=None, available_balance=None, liquidity_fraction=1.0,
        max_recorded_detections=100_000
    ):
        self.market = market
        self.start = pd.to_datetime(start, utc=True)
        self.end = pd.to_datetime(end, utc=True)
        self.fee_rate = float(fee_rate)
        self.tolerance = float(tolerance)
        self.batch_size = int(batch_size)
        self.progress_every = progress_every
        self.start_node = start_node
        self.available_balance = available_balance
        self.liquidity_fraction = float(liquidity_fraction)
        self.max_recorded_detections = max_recorded_detections

        if not (
            isinstance(self.start, pd.Timestamp)
            and isinstance(self.end, pd.Timestamp)
            and self.start < self.end
        ):
            raise ValueError("Replay requires valid start < end.")
        if not 0 <= self.fee_rate < 1 or not (
            math.isfinite(self.tolerance) and self.tolerance >= 0
        ):
            raise ValueError("Invalid fee or detection tolerance.")
        if self.batch_size <= 0 or (progress_every is not None and progress_every < 0):
            raise ValueError("Invalid batch size or progress interval.")
        if not 0 < self.liquidity_fraction <= 1:
            raise ValueError("Invalid liquidity fraction.")
        if available_balance is not None and (
            start_node is None or not 0 <= available_balance < float("inf")
        ):
            raise ValueError("Specify a starting node and finite non-negative balance.")
        if max_recorded_detections is not None and (
            not isinstance(max_recorded_detections, int) or max_recorded_detections < 0
        ):
            raise ValueError("Invalid recorded-detection limit.")

        self.symbols = list(market.datasets)
        self.instruments = {s: instruments[s] for s in self.symbols}
        self.nodes = sorted({
            (exchange, asset)
            for exchange, base, quote in self.instruments.values()
            for asset in (base, quote)
        })
        node_index = {node: i for i, node in enumerate(self.nodes)}
        edges = []
        for symbol in self.symbols:
            venue, base, quote = self.instruments[symbol]
            u, v = node_index[(venue, base)], node_index[(venue, quote)]
            if u == v:
                raise ValueError(f"{symbol}: self-pair not supported.")
            edges.extend([(u, v), (v, u)])
        if len(edges) != len(set(edges)):
            raise ValueError("Multiple instruments for the same directed edge.")
        self.edges = edges
        self.age_ns = int(market.max_age.value)
        if self.age_ns < 0:
            raise ValueError("Invalid quote age.")
        self.start_ns, self.end_ns = int(self.start.value), int(self.end.value)
        self._series = self._prepare()

    def _prepare(self):
        series = []
        for symbol in self.symbols:
            df = self.market.datasets[symbol]
            times = df.index.to_numpy(dtype="datetime64[ns]").view(np.int64)
            values = df[["bid_price", "ask_price", "bid_amount", "ask_amount"]].to_numpy(dtype=float)
            bid, ask, bid_qty, ask_qty = values.T
            valid = (
                np.isfinite(values).all(axis=1) & (bid > 0) & (ask >= bid)
                & (bid_qty > 0) & (ask_qty > 0)
            )
            # Same-symbol equal-timestamp updates have the same as-of semantics
            # as MarketState.snapshot: the last captured row is authoritative.
            series.append((times, values, valid))
        return series

    def _event_grid(self):
        """Quote changes + boundary start + modelled quote expirations."""
        quote_parts = []
        expiry_parts = []
        raw_updates = 0
        for times, _, valid in self._series:
            if not len(times):
                continue
            lo, hi = np.searchsorted(times, [self.start_ns, self.end_ns], side="left")
            quote_parts.append(times[lo:hi])
            raw_updates += int(hi - lo)

            # At an equal timestamp, use the last quote, not transient rows.
            keep = np.r_[times[:-1] != times[1:], True]
            t = times[keep]
            v = valid[keep]
            # Filter in Python-int arithmetic before adding age to avoid
            # overflowing epoch-nanosecond integers.
            min_t = self.start_ns - self.age_ns - 1
            max_t = self.end_ns - self.age_ns - 1
            lower = max(min_t, np.iinfo(np.int64).min)
            upper = min(max_t, np.iinfo(np.int64).max)
            if lower >= upper:
                continue
            pos = np.flatnonzero(v & (t >= lower) & (t < upper))
            if not len(pos):
                continue
            expiry = t[pos] + self.age_ns + 1  # age <= limit is still valid
            following = np.full(len(pos), np.iinfo(np.int64).max, dtype=np.int64)
            has_next = pos + 1 < len(t)
            following[has_next] = t[pos[has_next] + 1]
            expiry_parts.append(expiry[following > expiry])

        quote_grid = np.unique(np.concatenate(quote_parts)) if quote_parts else np.empty(0, dtype=np.int64)
        expiry_grid = np.unique(np.concatenate(expiry_parts)) if expiry_parts else np.empty(0, dtype=np.int64)
        grid = np.union1d(np.union1d(quote_grid, expiry_grid), np.array([self.start_ns], dtype=np.int64))
        quote_mask = np.isin(grid, quote_grid, assume_unique=True)
        expiry_mask = np.isin(grid, expiry_grid, assume_unique=True)
        return grid, quote_mask, expiry_mask, raw_updates

    def _batch_market(self, times):
        """Build numeric graph arrays from causal as-of quotes."""
        size = len(times)
        weights = np.full((len(self.edges), size), np.inf)
        rates = np.zeros_like(weights)
        capacity = np.zeros_like(weights)
        coverage = np.zeros(size, dtype=np.int32)
        keep_fee = 1.0 - self.fee_rate

        for i, (t, values, valid) in enumerate(self._series):
            if not len(t):
                continue
            pos = np.searchsorted(t, times, side="right") - 1
            safe = np.maximum(pos, 0)
            active = (pos >= 0) & valid[safe] & ((times - t[safe]) <= self.age_ns)
            if not active.any():
                continue
            bid, ask, bid_qty, ask_qty = values[safe[active]].T
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                sell_rate = bid * keep_fee
                buy_rate = (1.0 / ask) * keep_fee
                buy_capacity = ask * ask_qty
            for value in (sell_rate, buy_rate, bid_qty, buy_capacity):
                if not (np.isfinite(value) & (value > 0)).all():
                    raise ValueError(f"{self.symbols[i]}: invalid conversion rate or capacity.")
            rates[2*i, active] = sell_rate
            rates[2*i+1, active] = buy_rate
            capacity[2*i, active] = bid_qty
            capacity[2*i+1, active] = buy_capacity
            weights[2*i, active] = -np.log(sell_rate)
            weights[2*i+1, active] = -np.log(buy_rate)
            coverage += active

        return weights, rates, capacity, coverage

    def _bellman_ford(self, weights):
        """Vectorised independent Bellman-Ford runs, one per timestamp."""
        n, size = len(self.nodes), weights.shape[1]
        dist = np.zeros((n, size))
        prev = np.full((n, size), -1, dtype=np.int32)
        last = np.full(size, -1, dtype=np.int32)
        for _ in range(n):
            last.fill(-1)
            for edge, (u, v) in enumerate(self.edges):
                candidate = dist[u] + weights[edge]
                improved = candidate < dist[v] - self.tolerance
                if improved.any():
                    dist[v, improved] = candidate[improved]
                    prev[v, improved] = edge
                    last[improved] = v
            if not (last >= 0).any():
                break
        return last, prev

    def _cycle(self, col, node, prev, weights):
        """Reconstruct and independently revalue the returned cycle."""
        for _ in self.nodes:
            edge = prev[node, col]
            if edge < 0:
                raise RuntimeError("Incomplete Bellman-Ford predecessor chain.")
            node = self.edges[edge][0]
        start = node
        reverse_edges = []
        for _ in self.nodes:
            edge = int(prev[node, col])
            if edge < 0:
                raise RuntimeError("Invalid cycle predecessor.")
            reverse_edges.append(edge)
            node = self.edges[edge][0]
            if node == start:
                break
        else:
            raise RuntimeError("Unclosed predecessor cycle.")
        edges = tuple(reversed(reverse_edges))
        total = math.fsum(float(weights[e, col]) for e in edges)
        if total >= -self.tolerance:
            return None
        nodes = tuple(self.nodes[self.edges[e][0]] for e in edges)
        i = min(range(len(nodes)), key=nodes.__getitem__)
        nodes = nodes[i:] + nodes[:i]
        edges = edges[i:] + edges[:i]
        return nodes + (nodes[0],), edges, math.expm1(-total) * 10_000

    def _liquidity(self, cycle, edges, col, rates, capacity, bps):
        if self.start_node is None or self.start_node not in cycle[:-1]:
            return False, float("nan"), float("nan"), float("nan")
        i = cycle[:-1].index(self.start_node)
        edges = edges[i:] + edges[:i]
        prefix = 1.0
        market_limit = float("inf")
        for edge in edges:
            market_limit = min(market_limit, self.liquidity_fraction * capacity[edge, col] / prefix)
            prefix *= rates[edge, col]
        size = market_limit if self.available_balance is None else min(market_limit, self.available_balance)
        return True, market_limit, size, size * bps / 10_000

    def run(self):
        started = perf_counter()
        grid, quote_mask, expiry_mask, raw_updates = self._event_grid()
        returns = np.full(len(grid), np.nan)
        coverage = np.zeros(len(grid), dtype=np.int32)
        duration_ns = np.diff(np.r_[grid, np.int64(self.end_ns)])
        records = []
        route_count = Counter()
        route_duration_ns = Counter()
        funded_detections = 0
        next_progress = self.progress_every

        for left in range(0, len(grid), self.batch_size):
            right = min(left + self.batch_size, len(grid))
            weights, rates, capacity, count = self._batch_market(grid[left:right])
            coverage[left:right] = count
            last, prev = self._bellman_ford(weights)

            for col in np.flatnonzero(last >= 0):
                found = self._cycle(col, int(last[col]), prev, weights)
                if found is None:
                    continue
                cycle, edges, bps = found
                row = left + col
                returns[row] = bps
                route_count[cycle] += 1
                route_duration_ns[cycle] += int(duration_ns[row])
                funded = self.start_node is not None and self.start_node in cycle[:-1]
                funded_detections += int(funded)
                # All detections count in the summary, even if detailed
                # per-cycle records are capped to control memory.
                if self.max_recorded_detections is None or len(records) < self.max_recorded_detections:
                    funded, limit, size, profit = self._liquidity(cycle, edges, col, rates, capacity, bps)
                    records.append({
                        "timestamp": int(grid[row]),
                        "cycle": cycle,
                        "route": " → ".join(f"{a} ({v})" for v, a in cycle),
                        "return_bps": bps,
                        "legs": len(edges),
                        "uses_funded_asset": funded if self.start_node is not None else pd.NA,
                        "market_size_limit": limit,
                        "size_limit": size,
                        "optimistic_profit": profit
                    })

            if self.progress_every and (right >= next_progress or right == len(grid)):
                print(f"Evaluated {right:,}/{len(grid):,} event states")
                next_progress = (right // self.progress_every + 1) * self.progress_every

        detected = np.isfinite(returns)
        usable = coverage > 0
        full = (coverage == len(self.symbols)) & usable
        total_ns = int(duration_ns.sum())
        detected_ns = int(duration_ns[detected].sum())
        usable_ns = int(duration_ns[usable].sum())
        n_detected = int(detected.sum())

        states = pd.DataFrame({
            "is_quote_update": quote_mask,
            "is_expiry_event": expiry_mask,
            "n_instruments": coverage,
            "has_market_data": usable,
            "has_arbitrage": detected,
            "return_bps": returns,
            "state_duration_ms": duration_ns / 1_000_000
        }, index=pd.to_datetime(grid, unit="ns", utc=True))
        states.index.name = "timestamp"

        columns = ["timestamp", "cycle", "route", "return_bps", "legs",
                   "uses_funded_asset", "market_size_limit", "size_limit", "optimistic_profit"]
        opportunities = pd.DataFrame(records, columns=columns)
        opportunities["timestamp"] = pd.to_datetime(opportunities["timestamp"], unit="ns", utc=True)
        opportunities = opportunities.set_index("timestamp")

        routes = pd.DataFrame([
            {"route": " → ".join(f"{a} ({v})" for v, a in cycle),
             "detections": count, "selected_duration_ms": route_duration_ns[cycle] / 1_000_000}
            for cycle, count in route_count.most_common()
        ], columns=["route", "detections", "selected_duration_ms"])

        summary = pd.Series({
            "start": self.start, "end_exclusive": self.end,
            "fee_bps_per_leg": self.fee_rate * 10_000,
            "universe_size": len(self.symbols),
            "raw_quote_updates": raw_updates,
            "unique_quote_update_timestamps": int(quote_mask.sum()),
            "expiry_only_timestamps": int((expiry_mask & ~quote_mask).sum()),
            "evaluated_states": len(grid),
            "usable_states": int(usable.sum()),
            "full_market_states": int(full.sum()),
            "detected_states": n_detected,
            "detection_rate_pct_usable_states": 100 * n_detected / usable.sum() if usable.any() else np.nan,
            "observed_time_seconds": total_ns / 1e9,
            "usable_time_pct": 100 * usable_ns / total_ns,
            "full_market_time_pct": 100 * duration_ns[full].sum() / total_ns,
            "arbitrage_time_seconds": detected_ns / 1e9,
            "arbitrage_time_pct": 100 * detected_ns / total_ns,
            "arbitrage_time_pct_usable": 100 * detected_ns / usable_ns if usable_ns else np.nan,
            "max_detected_return_bps": float(returns[detected].max()) if n_detected else np.nan,
            "mean_detected_return_bps": float(returns[detected].mean()) if n_detected else np.nan,
            "unique_detected_routes": len(route_count),
            "detections_using_start_node": funded_detections if self.start_node is not None else pd.NA,
            "detailed_detections_retained": len(records),
            "detailed_detections_not_retained": n_detected - len(records),
            "runtime_seconds": perf_counter() - started
        }, name="value")
        return EventReplayResult(summary, states, opportunities, routes)
