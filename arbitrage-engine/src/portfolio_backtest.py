"""Chronological, stateful portfolio replay of funded cycle opportunities."""
from collections import defaultdict
import heapq

import pandas as pd

from .capital_allocator import CapitalAllocator
from .constrained_execution_core import (
    BPS, D, ZERO, MarketAccess, QuoteLiquidity, RouteExecution,
    duration, first_episode_candidates, utc,
)


class PortfolioBacktest:
    """One allocation decision at the first funded state of each BF episode.

    Selected routes reserve their full starting balance until settlement.
    Orders from all live routes share a per-side observed liquidity budget and are
    executed in chronological order. Residual inventory is released into the
    persistent portfolio; it is marked, not assumed liquidated or reused as
    USDT. No simulated orders may execute at or beyond the replay boundary.
    """

    def __init__(self, market, instruments, opportunities, episodes, start_node,
                 start_balance, order_executor, liquidity_fraction, fractions,
                 max_residual_pct, residual_haircut, decision_latency,
                 leg_latency, start, end_exclusive, max_routes=None,
                 solver_time_limit=2.0, progress_every=25):
        self.access = MarketAccess(market, instruments)
        self.candidates = first_episode_candidates(opportunities, episodes)
        self.start_node = start_node
        self.start_balance = D(start_balance)
        if not self.start_balance.is_finite() or self.start_balance <= ZERO:
            raise ValueError("start_balance must be positive.")
        self.start = utc(start)
        self.end = utc(end_exclusive)
        if self.end <= self.start:
            raise ValueError("Invalid replay interval.")
        self.terminal = self.end - pd.Timedelta(1, unit="ns")
        self.order_executor = order_executor
        self.liquidity_fraction = D(liquidity_fraction)
        self.decision_latency = duration(decision_latency)
        self.leg_latency = duration(leg_latency)
        self.max_routes = max_routes
        self.progress_every = progress_every
        self.allocator = CapitalAllocator(
            self.access, order_executor, start_node, self.end,
            fractions, max_residual_pct, residual_haircut, solver_time_limit,
        )

    def _record_equity(self, timestamp, event):
        balances = defaultdict(lambda: ZERO, self.free)
        for job, _ in self.active.values():
            for node, amount in job.balances.items():
                balances[node] += amount
        if any(value < ZERO for value in balances.values()):
            raise AssertionError("Negative portfolio inventory.")
        marks = self.access.mark(balances, self.start_node, timestamp)
        self._curve.append({
            "timestamp": timestamp, "event": event,
            "free_cash": self.free[self.start_node],
            "locked_cash": marks["cash"] - self.free[self.start_node],
            "total_cash": marks["cash"], "residual_value": marks["residual_value"],
            "equity": marks["equity"], "active_routes": len(self.active),
            "missing_marks": marks["missing_marks"],
        })

    def _settle(self, route_id):
        job, meta = self.active.pop(route_id)
        for node, amount in job.balances.items():
            self.free[node] += amount
        self._trades.append({"route_id": route_id, **meta, **job.summary()})
        self._orders.extend(job.orders)

    def _advance(self, through):
        # For ties, pending earlier submissions have priority; route ID
        # provides deterministic order. No future order is processed before
        # the next signal time.
        while self.queue and self.queue[0][0] <= through:
            _, route_id = heapq.heappop(self.queue)
            job, _ = self.active[route_id]
            timestamp = job.next_time
            job.step()
            if job.done:
                self._settle(route_id)
                self._record_equity(job.finish_time, "route_settled")
            else:
                heapq.heappush(self.queue, (job.next_time, route_id))
                self._record_equity(timestamp, "order")

    def run(self):
        # Repeated .run() is independent and reproducible.
        self.free = defaultdict(lambda: ZERO, {self.start_node: self.start_balance})
        self.book = QuoteLiquidity(self.access, self.liquidity_fraction)
        self.active, self.queue = {}, []
        self._curve, self._trades, self._orders, self._decisions = [], [], [], []
        next_id = 0
        self._record_equity(self.start, "initial")

        groups = list(self.candidates.groupby(level=0, sort=True)) if not self.candidates.empty else []
        for i, (timestamp, routes) in enumerate(groups, start=1):
            timestamp = utc(timestamp)
            if not self.start <= timestamp < self.end:
                continue
            self._advance(timestamp)
            cash = self.free[self.start_node]
            candidates = self.allocator.candidates(routes, timestamp, self.book, cash)
            selected, solver_status = self.allocator.allocate(
                candidates, timestamp, self.book, cash, max_routes=self.max_routes,
            )
            allocated = sum((c.amount for c in selected), ZERO)
            if allocated > cash:
                raise AssertionError("Allocation exceeds free cash.")
            self._decisions.append({
                "timestamp": timestamp, "episode_id": routes["episode_id"].iloc[0],
                "available_routes": len(routes), "admissible_route_sizes": len(candidates),
                "selected_routes": len(selected), "active_routes_before": len(self.active),
                "available_cash": cash, "allocated_cash": allocated,
                "planned_marked_pnl": sum((c.profit for c in selected), ZERO),
                "planned_residual_value": sum((c.residual for c in selected), ZERO),
                "planned_score": sum((c.score for c in selected), ZERO),
                "solver_status": solver_status,
                "routes": tuple(c.route for c in selected),
            })
            # Reserve all funding before any newly submitted route executes.
            self.free[self.start_node] -= allocated
            for candidate in selected:
                route_id = next_id
                next_id += 1
                job = RouteExecution(
                    access=self.access, book=self.book, order_executor=self.order_executor,
                    cycle=candidate.cycle, timestamp=timestamp, start_node=self.start_node,
                    start_amount=candidate.amount, decision_latency=self.decision_latency,
                    leg_latency=self.leg_latency, end_exclusive=self.end, route_id=route_id,
                )
                self.active[route_id] = (job, {
                    "episode_id": routes["episode_id"].iloc[0], "route": candidate.route,
                    "planned_marked_pnl": candidate.profit, "planned_score": candidate.score,
                    "detected_return_bps": candidate.signal_return_bps,
                })
                heapq.heappush(self.queue, (job.next_time, route_id))
            self._record_equity(timestamp, "allocation")
            self._advance(timestamp)  # includes zero-delay newly submitted orders
            if self.progress_every and (i % self.progress_every == 0 or i == len(groups)):
                print(f"Portfolio ({self.leg_latency}, max_routes={self.max_routes}): "
                      f"{i:,}/{len(groups):,} decisions")

        self._advance(self.terminal)
        # Cancel all events beyond the replay boundary, unlock actual holdings.
        for route_id in sorted(self.active):
            job, _ = self.active[route_id]
            job.cancel_at_end(self.terminal)
            self._settle(route_id)
        self.queue.clear()
        self._record_equity(self.terminal, "terminal")

        self.equity_curve = pd.DataFrame(self._curve).set_index("timestamp")
        if not self.equity_curve.index.is_monotonic_increasing:
            raise AssertionError("Non-chronological event replay.")
        self.trades = pd.DataFrame(self._trades)
        self.orders = pd.DataFrame(self._orders)
        if not self.orders.empty:
            self.orders = self.orders.sort_values(
                ["timestamp", "route_id"], kind="stable"
            ).reset_index(drop=True)
        self.decisions = pd.DataFrame(self._decisions)
        self.final_balances = {node: amount for node, amount in self.free.items() if amount != ZERO}
        self.summary = self._summarize()
        return self

    def _summarize(self):
        end = self.equity_curve.iloc[-1]
        equity = end["equity"]
        pnl = None if equity is None else equity - self.start_balance
        observed = pd.to_numeric(self.equity_curve["equity"], errors="coerce").dropna()
        # Drawdown is only sampled at replay events, not continuously.
        drawdown = (observed / observed.cummax() - 1) * 100
        return {
            "initial_capital": self.start_balance,
            "decisions": len(self.decisions),
            "active_decisions": int(self.decisions["selected_routes"].gt(0).sum()) if not self.decisions.empty else 0,
            "multi_route_decisions": int(self.decisions["selected_routes"].gt(1).sum()) if not self.decisions.empty else 0,
            "submitted_routes": len(self.trades),
            "completed_routes": int(self.trades["completed"].sum()) if not self.trades.empty else 0,
            "no_fill_routes": int(self.trades["filled_legs"].eq(0).sum()) if not self.trades.empty else 0,
            "end_of_replay_routes": int(self.trades["status"].eq("end_of_replay").sum()) if not self.trades.empty else 0,
            "max_concurrent_routes": int(self.equity_curve["active_routes"].max()),
            "ending_cash": end["total_cash"],
            "cash_change": end["total_cash"] - self.start_balance,
            "marked_residual_value": end["residual_value"],
            "terminal_equity": equity,
            "marked_pnl": pnl,
            "marked_return_bps": None if pnl is None else pnl / self.start_balance * BPS,
            "fully_cash": all(node == self.start_node for node in self.final_balances),
            "missing_terminal_marks": end["missing_marks"],
            "unmarked_curve_events": int(self.equity_curve["equity"].isna().sum()),
            "event_sampled_max_drawdown_pct": float(drawdown.min()) if len(drawdown) else None,
        }
