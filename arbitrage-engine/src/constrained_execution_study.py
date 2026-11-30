"""Controlled multi-episode experiment; each trial starts from a fresh wallet."""
import pandas as pd

from .constrained_execution_core import (
    BPS, D, ZERO, MarketAccess, QuoteLiquidity, RouteExecution,
    first_episode_candidates,
)
from .capital_allocator import CapitalAllocator


class ConstrainedExecutionStudy:
    def __init__(self, market, instruments, opportunities, episodes,
                 start_node, start_balance, order_executor, liquidity_fraction,
                 size_fraction, fractions, max_residual_pct, residual_haircut,
                 decision_latency, leg_latencies, end_exclusive, progress_every=25):
        self.access = MarketAccess(market, instruments)
        self.signals = first_episode_candidates(opportunities, episodes)
        # Compare the same top-ranked directed route on the same timestamp.
        if not self.signals.empty:
            self.signals = self.signals.sort_values(
                ["episode_id", "rank"], kind="stable"
            ).drop_duplicates("episode_id").sort_index(kind="stable")
        self.start_node = start_node
        self.start_balance = D(start_balance)
        self.order_executor = order_executor
        self.liquidity_fraction = D(liquidity_fraction)
        self.size_fraction = D(size_fraction)
        if self.start_balance <= ZERO or not ZERO < self.size_fraction <= 1:
            raise ValueError("Invalid starting balance or fixed size fraction.")
        self.decision_latency = decision_latency
        self.leg_latencies = tuple(leg_latencies)
        self.end_exclusive = end_exclusive
        self.progress_every = progress_every
        self.allocator = CapitalAllocator(
            self.access, order_executor, start_node, end_exclusive,
            fractions, max_residual_pct, residual_haircut,
        )

    def run(self):
        rows = []
        for i, (timestamp, signal) in enumerate(self.signals.iterrows(), start=1):
            book = QuoteLiquidity(self.access, self.liquidity_fraction)
            cap = min(self.start_balance, D(signal["market_size_limit"])
                      if "market_size_limit" in signal else D(signal["size_limit"]))
            candidates = self.allocator.candidates(signal.to_frame().T, timestamp, book, cap)
            selected, _ = self.allocator.allocate(candidates, timestamp, book, cap, max_routes=1)
            sizes = {"Fixed fraction": cap * self.size_fraction,
                     "Optimised": selected[0].amount if selected else ZERO}
            for policy, size in sizes.items():
                for latency in self.leg_latencies:
                    meta = {"policy": policy, "leg_latency": latency,
                            "episode_id": signal["episode_id"], "route": signal["route"],
                            "detected_return_bps": float(signal["return_bps"])}
                    if size <= ZERO:
                        # Keep rejected signals in the denominator, distinct from
                        # attempted orders that fail at execution time.
                        rows.append({**meta, "signal_time": timestamp,
                                     "attempted": False, "status": "no_trade",
                                     "start_amount": ZERO, "completed": False,
                                     "filled_legs": 0, "ending_cash": ZERO,
                                     "cash_change": ZERO, "marked_pnl": ZERO,
                                     "marked_return_bps": None, "residual_value": ZERO,
                                     "residual_value_pct": None, "fully_cash": True,
                                     "missing_marks": ()})
                        continue
                    job = RouteExecution(
                        access=self.access, book=book.fork(),
                        order_executor=self.order_executor, cycle=signal["cycle"],
                        timestamp=timestamp, start_node=self.start_node,
                        start_amount=size, decision_latency=self.decision_latency,
                        leg_latency=latency, end_exclusive=self.end_exclusive,
                    )
                    rows.append({**meta, "attempted": True, **job.run()})
            if self.progress_every and (i % self.progress_every == 0 or i == len(self.signals)):
                print(f"Constrained trials: {i:,}/{len(self.signals):,} episode signals")
        self.results = pd.DataFrame(rows)
        return self.results

    def summarize(self):
        if not hasattr(self, "results"):
            raise RuntimeError("Run the study first.")
        rows = []
        if self.results.empty:
            return pd.DataFrame()
        for (policy, latency), group in self.results.groupby(
                ["policy", "leg_latency"], sort=False):
            attempted = group.loc[group["attempted"]]
            known = attempted.loc[attempted["marked_pnl"].notna()]
            count = len(attempted)
            allocated = sum((D(x) for x in known["start_amount"]), ZERO)
            pnl = sum((D(x) for x in known["marked_pnl"]), ZERO)
            rows.append({
                "policy": policy, "leg_latency": latency,
                "signals": len(group), "attempted": count,
                "skipped": len(group) - count,
                "completed": int(attempted["completed"].sum()),
                "no_fill": int(attempted["filled_legs"].eq(0).sum()),
                "fully_cash": int(attempted["fully_cash"].sum()),
                "known_marks": len(known), "unknown_marks": count - len(known),
                "profitable_marked": int(known["marked_pnl"].gt(0).sum()),
                "completion_rate_pct": 100 * attempted["completed"].sum() / count if count else None,
                "profitable_signal_rate_pct": 100 * known["marked_pnl"].gt(0).sum() / len(group),
                "mean_marked_return_bps": pd.to_numeric(known["marked_return_bps"]).mean(),
                "capital_weighted_marked_bps": float(pnl / allocated * BPS) if allocated else None,
                # No-trade contributes zero. Missing marks do not: report an
                # all-signal metric only when every attempted mark is known.
                "mean_marked_pnl_per_signal": float(pnl / len(group)) if len(known) == count else None,
                "mean_residual_value_pct": pd.to_numeric(known["residual_value_pct"]).mean(),
            })
        return pd.DataFrame(rows).set_index(["policy", "leg_latency"])
