"""Causal, fixed-clock replay of collected top-of-book observations."""
from time import perf_counter

import pandas as pd

from src.market_graph import MarketGraph
from src.arbitrage_detector import ArbitrageDetector
from src.cycle_liquidity import CycleLiquidity


class HistoricalReplay:

    def __init__(
        self, market, instruments, start, end, frequency="1s",
        fee_rate=0.0, tolerance=1e-12, progress_every=100,
        start_node=None, available_balance=None, liquidity_fraction=1.0
    ):
        self.market = market
        self.instruments = instruments
        self.start = pd.to_datetime(start, utc=True)
        self.end = pd.to_datetime(end, utc=True)
        self.frequency = pd.Timedelta(frequency)
        self.fee_rate = fee_rate
        self.tolerance = tolerance
        self.progress_every = progress_every
        self.start_node = start_node
        self.available_balance = available_balance
        self.liquidity_fraction = liquidity_fraction

        if (
            not isinstance(self.start, pd.Timestamp)
            or not isinstance(self.end, pd.Timestamp)
            or pd.isna(self.start) or pd.isna(self.end)
            or self.start >= self.end
        ):
            raise ValueError("Replay requires valid start < end.")
        if pd.isna(self.frequency) or self.frequency <= pd.Timedelta(0):
            raise ValueError("frequency must be positive.")
        if not 0 <= fee_rate < 1:
            raise ValueError("Invalid fee_rate.")
        if tolerance < 0:
            raise ValueError("Invalid tolerance.")
        if progress_every is not None and progress_every < 0:
            raise ValueError("Invalid progress_every.")
        if available_balance is not None and (
            start_node is None or not 0 <= available_balance < float("inf")
        ):
            raise ValueError("Specify a starting node and finite non-negative balance.")
        if not 0 < liquidity_fraction <= 1:
            raise ValueError("Invalid liquidity_fraction.")

    @staticmethod
    def _canonical_cycle(cycle):
        """Remove rotational duplicates without reversing the trade direction."""
        nodes = tuple(cycle[:-1])
        i = min(range(len(nodes)), key=lambda j: nodes[j])
        return nodes[i:] + nodes[:i] + (nodes[i],)

    def run(self):
        grid = pd.date_range(
            start=self.start, end=self.end,
            freq=self.frequency, inclusive="left"
        )
        records = []

        for i, timestamp in enumerate(grid, start=1):
            started = perf_counter()
            snapshot = self.market.snapshot(timestamp)
            graph = MarketGraph(snapshot, self.instruments, fee_rate=self.fee_rate)

            detector_started = perf_counter()
            opportunity = ArbitrageDetector(
                graph, tolerance=self.tolerance
            ).find_negative_cycle()
            detector_ms = (perf_counter() - detector_started) * 1000

            cycle = None
            route = None
            return_bps = float("nan")
            legs = 0

            if opportunity is not None:
                cycle = self._canonical_cycle(opportunity.cycle)
                route = " → ".join(f"{asset} ({exchange})" for exchange, asset in cycle)
                return_bps = opportunity.return_bps
                legs = len(cycle) - 1

            # These liquidity metrics describe only the one returned cycle.
            # A rejected cycle does not prove that no funded alternative exists.
            uses_funded_asset = (
                bool(opportunity is not None and self.start_node in cycle[:-1])
                if self.start_node is not None else pd.NA
            )
            market_size_limit = size_limit = optimistic_profit = float("nan")
            bottleneck_symbol = None

            if uses_funded_asset is True:
                liquidity = CycleLiquidity(
                    market_graph=graph, opportunity=opportunity,
                    start_node=self.start_node,
                    available_balance=self.available_balance,
                    liquidity_fraction=self.liquidity_fraction
                ).summary()
                market_size_limit = liquidity["market_size_limit"]
                size_limit = liquidity["size_limit"]
                optimistic_profit = liquidity["optimistic_profit"]
                bottleneck_symbol = liquidity["bottleneck_symbol"]

            records.append({
                "timestamp": timestamp,
                "has_market_data": not snapshot.empty,
                "has_arbitrage": opportunity is not None,
                "cycle": cycle,
                "route": route,
                "return_bps": return_bps,
                "legs": legs,
                "n_instruments": len(snapshot),
                "n_nodes": graph.graph.number_of_nodes(),
                "n_edges": graph.graph.number_of_edges(),
                "detector_ms": detector_ms,
                "elapsed_ms": (perf_counter() - started) * 1000,
                "uses_funded_asset": uses_funded_asset,
                "market_size_limit": market_size_limit,
                "size_limit": size_limit,
                "optimistic_profit": optimistic_profit,
                "bottleneck_symbol": bottleneck_symbol
            })

            if self.progress_every and (
                i % self.progress_every == 0 or i == len(grid)
            ):
                print(f"Processed {i}/{len(grid)} snapshots")

        return pd.DataFrame(records).set_index("timestamp")
