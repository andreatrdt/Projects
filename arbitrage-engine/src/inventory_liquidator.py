import math
import numpy as np
import pandas as pd

from .market_graph import MarketGraph


class InventoryLiquidator:

    def __init__(
        self,
        market,
        instruments,
        start_node,
        fee_rate,
        liquidity_fraction,
        end_exclusive
    ):
        self.market = market
        self.instruments = instruments
        self.start_node = start_node
        self.fee_rate = fee_rate
        self.liquidity_fraction = liquidity_fraction
        self.end_exclusive = pd.Timestamp(end_exclusive)

    def _liquidate(self, row):

        if row.completed:
            return "cycle_completed", row.held_amount

        if row.held_node == self.start_node:
            return "already_in_cash", row.held_amount

        timestamp = (
            row.last_attempt_time
            + pd.Timedelta(row.leg_latency)
        )

        if timestamp >= self.end_exclusive:
            return "end_of_data", np.nan

        graph = MarketGraph(
            snapshot=self.market.snapshot(timestamp),
            instruments=self.instruments,
            fee_rate=self.fee_rate
        ).graph

        if not graph.has_edge(
            row.held_node, self.start_node
        ):
            return "missing_quote", np.nan

        edge = graph[row.held_node][self.start_node]

        capacity = (
            edge["capacity"] * self.liquidity_fraction
        )

        if (
            row.held_amount > capacity
            and not math.isclose(
                row.held_amount,
                capacity,
                rel_tol=1e-12
            )
        ):
            return "insufficient_liquidity", np.nan

        recovered_amount = (
            row.held_amount * edge["rate"]
        )

        return "liquidated", recovered_amount

    def run(self, trials):

        results = trials.copy()

        outcomes = [
            self._liquidate(row)
            for row in results.itertuples()
        ]

        results["liquidation_status"] = [
            status for status, _ in outcomes
        ]

        results["ending_cash"] = [
            amount for _, amount in outcomes
        ]

        results["cash_pnl"] = (
            results["ending_cash"]
            - results["start_amount"]
        )

        results["cash_return_bps"] = (
            results["ending_cash"]
            / results["start_amount"] - 1
        ) * 10_000

        return results