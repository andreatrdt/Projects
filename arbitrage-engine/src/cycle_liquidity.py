import math
import pandas as pd


class CycleLiquidity:

    def __init__(
        self,
        market_graph,
        opportunity,
        start_node=None,
        available_balance=None,
        liquidity_fraction=1.0
    ):
        if opportunity is None:
            raise ValueError("An arbitrage cycle is required.")

        if not 0 < liquidity_fraction <= 1:
            raise ValueError("liquidity_fraction must be in (0, 1].")

        if available_balance is not None and (
            not math.isfinite(available_balance)
            or available_balance < 0
        ):
            raise ValueError("Invalid starting balance.")

        self.graph = market_graph.graph
        self.available_balance = available_balance
        self.liquidity_fraction = liquidity_fraction

        cycle = tuple(opportunity.cycle)
        nodes = cycle[:-1]

        if (
            len(nodes) < 2
            or cycle[0] != cycle[-1]
            or len(set(nodes)) != len(nodes)
        ):
            raise ValueError("Expected a simple closed cycle.")

        self.start_node = (
            nodes[0] if start_node is None else start_node
        )

        if self.start_node not in nodes:
            raise ValueError("Starting asset is not in the cycle.")

        i = nodes.index(self.start_node)
        self.cycle = nodes[i:] + nodes[:i] + (self.start_node,)

        self._legs = self._build_leg_table()

    def _build_leg_table(self):
        prefix = 1.0
        records = []

        for leg, (source, destination) in enumerate(
            zip(self.cycle[:-1], self.cycle[1:]),
            start=1
        ):
            edge = self.graph[source][destination]
            rate = edge["rate"]
            capacity = edge["capacity"] * self.liquidity_fraction

            if not (
                math.isfinite(rate) and rate > 0
                and math.isfinite(capacity) and capacity > 0
            ):
                raise ValueError("Invalid edge rate or capacity.")

            records.append({
                "leg": leg,
                "symbol": edge["symbol"],
                "side": edge["side"],
                "input_asset": source[1],
                "output_asset": destination[1],
                "rate": rate,
                "input_capacity": capacity,
                "start_asset_capacity": capacity / prefix
            })
            prefix *= rate

        self.conversion_rate = prefix

        return pd.DataFrame(records).set_index("leg")

    def summary(self):
        bottleneck = self._legs["start_asset_capacity"].idxmin()
        market_limit = self._legs.loc[bottleneck, "start_asset_capacity"]

        size = (
            market_limit
            if self.available_balance is None
            else min(market_limit, self.available_balance)
        )

        return pd.Series({
            "start_node": self.start_node,
            "market_size_limit": market_limit,
            "size_limit": size,
            "bottleneck_symbol": self._legs.loc[bottleneck, "symbol"],
            "return_bps": (self.conversion_rate - 1) * 10_000,
            "optimistic_profit": size * (self.conversion_rate - 1)
        })

    def leg_table(self):
        return self._legs.copy()
