import math
import pandas as pd


class CycleEnumerator:

    def __init__(
        self,
        graph,
        start_node,
        max_legs,
        min_return_bps,
        start_balance,
        liquidity_fraction
    ):
        self.graph = graph
        self.start_node = start_node
        self.max_legs = max_legs
        self.min_return_bps = min_return_bps
        self.start_balance = start_balance
        self.liquidity_fraction = liquidity_fraction

        if max_legs < 2:
            raise ValueError("max_legs must be at least 2")

        if not 0 < liquidity_fraction <= 1:
            raise ValueError("Invalid liquidity fraction")

        if start_balance <= 0:
            raise ValueError("Invalid starting balance")

    def run(self):

        self.results = []

        if self.start_node in self.graph:
            self._search(
                current=self.start_node,
                path=(self.start_node,),
                multiplier=1.0,
                capacity=math.inf
            )

        columns = [
            "cycle",
            "route",
            "legs",
            "return_bps",
            "market_size_limit",
            "size_limit",
            "optimistic_profit"
        ]

        return pd.DataFrame(
            self.results,
            columns=columns
        ).sort_values(
            "optimistic_profit",
            ascending=False,
            ignore_index=True
        )

    def _search(
        self,
        current,
        path,
        multiplier,
        capacity
    ):

        for destination, edge in self.graph[current].items():

            rate = edge["rate"]

            if rate <= 0 or edge["capacity"] <= 0:
                continue

            new_multiplier = multiplier * rate

            new_capacity = min(
                capacity,
                edge["capacity"]
                * self.liquidity_fraction
                / multiplier
            )

            legs = len(path)

            if destination == self.start_node:

                if legs < 2:
                    continue

                return_bps = (
                    new_multiplier - 1
                ) * 10_000

                if return_bps <= self.min_return_bps:
                    continue

                cycle = path + (destination,)

                size_limit = min(
                    new_capacity,
                    self.start_balance
                )

                self.results.append({
                    "cycle": cycle,
                    "route": " → ".join(
                        f"{asset} ({exchange})"
                        for exchange, asset in cycle
                    ),
                    "legs": legs,
                    "return_bps": return_bps,
                    "market_size_limit": new_capacity,
                    "size_limit": size_limit,
                    "optimistic_profit": (
                        size_limit * (new_multiplier - 1)
                    )
                })

            elif (
                destination not in path
                and legs < self.max_legs
            ):

                self._search(
                    current=destination,
                    path=path + (destination,),
                    multiplier=new_multiplier,
                    capacity=new_capacity
                )