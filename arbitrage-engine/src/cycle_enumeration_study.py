import pandas as pd

from .market_graph import MarketGraph
from .cycle_enumerator import CycleEnumerator


class CycleEnumerationStudy:

    def __init__(
        self,
        market,
        instruments,
        states,
        fee_rate,
        start_node,
        max_legs,
        min_return_bps,
        start_balance,
        liquidity_fraction
    ):

        self.market = market
        self.instruments = instruments
        self.fee_rate = fee_rate

        self.timestamps = states.index[
            states["has_arbitrage"]
        ]

        self.enumerator_params = {
            "start_node": start_node,
            "max_legs": max_legs,
            "min_return_bps": min_return_bps,
            "start_balance": start_balance,
            "liquidity_fraction": liquidity_fraction
        }

    def run(self):

        frames = []
        summaries = []

        for timestamp in self.timestamps:

            graph = MarketGraph(
                snapshot=self.market.snapshot(timestamp),
                instruments=self.instruments,
                fee_rate=self.fee_rate
            ).graph

            opportunities = CycleEnumerator(
                graph=graph,
                **self.enumerator_params
            ).run()

            summaries.append({
                "timestamp": timestamp,
                "n_cycles": len(opportunities),
                "best_return_bps": (
                    opportunities["return_bps"].max()
                ),
                "best_optimistic_profit": (
                    opportunities["optimistic_profit"].max()
                )
            })

            if opportunities.empty:
                continue

            opportunities["timestamp"] = timestamp
            opportunities["rank"] = (
                opportunities.index + 1
            )

            frames.append(opportunities)

        self.opportunities = (
            pd.concat(frames, ignore_index=True)
            .set_index("timestamp")
            if frames else pd.DataFrame()
        )

        self.summary = pd.DataFrame(
            summaries,
            columns=[
                "timestamp",
                "n_cycles",
                "best_return_bps",
                "best_optimistic_profit"
            ]
        ).set_index("timestamp")

        return self.opportunities, self.summary