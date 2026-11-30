import math
import numpy as np
import pandas as pd

from .market_graph import MarketGraph
from .opportunity_tracker import OpportunityTracker


class RouteOpportunityTracker:

    def __init__(
        self,
        market,
        instruments,
        states,
        opportunities,
        fee_rate,
        min_return_bps=1e-8
    ):
        self.market = market
        self.instruments = instruments
        self.states = states.sort_index()
        self.opportunities = opportunities
        self.fee_rate = fee_rate
        self.min_return_bps = min_return_bps

        self.cycles = sorted({
            self._canonical_cycle(cycle)
            for cycle in opportunities["cycle"]
        })

    @staticmethod
    def _canonical_cycle(cycle):

        nodes = tuple(cycle[:-1])

        canonical = min(
            nodes[i:] + nodes[:i]
            for i in range(len(nodes))
        )

        return canonical + (canonical[0],)

    def run(self):

        detected = self.states["has_arbitrage"]

        episode_ids = (
            detected
            & ~detected.shift(fill_value=False)
        ).cumsum()

        results = []
        candidate_frames = []

        for episode_id, states in (
            self.states.loc[detected]
            .groupby(episode_ids.loc[detected])
        ):

            returns = {
                cycle: []
                for cycle in self.cycles
            }

            for timestamp in states.index:

                graph = MarketGraph(
                    snapshot=self.market.snapshot(timestamp),
                    instruments=self.instruments,
                    fee_rate=self.fee_rate
                ).graph

                for cycle in self.cycles:

                    edges = list(zip(
                        cycle[:-1], cycle[1:]
                    ))

                    if all(
                        graph.has_edge(u, v)
                        for u, v in edges
                    ):
                        weight = math.fsum(
                            graph[u][v]["weight"]
                            for u, v in edges
                        )

                        value = math.expm1(-weight) * 10_000

                    else:
                        value = np.nan

                    returns[cycle].append(value)

            for cycle, values in returns.items():

                route_states = states.copy()

                route_states["return_bps"] = values

                route_states["has_arbitrage"] = (
                    route_states["return_bps"]
                    > self.min_return_bps
                )

                candidates = route_states.loc[
                    route_states["has_arbitrage"],
                    ["return_bps", "state_duration_ms"]
                ].copy()

                if not candidates.empty:

                    candidates["cycle"] = [cycle] * len(candidates)

                    candidates["route"] = " → ".join(
                        asset for _, asset in cycle
                    )

                    candidates["market_episode_id"] = episode_id

                    candidate_frames.append(candidates)

                episodes = OpportunityTracker(
                    states=route_states
                ).run()

                if not episodes.empty:

                    episodes["market_episode_id"] = episode_id

                    episodes["route"] = " → ".join(
                        asset for _, asset in cycle
                    )

                    episodes["cycle"] = [cycle] * len(episodes)

                    results.append(episodes)
                    
        self.candidate_opportunities = (
            pd.concat(candidate_frames).sort_index(kind="stable")
            if candidate_frames
            else pd.DataFrame(
                columns=[
                    "return_bps",
                    "state_duration_ms",
                    "cycle",
                    "route",
                    "market_episode_id"
                ]
            )
        )
        if not results:
            return pd.DataFrame()

        return pd.concat(results, ignore_index=True)