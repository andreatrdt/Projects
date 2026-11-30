import numpy as np
import pandas as pd

from .execution_simulator import ExecutionSimulator


class ExecutionStudy:

    def __init__(
        self,
        market,
        instruments,
        states,
        opportunities,
        start_node,
        fee_rate,
        liquidity_fraction,
        size_fraction,
        decision_latency,
        leg_latencies,
        end_exclusive
    ):

        self.leg_latencies = leg_latencies
        self.size_fraction = size_fraction

        self.simulator_params = {
            "market": market,
            "instruments": instruments,
            "start_node": start_node,
            "fee_rate": fee_rate,
            "liquidity_fraction": liquidity_fraction,
            "decision_latency": decision_latency,
            "end_exclusive": end_exclusive
        }

        self.signals = self._select_signals(
            states, opportunities, start_node
        )

    @staticmethod
    def _select_signals(states, opportunities, start_node):

        positions = np.flatnonzero(
            states["has_arbitrage"].to_numpy()
        )

        if len(positions) == 0:
            return opportunities.iloc[0:0].copy()

        episode_ids = pd.Series(
            np.cumsum(
                np.r_[True, np.diff(positions) > 1]
            ),
            index=states.index[positions]
        )

        signals = opportunities.loc[
            opportunities["cycle"].map(
                lambda cycle: start_node in cycle[:-1]
            )
            & opportunities["size_limit"].gt(0)
        ].copy()

        signals["episode_id"] = episode_ids.reindex(
            signals.index
        )

        if signals["episode_id"].isna().any():
            raise ValueError(
                "Signals do not match replay episodes."
            )

        return (
            signals.sort_index(kind="stable")
            .groupby("episode_id", sort=False)
            .head(1)
        )

    def run(self):

        records = []

        for timestamp, signal in self.signals.iterrows():

            for latency in self.leg_latencies:

                simulator = ExecutionSimulator(
                    **self.simulator_params,
                    cycle=signal["cycle"],
                    timestamp=timestamp,
                    start_amount=(
                        signal["size_limit"]
                        * self.size_fraction
                    ),
                    leg_latency=latency
                )

                _, summary = simulator.run()

                records.append({
                    "timestamp": timestamp,
                    "episode_id": signal["episode_id"],
                    "route": signal["route"],
                    "leg_latency": latency,
                    "detected_return_bps": signal["return_bps"],
                    **summary
                })

        self.results = pd.DataFrame(records)

        return self.results

    def summarize(self):

        if self.results.empty:
            return pd.DataFrame()

        results = self.results.copy()

        results["profitable"] = (
            results["completed"]
            & results["return_bps"].gt(0)
        )

        results["exposed"] = (
            ~results["completed"]
            & results["filled_legs"].gt(0)
        )

        results["no_fill"] = results["filled_legs"].eq(0)

        summary = results.groupby(
            "leg_latency", sort=False
        ).agg(
            attempts=("completed", "size"),
            completed=("completed", "sum"),
            profitable=("profitable", "sum"),
            exposed=("exposed", "sum"),
            no_fill=("no_fill", "sum"),
            mean_return_bps=("return_bps", "mean"),
            median_return_bps=("return_bps", "median"),
            worst_return_bps=("return_bps", "min")
        )

        summary["completion_rate_pct"] = (
            summary["completed"] / summary["attempts"] * 100
        )

        summary["profitable_attempt_rate_pct"] = (
            summary["profitable"] / summary["attempts"] * 100
        )

        return summary