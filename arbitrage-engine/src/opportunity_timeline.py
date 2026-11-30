import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from .market_graph import MarketGraph


class OpportunityTimeline:

    def __init__(
        self,
        market,
        instruments,
        states,
        cycle,
        timestamp,
        fee_rate,
        window="500ms",
        figsize=(16, 5)
    ):
        self.market = market
        self.instruments = instruments
        self.states = states
        self.cycle = tuple(cycle)
        self.timestamp = pd.Timestamp(timestamp)
        self.fee_rate = fee_rate
        self.window = pd.Timedelta(window)
        self.figsize = figsize

    def reconstruct(self):

        start = self.timestamp - self.window
        end = self.timestamp + self.window

        timestamps = self.states.index

        left = max(
            0, timestamps.searchsorted(start) - 1
        )

        right = min(
            len(timestamps),
            timestamps.searchsorted(end, side="right") + 1
        )

        results = []

        for timestamp in timestamps[left:right]:

            snapshot = self.market.snapshot(timestamp)

            graph = MarketGraph(
                snapshot=snapshot,
                instruments=self.instruments,
                fee_rate=self.fee_rate
            ).graph

            edges = list(zip(
                self.cycle[:-1],
                self.cycle[1:]
            ))

            if all(graph.has_edge(u, v) for u, v in edges):

                weight = math.fsum(
                    graph[u][v]["weight"]
                    for u, v in edges
                )

                return_bps = math.expm1(-weight) * 10_000

            else:
                return_bps = np.nan

            results.append({
                "timestamp": timestamp,
                "return_bps": return_bps
            })

        return pd.DataFrame(results).set_index("timestamp")

    def plot(self):

        results = self.reconstruct()

        x = (
            results.index - self.timestamp
        ).total_seconds() * 1000

        y = results["return_bps"].to_numpy()

        fig, ax = plt.subplots(figsize=self.figsize)

        ax.step(
            x, y,
            where="post",
            color="black",
            linewidth=1.5
        )

        ax.fill_between(
            x, 0, np.maximum(y, 0),
            step="post",
            color="green",
            alpha=0.25,
            label="Profitable"
        )

        ax.fill_between(
            x, 0, np.minimum(y, 0),
            step="post",
            color="red",
            alpha=0.2,
            label="Not profitable"
        )

        ax.axhline(0, color="black", linestyle="--")

        ax.axvline(
            0,
            color="steelblue",
            linestyle="--",
            label="Selected detection"
        )

        route = " → ".join(
            asset for _, asset in self.cycle
        )

        window_ms = self.window.total_seconds() * 1000

        ax.set_xlim(-window_ms, window_ms)
        ax.set_title(route)
        ax.set_xlabel("Time relative to detection (ms)")
        ax.set_ylabel("Net return (bps)")
        ax.legend()
        ax.grid(alpha=0.2)

        plt.tight_layout()
        plt.show()

        return results