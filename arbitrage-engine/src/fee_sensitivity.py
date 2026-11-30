"""Re-detect arbitrage for each hypothetical uniform taker-fee scenario."""
import math
import pandas as pd
import matplotlib.pyplot as plt

from src.historical_replay import HistoricalReplay


class FeeSensitivity:

    def __init__(
        self, market, instruments: dict, start, end, fees_bps,
        frequency="1s", tolerance=1e-12, progress_every=100,
        figsize=(12, 5)
    ):
        self.market = market
        self.instruments = instruments
        self.start = start
        self.end = end
        self.fees_bps = sorted(set(fees_bps))
        self.frequency = frequency
        self.tolerance = tolerance
        self.progress_every = progress_every
        self.figsize = figsize

        if not self.fees_bps or any(
            not math.isfinite(fee) or not 0 <= fee < 10_000
            for fee in self.fees_bps
        ):
            raise ValueError("Invalid fee scenarios.")

        self.replays = {}
        self.results = None

    def run(self):
        records = []
        self.replays = {}
        reference = None

        for fee_bps in self.fees_bps:
            print(f"\nTesting fee: {fee_bps} bps")
            replay = HistoricalReplay(
                market=self.market, instruments=self.instruments,
                start=self.start, end=self.end, frequency=self.frequency,
                fee_rate=fee_bps / 10_000, tolerance=self.tolerance,
                progress_every=self.progress_every
            )
            results = replay.run()
            self.replays[fee_bps] = results

            coverage = results[["has_market_data", "n_instruments"]]
            if reference is None:
                reference = coverage
            elif not coverage.equals(reference):
                raise RuntimeError("Market coverage changed between fee scenarios.")

            opp = results.loc[results["has_arbitrage"]]
            usable = int(results["has_market_data"].sum())
            records.append({
                "fee_bps": fee_bps,
                "snapshots": len(results),
                "usable_snapshots": usable,
                "detections": len(opp),
                "detection_rate_pct": 100 * len(opp) / usable if usable else float("nan"),
                "unique_routes": opp["route"].nunique(),
                "mean_net_return_bps": opp["return_bps"].mean(),
                "max_detected_net_return_bps": opp["return_bps"].max()
            })

        self.results = pd.DataFrame(records).set_index("fee_bps")

        if not self.results["detections"].is_monotonic_decreasing:
            raise RuntimeError("Detection count increased with fees; inspect detector tolerance.")

        return self.results

    def plot(self):
        if self.results is None:
            raise RuntimeError("Run the experiment first.")

        fig, axes = plt.subplots(1, 2, figsize=self.figsize)
        self.results["detection_rate_pct"].plot(ax=axes[0], marker="o")
        self.results["max_detected_net_return_bps"].plot(ax=axes[1], marker="o")
        axes[0].set(title="Arbitrage detection rate", xlabel="Fee per leg (bps)", ylabel="Detection rate (%)")
        axes[1].set(title="Highest detected net return", xlabel="Fee per leg (bps)", ylabel="Net return (bps)")
        axes[1].axhline(0, color="black", linestyle="--")
        for ax in axes:
            ax.grid(alpha=0.2)
        fig.tight_layout()
        plt.show()
