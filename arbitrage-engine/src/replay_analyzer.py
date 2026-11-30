"""Descriptive diagnostics; detections are not distinct trades or realized P&L."""
import pandas as pd
import matplotlib.pyplot as plt


class ReplayAnalyzer:

    def __init__(
        self, results: pd.DataFrame, n_instruments: int,
        fee_rate: float = 0.0, top_n: int = 10, bins: int = 30,
        figsize: tuple = (16, 10)
    ):
        if n_instruments <= 0 or not 0 <= fee_rate < 1:
            raise ValueError("Invalid universe size or fee rate.")
        if top_n <= 0 or bins <= 0:
            raise ValueError("top_n and bins must be positive.")

        self.results = results.copy().sort_index()
        self.n_instruments = n_instruments
        self.fee_rate = fee_rate
        self.top_n = top_n
        self.bins = bins
        self.figsize = figsize
        self.opportunities = self.results.loc[self.results["has_arbitrage"]].copy()
        self._calculate_metrics()

    def _calculate_metrics(self):
        opp = self.opportunities
        net_factor = 1 + opp["return_bps"] / 10_000
        # Valid for the uniform received-asset fee model used by MarketGraph.
        gross_factor = net_factor / (1 - self.fee_rate) ** opp["legs"]
        opp["gross_return_bps"] = (gross_factor - 1) * 10_000
        opp["break_even_fee_bps"] = (
            1 - gross_factor ** (-1 / opp["legs"])
        ) * 10_000

    def summary(self):
        results = self.results
        opp = self.opportunities
        usable = int(results["has_market_data"].sum())

        metrics = {
            "snapshots": len(results),
            "usable_snapshots": usable,
            "full_market_snapshots": int(
                (results["n_instruments"] == self.n_instruments).sum()
            ),
            "arbitrage_snapshots": len(opp),
            "detection_rate_pct": 100 * len(opp) / usable if usable else float("nan"),
            "unique_detected_routes": opp["route"].nunique(),
            "mean_return_bps": opp["return_bps"].mean(),
            "median_return_bps": opp["return_bps"].median(),
            "max_return_bps": opp["return_bps"].max(),
            "median_break_even_fee_bps": opp["break_even_fee_bps"].median(),
            "max_break_even_fee_bps": opp["break_even_fee_bps"].max(),
            "mean_instruments": results["n_instruments"].mean(),
            "mean_market_coverage_pct": (
                100 * results["n_instruments"].mean() / self.n_instruments
            ),
            "median_detector_ms": results["detector_ms"].median(),
            "p95_detector_ms": results["detector_ms"].quantile(0.95),
            "median_elapsed_ms": results["elapsed_ms"].median()
        }

        if "uses_funded_asset" in results and results["uses_funded_asset"].notna().any():
            metrics["detected_cycles_using_start_asset"] = int(
                results["uses_funded_asset"].eq(True).sum()
            )
            metrics["median_optimistic_profit_per_detected_cycle"] = (
                opp["optimistic_profit"].median()
            )

        return pd.Series(metrics, name="value")

    def route_summary(self):
        routes = self.opportunities.groupby("route").agg(
            detections=("return_bps", "size"),
            legs=("legs", "first"),
            mean_return_bps=("return_bps", "mean"),
            max_return_bps=("return_bps", "max"),
            mean_break_even_fee_bps=("break_even_fee_bps", "mean"),
            max_break_even_fee_bps=("break_even_fee_bps", "max")
        )
        return routes.sort_values("detections", ascending=False).head(self.top_n)

    def plot(self):
        opp = self.opportunities
        fig, axes = plt.subplots(2, 2, figsize=self.figsize)

        if opp.empty:
            for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
                ax.text(0.5, 0.5, "No detected cycles", ha="center",
                        va="center", transform=ax.transAxes)
        else:
            axes[0, 0].scatter(opp.index, opp["return_bps"], s=8, alpha=0.6)
            axes[0, 1].hist(opp["return_bps"].dropna(), bins=self.bins, edgecolor="white")
            axes[1, 0].hist(opp["break_even_fee_bps"].dropna(), bins=self.bins, edgecolor="white")

        axes[0, 0].set(title="Detected arbitrage returns", ylabel="Return (bps)")
        axes[0, 1].set(title="Return distribution", xlabel="Return (bps)", ylabel="Detections")
        axes[1, 0].set(title="Break-even fee distribution", xlabel="Fee per leg (bps)", ylabel="Detections")

        coverage = 100 * self.results["n_instruments"] / self.n_instruments
        axes[1, 1].plot(coverage)
        axes[1, 1].set(title="Available market coverage", ylabel="Coverage (%)", ylim=(0, 105))
        for ax in axes.flat:
            ax.grid(alpha=0.2)
        for ax in (axes[0, 0], axes[1, 1]):
            ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        plt.show()
