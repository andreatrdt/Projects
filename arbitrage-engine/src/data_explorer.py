import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class MarketDataExplorer:

    REQUIRED_COLUMNS = {
        "local_timestamp",
        "bid_price",
        "ask_price",
        "bid_amount",
        "ask_amount"
    }

    def __init__(
        self,
        datasets: dict[str, pd.DataFrame],
        triangle: tuple[str, str, str],
        overview_freq: str = "1min",
        triangle_freq: str = "1s",
        max_age: str = "2s",
        overview_figsize: tuple = (16, 13),
        triangle_figsize: tuple = (16, 5)
    ):

        self.triangle = tuple(triangle)
        self.overview_freq = overview_freq
        self.triangle_freq = triangle_freq
        self.max_age = pd.Timedelta(max_age)

        self.overview_figsize = overview_figsize
        self.triangle_figsize = triangle_figsize

        self._validate_configuration(datasets)

        self.datasets = {
            symbol: self._prepare_dataframe(df)
            for symbol, df in datasets.items()
        }

    # ==================================================
    # VALIDATION AND DATA PREPARATION
    # ==================================================

    def _validate_configuration(self, datasets):

        if not datasets:
            raise ValueError("No datasets provided.")

        if len(self.triangle) != 3 or len(set(self.triangle)) != 3:
            raise ValueError(
                "The triangle must contain three distinct instruments."
            )

        missing = set(self.triangle) - set(datasets)

        if missing:
            raise ValueError(f"Missing datasets: {missing}")

        if self.max_age < pd.Timedelta(0):
            raise ValueError("max_age cannot be negative.")

        for symbol, df in datasets.items():

            missing_columns = (
                self.REQUIRED_COLUMNS - set(df.columns)
            )

            if missing_columns:
                raise ValueError(
                    f"{symbol}: missing columns {missing_columns}"
                )

            if df.empty:
                raise ValueError(f"{symbol}: empty dataset.")

    @staticmethod
    def _prepare_dataframe(df):

        df = df.copy()

        df.index = pd.to_datetime(
            df["local_timestamp"],
            unit="us",
            utc=True
        )

        df.index.name = "time"

        if df.index.hasnans:
            raise ValueError("Dataset contains invalid timestamps.")

        return df.sort_index(kind="stable")

    @staticmethod
    def _valid_quotes(df):

        bid = df["bid_price"]
        ask = df["ask_price"]

        return (
            np.isfinite(bid)
            & np.isfinite(ask)
            & (bid > 0)
            & (ask >= bid)
        )

    # ==================================================
    # MARKET MICROSTRUCTURE
    # ==================================================

    def plot_overview(self):

        fig, axes = plt.subplots(
            4, 1,
            figsize=self.overview_figsize,
            sharex=True
        )

        for symbol, df in self.datasets.items():

            bid = df["bid_price"]
            ask = df["ask_price"]

            bid_qty = df["bid_amount"]
            ask_qty = df["ask_amount"]

            valid = self._valid_quotes(df)

            mid = ((bid + ask) / 2).where(valid)

            spread = (
                (ask - bid) / mid * 10_000
            ).where(valid)

            valid_depth = (
                valid
                & np.isfinite(bid_qty)
                & np.isfinite(ask_qty)
                & (bid_qty >= 0)
                & (ask_qty >= 0)
                & ((bid_qty + ask_qty) > 0)
            )

            imbalance = (
                (bid_qty - ask_qty)
                / (bid_qty + ask_qty)
            ).where(valid_depth)

            # Normalised mid-prices
            price = mid.resample(self.overview_freq).median()

            if not price.dropna().empty:

                normalised = price / price.dropna().iloc[0] * 100

                normalised.plot(
                    ax=axes[0],
                    label=symbol
                )

            # Relative bid-ask spread
            spread.resample(self.overview_freq).median().plot(
                ax=axes[1],
                label=symbol
            )

            # Top-of-book imbalance
            imbalance.resample(self.overview_freq).median().plot(
                ax=axes[2],
                label=symbol
            )

            # Quote update intensity
            df.resample(self.overview_freq).size().plot(
                ax=axes[3],
                label=symbol
            )

        titles = [
            "Normalised mid-prices",
            "Relative bid-ask spread",
            "Top-of-book imbalance",
            "Quote update intensity"
        ]

        labels = [
            "Index (base 100)",
            "Basis points",
            "Imbalance",
            f"Updates per {self.overview_freq}"
        ]

        for ax, title, label in zip(axes, titles, labels):

            ax.set_title(title)
            ax.set_ylabel(label)
            ax.legend()
            ax.grid(alpha=0.2)

        axes[2].axhline(
            0,
            color="black",
            alpha=0.3
        )

        plt.tight_layout()
        plt.show()

    # ==================================================
    # MARKET SYNCHRONISATION
    # ==================================================

    def _align_triangle(self) -> pd.DataFrame:

        start = max(
            self.datasets[s].index.min()
            for s in self.triangle
        )

        end = min(
            self.datasets[s].index.max()
            for s in self.triangle
        )

        if start >= end:
            raise ValueError(
                "Triangle datasets have no overlapping time interval."
            )

        grid = pd.date_range(
            start=start.ceil(self.triangle_freq),
            end=end.floor(self.triangle_freq),
            freq=self.triangle_freq
        )

        if grid.empty:
            raise ValueError("The sampling grid is empty.")

        aligned = pd.DataFrame(index=grid)

        for symbol in self.triangle:

            df = self.datasets[symbol]

            quotes = df[["bid_price", "ask_price"]].copy()

            quotes = quotes.where(
                self._valid_quotes(df)
            )

            quotes = quotes.add_prefix(f"{symbol}_")

            aligned = pd.merge_asof(
                aligned,
                quotes,
                left_index=True,
                right_index=True,
                direction="backward",
                tolerance=self.max_age
            )

        return aligned

    # ==================================================
    # TRIANGULAR ARBITRAGE
    # ==================================================

    def calculate_triangle_returns(self) -> pd.DataFrame:

        bridge_ref, target_ref, target_bridge = self.triangle

        aligned = self._align_triangle()

        forward = (
            aligned[f"{target_ref}_bid_price"]
            / (
                aligned[f"{bridge_ref}_ask_price"]
                * aligned[f"{target_bridge}_ask_price"]
            ) - 1
        ) * 10_000

        backward = (
            aligned[f"{target_bridge}_bid_price"]
            * aligned[f"{bridge_ref}_bid_price"]
            / aligned[f"{target_ref}_ask_price"] - 1
        ) * 10_000

        return pd.DataFrame({
            "forward_bps": forward,
            "backward_bps": backward
        })

    def plot_triangle(self) -> pd.DataFrame:

        results = self.calculate_triangle_returns()

        ax = results.plot(
            figsize=self.triangle_figsize
        )

        ax.axhline(
            0,
            color="black",
            linestyle="--"
        )

        ax.set_title("Triangular arbitrage gross returns")
        ax.set_ylabel("Gross return (bps)")
        ax.grid(alpha=0.2)

        plt.tight_layout()
        plt.show()

        return results