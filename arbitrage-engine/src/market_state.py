import numpy as np
import pandas as pd


class MarketState:

    def __init__(
        self,
        datasets: dict[str, pd.DataFrame],
        max_age: str = "2s"
    ):

        self.max_age = pd.Timedelta(max_age)

        if pd.isna(self.max_age) or self.max_age < pd.Timedelta(0):
            raise ValueError("max_age must be a valid non-negative duration.")

        self.datasets = {}

        for symbol, df in datasets.items():

            quotes = df.copy()

            quotes.index = pd.to_datetime(
                quotes["local_timestamp"],
                unit="us",
                utc=True
            )

            if quotes.index.hasnans:
                raise ValueError(f"{symbol}: missing local timestamps.")

            self.datasets[symbol] = quotes.sort_index(
                kind="stable"
            )

    def snapshot(self, timestamp) -> pd.DataFrame:

        timestamp = pd.to_datetime(timestamp, utc=True)

        if not isinstance(timestamp, pd.Timestamp) or pd.isna(timestamp):
            raise ValueError("A valid scalar timestamp is required.")

        records = []

        for symbol, df in self.datasets.items():

            position = df.index.searchsorted(
                timestamp,
                side="right"
            ) - 1

            if position < 0:
                continue

            quote = df.iloc[position]
            quote_time = df.index[position]

            if timestamp - quote_time > self.max_age:
                continue

            values = quote[
                ["bid_price", "ask_price",
                 "bid_amount", "ask_amount"]
            ].to_numpy(dtype=float)

            if not np.isfinite(values).all():
                continue

            bid, ask, bid_qty, ask_qty = values

            if not (0 < bid <= ask and bid_qty > 0 and ask_qty > 0):
                continue

            records.append({
                "symbol": symbol,
                "quote_time": quote_time,
                "age_ms": (
                    timestamp - quote_time
                ).total_seconds() * 1000,
                "bid_price": bid,
                "ask_price": ask,
                "bid_amount": bid_qty,
                "ask_amount": ask_qty
            })

        columns = [
            "symbol", "quote_time", "age_ms",
            "bid_price", "ask_price",
            "bid_amount", "ask_amount"
        ]

        return pd.DataFrame(
            records,
            columns=columns
        ).set_index("symbol")
