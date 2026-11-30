from pathlib import Path
from datetime import date

import pandas as pd
import requests


class TardisDataLoader:

    BASE_URL = "https://datasets.tardis.dev/v1"

    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def build_url(
        self,
        exchange: str,
        symbol: str,
        day: str,
        data_type: str = "quotes"
    ) -> str:

        dt = date.fromisoformat(day)

        if dt.day != 1:
            raise ValueError(
                "Free historical data is available only "
                "for the first day of each month."
            )

        return (
            f"{self.BASE_URL}/{exchange}/{data_type}/"
            f"{dt:%Y/%m/%d}/{symbol}.csv.gz"
        )

    def load(
        self,
        exchange: str,
        symbol: str,
        day: str,
        data_type: str = "quotes"
    ) -> pd.DataFrame:

        path = self.download(
            exchange, symbol, day, data_type
        )

        return pd.read_csv(path)

    def download(
        self,
        exchange: str,
        symbol: str,
        day: str,
        data_type: str = "quotes"
    ) -> Path:

        url = self.build_url(
            exchange, symbol, day, data_type
        )

        destination = (
            self.data_dir
            / exchange
            / data_type
            / day
            / f"{symbol}.csv.gz"
        )

        if destination.exists():
            return destination

        destination.parent.mkdir(
            parents=True, exist_ok=True
        )

        temporary = destination.with_suffix(".part")

        try:
            with requests.get(
                url, stream=True, timeout=60
            ) as response:

                response.raise_for_status()

                with temporary.open("wb") as file:
                    for chunk in response.iter_content(
                        chunk_size=1024 * 1024
                    ):
                        file.write(chunk)

            temporary.replace(destination)

        except Exception:
            temporary.unlink(missing_ok=True)
            raise

        return destination

    @staticmethod
    def validate_quotes(df: pd.DataFrame, exchange: str, symbol: str, day: str):
        """Reject a wrongly identified or malformed daily quote cache."""
        required = {
            "exchange", "symbol", "local_timestamp",
            "bid_price", "ask_price", "bid_amount", "ask_amount"
        }
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{symbol}: missing columns {sorted(missing)}.")
        if not df["exchange"].eq(exchange).all():
            raise ValueError(f"{symbol}: unexpected exchange in cached data.")
        if not df["symbol"].eq(symbol).all():
            raise ValueError(f"{symbol}: unexpected symbol in cached data.")

        times = pd.to_datetime(df["local_timestamp"], unit="us", utc=True)
        start = pd.Timestamp(day, tz="UTC")
        end = start + pd.Timedelta(days=1)
        if times.isna().any() or not ((times >= start) & (times < end)).all():
            raise ValueError(f"{symbol}: missing or out-of-day local timestamps.")

        # Do not discard invalid book rows here. MarketState must see the
        # latest event, including missing or invalid quotes, to avoid reviving
        # an earlier valid book state.

    def load_universe(self, instruments: dict, day: str, data_type="quotes"):
        """Load a discovered universe; report missing datasets explicitly."""
        datasets = {}
        issues = []

        for symbol, (exchange, _, _) in instruments.items():
            try:
                df = self.load(exchange, symbol, day, data_type)
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else None
                if status not in (400, 404):
                    raise
                issues.append({"symbol": symbol, "reason": f"HTTP {status}"})
                continue
            except pd.errors.EmptyDataError:
                issues.append({"symbol": symbol, "reason": "Empty CSV"})
                continue

            if df.empty:
                issues.append({"symbol": symbol, "reason": "No records"})
                continue

            if data_type in ("quotes", "book_ticker"):
                self.validate_quotes(df, exchange, symbol, day)

            datasets[symbol] = df
            print(f"{symbol}: {len(df):,} rows")

        return datasets, pd.DataFrame(issues, columns=["symbol", "reason"])
