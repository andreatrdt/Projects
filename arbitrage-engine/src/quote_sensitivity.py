"""Compare quote-age assumptions and data feeds on a common market universe."""
import pandas as pd

from src.market_state import MarketState
from src.historical_replay import HistoricalReplay


class QuoteSensitivity:

    def __init__(
        self, datasets_by_feed, instruments, start, end, max_ages,
        frequency="1s", fee_rate=0.0, tolerance=1e-12,
        progress_every=0
    ):
        if not datasets_by_feed or not max_ages:
            raise ValueError("Provide at least one feed and quote-age scenario.")

        common = set(instruments)
        for datasets in datasets_by_feed.values():
            common &= set(datasets)

        if not common:
            raise ValueError("No common instruments across feeds.")

        self.instruments = {s: instruments[s] for s in sorted(common)}
        self.datasets_by_feed = datasets_by_feed
        self.start = start
        self.end = end
        self.max_ages = tuple(dict.fromkeys(max_ages))
        self.frequency = frequency
        self.fee_rate = fee_rate
        self.tolerance = tolerance
        self.progress_every = progress_every
        self.replays = {}

    def run(self):
        rows = []
        self.replays = {}

        for feed, datasets in self.datasets_by_feed.items():
            common_data = {s: datasets[s] for s in self.instruments}

            for age in self.max_ages:
                print(f"Feed: {feed}; maximum quote age: {age}")
                market = MarketState(common_data, max_age=age)
                replay = HistoricalReplay(
                    market=market, instruments=self.instruments,
                    start=self.start, end=self.end, frequency=self.frequency,
                    fee_rate=self.fee_rate, tolerance=self.tolerance,
                    progress_every=self.progress_every
                )
                results = replay.run()
                self.replays[(feed, age)] = results
                usable = int(results["has_market_data"].sum())
                hits = int(results["has_arbitrage"].sum())
                rows.append({
                    "feed": feed,
                    "max_quote_age": age,
                    "universe_size": len(self.instruments),
                    "snapshots": len(results),
                    "usable_snapshots": usable,
                    "full_market_snapshots": int(
                        (results["n_instruments"] == len(self.instruments)).sum()
                    ),
                    "mean_coverage_pct": 100 * results["n_instruments"].mean() / len(self.instruments),
                    "detections": hits,
                    "detection_rate_pct": 100 * hits / usable if usable else float("nan"),
                    "max_detected_return_bps": results["return_bps"].max()
                })

        return pd.DataFrame(rows).set_index(["feed", "max_quote_age"])
