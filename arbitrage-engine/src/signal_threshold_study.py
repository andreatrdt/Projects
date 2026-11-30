import numpy as np
import pandas as pd


class SignalThresholdStudy:

    def __init__(self, trials, thresholds_bps):

        self.trials = trials
        self.thresholds_bps = thresholds_bps

    def run(self):

        records = []

        for latency, trials in self.trials.groupby(
            "leg_latency", sort=False
        ):

            for threshold in self.thresholds_bps:

                selected = trials.loc[
                    trials["detected_return_bps"] > threshold
                ]

                resolved = selected["cash_return_bps"].dropna()

                attempts = len(selected)
                profitable = resolved.gt(0).sum()

                records.append({
                    "leg_latency": latency,
                    "min_return_bps": threshold,
                    "attempts": attempts,
                    "resolved": len(resolved),
                    "unresolved": attempts - len(resolved),
                    "profitable": profitable,
                    "mean_detected_bps": (
                        selected["detected_return_bps"].mean()
                    ),
                    "mean_cash_bps": resolved.mean(),
                    "median_cash_bps": resolved.median(),
                    "worst_cash_bps": resolved.min(),
                    "profitable_attempt_rate_pct": (
                        profitable / attempts * 100
                        if attempts else np.nan
                    )
                })

        return pd.DataFrame(records)