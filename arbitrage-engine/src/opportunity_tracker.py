import pandas as pd


class OpportunityTracker:

    def __init__(self, states):

        self.states = states.sort_index()


    def run(self):

        states = self.states

        detected = states["has_arbitrage"]

        episode_start = (
            detected
            & ~detected.shift(fill_value=False)
        )

        episode_id = episode_start.cumsum()

        observations = states.loc[detected].copy()

        observations["episode_id"] = episode_id.loc[detected]
        observations["timestamp"] = observations.index

        observations["state_end"] = (
            observations.index
            + pd.to_timedelta(
                observations["state_duration_ms"],
                unit="ms"
            )
        )

        episodes = observations.groupby("episode_id").agg(
            start=("timestamp", "first"),
            end=("state_end", "last"),
            detections=("return_bps", "size"),
            duration_ms=("state_duration_ms", "sum"),
            max_return_bps=("return_bps", "max"),
            mean_return_bps=("return_bps", "mean"),
            min_return_bps=("return_bps", "min")
        )

        return episodes