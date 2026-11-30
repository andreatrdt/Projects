import math
import pandas as pd

from .market_state import MarketState
from .market_graph import MarketGraph


class OpportunityValidator:

    def __init__(
        self,
        opportunities,
        instruments,
        loader,
        day,
        data_type,
        max_age,
        fee_rate
    ):
        self.opportunities = opportunities.copy()
        self.instruments = instruments
        self.loader = loader
        self.day = day
        self.data_type = data_type
        self.max_age = max_age
        self.fee_rate = fee_rate

        self.edge_symbols = self._build_edge_mapping()
        self.required_instruments = self._get_required_instruments()

    def _build_edge_mapping(self):

        mapping = {}

        for symbol, (exchange, base, quote) in self.instruments.items():

            edges = [
                ((exchange, base), (exchange, quote)),
                ((exchange, quote), (exchange, base))
            ]

            for edge in edges:

                if edge in mapping:
                    raise ValueError(f"Ambiguous instrument for {edge}")

                mapping[edge] = symbol

        return mapping

    def _get_required_instruments(self):

        symbols = set()

        for cycle in self.opportunities["cycle"]:

            for source, destination in zip(cycle[:-1], cycle[1:]):

                symbols.add(
                    self.edge_symbols[(source, destination)]
                )

        return {
            symbol: self.instruments[symbol]
            for symbol in sorted(symbols)
        }

    def run(self):

        datasets, self.load_issues = self.loader.load_universe(
            instruments=self.required_instruments,
            day=self.day,
            data_type=self.data_type
        )

        market = MarketState(
            datasets=datasets,
            max_age=self.max_age
        ) if datasets else None

        results = []

        for timestamp, opportunity in self.opportunities.iterrows():

            cycle = opportunity["cycle"]

            snapshot = (
                market.snapshot(timestamp)
                if market is not None
                else pd.DataFrame()
            )

            graph = MarketGraph(
                snapshot=snapshot,
                instruments=self.required_instruments,
                fee_rate=self.fee_rate
            ).graph if not snapshot.empty else None

            weights = []
            missing_symbols = []

            for source, destination in zip(cycle[:-1], cycle[1:]):

                if graph is None or not graph.has_edge(
                    source, destination
                ):

                    missing_symbols.append(
                        self.edge_symbols[(source, destination)]
                    )

                else:

                    weights.append(
                        graph[source][destination]["weight"]
                    )

            if missing_symbols:

                validation_return = float("nan")
                status = "missing_quote"

            else:

                validation_return = (
                    math.expm1(-math.fsum(weights)) * 10_000
                )

                status = (
                    "profitable"
                    if validation_return > 1e-8
                    else "not_profitable"
                )

            results.append({
                "route": opportunity["route"],
                "original_return_bps": opportunity["return_bps"],
                "validation_return_bps": validation_return,
                "difference_bps": (
                    validation_return - opportunity["return_bps"]
                ),
                "status": status,
                "missing_symbols": tuple(missing_symbols)
            })

        return pd.DataFrame(
            results,
            index=self.opportunities.index
        )