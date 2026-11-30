import math

import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt


class MarketGraph:

    def __init__(
        self,
        snapshot: pd.DataFrame,
        instruments: dict[str, tuple[str, str, str]],
        fee_rate: float = 0.0,
        figsize: tuple = (10, 8)
    ):

        if not 0 <= fee_rate < 1:
            raise ValueError("Invalid fee rate.")

        self.snapshot = snapshot
        self.instruments = instruments
        self.fee_rate = fee_rate
        self.figsize = figsize

        self.graph = nx.DiGraph()

        self._build_graph()

    def _build_graph(self):

        for symbol, quote in self.snapshot.iterrows():

            exchange, base, counter = self.instruments[symbol]

            source = (exchange, base)
            destination = (exchange, counter)

            bid = quote["bid_price"]
            ask = quote["ask_price"]

            if not (
                all(math.isfinite(x) for x in (bid, ask))
                and 0 < bid <= ask
            ):
                raise ValueError(f"{symbol}: invalid bid/ask.")

            # Sell base currency
            self._add_edge(
                source=source,
                destination=destination,
                symbol=symbol,
                side="sell",
                rate=bid * (1 - self.fee_rate),
                capacity=quote["bid_amount"]
            )

            # Buy base currency
            self._add_edge(
                source=destination,
                destination=source,
                symbol=symbol,
                side="buy",
                rate=(1 / ask) * (1 - self.fee_rate),
                capacity=ask * quote["ask_amount"]
            )

    def _add_edge(
        self,
        source,
        destination,
        symbol,
        side,
        rate,
        capacity
    ):

        if not (
            math.isfinite(rate) and rate > 0
            and math.isfinite(capacity) and capacity > 0
        ):
            raise ValueError(f"{symbol}: invalid rate or capacity.")

        if self.graph.has_edge(source, destination):
            raise ValueError(
                "Multiple instruments for the same directed edge."
            )

        self.graph.add_edge(
            source,
            destination,
            symbol=symbol,
            side=side,
            rate=rate,
            weight=-math.log(rate),
            capacity=capacity
        )

    def edge_table(self) -> pd.DataFrame:

        return pd.DataFrame([
            {
                "source": source,
                "destination": destination,
                **attributes
            }
            for source, destination, attributes
            in self.graph.edges(data=True)
        ])

    def plot(self):

        fig, ax = plt.subplots(figsize=self.figsize)

        pos = nx.circular_layout(self.graph)

        labels = {
            node: f"{node[1]}\n{node[0]}"
            for node in self.graph.nodes
        }

        nx.draw_networkx_nodes(
            self.graph,
            pos,
            node_size=2500,
            node_color="lightblue",
            ax=ax
        )

        nx.draw_networkx_labels(
            self.graph,
            pos,
            labels=labels,
            ax=ax
        )

        nx.draw_networkx_edges(
            self.graph,
            pos,
            arrows=True,
            arrowsize=20,
            node_size=2500,
            connectionstyle="arc3,rad=0.15",
            ax=ax
        )

        ax.set_title("Directed Market Graph")
        ax.margins(0.25)
        ax.axis("off")

        plt.show()
