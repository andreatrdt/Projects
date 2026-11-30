import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt


class ArbitrageVisualizer:

    def __init__(
        self,
        market_graph,
        opportunity,
        figsize=(12, 10)
    ):

        self.graph = market_graph.graph
        self.opportunity = opportunity
        self.figsize = figsize

    def plot(self):

        if self.opportunity is None:
            print("No arbitrage opportunity detected.")
            return

        cycle = self.opportunity.cycle

        cycle_nodes = set(cycle)

        cycle_edges = list(zip(
            cycle[:-1],
            cycle[1:]
        ))

        background_edges = [
            edge for edge in self.graph.edges
            if edge not in cycle_edges
        ]

        pos = nx.circular_layout(self.graph)

        fig, ax = plt.subplots(figsize=self.figsize)

        node_colors = [
            "lightgreen" if node in cycle_nodes
            else "lightgray"
            for node in self.graph.nodes
        ]

        labels = {
            node: f"{node[1]}\n{node[0]}"
            for node in self.graph.nodes
        }

        nx.draw_networkx_nodes(
            self.graph,
            pos,
            node_color=node_colors,
            node_size=2500,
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
            edgelist=background_edges,
            edge_color="lightgray",
            alpha=0.3,
            arrows=True,
            node_size=2500,
            connectionstyle="arc3,rad=0.15",
            ax=ax
        )

        nx.draw_networkx_edges(
            self.graph,
            pos,
            edgelist=cycle_edges,
            edge_color="green",
            width=3,
            arrows=True,
            arrowsize=25,
            node_size=2500,
            connectionstyle="arc3,rad=0.15",
            ax=ax
        )

        route = " → ".join(
            node[1] for node in cycle
        )

        ax.set_title(
            f"{route}\n"
            f"Return: {self.opportunity.return_bps:.4f} bps"
        )

        ax.margins(0.25)
        ax.axis("off")

        plt.show()

    def leg_table(self):

        if self.opportunity is None:
            return pd.DataFrame()

        cycle = self.opportunity.cycle

        records = []

        for i, (source, destination) in enumerate(
            zip(cycle[:-1], cycle[1:]),
            start=1
        ):

            edge = self.graph[source][destination]

            records.append({
                "leg": i,
                "from": source[1],
                "to": destination[1],
                "symbol": edge["symbol"],
                "side": edge["side"],
                "rate": edge["rate"],
                "input_capacity": edge["capacity"],
                "log_weight": edge["weight"]
            })

        return pd.DataFrame(records).set_index("leg")