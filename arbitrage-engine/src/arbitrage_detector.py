import math
from dataclasses import dataclass

from src.market_graph import MarketGraph


@dataclass(frozen=True)
class ArbitrageOpportunity:

    cycle: tuple
    log_weight: float
    conversion_rate: float
    return_bps: float


class ArbitrageDetector:

    def __init__(
        self,
        market_graph: MarketGraph,
        tolerance: float = 1e-12
    ):

        self.graph = market_graph.graph
        self.tolerance = tolerance

    # ==================================================
    # BELLMAN-FORD ALGORITHM
    # ==================================================

    def find_negative_cycle(self):

        nodes = list(self.graph.nodes)

        if not nodes:
            return None

        distances = {
            node: 0.0 for node in nodes
        }

        predecessors = {}

        edges = list(self.graph.edges(data=True))

        for _ in range(len(nodes)):

            updated_node = None

            for source, destination, data in edges:

                candidate = (
                    distances[source] + data["weight"]
                )

                if (
                    candidate
                    < distances[destination] - self.tolerance
                ):

                    distances[destination] = candidate
                    predecessors[destination] = source

                    updated_node = destination

            if updated_node is None:
                return None

        cycle = self._reconstruct_cycle(
            updated_node,
            predecessors
        )

        return self._evaluate_cycle(cycle)

    # ==================================================
    # CYCLE RECONSTRUCTION
    # ==================================================

    def _reconstruct_cycle(self, node, predecessors):

        for _ in range(len(self.graph.nodes)):
            node = predecessors[node]

        start = node
        cycle = [start]

        node = predecessors[start]

        while node != start:

            cycle.append(node)
            node = predecessors[node]

        cycle.append(start)
        cycle.reverse()

        return tuple(cycle)

    # ==================================================
    # ARBITRAGE EVALUATION
    # ==================================================

    def _evaluate_cycle(self, cycle):

        weights = [
            self.graph[source][destination]["weight"]
            for source, destination
            in zip(cycle[:-1], cycle[1:])
        ]

        total_weight = math.fsum(weights)

        if total_weight >= -self.tolerance:
            return None

        return ArbitrageOpportunity(
            cycle=cycle,
            log_weight=total_weight,
            conversion_rate=math.exp(-total_weight),
            return_bps=math.expm1(-total_weight) * 10_000
        )