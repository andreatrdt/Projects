import math
import pandas as pd

from .market_graph import MarketGraph


class ExecutionSimulator:

    def __init__(
        self,
        market,
        instruments,
        cycle,
        timestamp,
        start_node,
        start_amount,
        fee_rate,
        liquidity_fraction,
        decision_latency,
        leg_latency,
        end_exclusive
    ):
        self.market = market
        self.instruments = instruments
        self.timestamp = pd.Timestamp(timestamp)
        self.start_node = start_node
        self.start_amount = start_amount
        self.fee_rate = fee_rate
        self.liquidity_fraction = liquidity_fraction
        self.decision_latency = pd.Timedelta(decision_latency)
        self.leg_latency = pd.Timedelta(leg_latency)
        self.end_exclusive = pd.Timestamp(end_exclusive)

        if self.start_amount <= 0:
            raise ValueError("Starting amount must be positive.")

        if not 0 < liquidity_fraction <= 1:
            raise ValueError("Invalid liquidity fraction.")

        if min(self.decision_latency, self.leg_latency) < pd.Timedelta(0):
            raise ValueError("Latency cannot be negative.")

        nodes = tuple(cycle[:-1])

        if start_node not in nodes:
            raise ValueError("Starting asset not in cycle.")

        i = nodes.index(start_node)

        self.cycle = nodes[i:] + nodes[:i] + (start_node,)

    def run(self):

        amount = self.start_amount
        held_node = self.start_node

        records = []
        filled_legs = 0
        status = "completed"

        for leg, (source, destination) in enumerate(
            zip(self.cycle[:-1], self.cycle[1:]),
            start=1
        ):

            execution_time = (
                self.timestamp
                + self.decision_latency
                + leg * self.leg_latency
            )

            record = {
                "leg": leg,
                "timestamp": execution_time,
                "source": source[1],
                "destination": destination[1],
                "input_amount": amount
            }

            if execution_time >= self.end_exclusive:

                status = "end_of_data"
                record["status"] = status
                records.append(record)
                break

            graph = MarketGraph(
                snapshot=self.market.snapshot(execution_time),
                instruments=self.instruments,
                fee_rate=self.fee_rate
            ).graph

            if not graph.has_edge(source, destination):

                status = "missing_quote"
                record["status"] = status
                records.append(record)
                break

            edge = graph[source][destination]

            capacity = (
                edge["capacity"] * self.liquidity_fraction
            )

            record.update({
                "symbol": edge["symbol"],
                "rate": edge["rate"],
                "input_capacity": capacity
            })

            if amount > capacity and not math.isclose(
                amount, capacity, rel_tol=1e-12
            ):

                status = "insufficient_liquidity"
                record["status"] = status
                records.append(record)
                break

            amount *= edge["rate"]
            held_node = destination

            filled_legs += 1

            record["output_amount"] = amount
            record["status"] = "filled"

            records.append(record)

        completed = filled_legs == len(self.cycle) - 1

        summary = {
            "status": status,
            "filled_legs": filled_legs,
            "completed": completed,
            "start_amount": self.start_amount,
            "held_asset": held_node[1],
            "held_amount": amount,
            "pnl": (
                amount - self.start_amount
                if completed else float("nan")
            ),
            "return_bps": (
                (amount / self.start_amount - 1) * 10_000
                if completed else float("nan")
            ),
            "held_node": held_node,
            "last_attempt_time": records[-1]["timestamp"],
        }

        return pd.DataFrame(records), summary