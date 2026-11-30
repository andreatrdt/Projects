from decimal import Decimal
import pandas as pd

from .inventory_ledger import InventoryLedger


class ConstrainedExecutionSimulator:

    def __init__(
        self,
        market,
        instruments,
        cycle,
        timestamp,
        start_node,
        start_amount,
        order_executor,
        decision_latency,
        leg_latency,
        end_exclusive
    ):
        self.market = market
        self.order_executor = order_executor
        self.timestamp = pd.Timestamp(timestamp)
        self.start_node = start_node
        self.start_amount = Decimal(str(start_amount))
        self.decision_latency = pd.Timedelta(decision_latency)
        self.leg_latency = pd.Timedelta(leg_latency)
        self.end_exclusive = pd.Timestamp(end_exclusive)

        if self.start_amount <= 0:
            raise ValueError("Invalid starting amount")

        if min(self.decision_latency, self.leg_latency) < pd.Timedelta(0):
            raise ValueError("Negative execution latency")

        nodes = tuple(cycle[:-1])

        if cycle[0] != cycle[-1]:
            raise ValueError("Cycle is not closed")

        if start_node not in nodes:
            raise ValueError("Starting asset not in cycle")

        if len(set(nodes)) != len(nodes):
            raise ValueError("Cycle must be simple")

        i = nodes.index(start_node)

        self.cycle = (
            nodes[i:] + nodes[:i] + (start_node,)
        )

        self.edges = {}

        for symbol, (exchange, base, quote) in instruments.items():

            self.edges[
                ((exchange, base), (exchange, quote))
            ] = (symbol, "SELL")

            self.edges[
                ((exchange, quote), (exchange, base))
            ] = (symbol, "BUY")

    def run(self):

        self.ledger = InventoryLedger(
            initial_balances={
                self.start_node: self.start_amount
            }
        )

        records = []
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
                "source": source,
                "destination": destination,
                "input_amount": self.ledger.balance(source)
            }

            if execution_time >= self.end_exclusive:
                status = "end_of_data"
                records.append({**record, "status": status})
                break

            if (source, destination) not in self.edges:
                status = "missing_instrument"
                records.append({**record, "status": status})
                break

            symbol, side = self.edges[source, destination]

            snapshot = self.market.snapshot(execution_time)

            if symbol not in snapshot.index:
                status = "missing_quote"
                records.append({**record, "status": status})
                break

            quote = snapshot.loc[symbol]

            order = self.order_executor.execute(
                symbol=symbol,
                side=side,
                input_amount=self.ledger.balance(source),
                price=quote[
                    "ask_price" if side == "BUY" else "bid_price"
                ],
                available_base_qty=quote[
                    "ask_amount" if side == "BUY" else "bid_amount"
                ]
            )

            filled = self.ledger.apply_order(
                source=source,
                destination=destination,
                order=order,
                timestamp=execution_time
            )

            records.append({
                **record,
                **order,
                "source_balance_after": self.ledger.balance(source),
                "destination_balance_after": self.ledger.balance(destination)
            })

            if not filled:
                status = order["status"]
                break

        ending_cash = self.ledger.balance(self.start_node)

        residual_inventory = {
            node: amount
            for node, amount in self.ledger.balances.items()
            if node != self.start_node and amount > 0
        }

        summary = {
            "status": status,
            "completed": status == "completed",
            "filled_legs": len(self.ledger.transactions),
            "start_amount": self.start_amount,
            "ending_cash": ending_cash,
            "cash_change": ending_cash - self.start_amount,
            "residual_inventory": residual_inventory,
            "fully_cash": not residual_inventory
        }

        return pd.DataFrame(records), summary