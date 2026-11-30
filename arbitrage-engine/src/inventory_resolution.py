from decimal import Decimal
import pandas as pd

from .inventory_ledger import InventoryLedger


class InventoryResolution:

    def __init__(
        self,
        market,
        edges,
        start_node,
        order_executor,
        leg_latency,
        end_exclusive
    ):
        self.market = market
        self.edges = edges
        self.start_node = start_node
        self.order_executor = order_executor
        self.leg_latency = pd.Timedelta(leg_latency)
        self.end_exclusive = pd.Timestamp(end_exclusive)

    def run(self, balances, timestamp, start_amount):

        self.ledger = InventoryLedger(
            initial_balances=balances
        )

        start_amount = Decimal(str(start_amount))
        timestamp = pd.Timestamp(timestamp)

        positions = sorted(
            node for node, amount in balances.items()
            if node != self.start_node and amount > 0
        )

        records = []
        last_timestamp = timestamp

        for i, source in enumerate(positions, start=1):

            execution_time = timestamp + i * self.leg_latency
            last_timestamp = execution_time

            record = {
                "timestamp": execution_time,
                "source": source,
                "destination": self.start_node,
                "input_amount": self.ledger.balance(source)
            }

            if execution_time >= self.end_exclusive:
                records.append({
                    **record, "status": "end_of_data"
                })
                continue

            edge = self.edges.get(
                (source, self.start_node)
            )

            if edge is None:
                records.append({
                    **record, "status": "missing_instrument"
                })
                continue

            symbol, side = edge

            snapshot = self.market.snapshot(execution_time)

            if symbol not in snapshot.index:
                records.append({
                    **record, "status": "missing_quote"
                })
                continue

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

            self.ledger.apply_order(
                source=source,
                destination=self.start_node,
                order=order,
                timestamp=execution_time
            )

            records.append({**record, **order})

        cash = self.ledger.balance(self.start_node)

        residuals = {
            node: amount
            for node, amount in self.ledger.balances.items()
            if node != self.start_node and amount > 0
        }

        marks = self._mark_inventory(
            residuals, last_timestamp
        )

        marked_inventory = (
            sum(marks.values(), Decimal(0))
            if all(value is not None for value in marks.values())
            else None
        )

        portfolio_value = (
            cash + marked_inventory
            if marked_inventory is not None
            else None
        )

        summary = {
            "initial_capital": start_amount,
            "ending_cash": cash,
            "cash_change": cash - start_amount,
            "residual_inventory": residuals,
            "residual_marks": marks,
            "marked_inventory_value": marked_inventory,
            "marked_portfolio_value": portfolio_value,
            "marked_pnl": (
                portfolio_value - start_amount
                if portfolio_value is not None else None
            ),
            "marked_return_bps": (
                (portfolio_value / start_amount - 1) * 10_000
                if portfolio_value is not None else None
            ),
            "fully_cash": not residuals
        }

        return pd.DataFrame(records), summary

    def _mark_inventory(self, residuals, timestamp):

        marks = {
            node: None for node in residuals
        }

        if not residuals or timestamp >= self.end_exclusive:
            return marks

        snapshot = self.market.snapshot(timestamp)

        for node, amount in residuals.items():

            edge = self.edges.get(
                (node, self.start_node)
            )

            if edge is None:
                continue

            symbol, side = edge

            if symbol not in snapshot.index:
                continue

            quote = snapshot.loc[symbol]

            if side == "SELL":

                marks[node] = amount * Decimal(
                    str(quote["bid_price"])
                )

            else:

                marks[node] = amount / Decimal(
                    str(quote["ask_price"])
                )

        return marks