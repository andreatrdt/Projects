from decimal import Decimal
from collections import defaultdict


class InventoryLedger:

    def __init__(self, initial_balances):

        self._balances = defaultdict(Decimal)
        self._fees = defaultdict(Decimal)
        self._transactions = []

        for node, amount in initial_balances.items():

            amount = self._decimal(amount)

            if amount < 0:
                raise ValueError("Negative initial balance")

            self._balances[node] = amount

    @staticmethod
    def _decimal(value):

        amount = Decimal(str(value))

        if not amount.is_finite():
            raise ValueError("Non-finite amount")

        return amount

    @property
    def balances(self):

        return dict(self._balances)

    @property
    def fees(self):

        return dict(self._fees)

    @property
    def transactions(self):

        return [
            transaction.copy()
            for transaction in self._transactions
        ]

    def balance(self, node):

        return self._balances.get(node, Decimal(0))

    def apply_order(
        self,
        source,
        destination,
        order,
        timestamp=None
    ):

        if order["status"] != "filled":
            return False

        if source == destination:
            raise ValueError("Source equals destination")

        spent = self._decimal(order["spent"])
        received = self._decimal(order["received"])
        fee = self._decimal(order["fee"])
        residual = self._decimal(order["residual"])
        input_amount = self._decimal(order["input_amount"])

        if spent <= 0 or received <= 0:
            raise ValueError("Invalid filled quantities")

        if fee < 0 or residual < 0:
            raise ValueError("Invalid fee or residual")

        if spent + residual != input_amount:
            raise ValueError("Inconsistent order accounting")

        if input_amount > self.balance(source):
            raise ValueError("Insufficient inventory")

        self._balances[source] -= spent
        self._balances[destination] += received

        self._fees[destination] += fee

        self._transactions.append({
            "timestamp": timestamp,
            "symbol": order["symbol"],
            "side": order["side"],
            "source": source,
            "destination": destination,
            "spent": spent,
            "received": received,
            "fee": fee,
            "source_balance": self.balance(source),
            "destination_balance": self.balance(destination)
        })

        return True