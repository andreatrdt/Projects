from decimal import Decimal
import pandas as pd

from .constrained_execution_simulator import (
    ConstrainedExecutionSimulator
)
from .inventory_resolution import InventoryResolution


class PositionSizingStudy:

    def __init__(
        self,
        market,
        instruments,
        cycle,
        timestamp,
        start_node,
        max_start_amount,
        order_executor,
        end_exclusive,
        fractions
    ):

        self.max_start_amount = Decimal(
            str(max_start_amount)
        )

        self.fractions = [
            Decimal(str(fraction))
            for fraction in fractions
        ]

        if self.max_start_amount <= 0:
            raise ValueError("Invalid maximum size")

        if any(not 0 < f <= 1 for f in self.fractions):
            raise ValueError("Invalid size fraction")

        self.zero_latency = pd.Timedelta(0)

        self.simulator_params = {
            "market": market,
            "instruments": instruments,
            "cycle": cycle,
            "timestamp": timestamp,
            "start_node": start_node,
            "order_executor": order_executor,
            "decision_latency": self.zero_latency,
            "leg_latency": self.zero_latency,
            "end_exclusive": end_exclusive
        }

    def run(self):

        records = []

        for fraction in self.fractions:

            start_amount = (
                self.max_start_amount * fraction
            )

            simulator = ConstrainedExecutionSimulator(
                **self.simulator_params,
                start_amount=start_amount
            )

            legs, execution = simulator.run()

            resolver = InventoryResolution(
                market=simulator.market,
                edges=simulator.edges,
                start_node=simulator.start_node,
                order_executor=simulator.order_executor,
                leg_latency=self.zero_latency,
                end_exclusive=simulator.end_exclusive
            )

            _, resolution = resolver.run(
                balances=simulator.ledger.balances,
                timestamp=legs["timestamp"].iloc[-1],
                start_amount=start_amount
            )

            residual_value = resolution[
                "marked_inventory_value"
            ]

            records.append({
                "fraction": fraction,
                "start_amount": start_amount,
                "completed": execution["completed"],
                "filled_legs": execution["filled_legs"],
                "status": execution["status"],
                "ending_cash": resolution["ending_cash"],
                "cash_change": resolution["cash_change"],
                "marked_pnl": resolution["marked_pnl"],
                "marked_return_bps": resolution["marked_return_bps"],
                "residual_value": residual_value,
                "residual_value_pct": (
                    residual_value / start_amount * 100
                    if residual_value is not None
                    else None
                ),
                "fully_cash": resolution["fully_cash"]
            })

        return pd.DataFrame(records).sort_values(
            "start_amount", ignore_index=True
        )