import pandas as pd

from .constrained_execution_simulator import (
    ConstrainedExecutionSimulator
)
from .inventory_resolution import InventoryResolution


class ConstrainedLatencyStudy:

    def __init__(
        self,
        market,
        instruments,
        cycle,
        timestamp,
        start_node,
        order_executor,
        decision_latency,
        leg_latencies,
        end_exclusive,
        position_sizes
    ):

        self.leg_latencies = leg_latencies
        self.position_sizes = position_sizes

        self.simulator_params = {
            "market": market,
            "instruments": instruments,
            "cycle": cycle,
            "timestamp": timestamp,
            "start_node": start_node,
            "order_executor": order_executor,
            "decision_latency": decision_latency,
            "end_exclusive": end_exclusive
        }

    def run(self):

        records = []

        for policy, start_amount in self.position_sizes.items():

            for latency in self.leg_latencies:

                simulator = ConstrainedExecutionSimulator(
                    **self.simulator_params,
                    start_amount=start_amount,
                    leg_latency=latency
                )

                legs, execution = simulator.run()

                resolver = InventoryResolution(
                    market=simulator.market,
                    edges=simulator.edges,
                    start_node=simulator.start_node,
                    order_executor=simulator.order_executor,
                    leg_latency=latency,
                    end_exclusive=simulator.end_exclusive
                )

                _, resolution = resolver.run(
                    balances=simulator.ledger.balances,
                    timestamp=legs["timestamp"].iloc[-1],
                    start_amount=start_amount
                )

                residual = resolution[
                    "marked_inventory_value"
                ]

                records.append({
                    "policy": policy,
                    "leg_latency": latency,
                    "start_amount": execution["start_amount"],
                    "completed": execution["completed"],
                    "filled_legs": execution["filled_legs"],
                    "status": execution["status"],
                    "ending_cash": resolution["ending_cash"],
                    "cash_change": resolution["cash_change"],
                    "marked_pnl": resolution["marked_pnl"],
                    "marked_return_bps": resolution["marked_return_bps"],
                    "residual_value": residual,
                    "residual_value_pct": (
                        residual / execution["start_amount"] * 100
                        if residual is not None
                        else None
                    ),
                    "fully_cash": resolution["fully_cash"]
                })

        return pd.DataFrame(records)