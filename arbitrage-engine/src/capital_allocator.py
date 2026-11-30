"""Discrete route-size optimisation using causal, constrained trial fills."""
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .constrained_execution_core import D, ZERO, RouteExecution


@dataclass
class AllocationCandidate:
    cycle: tuple
    route: str
    amount: Decimal
    profit: Decimal
    residual: Decimal
    score: Decimal
    usage: dict
    signal_return_bps: float


class CapitalAllocator:
    """Multiple-choice binary optimisation with shared quote budgets.

    One size per directed cycle, limited by available funding and buy/sell
    top-of-book capacity (including proposed liquidation orders). The
    objective is marked profit less a configurable residual-value haircut.
    Exact on the finite candidate grid when the solver reports optimality;
    not a continuous global optimum or a forecast of realised profit.
    """

    def __init__(self, access, order_executor, start_node, end_exclusive,
                 fractions, max_residual_pct, residual_haircut=0,
                 solver_time_limit=2.0):
        self.access = access
        self.order_executor = order_executor
        self.start_node = start_node
        self.end_exclusive = end_exclusive
        self.fractions = tuple(sorted(set(D(x) for x in fractions)))
        if not self.fractions or not all(ZERO < x <= 1 for x in self.fractions):
            raise ValueError("Position fractions must be in (0, 1].")
        self.max_residual_pct = D(max_residual_pct)
        self.residual_haircut = D(residual_haircut)
        self.solver_time_limit = float(solver_time_limit)
        if not ZERO <= self.max_residual_pct <= 100:
            raise ValueError("max_residual_pct must be in [0, 100].")
        if not ZERO <= self.residual_haircut <= 1 or self.solver_time_limit <= 0:
            raise ValueError("Invalid haircut or solver time limit.")

    def candidates(self, rows, timestamp, book, cash):
        """Plan only with quotes observable at timestamp; never consume real book."""
        cash = D(cash)
        if cash <= ZERO:
            return []
        candidates = []
        seen = set()
        for _, row in rows.iterrows():
            cycle = tuple(row["cycle"])
            if cycle in seen:
                continue
            seen.add(cycle)
            cap = D(row["market_size_limit"] if "market_size_limit" in row
                    else row["size_limit"])
            if not cap.is_finite() or cap <= ZERO:
                continue
            cap = min(cap, cash)
            for fraction in self.fractions:
                amount = cap * fraction
                route = RouteExecution(
                    access=self.access, book=book.fork(), order_executor=self.order_executor,
                    cycle=cycle, timestamp=timestamp, start_node=self.start_node,
                    start_amount=amount, decision_latency="0ms", leg_latency="0ms",
                    end_exclusive=self.end_exclusive,
                )
                result = route.run()
                profit = result["marked_pnl"]
                residual = result["residual_value"]
                if not result["completed"] or profit is None or residual is None:
                    continue
                if result["residual_value_pct"] > self.max_residual_pct:
                    continue
                score = profit - self.residual_haircut * residual
                if score <= ZERO:
                    continue
                candidates.append(AllocationCandidate(
                    cycle=route.cycle, route=str(row["route"]), amount=amount,
                    profit=profit, residual=residual, score=score,
                    usage=dict(route.usage),
                    signal_return_bps=float(row["return_bps"]),
                ))
        return candidates

    @staticmethod
    def _feasible(selected, cash, capacities):
        if len({c.cycle for c in selected}) != len(selected):
            return False
        if sum((c.amount for c in selected), ZERO) > cash:
            return False
        used = {}
        for c in selected:
            for resource, qty in c.usage.items():
                used[resource] = used.get(resource, ZERO) + qty
                if used[resource] > capacities.get(resource, ZERO):
                    return False
        return True

    def allocate(self, candidates, timestamp, book, cash, max_routes=None):
        """Return selected candidates and solver status; verify in Decimal."""
        cash = D(cash)
        if max_routes is not None and max_routes < 1:
            raise ValueError("max_routes must be positive.")
        if not candidates or cash <= ZERO:
            return [], "no_admissible_size"

        resources = sorted({key for c in candidates for key in c.usage})
        capacities = {key: book.capacity(timestamp, key) for key in resources}
        candidates = [c for c in candidates if self._feasible([c], cash, capacities)]
        if not candidates:
            return [], "no_feasible_size"
        candidates.sort(key=lambda c: (-c.score, c.amount, c.cycle))
        if max_routes == 1:
            return [candidates[0]], "exact_single"

        # Deterministic feasible fallback, also available if HiGHS hits its limit.
        greedy = []
        for c in candidates:
            if max_routes is not None and len(greedy) >= max_routes:
                break
            if self._feasible(greedy + [c], cash, capacities):
                greedy.append(c)

        # Normalise each resource by capacity to avoid incomparable units.
        n = len(candidates)
        cycles = sorted({c.cycle for c in candidates})
        matrix = [[float(c.amount / cash) for c in candidates]]
        bounds = [1.0]
        for key in resources:
            cap = capacities[key]
            if cap > ZERO:
                matrix.append([float(c.usage.get(key, ZERO) / cap) for c in candidates])
                bounds.append(1.0)
        for cycle in cycles:
            matrix.append([float(c.cycle == cycle) for c in candidates])
            bounds.append(1.0)
        if max_routes is not None:
            matrix.append([1.0] * n)
            bounds.append(float(max_routes))
        score_scale = max(c.score for c in candidates)
        result = milp(
            c=-np.array([float(c.score / score_scale) for c in candidates]),
            integrality=np.ones(n, dtype=int),
            bounds=Bounds(np.zeros(n), np.ones(n)),
            constraints=LinearConstraint(np.array(matrix), -np.inf, np.array(bounds)),
            options={"time_limit": self.solver_time_limit, "mip_rel_gap": 0.0},
        )
        if result.x is not None:
            selected = [c for c, x in zip(candidates, result.x) if x > 0.5]
            feasible = self._feasible(selected, cash, capacities)
            feasible = feasible and (max_routes is None or len(selected) <= max_routes)
            if feasible and sum((c.score for c in selected), ZERO) >= sum(
                    (c.score for c in greedy), ZERO):
                return selected, "optimal_grid" if result.status == 0 else "feasible_incumbent"
        return greedy, "greedy_fallback"
