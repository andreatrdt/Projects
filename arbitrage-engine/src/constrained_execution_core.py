"""Causal top-of-book execution shared by independent and portfolio studies.

The historical quote stream is exogenous. Own fills reduce the available
quantity on that side. A changed observed side price/quantity refreshes
the budget; unchanged observations do not replenish it.
No inferred deeper liquidity or exchange-side acknowledgements.
"""
from collections import defaultdict
from functools import lru_cache

from decimal import Decimal
import pandas as pd

from .inventory_ledger import InventoryLedger


ZERO = Decimal("0")
HUNDRED = Decimal("100")
BPS = Decimal("10000")


def D(value):
    """Keep order and accounting arithmetic in Decimal."""
    return value if isinstance(value, Decimal) else Decimal(str(value))


def utc(value):
    return pd.to_datetime(value, utc=True)


def duration(value):
    result = pd.Timedelta(value)
    if pd.isna(result) or result < pd.Timedelta(0):
        raise ValueError("Latency must be non-negative.")
    return result


class MarketAccess:
    """Small causal snapshot cache; no future snapshots in planning."""

    def __init__(self, market, instruments, cache_size=512):
        self.market = market
        self.edges = {}
        for symbol, (exchange, base, quote) in instruments.items():
            for source, dest, side in (
                ((exchange, base), (exchange, quote), "SELL"),
                ((exchange, quote), (exchange, base), "BUY"),
            ):
                if (source, dest) in self.edges:
                    raise ValueError("Parallel instruments require explicit edge identities.")
                self.edges[source, dest] = symbol, side
        self.snapshot = lru_cache(maxsize=cache_size)(self._snapshot)

    def _snapshot(self, timestamp):
        timestamp = utc(timestamp)
        result = self.market.snapshot(timestamp)
        if not result.index.is_unique:
            raise ValueError("Snapshot must contain one quote per symbol.")
        return result.to_dict(orient="index")

    def quote(self, timestamp, source, destination):
        edge = self.edges.get((source, destination))
        if edge is None:
            return None
        symbol, side = edge
        row = self.snapshot(utc(timestamp)).get(symbol)
        if row is None:
            return None
        quote_time = utc(row["quote_time"])
        if pd.isna(quote_time) or quote_time > utc(timestamp):
            raise ValueError("Non-causal quote returned by MarketState.")
        prefix = "ask" if side == "BUY" else "bid"
        price = D(row[f"{prefix}_price"])
        quantity = D(row[f"{prefix}_amount"])
        if not price.is_finite() or not quantity.is_finite() or price <= ZERO or quantity <= ZERO:
            return None
        return symbol, side, quote_time, price, quantity

    def mark(self, balances, start_node, timestamp):
        """Gross direct bid/inverse-ask mark, not a liquidation guarantee."""
        cash = D(balances.get(start_node, ZERO))
        marks, missing = {}, []
        for node, value in balances.items():
            amount = D(value)
            if node == start_node or amount == ZERO:
                continue
            if amount < ZERO:
                raise ValueError("Negative inventory.")
            quote = self.quote(timestamp, node, start_node)
            if quote is None:
                missing.append(node)
                continue
            _, side, _, price, _ = quote
            marks[node] = amount * price if side == "SELL" else amount / price
        residual = None if missing else sum(marks.values(), ZERO)
        return {
            "cash": cash,
            "residual_value": residual,
            "equity": None if residual is None else cash + residual,
            "missing_marks": tuple(missing),
            "marks": marks,
        }


class QuoteLiquidity:
    """Shadow capacity per side; unchanged price/size does not replenish it."""

    def __init__(self, access, liquidity_fraction, consumed=None):
        self.access = access
        self.fraction = D(liquidity_fraction)
        if not ZERO < self.fraction <= 1:
            raise ValueError("liquidity_fraction must be in (0, 1].")
        self.consumed = dict(consumed or {})

    def fork(self):
        # Planning never mutates the real simulated book.
        return QuoteLiquidity(self.access, self.fraction, self.consumed)

    def available(self, quote):
        symbol, side, quote_time, _, raw = quote
        key = (symbol, side)
        price = quote[3]
        previous = self.consumed.get(key)
        used = ZERO
        if previous is not None:
            old_time, old_price, old_raw, old_used = previous
            if quote_time < old_time:
                raise AssertionError("Non-chronological quote budget access.")
            if (price, raw) == (old_price, old_raw):
                used = old_used
        self.consumed[key] = (quote_time, price, raw, used)
        return max(ZERO, raw * self.fraction - used)

    def consume(self, quote, quantity):
        quantity = D(quantity)
        if quantity <= ZERO or quantity > self.available(quote):
            raise AssertionError("Fill exceeds remaining modelled quote capacity.")
        key = quote[:2]
        stamp, price, raw, used = self.consumed[key]
        self.consumed[key] = (stamp, price, raw, used + quantity)

    def capacity(self, timestamp, resource):
        symbol, side = resource
        row = self.access.snapshot(utc(timestamp)).get(symbol)
        if row is None:
            return ZERO
        prefix = "ask" if side == "BUY" else "bid"
        quantity = D(row[f"{prefix}_amount"])
        quote = (symbol, side, utc(row["quote_time"]),
                 D(row[f"{prefix}_price"]), quantity)
        return self.available(quote)


class RouteExecution:
    """An isolated reserved route wallet, advanced one order event at a time."""

    def __init__(self, access, book, order_executor, cycle, timestamp,
                 start_node, start_amount, decision_latency, leg_latency,
                 end_exclusive, route_id=None):
        self.access = access
        self.book = book
        self.order_executor = order_executor
        self.start_node = start_node
        self.initial = D(start_amount)
        if not self.initial.is_finite() or self.initial <= ZERO:
            raise ValueError("start_amount must be positive and finite.")
        self.signal_time = utc(timestamp)
        self.end = utc(end_exclusive)
        self.leg_latency = duration(leg_latency)
        self.route_id = route_id
        nodes = tuple(cycle)
        if len(nodes) < 3 or nodes[0] != nodes[-1]:
            raise ValueError("Expected a closed cycle.")
        body = nodes[:-1]
        if len(set(body)) != len(body) or start_node not in body:
            raise ValueError("Cycle must be simple and contain start_node.")
        i = body.index(start_node)
        body = body[i:] + body[:i]
        self.cycle = body + (start_node,)
        self.edges = list(zip(self.cycle[:-1], self.cycle[1:]))
        self.ledger = InventoryLedger(initial_balances={start_node: self.initial})
        self.orders = []
        self.usage = defaultdict(lambda: ZERO)
        self.filled_legs = 0
        self.completed = False
        self.status = "pending"
        self.phase = "cycle"
        self.next_time = self.signal_time + duration(decision_latency) + self.leg_latency
        self.finish_time = None
        self._liquidation = []

    @property
    def balances(self):
        return {node: D(amount) for node, amount in self.ledger.balances.items()
                if D(amount) != ZERO}

    @property
    def done(self):
        return self.next_time is None

    def _close(self, timestamp):
        self.finish_time = utc(timestamp)
        self.next_time = None

    def cancel_at_end(self, timestamp):
        if not self.completed:
            self.status = "end_of_replay"
        self._close(timestamp)

    def _order(self, source, destination, timestamp, phase):
        amount = D(self.ledger.balance(source))
        quote = self.access.quote(timestamp, source, destination)
        record = {"route_id": self.route_id, "timestamp": timestamp,
                  "phase": phase, "source": source, "destination": destination,
                  "input_amount": amount, "symbol": None, "side": None,
                  "spent": ZERO, "received": ZERO, "fee": ZERO,
                  "base_qty": ZERO, "quote_time": None,
                  "available_base_before": None, "available_base_after": None}
        if amount <= ZERO:
            result = {"status": "zero_balance"}
        elif quote is None:
            result = {"status": "missing_quote"}
        else:
            symbol, side, quote_time, price, _ = quote
            available = self.book.available(quote)
            record.update(symbol=symbol, side=side, quote_time=quote_time,
                          available_base_before=available, available_base_after=available,
                          price=price)
            if available <= ZERO:
                result = {"status": "insufficient_liquidity"}
            else:
                # SpotOrderExecutor itself applies liquidity_fraction. Pass
                # equivalent raw quantity to avoid applying the haircut twice.
                result = self.order_executor.execute(
                    symbol=symbol, side=side, input_amount=amount, price=price,
                    available_base_qty=available / self.book.fraction,
                )
                if result["status"] == "filled":
                    quantity = D(result["base_qty"])
                    if quantity <= ZERO or quantity > available:
                        raise AssertionError("Executor overfilled the shadow book.")
                    spent, received = D(result["spent"]), D(result["received"])
                    if spent <= ZERO or received <= ZERO or spent > amount:
                        raise AssertionError("Invalid filled order amounts.")
                    if spent + D(result["residual"]) != amount:
                        raise AssertionError("Order input does not reconcile.")
                    if not self.ledger.apply_order(source=source, destination=destination,
                                                   order=result, timestamp=timestamp):
                        raise AssertionError("Ledger rejected a filled order.")
                    self.book.consume(quote, quantity)
                    self.usage[symbol, side] += quantity
                    record.update(spent=spent, received=received, fee=D(result["fee"]),
                                  base_qty=quantity,
                                  available_base_after=self.book.available(quote))
        record["status"] = result["status"]
        self.orders.append(record)
        return record["status"]

    def _begin_liquidation(self, timestamp):
        self.phase = "liquidation"
        # Each route's residuals are offered once, using the same trade filters.
        self._liquidation = sorted(node for node, value in self.balances.items()
                                   if node != self.start_node and value > ZERO)
        if self._liquidation:
            self.next_time = timestamp + self.leg_latency
        else:
            self._close(timestamp)

    def step(self):
        if self.done:
            raise RuntimeError("Route already finished.")
        timestamp = self.next_time
        if timestamp >= self.end:
            self.cancel_at_end(self.end - pd.Timedelta(1, unit="ns"))
            return
        if self.phase == "cycle":
            source, destination = self.edges[self.filled_legs]
            status = self._order(source, destination, timestamp, "cycle")
            if status != "filled":
                self.status = status
                self._begin_liquidation(timestamp)
                return
            self.filled_legs += 1
            if self.filled_legs == len(self.edges):
                self.completed = True
                self.status = "completed"
                self._begin_liquidation(timestamp)
            else:
                self.next_time = timestamp + self.leg_latency
        else:
            node = self._liquidation.pop(0)
            self._order(node, self.start_node, timestamp, "liquidation")
            if self._liquidation:
                self.next_time = timestamp + self.leg_latency
            else:
                self._close(timestamp)

    def run(self):
        while not self.done:
            self.step()
        return self.summary()

    def summary(self):
        if not self.done:
            raise RuntimeError("Finish the route before summarising.")
        balances = self.balances
        marks = self.access.mark(balances, self.start_node, self.finish_time)
        cash = marks["cash"]
        residual = marks["residual_value"]
        pnl = None if marks["equity"] is None else marks["equity"] - self.initial
        return {
            "signal_time": self.signal_time, "finish_time": self.finish_time,
            "cycle": self.cycle, "start_amount": self.initial,
            "status": self.status, "completed": self.completed,
            "filled_legs": self.filled_legs, "ending_cash": cash,
            "cash_change": cash - self.initial,
            "marked_pnl": pnl,
            "marked_return_bps": None if pnl is None else pnl / self.initial * BPS,
            "residual_value": residual,
            "residual_value_pct": None if residual is None else residual / self.initial * HUNDRED,
            "fully_cash": all(node == self.start_node for node in balances),
            "missing_marks": marks["missing_marks"],
            "residual_inventory": {node: value for node, value in balances.items()
                                   if node != self.start_node},
        }


def first_episode_candidates(opportunities, episodes):
    """All routes at the first funded timestamp of each BF market episode.

    Equivalent to a causal one-decision-per-episode rule, using the saved
    episode boundaries for efficient indexing. No future return is queried.
    """
    if opportunities.empty or episodes.empty:
        return opportunities.iloc[:0].assign(episode_id=pd.Series(dtype=object))
    opportunities = opportunities.sort_index(kind="stable")
    valid = opportunities["size_limit"].gt(0) & opportunities["return_bps"].gt(0)
    opportunities = opportunities.loc[valid]
    if opportunities.empty:
        return opportunities.assign(episode_id=pd.Series(dtype=object))
    frames = []
    for episode_id, episode in episodes.sort_values("start").iterrows():
        i = opportunities.index.searchsorted(episode["start"], side="left")
        if i >= len(opportunities):
            break
        timestamp = opportunities.index[i]
        if timestamp >= episode["end"]:
            continue
        j = opportunities.index.searchsorted(timestamp, side="right")
        group = opportunities.iloc[i:j].copy()
        group["episode_id"] = episode_id
        frames.append(group)
    return pd.concat(frames) if frames else opportunities.iloc[:0].assign(episode_id=pd.Series(dtype=object))
