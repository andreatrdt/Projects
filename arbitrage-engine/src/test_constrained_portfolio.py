"""Synthetic regressions; run from repo root: python -m unittest discover -s tests."""
from decimal import Decimal
import unittest

import pandas as pd

from src.constrained_execution_core import D, ZERO, MarketAccess, QuoteLiquidity, RouteExecution
from src.capital_allocator import AllocationCandidate, CapitalAllocator
from src.constrained_execution_study import ConstrainedExecutionStudy
from src.portfolio_backtest import PortfolioBacktest


T = pd.Timestamp("2026-01-01", tz="UTC")
END = T + pd.Timedelta("10s")
U, A, B, C = [( "test", asset) for asset in ("USD", "A", "B", "C")]
INSTRUMENTS = {
    "AUSD": ("test", "A", "USD"),
    "BUSD": ("test", "B", "USD"),
    "CUSD": ("test", "C", "USD"),
    "BA": ("test", "B", "A"),
    "CA": ("test", "C", "A"),
}
CYCLE1 = (U, A, B, U)
CYCLE2 = (U, A, C, U)


class FakeMarket:
    def __init__(self, missing_after=None, changed_after=None):
        self.missing_after = missing_after
        self.changed_after = changed_after
        self.calls = []

    def snapshot(self, timestamp):
        self.calls.append(timestamp)
        rows = []
        # Buy A at 1 USD then B or C at 1 A, sell for 1.1 USD.
        prices = {"AUSD": (1, 1), "BUSD": (1.1, 1.1), "CUSD": (1.1, 1.1),
                  "BA": (1, 1), "CA": (1, 1)}
        for symbol, (bid, ask) in prices.items():
            if self.missing_after is not None and timestamp >= self.missing_after and symbol == "BUSD":
                continue
            qty = 10 if symbol == "AUSD" else 100
            if self.changed_after is not None and timestamp >= self.changed_after and symbol == "AUSD":
                qty = 15
            rows.append({"symbol": symbol, "quote_time": timestamp,
                         "bid_price": bid, "ask_price": ask,
                         "bid_amount": qty, "ask_amount": qty})
        return pd.DataFrame(rows).set_index("symbol")


class FakeExecutor:
    """Test double for the SpotOrderExecutor contract, integer lots."""
    def __init__(self, fraction=1, min_notional=0):
        self.fraction = D(fraction)
        self.min_notional = D(min_notional)

    def execute(self, symbol, side, input_amount, price, available_base_qty):
        amount, price = D(input_amount), D(price)
        quantity = (amount / price if side == "BUY" else amount).quantize(
            D("1"), rounding="ROUND_DOWN")
        notional = quantity * price
        status = "filled"
        if quantity <= 0:
            status = "zero_quantity"
        elif notional < self.min_notional:
            status = "below_min_notional"
        elif quantity > D(available_base_qty) * self.fraction:
            status = "insufficient_liquidity"
        spent = (notional if side == "BUY" else quantity) if status == "filled" else ZERO
        received = (quantity if side == "BUY" else notional) if status == "filled" else ZERO
        return dict(symbol=symbol, side=side, status=status, input_amount=amount,
                    base_qty=quantity, notional=notional, spent=spent,
                    received=received, fee=ZERO, residual=amount - spent,
                    notional_price_source="test")


def data(times=(T,), size=10):
    rows = []
    eps = []
    for i, t in enumerate(times):
        for rank, cycle in enumerate((CYCLE1, CYCLE2), start=1):
            rows.append(dict(timestamp=t, cycle=cycle, route=str(cycle), rank=rank,
                             market_size_limit=size, size_limit=size, return_bps=1000))
        eps.append(dict(episode_id=i, start=t, end=t + pd.Timedelta("1us")))
    return (pd.DataFrame(rows).set_index("timestamp"),
            pd.DataFrame(eps).set_index("episode_id"))


class TestConstrainedPortfolio(unittest.TestCase):
    def setUp(self):
        self.market = FakeMarket()
        self.access = MarketAccess(self.market, INSTRUMENTS)
        self.executor = FakeExecutor()

    def route(self, book, amount=5, cycle=CYCLE1, latency="0ms", end=END):
        return RouteExecution(self.access, book, self.executor, cycle, T,
                              U, amount, "0ms", latency, end)

    def test_fill_conservation_and_shared_depth(self):
        book = QuoteLiquidity(self.access, 1)
        first = self.route(book, 7).run()
        self.assertEqual(first["ending_cash"], D("7.7"))
        self.assertEqual(first["marked_pnl"], D("0.7"))
        second = self.route(book, 5, CYCLE2).run()
        self.assertEqual(second["status"], "insufficient_liquidity")
        self.assertEqual(second["ending_cash"], D(5))
        self.assertFalse(second["completed"])
        self.assertEqual(second["marked_pnl"], ZERO)

    def test_unchanged_quotes_do_not_replenish(self):
        market = FakeMarket(changed_after=T + pd.Timedelta("2ms"))
        access = MarketAccess(market, INSTRUMENTS)
        book = QuoteLiquidity(access, 1)
        q = access.quote(T, U, A)
        book.consume(q, D(8))
        self.assertEqual(book.available(access.quote(T + pd.Timedelta("1ms"), U, A)), D(2))
        self.assertEqual(book.available(access.quote(T + pd.Timedelta("2ms"), U, A)), D(15))

    def test_fraction_applied_once(self):
        book = QuoteLiquidity(self.access, "0.5")
        job = RouteExecution(self.access, book, FakeExecutor("0.5"), CYCLE1,
                             T, U, 5, "0ms", "0ms", END)
        self.assertTrue(job.run()["completed"])
        self.assertEqual(book.capacity(T, ("AUSD", "BUY")), ZERO)

    def test_allocator_global_grid_optimum(self):
        allocator = CapitalAllocator(self.access, self.executor, U, END, [.5, 1], 100)
        book = QuoteLiquidity(self.access, 1)
        base = ("AUSD", "BUY")
        # Greedy picks 6-unit 3-profit alternative; optimum picks 5+5, profit 4.
        candidates = [
            AllocationCandidate(CYCLE1, "a6", D(6), D(3), ZERO, D(3), {base: D(6)}, 1),
            AllocationCandidate(CYCLE1, "a5", D(5), D(2), ZERO, D(2), {base: D(5)}, 1),
            AllocationCandidate(CYCLE2, "b5", D(5), D(2), ZERO, D(2), {base: D(5)}, 1),
        ]
        selected, status = allocator.allocate(candidates, T, book, D(10))
        self.assertEqual(sum(c.score for c in selected), D(4))
        self.assertEqual(status, "optimal_grid")
        self.assertEqual(len(selected), 2)
        self.assertEqual(book.capacity(T, base), D(10))

    def test_no_future_planning_and_no_mutation(self):
        allocator = CapitalAllocator(self.access, self.executor, U, END, [.5, 1], 100)
        book = QuoteLiquidity(self.access, 1)
        opportunities, _ = data()
        candidates = allocator.candidates(opportunities, T, book, 10)
        self.assertTrue(candidates)
        self.assertTrue(all(t <= T for t in self.market.calls))
        self.assertEqual(book.capacity(T, ("AUSD", "BUY")), D(10))

    def test_multi_episode_no_trade_reporting(self):
        opportunities, episodes = data()
        study = ConstrainedExecutionStudy(
            self.market, INSTRUMENTS, opportunities, episodes, U, 10,
            FakeExecutor(min_notional=8), 1, .1, [.5, 1], 100, 0,
            "0ms", ["0ms", "1ms"], END, progress_every=0,
        )
        result = study.run()
        self.assertEqual(len(result), 4)
        self.assertTrue(result.loc[result.policy.eq("Fixed fraction"), "filled_legs"].eq(0).all())
        summary = study.summarize()
        self.assertEqual(summary.loc[("Fixed fraction", "0ms"), "no_fill"], 1)
        self.assertEqual(summary.loc[("Optimised", "0ms"), "completed"], 1)

    def test_portfolio_overlap_and_terminal_cash(self):
        opportunities, episodes = data((T, T + pd.Timedelta("1ms")), size=10)
        result = PortfolioBacktest(
            self.market, INSTRUMENTS, opportunities, episodes, U, 10,
            self.executor, 1, [.5, 1], 100, 0, "0ms", "2ms",
            T, END, progress_every=0,
        ).run()
        self.assertEqual(result.decisions.iloc[1]["available_cash"], ZERO)
        self.assertEqual(result.decisions.iloc[1]["selected_routes"], 0)
        self.assertTrue(result.equity_curve.index.is_monotonic_increasing)
        self.assertEqual(result.summary["ending_cash"], D(11))
        self.assertEqual(result.summary["terminal_equity"], D(11))
        self.assertEqual(result.summary["marked_pnl"], D(1))
        self.assertTrue(result.equity_curve["free_cash"].ge(0).all())
        self.assertEqual(result.equity_curve.iloc[-1]["active_routes"], 0)

    def test_replay_boundary_and_missing_mark(self):
        end = T + pd.Timedelta("5ms")
        market = FakeMarket(missing_after=T + pd.Timedelta("4ms"))
        access = MarketAccess(market, INSTRUMENTS)
        route = RouteExecution(access, QuoteLiquidity(access, 1), self.executor,
                               CYCLE1, T, U, 5, "0ms", "2ms", end)
        result = route.run()
        self.assertEqual(result["filled_legs"], 2)
        self.assertEqual(result["status"], "end_of_replay")
        self.assertIsNone(result["marked_pnl"])
        self.assertEqual(result["residual_inventory"][B], D(5))
        self.assertTrue(all(row["timestamp"] < end for row in route.orders))

    def test_concurrent_routes_share_a_quote_and_preserve_dust(self):
        # Restrict the alternative size grid to two equal fractional routes.
        # 5.5 USD buys 5 A and leaves 0.5 USD in each route wallet.
        market = FakeMarket(changed_after=T + pd.Timedelta("5ms"))
        opportunities, episodes = data((T, T + pd.Timedelta("6ms")), size=11)
        result = PortfolioBacktest(market, INSTRUMENTS, opportunities, episodes,
                                   U, 11, self.executor, 1, [.5], 100, 0,
                                   "0ms", "0ms", T, END, progress_every=0).run()
        self.assertEqual(result.decisions.iloc[0]["selected_routes"], 2)
        self.assertEqual(result.summary["completed_routes"], 4)
        self.assertEqual(result.summary["max_concurrent_routes"], 2)
        self.assertEqual(result.summary["ending_cash"], D(13))
        buys = result.orders.loc[result.orders["symbol"].eq("AUSD") &
                                 result.orders["side"].eq("BUY")]
        self.assertTrue(buys["available_base_after"].ge(0).all())

    def test_residual_inventory_persists_and_unknown_terminal_mark(self):
        # Fractional B inventory is created by a fee in the final incoming
        # conversion, then cannot be sold on the integer quantity grid.
        class FeeExecutor(FakeExecutor):
            def execute(self, *args, **kwargs):
                result = super().execute(*args, **kwargs)
                if result["symbol"] == "BA" and result["status"] == "filled":
                    result["fee"] = D("0.1")
                    result["received"] -= D("0.1")
                return result
        market = FakeMarket(missing_after=END - pd.Timedelta("1ms"),
                            changed_after=T + pd.Timedelta("3ms"))
        opportunities, episodes = data((T, T + pd.Timedelta("4ms")), size=10)
        opportunities = opportunities.loc[opportunities["rank"].eq(1)]
        result = PortfolioBacktest(market, INSTRUMENTS, opportunities, episodes,
                                   U, 20, FeeExecutor(), 1, [1], 100, 0,
                                   "0ms", "0ms", T, END, progress_every=0).run()
        self.assertEqual(result.summary["completed_routes"], 2)
        self.assertEqual(result.final_balances[B], D("1.8"))
        self.assertIsNone(result.summary["terminal_equity"])
        self.assertIn(B, result.summary["missing_terminal_marks"])
        self.assertFalse(result.summary["fully_cash"])

    def test_empty_opportunities(self):
        opportunities, episodes = data()
        result = PortfolioBacktest(self.market, INSTRUMENTS, opportunities.iloc[:0],
                                   episodes, U, 10, self.executor, 1, [.5], 2, 0,
                                   "0ms", "1ms", T, END, progress_every=0).run()
        self.assertEqual(result.summary["terminal_equity"], D(10))
        self.assertEqual(len(result.trades), 0)


if __name__ == "__main__":
    unittest.main()
