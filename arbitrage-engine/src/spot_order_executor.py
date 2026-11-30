from decimal import Decimal, ROUND_DOWN
from math import lcm


class SpotOrderExecutor:

    def __init__(
        self,
        order_rules,
        fee_rate,
        liquidity_fraction
    ):
        self.order_rules = order_rules
        self.fee_rate = Decimal(str(fee_rate))
        self.liquidity_fraction = Decimal(
            str(liquidity_fraction)
        )

        if not 0 <= self.fee_rate < 1:
            raise ValueError("Invalid fee rate")

        if not 0 < self.liquidity_fraction <= 1:
            raise ValueError("Invalid liquidity fraction")

    @staticmethod
    def _quantity_step(filters):

        steps = [
            Decimal(f["stepSize"])
            for f in filters
            if Decimal(f["stepSize"]) > 0
        ]

        if not steps:
            return Decimal(0)

        scale = 10 ** max(
            0, max(-s.as_tuple().exponent for s in steps)
        )

        return Decimal(
            lcm(*(int(s * scale) for s in steps))
        ) / scale

    def execute(
        self,
        symbol,
        side,
        input_amount,
        price,
        available_base_qty,
        reference_price=None
    ):

        side = side.upper()

        if side not in ("BUY", "SELL"):
            raise ValueError("Invalid order side")

        amount = Decimal(str(input_amount))
        price = Decimal(str(price))
        liquidity = Decimal(str(available_base_qty))

        reference = (
            Decimal(str(reference_price))
            if reference_price is not None
            else price
        )

        if (
            amount <= 0
            or price <= 0
            or liquidity < 0
            or reference <= 0
        ):
            raise ValueError("Invalid order inputs")

        result = {
            "symbol": symbol,
            "side": side,
            "input_amount": amount,
            "base_qty": Decimal(0),
            "notional": Decimal(0),
            "spent": Decimal(0),
            "received": Decimal(0),
            "fee": Decimal(0),
            "residual": amount,
            "notional_price_source": (
                "reference_price"
                if reference_price is not None
                else "bbo_proxy"
            )
        }

        if symbol not in self.order_rules:
            return {**result, "status": "missing_rules"}

        info = self.order_rules[symbol]

        if (
            info["status"] != "TRADING"
            or "MARKET" not in info["orderTypes"]
            or not info.get("isSpotTradingAllowed", True)
        ):
            return {**result, "status": "not_tradable"}

        filters = info["filters"]

        quantity_filters = [
            filters[name]
            for name in ("LOT_SIZE", "MARKET_LOT_SIZE")
            if name in filters
        ]

        if "LOT_SIZE" not in filters:
            return {**result, "status": "missing_quantity_rules"}

        target_qty = (
            amount / price
            if side == "BUY"
            else amount
        )

        step = self._quantity_step(quantity_filters)

        quantity = (
            (target_qty / step).to_integral_value(
                rounding=ROUND_DOWN
            ) * step
            if step > 0
            else target_qty
        )

        result["base_qty"] = quantity
        result["notional"] = quantity * price

        if quantity <= 0:
            return {**result, "status": "zero_quantity"}

        for f in quantity_filters:

            minimum = Decimal(f["minQty"])
            maximum = Decimal(f["maxQty"])

            if quantity < minimum:
                return {**result, "status": "below_min_qty"}

            if maximum > 0 and quantity > maximum:
                return {**result, "status": "above_max_qty"}

        filter_notional = quantity * reference

        minimum = filters.get("MIN_NOTIONAL", {})

        if minimum.get("applyToMarket", False):

            if filter_notional < Decimal(
                minimum["minNotional"]
            ):
                return {**result, "status": "below_min_notional"}

        notional = filters.get("NOTIONAL", {})

        if notional.get("applyMinToMarket", False):

            if filter_notional < Decimal(
                notional["minNotional"]
            ):
                return {**result, "status": "below_min_notional"}

        if notional.get("applyMaxToMarket", False):

            if filter_notional > Decimal(
                notional["maxNotional"]
            ):
                return {**result, "status": "above_max_notional"}

        if quantity > liquidity * self.liquidity_fraction:
            return {**result, "status": "insufficient_liquidity"}

        spent = (
            quantity * price
            if side == "BUY"
            else quantity
        )

        gross_received = (
            quantity
            if side == "BUY"
            else quantity * price
        )

        fee = gross_received * self.fee_rate

        return {
            **result,
            "spent": spent,
            "received": gross_received - fee,
            "fee": fee,
            "residual": amount - spent,
            "status": "filled"
        }