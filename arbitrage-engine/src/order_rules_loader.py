import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import requests


class BinanceOrderRulesLoader:

    def __init__(
        self,
        instruments,
        endpoint,
        cache_path,
        timeout=20
    ):
        self.instruments = instruments
        self.endpoint = endpoint
        self.cache_path = Path(cache_path)
        self.timeout = timeout

    def load(self):

        if self.cache_path.exists():

            payload = json.loads(
                self.cache_path.read_text(encoding="utf-8")
            )

        else:

            response = requests.get(
                self.endpoint,
                timeout=self.timeout
            )

            response.raise_for_status()

            data = response.json()

            payload = {
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "data": data
            }

            self.cache_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            self.cache_path.write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8"
            )

        self.retrieved_at = payload["retrieved_at"]

        symbols = {
            item["symbol"]: item
            for item in payload["data"]["symbols"]
        }

        self.rules = {}

        for symbol in self.instruments:

            if symbol not in symbols:
                continue

            info = symbols[symbol]

            self.rules[symbol] = {
                **info,
                "filters": {
                    f["filterType"]: f
                    for f in info["filters"]
                }
            }

        self.missing_symbols = sorted(
            set(self.instruments) - set(self.rules)
        )

        return self.rules

    def summary(self):

        rows = {}

        for symbol, info in self.rules.items():

            filters = info["filters"]

            lot = filters.get("LOT_SIZE", {})
            market = filters.get("MARKET_LOT_SIZE", {})
            minimum = filters.get("MIN_NOTIONAL", {})
            notional = filters.get("NOTIONAL", {})
            price = filters.get("PRICE_FILTER", {})

            rows[symbol] = {
                "status": info["status"],
                "base": info["baseAsset"],
                "quote": info["quoteAsset"],
                "min_qty": lot.get("minQty"),
                "qty_step": lot.get("stepSize"),
                "market_min_qty": market.get("minQty"),
                "market_qty_step": market.get("stepSize"),
                "min_notional": minimum.get("minNotional"),
                "notional_min": notional.get("minNotional"),
                "notional_max": notional.get("maxNotional"),
                "price_tick": price.get("tickSize")
            }

        return pd.DataFrame.from_dict(
            rows, orient="index"
        ).rename_axis("symbol")