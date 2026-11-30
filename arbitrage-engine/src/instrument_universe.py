import requests


class InstrumentUniverse:

    BASE_URL = "https://api.tardis.dev/v1/symbols"

    def __init__(
        self,
        exchange: str,
        assets: list[str],
        day: str,
        timeout: int = 30
    ):

        self.exchange = exchange
        self.assets = set(assets)
        self.day = day
        self.timeout = timeout

    def discover(self) -> dict:

        instruments = {}

        for base in sorted(self.assets):

            params = {
                "exchanges": self.exchange,
                "type": "spot",
                "baseCurrency": base,
                "availableTo": self.day,
                "limit": 1000
            }

            while True:

                response = requests.get(
                    self.BASE_URL,
                    params=params,
                    timeout=self.timeout
                )

                response.raise_for_status()

                data = response.json()

                for item in data["symbols"]:

                    symbol = item.get("datasetId")
                    quote = item["quoteCurrency"]

                    if symbol and quote in self.assets:

                        instruments[symbol] = (
                            self.exchange,
                            item["baseCurrency"],
                            quote
                        )

                cursor = data.get("nextCursor")

                if not cursor:
                    break

                params["cursor"] = cursor

        return instruments