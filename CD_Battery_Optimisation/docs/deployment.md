# Deployment and local development (backend only)

This branch contains the **Python 3.12+ backend**, CLI, FastAPI application and test suite.
It does **not** contain the `frontend/` directory described in older documentation.

**Known issue:** `docker-compose.yml` references `frontend/Dockerfile`, and the Makefile's
`install-frontend` and `run-frontend` targets refer to `frontend/`. These full-stack
commands **cannot run** in the current checkout. Use the backend-only commands below.

## Local: Linux / macOS / WSL

From `CD_Battery_Optimisation/`:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e "backend[dev]"

# Synthetic/offline research examples
python -m gb_battery.cli optimise-demo
python -m gb_battery.cli backtest --days 21
python -m gb_battery.cli ingest-demo --offline

# FastAPI documentation at http://localhost:8000/docs
python -m uvicorn gb_battery.api.main:app --port 8000
```

## Local: Windows PowerShell

From `CD_Battery_Optimisation/`:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e "backend[dev]"

.venv\Scripts\python -m gb_battery.cli optimise-demo
.venv\Scripts\python -m gb_battery.cli backtest --days 21
.venv\Scripts\python -m gb_battery.cli ingest-demo --offline
.venv\Scripts\python -m uvicorn gb_battery.api.main:app --port 8000
```

## Docker: backend only

```bash
docker build -f backend/Dockerfile -t gb-battery-api .
docker run --rm -p 8000:8000 gb-battery-api
# API docs: http://localhost:8000/docs
```

The Docker commands above do not invoke the broken Compose frontend service.

## Development checks

After installing `backend[dev]`:

```bash
python -m pytest backend/tests -q
python -m ruff check backend/gb_battery backend/tests
python -m mypy backend/gb_battery
```

The corresponding backend Makefile targets are `make test`, `make lint`
and `make typecheck`. The tests are not automatically run by this documentation
update; execute these commands to verify the current results.

## Data and reproducibility

- `optimise-demo` and `backtest` use synthetic market inputs. Their P&L is illustrative, not live or achievable trading performance.
- `ingest-demo --offline` uses the offline-capable data path; `make ingest-demo` alone does not explicitly set offline mode.
- Live Elexon/NESO endpoints require network access. MID is a price reference, not evidence of executable liquidity.
- The research system does **not** submit orders or control a physical battery.
- See [replay methodology](replay_methodology.md), [data sources](data_sources.md) and [limitations](limitations.md).

## Missing components

A `frontend/` source tree, `frontend/Dockerfile` and a runnable full-stack
Docker Compose setup are not present in this branch. Restoring full-stack instructions
requires adding the frontend and validating its build and integration.
