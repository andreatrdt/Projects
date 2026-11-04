# GB Battery Co-Optimisation (Research Backend)

A Python research and decision-support backend exploring how a battery trader in **Great Britain** could combine public market data, forecasts, balancing data and constrained optimisation to determine when a battery should **charge, discharge or retain capacity** during half-hourly **Settlement Periods**.

**Current checkout:** The Python 3.12 backend, API, CLI, tests and documentation are committed. A Next.js `frontend/` directory is **not present in this branch**. The included `docker-compose.yml` and `make install-frontend` / `make run-frontend` targets still reference that missing directory, so the old full-stack commands **do not work as written**. Use the backend-only setup below.

> **Disclaimer.** This is a research and decision-support project (built for a CV /
> portfolio). It is **not** a live trading or asset-control system. It submits **no**
> market orders, controls **no** physical asset, and makes **no** claim of proprietary
> data access or affiliation with any employer. Public data only (Elexon & NESO open
> licences). No EPEX order-book data is included or redistributed. Backtested returns
> are illustrative and are **not** achievable in live trading.

---

## What it demonstrates

- GB power-market structure (wholesale, Balancing Mechanism, imbalance settlement)
- Battery **state-of-charge optimisation** with physical & economic constraints
- A **point-in-time replay engine**: for any decision at time *t*, it can be proven
  that every input was published at or before *t* (machine-checked leakage audit)
- **Rolling-horizon operation**: forecast → optimise → execute one Settlement Period →
  settle against the published outturn → carry SoC forward
- **Historical Replay, Live Paper Trading and a Perfect-Foresight benchmark** as three
  strictly separated modes (hindsight is labelled, never mixed into strategy results)
- Real public-API ingestion with **data lineage** (source / retrieval / publication / event timestamps)
- **Rigorous, chronological** time-series forecasting (no leakage, quantile bands, vintages)
- **Constrained optimisation** in Pyomo solved with the open-source HiGHS solver
- **Scenario & stochastic** optimisation with a CVaR risk penalty
- **FastAPI routes and CLI tools** for inspecting market snapshots, optimisation and replay outputs (no web frontend is included in this branch)

### Historical replay and paper-trading logic

The backend replay engine and API model the sequence of trading decisions at historical or current timestamps: which inputs were available, which prices were forecast, what actions the optimiser selected and how completed settlement periods performed.

- **Historical replay** processes completed periods chronologically, restricting inputs to `published_at <= as_of` at each decision gate. MID publication time is reconstructed as period end plus 10 minutes and flagged accordingly.
- **Live paper-trading mode** is simulation logic, **not market connectivity**. Completed periods may have paper P&L; future realised outcomes are withheld. No orders are submitted.
- **Perfect foresight** uses realised future data only as a clearly labelled **non-tradable upper bound**.

The primary replay P&L measure is **wholesale-only** (modelled wholesale P&L less degradation). Reserve and Balancing Mechanism revenue estimates are **experimental / assumption-based**. Execution is assumed at the MID reference price, without modelling spreads, depth, partial fills or market impact. See [docs/replay_methodology.md](docs/replay_methodology.md).

## Architecture

```text
Elexon / NESO public data, CSV, synthetic inputs
                      |
             validation / lineage
                      |
              market snapshots
                      |
           forecasts and scenarios
                      |
         Pyomo / HiGHS optimiser
            (deterministic / CVaR)
                      |
       backtesting / point-in-time replay
                      |
          Python CLI and FastAPI routes
```

See [docs/architecture.md](docs/architecture.md) for further design details. Some historic diagrams describe a frontend that is not committed in this branch.

## Repository layout

```
backend/            Python 3.12 package `gb_battery` + tests
  gb_battery/
    settlement.py       GB Settlement Period calendar (DST-aware: 46/48/50 SPs)
    battery/            BatteryConfig (physical & economic parameters)
    optimiser/          Pyomo model, solver, deterministic co-optimisation, explanations
    data/               Elexon + NESO adapters, providers, lineage, cache, market snapshot
    forecast/           Leakage-safe features, baselines, quantile models, chronological CV
    scenario/           Scenario generation, Scenario Lab, stochastic + CVaR optimiser
    backtest/           Daily backtest engine, benchmarks, leakage audit, metrics
    replay/             Point-in-time store, PIT forecaster, rolling replay engine,
                        benchmarks (perfect foresight labelled), session registry
    bm/                 BM acceptance research module (exploratory)
    api/                FastAPI app (routers: market, optimise, analysis, data, replay)
    demo/               Synthetic scenarios + frozen public-data sample
    data_samples/       Frozen synthetic Parquet (offline demo)
  tests/                pytest suite (98 tests)
docs/               Architecture, data sources, methodology, model, backtesting, limitations
Makefile            Backend development targets; frontend targets require missing files
docker-compose.yml  Contains a missing frontend build context (not runnable as-is)
# frontend/         NOT INCLUDED in this branch
```

## Quick start (backend only)

Requires **Python 3.12+**. Run these commands from `CD_Battery_Optimisation/`.

### Local Python setup (macOS / Linux / WSL)

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e "backend[dev]"

# Synthetic/offline research examples
python -m gb_battery.cli optimise-demo
python -m gb_battery.cli backtest --days 21
python -m gb_battery.cli ingest-demo --offline

# Start FastAPI and open http://localhost:8000/docs
python -m uvicorn gb_battery.api.main:app --port 8000
```

On Windows PowerShell, create the virtual environment with `py -3.12 -m venv .venv` and replace `python` above with `.venv\\Scripts\\python`.

The Makefile also has working-backend targets `make install`, `make test`, `make run`, `make lint` and `make typecheck`. Note that `make ingest-demo` does **not** explicitly enable offline mode, so use `ingest-demo --offline` if network-free execution matters.

### Docker backend image only

```bash
docker build -f backend/Dockerfile -t gb-battery-api .
docker run --rm -p 8000:8000 gb-battery-api
# API docs: http://localhost:8000/docs
```

**Do not run `docker compose up --build` with the current checkout:** its frontend service references a missing `frontend/Dockerfile`. The `make install-frontend` and `make run-frontend` targets have the same unresolved dependency. A documentation change cannot restore missing source code.

See [docs/deployment.md](docs/deployment.md) for backend-only Windows and container instructions.

## Data sources

| Source | Datasets used | Licence |
|--------|---------------|---------|
| **Elexon Insights (BMRS)** | Market Index Data (MID), system/imbalance prices, demand outturn & forecast, wind/solar forecast, generation by fuel, BOD, BOALF | Elexon open data — attribute Elexon |
| **NESO data portal (CKAN)** | Demand/forecasts, balancing & constraint costs, EAC/DC/DM/DR & reserve services | Dataset-specific open licences — attribute NESO |
| **EPEX SPOT** | *(none included)* — licensed order-book data; only a documented stub adapter | Not redistributed |
| **User CSV** | price forecasts, order-book depth, telemetry, contracted positions, service prices | your own |

Endpoint paths & field names were confirmed against the live APIs (see
[docs/data_sources.md](docs/data_sources.md)), not assumed.

## Mathematical formulation (summary)

For each Settlement Period *t* of duration Δt:

**State of charge**
```
soc[t+1] = soc[t] + η_c · charge_mw[t] · Δt − discharge_mw[t] · Δt / η_d
soc_min ≤ soc[t] ≤ soc_max
```

**No simultaneous charge/discharge** (binaries): `cbin[t] + dbin[t] ≤ 1`, with
`0 ≤ charge ≤ P_c·cbin`, `0 ≤ discharge ≤ P_d·dbin`.

**Conservative reserve headroom** (power and energy-duration), grid import/export limits,
ramp and daily-cycle limits, and a terminal-SoC floor + value.

**Objective (maximise)** wholesale + service availability + expected BM activation +
terminal value, minus charging cost, degradation, efficiency losses and imbalance
exposure — avoiding double-counting the same energy/capacity. See
[docs/optimisation_model.md](docs/optimisation_model.md).

## Example result

A single-day **rolling point-in-time replay** (50 MW / 100 MWh demo battery, bundled
synthetic sample, 2025-01-15): at each of the 48 gates the model forecast the rest of
the day from information published before the gate, optimised, and committed one
period. All 48 decisions passed the leakage audit.

| Strategy (same information sets) | Realised P&L | Capture of perfect foresight |
|----------------------------------|--------------|------------------------------|
| No-operation | £0 | 0% |
| Rolling threshold rule | ~£6.9k | ~62% |
| **Rolling forecast optimiser** | **~£10.2k** | **~91%** |
| Perfect foresight (labelled upper bound) | ~£11.2k | 100% |

1-step-ahead forecast MAE ≈ £7.4/MWh, bias ≈ −£0.3/MWh.
*(Synthetic sample; illustrative only — not achievable live.)*

## Testing

With the editable development dependencies installed from the repository root:

```bash
python -m pytest backend/tests -q
python -m ruff check backend/gb_battery backend/tests
python -m mypy backend/gb_battery
```

The suite covers settlement/DST, battery constraints, deterministic acceptance cases, economics, forecasting, backtesting, scenarios, API endpoints and point-in-time replay. **Run the commands above to confirm the current pass count; updating documentation does not constitute executing tests.**

## Data limitations

- Market Index Data is a **short-term wholesale reference**, not a full live EPEX order book.
- MID has no per-record publish time; replay availability is **reconstructed** as
  period end + 10 minutes and flagged `publication_reconstructed` in every record.
- Reserve constraints are **conservative simplifications** of real DC/DM/DR & Balancing Reserve rules.
- BM acceptance modelling is **exploratory**; the production optimiser uses user/historical
  service-value assumptions and labels every estimate.
- Synthetic/estimated inputs are for demonstration and must be **distinguished from observed market inputs** when interpreting API, CLI and replay outputs.

See [docs/limitations.md](docs/limitations.md).

## Licence

Code: MIT (see [LICENSE](LICENSE)). Third-party **data** is governed by Elexon and NESO open
licences; EPEX order-book data is licensed and **not** included. Attribute Elexon and NESO
when redistributing data.
