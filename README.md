# ⚡ Gujarat Open Access (GERC) + IEX AI Bidding Co-Pilot

An industry-grade electricity market intelligence, causal multi-quantile price forecasting, and Open Access (OA) procurement & load-shifting simulator tailored for Commercial & Industrial (C&I) consumers in **Gujarat** (`DGVCL`, `PGVCL`, `UGVCL`, `MGVCL`, and `GETCO` 66 kV EHV / 11–33 kV HT).

Built on **289,214 15-minute IEX records** (`DAM`, `GDAM`, and `RTM` from January 2023 to September 2025, reindexed onto a gap-free **96,480-block** 15-minute calendar grid), the system enforces strict **D-1 vs. Intraday causal timing**, validates external market/grid scrapers with explicit **schema & freshness contracts**, and optimizes procurement across **GERC HTP-I Time-of-Use (ToU)** cost stacks.

---

## Core Architecture & Causal Market Clock

Real IEX electricity trading runs on two distinct causal decision horizons. Mixing them causes lookahead leakage. This codebase enforces strict separation:

```text
  [1] Continuous 15-Min Calendar Grid (data_loader.py)
      └─ 96,480 blocks (2023-01-01 to 2025-10-01) — zero row-shift across gaps
            │
            ▼
  [2] Exogenous Enrichment & Schema Contract Gate
      ├─ GujaratWeatherClient   (weather.py):   5 Indian nodes + D-1 Previous Runs NWP + Solar Zenith + 24h/72h Temp EWMAs + Wind U/V
      ├─ GridIndiaScraper       (scrapers.py):  NLDC/WRLDC peak demand, thermal outages, hydro %, coal days + schema/freshness validation
      ├─ IEXMarketSnapshotScraper (scrapers.py): W2 (Gujarat) ACP congestion spread + real DAM Demand/Supply/MCV bid-curve curvature
      ├─ IndianHolidayCalendar  (calendar_features.py): National + Gujarat GIDC holidays, bridge days, Diwali shutdown window
      └─ FuelMarginalCostProxy  (fuel_proxy.py): Quarterly GERC FPPPA + imported coal & RLNG peaker marginal cost proxy
            │
            ├──────────────────────────────────────────────────────────────┐
            ▼                                                              ▼
  [3A] Stage A: Pre-DAM Gate Closure (D-1 11:00 AM IST)          [3B] Stage B: Intraday RTM (T-1.5h)
      • Predicts DAM (P25/P50/P75), GDAM (P25/P50/P75),              • Runs across IEX's 48 two-block sessions
        and Expected RTM (P50)                                       • Sees cleared DAM/GDAM + session-aligned
      • FORBIDS today's DAM_MCP, GDAM_MCP, current-day                 realized RTM lags (t-6/7, t-8/9, t-12/13)
        demand/supply & intraday lags                                • Drives live RTM top-up / arbitrage bids
            │                                                              │
            └──────────────────────────────┬───────────────────────────────┘
                                           ▼
  [4] GERC Cost-Stack & Bidding Simulator (config.py + optimizer.py)
      • Standard OA (66 kV EHV & 11/33 kV HT) settles against DAM_MCP; Green/Captive OA settles against GDAM_MCP
      • Guarantees Rate_AI <= DISCOM_ToU_Rate via exact breakeven MCP inversion + shifts 1 MW flexible load to midday solar dip
```

---

## Key Engineering Modules

| Module | Purpose & Production Guarantees |
| :--- | :--- |
| [`src/gujarat_oa_copilot/data_loader.py`](src/gujarat_oa_copilot/data_loader.py) | Pivots `DAM`, `GDAM`, and `RTM` blocks onto `Timestamp` and reindexes onto a continuous `15min` calendar grid so `.shift(192)` is always exactly 48 hours. |
| [`src/gujarat_oa_copilot/weather.py`](src/gujarat_oa_copilot/weather.py) | Multi-node weather client across **Kutch RE Hub** (`23.83°N, 69.73°E`), **Ahmedabad GIDC** (`23.02°N, 72.57°E`, weight `0.15`), **Delhi** (`0.35`), **Mumbai** (`0.30`), and **Chennai** (`0.20`). Supports Open-Meteo's **Previous Runs API (`*_previous_day1`)** for historical D-1 NWP forecasts, plus **Solar Zenith Angle**, **24h/72h backward-only Thermal Inertia EWMAs**, and **Wind U/V vectors**. |
| [`src/gujarat_oa_copilot/scrapers.py`](src/gujarat_oa_copilot/scrapers.py) | `GridIndiaScraper` & `IEXMarketSnapshotScraper` with strict schema/unit/bounds/freshness validation (`validate_grid_india_schema`, `validate_iex_snapshot_schema`) returning structured `FeedContractReport` audits and triggering safe fallbacks if an upstream portal changes HTML or times out. |
| [`src/gujarat_oa_copilot/calendar_features.py`](src/gujarat_oa_copilot/calendar_features.py) | Uses `holidays` (`IN` / `GJ`) + Gujarat industrial rules (Uttarayan, Gujarat Day, Diwali 5-day GIDC shutdown, pre/post-holiday ramps, and bridge days). |
| [`src/gujarat_oa_copilot/fuel_proxy.py`](src/gujarat_oa_copilot/fuel_proxy.py) | Quarterly GERC FPPPA trajectory (`₹2.55–₹2.95/kWh`) + imported coal & RLNG peaker marginal cost proxy with schema validation (`validate_fuel_schema`). |
| [`src/gujarat_oa_copilot/forecaster.py`](src/gujarat_oa_copilot/forecaster.py) | Enforces `FORBIDDEN_STAGE_A_FEATURES`, non-crossing quantile rearrangement (`P25 <= P50 <= P75`), walk-forward `TimeSeriesSplit` (`gap=192` / 48h embargo) hyperparameter tuning, and session-aligned Stage B intraday RTM forecasting. |
| [`src/gujarat_oa_copilot/config.py`](src/gujarat_oa_copilot/config.py) | Official GERC HTP-I tariff (`₹4.45 + ₹2.85 FPPPA`, ToU peak `+₹0.85`, solar `-₹0.45`), compounding losses (`ISTS 3.20%`, `STU 3.35%`, `Wheeling 7.50%`), CSS (`₹1.79`), AS (`₹1.36`), and exact breakeven MCP solver. |
| [`src/gujarat_oa_copilot/optimizer.py`](src/gujarat_oa_copilot/optimizer.py) | Compares 4 procurement strategies (`100% DISCOM`, `Naive Fixed Cap`, `AI 3-Step Ladder + CVaR`, `AI 3-Step Ladder + MILP Shift`) activating `GDAM_MCP` for Green/Captive OA and computing monthly demand charges + DSM deviation risk. |
| [`src/gujarat_oa_copilot/probabilistic.py`](src/gujarat_oa_copilot/probabilistic.py) | Tier 3 probabilistic engine: residual target (`y - RollMedian7d_Block`), expanding-window OOF Level-1 `RidgeLevel1` + `TorchLSTMLevel1` (`Level1Model` adapter protocol), LightGBM 5-quantile regression (`P10..P90`), causal rolling 30-day Split-Conformal CQR (cutoff `D-2`), monotone sorting, and `SpikeRegimeModel` (`> ₹8/kWh` hurdle). |
| [`src/gujarat_oa_copilot/milp_optimizer.py`](src/gujarat_oa_copilot/milp_optimizer.py) | Discrete 5-scenario CVaR holdback optimizer (verified against Rockafellar-Uryasev LP), 3-step `0.1 MW` IEX bid ladder (`>= 1.0 MW` OA min), and HiGHS `MILPLoadShifter` enforcing daily energy conservation, `min_up_blocks`, ramp rates, max daily starts, Contract Demand cap, 85% billing ratchet, and DSM risk. |
| [`src/gujarat_oa_copilot/orchestrator.py`](src/gujarat_oa_copilot/orchestrator.py) | Tier 4 IST (`Asia/Kolkata`) 4-stage DAG orchestrator (`09:30` D-1 ingestion, `10:15` Stage A + MILP 96-block Bid Sheet & Plant Schedule exporter, `15:00` DAM clearing & SLDC confirmation, and `*/30` Stage B RTM session runner) with `mask_market_data_as_of` causal publication gating and chaos fallbacks. |
| [`src/gujarat_oa_copilot/monitoring.py`](src/gujarat_oa_copilot/monitoring.py) | MLOps drift & P&L engine: rolling 7-day DAM MAE, W2 congestion frequency, CQR 50%/80% coverage drift, covariate PSI (`compute_psi`), and exact realized vs. simulated P&L attribution separating price forecast error cost from physical load-deviation DSM penalties. |
| [`src/gujarat_oa_copilot/audit_store.py`](src/gujarat_oa_copilot/audit_store.py) | Thread-safe DuckDB + Apache Parquet regulatory ledger (`tariff_versions`, `daily_forecasts`, `submitted_bids`, `clearing_outcomes`, `dag_task_runs`, `drift_snapshots`) with SHA-256 tariff hashing and operator pre-gate-closure sign-off stamps. |
| [`src/gujarat_oa_copilot/shadow_replay.py`](src/gujarat_oa_copilot/shadow_replay.py) | 90-day strict chronological shadow-trading replay harness stepping day-by-day and session-by-session while verifying zero future data exposure and exact physical invoice reconciliation. |
| [`src/gujarat_oa_copilot/api.py`](src/gujarat_oa_copilot/api.py) | Production FastAPI REST service (`/health`, `/tariffs`, `/dag/schedule`, `/dag/run-day`, `/bids/{date}`, `/bids/{date}/signoff`, `/audit/ledger`, `/audit/export-parquet`, `/monitoring/drift`, `/dashboard`). |
| [`src/gujarat_oa_copilot/ablation.py`](src/gujarat_oa_copilot/ablation.py) | 3-season CI ablation benchmark (**Winter**, **Summer**, **Monsoon**) gating feature tiers by out-of-sample Pinball Loss and MAE. |
| [`src/gujarat_oa_copilot/dashboard.py`](src/gujarat_oa_copilot/dashboard.py) | Exports an interactive self-contained Chart.js dashboard (`outputs/gujarat_oa_dashboard.html`) and JSON telemetry (`outputs/gujarat_simulation_results.json`). |

---

## Verified Backtest & Seasonal Ablation Results

### 1. Out-of-Sample Backtest (`2025-06-01` to `2025-09-29` • `11,612` 15-Min Blocks)

* **Stage A Day-Ahead MAE:** `DAM = ₹0.670/kWh` | `GDAM = ₹0.659/kWh` | **Pinball (`P25/P50/P75`):** `0.281 / 0.335 / 0.263` | **P75 Clearance Reliability:** `83.5%`
* **Stage B Intraday RTM MAE (T-1.5h):** **`₹0.662/kWh`** *(vs. `₹1.041/kWh` for Stage A pre-DAM D-1 RTM)*

For a **5 MW C&I Plant in Gujarat** (`4 MW` base + `1 MW` flexible shiftable load):

| Procurement Strategy | 66 kV EHV Standard OA (`DAM`) | 11/33 kV HT Standard OA (`DAM`) | 11/33 kV Green / Captive OA (`GDAM`) |
| :--- | :---: | :---: | :---: |
| **0. 100% DISCOM Baseline (HTP-I)** | `₹7.47 / kWh` (`₹268.85 L/mo`) | `₹7.47 / kWh` (`₹268.85 L/mo`) | `₹7.47 / kWh` (`₹268.85 L/mo`) |
| **1. Naive Fixed OA Bidding** | `₹6.94 / kWh` (`7.17%` saved) | `₹7.19 / kWh` (`3.79%` saved) | `₹6.13 / kWh` (`17.89%` saved) |
| **2. Causal AI Co-Pilot (No Shift)** | `₹6.60 / kWh` (`11.59%` saved) | `₹6.99 / kWh` (`6.46%` saved) | `₹4.73 / kWh` (`36.68%` saved) |
| **3. Causal AI + 1 MW Load Shift** | **`₹6.52 / kWh` (`12.71%` saved)** | **`₹6.92 / kWh` (`7.36%` saved)** | **`₹4.61 / kWh` (`38.36%` saved)** |
| **Annualized Savings vs. DISCOM** | **`₹4.16 Crores / year`** | **`₹2.41 Crores / year`** | **`₹12.55 Crores / year`** |

### 2. Three-Season CI Ablation Gate (`--ablate`)

| Feature Tier | Winter (`Nov 24–Feb 25`) MAE / Pinball | Summer (`Mar 25–Jun 25`) MAE / Pinball | Monsoon (`Jul 25–Sep 25`) MAE / Pinball |
| :--- | :---: | :---: | :---: |
| `0_Base_Market_Lags` | `₹0.430` / `0.1895` | `₹0.749` / `0.3364` | `₹0.641` / `0.2779` |
| `1_Plus_MultiNode_Weather_Physics` | `₹0.418` / `0.1873` | **`₹0.744`** / **`0.3355`** | **`₹0.636`** / `0.2796` |
| `2_Plus_Holiday_Calendar` | **`₹0.414`** / **`0.1851`** | `₹0.748` / `0.3358` | `₹0.638` / `0.2794` |

> **Engineering Takeaway:** The ablation gate caught that synthetic fallback curves (when historical Grid-India daily PSP CSVs aren't cached) dilute Summer/Monsoon tree splits (`-1.13%` / `-2.30%` Pinball Loss). Accordingly, `cli.py` checks `FeedContractReport.fallback_triggered` and automatically gates unverified fallback proxies out of Stage A training until real Grid-India / W2 ACP archives are provided, while retaining **real** weather physics, **real** `IndianHolidayCalendar` flags, and **real** IEX order-book curvature (`Bid_*_Lag2d`).

---

## Tier 3: Probabilistic Forecasting (OOF + CQR + Spike Hurdle) & MILP / CVaR Optimization

### Architecture & Honest Design Notes
1. **Residual OOF Stacking (`probabilistic.py`):** Predicts deviations from `RollMedian7d_Block` (`d-2..d-8` same-block median) using an expanding-window OOF stacker (`RidgeLevel1` + `TorchLSTMLevel1` with a 2-day embargo) feeding 5-quantile LightGBM (`P10, P25, P50, P75, P90`). *(Note: `pytorch-forecasting` / `neuralforecast` are not installed in this environment, so TFT/N-HiTS are not shipped; `Level1Model` provides the `fit(seq, static, y)` / `predict(seq, static)` protocol adapter hook.)*
2. **Rolling Split-Conformal CQR & Monotonicity:** Recalibrates `[P25, P75]` (50% target) and `[P10, P90]` (80% target) daily using realized conformity scores from `[D-31d, D-2d]` (strictly causal prior to D-1 11:00 AM), followed by monotone sorting (`enforce_monotone_quantiles`).
3. **Scarcity Spike Hurdle (`SpikeRegimeModel`):** Binary `LGBMClassifier` (`MCP > ₹8/kWh`) + conditional spike/normal regressors (`Hurdle_Mean = p * E[MCP | spike] + (1 - p) * E[MCP | normal]`).
4. **CVaR Bid Ladder & HiGHS MILP (`milp_optimizer.py`):**
   * **CVaR Holdback:** Selects `h* in [0, 0.5]` minimizing `E[cost] + 0.5 * CVaR_0.90(cost)` across 5 midpoint-mass scenarios (`0.175, 0.20, 0.25, 0.20, 0.175`), feeding a 3-step `0.1 MW` bid ladder (`>= 1.0 MW` OA min).
   * **Daily 96-Block MILP:** Enforces daily energy conservation (`24 MWh` flex), `flex_min_on = 0.5 MW` / `flex_max = 2.0 MW`, `min_up_blocks = 8` (2h), `ramp <= 0.5 MW/15-min` (with boundary & end-of-day continuity), `max_starts <= 3/day`, `0.1 MW` lots, Contract Demand cap (`6600 kVA @ 0.95 PF = 6.27 MW`), `0.85` billing ratchet floor (`5.33 MW`), marginal demand charge (`₹475/kVA/mo`), and DSM deviation risk (`₹0.08/kWh`).

### Measured Tier 3 Performance (`2025-06-01` to `2025-09-29`, `11,612` OOS Blocks)
* **DAM Calibration & Accuracy:** `Cov50 = 48.1%` (`W = ₹0.95`), `Cov80 = 78.5%` (`W = ₹1.95`), `Crossings = 0`, `P50 MAE = ₹0.686/kWh` (XGB baseline: `₹0.670/kWh`), **Spike Brier = `0.0381`** (vs. climatology `0.1258`), **`AUC = 0.9817`**, **`Hurdle MAE = ₹0.664/kWh`**.
* **GDAM Calibration & Accuracy:** `Cov50 = 50.0%` (`W = ₹1.06`), `Cov80 = 80.3%` (`W = ₹2.16`), `Crossings = 0`, `P50 MAE = ₹0.700/kWh`, **Spike Brier = `0.0454`** (vs. `0.1296`), **`AUC = 0.9765`**, **`Hurdle MAE = ₹0.680/kWh`**.
* **Procurement & MILP Results (incl. Monthly Demand Charges & DSM Risk):**

| Mode | Energy Rate (S2 → S3 MILP) | Energy Savings vs. DISCOM | MILP Solved / Starts | Total Monthly Bill (incl. Demand + DSM) |
| :--- | :---: | :---: | :---: | :---: |
| **66 kV EHV Standard OA (`DAM`)** | `₹6.60 → ₹6.52/kWh` | `12.70%` (`₹4.15 Cr/yr`) | `120/121` days (`2.33/day`) | `₹264.15 → ₹264.60 L/mo` |
| **11/33 kV HT Standard OA (`DAM`)** | `₹6.99 → ₹6.93/kWh` | `7.25%` (`₹2.37 Cr/yr`) | `120/121` days (`2.26/day`) | `₹278.03 → ₹278.35 L/mo` |
| **11/33 kV Green / Captive (`GDAM`)** | `₹4.71 → ₹4.52/kWh` | **`39.56%` (`₹12.94 Cr/yr`)** | `120/121` days (`2.77/day`) | **`₹196.17 → ₹192.92 L/mo`** |

---

## Tier 4: Production Architecture, MLOps Drift, Audit Trail & FastAPI Service

### 1. Scheduled IST (`Asia/Kolkata`) Operational DAG (`orchestrator.py`)
* **`09:30 IST` (`30 9 * * *`)** — `task_0930_ingest_d_minus_1`: Masks unpublished future prices (`mask_market_data_as_of`), ingests D-1 morning NWP weather, Grid-India outages, W2 snapshot, holiday calendar, and fuel proxies; survives upstream timeouts via offline fallbacks.
* **`10:15 IST` (`15 10 * * *`)** — `task_1015_stage_a_bid_and_milp`: Runs Stage A CQR quantiles + CVaR 3-step ladder + HiGHS MILP shift schedule, exporting **96-block IEX Bid Sheets (`CSV`/`JSON`)** and **Plant Shift Schedules (`CSV`)** under `outputs/bid_sheets/` ahead of `12:00 IST` gate closure. Falls back gracefully to DISCOM-protected flat schedules if MILP constraints are infeasible.
* **`15:00 IST` (`0 15 * * *`)** — `task_1500_sldc_schedule_confirmation`: Ingests cleared DAM/GDAM prices (keeping D-day RTM masked) and exports **SLDC/GETCO Standing Clearance Schedule Confirmation (`JSON`)**.
* **`Every 30 mins` (`*/30 * * * *`)** — `task_intraday_rtm_session`: Runs Stage B intraday RTM model across IEX's 48 two-block sessions at `T - 90 mins` gate closure.

### 2. Measured 90-Day Shadow-Trading Replay & Drift Monitoring (`--replay-days 90`)
Replaying **90 consecutive days** (`2025-06-01` to `2025-08-29`, `8,640` 15-minute blocks, `66kV_Standard_OA`, `0.08 MW` physical meter deviation noise) with strict block-by-block causal clock masking (`LookaheadClean = True`):

* **100% DISCOM Baseline Invoice:** `₹804.281 Lakhs`
* **Ex-Ante Simulated Expected Cost:** `₹714.473 Lakhs`
* **Price Forecast Error Variance:** `-₹2.567 Lakhs` *(realized clearing slightly lower than risk-adjusted expectation)*
* **Unscheduled Volume Variance Energy Cost:** `+₹0.017 Lakhs`
* **Tiered CERC/GERC DSM Deviation Penalty:** `+₹0.113 Lakhs`
* **Ex-Post Realized Total Invoice:** **`₹712.035 Lakhs`** (`Accounting Identity Residual = 1e-8 Rs.`)
* **Net Realized Shadow P&L Savings vs. DISCOM:** **`₹92.246 Lakhs` (`11.47%` net realized savings)**
* **Latest 7-Day Rolling Drift Snapshot (`2025-09-29`, `672` blocks):** `7d DAM MAE = ₹0.6001/kWh`, `W2 Congestion Freq = 9.82%`, `Cov50 = 53.12%` (`+3.12%` drift), **`Cov80 = 80.51%` (`+0.51%` drift)**, `Max PSI = 2.2915` (`National_Weighted_CDH_Index` late-monsoon seasonal shift flagged automatically while rolling CQR maintained 80.5% empirical coverage).
* **Pinned GERC Tariff Order Registry (`config.py`):** Versioned SHA-256 hashed tariff fixtures for **`FY2024-25`**, **`FY2025-26`** (`545cf883fc4b`), and **`FY2026-27`**.

### 3. FastAPI Production Server (`api.py`)
Launch the live REST API & interactive dashboard via `--serve` or `uvicorn`:
```bash
python3 run_demo.py --no-live-weather --replay-days 90 --serve --port 8000
# Or directly via Uvicorn:
PYTHONPATH=src uvicorn gujarat_oa_copilot.api:app --host 0.0.0.0 --port 8000
```
Key endpoints: `GET /health`, `GET /tariffs`, `GET /dag/schedule`, `POST /dag/run-day`, `GET /bids/{date}?format=csv|json`, `POST /bids/{date}/signoff`, `GET /audit/ledger`, `POST /audit/export-parquet`, `GET /monitoring/drift`, and `GET /dashboard`.

---

## Repository Structure

```text
gujarat-oa-iex-copilot/
├── README.md
├── pyproject.toml
├── requirements.txt
├── run_demo.py
├── data/
│   ├── IEX_Market_Data.csv                  # 289,214 15-min IEX DAM/GDAM/RTM blocks (2023-2025)
│   └── gujarat_weather_cache.csv            # Cached Open-Meteo hourly telemetry for Kutch RE Hub
├── notebooks/
│   └── 01_Prophet_LSTM_XGBoost_Weather_Experiments.ipynb
├── outputs/
│   ├── bid_sheets/                          # Exported 96-block IEX Bid Sheets, Plant Schedules & SLDC JSON
│   ├── gujarat_oa_dashboard.html            # Interactive Chart.js procurement & Tier 4 drift dashboard
│   ├── gujarat_simulation_results.json      # Complete ML, MILP, P&L attribution, drift & audit telemetry
│   └── seasonal_ablation_results.csv        # 3-season Tier 2 feature ablation matrix
├── src/gujarat_oa_copilot/
│   ├── __init__.py
│   ├── ablation.py                          # 3-season Pinball Loss & MAE CI ablation gate
│   ├── api.py                               # FastAPI production backend & operator sign-off service
│   ├── audit_store.py                       # Thread-safe DuckDB + Apache Parquet regulatory audit store
│   ├── calendar_features.py                 # Indian national & Gujarat GIDC holiday calendar
│   ├── cli.py                               # End-to-end CLI, replay & server orchestrator
│   ├── config.py                            # Versioned GERC tariff orders (FY24-27), losses & breakeven solver
│   ├── dashboard.py                         # Self-contained HTML/Chart.js report builder
│   ├── data_loader.py                       # Chaos-resilient continuous 15-minute calendar grid loader
│   ├── forecaster.py                        # Stage A/B causal multi-quantile forecaster
│   ├── fuel_proxy.py                        # FPPPA, coal & RLNG peaker marginal cost proxy
│   ├── milp_optimizer.py                    # CVaR holdback LP/grid, 3-step ladder & HiGHS MILP shifter
│   ├── monitoring.py                        # Rolling 7d drift (MAE, CQR, PSI) & P&L attribution engine
│   ├── optimizer.py                         # 4-strategy OA bidding & MILP load-shifting simulator
│   ├── orchestrator.py                      # IST 4-stage DAG orchestrator & bid/SLDC exporter
│   ├── probabilistic.py                     # OOF Ridge+LSTM stacker, LightGBM quantiles, CQR & spike hurdle
│   ├── scrapers.py                          # Grid-India & IEX W2 ACP scrapers + schema contracts
│   ├── shadow_replay.py                     # 90-day strict chronological shadow-trading replay harness
│   └── weather.py                           # Multi-node NWP (Previous Runs API) & physics features
└── tests/
    ├── test_copilot.py                      # 15 Tier 1/2 unit, zero-lookahead, contract & ablation tests
    ├── test_tier3.py                        # 10 Tier 3 CQR calibration, OOF leakage, CVaR & MILP tests
    └── test_tier4.py                        # 7 Tier 4 tariff regression, chaos, 90d replay & FastAPI tests
```

---

## Quick Start & Testing

### 1. Install Dependencies

```bash
pip install -r requirements.txt
# Or install as an editable package:
pip install -e .
```

### 2. Run the End-to-End Pipeline & 90-Day Shadow Replay

```bash
# Fast cached run + 90-day chronological shadow-trading replay + DuckDB/Parquet audit export
python3 run_demo.py --no-live-weather --replay-days 90

# Run with specific GERC fiscal-year tariff order, 3-season ablation gate, and hyperparameter tuning
python3 run_demo.py --tariff-year FY2026-27 --ablate --tune --tune-trials 10 --output-dir outputs
```

### 3. Run the Verification & Causal Contract Test Suite

```bash
python3 -m unittest discover -s tests -v
```

The test suite (`32` tests total) verifies:
* **Zero-Lookahead & 90-Day Chronological Replay:** Shuffling/poisoning future rows (`t+1 ... t+96`), causal OOF stacking, rolling CQR (`<= D-2`), and 90-day block-by-block IST clock masking (`8,640` blocks) with exact physical invoice reconciliation (`residual < 1e-5 Rs.`).
* **Chaos & Operational Resilience:** Simulates Open-Meteo `ReadTimeout`, corrupted CSV prices/strings, leap-day (`2024-02-29`) & mixed-timezone/DST transitions, and infeasible MILP constraints—confirming safe fallback schedules before `12:00 IST` gate closure.
* **GERC Tariff Order Regression & FastAPI Audit Trail:** Pins `FY2024-25`, `FY2025-26`, and `FY2026-27` cost-stack fixtures, SHA-256 tariff hashes, DuckDB + Parquet round-trip persistence, drift alerting, and FastAPI operator sign-off workflows.
* **Quantile Calibration, CVaR LP & MILP Physics:** Validates `[P25, P75]` (`50% ± 5%`) and `[P10, P90]` (`80% ± 5%`) empirical coverage, zero crossings, Rockafellar-Uryasev LP parity, 0.1 MW lots, energy conservation, min-up contiguity, and ramp caps.
