"""
Gujarat Open Access (GERC) + IEX AI Market Intelligence & Bidding Co-Pilot (v4.0).

Production C&I trading, scheduling, MLOps monitoring, and regulatory audit platform:
  - Tier 1: Continuous 15-min calendar grid, multi-node D-1 NWP weather, Stage A/B causal clock, GDAM Green OA
  - Tier 2: Grid-India & IEX W2 scrapers with schema contracts, Indian/Gujarat holidays, fuel proxy, seasonal ablation
  - Tier 3: OOF-stacked residual LightGBM quantiles, rolling Split-Conformal CQR, spike hurdle, CVaR ladder & HiGHS MILP
  - Tier 4: IST DAG orchestrator, 90-day shadow-trading replay, drift & P&L attribution, DuckDB/Parquet audit, FastAPI service
"""

__version__ = "4.0.0"

from .ablation import run_seasonal_ablation_gate
from .api import create_app
from .audit_store import AuditStore
from .calendar_features import IndianHolidayCalendar
from .config import ConsumerProfile, GERC_TARIFF_ORDERS, GERCConfig, OAMode, get_gerc_tariff_order
from .data_loader import load_iex_dataset, parse_iex_dataframe
from .forecaster import IEXPriceForecaster
from .fuel_proxy import FuelMarginalCostProxy
from .milp_optimizer import MILPLoadShifter, build_bid_ladder, solve_cvar_holdback_lp
from .monitoring import DriftAndPnLMonitor, compute_psi
from .optimizer import GujaratOABiddingSimulator
from .orchestrator import TradingDAGOrchestrator, get_dag_schedule_spec, mask_market_data_as_of
from .probabilistic import (
    ExpandingWindowOOFStacker,
    ProbabilisticQuantileForecaster,
    SpikeRegimeModel,
    enforce_monotone_quantiles,
)
from .scrapers import FeedContractReport, GridIndiaScraper, IEXMarketSnapshotScraper, ScraperValidationError
from .shadow_replay import ShadowTradingReplayHarness
from .weather import GujaratWeatherClient

__all__ = [
    "AuditStore",
    "ConsumerProfile",
    "DriftAndPnLMonitor",
    "ExpandingWindowOOFStacker",
    "FeedContractReport",
    "FuelMarginalCostProxy",
    "GERCConfig",
    "GERC_TARIFF_ORDERS",
    "GridIndiaScraper",
    "GujaratOABiddingSimulator",
    "GujaratWeatherClient",
    "IEXMarketSnapshotScraper",
    "IEXPriceForecaster",
    "IndianHolidayCalendar",
    "MILPLoadShifter",
    "OAMode",
    "ProbabilisticQuantileForecaster",
    "ScraperValidationError",
    "ShadowTradingReplayHarness",
    "SpikeRegimeModel",
    "TradingDAGOrchestrator",
    "build_bid_ladder",
    "compute_psi",
    "create_app",
    "enforce_monotone_quantiles",
    "get_dag_schedule_spec",
    "get_gerc_tariff_order",
    "load_iex_dataset",
    "mask_market_data_as_of",
    "parse_iex_dataframe",
    "run_seasonal_ablation_gate",
    "solve_cvar_holdback_lp",
]
