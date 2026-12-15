"""
Gujarat Open Access (GERC) + IEX AI Market Intelligence & Bidding Co-Pilot.

Provides end-to-end electricity market ingestion, causal multi-quantile forecasting
(Stage A Pre-DAM/GDAM & Stage B Intraday RTM), OOF-stacked residual LightGBM +
rolling Split-Conformal CQR + scarcity spike hurdle, CVaR bid laddering, HiGHS
MILP flexible load shifting, multi-node NWP weather physics, Grid-India & IEX W2
microstructure scrapers, Indian/Gujarat holiday calendars, thermal marginal fuel
proxies, and seasonal ablation benchmarking.
"""

__version__ = "3.0.0"

from .ablation import run_seasonal_ablation_gate
from .calendar_features import IndianHolidayCalendar
from .config import ConsumerProfile, GERCConfig, OAMode
from .data_loader import load_iex_dataset
from .forecaster import IEXPriceForecaster
from .fuel_proxy import FuelMarginalCostProxy
from .milp_optimizer import MILPLoadShifter, build_bid_ladder, solve_cvar_holdback_lp
from .optimizer import GujaratOABiddingSimulator
from .probabilistic import (
    ExpandingWindowOOFStacker,
    ProbabilisticQuantileForecaster,
    SpikeRegimeModel,
    enforce_monotone_quantiles,
)
from .scrapers import FeedContractReport, GridIndiaScraper, IEXMarketSnapshotScraper, ScraperValidationError
from .weather import GujaratWeatherClient

__all__ = [
    "ConsumerProfile",
    "ExpandingWindowOOFStacker",
    "FeedContractReport",
    "FuelMarginalCostProxy",
    "GERCConfig",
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
    "SpikeRegimeModel",
    "build_bid_ladder",
    "enforce_monotone_quantiles",
    "load_iex_dataset",
    "run_seasonal_ablation_gate",
    "solve_cvar_holdback_lp",
]
