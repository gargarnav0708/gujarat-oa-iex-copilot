"""
Gujarat Open Access (GERC) + IEX AI Market Intelligence & Bidding Co-Pilot.

Provides end-to-end electricity market ingestion, causal multi-quantile forecasting
(Stage A Pre-DAM/GDAM & Stage B Intraday RTM), multi-node NWP weather physics,
Grid-India & IEX W2 microstructure scrapers, Indian/Gujarat holiday calendars,
thermal marginal fuel proxies, GERC regulatory cost-stack optimization, and
seasonal ablation benchmarking.
"""

__version__ = "2.0.0"

from .ablation import run_seasonal_ablation_gate
from .calendar_features import IndianHolidayCalendar
from .config import ConsumerProfile, GERCConfig, OAMode
from .data_loader import load_iex_dataset
from .forecaster import IEXPriceForecaster
from .fuel_proxy import FuelMarginalCostProxy
from .optimizer import GujaratOABiddingSimulator
from .scrapers import FeedContractReport, GridIndiaScraper, IEXMarketSnapshotScraper, ScraperValidationError
from .weather import GujaratWeatherClient

__all__ = [
    "ConsumerProfile",
    "FeedContractReport",
    "FuelMarginalCostProxy",
    "GERCConfig",
    "GridIndiaScraper",
    "GujaratOABiddingSimulator",
    "GujaratWeatherClient",
    "IEXMarketSnapshotScraper",
    "IEXPriceForecaster",
    "IndianHolidayCalendar",
    "OAMode",
    "ScraperValidationError",
    "load_iex_dataset",
    "run_seasonal_ablation_gate",
]
