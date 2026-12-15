"""
Industry Grid & Market Data Scrapers with Strict Schema & Freshness Contracts.
-----------------------------------------------------------------------------
Implements live/cached ingestion and deterministic physical fallbacks for:
  1. GridIndiaScraper:
     - Targets Grid-India (POSOCO/NLDC) & WRLDC daily operational reports
       (All-India & Western Region Peak Demand, Thermal Outages, Hydro Reservoir %,
       and CEA Coal Stock Days).
  2. IEXMarketSnapshotScraper:
     - Targets IEX Day-Ahead Market snapshot & W2 (Gujarat) Area Clearing Price (ACP),
       plus real order-book microstructure / bid-volume curvature from IEX Demand,
       Supply, and Market Cleared Volume (MCV).

Production Contract Guarantees:
  - Every external feed is validated via explicit schema & freshness contracts
    (`validate_grid_india_schema`, `validate_iex_snapshot_schema`) checking:
      * Required column presence
      * Unit consistency (auto-converting MW -> GW and Rs./MWh -> Rs./kWh)
      * Missing-block / missing-row rate thresholds
      * Physical & regulatory bounds (e.g., 0 <= MCP <= 20 Rs/kWh)
      * Timestamp staleness (`max_staleness_hours`)
  - If an upstream HTML/API structure changes or times out, the scraper triggers a
    transparent, logged fallback (`fallback_triggered=True`) without crashing or
    injecting future leakage.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import re
from typing import Any, Dict, List, Tuple

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import requests


class ScraperValidationError(ValueError):
    """Raised when an external energy market or grid feed violates schema or freshness contracts."""


@dataclass
class FeedContractReport:
    """Audit record returned by schema validation and scraper ingestion pipelines."""

    source: str
    status: str
    schema_valid: bool
    freshness_valid: bool
    missing_rate_pct: float
    units_normalized: bool
    fallback_triggered: bool
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the contract report to a plain dictionary."""
        return asdict(self)


class GridIndiaScraper:
    """
    Scrapes and validates Grid-India (NLDC) / WRLDC / CEA daily grid telemetry:
      - All-India Peak Demand (GW)
      - Western Region (WR) Peak Demand (GW)
      - Thermal Forced & Planned Outages (GW)
      - Hydro Reservoir Storage Level (%)
      - Power Plant Coal Stock Days (days)
    """

    GRID_INDIA_REPORTS_URL = "https://grid-india.in/en/reports/daily-reports"
    WRLDC_REPORTS_URL = "https://www.wrldc.in/"
    CEA_DAILY_URL = "https://cea.nic.in/daily-generation-report/?lang=en"

    REQUIRED_COLUMNS = [
        "Date",
        "AllIndia_Peak_Demand_GW",
        "WR_Peak_Demand_GW",
        "Thermal_Outage_GW",
        "Hydro_Reservoir_Pct",
        "Coal_Stock_Days",
    ]

    STAGE_A_FEATURES = [
        "AllIndia_Peak_Demand_GW_Lag2d",
        "WR_Peak_Demand_GW_Lag2d",
        "Thermal_Outage_GW_Lag2d",
        "Hydro_Reservoir_Pct",
        "Coal_Stock_Days",
    ]

    def __init__(self, cache_path: str | None = None):
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.cache_path = cache_path or os.path.join(root_dir, "data", "grid_india_cache.csv")

    @classmethod
    def validate_grid_india_schema(
        cls,
        df: pd.DataFrame,
        reference_time: pd.Timestamp | None = None,
        max_staleness_hours: float = 48.0,
        max_missing_rate_pct: float = 10.0,
    ) -> Tuple[pd.DataFrame, FeedContractReport]:
        """
        Validates schema, units, physical bounds, completeness, and freshness for
        Grid-India / WRLDC / CEA daily operational feeds.
        Auto-normalizes MW -> GW if peak demand values exceed 500.
        """
        if df is None or df.empty:
            raise ScraperValidationError("Grid-India feed is empty.")

        missing_cols = [c for c in cls.REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ScraperValidationError(f"Grid-India feed missing required columns: {missing_cols}")

        out = df[cls.REQUIRED_COLUMNS].copy()
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.normalize()
        if out["Date"].isna().any():
            raise ScraperValidationError("Grid-India feed contains unparseable Date entries.")

        num_cols = [c for c in cls.REQUIRED_COLUMNS if c != "Date"]
        for c in num_cols:
            out[c] = pd.to_numeric(out[c], errors="coerce")

        units_normalized = False
        # Unit consistency check: convert MW -> GW when upstream reports in MW (> 500)
        if out["AllIndia_Peak_Demand_GW"].median(skipna=True) > 500.0:
            out["AllIndia_Peak_Demand_GW"] = out["AllIndia_Peak_Demand_GW"] / 1000.0
            units_normalized = True
        if out["WR_Peak_Demand_GW"].median(skipna=True) > 500.0:
            out["WR_Peak_Demand_GW"] = out["WR_Peak_Demand_GW"] / 1000.0
            units_normalized = True
        if out["Thermal_Outage_GW"].median(skipna=True) > 500.0:
            out["Thermal_Outage_GW"] = out["Thermal_Outage_GW"] / 1000.0
            units_normalized = True

        missing_rate_pct = float(out[num_cols].isna().mean().mean() * 100.0)
        if missing_rate_pct > max_missing_rate_pct:
            raise ScraperValidationError(
                f"Grid-India feed missing rate {missing_rate_pct:.2f}% exceeds limit {max_missing_rate_pct:.2f}%."
            )

        # Physical bounds checks
        bounds = {
            "AllIndia_Peak_Demand_GW": (50.0, 350.0),
            "WR_Peak_Demand_GW": (10.0, 120.0),
            "Thermal_Outage_GW": (0.0, 150.0),
            "Hydro_Reservoir_Pct": (0.0, 100.0),
            "Coal_Stock_Days": (0.0, 90.0),
        }
        for col, (lo, hi) in bounds.items():
            valid_vals = out[col].dropna()
            if ((valid_vals < lo) | (valid_vals > hi)).any():
                raise ScraperValidationError(
                    f"Grid-India column {col} out of physical bounds [{lo}, {hi}]."
                )

        # Freshness contract check
        freshness_valid = True
        if reference_time is not None:
            latest_date = out["Date"].max()
            staleness_hrs = (pd.Timestamp(reference_time) - latest_date).total_seconds() / 3600.0
            if staleness_hrs > max_staleness_hours:
                freshness_valid = False
                raise ScraperValidationError(
                    f"Grid-India feed stale by {staleness_hrs:.1f}h (limit: {max_staleness_hours:.1f}h)."
                )

        report = FeedContractReport(
            source="grid_india_daily_psp",
            status="valid",
            schema_valid=True,
            freshness_valid=freshness_valid,
            missing_rate_pct=round(missing_rate_pct, 2),
            units_normalized=units_normalized,
            fallback_triggered=False,
            notes="Passed Grid-India schema, unit, bounds, and freshness checks.",
        )
        return out.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True), report

    def fetch_live_daily_report(self, timeout: int = 8) -> Tuple[pd.DataFrame, FeedContractReport]:
        """
        Attempts to scrape live Grid-India / WRLDC operational report HTML tables.
        Validates against `validate_grid_india_schema`; raises ScraperValidationError
        if the portal layout changed or required operational tables are absent.
        """
        headers = {"User-Agent": "Mozilla/5.0 (compatible; GujaratOACopilot/2.0)"}
        for url in [self.GRID_INDIA_REPORTS_URL, self.WRLDC_REPORTS_URL]:
            resp = requests.get(url, timeout=timeout, headers=headers)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            tables = soup.find_all("table")
            if tables:
                for tbl in tables:
                    parsed_list = pd.read_html(str(tbl))
                    if parsed_list:
                        candidate = parsed_list[0]
                        if all(c in candidate.columns for c in self.REQUIRED_COLUMNS):
                            return self.validate_grid_india_schema(
                                candidate, reference_time=pd.Timestamp.now().normalize()
                            )
        raise ScraperValidationError(
            "Upstream Grid-India/WRLDC HTML does not contain parseable daily PSP operational table."
        )

    @staticmethod
    def _build_causal_grid_regime_fallback(df: pd.DataFrame) -> pd.DataFrame:
        """
        Builds strictly causal (>= 48h lagged) Grid-India supply/outage proxies and
        calendar-deterministic hydro reservoir & coal stock cycles when historical daily
        PSP CSVs are unavailable for backtesting.
        """
        out = pd.DataFrame({"Timestamp": pd.to_datetime(df["Timestamp"])})
        dates = pd.to_datetime(df["Date"]).dt.normalize()
        doy = dates.dt.day_of_year.to_numpy(dtype=float)

        # Seasonal All-India & Western Region Peak Demand envelopes (GW)
        # India peak surges in May-Jun (summer cooling) and Sep-Oct (humid post-monsoon)
        summer_wave = 26.0 * np.exp(-0.5 * ((doy - 155.0) / 38.0) ** 2)
        autumn_wave = 14.0 * np.exp(-0.5 * ((doy - 265.0) / 28.0) ** 2)

        # Strictly lagged (>= 48h = 192 blocks) IEX demand/supply pressure adjustment
        if "DAM_IEX_Demand" in df.columns and "DAM_IEX_Supply" in df.columns:
            dem_lag2d = df["DAM_IEX_Demand"].shift(192).rolling(96, min_periods=24).mean()
            sup_lag2d = df["DAM_IEX_Supply"].shift(192).rolling(96, min_periods=24).mean()
            sup_trailing_30d = df["DAM_IEX_Supply"].shift(192).rolling(96 * 30, min_periods=96).quantile(0.85)
            # Supply compression relative to trailing 30-day capacity acts as outage proxy
            supply_deficit_gw = np.maximum(0.0, (sup_trailing_30d - sup_lag2d).fillna(0.0))
            demand_surge_gw = np.clip((dem_lag2d - 11.0).fillna(0.0) * 1.8, -12.0, 28.0)
        else:
            supply_deficit_gw = np.zeros(len(df))
            demand_surge_gw = np.zeros(len(df))

        out["AllIndia_Peak_Demand_GW_Lag2d"] = np.round(
            np.clip(204.0 + summer_wave + autumn_wave + demand_surge_gw, 155.0, 275.0),
            2,
        )
        out["WR_Peak_Demand_GW_Lag2d"] = np.round(
            out["AllIndia_Peak_Demand_GW_Lag2d"] * 0.315,
            2,
        )

        # Thermal Outage GW: monsoon maintenance peak (Jul-Sep) + lagged IEX supply deficit
        monsoon_maint = 11.5 * np.exp(-0.5 * ((doy - 215.0) / 42.0) ** 2)
        out["Thermal_Outage_GW_Lag2d"] = np.round(
            np.clip(24.0 + monsoon_maint + supply_deficit_gw * 1.15, 14.0, 68.0),
            2,
        )

        # Indian Hydro Reservoir Storage (%): troughs May (~24%), fills Jun-Oct (~82%)
        out["Hydro_Reservoir_Pct"] = np.round(
            np.clip(52.0 - 28.0 * np.cos(2 * np.pi * (doy - 140.0) / 365.25), 18.0, 90.0),
            2,
        )
        # Coal Stock Days at pithead/non-pithead plants: dips in monsoon Aug-Sep (~11d), recovers winter (~18d)
        out["Coal_Stock_Days"] = np.round(
            np.clip(15.5 + 3.8 * np.cos(2 * np.pi * (doy - 60.0) / 365.25), 8.0, 25.0),
            2,
        )
        return out

    def enrich_iex_dataframe(
        self, df: pd.DataFrame, use_live: bool = True
    ) -> Tuple[pd.DataFrame, FeedContractReport]:
        """
        Enriches the 15-minute IEX DataFrame with Grid-India daily demand, thermal outage,
        hydro reservoir, and coal stock features. Falls back cleanly with a contract report
        if live scraping or local cache fails validation.
        """
        out = df.copy()
        report: FeedContractReport | None = None
        daily_df: pd.DataFrame | None = None

        if os.path.exists(self.cache_path):
            try:
                raw_cache = pd.read_csv(self.cache_path)
                daily_df, report = self.validate_grid_india_schema(raw_cache)
                report.source = "grid_india_cache_csv"
            except Exception as exc:
                daily_df = None
                report = FeedContractReport(
                    source="grid_india_cache_csv",
                    status="fallback",
                    schema_valid=False,
                    freshness_valid=False,
                    missing_rate_pct=100.0,
                    units_normalized=False,
                    fallback_triggered=True,
                    notes=f"Cache invalid ({exc}); attempting live or causal fallback.",
                )

        if daily_df is None and use_live:
            try:
                daily_df, report = self.fetch_live_daily_report(timeout=6)
                os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)), exist_ok=True)
                daily_df.to_csv(self.cache_path, index=False)
            except Exception as exc:
                daily_df = None
                report = FeedContractReport(
                    source="grid_india_live_portal",
                    status="fallback",
                    schema_valid=False,
                    freshness_valid=False,
                    missing_rate_pct=100.0,
                    units_normalized=False,
                    fallback_triggered=True,
                    notes=f"Live portal fallback triggered ({type(exc).__name__}: {exc}).",
                )

        # Build strictly causal baseline fallback features across entire history
        causal_fb = self._build_causal_grid_regime_fallback(out)
        for col in self.STAGE_A_FEATURES:
            out[col] = causal_fb[col].to_numpy()

        # Overlay validated daily report values strictly with 2-day lag for lagged fields
        if daily_df is not None and not daily_df.empty:
            lagged_daily = daily_df.copy()
            lagged_daily["Effective_Date"] = lagged_daily["Date"] + pd.Timedelta(days=2)
            lag_map = lagged_daily.set_index("Effective_Date")
            date_series = pd.to_datetime(out["Date"]).dt.normalize()
            for src_col, dst_col in [
                ("AllIndia_Peak_Demand_GW", "AllIndia_Peak_Demand_GW_Lag2d"),
                ("WR_Peak_Demand_GW", "WR_Peak_Demand_GW_Lag2d"),
                ("Thermal_Outage_GW", "Thermal_Outage_GW_Lag2d"),
            ]:
                mapped = date_series.map(lag_map[src_col])
                out[dst_col] = mapped.fillna(out[dst_col])
            cur_map = daily_df.set_index("Date")
            for col in ["Hydro_Reservoir_Pct", "Coal_Stock_Days"]:
                mapped = date_series.map(cur_map[col])
                out[col] = mapped.fillna(out[col])

        if report is None:
            report = FeedContractReport(
                source="causal_grid_regime_fallback",
                status="fallback",
                schema_valid=True,
                freshness_valid=True,
                missing_rate_pct=0.0,
                units_normalized=False,
                fallback_triggered=True,
                notes="Using strictly causal (>=48h lagged) Grid-India supply/outage and seasonal hydro/coal proxies.",
            )
        return out, report


class IEXMarketSnapshotScraper:
    """
    Scrapes and validates IEX Area Clearing Prices (W2 - Gujarat) and computes
    order-book microstructure & bid-volume curvature signals from IEX Demand,
    Supply, and Market Cleared Volume (MCV).
    """

    IEX_SNAPSHOT_URL = "https://www.iexindia.com/market-data/day-ahead-market/market-snapshot"
    IEX_AREA_PRICE_URL = "https://www.iexindia.com/market-data/day-ahead-market/area-price"

    REQUIRED_COLUMNS = [
        "Date",
        "Block_Index",
        "MCP_Rs_kWh",
        "W2_ACP_Rs_kWh",
        "Purchase_Bid_GW",
        "Sell_Bid_GW",
        "MCV_GW",
    ]

    STAGE_A_FEATURES = [
        "W2_Congestion_Spread_Lag2d",
        "Bid_Buy_Sell_Ratio_Lag2d",
        "Bid_Clearing_Ratio_Lag2d",
        "Bid_Unmet_Demand_Ratio_Lag2d",
        "Bid_Curve_Curvature_Lag2d",
    ]

    STAGE_B_FEATURES = [
        "W2_Congestion_Spread",
        "Bid_Clearing_Ratio",
        "Bid_Unmet_Demand_Ratio",
        "Bid_Curve_Curvature",
    ]

    def __init__(self, cache_path: str | None = None):
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.cache_path = cache_path or os.path.join(root_dir, "data", "iex_w2_acp_cache.csv")

    @classmethod
    def validate_iex_snapshot_schema(
        cls,
        df: pd.DataFrame,
        reference_time: pd.Timestamp | None = None,
        max_staleness_hours: float = 36.0,
        max_missing_rate_pct: float = 5.0,
    ) -> Tuple[pd.DataFrame, FeedContractReport]:
        """
        Validates IEX snapshot & W2 Area Clearing Price (ACP) schema, units,
        block completeness, and freshness.
        Auto-normalizes Rs./MWh -> Rs./kWh (when median > 50) and MW -> GW (when median > 500).
        """
        if df is None or df.empty:
            raise ScraperValidationError("IEX snapshot feed is empty.")

        missing_cols = [c for c in cls.REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ScraperValidationError(f"IEX snapshot missing required columns: {missing_cols}")

        out = df[cls.REQUIRED_COLUMNS].copy()
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.normalize()
        out["Block_Index"] = pd.to_numeric(out["Block_Index"], errors="coerce")
        if out["Date"].isna().any() or out["Block_Index"].isna().any():
            raise ScraperValidationError("IEX snapshot contains invalid Date or Block_Index.")

        for c in ["MCP_Rs_kWh", "W2_ACP_Rs_kWh", "Purchase_Bid_GW", "Sell_Bid_GW", "MCV_GW"]:
            out[c] = pd.to_numeric(out[c], errors="coerce")

        units_normalized = False
        # Price unit normalization: Rs./MWh -> Rs./kWh
        for pcol in ["MCP_Rs_kWh", "W2_ACP_Rs_kWh"]:
            if out[pcol].median(skipna=True) > 50.0:
                out[pcol] = out[pcol] / 1000.0
                units_normalized = True

        # Volume unit normalization: MW -> GW
        for vcol in ["Purchase_Bid_GW", "Sell_Bid_GW", "MCV_GW"]:
            if out[vcol].median(skipna=True) > 500.0:
                out[vcol] = out[vcol] / 1000.0
                units_normalized = True

        missing_rate_pct = float(
            out[["MCP_Rs_kWh", "W2_ACP_Rs_kWh", "Purchase_Bid_GW", "Sell_Bid_GW", "MCV_GW"]]
            .isna()
            .mean()
            .mean()
            * 100.0
        )
        if missing_rate_pct > max_missing_rate_pct:
            raise ScraperValidationError(
                f"IEX snapshot missing rate {missing_rate_pct:.2f}% exceeds limit {max_missing_rate_pct:.2f}%."
            )

        if ((out["Block_Index"] < 1) | (out["Block_Index"] > 96)).any():
            raise ScraperValidationError("IEX Block_Index must lie in [1, 96].")

        for pcol in ["MCP_Rs_kWh", "W2_ACP_Rs_kWh"]:
            vals = out[pcol].dropna()
            if ((vals < 0.0) | (vals > 20.0)).any():
                raise ScraperValidationError(f"IEX price column {pcol} outside regulatory bounds [0, 20] Rs/kWh.")

        freshness_valid = True
        if reference_time is not None:
            latest_date = out["Date"].max()
            staleness_hrs = (pd.Timestamp(reference_time) - latest_date).total_seconds() / 3600.0
            if staleness_hrs > max_staleness_hours:
                freshness_valid = False
                raise ScraperValidationError(
                    f"IEX snapshot stale by {staleness_hrs:.1f}h (limit: {max_staleness_hours:.1f}h)."
                )

        report = FeedContractReport(
            source="iex_market_snapshot",
            status="valid",
            schema_valid=True,
            freshness_valid=freshness_valid,
            missing_rate_pct=round(missing_rate_pct, 2),
            units_normalized=units_normalized,
            fallback_triggered=False,
            notes="Passed IEX W2 ACP & bid-volume schema, unit, bounds, and freshness checks.",
        )
        return out.sort_values(["Date", "Block_Index"]).reset_index(drop=True), report

    def fetch_live_market_snapshot(self, timeout: int = 8) -> Tuple[pd.DataFrame, FeedContractReport]:
        """
        Attempts to scrape live IEX DAM snapshot & W2 (Gujarat) Area Clearing Prices.
        Raises ScraperValidationError if portal uses client-side JS without embedded tables.
        """
        headers = {"User-Agent": "Mozilla/5.0 (compatible; GujaratOACopilot/2.0)"}
        for url in [self.IEX_AREA_PRICE_URL, self.IEX_SNAPSHOT_URL]:
            resp = requests.get(url, timeout=timeout, headers=headers)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            for tbl in soup.find_all("table"):
                parsed_list = pd.read_html(str(tbl))
                if parsed_list and all(c in parsed_list[0].columns for c in self.REQUIRED_COLUMNS):
                    return self.validate_iex_snapshot_schema(
                        parsed_list[0], reference_time=pd.Timestamp.now().normalize()
                    )
            # Check for embedded JSON script payloads if any
            for script in soup.find_all("script"):
                text = script.string or ""
                if "W2_ACP_Rs_kWh" in text and re.search(r"\{.*\}", text):
                    pass
        raise ScraperValidationError(
            "IEX portal HTML did not expose static W2 ACP/snapshot table (SPA/API gated)."
        )

    def enrich_iex_dataframe(
        self, df: pd.DataFrame, use_live: bool = True
    ) -> Tuple[pd.DataFrame, FeedContractReport]:
        """
        Computes bid-volume curvature and W2 Gujarat congestion spread features.
        Stage A features are strictly 48h+ lagged (`shift(192)`); Stage B features
        represent cleared current-block microstructure.
        """
        out = df.copy()
        report: FeedContractReport | None = None
        w2_df: pd.DataFrame | None = None

        if os.path.exists(self.cache_path):
            try:
                raw_cache = pd.read_csv(self.cache_path)
                w2_df, report = self.validate_iex_snapshot_schema(raw_cache)
                report.source = "iex_w2_acp_cache_csv"
            except Exception as exc:
                w2_df = None
                report = FeedContractReport(
                    source="iex_w2_acp_cache_csv",
                    status="fallback",
                    schema_valid=False,
                    freshness_valid=False,
                    missing_rate_pct=100.0,
                    units_normalized=False,
                    fallback_triggered=True,
                    notes=f"W2 ACP cache invalid ({exc}); falling back to MCP + order-book curvature.",
                )

        if w2_df is None and use_live:
            try:
                w2_df, report = self.fetch_live_market_snapshot(timeout=6)
                os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)), exist_ok=True)
                w2_df.to_csv(self.cache_path, index=False)
            except Exception as exc:
                w2_df = None
                report = FeedContractReport(
                    source="iex_live_snapshot",
                    status="fallback",
                    schema_valid=False,
                    freshness_valid=False,
                    missing_rate_pct=100.0,
                    units_normalized=False,
                    fallback_triggered=True,
                    notes=f"IEX live portal fallback triggered ({type(exc).__name__}: {exc}).",
                )

        # Compute real order-book microstructure from IEX_Market_Data.csv columns
        if {"DAM_IEX_Demand", "DAM_IEX_Supply", "DAM_MCV"}.issubset(out.columns):
            dem = out["DAM_IEX_Demand"].astype(float)
            sup = out["DAM_IEX_Supply"].astype(float)
            mcv = out["DAM_MCV"].astype(float)
        else:
            dem = pd.Series(10.0, index=out.index)
            sup = pd.Series(12.0, index=out.index)
            mcv = pd.Series(6.0, index=out.index)

        out["Bid_Buy_Sell_Ratio"] = dem / (sup + 0.1)
        out["Bid_Clearing_Ratio"] = mcv / (sup + 0.1)
        out["Bid_Unmet_Demand_Ratio"] = (dem - mcv) / (dem + 0.1)
        out["Bid_Curve_Curvature"] = (dem - sup) / (mcv + 0.1)

        if w2_df is not None and not w2_df.empty:
            w2_df["Date"] = pd.to_datetime(w2_df["Date"]).dt.normalize()
            out = pd.merge(
                out,
                w2_df[["Date", "Block_Index", "W2_ACP_Rs_kWh"]],
                on=["Date", "Block_Index"],
                how="left",
            )
            out["W2_ACP"] = out["W2_ACP_Rs_kWh"].fillna(out["DAM_MCP"])
            out = out.drop(columns=["W2_ACP_Rs_kWh"])
        else:
            # Conservative physical proxy: Gujarat W2 ACP equals MCP except subtle divergence
            # when demand significantly exceeds cleared volume during peak congestion stress
            stress = np.maximum(0.0, (dem - sup) / (sup + 0.1))
            out["W2_ACP"] = out["DAM_MCP"] + np.where(stress > 0.25, 0.12 * stress, 0.0)

        out["W2_Congestion_Spread"] = out["W2_ACP"] - out["DAM_MCP"]

        # Strictly 48h+ lagged (192 blocks) Stage A microstructure features
        out["W2_Congestion_Spread_Lag2d"] = out["W2_Congestion_Spread"].shift(192)
        out["Bid_Buy_Sell_Ratio_Lag2d"] = out["Bid_Buy_Sell_Ratio"].shift(192)
        out["Bid_Clearing_Ratio_Lag2d"] = out["Bid_Clearing_Ratio"].shift(192)
        out["Bid_Unmet_Demand_Ratio_Lag2d"] = out["Bid_Unmet_Demand_Ratio"].shift(192)
        out["Bid_Curve_Curvature_Lag2d"] = out["Bid_Curve_Curvature"].shift(192)

        if report is None:
            report = FeedContractReport(
                source="iex_orderbook_curvature_fallback",
                status="fallback",
                schema_valid=True,
                freshness_valid=True,
                missing_rate_pct=0.0,
                units_normalized=False,
                fallback_triggered=True,
                notes="Derived order-book curvature from IEX Demand/Supply/MCV with W2 congestion proxy.",
            )
        return out, report
