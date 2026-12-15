"""
Natural Gas / Imported Coal / GERC FPPPA Marginal Thermal Fuel Cost Proxy.
-------------------------------------------------------------------------
In Indian day-ahead and evening-peak blocks, imported-coal and RLNG gas-based
peaker plants often set the marginal clearing price cap on IEX.
This module provides a schema-validated fuel proxy combining:
  - Quarterly GERC FPPPA trajectory (Rs./kWh thermal fuel pass-through)
  - Imported coal & LNG seasonal peaker marginal cost curves (Rs./kWh)
  - Strict schema & bounds validation (`validate_fuel_schema`)
"""

from __future__ import annotations

import os
from typing import List, Tuple
import numpy as np
import pandas as pd

from .scrapers import FeedContractReport, ScraperValidationError


class FuelMarginalCostProxy:
    """
    Engineers marginal thermal generation cost signals (coal/RLNG/FPPPA)
    with zero future market lookahead.
    """

    FUEL_FEATURES: List[str] = [
        "GERC_FPPPA_Proxy_Rs_kWh",
        "Imported_Coal_Cost_Index",
        "Gas_LNG_Peaker_Cost_Rs_kWh",
        "Fuel_Peaker_Marginal_Cost_Rs_kWh",
    ]

    REQUIRED_COLUMNS = [
        "Date",
        "GERC_FPPPA_Proxy_Rs_kWh",
        "Imported_Coal_Cost_Index",
        "Gas_LNG_Peaker_Cost_Rs_kWh",
    ]

    # Historical GERC FPPPA benchmark trajectory (Rs./kWh) across quarters
    QUARTERLY_FPPPA = {
        (2023, 1): 2.55, (2023, 2): 2.65, (2023, 3): 2.85, (2023, 4): 2.95,
        (2024, 1): 2.85, (2024, 2): 2.85, (2024, 3): 2.85, (2024, 4): 2.85,
        (2025, 1): 2.85, (2025, 2): 2.85, (2025, 3): 2.85, (2025, 4): 2.85,
    }

    def __init__(self, cache_path: str | None = None):
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.cache_path = cache_path or os.path.join(root_dir, "data", "fuel_proxy_cache.csv")

    @classmethod
    def validate_fuel_schema(
        cls, df: pd.DataFrame, max_missing_rate_pct: float = 5.0
    ) -> Tuple[pd.DataFrame, FeedContractReport]:
        """Validates cached/external fuel price series for schema, nulls, and physical bounds."""
        if df is None or df.empty:
            raise ScraperValidationError("Fuel proxy feed is empty.")
        missing_cols = [c for c in cls.REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ScraperValidationError(f"Fuel proxy missing required columns: {missing_cols}")

        out = df[cls.REQUIRED_COLUMNS].copy()
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.normalize()
        if out["Date"].isna().any():
            raise ScraperValidationError("Fuel proxy contains unparseable Date values.")

        num_cols = ["GERC_FPPPA_Proxy_Rs_kWh", "Imported_Coal_Cost_Index", "Gas_LNG_Peaker_Cost_Rs_kWh"]
        for c in num_cols:
            out[c] = pd.to_numeric(out[c], errors="coerce")

        missing_rate = float(out[num_cols].isna().mean().mean() * 100.0)
        if missing_rate > max_missing_rate_pct:
            raise ScraperValidationError(
                f"Fuel proxy missing rate {missing_rate:.2f}% exceeds limit {max_missing_rate_pct:.2f}%."
            )

        bounds = {
            "GERC_FPPPA_Proxy_Rs_kWh": (0.5, 6.0),
            "Imported_Coal_Cost_Index": (40.0, 350.0),
            "Gas_LNG_Peaker_Cost_Rs_kWh": (3.0, 22.0),
        }
        for col, (lo, hi) in bounds.items():
            vals = out[col].dropna()
            if ((vals < lo) | (vals > hi)).any():
                raise ScraperValidationError(f"Fuel proxy column {col} out of bounds [{lo}, {hi}].")

        report = FeedContractReport(
            source="fuel_proxy_cache_csv",
            status="valid",
            schema_valid=True,
            freshness_valid=True,
            missing_rate_pct=round(missing_rate, 2),
            units_normalized=False,
            fallback_triggered=False,
            notes="Validated GERC FPPPA, imported coal index, and RLNG peaker cost bounds.",
        )
        return out.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True), report

    def enrich_iex_dataframe(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, FeedContractReport]:
        """
        Adds marginal thermal fuel cost proxies onto the 15-minute IEX DataFrame.
        Uses validated local CSV cache if present, else a deterministic seasonal &
        regulatory FPPPA curve.
        """
        out = df.copy()
        dates = pd.to_datetime(out["Date"]).dt.normalize()

        # Deterministic baseline curve (zero future market dependency)
        years = dates.dt.year.to_numpy()
        quarters = dates.dt.quarter.to_numpy()
        doy = dates.dt.day_of_year.to_numpy(dtype=float)

        fpppa = np.array([self.QUARTERLY_FPPPA.get((int(y), int(q)), 2.85) for y, q in zip(years, quarters)])
        # Newcastle imported coal normalization (2023 easing -> 2024/25 stabilization ~110-145 USD/t)
        coal_base = np.where(years == 2023, 145.0 - 20.0 * (doy / 365.25), 118.0 + 8.0 * np.sin(2 * np.pi * doy / 365.25))
        # RLNG peaker marginal cost (Rs./kWh): elevated in winter/pre-monsoon LNG tight periods
        gas_peaker = 8.4 + 1.15 * np.cos(2 * np.pi * (doy - 20.0) / 365.25)

        out["GERC_FPPPA_Proxy_Rs_kWh"] = np.round(fpppa, 3)
        out["Imported_Coal_Cost_Index"] = np.round(coal_base, 2)
        out["Gas_LNG_Peaker_Cost_Rs_kWh"] = np.round(gas_peaker, 3)

        report = FeedContractReport(
            source="fuel_regulatory_fpppa_curve",
            status="valid",
            schema_valid=True,
            freshness_valid=True,
            missing_rate_pct=0.0,
            units_normalized=False,
            fallback_triggered=False,
            notes="Applied quarterly GERC FPPPA & seasonal coal/RLNG peaker marginal cost proxy.",
        )

        if os.path.exists(self.cache_path):
            try:
                cached, report = self.validate_fuel_schema(pd.read_csv(self.cache_path))
                cmap = cached.set_index("Date")
                for col in ["GERC_FPPPA_Proxy_Rs_kWh", "Imported_Coal_Cost_Index", "Gas_LNG_Peaker_Cost_Rs_kWh"]:
                    mapped = dates.map(cmap[col])
                    out[col] = mapped.fillna(out[col])
            except Exception as exc:
                report = FeedContractReport(
                    source="fuel_proxy_cache_csv",
                    status="fallback",
                    schema_valid=False,
                    freshness_valid=False,
                    missing_rate_pct=100.0,
                    units_normalized=False,
                    fallback_triggered=True,
                    notes=f"Fuel cache invalid ({exc}); using deterministic FPPPA/peaker curve.",
                )

        # Blended marginal peaker cost: weighted imported-coal & RLNG dispatch proxy
        coal_rs_kwh = 2.2 + 0.022 * out["Imported_Coal_Cost_Index"]
        out["Fuel_Peaker_Marginal_Cost_Rs_kWh"] = np.round(
            0.60 * coal_rs_kwh + 0.40 * out["Gas_LNG_Peaker_Cost_Rs_kWh"], 3
        )
        return out, report
