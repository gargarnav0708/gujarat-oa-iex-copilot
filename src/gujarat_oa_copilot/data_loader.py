"""
Data Loading & Chaos-Resilient Preprocessing Module for IEXInsiderMCP Market Records.
------------------------------------------------------------------------------------
Parses 15-minute blocks across DAM, RTM, and GDAM markets, sanitizes malformed rows,
normalizes timezone-aware / DST-transition / leap-day timestamps onto naive IST
(`Asia/Kolkata`) calendar intervals, and reindexes onto a continuous 15-minute grid.
"""

from __future__ import annotations

import os
import pandas as pd


_PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_CSV_PATHS = [
    os.path.join(_PACKAGE_ROOT, "data", "IEX_Market_Data.csv"),
    os.path.join(_PACKAGE_ROOT, "IEXInsiderMCP", "IEX_Market_Data.csv"),
    os.path.join(os.getcwd(), "data", "IEX_Market_Data.csv"),
    os.path.join(os.getcwd(), "IEXInsiderMCP", "IEX_Market_Data.csv"),
]

VALID_MARKET_TYPES = {"DAM", "GDAM", "RTM"}


def resolve_data_path(csv_path: str | None = None) -> str:
    """Finds the IEX_Market_Data.csv file from user argument or standard locations."""
    if csv_path and os.path.exists(csv_path):
        return csv_path
    for candidate in DEFAULT_CSV_PATHS:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        "Could not locate IEX_Market_Data.csv. Please place it in ./data/ or ./IEXInsiderMCP/ "
        "or pass --data-path /path/to/IEX_Market_Data.csv."
    )


def _parse_dates_to_ist_naive(date_series: pd.Series) -> pd.Series:
    """
    Parses arbitrary ISO/local/tz-aware date strings cleanly to IST (`Asia/Kolkata`)
    naive normalized midnight dates, gracefully handling mixed timezones, DST-offset
    strings, and leap days.
    """
    try:
        parsed = pd.to_datetime(date_series, errors="coerce", format="mixed")
        if getattr(parsed.dt, "tz", None) is not None:
            parsed = parsed.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        return parsed.dt.normalize()
    except ValueError:
        def _convert_single(val: object) -> pd.Timestamp:
            if pd.isna(val):
                return pd.NaT
            try:
                ts = pd.Timestamp(val)
                if ts.tzinfo is not None:
                    ts = ts.tz_convert("Asia/Kolkata").tz_localize(None)
                return ts.normalize()
            except Exception:
                return pd.NaT

        return pd.to_datetime(date_series.map(_convert_single), errors="coerce")


def parse_iex_dataframe(raw_df: pd.DataFrame, reindex_calendar: bool = True) -> pd.DataFrame:
    """
    Sanitizes raw IEX market rows (filtering malformed strings, out-of-bounds corrupted
    prices/volumes, invalid time blocks, duplicate records, and tz/DST edge cases) and
    pivots into a continuous 15-minute calendar grid.
    """
    required_cols = [
        "TYPE",
        "Date",
        "Time_Block",
        "IEX_Demand (GW)",
        "IEX_Supply (GW)",
        "MCP (Rs./kWh)",
        "MCV (GW)",
    ]
    missing = [c for c in required_cols if c not in raw_df.columns]
    if missing:
        raise ValueError(f"IEX DataFrame missing required columns: {missing}")

    df = raw_df[required_cols].copy()
    df["TYPE"] = df["TYPE"].astype(str).str.strip().str.upper()
    df = df[df["TYPE"].isin(VALID_MARKET_TYPES)].copy()

    for num_col in ["IEX_Demand (GW)", "IEX_Supply (GW)", "MCP (Rs./kWh)", "MCV (GW)"]:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    # Reject physically impossible or corrupted price/volume spikes (IEX regulatory cap <= Rs. 20/kWh)
    df.loc[(df["MCP (Rs./kWh)"] < 0.0) | (df["MCP (Rs./kWh)"] > 20.0), "MCP (Rs./kWh)"] = pd.NA
    for vol_col in ["IEX_Demand (GW)", "IEX_Supply (GW)", "MCV (GW)"]:
        df.loc[(df[vol_col] < 0.0) | (df[vol_col] > 200.0), vol_col] = pd.NA

    df["Date"] = _parse_dates_to_ist_naive(df["Date"])
    df = df.dropna(subset=["Date", "Time_Block", "MCP (Rs./kWh)"]).copy()

    time_parts = df["Time_Block"].astype(str).str.strip().str.split(":", expand=True)
    if time_parts.shape[1] < 2:
        raise ValueError("IEX Time_Block column contains no valid HH:MM records.")

    hrs = pd.to_numeric(time_parts[0], errors="coerce")
    mins = pd.to_numeric(time_parts[1].astype(str).str.slice(0, 2), errors="coerce")
    df["Hour_Float"] = hrs + (mins / 60.0)
    df = df.dropna(subset=["Hour_Float"]).copy()
    df = df[(df["Hour_Float"] >= 0.0) & (df["Hour_Float"] < 24.0)].copy()

    df["Block_Index"] = (df["Hour_Float"] * 4).round().astype(int) + 1
    df = df[(df["Block_Index"] >= 1) & (df["Block_Index"] <= 96)].copy()
    if df.empty:
        raise ValueError("No valid IEX market rows remained after sanitization.")

    df["Timestamp"] = df["Date"] + pd.to_timedelta((df["Block_Index"] - 1) * 15, unit="min")

    piv = df.pivot_table(
        index="Timestamp",
        columns="TYPE",
        values=["MCP (Rs./kWh)", "IEX_Demand (GW)", "IEX_Supply (GW)", "MCV (GW)"],
        aggfunc="mean",
    )
    piv.columns = [f"{col[1]}_{col[0].split(' ')[0]}" for col in piv.columns]
    piv = piv.sort_index()

    if reindex_calendar and not piv.empty:
        full_index = pd.date_range(
            start=piv.index.min(),
            end=piv.index.max(),
            freq="15min",
            name="Timestamp",
        )
        piv = piv.reindex(full_index)

    piv = piv.reset_index()
    piv["Date"] = piv["Timestamp"].dt.normalize()
    piv["Hour_Float"] = piv["Timestamp"].dt.hour + piv["Timestamp"].dt.minute / 60.0
    piv["Block_Index"] = (piv["Hour_Float"] * 4).round().astype(int) + 1

    lead_cols = ["Timestamp", "Date", "Block_Index", "Hour_Float"]
    other_cols = [c for c in piv.columns if c not in lead_cols]
    return piv[lead_cols + other_cols]


def load_iex_dataset(csv_path: str | None = None, reindex_calendar: bool = True) -> pd.DataFrame:
    """
    Loads IEX_Market_Data.csv (289,214 records across DAM, RTM, GDAM), sanitizes
    malformed records, pivots into synchronized 15-minute blocks, and optionally
    reindexes onto a complete, continuous 15-minute calendar grid.
    """
    resolved_path = resolve_data_path(csv_path)
    raw_df = pd.read_csv(resolved_path, low_memory=False)
    return parse_iex_dataframe(raw_df, reindex_calendar=reindex_calendar)
