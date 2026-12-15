"""
Multi-Node Indian Weather & NWP Forecast Integration via Open-Meteo API.
------------------------------------------------------------------------
Fetches historical D-1 NWP forecasts (Open-Meteo Previous Runs API) and live 7-day
forecast hourly meteorological signals across 5 strategic Indian grid nodes:
  1. kutch_re       (23.83°N, 69.73°E) - Khavda / Kutch Ultra-Mega RE Park (Solar, 100m Wind, Cloud)
  2. ahmedabad_load (23.02°N, 72.57°E) - Gujarat GIDC Industrial Load Corridor (weight 0.15)
  3. delhi_load     (28.61°N, 77.21°E) - Northern Region Load Hub (weight 0.35)
  4. mumbai_load    (19.08°N, 72.88°E) - Western Region Load Hub (weight 0.30)
  5. chennai_load   (13.08°N, 80.27°E) - Southern Region Load Hub (weight 0.20)

Design guarantees:
- Historical backtests prioritize Open-Meteo's Previous Runs API (`*_previous_day1`)
  so realistic D-1 NWP forecast error is reflected instead of hindsight reanalysis.
- Sparse gaps in Previous Runs are filled from Open-Meteo Archive API or node-specific
  climatological physics models.
- Every row's weather enrichment and climatological fallback depends ONLY on that
  row's own timestamp (`Date`, `Hour_Int`/`Hour_Float`), ensuring zero future lookahead.
"""

from __future__ import annotations

import os
from typing import Dict, Any, Tuple, List
import numpy as np
import pandas as pd
import requests


class GujaratWeatherClient:
    """
    Fetches, caches, and merges multi-node NWP weather & RE generation signals
    onto 15-minute IEX time blocks without lookahead leakage.
    """

    PREVIOUS_RUNS_API_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
    ARCHIVE_API_URL = "https://archive-api.open-meteo.com/v1/archive"
    FORECAST_API_URL = "https://api.open-meteo.com/v1/forecast"

    # Primary Gujarat coordinates (kept as class attributes for backward compatibility)
    RE_HUB_LAT = 23.83
    RE_HUB_LON = 69.73
    LOAD_HUB_LAT = 23.02
    LOAD_HUB_LON = 72.57

    WEATHER_NODES: Dict[str, Dict[str, Any]] = {
        "kutch_re": {
            "lat": 23.83,
            "lon": 69.73,
            "role": "re_hub",
            "national_weight": 0.00,
        },
        "ahmedabad_load": {
            "lat": 23.02,
            "lon": 72.57,
            "role": "gujarat_load_hub",
            "national_weight": 0.15,
        },
        "delhi_load": {
            "lat": 28.61,
            "lon": 77.21,
            "role": "pan_india_load",
            "national_weight": 0.35,
        },
        "mumbai_load": {
            "lat": 19.08,
            "lon": 72.88,
            "role": "pan_india_load",
            "national_weight": 0.30,
        },
        "chennai_load": {
            "lat": 13.08,
            "lon": 80.27,
            "role": "pan_india_load",
            "national_weight": 0.20,
        },
    }

    # Physical climatology parameters per city (mean_temp, seasonal_amp, peak_doy_offset, diurnal_amp, base_humidity, monsoon_hum_boost, wind_base, seed)
    NODE_CLIMATOLOGY: Dict[str, Dict[str, float]] = {
        "kutch_re": {
            "mean_temp": 28.2, "seasonal_amp": 6.8, "phase_doy": 85.0,
            "diurnal_amp": 4.8, "base_hum": 42.0, "monsoon_hum": 38.0,
            "wind_base": 18.5, "monsoon_wind": 13.5, "seed": 42,
        },
        "ahmedabad_load": {
            "mean_temp": 29.0, "seasonal_amp": 7.5, "phase_doy": 82.0,
            "diurnal_amp": 5.8, "base_hum": 38.0, "monsoon_hum": 40.0,
            "wind_base": 12.0, "monsoon_wind": 6.5, "seed": 43,
        },
        "delhi_load": {
            "mean_temp": 25.5, "seasonal_amp": 10.5, "phase_doy": 88.0,
            "diurnal_amp": 6.2, "base_hum": 45.0, "monsoon_hum": 32.0,
            "wind_base": 10.5, "monsoon_wind": 3.5, "seed": 44,
        },
        "mumbai_load": {
            "mean_temp": 28.0, "seasonal_amp": 3.2, "phase_doy": 78.0,
            "diurnal_amp": 3.1, "base_hum": 66.0, "monsoon_hum": 24.0,
            "wind_base": 14.0, "monsoon_wind": 9.0, "seed": 45,
        },
        "chennai_load": {
            "mean_temp": 29.5, "seasonal_amp": 3.8, "phase_doy": 70.0,
            "diurnal_amp": 3.6, "base_hum": 64.0, "monsoon_hum": 18.0,
            "wind_base": 14.5, "monsoon_wind": 5.0, "seed": 46,
        },
    }

    BASE_VARS = [
        "Temp_C",
        "Humidity_Pct",
        "Solar_Radiation_Wm2",
        "Wind_Speed_100m_kmh",
        "Wind_Direction_100m_Deg",
        "Cloud_Cover_Pct",
    ]

    WEATHER_FEATURES = [
        "Temp_C",
        "Humidity_Pct",
        "Solar_Radiation_Wm2",
        "Wind_Speed_100m_kmh",
        "Wind_Direction_100m_Deg",
        "Wind_U_100m_kmh",
        "Wind_V_100m_kmh",
        "Cloud_Cover_Pct",
        "Cooling_Degree_Load_Index",
        "Solar_Zenith_Deg",
        "Cos_Solar_Zenith",
        "Gujarat_Solar_Gen_Index",
        "Gujarat_Wind_Gen_Index",
        "Gujarat_Total_RE_Index",
        "LoadHub_Temp_C",
        "LoadHub_Humidity_Pct",
        "LoadHub_Temp_EWMA_24h",
        "LoadHub_Temp_EWMA_72h",
        "Temp_Heatwave_Buildup",
        "National_Weighted_Temp_C",
        "National_Weighted_Humidity_Pct",
        "National_Weighted_CDH_Index",
        "National_Temp_EWMA_24h",
        "National_Temp_EWMA_72h",
        "Delhi_Temp_C",
        "Mumbai_Temp_C",
        "Chennai_Temp_C",
    ]

    def __init__(self, cache_path: str | None = None, multi_node_cache_path: str | None = None):
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.cache_path = cache_path or os.path.join(root_dir, "data", "gujarat_weather_cache.csv")
        self.multi_node_cache_path = multi_node_cache_path or os.path.join(
            root_dir, "data", "multi_node_nwp_cache.csv"
        )

    @staticmethod
    def _parse_hourly_payload(payload: Dict[str, Any], suffix: str = "") -> pd.DataFrame:
        """Parses Open-Meteo hourly JSON payload into standardized meteorological columns."""
        hourly = payload.get("hourly", {})
        if not hourly or "time" not in hourly:
            return pd.DataFrame()
        n = len(hourly["time"])
        wind_dir_raw = hourly.get(f"wind_direction_100m{suffix}")
        wind_dir = (
            pd.to_numeric(wind_dir_raw, errors="coerce")
            if wind_dir_raw is not None
            else pd.Series(np.nan, index=range(n))
        )
        return pd.DataFrame(
            {
                "Timestamp": pd.to_datetime(hourly["time"]),
                "Temp_C": pd.to_numeric(hourly.get(f"temperature_2m{suffix}"), errors="coerce"),
                "Humidity_Pct": pd.to_numeric(hourly.get(f"relative_humidity_2m{suffix}"), errors="coerce"),
                "Solar_Radiation_Wm2": pd.to_numeric(hourly.get(f"shortwave_radiation{suffix}"), errors="coerce"),
                "Wind_Speed_100m_kmh": pd.to_numeric(hourly.get(f"wind_speed_100m{suffix}"), errors="coerce"),
                "Wind_Direction_100m_Deg": wind_dir,
                "Cloud_Cover_Pct": pd.to_numeric(hourly.get(f"cloud_cover{suffix}"), errors="coerce"),
            }
        ).dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)

    def fetch_historical_nwp_previous_runs(
        self,
        lat: float,
        lon: float,
        start_date: str,
        end_date: str,
        chunk_days: int = 120,
        timeout: int = 20,
    ) -> pd.DataFrame:
        """
        Queries Open-Meteo Previous Runs API (`*_previous_day1`) in date chunks to retrieve
        historical Day-1 NWP forecasts (preserving realistic forecast uncertainty).
        Fills sparse gaps with Open-Meteo Archive API if available.
        """
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
        frames: List[pd.DataFrame] = []

        cursor = start_ts
        while cursor <= end_ts:
            chunk_end = min(end_ts, cursor + pd.Timedelta(days=chunk_days - 1))
            params_nwp = {
                "latitude": lat,
                "longitude": lon,
                "start_date": str(cursor.date()),
                "end_date": str(chunk_end.date()),
                "hourly": (
                    "temperature_2m_previous_day1,"
                    "relative_humidity_2m_previous_day1,"
                    "shortwave_radiation_previous_day1,"
                    "wind_speed_100m_previous_day1,"
                    "wind_direction_100m_previous_day1,"
                    "cloud_cover_previous_day1"
                ),
                "timezone": "Asia/Kolkata",
            }
            chunk_df = pd.DataFrame()
            try:
                resp = requests.get(self.PREVIOUS_RUNS_API_URL, params=params_nwp, timeout=timeout)
                resp.raise_for_status()
                chunk_df = self._parse_hourly_payload(resp.json(), suffix="_previous_day1")
            except Exception:
                chunk_df = pd.DataFrame()

            # Fill any missing NWP gaps in this chunk via Archive API
            if chunk_df.empty or chunk_df[self.BASE_VARS].isna().any().any():
                try:
                    params_arch = {
                        "latitude": lat,
                        "longitude": lon,
                        "start_date": str(cursor.date()),
                        "end_date": str(chunk_end.date()),
                        "hourly": "temperature_2m,relative_humidity_2m,shortwave_radiation,wind_speed_100m,wind_direction_100m,cloud_cover",
                        "timezone": "Asia/Kolkata",
                    }
                    arch_resp = requests.get(self.ARCHIVE_API_URL, params=params_arch, timeout=timeout)
                    arch_resp.raise_for_status()
                    arch_df = self._parse_hourly_payload(arch_resp.json(), suffix="")
                    if chunk_df.empty:
                        chunk_df = arch_df
                    elif not arch_df.empty:
                        chunk_df = chunk_df.set_index("Timestamp").combine_first(
                            arch_df.set_index("Timestamp")
                        ).reset_index()
                except Exception:
                    pass

            if not chunk_df.empty:
                frames.append(chunk_df)
            cursor = chunk_end + pd.Timedelta(days=1)

        if not frames:
            return pd.DataFrame(columns=["Timestamp"] + self.BASE_VARS)
        out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["Timestamp"])
        return out.sort_values("Timestamp").reset_index(drop=True)

    def fetch_historical_hourly_from_api(
        self, start_date: str = "2023-01-01", end_date: str = "2025-10-01", timeout: int = 20
    ) -> pd.DataFrame:
        """
        Backward-compatible wrapper: fetches Kutch RE Hub historical D-1 NWP forecasts
        (with Archive fallback) from Open-Meteo.
        """
        return self.fetch_historical_nwp_previous_runs(
            lat=self.RE_HUB_LAT,
            lon=self.RE_HUB_LON,
            start_date=start_date,
            end_date=end_date,
            timeout=timeout,
        )

    def fetch_live_7day_forecast(self, timeout: int = 12) -> pd.DataFrame:
        """
        Queries Open-Meteo Forecast API for the next 7 days across all 5 Indian nodes
        and returns the enriched hourly DataFrame ready for Stage A / Stage B inference.
        """
        node_frames: Dict[str, pd.DataFrame] = {}
        for node_name, meta in self.WEATHER_NODES.items():
            params = {
                "latitude": meta["lat"],
                "longitude": meta["lon"],
                "hourly": "temperature_2m,relative_humidity_2m,shortwave_radiation,wind_speed_100m,wind_direction_100m,cloud_cover",
                "forecast_days": 7,
                "timezone": "Asia/Kolkata",
            }
            resp = requests.get(self.FORECAST_API_URL, params=params, timeout=timeout)
            resp.raise_for_status()
            node_frames[node_name] = self._parse_hourly_payload(resp.json(), suffix="")

        base = node_frames["kutch_re"][["Timestamp"]].copy()
        for node_name, ndf in node_frames.items():
            renamed = ndf.rename(columns={c: f"{node_name}__{c}" for c in self.BASE_VARS})
            base = pd.merge(base, renamed, on="Timestamp", how="left")
        return self._add_derived_energy_indices(base)

    @classmethod
    def generate_node_climatological_weather(
        cls, dates_and_hours: pd.DataFrame, node_name: str = "kutch_re"
    ) -> pd.DataFrame:
        """
        Deterministic per-row climatological physics model for a given Indian weather node.
        Strictly pointwise in time: output at row `t` depends ONLY on `Date[t]` and `Hour_Float[t]`.
        """
        cfg = cls.NODE_CLIMATOLOGY.get(node_name, cls.NODE_CLIMATOLOGY["kutch_re"])
        df = dates_and_hours[["Date", "Hour_Float"]].copy()
        doy = df["Date"].dt.day_of_year.to_numpy(dtype=float)
        hr = df["Hour_Float"].to_numpy(dtype=float)

        # Deterministic hash per (Date, Hour_Float) so row-order shuffling / future poisoning cannot change row `t`
        row_keys = (df["Date"].astype("int64") // 10**9).to_numpy() + np.round(hr * 4).astype("int64")
        pseudo_u = np.sin(row_keys * 12.9898 + cfg["seed"] * 78.233) * 43758.5453
        det_noise = (pseudo_u - np.floor(pseudo_u)) * 2.0 - 1.0  # bounded [-1, 1]

        seasonal_temp = cfg["mean_temp"] + cfg["seasonal_amp"] * np.sin(
            2 * np.pi * (doy - cfg["phase_doy"]) / 365.25
        )
        diurnal_temp = -cfg["diurnal_amp"] * np.cos(2 * np.pi * (hr - 3.5) / 24.0)
        df["Temp_C"] = np.round(seasonal_temp + diurnal_temp + 0.9 * det_noise, 2)

        # Monsoon peak (Jun-Sep for West/North; shifted later for Chennai NE monsoon)
        monsoon_center = 305.0 if node_name == "chennai_load" else 210.0
        is_monsoon = np.exp(-0.5 * ((doy - monsoon_center) / 38.0) ** 2)
        df["Cloud_Cover_Pct"] = np.clip(
            np.round(15.0 + 60.0 * is_monsoon + 8.0 * det_noise, 1), 0.0, 100.0
        )
        df["Humidity_Pct"] = np.clip(
            np.round(
                cfg["base_hum"] + cfg["monsoon_hum"] * is_monsoon - 1.1 * diurnal_temp + 3.5 * det_noise,
                1,
            ),
            15.0,
            98.0,
        )

        solar_angle = np.maximum(0.0, np.sin(np.pi * (hr - 6.25) / 12.25))
        solar_angle = np.where((hr >= 6.25) & (hr <= 18.5), solar_angle, 0.0)
        seasonal_solar = 920.0 + 110.0 * np.sin(2 * np.pi * (doy - 80.0) / 365.25)
        cloud_attenuation = 1.0 - 0.55 * (df["Cloud_Cover_Pct"].to_numpy() / 100.0)
        df["Solar_Radiation_Wm2"] = np.round(
            np.maximum(0.0, seasonal_solar * (solar_angle ** 1.35) * cloud_attenuation), 1
        )

        monsoon_wind = cfg["monsoon_wind"] * np.exp(-0.5 * ((doy - 195.0) / 45.0) ** 2)
        diurnal_wind = 4.2 * np.sin(2 * np.pi * (hr - 11.0) / 24.0)
        df["Wind_Speed_100m_kmh"] = np.clip(
            np.round(cfg["wind_base"] + monsoon_wind + diurnal_wind + 2.2 * det_noise, 2),
            4.0,
            65.0,
        )
        # Seasonal monsoon wind direction (SW ~235° in summer/monsoon, NE ~45° in winter)
        sw_weight = np.exp(-0.5 * ((doy - 195.0) / 55.0) ** 2)
        base_dir = 45.0 + 190.0 * sw_weight
        df["Wind_Direction_100m_Deg"] = np.round((base_dir + 18.0 * det_noise) % 360.0, 1)
        return df[
            [
                "Temp_C",
                "Humidity_Pct",
                "Solar_Radiation_Wm2",
                "Wind_Speed_100m_kmh",
                "Wind_Direction_100m_Deg",
                "Cloud_Cover_Pct",
            ]
        ]

    @staticmethod
    def _compute_solar_zenith(dates: pd.Series, hours_float: pd.Series, lat_deg: float = 23.4, lon_deg: float = 71.15) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes astronomical solar zenith angle (degrees) and cos(zenith) for Gujarat
        accounting for solar declination, equation of time, and IST meridian offset (82.5°E).
        """
        doy = pd.to_datetime(dates).dt.day_of_year.to_numpy(dtype=float)
        hr = hours_float.to_numpy(dtype=float)

        gamma = 2.0 * np.pi / 365.0 * (doy - 1.0 + (hr - 12.0) / 24.0)
        decl = (
            0.006918
            - 0.399912 * np.cos(gamma)
            + 0.070257 * np.sin(gamma)
            - 0.006758 * np.cos(2.0 * gamma)
            + 0.000907 * np.sin(2.0 * gamma)
            - 0.002697 * np.cos(3.0 * gamma)
            + 0.001480 * np.sin(3.0 * gamma)
        )
        eq_time_min = 229.18 * (
            0.000075
            + 0.001868 * np.cos(gamma)
            - 0.032077 * np.sin(gamma)
            - 0.014615 * np.cos(2.0 * gamma)
            - 0.040849 * np.sin(2.0 * gamma)
        )
        # IST is UTC+5:30 -> standard meridian 82.5°E
        solar_time_min = hr * 60.0 + eq_time_min + 4.0 * (lon_deg - 82.5)
        hour_angle_rad = np.deg2rad((solar_time_min / 4.0) - 180.0)
        lat_rad = np.deg2rad(lat_deg)

        cos_zenith = np.clip(
            np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.cos(hour_angle_rad),
            -1.0,
            1.0,
        )
        zenith_deg = np.rad2deg(np.arccos(cos_zenith))
        return np.round(zenith_deg, 2), np.round(np.maximum(0.0, cos_zenith), 4)

    @staticmethod
    def generate_climatological_weather(dates_and_hours: pd.DataFrame) -> pd.DataFrame:
        """Backward-compatible wrapper returning Kutch RE Hub climatological weather."""
        return GujaratWeatherClient.generate_node_climatological_weather(dates_and_hours, node_name="kutch_re")

    @classmethod
    def _add_derived_energy_indices(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes physical power market signals from multi-node meteorology:
          - Gujarat RE supply indices (`Solar_Radiation_Wm2`, `Wind_Speed_100m_kmh`,
            `Wind_U_100m_kmh`, `Wind_V_100m_kmh`, `Solar_Zenith_Deg`, `Cos_Solar_Zenith`,
            `Gujarat_*_Index`) anchored at Kutch RE Hub (`kutch_re`).
          - Gujarat load indices (`Temp_C`, `Humidity_Pct`, `Cooling_Degree_Load_Index`,
            `LoadHub_Temp_EWMA_24h`, `LoadHub_Temp_EWMA_72h`, `Temp_Heatwave_Buildup`)
            anchored at Ahmedabad GIDC Load Hub (`ahmedabad_load`).
          - Pan-India weighted demand weather (`National_Weighted_*`, `National_Temp_EWMA_*`)
            combining Delhi (0.35), Mumbai (0.30), Chennai (0.20), and Ahmedabad (0.15).
        """
        out = df.copy()

        # Map primary columns cleanly (supporting both multi-node prefixed and legacy single-node inputs)
        def _col(node: str, var: str) -> pd.Series:
            pref = f"{node}__{var}"
            if pref in out.columns:
                return out[pref]
            return out[var]

        re_solar = _col("kutch_re", "Solar_Radiation_Wm2")
        re_wind = _col("kutch_re", "Wind_Speed_100m_kmh")
        re_wind_dir = _col("kutch_re", "Wind_Direction_100m_Deg")
        re_cloud = _col("kutch_re", "Cloud_Cover_Pct")

        load_temp = _col("ahmedabad_load", "Temp_C")
        load_hum = _col("ahmedabad_load", "Humidity_Pct")

        out["Solar_Radiation_Wm2"] = re_solar
        out["Wind_Speed_100m_kmh"] = re_wind
        out["Wind_Direction_100m_Deg"] = re_wind_dir
        wind_rad = np.deg2rad(re_wind_dir.to_numpy(dtype=float))
        out["Wind_U_100m_kmh"] = np.round(-re_wind.to_numpy(dtype=float) * np.sin(wind_rad), 3)
        out["Wind_V_100m_kmh"] = np.round(-re_wind.to_numpy(dtype=float) * np.cos(wind_rad), 3)
        out["Cloud_Cover_Pct"] = re_cloud
        out["Temp_C"] = load_temp
        out["Humidity_Pct"] = load_hum
        out["LoadHub_Temp_C"] = load_temp
        out["LoadHub_Humidity_Pct"] = load_hum

        if "Date" in out.columns and "Hour_Float" in out.columns:
            zenith_deg, cos_zenith = cls._compute_solar_zenith(out["Date"], out["Hour_Float"])
        else:
            ts = pd.to_datetime(out["Timestamp"])
            zenith_deg, cos_zenith = cls._compute_solar_zenith(
                ts.dt.normalize(), ts.dt.hour + ts.dt.minute / 60.0
            )
        out["Solar_Zenith_Deg"] = zenith_deg
        out["Cos_Solar_Zenith"] = cos_zenith

        out["Cooling_Degree_Load_Index"] = np.round(
            np.maximum(0.0, load_temp - 24.0) + 0.04 * np.maximum(0.0, load_hum - 60.0),
            3,
        )
        out["Gujarat_Solar_Gen_Index"] = np.round(np.clip(re_solar / 950.0, 0.0, 1.0), 4)
        w_norm = np.clip((re_wind - 11.0) / (42.0 - 11.0), 0.0, 1.0)
        out["Gujarat_Wind_Gen_Index"] = np.round(w_norm ** 2.2, 4)
        out["Gujarat_Total_RE_Index"] = np.round(
            0.55 * out["Gujarat_Solar_Gen_Index"] + 0.45 * out["Gujarat_Wind_Gen_Index"], 4
        )

        # Pan-India Load-Weighted Weather Composite
        nat_temp = np.zeros(len(out), dtype=float)
        nat_hum = np.zeros(len(out), dtype=float)
        nat_cdh = np.zeros(len(out), dtype=float)
        for node_name, meta in cls.WEATHER_NODES.items():
            w = float(meta["national_weight"])
            if w <= 0.0:
                continue
            t_node = _col(node_name, "Temp_C").to_numpy(dtype=float)
            h_node = _col(node_name, "Humidity_Pct").to_numpy(dtype=float)
            nat_temp += w * t_node
            nat_hum += w * h_node
            nat_cdh += w * (np.maximum(0.0, t_node - 24.0) + 0.04 * np.maximum(0.0, h_node - 60.0))

        out["National_Weighted_Temp_C"] = np.round(nat_temp, 2)
        out["National_Weighted_Humidity_Pct"] = np.round(nat_hum, 2)
        out["National_Weighted_CDH_Index"] = np.round(nat_cdh, 3)

        # Strictly causal backward-looking 24h (96 blocks) and 72h (288 blocks) thermal inertia EWMAs
        out["LoadHub_Temp_EWMA_24h"] = np.round(
            out["LoadHub_Temp_C"].ewm(span=96, adjust=False).mean(), 2
        )
        out["LoadHub_Temp_EWMA_72h"] = np.round(
            out["LoadHub_Temp_C"].ewm(span=288, adjust=False).mean(), 2
        )
        out["Temp_Heatwave_Buildup"] = np.round(
            out["LoadHub_Temp_C"] - out["LoadHub_Temp_EWMA_72h"], 2
        )
        out["National_Temp_EWMA_24h"] = np.round(
            out["National_Weighted_Temp_C"].ewm(span=96, adjust=False).mean(), 2
        )
        out["National_Temp_EWMA_72h"] = np.round(
            out["National_Weighted_Temp_C"].ewm(span=288, adjust=False).mean(), 2
        )

        out["Delhi_Temp_C"] = _col("delhi_load", "Temp_C")
        out["Mumbai_Temp_C"] = _col("mumbai_load", "Temp_C")
        out["Chennai_Temp_C"] = _col("chennai_load", "Temp_C")
        return out

    def _load_cached_multi_node(self) -> pd.DataFrame | None:
        if os.path.exists(self.multi_node_cache_path):
            try:
                cached = pd.read_csv(self.multi_node_cache_path)
                cached["Timestamp"] = pd.to_datetime(cached["Timestamp"])
                return cached
            except Exception:
                return None
        return None

    def _load_cached_kutch(self) -> pd.DataFrame | None:
        if os.path.exists(self.cache_path):
            try:
                cached = pd.read_csv(self.cache_path)
                cached["Timestamp"] = pd.to_datetime(cached["Timestamp"])
                return cached
            except Exception:
                return None
        return None

    def enrich_iex_dataframe(
        self, iex_df: pd.DataFrame, use_live_api: bool = True
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Merges 15-minute multi-node NWP weather & RE indices onto the synchronized IEX dataset.
        Priority per node:
          1. Local multi-node NWP cache (`data/multi_node_nwp_cache.csv`)
          2. For `kutch_re`, legacy cache (`data/gujarat_weather_cache.csv`)
          3. Live Open-Meteo Previous Runs NWP API (`*_previous_day1`) + Archive fallback if `use_live_api=True`
          4. Deterministic per-row node climatological physics fallback
        """
        df = iex_df.copy()
        if "Date" not in df.columns and "Timestamp" in df.columns:
            df["Date"] = pd.to_datetime(df["Timestamp"]).dt.normalize()
        if "Hour_Float" not in df.columns and "Timestamp" in df.columns:
            ts = pd.to_datetime(df["Timestamp"])
            df["Hour_Float"] = ts.dt.hour + ts.dt.minute / 60.0

        df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
        df["Hour_Int"] = df["Hour_Float"].astype(int)

        start_date = str(df["Date"].min().date())
        end_date = str(df["Date"].max().date())

        multi_cache = self._load_cached_multi_node()
        kutch_cache = self._load_cached_kutch()

        node_sources: Dict[str, str] = {}
        merged = df.copy()

        for node_name, meta in self.WEATHER_NODES.items():
            node_hourly = None
            pref_cols = {c: f"{node_name}__{c}" for c in self.BASE_VARS}

            # 1. Check multi-node cache
            if multi_cache is not None and all(v in multi_cache.columns for v in pref_cols.values()):
                node_hourly = multi_cache[["Timestamp"] + list(pref_cols.values())].rename(
                    columns={v: k for k, v in pref_cols.items()}
                )
                node_sources[node_name] = "cached_multi_node_nwp_csv"

            # 2. Check legacy Kutch cache (supports 5-col legacy CSV; Wind_Direction filled via climatology)
            legacy_kutch_cols = ["Temp_C", "Humidity_Pct", "Solar_Radiation_Wm2", "Wind_Speed_100m_kmh", "Cloud_Cover_Pct"]
            if node_hourly is None and node_name == "kutch_re" and kutch_cache is not None:
                if all(c in kutch_cache.columns for c in legacy_kutch_cols):
                    node_hourly = kutch_cache[["Timestamp"] + legacy_kutch_cols].copy()
                    if "Wind_Direction_100m_Deg" in kutch_cache.columns:
                        node_hourly["Wind_Direction_100m_Deg"] = kutch_cache["Wind_Direction_100m_Deg"]
                    else:
                        node_hourly["Wind_Direction_100m_Deg"] = np.nan
                    node_sources[node_name] = "cached_kutch_open_meteo_csv"

            # 3. Query Open-Meteo Previous Runs NWP API if enabled
            if node_hourly is None and use_live_api:
                fetched = self.fetch_historical_nwp_previous_runs(
                    lat=meta["lat"],
                    lon=meta["lon"],
                    start_date=start_date,
                    end_date=end_date,
                    timeout=15,
                )
                if not fetched.empty and not fetched[self.BASE_VARS].isna().all().all():
                    node_hourly = fetched
                    node_sources[node_name] = "open_meteo_previous_runs_nwp_api"

            # Merge node hourly data onto 15-min grid (strictly by Date + Hour_Int)
            if node_hourly is not None and not node_hourly.empty:
                nh = node_hourly.copy()
                nh["Date"] = pd.to_datetime(nh["Timestamp"]).dt.normalize()
                nh["Hour_Int"] = pd.to_datetime(nh["Timestamp"]).dt.hour
                nh = nh.drop_duplicates(subset=["Date", "Hour_Int"])
                nh = nh[["Date", "Hour_Int"] + self.BASE_VARS].rename(columns=pref_cols)
                merged = pd.merge(merged, nh, on=["Date", "Hour_Int"], how="left")
            else:
                for col in pref_cols.values():
                    merged[col] = np.nan
                node_sources[node_name] = "multi_node_climatological_physics_fallback"

            # Fill any missing rows strictly from that node's pointwise climatology
            missing_mask = merged[list(pref_cols.values())].isna().any(axis=1)
            if missing_mask.any():
                clim = self.generate_node_climatological_weather(
                    merged.loc[missing_mask, ["Date", "Hour_Float"]], node_name=node_name
                )
                for raw_col, pref_col in pref_cols.items():
                    col_missing = missing_mask & merged[pref_col].isna()
                    if col_missing.any():
                        clim_series = pd.Series(clim[raw_col].to_numpy(), index=clim.index)
                        merged.loc[col_missing, pref_col] = clim_series.loc[col_missing]

        merged = merged.drop(columns=["Hour_Int"])
        enriched = self._add_derived_energy_indices(merged)

        unique_sources = sorted(set(node_sources.values()))
        summary_source = unique_sources[0] if len(unique_sources) == 1 else "hybrid_cached_nwp_plus_climatology"
        metadata = {
            "weather_source": summary_source,
            "node_sources": node_sources,
            "re_hub_coordinates": f"{self.RE_HUB_LAT}N, {self.RE_HUB_LON}E (Khavda/Kutch RE Park)",
            "load_hub_coordinates": f"{self.LOAD_HUB_LAT}N, {self.LOAD_HUB_LON}E (Ahmedabad GIDC)",
            "pan_india_nodes": [k for k, v in self.WEATHER_NODES.items() if v["national_weight"] > 0],
            "avg_temp_c": round(float(enriched["Temp_C"].mean()), 2),
            "avg_national_temp_c": round(float(enriched["National_Weighted_Temp_C"].mean()), 2),
            "avg_solar_wm2": round(float(enriched["Solar_Radiation_Wm2"].mean()), 1),
            "avg_wind_100m_kmh": round(float(enriched["Wind_Speed_100m_kmh"].mean()), 2),
            "features_added": self.WEATHER_FEATURES,
        }
        return enriched, metadata
