"""
AI Forecasting Layer: Strict Two-Stage Causal Multi-Quantile XGBoost Forecasters.
--------------------------------------------------------------------------------
Models the real IEX auction clock without lookahead leakage:
  - Stage A (Pre-DAM Gate Closure, D-1 11:00 AM IST):
      Predicts DAM (P25/P50/P75), GDAM (P25/P50/P75), and Expected RTM (P50)
      using ONLY calendar/NWP forecasts and historical lags settled prior to D-1 11:00 AM.
      Current-day DAM_MCP, GDAM_MCP, DAM_IEX_Demand, and DAM_IEX_Supply are strictly forbidden.
  - Stage B (Intraday RTM, T-1.5h before delivery across 48 two-block RTM sessions):
      Predicts RTM_MCP (P50) using cleared DAM/GDAM market results + session-aligned
      realized intraday RTM lags (t-6 / t-7, t-8 / t-9, t-12 / t-13).
"""

from __future__ import annotations

from typing import Dict, Any, Tuple, List, Set
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_pinball_loss, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


class IEXPriceForecaster:
    """
    Trains, tunes, and evaluates Stage A (Pre-DAM/GDAM) and Stage B (Intraday RTM)
    quantile regression models on a continuous 15-minute calendar grid.
    """

    BASE_STAGE_A_FEATURES = [
        "Block_Index",
        "Hour_Float",
        "DayOfWeek",
        "Month",
        "IsWeekend",
        "Sin_Hour",
        "Cos_Hour",
        "Sin_DOY",
        "Cos_DOY",
        "DAM_MCP_Lag2d",
        "DAM_MCP_Lag3d",
        "DAM_MCP_Lag7d",
        "RTM_MCP_Lag2d",
        "RTM_MCP_Lag3d",
        "RTM_MCP_Lag7d",
        "RTM_MCP_Lag1d_Settled",
        "DAM_Demand_Lag2d",
        "DAM_Supply_Lag2d",
        "Demand_Supply_Ratio_Lag2d",
        "Demand_Supply_Ratio_Lag7d",
        "DAM_MCP_Roll7d_Block",
        "DAM_MCP_Roll7d_Std",
        "RTM_MCP_Roll7d_Block_Lag2d",
    ]

    OPTIONAL_GDAM_STAGE_A_FEATURES = [
        "GDAM_MCP_Lag2d",
        "GDAM_MCP_Lag3d",
        "GDAM_MCP_Lag7d",
        "GDAM_MCP_Roll7d_Block",
    ]

    # Backward-compatible alias
    BASE_DAM_FEATURES = BASE_STAGE_A_FEATURES

    # Features strictly forbidden in Stage A (not settled by D-1 11:00 AM IST)
    FORBIDDEN_STAGE_A_FEATURES: Set[str] = {
        "DAM_MCP",
        "GDAM_MCP",
        "RTM_MCP",
        "W2_ACP",
        "W2_Congestion_Spread",
        "Bid_Buy_Sell_Ratio",
        "Bid_Clearing_Ratio",
        "Bid_Unmet_Demand_Ratio",
        "Bid_Curve_Curvature",
        "DAM_IEX_Demand",
        "DAM_IEX_Supply",
        "GDAM_IEX_Demand",
        "GDAM_IEX_Supply",
        "RTM_IEX_Demand",
        "RTM_IEX_Supply",
        "DAM_MCV",
        "GDAM_MCV",
        "RTM_MCV",
        "RTM_MCP_Roll7d_Block_Lag1d",
        "RTM_MCP_Intraday_Lag6",
        "RTM_MCP_Intraday_Lag8",
        "RTM_MCP_Intraday_Lag12",
        "RTM_Intraday_Roll2h_Mean",
        "RTM_Minus_DAM_Lag6",
    }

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

    CALENDAR_FEATURES = [
        "Is_National_Holiday",
        "Is_Gujarat_Holiday",
        "Is_Any_Holiday",
        "Is_Pre_Holiday",
        "Is_Post_Holiday",
        "Is_Bridge_Day",
        "Is_Diwali_Industrial_Shutdown",
    ]

    GRID_INDIA_STAGE_A_FEATURES = [
        "AllIndia_Peak_Demand_GW_Lag2d",
        "WR_Peak_Demand_GW_Lag2d",
        "Thermal_Outage_GW_Lag2d",
        "Hydro_Reservoir_Pct",
        "Coal_Stock_Days",
    ]

    IEX_MICROSTRUCTURE_STAGE_A_FEATURES = [
        "W2_Congestion_Spread_Lag2d",
        "Bid_Buy_Sell_Ratio_Lag2d",
        "Bid_Clearing_Ratio_Lag2d",
        "Bid_Unmet_Demand_Ratio_Lag2d",
        "Bid_Curve_Curvature_Lag2d",
    ]

    FUEL_STAGE_A_FEATURES = [
        "GERC_FPPPA_Proxy_Rs_kWh",
        "Imported_Coal_Cost_Index",
        "Gas_LNG_Peaker_Cost_Rs_kWh",
        "Fuel_Peaker_Marginal_Cost_Rs_kWh",
    ]

    STAGE_B_INTRADAY_FEATURES = [
        "DAM_MCP",
        "DAM_IEX_Demand",
        "DAM_IEX_Supply",
        "W2_Congestion_Spread",
        "Bid_Clearing_Ratio",
        "Bid_Unmet_Demand_Ratio",
        "Bid_Curve_Curvature",
        "RTM_MCP_Roll7d_Block_Lag1d",
        "RTM_MCP_Intraday_Lag6",
        "RTM_MCP_Intraday_Lag8",
        "RTM_MCP_Intraday_Lag12",
        "RTM_Intraday_Roll2h_Mean",
        "RTM_Minus_DAM_Lag6",
    ]

    SEQ_LAG_DAYS = list(range(2, 9))

    DEFAULT_PARAMS = {
        "n_estimators": 225,
        "max_depth": 6,
        "learning_rate": 0.049,
        "min_child_weight": 10,
        "subsample": 0.72,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.1675,
        "reg_lambda": 9.9729,
    }

    def __init__(self, params: Dict[str, Any] | None = None):
        """Initializes Stage A (DAM/GDAM/RTM) and Stage B (Intraday RTM) XGBoost models."""
        cfg = {**self.DEFAULT_PARAMS, **(params or {})}
        self.best_params: Dict[str, Any] = cfg
        self.tuning_history: List[Dict[str, Any]] = []
        self._init_models(cfg)
        self.active_stage_a_features: List[str] = []
        self.active_stage_a_rtm_features: List[str] = []
        self.active_stage_b_rtm_features: List[str] = []
        self.active_dam_features: List[str] = []
        self.active_rtm_features: List[str] = []
        self.has_gdam: bool = False
        self.dam_prob_forecaster: Any = None
        self.gdam_prob_forecaster: Any = None

    def _init_models(self, cfg: Dict[str, Any]) -> None:
        """Instantiates fresh XGBRegressor objects for Stage A quantiles and Stage B RTM."""
        common = {
            "n_estimators": int(cfg.get("n_estimators", 280)),
            "max_depth": int(cfg.get("max_depth", 6)),
            "learning_rate": float(cfg.get("learning_rate", 0.045)),
            "min_child_weight": int(cfg.get("min_child_weight", 25)),
            "subsample": float(cfg.get("subsample", 0.85)),
            "colsample_bytree": float(cfg.get("colsample_bytree", 0.85)),
            "reg_alpha": float(cfg.get("reg_alpha", 0.1)),
            "reg_lambda": float(cfg.get("reg_lambda", 1.5)),
            "random_state": 42,
            "n_jobs": -1,
        }
        # Stage A: DAM Quantiles
        self.model_dam_p25 = xgb.XGBRegressor(**common, objective="reg:quantileerror", quantile_alpha=0.25)
        self.model_dam_p50 = xgb.XGBRegressor(**common, objective="reg:absoluteerror")
        self.model_dam_p75 = xgb.XGBRegressor(**common, objective="reg:quantileerror", quantile_alpha=0.75)

        # Stage A: GDAM Quantiles (Green Day-Ahead Market)
        self.model_gdam_p25 = xgb.XGBRegressor(**common, objective="reg:quantileerror", quantile_alpha=0.25)
        self.model_gdam_p50 = xgb.XGBRegressor(**common, objective="reg:absoluteerror")
        self.model_gdam_p75 = xgb.XGBRegressor(**common, objective="reg:quantileerror", quantile_alpha=0.75)

        # Stage A: Pre-DAM Expected RTM (uses strictly Stage A features)
        self.model_stage_a_rtm_p50 = xgb.XGBRegressor(**common, objective="reg:absoluteerror")

        # Stage B: Intraday RTM (T-1.5h before delivery across 48 two-block sessions)
        self.model_stage_b_rtm_p50 = xgb.XGBRegressor(**common, objective="reg:absoluteerror")
        self.model_rtm_p50 = self.model_stage_b_rtm_p50

    @staticmethod
    def _ensure_timestamp_and_continuity(df: pd.DataFrame) -> pd.DataFrame:
        """
        Ensures `Timestamp` exists, sorts chronologically, and asserts a gap-free
        15-minute calendar grid so `.shift()` corresponds to exact clock intervals.
        """
        data = df.copy()
        if "Timestamp" not in data.columns:
            data["Date"] = pd.to_datetime(data["Date"]).dt.normalize()
            data["Timestamp"] = data["Date"] + pd.to_timedelta(
                (data["Block_Index"].astype(int) - 1) * 15, unit="min"
            )
        else:
            data["Timestamp"] = pd.to_datetime(data["Timestamp"])
            if "Date" not in data.columns:
                data["Date"] = data["Timestamp"].dt.normalize()
            if "Hour_Float" not in data.columns:
                data["Hour_Float"] = data["Timestamp"].dt.hour + data["Timestamp"].dt.minute / 60.0
            if "Block_Index" not in data.columns:
                data["Block_Index"] = (data["Hour_Float"] * 4).round().astype(int) + 1

        data = data.sort_values("Timestamp").reset_index(drop=True)
        diffs = data["Timestamp"].diff().dropna()
        if not diffs.empty and not diffs.eq(pd.Timedelta("15min")).all():
            raise ValueError(
                "Input DataFrame must lie on a continuous 15-minute calendar grid before feature engineering."
            )
        return data

    @classmethod
    def engineer_features(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Creates strictly causal temporal, cyclic, calendar-indexed lag, supply-demand ratio,
        and session-aligned intraday RTM features on a continuous 15-minute grid.
        """
        data = cls._ensure_timestamp_and_continuity(df)
        data["DayOfWeek"] = data["Date"].dt.day_of_week
        data["Month"] = data["Date"].dt.month
        data["IsWeekend"] = (data["DayOfWeek"] >= 5).astype(int)
        data["Sin_Hour"] = np.sin(2 * np.pi * data["Hour_Float"] / 24.0)
        data["Cos_Hour"] = np.cos(2 * np.pi * data["Hour_Float"] / 24.0)
        doy = data["Date"].dt.day_of_year.astype(float)
        data["Sin_DOY"] = np.sin(2 * np.pi * doy / 365.25)
        data["Cos_DOY"] = np.cos(2 * np.pi * doy / 365.25)

        has_demand_supply = "DAM_IEX_Demand" in data.columns and "DAM_IEX_Supply" in data.columns
        has_gdam = "GDAM_MCP" in data.columns

        # Calendar-exact daily lags (96 blocks = 24 hours on continuous 15-min grid)
        for lag_days in [2, 3, 7]:
            shift_blocks = lag_days * 96
            data[f"DAM_MCP_Lag{lag_days}d"] = data["DAM_MCP"].shift(shift_blocks)
            data[f"RTM_MCP_Lag{lag_days}d"] = data["RTM_MCP"].shift(shift_blocks)
            if has_gdam:
                data[f"GDAM_MCP_Lag{lag_days}d"] = data["GDAM_MCP"].shift(shift_blocks)
            if has_demand_supply:
                data[f"DAM_Demand_Lag{lag_days}d"] = data["DAM_IEX_Demand"].shift(shift_blocks)
                data[f"DAM_Supply_Lag{lag_days}d"] = data["DAM_IEX_Supply"].shift(shift_blocks)
                data[f"Demand_Supply_Ratio_Lag{lag_days}d"] = data[f"DAM_Demand_Lag{lag_days}d"] / (
                    data[f"DAM_Supply_Lag{lag_days}d"] + 0.1
                )
            else:
                data[f"DAM_Demand_Lag{lag_days}d"] = np.nan
                data[f"DAM_Supply_Lag{lag_days}d"] = np.nan
                data[f"Demand_Supply_Ratio_Lag{lag_days}d"] = np.nan

        # Stage A Lag1d RTM is ONLY known at D-1 11:00 AM for early-morning blocks (< 10:00 AM)
        rtm_lag1d = data["RTM_MCP"].shift(96)
        data["RTM_MCP_Lag1d_Settled"] = np.where(data["Hour_Float"] < 10.0, rtm_lag1d, np.nan)

        # Same-block 7-day rolling statistics anchored >= 48h prior (shift(2) on complete daily blocks)
        data["DAM_MCP_Roll7d_Block"] = data.groupby("Block_Index")["DAM_MCP"].transform(
            lambda x: x.shift(2).rolling(7, min_periods=3).mean()
        )
        data["DAM_MCP_Roll7d_Std"] = data.groupby("Block_Index")["DAM_MCP"].transform(
            lambda x: x.shift(2).rolling(7, min_periods=3).std()
        )
        data["RTM_MCP_Roll7d_Block_Lag2d"] = data.groupby("Block_Index")["RTM_MCP"].transform(
            lambda x: x.shift(2).rolling(7, min_periods=3).mean()
        )
        if has_gdam:
            data["GDAM_MCP_Roll7d_Block"] = data.groupby("Block_Index")["GDAM_MCP"].transform(
                lambda x: x.shift(2).rolling(7, min_periods=3).mean()
            )

        # Causal residual median baseline (days d-2..d-8) & 7-day sequence lags for Tier 3 OOF LSTM
        seq_targets = ["DAM_MCP"] + (["GDAM_MCP"] if has_gdam else [])
        for target_col in seq_targets:
            data[f"{target_col}_RollMedian7d_Block"] = data.groupby("Block_Index")[target_col].transform(
                lambda x: x.shift(2).rolling(7, min_periods=3).median()
            )
            for k in cls.SEQ_LAG_DAYS:
                data[f"{target_col}_SeqLag{k}d"] = data[target_col].shift(96 * k)

        # Stage B only: 24h-lagged same-block rolling RTM + session-aligned intraday RTM lags
        # IEX RTM runs 48 two-block sessions: (1,2), (3,4), ..., (95,96).
        # Gate closure is T-1.5h (6 blocks) before the FIRST block of the 2-block session:
        #   - odd Block_Index (1st block of session): cutoff at t - 6
        #   - even Block_Index (2nd block of session): cutoff at t - 7
        data["RTM_MCP_Roll7d_Block_Lag1d"] = data.groupby("Block_Index")["RTM_MCP"].transform(
            lambda x: x.shift(1).rolling(7, min_periods=3).mean()
        )
        is_second_block = ((data["Block_Index"] - 1) % 2) == 1
        rtm_lag6 = data["RTM_MCP"].shift(6)
        rtm_lag7 = data["RTM_MCP"].shift(7)
        data["RTM_MCP_Intraday_Lag6"] = np.where(is_second_block, rtm_lag7, rtm_lag6)

        rtm_lag8 = data["RTM_MCP"].shift(8)
        rtm_lag9 = data["RTM_MCP"].shift(9)
        data["RTM_MCP_Intraday_Lag8"] = np.where(is_second_block, rtm_lag9, rtm_lag8)

        rtm_lag12 = data["RTM_MCP"].shift(12)
        rtm_lag13 = data["RTM_MCP"].shift(13)
        data["RTM_MCP_Intraday_Lag12"] = np.where(is_second_block, rtm_lag13, rtm_lag12)

        roll2h_odd = data["RTM_MCP"].shift(6).rolling(8, min_periods=3).mean()
        roll2h_even = data["RTM_MCP"].shift(7).rolling(8, min_periods=3).mean()
        data["RTM_Intraday_Roll2h_Mean"] = np.where(is_second_block, roll2h_even, roll2h_odd)

        dam_at_cutoff = np.where(is_second_block, data["DAM_MCP"].shift(7), data["DAM_MCP"].shift(6))
        data["RTM_Minus_DAM_Lag6"] = data["RTM_MCP_Intraday_Lag6"] - dam_at_cutoff
        return data

    def _resolve_feature_sets(
        self,
        feat_df: pd.DataFrame,
        extra_features: List[str] | None = None,
        feature_override: List[str] | None = None,
    ) -> Tuple[List[str], List[str], List[str]]:
        """
        Resolves active Stage A (D-1 11:00 AM) and Stage B (T-1.5h Intraday) feature lists
        from columns present in `feat_df`, enforcing the Stage A zero-leakage contract.
        """
        if feature_override is not None:
            stage_a_feats = [c for c in feature_override if c in feat_df.columns]
        else:
            tier2_pool = (
                self.OPTIONAL_GDAM_STAGE_A_FEATURES
                + self.WEATHER_FEATURES
                + self.CALENDAR_FEATURES
                + self.GRID_INDIA_STAGE_A_FEATURES
                + self.IEX_MICROSTRUCTURE_STAGE_A_FEATURES
                + self.FUEL_STAGE_A_FEATURES
            )
            available_tier2 = [c for c in tier2_pool if c in feat_df.columns]
            extra = [c for c in (extra_features or []) if c in feat_df.columns]
            stage_a_feats = list(dict.fromkeys(self.BASE_STAGE_A_FEATURES + available_tier2 + extra))

        forbidden_overlap = set(stage_a_feats).intersection(self.FORBIDDEN_STAGE_A_FEATURES)
        if forbidden_overlap:
            raise ValueError(f"Stage A feature contract violated; forbidden features found: {sorted(forbidden_overlap)}")

        stage_a_rtm_feats = list(stage_a_feats)
        stage_b_extra = [c for c in self.STAGE_B_INTRADAY_FEATURES if c in feat_df.columns]
        if "GDAM_MCP" in feat_df.columns:
            stage_b_extra.append("GDAM_MCP")
        stage_b_rtm_feats = list(dict.fromkeys(stage_a_feats + stage_b_extra))
        return stage_a_feats, stage_a_rtm_feats, stage_b_rtm_feats

    def tune_hyperparameters(
        self,
        train_df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "DAM_MCP",
        alpha: float = 0.50,
        n_trials: int = 10,
        n_splits: int = 3,
        embargo_blocks: int = 192,
        verbose: bool = True,
    ) -> Tuple[Dict[str, Any], float]:
        """
        Finds optimal XGBoost hyperparameters using Walk-Forward TimeSeriesSplit
        with a 48-hour (192-block) embargo gap and early stopping, minimizing Pinball Loss.
        """
        X = train_df[feature_cols].values
        y = train_df[target_col].values

        val_size = min(96 * 45, max(10, len(X) // (n_splits + 2)))
        gap_size = min(embargo_blocks, max(0, (len(X) // (n_splits + 2)) - val_size))
        tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap_size, test_size=val_size)
        rng = np.random.default_rng(42)

        best_score = float("inf")
        best_params = dict(self.DEFAULT_PARAMS)
        self.tuning_history = []

        for trial in range(1, n_trials + 1):
            if trial == 1:
                candidate = {
                    "n_estimators": 500,
                    "max_depth": 6,
                    "learning_rate": 0.045,
                    "min_child_weight": 25,
                    "subsample": 0.85,
                    "colsample_bytree": 0.85,
                    "reg_alpha": 0.1,
                    "reg_lambda": 1.5,
                }
            else:
                candidate = {
                    "n_estimators": 600,
                    "max_depth": int(rng.integers(4, 9)),
                    "learning_rate": float(np.round(rng.uniform(0.02, 0.08), 3)),
                    "min_child_weight": int(rng.choice([10, 20, 35, 50, 80])),
                    "subsample": float(np.round(rng.uniform(0.65, 0.95), 2)),
                    "colsample_bytree": float(np.round(rng.uniform(0.65, 0.95), 2)),
                    "reg_alpha": float(np.round(10 ** rng.uniform(-2.0, 0.8), 4)),
                    "reg_lambda": float(np.round(10 ** rng.uniform(-0.5, 1.3), 4)),
                }

            xgb_kwargs = {
                **candidate,
                "objective": "reg:absoluteerror" if alpha == 0.50 else "reg:quantileerror",
                "early_stopping_rounds": 25,
                "random_state": 42,
                "n_jobs": -1,
            }
            if alpha != 0.50:
                xgb_kwargs["quantile_alpha"] = alpha

            fold_losses = []
            best_iters = []
            for train_idx, val_idx in tscv.split(X):
                model = xgb.XGBRegressor(**xgb_kwargs)
                model.fit(
                    X[train_idx],
                    y[train_idx],
                    eval_set=[(X[val_idx], y[val_idx])],
                    verbose=False,
                )
                preds = np.clip(model.predict(X[val_idx]), 0.1, 12.0)
                fold_losses.append(mean_pinball_loss(y[val_idx], preds, alpha=alpha))
                best_iters.append(int(getattr(model, "best_iteration", candidate["n_estimators"]) or 150))

            avg_loss = float(np.mean(fold_losses))
            opt_trees = max(80, int(np.mean(best_iters)))
            trial_record = {
                "trial": trial,
                "pinball_loss": round(avg_loss, 4),
                "optimal_n_estimators": opt_trees,
                **{k: v for k, v in candidate.items() if k != "n_estimators"},
            }
            self.tuning_history.append(trial_record)

            if avg_loss < best_score:
                best_score = avg_loss
                best_params = {**candidate, "n_estimators": opt_trees}
                if verbose:
                    print(
                        f"      [Trial {trial:02d}/{n_trials:02d}] ★ New Best CV Pinball Loss (α={alpha}): "
                        f"₹{best_score:.4f}/kWh | depth={best_params['max_depth']}, "
                        f"lr={best_params['learning_rate']}, trees={opt_trees}, "
                        f"min_child={best_params['min_child_weight']}, "
                        f"colsample={best_params['colsample_bytree']}"
                    )

        self.best_params = best_params
        self._init_models(best_params)
        return best_params, best_score

    @staticmethod
    def _enforce_non_crossing(p25: np.ndarray, p50: np.ndarray, p75: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Applies monotonic rearrangement so P25 <= P50 <= P75 holds on every 15-min block."""
        stacked = np.sort(np.vstack([p25, p50, p75]), axis=0)
        return stacked[0], stacked[1], stacked[2]

    def fit(
        self,
        df: pd.DataFrame,
        split_date: str = "2025-06-01",
        end_date: str | None = None,
        extra_features: List[str] | None = None,
        feature_override: List[str] | None = None,
        tune: bool = False,
        n_trials: int = 10,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, float | None]:
        """
        Engineers causal features on the continuous grid, splits at `split_date`,
        and trains Stage A (DAM, GDAM, StageA-RTM) and Stage B (Intraday RTM) models.
        """
        feat_df = self.engineer_features(df)
        stage_a_feats, stage_a_rtm_feats, stage_b_rtm_feats = self._resolve_feature_sets(
            feat_df, extra_features=extra_features, feature_override=feature_override
        )
        self.active_stage_a_features = stage_a_feats
        self.active_stage_a_rtm_features = stage_a_rtm_feats
        self.active_stage_b_rtm_features = stage_b_rtm_feats
        self.active_dam_features = stage_a_feats
        self.active_rtm_features = stage_b_rtm_feats
        self.has_gdam = "GDAM_MCP" in feat_df.columns

        # Note: RTM_MCP_Lag1d_Settled is intentionally NaN for blocks >= 10:00 (XGBoost handles NaNs natively)
        required_stage_a = [
            c for c in stage_a_feats if c != "RTM_MCP_Lag1d_Settled"
        ] + ["DAM_MCP", "RTM_MCP"]
        if self.has_gdam:
            required_stage_a.append("GDAM_MCP")
        required_stage_b = [
            c for c in stage_b_rtm_feats if c != "RTM_MCP_Lag1d_Settled"
        ] + ["RTM_MCP"]
        required_all = list(dict.fromkeys(required_stage_a + required_stage_b))

        clean = feat_df.dropna(subset=required_all).reset_index(drop=True)
        cutoff = pd.Timestamp(split_date)
        train_df = clean[clean["Date"] < cutoff].copy()
        test_df = clean[clean["Date"] >= cutoff].copy()
        if end_date is not None:
            test_df = test_df[test_df["Date"] <= pd.Timestamp(end_date)].copy()

        cv_pinball_loss = None
        if tune:
            _, cv_pinball_loss = self.tune_hyperparameters(
                train_df,
                feature_cols=self.active_stage_a_features,
                target_col="DAM_MCP",
                alpha=0.50,
                n_trials=n_trials,
                verbose=True,
            )

        # Stage A: DAM Quantiles
        X_train_a = train_df[self.active_stage_a_features]
        self.model_dam_p25.fit(X_train_a, train_df["DAM_MCP"])
        self.model_dam_p50.fit(X_train_a, train_df["DAM_MCP"])
        self.model_dam_p75.fit(X_train_a, train_df["DAM_MCP"])

        # Stage A: GDAM Quantiles
        if self.has_gdam:
            self.model_gdam_p25.fit(X_train_a, train_df["GDAM_MCP"])
            self.model_gdam_p50.fit(X_train_a, train_df["GDAM_MCP"])
            self.model_gdam_p75.fit(X_train_a, train_df["GDAM_MCP"])

        # Stage A: Pre-DAM Expected RTM (NO DAM_MCP today!)
        self.model_stage_a_rtm_p50.fit(train_df[self.active_stage_a_rtm_features], train_df["RTM_MCP"])

        # Stage B: Intraday RTM (T-1.5h before delivery)
        self.model_stage_b_rtm_p50.fit(train_df[self.active_stage_b_rtm_features], train_df["RTM_MCP"])
        self.model_rtm_p50 = self.model_stage_b_rtm_p50

        return train_df, test_df, cv_pinball_loss

    def predict_stage_a(self, df_features: pd.DataFrame) -> pd.DataFrame:
        """Runs strictly Stage A (D-1 11:00 AM) inference without touching Stage B features."""
        out = df_features.copy()
        X_a = out[self.active_stage_a_features]
        p25, p50, p75 = self._enforce_non_crossing(
            np.clip(self.model_dam_p25.predict(X_a), 0.1, 12.0),
            np.clip(self.model_dam_p50.predict(X_a), 0.1, 12.0),
            np.clip(self.model_dam_p75.predict(X_a), 0.1, 12.0),
        )
        out["Pred_DAM_P25"] = p25
        out["Pred_DAM_P50"] = p50
        out["Pred_DAM_P75"] = p75

        if self.has_gdam:
            gp25, gp50, gp75 = self._enforce_non_crossing(
                np.clip(self.model_gdam_p25.predict(X_a), 0.1, 12.0),
                np.clip(self.model_gdam_p50.predict(X_a), 0.1, 12.0),
                np.clip(self.model_gdam_p75.predict(X_a), 0.1, 12.0),
            )
            out["Pred_GDAM_P25"] = gp25
            out["Pred_GDAM_P50"] = gp50
            out["Pred_GDAM_P75"] = gp75

        out["Pred_StageA_RTM_P50"] = np.clip(
            self.model_stage_a_rtm_p50.predict(out[self.active_stage_a_rtm_features]), 0.1, 12.0
        )
        return out

    def predict_stage_b(self, df_features: pd.DataFrame) -> pd.DataFrame:
        """Runs Stage B (T-1.5h Intraday RTM) inference."""
        out = df_features.copy()
        stage_b_preds = np.clip(
            self.model_stage_b_rtm_p50.predict(out[self.active_stage_b_rtm_features]), 0.1, 12.0
        )
        out["Pred_StageB_RTM_P50"] = stage_b_preds
        out["Pred_RTM_P50"] = stage_b_preds
        return out

    def fit_and_evaluate(
        self,
        df: pd.DataFrame,
        split_date: str = "2025-06-01",
        end_date: str | None = None,
        extra_features: List[str] | None = None,
        feature_override: List[str] | None = None,
        tune: bool = False,
        n_trials: int = 10,
        probabilistic: bool = False,
        prob_params: Dict[str, Any] | None = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        End-to-end training and out-of-sample evaluation for Stage A & Stage B forecasters.
        When `probabilistic=True`, fits Tier 3 `ProbabilisticQuantileForecaster`
        (OOF Ridge+LSTM residual stack + LightGBM 5-quantiles + rolling CQR + spike hurdle)
        for DAM and GDAM, preserving XGBoost baselines in `Pred_*_XGB_P*`.
        """
        train_df, test_df, cv_pinball_loss = self.fit(
            df,
            split_date=split_date,
            end_date=end_date,
            extra_features=extra_features,
            feature_override=feature_override,
            tune=tune,
            n_trials=n_trials,
        )

        test_df = self.predict_stage_a(test_df)
        test_df = self.predict_stage_b(test_df)

        xgb_dam_mae = float(mean_absolute_error(test_df["DAM_MCP"], test_df["Pred_DAM_P50"]))
        tier3_metrics: Dict[str, Any] | None = None

        if probabilistic:
            from .probabilistic import ProbabilisticQuantileForecaster

            for lbl in ["P25", "P50", "P75"]:
                test_df[f"Pred_DAM_XGB_{lbl}"] = test_df[f"Pred_DAM_{lbl}"]
                if self.has_gdam:
                    test_df[f"Pred_GDAM_XGB_{lbl}"] = test_df[f"Pred_GDAM_{lbl}"]

            pp = dict(prob_params or {})
            dam_prob = ProbabilisticQuantileForecaster(
                target="DAM_MCP",
                prefix="DAM",
                baseline_col="DAM_MCP_RollMedian7d_Block",
                **pp,
            )
            dam_prob.fit(train_df, self.active_stage_a_features)
            self.dam_prob_forecaster = dam_prob
            dam_preds = dam_prob.predict(test_df, y_true=test_df["DAM_MCP"], rolling=True)
            for col in dam_preds.columns:
                test_df[col] = dam_preds[col].to_numpy()
            tier3_metrics = {"DAM": dam_prob.evaluate(test_df["DAM_MCP"], dam_preds)}

            if self.has_gdam:
                gdam_prob = ProbabilisticQuantileForecaster(
                    target="GDAM_MCP",
                    prefix="GDAM",
                    baseline_col="GDAM_MCP_RollMedian7d_Block",
                    **pp,
                )
                gdam_prob.fit(train_df, self.active_stage_a_features)
                self.gdam_prob_forecaster = gdam_prob
                gdam_preds = gdam_prob.predict(test_df, y_true=test_df["GDAM_MCP"], rolling=True)
                for col in gdam_preds.columns:
                    test_df[col] = gdam_preds[col].to_numpy()
                tier3_metrics["GDAM"] = gdam_prob.evaluate(test_df["GDAM_MCP"], gdam_preds)

        dam_mae = mean_absolute_error(test_df["DAM_MCP"], test_df["Pred_DAM_P50"])
        dam_rmse = root_mean_squared_error(test_df["DAM_MCP"], test_df["Pred_DAM_P50"])
        dam_p25_pinball = mean_pinball_loss(test_df["DAM_MCP"], test_df["Pred_DAM_P25"], alpha=0.25)
        dam_p50_pinball = mean_pinball_loss(test_df["DAM_MCP"], test_df["Pred_DAM_P50"], alpha=0.50)
        dam_p75_pinball = mean_pinball_loss(test_df["DAM_MCP"], test_df["Pred_DAM_P75"], alpha=0.75)

        stage_a_rtm_mae = mean_absolute_error(test_df["RTM_MCP"], test_df["Pred_StageA_RTM_P50"])
        stage_b_rtm_mae = mean_absolute_error(test_df["RTM_MCP"], test_df["Pred_StageB_RTM_P50"])
        p75_clearance = np.mean(test_df["DAM_MCP"] <= (test_df["Pred_DAM_P75"] + 0.15)) * 100.0

        gdam_mae = (
            mean_absolute_error(test_df["GDAM_MCP"], test_df["Pred_GDAM_P50"])
            if self.has_gdam
            else None
        )

        importances = dict(
            sorted(
                zip(
                    self.active_stage_a_features,
                    [round(float(x), 4) for x in self.model_dam_p50.feature_importances_],
                ),
                key=lambda item: item[1],
                reverse=True,
            )[:10]
        )

        metrics = {
            "train_blocks": int(len(train_df)),
            "test_blocks": int(len(test_df)),
            "train_start": str(train_df["Date"].min().date()),
            "train_end": str(train_df["Date"].max().date()),
            "test_start": str(test_df["Date"].min().date()),
            "test_end": str(test_df["Date"].max().date()),
            "weather_features_included": any(c in self.active_stage_a_features for c in self.WEATHER_FEATURES),
            "num_dam_features": len(self.active_stage_a_features),
            "num_stage_a_features": len(self.active_stage_a_features),
            "num_stage_b_rtm_features": len(self.active_stage_b_rtm_features),
            "gdam_model_trained": self.has_gdam,
            "probabilistic_enabled": probabilistic,
            "hyperparameters_tuned": tune,
            "best_hyperparameters": self.best_params,
            "cv_pinball_loss_p50": round(float(cv_pinball_loss), 4) if cv_pinball_loss is not None else None,
            "xgb_dam_mae_rs_kwh": round(xgb_dam_mae, 3),
            "dam_mae_rs_kwh": round(float(dam_mae), 3),
            "dam_rmse_rs_kwh": round(float(dam_rmse), 3),
            "gdam_mae_rs_kwh": round(float(gdam_mae), 3) if gdam_mae is not None else None,
            "dam_pinball_p25": round(float(dam_p25_pinball), 4),
            "dam_pinball_p50": round(float(dam_p50_pinball), 4),
            "dam_pinball_p75": round(float(dam_p75_pinball), 4),
            "stage_a_rtm_mae_rs_kwh": round(float(stage_a_rtm_mae), 3),
            "stage_b_rtm_mae_rs_kwh": round(float(stage_b_rtm_mae), 3),
            "rtm_mae_rs_kwh": round(float(stage_b_rtm_mae), 3),
            "p75_clearance_reliability_pct": round(float(p75_clearance), 2),
            "top_10_dam_feature_importances": importances,
        }
        if tier3_metrics is not None:
            metrics["tier3"] = tier3_metrics
        return test_df, metrics
