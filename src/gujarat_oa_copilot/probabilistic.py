"""
Tier 3 Probabilistic Forecasting: OOF Residual Stacking, LightGBM Quantiles,
Rolling Split-Conformal Calibration (CQR), and Scarcity Spike Hurdle Model.
--------------------------------------------------------------------------------
Architecture:
  1. Residual Target: Models deviations `y - RollMedian7d_Block` (causal d-2..d-8
     same-block median) rather than raw clearing price.
  2. Expanding-Window OOF Level-1 Stacker: Trains Ridge and PyTorch Sequence LSTM
     (`RidgeLevel1`, `TorchLSTMLevel1`, adhering to `Level1Model` protocol — which
     also serves as the adapter hook for future TFT/N-HiTS backends) strictly on
     past folds with a 48-hour embargo gap.
  3. Multi-Quantile LightGBM + Rolling Split-Conformal CQR: Fits 5 quantile models
     (P10, P25, P50, P75, P90) on residuals + Level-1 OOF features, calibrates
     [P25, P75] (50% target) and [P10, P90] (80% target) via causal 30-day
     rolling split-conformal intervals (ending D-2), and enforces non-crossing.
  4. Spike Regime Hurdle Model: Estimates P(MCP > ₹8/kWh), conditional spike
     price, and non-spike conditional mean for right-skewed scarcity blocks.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Protocol, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_pinball_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn


QUANTILES: Tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)
QUANTILE_LABELS: Tuple[str, ...] = ("P10", "P25", "P50", "P75", "P90")
STATIC_COLS: Tuple[str, ...] = ("Sin_Hour", "Cos_Hour", "IsWeekend", "Sin_DOY", "Cos_DOY")


class Level1Model(Protocol):
    """Adapter protocol for Level-1 sequence/tabular models (Ridge, LSTM, TFT, N-HiTS)."""

    def fit(self, seq: np.ndarray, static: np.ndarray, y: np.ndarray) -> "Level1Model":
        """Fits the Level-1 model on `(N, T, 1)` sequence, `(N, S)` static, and `(N,)` target."""
        ...

    def predict(self, seq: np.ndarray, static: np.ndarray) -> np.ndarray:
        """Predicts `(N,)` Level-1 out-of-fold / test residuals."""
        ...


def classify_feature_roles(features: List[str]) -> Dict[str, List[str]]:
    """
    Separates active model features into `observed_past` (historical lags, rolling
    windows, sequence lags, and L1 OOF signals) vs. `known_future` (NWP weather,
    calendar/holiday encodings, and fuel/regulatory curves).
    """
    observed_past: List[str] = []
    known_future: List[str] = []
    for col in features:
        if ("Lag" in col) or ("Roll" in col) or ("SeqLag" in col) or col.startswith("L1_"):
            observed_past.append(col)
        else:
            known_future.append(col)
    return {"observed_past": observed_past, "known_future": known_future}


def enforce_monotone_quantiles(arr2d: np.ndarray) -> np.ndarray:
    """
    Eliminates quantile crossing by sorting along the quantile axis (`axis=1`)
    and clipping predictions to regulatory market bounds `[0.1, 12.0]` Rs./kWh.
    """
    sorted_q = np.sort(np.asarray(arr2d, dtype=float), axis=1)
    return np.clip(sorted_q, 0.1, 12.0)


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Computes finite-sample split-conformal quantile `ceil((n+1)*(1-alpha))/n`."""
    n = len(scores)
    if n == 0:
        return 0.0
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


class RidgeLevel1:
    """Level-1 linear Ridge baseline operating on flattened 7-day sequence residuals + static features."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        self.fitted = False

    def fit(self, seq: np.ndarray, static: np.ndarray, y: np.ndarray) -> "RidgeLevel1":
        """Fits StandardScaler + Ridge on concatenated `(seq_flat, static)`."""
        if len(y) == 0:
            self.fitted = False
            return self
        X = np.hstack([seq.reshape(len(y), -1), static])
        self.pipe.fit(X, y)
        self.fitted = True
        return self

    def predict(self, seq: np.ndarray, static: np.ndarray) -> np.ndarray:
        """Predicts residuals `(N,)` from sequence and static covariates."""
        if not self.fitted or len(seq) == 0:
            return np.zeros(len(seq), dtype=float)
        X = np.hstack([seq.reshape(len(seq), -1), static])
        return self.pipe.predict(X).astype(float)


class _LSTMNet(nn.Module):
    """Compact 1-layer LSTM + static fusion head for residual sequence modeling."""

    def __init__(self, static_dim: int = 5, hidden_dim: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + static_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, seq: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(seq)
        last_hidden = out[:, -1, :]
        fused = torch.cat([last_hidden, static], dim=1)
        return self.head(fused).squeeze(-1)


class TorchLSTMLevel1:
    """
    Deterministic PyTorch LSTM Level-1 residual forecaster.
    Standardizes sequence and residual target using training split statistics only.
    """

    def __init__(self, epochs: int = 3, lr: float = 3e-3, batch_size: int = 1024):
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.net: Optional[_LSTMNet] = None
        self.seq_mean: float = 0.0
        self.seq_std: float = 1.0
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.fitted: bool = False

    def fit(self, seq: np.ndarray, static: np.ndarray, y: np.ndarray) -> "TorchLSTMLevel1":
        """Trains the PyTorch LSTM on standardized `(N, 7, 1)` sequences and `(N,)` residuals."""
        torch.manual_seed(42)
        np.random.seed(42)
        torch.set_num_threads(4)

        if len(y) < 16:
            self.fitted = False
            return self

        self.seq_mean = float(np.mean(seq))
        s_std = float(np.std(seq))
        self.seq_std = s_std if s_std > 1e-6 else 1.0

        self.y_mean = float(np.mean(y))
        y_std = float(np.std(y))
        self.y_std = y_std if y_std > 1e-6 else 1.0

        seq_norm = ((seq - self.seq_mean) / self.seq_std).astype(np.float32)
        y_norm = ((y - self.y_mean) / self.y_std).astype(np.float32)
        stat_f32 = static.astype(np.float32)

        self.net = _LSTMNet(static_dim=static.shape[1], hidden_dim=32)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.L1Loss()

        n = len(y)
        self.net.train()
        for _ in range(self.epochs):
            perm = np.random.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb_seq = torch.from_numpy(seq_norm[idx])
                xb_stat = torch.from_numpy(stat_f32[idx])
                yb = torch.from_numpy(y_norm[idx])
                opt.zero_grad()
                pred = self.net(xb_seq, xb_stat)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()

        self.fitted = True
        return self

    def predict(self, seq: np.ndarray, static: np.ndarray) -> np.ndarray:
        """Runs deterministic CPU inference and unscales predictions back to residual Rs./kWh."""
        if not self.fitted or self.net is None or len(seq) == 0:
            return np.zeros(len(seq), dtype=float)
        self.net.eval()
        seq_norm = ((seq - self.seq_mean) / self.seq_std).astype(np.float32)
        stat_f32 = static.astype(np.float32)
        preds = []
        with torch.no_grad():
            for start in range(0, len(seq), 4096):
                xb_seq = torch.from_numpy(seq_norm[start : start + 4096])
                xb_stat = torch.from_numpy(stat_f32[start : start + 4096])
                p = self.net(xb_seq, xb_stat).numpy()
                preds.append(p * self.y_std + self.y_mean)
        return np.concatenate(preds).astype(float)


class ExpandingWindowOOFStacker:
    """
    Expanding-window out-of-fold (OOF) stacker generating leak-free Level-1
    predictions (`L1_Ridge_{target}`, `L1_LSTM_{target}`) with a strict embargo gap.
    """

    def __init__(
        self,
        target: str = "DAM_MCP",
        baseline_col: str = "DAM_MCP_RollMedian7d_Block",
        n_folds: int = 5,
        embargo_days: int = 2,
        lstm_epochs: int = 3,
    ):
        self.target = target
        self.baseline_col = baseline_col
        self.n_folds = n_folds
        self.embargo_days = embargo_days
        self.lstm_epochs = lstm_epochs
        self.seq_cols = [f"{target}_SeqLag{k}d" for k in range(8, 1, -1)]
        self.static_cols = list(STATIC_COLS)
        self.final_ridge = RidgeLevel1()
        self.final_lstm = TorchLSTMLevel1(epochs=lstm_epochs)

    @property
    def output_cols(self) -> List[str]:
        """Names of the Level-1 OOF feature columns produced by this stacker."""
        return [f"L1_Ridge_{self.target}", f"L1_LSTM_{self.target}"]

    def _extract_inputs(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extracts `(seq, static, baseline, valid_mask)` without modifying row alignment."""
        seq_raw = df[self.seq_cols].to_numpy(dtype=float)
        stat_raw = df[self.static_cols].to_numpy(dtype=float)
        base_raw = df[self.baseline_col].to_numpy(dtype=float)
        valid = (
            ~np.isnan(seq_raw).any(axis=1)
            & ~np.isnan(stat_raw).any(axis=1)
            & ~np.isnan(base_raw)
        )
        seq_centered = (seq_raw - base_raw[:, None])[:, :, None]
        return seq_centered, stat_raw, base_raw, valid

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generates strictly causal expanding-window OOF predictions across `n_folds+1`
        date chunks (chunk 0 receives NaN; chunk k>=1 is predicted by models trained
        on `Date < chunk_k_start - embargo_days`), then fits final models on all valid rows.
        """
        out = pd.DataFrame(
            np.nan,
            index=train_df.index,
            columns=self.output_cols,
            dtype=float,
        )
        dates = pd.to_datetime(train_df["Date"]).dt.normalize()
        unique_dates = np.sort(dates.unique())
        chunks = np.array_split(unique_dates, self.n_folds + 1)

        seq_all, stat_all, base_all, valid_inputs = self._extract_inputs(train_df)
        y_raw = train_df[self.target].to_numpy(dtype=float)
        valid_train = valid_inputs & ~np.isnan(y_raw)
        y_resid = np.where(valid_train, y_raw - base_all, np.nan)

        for k in range(1, len(chunks)):
            if len(chunks[k]) == 0:
                continue
            chunk_start = pd.Timestamp(chunks[k][0])
            cutoff = chunk_start - pd.Timedelta(days=self.embargo_days)

            tr_mask = (dates < cutoff).to_numpy() & valid_train
            val_mask = dates.isin(chunks[k]).to_numpy() & valid_inputs

            if tr_mask.sum() < 32 or val_mask.sum() == 0:
                continue

            ridge = RidgeLevel1().fit(seq_all[tr_mask], stat_all[tr_mask], y_resid[tr_mask])
            lstm = TorchLSTMLevel1(epochs=self.lstm_epochs).fit(
                seq_all[tr_mask], stat_all[tr_mask], y_resid[tr_mask]
            )
            out.iloc[val_mask, 0] = ridge.predict(seq_all[val_mask], stat_all[val_mask])
            out.iloc[val_mask, 1] = lstm.predict(seq_all[val_mask], stat_all[val_mask])

        # Fit final Level-1 models on all valid training rows for calibration / test inference
        self.final_ridge = RidgeLevel1().fit(seq_all[valid_train], stat_all[valid_train], y_resid[valid_train])
        self.final_lstm = TorchLSTMLevel1(epochs=self.lstm_epochs).fit(
            seq_all[valid_train], stat_all[valid_train], y_resid[valid_train]
        )
        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predicts Level-1 features for calibration or test frames using final fitted models."""
        out = pd.DataFrame(np.nan, index=df.index, columns=self.output_cols, dtype=float)
        seq_all, stat_all, _, valid_inputs = self._extract_inputs(df)
        if valid_inputs.any():
            out.iloc[valid_inputs, 0] = self.final_ridge.predict(seq_all[valid_inputs], stat_all[valid_inputs])
            out.iloc[valid_inputs, 1] = self.final_lstm.predict(seq_all[valid_inputs], stat_all[valid_inputs])
        return out


class SpikeRegimeModel:
    """
    Two-stage scarcity hurdle model estimating P(y > threshold), conditional spike
    clearing price, and non-spike conditional mean (`Hurdle_Mean`).
    """

    DEFAULT_LGB_PARAMS: Dict[str, Any] = {
        "n_estimators": 250,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": 4,
        "verbose": -1,
    }

    def __init__(self, threshold: float = 8.0, lgb_params: Optional[Dict[str, Any]] = None):
        self.threshold = float(threshold)
        self.lgb_params = {**self.DEFAULT_LGB_PARAMS, **(lgb_params or {})}
        self.clf: Optional[lgb.LGBMClassifier] = None
        self.spike_reg: Optional[lgb.LGBMRegressor] = None
        self.normal_reg: Optional[lgb.LGBMRegressor] = None
        self.enabled: bool = False
        self.train_spike_rate: float = 0.0
        self.fallback_normal_median: float = 3.5

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "SpikeRegimeModel":
        """Fits binary spike classifier + spike/normal conditional regressors."""
        y_arr = np.asarray(y, dtype=float)
        labels = (y_arr > self.threshold).astype(int)
        n_pos = int(labels.sum())
        n_neg = int(len(labels) - n_pos)
        self.train_spike_rate = float(np.mean(labels)) if len(labels) > 0 else 0.0
        self.fallback_normal_median = float(np.median(y_arr)) if len(y_arr) > 0 else 3.5

        if n_pos < 20 or n_neg < 20:
            self.enabled = False
            return self

        self.clf = lgb.LGBMClassifier(objective="binary", **self.lgb_params)
        self.clf.fit(X, labels)

        pos_mask = labels == 1
        neg_mask = labels == 0
        self.spike_reg = lgb.LGBMRegressor(objective="regression", **self.lgb_params)
        self.spike_reg.fit(X.loc[pos_mask], y_arr[pos_mask])

        self.normal_reg = lgb.LGBMRegressor(objective="regression", **self.lgb_params)
        self.normal_reg.fit(X.loc[neg_mask], y_arr[neg_mask])

        self.enabled = True
        return self

    def predict(self, X: pd.DataFrame, prefix: str = "DAM") -> pd.DataFrame:
        """Predicts spike probability, spike/normal conditional levels, and hurdle expectation."""
        n = len(X)
        if not self.enabled or self.clf is None or self.spike_reg is None or self.normal_reg is None:
            prob = np.zeros(n, dtype=float)
            spike_price = np.full(n, self.threshold, dtype=float)
            normal_mean = np.full(n, self.fallback_normal_median, dtype=float)
        else:
            prob = np.clip(self.clf.predict_proba(X)[:, 1], 0.0, 1.0)
            spike_price = np.clip(self.spike_reg.predict(X), self.threshold, 12.0)
            normal_mean = np.clip(self.normal_reg.predict(X), 0.1, self.threshold)

        hurdle = np.clip(prob * spike_price + (1.0 - prob) * normal_mean, 0.1, 12.0)
        return pd.DataFrame(
            {
                f"Pred_{prefix}_Spike_Prob": prob,
                f"Pred_{prefix}_Spike_Price": spike_price,
                f"Pred_{prefix}_Normal_Mean": normal_mean,
                f"Pred_{prefix}_Hurdle_Mean": hurdle,
            },
            index=X.index,
        )


class ProbabilisticQuantileForecaster:
    """
    End-to-end calibrated multi-quantile forecaster:
      - Residual target (`y - RollMedian7d_Block`)
      - Expanding-window OOF Level-1 Ridge + LSTM stacker
      - LightGBM 5-quantile regression (`P10, P25, P50, P75, P90`)
      - Rolling 30-day split-conformal calibration (CQR, causal cutoff D-2)
      - Monotone non-crossing enforcement
      - Optional `SpikeRegimeModel` hurdle outputs
    """

    DEFAULT_LGB_PARAMS: Dict[str, Any] = {
        "n_estimators": 400,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": 4,
        "verbose": -1,
    }

    def __init__(
        self,
        target: str = "DAM_MCP",
        prefix: str = "DAM",
        baseline_col: str = "DAM_MCP_RollMedian7d_Block",
        calibration_days: int = 30,
        embargo_days: int = 2,
        n_oof_folds: int = 5,
        lstm_epochs: int = 3,
        lgb_params: Optional[Dict[str, Any]] = None,
        fit_spike: bool = True,
        spike_threshold: float = 8.0,
    ):
        self.target = target
        self.prefix = prefix
        self.baseline_col = baseline_col
        self.calibration_days = calibration_days
        self.embargo_days = embargo_days
        self.n_oof_folds = n_oof_folds
        self.lstm_epochs = lstm_epochs
        self.lgb_params = {**self.DEFAULT_LGB_PARAMS, **(lgb_params or {})}
        self.fit_spike = fit_spike
        self.spike_threshold = spike_threshold

        self.stacker = ExpandingWindowOOFStacker(
            target=target,
            baseline_col=baseline_col,
            n_folds=n_oof_folds,
            embargo_days=embargo_days,
            lstm_epochs=lstm_epochs,
        )
        self.quantile_models: Dict[float, lgb.LGBMRegressor] = {}
        self.spike_model = SpikeRegimeModel(threshold=spike_threshold, lgb_params=self.lgb_params)
        self.model_features: List[str] = []
        self.feature_roles: Dict[str, List[str]] = {"observed_past": [], "known_future": []}
        self.static_q_50: float = 0.0
        self.static_q_80: float = 0.0
        self.cal_scores_df: pd.DataFrame = pd.DataFrame()
        self.train_median: float = 3.5
        self.last_crossings_before_sort: int = 0
        self.last_crossings_after_sort: int = 0

    def _resolve_baseline(self, df: pd.DataFrame) -> np.ndarray:
        """Resolves causal residual baseline with safe fallback if RollMedian7d_Block is NaN."""
        base = (
            df[self.baseline_col].to_numpy(dtype=float)
            if self.baseline_col in df.columns
            else np.full(len(df), np.nan)
        )
        for fb_col in [f"{self.target}_Roll7d_Block", f"{self.target}_Lag7d", "DAM_MCP_Roll7d_Block", "DAM_MCP_Lag7d"]:
            if np.isnan(base).any() and fb_col in df.columns:
                fb_vals = df[fb_col].to_numpy(dtype=float)
                base = np.where(np.isnan(base), fb_vals, base)
        return np.where(np.isnan(base), self.train_median, base)

    def fit(self, train_df: pd.DataFrame, feature_cols: List[str]) -> "ProbabilisticQuantileForecaster":
        """Fits OOF stacker, LightGBM quantile models, static conformal scores, and spike model."""
        valid_mask = train_df[self.target].notna() & train_df[self.baseline_col].notna()
        df = train_df.loc[valid_mask].copy()
        df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
        self.train_median = float(df[self.target].median())

        unique_dates = np.sort(df["Date"].unique())
        cal_dates = unique_dates[-self.calibration_days :]
        cal_start = pd.Timestamp(cal_dates[0])
        proper_cutoff = cal_start - pd.Timedelta(days=self.embargo_days)

        proper_df = df[df["Date"] < proper_cutoff].copy()
        cal_df = df[df["Date"].isin(cal_dates)].copy()
        if proper_df.empty:
            proper_df = df[~df["Date"].isin(cal_dates)].copy()

        # 1. Expanding-window OOF Level-1 stacking
        oof_l1 = self.stacker.fit_transform(proper_df)
        cal_l1 = self.stacker.transform(cal_df)
        for col in oof_l1.columns:
            proper_df[col] = oof_l1[col].to_numpy()
            cal_df[col] = cal_l1[col].to_numpy()

        self.model_features = list(
            dict.fromkeys(list(feature_cols) + [self.baseline_col] + self.stacker.output_cols)
        )
        self.feature_roles = classify_feature_roles(self.model_features)

        # 2. Fit 5 quantile LightGBM models on residuals
        X_prop = proper_df[self.model_features]
        y_prop_resid = proper_df[self.target].to_numpy(dtype=float) - proper_df[self.baseline_col].to_numpy(dtype=float)

        self.quantile_models = {}
        for q in QUANTILES:
            model = lgb.LGBMRegressor(objective="quantile", alpha=q, **self.lgb_params)
            model.fit(X_prop, y_prop_resid)
            self.quantile_models[q] = model

        # 3. Compute Split-Conformal scores on calibration set
        X_cal = cal_df[self.model_features]
        base_cal = cal_df[self.baseline_col].to_numpy(dtype=float)
        y_cal = cal_df[self.target].to_numpy(dtype=float)
        raw_cal = np.column_stack([self.quantile_models[q].predict(X_cal) + base_cal for q in QUANTILES])

        e_80 = np.maximum(raw_cal[:, 0] - y_cal, y_cal - raw_cal[:, 4])
        e_50 = np.maximum(raw_cal[:, 1] - y_cal, y_cal - raw_cal[:, 3])
        self.static_q_80 = _conformal_quantile(e_80, alpha=0.20)
        self.static_q_50 = _conformal_quantile(e_50, alpha=0.50)

        self.cal_scores_df = pd.DataFrame(
            {
                "Date": cal_df["Date"].to_numpy(),
                "e_80": e_80,
                "e_50": e_50,
            }
        )

        # 4. Fit Spike Regime Hurdle Model on raw target
        if self.fit_spike:
            self.spike_model = SpikeRegimeModel(threshold=self.spike_threshold, lgb_params=self.lgb_params)
            self.spike_model.fit(X_prop, proper_df[self.target].to_numpy(dtype=float))
        else:
            self.spike_model = SpikeRegimeModel(threshold=self.spike_threshold, lgb_params=self.lgb_params)
            self.spike_model.enabled = False
            self.spike_model.fallback_normal_median = self.train_median
        return self

    def predict(
        self,
        df: pd.DataFrame,
        y_true: Optional[pd.Series | np.ndarray] = None,
        rolling: bool = True,
    ) -> pd.DataFrame:
        """
        Generates calibrated `P10..P90` quantiles + spike hurdle columns.
        When `rolling=True` and `y_true` is supplied, updates conformal scores causally
        for each delivery date `D` using realized scores in `[D - 31d, D - 2d]`.
        """
        work = df.copy()
        work["Date"] = pd.to_datetime(work["Date"]).dt.normalize()
        base = self._resolve_baseline(work)
        work[self.baseline_col] = base

        l1_feats = self.stacker.transform(work)
        for col in l1_feats.columns:
            work[col] = l1_feats[col].to_numpy()

        X = work[self.model_features]
        raw_q = np.column_stack([self.quantile_models[q].predict(X) + base for q in QUANTILES])

        q80_vec = np.full(len(work), self.static_q_80, dtype=float)
        q50_vec = np.full(len(work), self.static_q_50, dtype=float)

        if rolling and y_true is not None:
            y_arr = np.asarray(y_true, dtype=float)
            valid_y = ~np.isnan(y_arr)
            test_scores = pd.DataFrame(
                {
                    "Date": work.loc[valid_y, "Date"].to_numpy(),
                    "e_80": np.maximum(raw_q[valid_y, 0] - y_arr[valid_y], y_arr[valid_y] - raw_q[valid_y, 4]),
                    "e_50": np.maximum(raw_q[valid_y, 1] - y_arr[valid_y], y_arr[valid_y] - raw_q[valid_y, 3]),
                }
            )
            pool = pd.concat([self.cal_scores_df, test_scores], ignore_index=True)
            pool_dates = pool["Date"].to_numpy()
            pool_e80 = pool["e_80"].to_numpy()
            pool_e50 = pool["e_50"].to_numpy()

            work_dates = work["Date"].to_numpy()
            for d in np.unique(work_dates):
                d_ts = pd.Timestamp(d)
                lo_dt = (d_ts - pd.Timedelta(days=31)).to_datetime64()
                hi_dt = (d_ts - pd.Timedelta(days=2)).to_datetime64()
                win_mask = (pool_dates >= lo_dt) & (pool_dates <= hi_dt)
                if win_mask.sum() >= 50:
                    q80_d = _conformal_quantile(pool_e80[win_mask], alpha=0.20)
                    q50_d = _conformal_quantile(pool_e50[win_mask], alpha=0.50)
                else:
                    q80_d = self.static_q_80
                    q50_d = self.static_q_50
                row_mask = work_dates == d
                q80_vec[row_mask] = q80_d
                q50_vec[row_mask] = q50_d

        raw_q[:, 0] -= q80_vec
        raw_q[:, 4] += q80_vec
        raw_q[:, 1] -= q50_vec
        raw_q[:, 3] += q50_vec

        self.last_crossings_before_sort = int(np.any(np.diff(raw_q, axis=1) < -1e-12, axis=1).sum())
        mono_q = enforce_monotone_quantiles(raw_q)
        self.last_crossings_after_sort = int(np.any(np.diff(mono_q, axis=1) < -1e-12, axis=1).sum())

        pred_cols = {f"Pred_{self.prefix}_{lbl}": mono_q[:, i] for i, lbl in enumerate(QUANTILE_LABELS)}
        preds_df = pd.DataFrame(pred_cols, index=df.index)

        spike_df = self.spike_model.predict(X, prefix=self.prefix)
        for col in spike_df.columns:
            preds_df[col] = spike_df[col].to_numpy()
        return preds_df

    def evaluate(self, y: pd.Series | np.ndarray, preds: pd.DataFrame) -> Dict[str, Any]:
        """Computes pinball losses, empirical 50%/80% coverage, sharpness, crossings, and spike skill."""
        y_arr = np.asarray(y, dtype=float)
        p10 = preds[f"Pred_{self.prefix}_P10"].to_numpy(dtype=float)
        p25 = preds[f"Pred_{self.prefix}_P25"].to_numpy(dtype=float)
        p50 = preds[f"Pred_{self.prefix}_P50"].to_numpy(dtype=float)
        p75 = preds[f"Pred_{self.prefix}_P75"].to_numpy(dtype=float)
        p90 = preds[f"Pred_{self.prefix}_P90"].to_numpy(dtype=float)

        pinballs = {
            f"pinball_{lbl.lower()}": round(float(mean_pinball_loss(y_arr, preds[f"Pred_{self.prefix}_{lbl}"], alpha=q)), 4)
            for q, lbl in zip(QUANTILES, QUANTILE_LABELS)
        }
        cov_50 = float(np.mean((y_arr >= p25) & (y_arr <= p75)))
        cov_80 = float(np.mean((y_arr >= p10) & (y_arr <= p90)))
        width_50 = float(np.mean(p75 - p25))
        width_80 = float(np.mean(p90 - p10))
        mae_p50 = float(mean_absolute_error(y_arr, p50))

        # Spike metrics
        spike_labels = (y_arr > self.spike_threshold).astype(int)
        spike_prob = preds[f"Pred_{self.prefix}_Spike_Prob"].to_numpy(dtype=float)
        hurdle_mean = preds[f"Pred_{self.prefix}_Hurdle_Mean"].to_numpy(dtype=float)
        brier = float(np.mean((spike_prob - spike_labels) ** 2))
        p0 = self.spike_model.train_spike_rate
        brier_clim = float(np.mean((p0 - spike_labels) ** 2))
        auc: Optional[float] = None
        if len(np.unique(spike_labels)) == 2:
            auc = round(float(roc_auc_score(spike_labels, spike_prob)), 4)

        return {
            **pinballs,
            "coverage_50": round(cov_50, 4),
            "coverage_80": round(cov_80, 4),
            "width_50": round(width_50, 4),
            "width_80": round(width_80, 4),
            "mae_p50": round(mae_p50, 4),
            "crossings_before_sort": self.last_crossings_before_sort,
            "crossings_after_sort": self.last_crossings_after_sort,
            "spike_rate": round(float(np.mean(spike_labels)), 4),
            "brier": round(brier, 4),
            "brier_climatology": round(brier_clim, 4),
            "auc": auc,
            "hurdle_mae": round(float(mean_absolute_error(y_arr, hurdle_mean)), 4),
            "num_observed_past_features": len(self.feature_roles["observed_past"]),
            "num_known_future_features": len(self.feature_roles["known_future"]),
        }
