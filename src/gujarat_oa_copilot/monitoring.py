"""
Tier 4 MLOps Drift Monitoring & Realized vs. Simulated P&L Attribution Engine.
-----------------------------------------------------------------------------
Tracks production model and market health without requiring an external daemon:
  1. Rolling 7-Day Forecast & Market Drift (`compute_drift_snapshot`):
       - Rolling 7-day (`672` blocks) DAM MAE
       - W2 (Gujarat) ACP transmission congestion frequency (`|W2_ACP - DAM_MCP| > 0.05`)
       - Conformal 50% (`[P25, P75]`) and 80% (`[P10, P90]`) empirical coverage drift
       - Evidently-style Population Stability Index (PSI) across key exogenous drivers
  2. Realized vs. Simulated P&L Attribution (`attribute_pnl`):
       - Separates ex-post invoice variance into orthogonal rupee components:
           * `Simulated_Expected_Cost_Rs` (ex-ante expected procurement cost)
           * `Forecast_Error_Cost_Rs`     (clearing price surprise on scheduled load)
           * `Volume_Variance_Cost_Rs`    (unscheduled load delta valued at DISCOM ToU)
           * `DSM_Penalty_Rs`             (tiered CERC/GERC Deviation Settlement penalty)
       - Guarantees exact accounting identity:
           `Realized_Invoice_Rs == Simulated_Expected_Cost_Rs + Forecast_Error_Cost_Rs`
           `                       + Volume_Variance_Cost_Rs + DSM_Penalty_Rs`
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """
    Computes the Population Stability Index (PSI) between a reference distribution
    and a recent window (`PSI > 0.25` signals significant covariate shift).
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 20 or len(cur) < 20:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-4
    ref_pct = np.maximum(ref_counts / max(1, len(ref)), eps)
    cur_pct = np.maximum(cur_counts / max(1, len(cur)), eps)
    psi_val = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi_val), 4)


class DriftAndPnLMonitor:
    """
    Production monitoring engine computing rolling 7-day forecast/coverage/PSI drift
    and decomposing realized vs. simulated electricity procurement P&L.
    """

    PSI_CANDIDATE_FEATURES: Tuple[str, ...] = (
        "Temp_C",
        "Solar_Radiation_Wm2",
        "National_Weighted_CDH_Index",
        "DAM_MCP_Lag2d",
        "Bid_Buy_Sell_Ratio_Lag2d",
    )

    def __init__(
        self,
        mae_alert_threshold_rs_kwh: float = 1.15,
        cov80_drift_alert_threshold: float = 0.08,
        cov50_drift_alert_threshold: float = 0.10,
        psi_alert_threshold: float = 0.25,
    ):
        self.mae_alert_threshold = mae_alert_threshold_rs_kwh
        self.cov80_drift_threshold = cov80_drift_alert_threshold
        self.cov50_drift_threshold = cov50_drift_alert_threshold
        self.psi_alert_threshold = psi_alert_threshold

    def compute_drift_snapshot(
        self,
        evaluated_df: pd.DataFrame,
        reference_df: Optional[pd.DataFrame] = None,
        window_blocks: int = 672,
    ) -> Dict[str, Any]:
        """
        Computes rolling 7-day (`672` 15-min blocks) DAM MAE, W2 congestion frequency,
        Conformal 50%/80% coverage drift, and covariate PSI scores.
        """
        if evaluated_df.empty:
            raise ValueError("Cannot compute drift snapshot on an empty DataFrame.")

        win = evaluated_df.tail(window_blocks).copy()
        end_date = str(pd.to_datetime(win["Date"]).max().date()) if "Date" in win.columns else ""

        y_dam = win["DAM_MCP"].to_numpy(dtype=float)
        p50 = win["Pred_DAM_P50"].to_numpy(dtype=float)
        p25 = win["Pred_DAM_P25"].to_numpy(dtype=float) if "Pred_DAM_P25" in win.columns else p50
        p75 = win["Pred_DAM_P75"].to_numpy(dtype=float) if "Pred_DAM_P75" in win.columns else p50
        p10 = win["Pred_DAM_P10"].to_numpy(dtype=float) if "Pred_DAM_P10" in win.columns else p25
        p90 = win["Pred_DAM_P90"].to_numpy(dtype=float) if "Pred_DAM_P90" in win.columns else p75

        dam_mae_7d = float(mean_absolute_error(y_dam, p50))
        cov50 = float(np.mean((y_dam >= p25) & (y_dam <= p75)))
        cov80 = float(np.mean((y_dam >= p10) & (y_dam <= p90)))
        cov50_drift = cov50 - 0.50
        cov80_drift = cov80 - 0.80

        if "W2_ACP" in win.columns:
            spread = np.abs(win["W2_ACP"].to_numpy(dtype=float) - y_dam)
            w2_cong_pct = float(np.mean(spread > 0.05) * 100.0)
        elif "W2_Congestion_Spread" in win.columns:
            spread = np.abs(win["W2_Congestion_Spread"].to_numpy(dtype=float))
            w2_cong_pct = float(np.mean(spread > 0.05) * 100.0)
        else:
            w2_cong_pct = 0.0

        feature_psi: Dict[str, float] = {}
        if reference_df is not None and not reference_df.empty:
            for col in self.PSI_CANDIDATE_FEATURES:
                if col in reference_df.columns and col in win.columns:
                    feature_psi[col] = compute_psi(
                        reference_df[col].to_numpy(dtype=float),
                        win[col].to_numpy(dtype=float),
                    )
        max_psi = max(feature_psi.values()) if feature_psi else 0.0

        reasons: List[str] = []
        if dam_mae_7d > self.mae_alert_threshold:
            reasons.append(f"7d_DAM_MAE={dam_mae_7d:.3f}>{self.mae_alert_threshold:.2f}")
        if abs(cov80_drift) > self.cov80_drift_threshold:
            reasons.append(f"Cov80_drift={cov80_drift:+.3f}")
        if abs(cov50_drift) > self.cov50_drift_threshold:
            reasons.append(f"Cov50_drift={cov50_drift:+.3f}")
        if max_psi > self.psi_alert_threshold:
            reasons.append(f"Max_PSI={max_psi:.3f}>{self.psi_alert_threshold:.2f}")

        return {
            "window_end_date": end_date,
            "window_blocks": int(len(win)),
            "rolling_7d_dam_mae": round(dam_mae_7d, 4),
            "w2_congestion_freq_pct": round(w2_cong_pct, 2),
            "cov50_empirical": round(cov50, 4),
            "cov50_drift": round(cov50_drift, 4),
            "cov80_empirical": round(cov80, 4),
            "cov80_drift": round(cov80_drift, 4),
            "feature_psi": feature_psi,
            "max_feature_psi": round(max_psi, 4),
            "alert_triggered": len(reasons) > 0,
            "notes": "; ".join(reasons) if reasons else "Nominal calibration and forecast stability.",
        }

    @staticmethod
    def attribute_pnl(
        sim_df: pd.DataFrame,
        dsm_base_rate_rs_kwh: float = 0.08,
        actual_load_mw: Optional[np.ndarray | pd.Series] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Decomposes block-by-block procurement P&L into:
          - `Simulated_Expected_Cost_Rs`: Ex-ante expected cost on scheduled load
          - `Forecast_Error_Cost_Rs`: Market clearing price surprise on scheduled load
          - `Volume_Variance_Cost_Rs`: Base energy cost of unscheduled load delta at DISCOM ToU
          - `DSM_Penalty_Rs`: Tiered CERC/GERC DSM deviation surcharge on `|Actual - Scheduled|`
          - `Realized_Invoice_Rs`: Total ex-post physical electricity invoice
        """
        out = sim_df.copy()
        block_hours = 0.25

        if "Shifted_Load_kWh" in out.columns:
            sched_kwh = out["Shifted_Load_kWh"].to_numpy(dtype=float)
        else:
            sched_kwh = out["Standard_Load_kWh"].to_numpy(dtype=float)
        sched_mw = sched_kwh / (1000.0 * block_hours)

        if actual_load_mw is None:
            act_mw = sched_mw.copy()
        else:
            act_mw = np.maximum(0.0, np.asarray(actual_load_mw, dtype=float))
        act_kwh = act_mw * 1000.0 * block_hours

        realized_sched_rate = (
            out["Rate_S3_AI_Shift"].to_numpy(dtype=float)
            if "Rate_S3_AI_Shift" in out.columns
            else out["Rate_S2_AI"].to_numpy(dtype=float)
        )
        expected_rate = (
            out["Expected_Rate_StageA"].to_numpy(dtype=float)
            if "Expected_Rate_StageA" in out.columns
            else realized_sched_rate
        )
        discom_rate = out["DISCOM_Rate"].to_numpy(dtype=float)

        # Scheduled OA clearing breakdown in MW
        dam_share = out["DAM_Share_S2"].to_numpy(dtype=float) if "DAM_Share_S2" in out.columns else np.zeros(len(out))
        rtm_share = out["RTM_Share_S2"].to_numpy(dtype=float) if "RTM_Share_S2" in out.columns else np.zeros(len(out))
        da_cleared_mw = dam_share * sched_mw
        rtm_cleared_mw = rtm_share * sched_mw
        discom_drawal_mw = np.maximum(0.0, act_mw - da_cleared_mw - rtm_cleared_mw)

        baseline_discom_cost_rs = act_kwh * discom_rate
        simulated_expected_cost_rs = sched_kwh * expected_rate
        scheduled_realized_cost_rs = sched_kwh * realized_sched_rate

        forecast_error_cost_rs = scheduled_realized_cost_rs - simulated_expected_cost_rs
        volume_variance_cost_rs = (act_kwh - sched_kwh) * discom_rate

        # Tiered CERC/GERC DSM penalty on physical schedule deviation
        dev_kwh = np.abs(act_kwh - sched_kwh)
        dev_pct = np.abs(act_mw - sched_mw) / np.maximum(sched_mw, 0.1)
        dsm_mult = np.where(dev_pct <= 0.05, 1.0, np.where(dev_pct <= 0.10, 1.5, 2.5))
        dsm_penalty_rs = dev_kwh * dsm_base_rate_rs_kwh * dsm_mult

        realized_invoice_rs = (
            scheduled_realized_cost_rs + volume_variance_cost_rs + dsm_penalty_rs
        )

        out["Scheduled_Load_MW"] = np.round(sched_mw, 4)
        out["Actual_Load_MW"] = np.round(act_mw, 4)
        out["DA_Cleared_MW"] = np.round(da_cleared_mw, 4)
        out["RTM_Cleared_MW"] = np.round(rtm_cleared_mw, 4)
        out["DISCOM_Drawal_MW"] = np.round(discom_drawal_mw, 4)
        out["Baseline_DISCOM_Cost_Rs"] = baseline_discom_cost_rs
        out["Simulated_Expected_Cost_Rs"] = simulated_expected_cost_rs
        out["Forecast_Error_Cost_Rs"] = forecast_error_cost_rs
        out["Volume_Variance_Cost_Rs"] = volume_variance_cost_rs
        out["DSM_Penalty_Rs"] = dsm_penalty_rs
        out["Realized_Invoice_Rs"] = realized_invoice_rs

        tot_discom = float(np.sum(baseline_discom_cost_rs))
        tot_sim = float(np.sum(simulated_expected_cost_rs))
        tot_fe = float(np.sum(forecast_error_cost_rs))
        tot_vol = float(np.sum(volume_variance_cost_rs))
        tot_dsm = float(np.sum(dsm_penalty_rs))
        tot_realized = float(np.sum(realized_invoice_rs))
        identity_residual = abs((tot_realized - tot_sim) - (tot_fe + tot_vol + tot_dsm))

        summary = {
            "blocks_attributed": int(len(out)),
            "baseline_discom_invoice_lakhs": round(tot_discom / 1e5, 3),
            "simulated_expected_cost_lakhs": round(tot_sim / 1e5, 3),
            "forecast_error_cost_lakhs": round(tot_fe / 1e5, 3),
            "volume_variance_cost_lakhs": round(tot_vol / 1e5, 3),
            "dsm_deviation_penalty_lakhs": round(tot_dsm / 1e5, 3),
            "realized_total_invoice_lakhs": round(tot_realized / 1e5, 3),
            "net_realized_savings_vs_discom_lakhs": round((tot_discom - tot_realized) / 1e5, 3),
            "realized_savings_pct": round(((tot_discom - tot_realized) / max(tot_discom, 1.0)) * 100.0, 2),
            "accounting_identity_residual_rs": round(identity_residual, 8),
        }
        return out, summary
