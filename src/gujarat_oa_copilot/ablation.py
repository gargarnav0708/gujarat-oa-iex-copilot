"""
Seasonal Feature Ablation Gate (CI Benchmark) for Tier 1 -> Tier 2 Features.
----------------------------------------------------------------------------
Evaluates out-of-sample Pinball Loss (P25/P50/P75) and DAM MAE across all three
Indian grid seasons (Winter, Summer, Monsoon) using strictly walk-forward splits
so new exogenous feature groups can be benchmarked objectively before merging.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from .forecaster import IEXPriceForecaster


SEASONAL_WINDOWS: List[Tuple[str, str, str]] = [
    ("Winter (Nov 2024 - Feb 2025)", "2024-11-01", "2025-02-28"),
    ("Summer (Mar 2025 - Jun 2025)", "2025-03-01", "2025-06-30"),
    ("Monsoon (Jul 2025 - Sep 2025)", "2025-07-01", "2025-09-29"),
]


def build_ablation_feature_tiers() -> Dict[str, List[str]]:
    """Returns ordered incremental feature sets for the Tier 2 seasonal ablation gate."""
    tier0_base = list(IEXPriceForecaster.BASE_STAGE_A_FEATURES) + list(
        IEXPriceForecaster.OPTIONAL_GDAM_STAGE_A_FEATURES
    )
    tier1_weather = tier0_base + list(IEXPriceForecaster.WEATHER_FEATURES)
    tier2_calendar = tier1_weather + [
        "Is_National_Holiday",
        "Is_Gujarat_Holiday",
        "Is_Any_Holiday",
        "Is_Pre_Holiday",
        "Is_Post_Holiday",
        "Is_Bridge_Day",
        "Is_Diwali_Industrial_Shutdown",
    ]
    tier2_full = tier2_calendar + (
        list(IEXPriceForecaster.GRID_INDIA_STAGE_A_FEATURES)
        + list(IEXPriceForecaster.IEX_MICROSTRUCTURE_STAGE_A_FEATURES)
        + list(IEXPriceForecaster.FUEL_STAGE_A_FEATURES)
    )
    return {
        "0_Base_Market_Lags": tier0_base,
        "1_Plus_MultiNode_Weather_Physics": tier1_weather,
        "2_Plus_Holiday_Calendar": tier2_calendar,
        "3_Full_Tier2_Exogenous": tier2_full,
    }


def run_seasonal_ablation_gate(
    enriched_df: pd.DataFrame,
    params: Dict[str, Any] | None = None,
    seasons: List[Tuple[str, str, str]] | None = None,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Runs walk-forward seasonal ablation across Winter, Summer, and Monsoon windows.

    Returns:
      - results_df: Per-(tier, season) metrics (Mean Pinball Loss, P50 Pinball, DAM MAE)
      - summary: Gate pass/fail summary comparing Full Tier 2 vs Base Market Lags
    """
    tiers = build_ablation_feature_tiers()
    eval_seasons = seasons or SEASONAL_WINDOWS
    feat_df = IEXPriceForecaster.engineer_features(enriched_df)
    records: List[Dict[str, Any]] = []

    for tier_name, feat_list in tiers.items():
        for season_name, start_dt, end_dt in eval_seasons:
            forecaster = IEXPriceForecaster(params=params)
            stage_a_feats, _, _ = forecaster._resolve_feature_sets(feat_df, feature_override=feat_list)
            forecaster.active_stage_a_features = stage_a_feats
            forecaster.active_dam_features = stage_a_feats

            req = [c for c in stage_a_feats if c != "RTM_MCP_Lag1d_Settled"] + ["DAM_MCP"]
            clean = feat_df.dropna(subset=req).reset_index(drop=True)
            train_df = clean[clean["Date"] < pd.Timestamp(start_dt)]
            test_df = clean[(clean["Date"] >= pd.Timestamp(start_dt)) & (clean["Date"] <= pd.Timestamp(end_dt))]

            X_tr, y_tr = train_df[stage_a_feats], train_df["DAM_MCP"]
            X_te, y_te = test_df[stage_a_feats], test_df["DAM_MCP"]

            forecaster.model_dam_p25.fit(X_tr, y_tr)
            forecaster.model_dam_p50.fit(X_tr, y_tr)
            forecaster.model_dam_p75.fit(X_tr, y_tr)

            p25, p50, p75 = forecaster._enforce_non_crossing(
                np.clip(forecaster.model_dam_p25.predict(X_te), 0.1, 12.0),
                np.clip(forecaster.model_dam_p50.predict(X_te), 0.1, 12.0),
                np.clip(forecaster.model_dam_p75.predict(X_te), 0.1, 12.0),
            )

            from sklearn.metrics import mean_absolute_error, mean_pinball_loss
            pb25 = float(mean_pinball_loss(y_te, p25, alpha=0.25))
            pb50 = float(mean_pinball_loss(y_te, p50, alpha=0.50))
            pb75 = float(mean_pinball_loss(y_te, p75, alpha=0.75))
            mean_pinball = float(np.mean([pb25, pb50, pb75]))
            dam_mae = float(mean_absolute_error(y_te, p50))

            row = {
                "Tier": tier_name,
                "Season": season_name,
                "Num_Features": len(stage_a_feats),
                "Test_Blocks": int(len(test_df)),
                "DAM_MAE": round(dam_mae, 3),
                "Pinball_P25": round(pb25, 4),
                "Pinball_P50": round(pb50, 4),
                "Pinball_P75": round(pb75, 4),
                "Mean_Pinball_Loss": round(mean_pinball, 4),
            }
            records.append(row)
            if verbose:
                print(
                    f"      [{tier_name:32s} | {season_name:29s}] "
                    f"MAE=₹{row['DAM_MAE']:.3f} | MeanPinball={row['Mean_Pinball_Loss']:.4f}"
                )

    results_df = pd.DataFrame(records)
    base_df = results_df[results_df["Tier"] == "0_Base_Market_Lags"].set_index("Season")
    full_df = results_df[results_df["Tier"] == "3_Full_Tier2_Exogenous"].set_index("Season")

    seasonal_improvements: Dict[str, float] = {}
    all_seasons_improved = True
    for season_name in base_df.index:
        base_pb = float(base_df.loc[season_name, "Mean_Pinball_Loss"])
        full_pb = float(full_df.loc[season_name, "Mean_Pinball_Loss"])
        delta_pct = round(((base_pb - full_pb) / base_pb) * 100.0, 2)
        seasonal_improvements[season_name] = delta_pct
        if full_pb > base_pb:
            all_seasons_improved = False

    summary = {
        "gate_passed_all_seasons": all_seasons_improved,
        "base_avg_pinball": round(float(base_df["Mean_Pinball_Loss"].mean()), 4),
        "full_tier2_avg_pinball": round(float(full_df["Mean_Pinball_Loss"].mean()), 4),
        "base_avg_mae": round(float(base_df["DAM_MAE"].mean()), 4),
        "full_tier2_avg_mae": round(float(full_df["DAM_MAE"].mean()), 4),
        "seasonal_pinball_improvement_pct": seasonal_improvements,
    }
    return results_df, summary
