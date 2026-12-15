"""
Unit & Causal-Contract Tests for Gujarat Open Access (GERC), Multi-Node Weather,
Two-Stage Causal Forecaster (Stage A/B), and GDAM/DAM/RTM Optimizer.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from gujarat_oa_copilot.config import ConsumerProfile, GERCConfig, OAMode
from gujarat_oa_copilot.data_loader import load_iex_dataset
from gujarat_oa_copilot.forecaster import IEXPriceForecaster
from gujarat_oa_copilot.optimizer import GujaratOABiddingSimulator
from gujarat_oa_copilot.weather import GujaratWeatherClient


def _build_synthetic_continuous_iex(start: str = "2025-05-01", num_days: int = 16) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    ts = pd.date_range(start=start, periods=num_days * 96, freq="15min")
    hr = ts.hour + ts.minute / 60.0
    block_idx = ts.hour * 4 + (ts.minute // 15) + 1
    diurnal = 3.2 + 1.4 * np.sin(2 * np.pi * (hr - 8.0) / 24.0)
    dam = np.clip(diurnal + rng.normal(0, 0.25, len(ts)), 1.5, 9.5)
    gdam = np.clip(dam - 0.35 + rng.normal(0, 0.15, len(ts)), 1.0, 9.5)
    rtm = np.clip(dam + rng.normal(0, 0.35, len(ts)), 1.2, 10.0)
    return pd.DataFrame(
        {
            "Timestamp": ts,
            "Date": ts.normalize(),
            "Block_Index": block_idx,
            "Hour_Float": hr,
            "DAM_MCP": dam,
            "GDAM_MCP": gdam,
            "RTM_MCP": rtm,
            "DAM_IEX_Demand": 8.0 + 2.0 * np.sin(2 * np.pi * hr / 24.0),
            "DAM_IEX_Supply": 10.0 + 1.5 * np.cos(2 * np.pi * hr / 24.0),
        }
    )


class TestGERCConfigAndOptimizer(unittest.TestCase):
    def setUp(self) -> None:
        self.gerc = GERCConfig()

    def test_discom_tou_tariffs(self) -> None:
        self.assertAlmostEqual(self.gerc.get_discom_variable_tariff(2.0), 7.30, places=2)
        self.assertAlmostEqual(self.gerc.get_discom_variable_tariff(8.5), 8.15, places=2)
        self.assertAlmostEqual(self.gerc.get_discom_variable_tariff(19.0), 8.15, places=2)
        self.assertAlmostEqual(self.gerc.get_discom_variable_tariff(13.0), 6.85, places=2)

    def test_breakeven_identity_66kv(self) -> None:
        for hour in [2.0, 9.0, 14.0, 20.0]:
            discom_rate = self.gerc.get_discom_variable_tariff(hour)
            be_mcp = self.gerc.get_breakeven_mcp(discom_rate, mode=OAMode.EHV_66KV_STANDARD)
            landed = self.gerc.get_oa_landed_cost(be_mcp, mode=OAMode.EHV_66KV_STANDARD)
            self.assertAlmostEqual(landed, discom_rate, places=5)

    def test_breakeven_identity_11_33kv(self) -> None:
        discom_rate = self.gerc.get_discom_variable_tariff(9.0)
        be_mcp = self.gerc.get_breakeven_mcp(discom_rate, mode=OAMode.HT_11_33KV_STANDARD)
        landed = self.gerc.get_oa_landed_cost(be_mcp, mode=OAMode.HT_11_33KV_STANDARD)
        self.assertAlmostEqual(landed, discom_rate, places=5)

    def test_weather_client_enrichment_multi_node(self) -> None:
        dates = pd.date_range("2025-07-01", periods=1, freq="D")
        rows = [
            {
                "Timestamp": dates[0] + pd.Timedelta(minutes=(b - 1) * 15),
                "Date": dates[0],
                "Block_Index": b,
                "Hour_Float": (b - 1) * 0.25,
                "DAM_MCP": 3.0,
                "RTM_MCP": 3.0,
            }
            for b in range(1, 97)
        ]
        sample_df = pd.DataFrame(rows)
        client = GujaratWeatherClient(
            cache_path="/tmp/nonexistent_kutch_cache.csv",
            multi_node_cache_path="/tmp/nonexistent_multi_cache.csv",
        )
        enriched, meta = client.enrich_iex_dataframe(sample_df, use_live_api=False)
        for col in client.WEATHER_FEATURES:
            self.assertIn(col, enriched.columns)
            self.assertFalse(enriched[col].isna().any())
        midday_solar = enriched.loc[enriched["Hour_Float"] == 12.5, "Solar_Radiation_Wm2"].iloc[0]
        midnight_solar = enriched.loc[enriched["Hour_Float"] == 1.0, "Solar_Radiation_Wm2"].iloc[0]
        self.assertGreater(midday_solar, midnight_solar)
        # Verify pan-India weighted temp and node diversity
        self.assertTrue(np.allclose(enriched["Temp_C"], enriched["LoadHub_Temp_C"]))
        self.assertFalse(np.allclose(enriched["Delhi_Temp_C"], enriched["Chennai_Temp_C"]))
        self.assertEqual(set(meta["pan_india_nodes"]), {"ahmedabad_load", "delhi_load", "mumbai_load", "chennai_load"})

    def test_previous_runs_payload_parsing(self) -> None:
        payload = {
            "hourly": {
                "time": ["2025-07-01T00:00", "2025-07-01T01:00"],
                "temperature_2m_previous_day1": [28.1, 27.9],
                "relative_humidity_2m_previous_day1": [75, 77],
                "shortwave_radiation_previous_day1": [0.0, 0.0],
                "wind_speed_100m_previous_day1": [21.5, 22.0],
                "cloud_cover_previous_day1": [40, 45],
            }
        }
        parsed = GujaratWeatherClient._parse_hourly_payload(payload, suffix="_previous_day1")
        self.assertEqual(len(parsed), 2)
        self.assertAlmostEqual(parsed["Temp_C"].iloc[0], 28.1)
        self.assertAlmostEqual(parsed["Wind_Speed_100m_kmh"].iloc[1], 22.0)

    def test_ai_strategy_never_exceeds_discom_cost(self) -> None:
        dates = pd.date_range("2025-07-01", periods=2, freq="D")
        rows = []
        for d in dates:
            for b in range(1, 97):
                hr = (b - 1) * 0.25
                dam_mcp = 2.10 if 8.0 <= hr <= 16.0 else 5.50
                rtm_mcp = 1.95 if 12.0 <= hr <= 15.0 else 5.80
                rows.append(
                    {
                        "Date": d,
                        "Block_Index": b,
                        "Hour_Float": hr,
                        "DAM_MCP": dam_mcp,
                        "RTM_MCP": rtm_mcp,
                        "Pred_DAM_P25": dam_mcp - 0.3,
                        "Pred_DAM_P50": dam_mcp,
                        "Pred_DAM_P75": dam_mcp + 0.3,
                        "Pred_RTM_P50": rtm_mcp,
                    }
                )
        test_df = pd.DataFrame(rows)
        sim = GujaratOABiddingSimulator(self.gerc, ConsumerProfile(base_load_mw=4.0, flex_load_mw=1.0))
        sim_df, summary = sim.simulate_mode(test_df, mode=OAMode.EHV_66KV_STANDARD)
        self.assertTrue(np.all(sim_df["Rate_S2_AI"] <= sim_df["DISCOM_Rate"] + 1e-6))
        self.assertGreater(summary["savings_pct_ai_shift"], summary["savings_pct_ai"])
        self.assertGreater(summary["savings_pct_ai"], 0.0)

    def test_green_oa_activates_gdam_mcp(self) -> None:
        dates = pd.date_range("2025-07-01", periods=1, freq="D")
        rows = []
        for b in range(1, 97):
            hr = (b - 1) * 0.25
            rows.append(
                {
                    "Date": dates[0],
                    "Block_Index": b,
                    "Hour_Float": hr,
                    "DAM_MCP": 7.50,
                    "GDAM_MCP": 2.00,
                    "RTM_MCP": 7.80,
                    "Pred_DAM_P25": 7.00,
                    "Pred_DAM_P50": 7.50,
                    "Pred_DAM_P75": 8.00,
                    "Pred_GDAM_P25": 1.80,
                    "Pred_GDAM_P50": 2.00,
                    "Pred_GDAM_P75": 2.20,
                    "Pred_StageA_RTM_P50": 7.80,
                    "Pred_StageB_RTM_P50": 7.80,
                    "Pred_RTM_P50": 7.80,
                }
            )
        test_df = pd.DataFrame(rows)
        sim = GujaratOABiddingSimulator(self.gerc, ConsumerProfile(base_load_mw=4.0, flex_load_mw=1.0))
        sim_df, summary = sim.simulate_mode(test_df, mode=OAMode.HT_11_33KV_GREEN_CAPTIVE)
        self.assertEqual(summary["day_ahead_market_used"], "GDAM")
        self.assertTrue(np.allclose(sim_df["DA_MCP_Used"], 2.00))
        self.assertGreater(summary["dam_energy_share_pct"], 90.0)

    def test_tune_hyperparameters_walk_forward(self) -> None:
        rng = np.random.default_rng(7)
        n_rows = 240
        train_df = pd.DataFrame(
            {
                "f1": rng.normal(0, 1, size=n_rows),
                "f2": rng.uniform(0, 10, size=n_rows),
                "DAM_MCP": rng.uniform(1.5, 6.0, size=n_rows),
            }
        )
        forecaster = IEXPriceForecaster()
        best_params, best_loss = forecaster.tune_hyperparameters(
            train_df,
            feature_cols=["f1", "f2"],
            target_col="DAM_MCP",
            alpha=0.50,
            n_trials=3,
            n_splits=2,
            embargo_blocks=10,
            verbose=False,
        )
        self.assertIn("max_depth", best_params)
        self.assertIn("learning_rate", best_params)
        self.assertIn("n_estimators", best_params)
        self.assertGreater(best_loss, 0.0)
        self.assertEqual(len(forecaster.tuning_history), 3)


class TestTier1CausalIntegrity(unittest.TestCase):
    def test_time_grid_continuity_and_calendar_lag(self) -> None:
        # 1. Real IEX CSV reindexing produces exact 15-minute calendar grid
        real_df = load_iex_dataset()
        diffs = real_df["Timestamp"].diff().dropna()
        self.assertTrue(diffs.eq(pd.Timedelta("15min")).all())

        # 2. Gapped input raises ValueError in engineer_features
        gapped = _build_synthetic_continuous_iex(num_days=4).drop(index=150).reset_index(drop=True)
        with self.assertRaises(ValueError):
            IEXPriceForecaster.engineer_features(gapped)

        # 3. With a calendar-reindexed missing day (NaNs), shift(2*96) still equals exact 48h
        syn = _build_synthetic_continuous_iex(num_days=5)
        syn.loc[syn["Date"] == pd.Timestamp("2025-05-03"), "DAM_MCP"] = np.nan
        feats = IEXPriceForecaster.engineer_features(syn)
        day5_row = feats.loc[feats["Date"] == pd.Timestamp("2025-05-05")].iloc[0]
        day3_row = feats.loc[feats["Date"] == pd.Timestamp("2025-05-03")].iloc[0]
        day2_row = feats.loc[feats["Date"] == pd.Timestamp("2025-05-02")].iloc[0]
        # 48h prior to May 5 is May 3 (NaN), NOT May 2!
        self.assertTrue(np.isnan(day5_row["DAM_MCP_Lag2d"]))
        self.assertAlmostEqual(day5_row["DAM_MCP_Lag3d"], day2_row["DAM_MCP"])
        self.assertTrue(np.isnan(day3_row["DAM_MCP"]))

    def test_stage_a_stage_b_feature_contract(self) -> None:
        df = _build_synthetic_continuous_iex(num_days=14)
        client = GujaratWeatherClient(
            cache_path="/tmp/nonexistent_kutch_cache.csv",
            multi_node_cache_path="/tmp/nonexistent_multi_cache.csv",
        )
        df, _ = client.enrich_iex_dataframe(df, use_live_api=False)
        forecaster = IEXPriceForecaster({"n_estimators": 20})
        forecaster.fit(df, split_date="2025-05-12")

        # Forbidden current-day / Stage B columns must NEVER appear in Stage A
        forbidden = IEXPriceForecaster.FORBIDDEN_STAGE_A_FEATURES
        self.assertEqual(set(forecaster.active_stage_a_features).intersection(forbidden), set())
        self.assertEqual(set(forecaster.active_stage_a_rtm_features).intersection(forbidden), set())
        self.assertNotIn("DAM_MCP", forecaster.active_stage_a_rtm_features)

        # Stage B MUST contain cleared DAM and session-aligned intraday RTM lags
        for col in ["DAM_MCP", "RTM_MCP_Intraday_Lag6", "RTM_MCP_Intraday_Lag8", "RTM_MCP_Intraday_Lag12"]:
            self.assertIn(col, forecaster.active_stage_b_rtm_features)

        # Stage A Lag1d settled RTM is NaN for Hour_Float >= 10.0, and populated for < 10.0
        feats = IEXPriceForecaster.engineer_features(df)
        late = feats.loc[(feats["Date"] >= "2025-05-03") & (feats["Hour_Float"] >= 10.0), "RTM_MCP_Lag1d_Settled"]
        early = feats.loc[(feats["Date"] >= "2025-05-03") & (feats["Hour_Float"] < 10.0), "RTM_MCP_Lag1d_Settled"]
        self.assertTrue(late.isna().all())
        self.assertFalse(early.isna().any())

        # Session-aligned cutoff: even Block_Index (2nd block of 2-block session) must match odd partner cutoff
        b1_lag6 = feats.loc[feats["Block_Index"] == 11, "RTM_MCP_Intraday_Lag6"].iloc[10]
        b2_lag6 = feats.loc[feats["Block_Index"] == 12, "RTM_MCP_Intraday_Lag6"].iloc[10]
        self.assertAlmostEqual(b1_lag6, b2_lag6)

    def test_zero_lookahead_when_future_rows_poisoned_and_shuffled(self) -> None:
        df = _build_synthetic_continuous_iex(num_days=16)
        client = GujaratWeatherClient(
            cache_path="/tmp/nonexistent_kutch_cache.csv",
            multi_node_cache_path="/tmp/nonexistent_multi_cache.csv",
        )
        forecaster = IEXPriceForecaster({"n_estimators": 25})
        enriched_clean, _ = client.enrich_iex_dataframe(df, use_live_api=False)
        forecaster.fit(enriched_clean, split_date="2025-05-11")

        # Evaluate target timestamp `t` (Day 13, 12:00 PM)
        target_ts = pd.Timestamp("2025-05-13 12:00:00")
        feats_clean = IEXPriceForecaster.engineer_features(enriched_clean)
        pred_clean = forecaster.predict_stage_b(forecaster.predict_stage_a(feats_clean))
        row_clean = pred_clean.loc[pred_clean["Timestamp"] == target_ts].iloc[0]

        # Non-crossing quantile check on all predictions
        self.assertTrue(np.all(pred_clean["Pred_DAM_P25"] <= pred_clean["Pred_DAM_P50"]))
        self.assertTrue(np.all(pred_clean["Pred_DAM_P50"] <= pred_clean["Pred_DAM_P75"]))
        self.assertTrue(np.all(pred_clean["Pred_GDAM_P25"] <= pred_clean["Pred_GDAM_P50"]))
        self.assertTrue(np.all(pred_clean["Pred_GDAM_P50"] <= pred_clean["Pred_GDAM_P75"]))

        # Poison & shuffle future rows (t+1 ... t+96) on raw market dataframe
        poisoned = df.copy()
        t_idx = poisoned.index[poisoned["Timestamp"] == target_ts][0]
        future_slice = slice(t_idx + 1, t_idx + 97)
        rng = np.random.default_rng(99)
        for col in ["DAM_MCP", "GDAM_MCP", "RTM_MCP", "DAM_IEX_Demand", "DAM_IEX_Supply"]:
            vals = poisoned.iloc[future_slice][col].to_numpy().copy()
            rng.shuffle(vals)
            poisoned.iloc[future_slice, poisoned.columns.get_loc(col)] = vals + 9999.0

        enriched_poisoned, _ = client.enrich_iex_dataframe(poisoned, use_live_api=False)
        feats_poisoned = IEXPriceForecaster.engineer_features(enriched_poisoned)
        pred_poisoned = forecaster.predict_stage_b(forecaster.predict_stage_a(feats_poisoned))
        row_poisoned = pred_poisoned.loc[pred_poisoned["Timestamp"] == target_ts].iloc[0]

        for pred_col in [
            "Pred_DAM_P25",
            "Pred_DAM_P50",
            "Pred_DAM_P75",
            "Pred_GDAM_P25",
            "Pred_GDAM_P50",
            "Pred_GDAM_P75",
            "Pred_StageA_RTM_P50",
            "Pred_StageB_RTM_P50",
        ]:
            self.assertEqual(row_clean[pred_col], row_poisoned[pred_col])


if __name__ == "__main__":
    unittest.main()
