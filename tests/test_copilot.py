"""
Comprehensive Unit, Causal-Contract, Scraper-Schema & Ablation Tests
for the Gujarat Open Access (GERC) + IEX AI Bidding Co-Pilot (Tier 1 & Tier 2).
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from gujarat_oa_copilot.ablation import run_seasonal_ablation_gate
from gujarat_oa_copilot.calendar_features import IndianHolidayCalendar
from gujarat_oa_copilot.config import ConsumerProfile, GERCConfig, OAMode
from gujarat_oa_copilot.data_loader import load_iex_dataset
from gujarat_oa_copilot.forecaster import IEXPriceForecaster
from gujarat_oa_copilot.fuel_proxy import FuelMarginalCostProxy
from gujarat_oa_copilot.optimizer import GujaratOABiddingSimulator
from gujarat_oa_copilot.scrapers import GridIndiaScraper, IEXMarketSnapshotScraper, ScraperValidationError
from gujarat_oa_copilot.weather import GujaratWeatherClient


def _build_synthetic_continuous_iex(start: str = "2025-05-01", num_days: int = 16) -> pd.DataFrame:
    """Generates a continuous 15-minute synthetic IEX DAM/GDAM/RTM dataset."""
    rng = np.random.default_rng(123)
    ts = pd.date_range(start=start, periods=num_days * 96, freq="15min")
    hr = ts.hour + ts.minute / 60.0
    block_idx = ts.hour * 4 + (ts.minute // 15) + 1
    diurnal = 3.2 + 1.4 * np.sin(2 * np.pi * (hr - 8.0) / 24.0)
    dam = np.clip(diurnal + rng.normal(0, 0.25, len(ts)), 1.5, 9.5)
    gdam = np.clip(dam - 0.35 + rng.normal(0, 0.15, len(ts)), 1.0, 9.5)
    rtm = np.clip(dam + rng.normal(0, 0.35, len(ts)), 1.2, 10.0)
    demand = 8.0 + 2.0 * np.sin(2 * np.pi * hr / 24.0)
    supply = 10.0 + 1.5 * np.cos(2 * np.pi * hr / 24.0)
    mcv = np.minimum(demand, supply) * 0.72
    return pd.DataFrame(
        {
            "Timestamp": ts,
            "Date": ts.normalize(),
            "Block_Index": block_idx,
            "Hour_Float": hr,
            "DAM_MCP": dam,
            "GDAM_MCP": gdam,
            "RTM_MCP": rtm,
            "DAM_IEX_Demand": demand,
            "DAM_IEX_Supply": supply,
            "DAM_MCV": mcv,
        }
    )


class TestGERCConfigAndOptimizer(unittest.TestCase):
    """Validates GERC tariff math, breakeven identities, and GDAM/DAM/RTM simulation."""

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

    def test_weather_client_enrichment_multi_node_and_physics(self) -> None:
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

        # Solar physics check: midday zenith < 45°, midnight cos(zenith) == 0
        midday = enriched.loc[enriched["Hour_Float"] == 12.5].iloc[0]
        midnight = enriched.loc[enriched["Hour_Float"] == 1.0].iloc[0]
        self.assertGreater(midday["Solar_Radiation_Wm2"], midnight["Solar_Radiation_Wm2"])
        self.assertLess(midday["Solar_Zenith_Deg"], 45.0)
        self.assertAlmostEqual(midnight["Cos_Solar_Zenith"], 0.0)

        # Wind U/V vector magnitude identity
        mag = np.sqrt(enriched["Wind_U_100m_kmh"] ** 2 + enriched["Wind_V_100m_kmh"] ** 2)
        self.assertTrue(np.allclose(mag, enriched["Wind_Speed_100m_kmh"], atol=0.05))

        # Pan-India weighted temp & multi-node diversity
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
                "wind_direction_100m_previous_day1": [230.0, 235.0],
                "cloud_cover_previous_day1": [40, 45],
            }
        }
        parsed = GujaratWeatherClient._parse_hourly_payload(payload, suffix="_previous_day1")
        self.assertEqual(len(parsed), 2)
        self.assertAlmostEqual(parsed["Temp_C"].iloc[0], 28.1)
        self.assertAlmostEqual(parsed["Wind_Direction_100m_Deg"].iloc[1], 235.0)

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
    """Validates time-grid continuity, Stage A/B feature contracts, and zero lookahead."""

    def test_time_grid_continuity_and_calendar_lag(self) -> None:
        real_df = load_iex_dataset()
        diffs = real_df["Timestamp"].diff().dropna()
        self.assertTrue(diffs.eq(pd.Timedelta("15min")).all())

        gapped = _build_synthetic_continuous_iex(num_days=4).drop(index=150).reset_index(drop=True)
        with self.assertRaises(ValueError):
            IEXPriceForecaster.engineer_features(gapped)

        syn = _build_synthetic_continuous_iex(num_days=5)
        syn.loc[syn["Date"] == pd.Timestamp("2025-05-03"), "DAM_MCP"] = np.nan
        feats = IEXPriceForecaster.engineer_features(syn)
        day5_row = feats.loc[feats["Date"] == pd.Timestamp("2025-05-05")].iloc[0]
        day3_row = feats.loc[feats["Date"] == pd.Timestamp("2025-05-03")].iloc[0]
        day2_row = feats.loc[feats["Date"] == pd.Timestamp("2025-05-02")].iloc[0]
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
        df, _ = GridIndiaScraper(cache_path="/tmp/no_gi.csv").enrich_iex_dataframe(df, use_live=False)
        df, _ = IEXMarketSnapshotScraper(cache_path="/tmp/no_w2.csv").enrich_iex_dataframe(df, use_live=False)
        df = IndianHolidayCalendar().enrich_iex_dataframe(df)
        df, _ = FuelMarginalCostProxy(cache_path="/tmp/no_fuel.csv").enrich_iex_dataframe(df)

        forecaster = IEXPriceForecaster({"n_estimators": 20})
        forecaster.fit(df, split_date="2025-05-12")

        forbidden = IEXPriceForecaster.FORBIDDEN_STAGE_A_FEATURES
        self.assertEqual(set(forecaster.active_stage_a_features).intersection(forbidden), set())
        self.assertEqual(set(forecaster.active_stage_a_rtm_features).intersection(forbidden), set())
        self.assertNotIn("DAM_MCP", forecaster.active_stage_a_rtm_features)
        self.assertNotIn("W2_ACP", forecaster.active_stage_a_features)

        for col in ["DAM_MCP", "RTM_MCP_Intraday_Lag6", "RTM_MCP_Intraday_Lag8", "RTM_MCP_Intraday_Lag12"]:
            self.assertIn(col, forecaster.active_stage_b_rtm_features)

        feats = IEXPriceForecaster.engineer_features(df)
        late = feats.loc[(feats["Date"] >= "2025-05-03") & (feats["Hour_Float"] >= 10.0), "RTM_MCP_Lag1d_Settled"]
        early = feats.loc[(feats["Date"] >= "2025-05-03") & (feats["Hour_Float"] < 10.0), "RTM_MCP_Lag1d_Settled"]
        self.assertTrue(late.isna().all())
        self.assertFalse(early.isna().any())

        b1_lag6 = feats.loc[feats["Block_Index"] == 11, "RTM_MCP_Intraday_Lag6"].iloc[10]
        b2_lag6 = feats.loc[feats["Block_Index"] == 12, "RTM_MCP_Intraday_Lag6"].iloc[10]
        self.assertAlmostEqual(b1_lag6, b2_lag6)

    def test_zero_lookahead_when_future_rows_poisoned_and_shuffled(self) -> None:
        df = _build_synthetic_continuous_iex(num_days=16)
        client = GujaratWeatherClient(
            cache_path="/tmp/nonexistent_kutch_cache.csv",
            multi_node_cache_path="/tmp/nonexistent_multi_cache.csv",
        )
        grid = GridIndiaScraper(cache_path="/tmp/no_gi.csv")
        iex_snap = IEXMarketSnapshotScraper(cache_path="/tmp/no_w2.csv")
        cal = IndianHolidayCalendar()
        fuel = FuelMarginalCostProxy(cache_path="/tmp/no_fuel.csv")

        def _enrich_full(raw: pd.DataFrame) -> pd.DataFrame:
            out, _ = client.enrich_iex_dataframe(raw, use_live_api=False)
            out, _ = grid.enrich_iex_dataframe(out, use_live=False)
            out, _ = iex_snap.enrich_iex_dataframe(out, use_live=False)
            out = cal.enrich_iex_dataframe(out)
            out, _ = fuel.enrich_iex_dataframe(out)
            return out

        forecaster = IEXPriceForecaster({"n_estimators": 25})
        enriched_clean = _enrich_full(df)
        forecaster.fit(enriched_clean, split_date="2025-05-11")

        target_ts = pd.Timestamp("2025-05-13 12:00:00")
        feats_clean = IEXPriceForecaster.engineer_features(enriched_clean)
        pred_clean = forecaster.predict_stage_b(forecaster.predict_stage_a(feats_clean))
        row_clean = pred_clean.loc[pred_clean["Timestamp"] == target_ts].iloc[0]

        self.assertTrue(np.all(pred_clean["Pred_DAM_P25"] <= pred_clean["Pred_DAM_P50"]))
        self.assertTrue(np.all(pred_clean["Pred_DAM_P50"] <= pred_clean["Pred_DAM_P75"]))
        self.assertTrue(np.all(pred_clean["Pred_GDAM_P25"] <= pred_clean["Pred_GDAM_P50"]))
        self.assertTrue(np.all(pred_clean["Pred_GDAM_P50"] <= pred_clean["Pred_GDAM_P75"]))

        poisoned = df.copy()
        t_idx = poisoned.index[poisoned["Timestamp"] == target_ts][0]
        future_slice = slice(t_idx + 1, t_idx + 97)
        rng = np.random.default_rng(99)
        for col in ["DAM_MCP", "GDAM_MCP", "RTM_MCP", "DAM_IEX_Demand", "DAM_IEX_Supply", "DAM_MCV"]:
            vals = poisoned.iloc[future_slice][col].to_numpy().copy()
            rng.shuffle(vals)
            poisoned.iloc[future_slice, poisoned.columns.get_loc(col)] = vals + 9999.0

        enriched_poisoned = _enrich_full(poisoned)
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


class TestTier2ContractsAndAblation(unittest.TestCase):
    """Validates scraper schema/freshness contracts, holiday/fuel features, and seasonal ablation."""

    def test_grid_india_schema_unit_normalization_and_bounds(self) -> None:
        raw_mw = pd.DataFrame(
            {
                "Date": ["2025-07-01", "2025-07-02"],
                "AllIndia_Peak_Demand_GW": [215000.0, 218000.0],  # MW -> should auto-convert to GW
                "WR_Peak_Demand_GW": [68000.0, 69500.0],
                "Thermal_Outage_GW": [32000.0, 31500.0],
                "Hydro_Reservoir_Pct": [58.0, 60.0],
                "Coal_Stock_Days": [14.0, 14.2],
            }
        )
        cleaned, report = GridIndiaScraper.validate_grid_india_schema(
            raw_mw, reference_time=pd.Timestamp("2025-07-02 12:00:00"), max_staleness_hours=48.0
        )
        self.assertTrue(report.schema_valid)
        self.assertTrue(report.units_normalized)
        self.assertAlmostEqual(cleaned["AllIndia_Peak_Demand_GW"].iloc[0], 215.0)

        # Out-of-bounds outage fails validation
        bad_bounds = raw_mw.copy()
        bad_bounds.loc[0, "Thermal_Outage_GW"] = -10.0
        with self.assertRaises(ScraperValidationError):
            GridIndiaScraper.validate_grid_india_schema(bad_bounds)

        # Stale feed fails freshness check
        with self.assertRaises(ScraperValidationError):
            GridIndiaScraper.validate_grid_india_schema(
                raw_mw, reference_time=pd.Timestamp("2025-07-10"), max_staleness_hours=48.0
            )

    def test_iex_snapshot_schema_unit_normalization_and_fallback(self) -> None:
        raw_mwh = pd.DataFrame(
            {
                "Date": ["2025-07-01"] * 4,
                "Block_Index": [1, 2, 3, 4],
                "MCP_Rs_kWh": [3500.0, 3400.0, 3300.0, 3200.0],     # Rs./MWh -> Rs./kWh
                "W2_ACP_Rs_kWh": [3650.0, 3550.0, 3300.0, 3200.0],
                "Purchase_Bid_GW": [9500.0, 9200.0, 9000.0, 8800.0], # MW -> GW
                "Sell_Bid_GW": [12000.0, 12100.0, 12300.0, 12500.0],
                "MCV_GW": [6500.0, 6400.0, 6200.0, 6100.0],
            }
        )
        cleaned, report = IEXMarketSnapshotScraper.validate_iex_snapshot_schema(
            raw_mwh, reference_time=pd.Timestamp("2025-07-01 12:00:00")
        )
        self.assertTrue(report.units_normalized)
        self.assertAlmostEqual(cleaned["MCP_Rs_kWh"].iloc[0], 3.50)
        self.assertAlmostEqual(cleaned["Purchase_Bid_GW"].iloc[0], 9.50)

        bad_block = raw_mwh.copy()
        bad_block.loc[0, "Block_Index"] = 99
        with self.assertRaises(ScraperValidationError):
            IEXMarketSnapshotScraper.validate_iex_snapshot_schema(bad_block)

        # Fallback trigger check when live portal unreachable / SPA gated
        df_syn = _build_synthetic_continuous_iex(num_days=4)
        enriched, fb_report = IEXMarketSnapshotScraper(cache_path="/tmp/no_w2.csv").enrich_iex_dataframe(
            df_syn, use_live=False
        )
        self.assertTrue(fb_report.fallback_triggered)
        for col in IEXMarketSnapshotScraper.STAGE_A_FEATURES + IEXMarketSnapshotScraper.STAGE_B_FEATURES:
            self.assertIn(col, enriched.columns)

    def test_holiday_calendar_and_fuel_proxy_contracts(self) -> None:
        dates = pd.to_datetime(["2025-01-14", "2025-01-25", "2025-01-26", "2025-01-27", "2025-10-20"])
        df = pd.DataFrame({"Date": dates})
        cal_df = IndianHolidayCalendar().enrich_iex_dataframe(df)
        self.assertEqual(cal_df.loc[0, "Is_Gujarat_Holiday"], 1)  # Uttarayan
        self.assertEqual(cal_df.loc[1, "Is_Pre_Holiday"], 1)      # Day before Republic Day
        self.assertEqual(cal_df.loc[2, "Is_National_Holiday"], 1) # Republic Day
        self.assertEqual(cal_df.loc[3, "Is_Post_Holiday"], 1)     # Day after Republic Day
        self.assertEqual(cal_df.loc[4, "Is_Diwali_Industrial_Shutdown"], 1)

        fuel_df, fuel_rep = FuelMarginalCostProxy(cache_path="/tmp/no_fuel.csv").enrich_iex_dataframe(df)
        self.assertTrue(fuel_rep.schema_valid)
        self.assertTrue((fuel_df["Fuel_Peaker_Marginal_Cost_Rs_kWh"] > 4.0).all())

        bad_fuel = pd.DataFrame(
            {
                "Date": ["2025-01-01"],
                "GERC_FPPPA_Proxy_Rs_kWh": [99.0],  # violates [0.5, 6.0] bounds
                "Imported_Coal_Cost_Index": [120.0],
                "Gas_LNG_Peaker_Cost_Rs_kWh": [8.5],
            }
        )
        with self.assertRaises(ScraperValidationError):
            FuelMarginalCostProxy.validate_fuel_schema(bad_fuel)

    def test_seasonal_ablation_gate_runs_cleanly(self) -> None:
        df = _build_synthetic_continuous_iex(start="2025-04-01", num_days=30)
        df, _ = GujaratWeatherClient(
            cache_path="/tmp/no_k.csv", multi_node_cache_path="/tmp/no_m.csv"
        ).enrich_iex_dataframe(df, use_live_api=False)
        df, _ = GridIndiaScraper(cache_path="/tmp/no_gi.csv").enrich_iex_dataframe(df, use_live=False)
        df, _ = IEXMarketSnapshotScraper(cache_path="/tmp/no_w2.csv").enrich_iex_dataframe(df, use_live=False)
        df = IndianHolidayCalendar().enrich_iex_dataframe(df)
        df, _ = FuelMarginalCostProxy(cache_path="/tmp/no_fuel.csv").enrich_iex_dataframe(df)

        seasons = [
            ("Spring_Test", "2025-04-15", "2025-04-22"),
            ("LateApr_Test", "2025-04-23", "2025-04-30"),
        ]
        res_df, summary = run_seasonal_ablation_gate(
            df, params={"n_estimators": 20}, seasons=seasons, verbose=False
        )
        self.assertEqual(len(res_df), 8)  # 4 tiers x 2 seasons
        self.assertIn("gate_passed_all_seasons", summary)
        self.assertGreater(summary["base_avg_pinball"], 0.0)


if __name__ == "__main__":
    unittest.main()
