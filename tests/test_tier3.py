"""
Tier 3 Verification Suite: OOF Stacking, Residual LightGBM Quantiles, Rolling CQR,
Spike Hurdle Model, CVaR Bid Laddering, and HiGHS MILP Load Shifting.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from gujarat_oa_copilot.calendar_features import IndianHolidayCalendar
from gujarat_oa_copilot.config import ConsumerProfile, GERCConfig, OAMode
from gujarat_oa_copilot.forecaster import IEXPriceForecaster
from gujarat_oa_copilot.fuel_proxy import FuelMarginalCostProxy
from gujarat_oa_copilot.milp_optimizer import (
    MILPLoadShifter,
    SCENARIO_PROBS,
    build_bid_ladder,
    cvar_holdback_grid,
    solve_cvar_holdback_lp,
)
from gujarat_oa_copilot.optimizer import GujaratOABiddingSimulator
from gujarat_oa_copilot.probabilistic import (
    ExpandingWindowOOFStacker,
    ProbabilisticQuantileForecaster,
    SpikeRegimeModel,
    enforce_monotone_quantiles,
)
from gujarat_oa_copilot.scrapers import GridIndiaScraper, IEXMarketSnapshotScraper
from gujarat_oa_copilot.weather import GujaratWeatherClient


def _build_heteroskedastic_iex(start: str = "2025-01-01", num_days: int = 150, seed: int = 42) -> pd.DataFrame:
    """Generates a continuous 15-min heteroskedastic dataset (higher evening variance, no spikes)."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start=start, periods=num_days * 96, freq="15min")
    hr = ts.hour + ts.minute / 60.0
    block_idx = ts.hour * 4 + (ts.minute // 15) + 1
    sigma = np.where((hr >= 18.0) & (hr < 22.0), 0.70, 0.30)
    dam = np.clip(4.0 + 1.5 * np.sin(2 * np.pi * (hr - 8.0) / 24.0) + rng.normal(0.0, sigma), 0.5, 11.5)
    gdam = np.clip(dam - 0.3, 0.5, 11.5)
    rtm = np.clip(dam + rng.normal(0.0, 0.3, len(ts)), 0.5, 11.5)
    demand = 10.0 + 2.0 * np.sin(2 * np.pi * hr / 24.0)
    supply = 12.0 + 1.5 * np.cos(2 * np.pi * hr / 24.0)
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


class TestTier3Probabilistic(unittest.TestCase):
    """Tests OOF stacking, CQR calibration, monotonicity, causality, and spike hurdle."""

    @classmethod
    def setUpClass(cls) -> None:
        raw = _build_heteroskedastic_iex(num_days=150, seed=77)
        cls.feat_df = IEXPriceForecaster.engineer_features(raw)
        cls.feat_cols = [
            "Sin_Hour",
            "Cos_Hour",
            "IsWeekend",
            "Sin_DOY",
            "Cos_DOY",
            "DAM_MCP_Lag2d",
            "DAM_MCP_Lag7d",
            "DAM_MCP_Roll7d_Block",
        ]
        cutoff = pd.Timestamp("2025-01-01") + pd.Timedelta(days=110)
        cls.train_df = cls.feat_df[cls.feat_df["Date"] < cutoff].copy()
        cls.test_df = cls.feat_df[cls.feat_df["Date"] >= cutoff].copy()

        cls.model = ProbabilisticQuantileForecaster(
            target="DAM_MCP",
            prefix="DAM",
            baseline_col="DAM_MCP_RollMedian7d_Block",
            calibration_days=30,
            n_oof_folds=3,
            lstm_epochs=1,
            lgb_params={"n_estimators": 60},
            fit_spike=False,
        )
        cls.model.fit(cls.train_df, cls.feat_cols)

    def test_calibration_and_sharpness_static_and_rolling(self) -> None:
        train_y = self.train_df["DAM_MCP"].dropna().to_numpy()
        uncond_width_80 = float(np.quantile(train_y, 0.90) - np.quantile(train_y, 0.10))

        for rolling_mode in [False, True]:
            preds = self.model.predict(self.test_df, y_true=self.test_df["DAM_MCP"], rolling=rolling_mode)
            overall_eval = self.model.evaluate(self.test_df["DAM_MCP"], preds)
            self.assertLess(overall_eval["width_80"], uncond_width_80)

            # Split 40-day test into 3 consecutive rolling windows
            test_dates = np.sort(self.test_df["Date"].unique())
            date_windows = np.array_split(test_dates, 3)
            for win_dates in date_windows:
                mask = self.test_df["Date"].isin(win_dates).to_numpy()
                win_eval = self.model.evaluate(
                    self.test_df.loc[mask, "DAM_MCP"], preds.loc[mask]
                )
                self.assertLessEqual(
                    abs(win_eval["coverage_50"] - 0.50),
                    0.05,
                    msg=f"rolling={rolling_mode} cov50={win_eval['coverage_50']}",
                )
                self.assertLessEqual(
                    abs(win_eval["coverage_80"] - 0.80),
                    0.05,
                    msg=f"rolling={rolling_mode} cov80={win_eval['coverage_80']}",
                )

    def test_monotonicity_and_non_crossing(self) -> None:
        crossing_input = np.array([[5.0, 2.0, 3.0, 4.0, 1.0], [-1.0, 15.0, 6.0, 7.0, 8.0]])
        fixed = enforce_monotone_quantiles(crossing_input)
        self.assertTrue(np.all(np.diff(fixed, axis=1) >= 0.0))
        self.assertTrue(np.all((fixed >= 0.1) & (fixed <= 12.0)))

        preds = self.model.predict(self.test_df, y_true=self.test_df["DAM_MCP"], rolling=True)
        q_mat = preds[["Pred_DAM_P10", "Pred_DAM_P25", "Pred_DAM_P50", "Pred_DAM_P75", "Pred_DAM_P90"]].to_numpy()
        self.assertTrue(np.all(np.diff(q_mat, axis=1) >= -1e-12))
        ev = self.model.evaluate(self.test_df["DAM_MCP"], preds)
        self.assertEqual(ev["crossings_after_sort"], 0)

    def test_oof_stacker_zero_future_leakage(self) -> None:
        clean_train = self.train_df.dropna(subset=["DAM_MCP_RollMedian7d_Block", "DAM_MCP_SeqLag8d"]).copy()
        dates = np.sort(clean_train["Date"].unique())
        chunks = np.array_split(dates, 4)  # n_folds=3 -> 4 chunks

        s1 = ExpandingWindowOOFStacker(
            target="DAM_MCP", baseline_col="DAM_MCP_RollMedian7d_Block", n_folds=3, embargo_days=2, lstm_epochs=1
        )
        oof_clean = s1.fit_transform(clean_train)

        # Chunk 0 must be all NaN
        c0_mask = clean_train["Date"].isin(chunks[0]).to_numpy()
        self.assertTrue(oof_clean.loc[c0_mask].isna().all().all())

        # Poison all rows after chunk 1's end (+9999.0)
        c1_end = pd.Timestamp(chunks[1][-1])
        poisoned = clean_train.copy()
        after_mask = poisoned["Date"] > c1_end
        poisoned.loc[after_mask, "DAM_MCP"] += 9999.0
        for k in range(2, 9):
            poisoned.loc[after_mask, f"DAM_MCP_SeqLag{k}d"] += 9999.0

        s2 = ExpandingWindowOOFStacker(
            target="DAM_MCP", baseline_col="DAM_MCP_RollMedian7d_Block", n_folds=3, embargo_days=2, lstm_epochs=1
        )
        oof_poisoned = s2.fit_transform(poisoned)

        c1_mask = clean_train["Date"].isin(chunks[1]).to_numpy()
        np.testing.assert_allclose(
            oof_clean.loc[c1_mask].to_numpy(),
            oof_poisoned.loc[c1_mask].to_numpy(),
            atol=1e-6,
        )

    def test_residual_baseline_causality(self) -> None:
        target_date = pd.Timestamp("2025-02-15")
        block = 37
        actual_val = self.feat_df.loc[
            (self.feat_df["Date"] == target_date) & (self.feat_df["Block_Index"] == block),
            "DAM_MCP_RollMedian7d_Block",
        ].iloc[0]
        lag_dates = [target_date - pd.Timedelta(days=d) for d in range(2, 9)]
        expected_med = self.feat_df.loc[
            self.feat_df["Date"].isin(lag_dates) & (self.feat_df["Block_Index"] == block),
            "DAM_MCP",
        ].median()
        self.assertAlmostEqual(actual_val, expected_med, places=6)

    def test_rolling_conformal_causality(self) -> None:
        target_date = pd.Timestamp(np.sort(self.test_df["Date"].unique())[20])
        preds_clean = self.model.predict(self.test_df, y_true=self.test_df["DAM_MCP"], rolling=True)

        y_poisoned = self.test_df["DAM_MCP"].copy()
        poison_mask = self.test_df["Date"] >= (target_date - pd.Timedelta(days=1))
        y_poisoned.loc[poison_mask] = 9999.0
        preds_poisoned = self.model.predict(self.test_df, y_true=y_poisoned, rolling=True)

        row_mask = (self.test_df["Date"] == target_date).to_numpy()
        for col in ["Pred_DAM_P10", "Pred_DAM_P25", "Pred_DAM_P50", "Pred_DAM_P75", "Pred_DAM_P90"]:
            np.testing.assert_array_equal(
                preds_clean.loc[row_mask, col].to_numpy(),
                preds_poisoned.loc[row_mask, col].to_numpy(),
            )

    def test_spike_regime_model(self) -> None:
        rng = np.random.default_rng(101)
        n = 2000
        hr = np.tile(np.arange(96) / 4.0, n // 96 + 1)[:n]
        is_eve = ((hr >= 18.0) & (hr < 22.0)).astype(float)
        spike_draw = (rng.random(n) < (0.25 * is_eve)).astype(float)
        y = np.where(spike_draw == 1.0, 10.0, 3.5 + 0.5 * is_eve + rng.normal(0, 0.3, n))
        X = pd.DataFrame({"hr": hr, "is_eve": is_eve, "noise": rng.normal(0, 1, n)})

        split = 1400
        sm = SpikeRegimeModel(threshold=8.0, lgb_params={"n_estimators": 60})
        sm.fit(X.iloc[:split], y[:split])
        preds = sm.predict(X.iloc[split:], prefix="DAM")

        prob = preds["Pred_DAM_Spike_Prob"].to_numpy()
        s_price = preds["Pred_DAM_Spike_Price"].to_numpy()
        hurdle = preds["Pred_DAM_Hurdle_Mean"].to_numpy()

        self.assertTrue(np.all((prob >= 0.0) & (prob <= 1.0)))
        self.assertTrue(np.all((s_price >= 8.0) & (s_price <= 12.0)))
        self.assertTrue(np.all(np.isfinite(hurdle)))

        labels = (y[split:] > 8.0).astype(int)
        brier = float(np.mean((prob - labels) ** 2))
        brier_clim = float(np.mean((sm.train_spike_rate - labels) ** 2))
        self.assertLess(brier, brier_clim)


class TestTier3MILPAndCVaR(unittest.TestCase):
    """Tests HiGHS MILP feasibility/conservation, Rockafellar-Uryasev CVaR LP, and bid ladders."""

    def test_milp_feasibility_conservation_and_bounds(self) -> None:
        gerc = GERCConfig()
        consumer = ConsumerProfile(base_load_mw=4.0, flex_load_mw=1.0)
        shifter = MILPLoadShifter(consumer, gerc)

        hr = np.arange(96) / 4.0
        rate = 7.3 - 1.5 * ((hr >= 10.0) & (hr < 16.0)) + 0.8 * ((hr >= 18.0) & (hr < 22.0))
        sol = shifter.solve_day(rate)

        self.assertTrue(sol["success"])
        self.assertFalse(sol["fallback"])
        f = sol["flex_mw"]
        total_p = consumer.base_load_mw + f

        # 1. Daily energy conservation
        self.assertAlmostEqual(float(np.sum(total_p) * 0.25), consumer.total_avg_load_mw * 24.0, places=6)
        # 2. 0.1 MW lot granularity
        self.assertTrue(np.allclose(f / 0.1, np.round(f / 0.1), atol=1e-6))
        # 3. Minimum continuous ON time (>= 8 blocks for any run starting inside the day)
        u = (f > 1e-6).astype(int)
        for t in range(1, 96):
            if u[t] == 1 and u[t - 1] == 0:
                run_len = 0
                k = t
                while k < 96 and u[k] == 1:
                    run_len += 1
                    k += 1
                self.assertTrue(run_len >= consumer.min_up_blocks or k == 96)
        # 4. Ramp limits including boundaries vs 1.0 MW
        diffs = np.abs(np.diff(np.concatenate([[consumer.flex_load_mw], f, [consumer.flex_load_mw]])))
        self.assertLessEqual(float(np.max(diffs)), consumer.ramp_mw_per_block + 1e-6)
        # 5. Contract demand & starts limits
        self.assertLessEqual(float(np.max(total_p)), consumer.contract_demand_mw + 1e-6)
        self.assertLessEqual(sol["starts"], consumer.max_starts_per_day)
        # 6. Flex energy cost strictly cheaper than flat
        self.assertLess(float(np.sum(f * rate)), float(np.sum(consumer.flex_load_mw * rate)))

        # Tight Contract Demand (5600 kVA -> 5.32 MW)
        tight_consumer = ConsumerProfile(base_load_mw=4.0, flex_load_mw=1.0, contract_demand_kva=5600.0)
        tight_sol = MILPLoadShifter(tight_consumer, gerc).solve_day(rate)
        self.assertTrue(tight_sol["success"])
        self.assertLessEqual(float(np.max(tight_consumer.base_load_mw + tight_sol["flex_mw"])), 5.32 + 1e-6)

        # Infeasible Contract Demand (3000 kVA -> 2.85 MW < base 4.0 MW)
        infeas_consumer = ConsumerProfile(base_load_mw=4.0, flex_load_mw=1.0, contract_demand_kva=3000.0)
        infeas_sol = MILPLoadShifter(infeas_consumer, gerc).solve_day(rate)
        self.assertTrue(infeas_sol["fallback"])

    def test_cvar_grid_matches_rockafellar_uryasev_lp(self) -> None:
        rng = np.random.default_rng(55)
        for _ in range(15):
            da_c = np.sort(rng.uniform(4.5, 8.2, size=5))
            rtm_c = np.sort(rng.uniform(4.2, 8.5, size=5))
            h_lp, lp_obj = solve_cvar_holdback_lp(da_c, rtm_c, SCENARIO_PROBS, beta=0.90, lam=0.5, h_max=0.5)
            h_grid, grid_obj, _ = cvar_holdback_grid(
                da_c[None, :], rtm_c[None, :], SCENARIO_PROBS, beta=0.90, lam=0.5, h_max=0.5, n_grid=21
            )
            self.assertLessEqual(lp_obj, float(grid_obj[0]) + 1e-9)
            self.assertLessEqual(float(grid_obj[0]) - lp_obj, 0.02)
            self.assertGreaterEqual(h_lp, 0.0)
            self.assertLessEqual(h_lp, 0.5)

    def test_bid_ladder_lot_sizes_and_monotone_prices(self) -> None:
        q = np.array([[2.0, 2.5, 3.0, 3.5, 4.0], [2.2, 2.7, 3.2, 3.8, 4.4]])
        ceil = np.array([4.20, 4.20])
        rtm_c = np.array([[5.5, 5.8, 6.0, 6.3, 6.8], [5.4, 5.7, 6.1, 6.4, 6.9]])
        h = np.array([0.25, 0.0])

        lad = build_bid_ladder(
            q=q, ceil=ceil, rtm_cost=rtm_c, probs=SCENARIO_PROBS,
            lam=0.5, beta=0.90, eta=0.9356, adder=3.6309,
            base_mw=4.0, flex_mw=1.0, h=h, lot=0.1, oa_min=1.0,
        )
        for key in ["mw_a", "mw_b", "mw_c"]:
            self.assertTrue(np.allclose(lad[key] / 0.1, np.round(lad[key] / 0.1), atol=1e-6))
        self.assertTrue(np.all(lad["price_a"] >= lad["price_b"] - 1e-9))
        self.assertTrue(np.all(lad["price_b"] >= lad["price_c"] - 1e-9))
        self.assertTrue(np.all(lad["price_a"] <= ceil + 1e-9))

        # Below OA minimum (0.8 MW < 1.0 MW) -> all ladder MWs must be 0
        lad_small = build_bid_ladder(
            q=q, ceil=ceil, rtm_cost=rtm_c, probs=SCENARIO_PROBS,
            lam=0.5, beta=0.90, eta=0.9356, adder=3.6309,
            base_mw=0.6, flex_mw=0.2, h=np.zeros(2), lot=0.1, oa_min=1.0,
        )
        self.assertTrue(np.all(lad_small["mw_a"] + lad_small["mw_b"] + lad_small["mw_c"] == 0.0))

    def test_end_to_end_tier3_integration(self) -> None:
        raw = _build_heteroskedastic_iex(start="2025-04-01", num_days=45, seed=9)
        df, _ = GujaratWeatherClient(
            cache_path="/tmp/no_k_t3.csv", multi_node_cache_path="/tmp/no_m_t3.csv"
        ).enrich_iex_dataframe(raw, use_live_api=False)
        df, _ = GridIndiaScraper(cache_path="/tmp/no_gi_t3.csv").enrich_iex_dataframe(df, use_live=False)
        df, _ = IEXMarketSnapshotScraper(cache_path="/tmp/no_w2_t3.csv").enrich_iex_dataframe(df, use_live=False)
        df = IndianHolidayCalendar().enrich_iex_dataframe(df)
        df, _ = FuelMarginalCostProxy(cache_path="/tmp/no_fuel_t3.csv").enrich_iex_dataframe(df)

        forecaster = IEXPriceForecaster({"n_estimators": 25})
        test_df, metrics = forecaster.fit_and_evaluate(
            df,
            split_date="2025-05-05",
            probabilistic=True,
            prob_params={
                "calibration_days": 5,
                "n_oof_folds": 2,
                "lstm_epochs": 1,
                "lgb_params": {"n_estimators": 40},
            },
        )

        self.assertIn("tier3", metrics)
        self.assertIn("DAM", metrics["tier3"])
        self.assertIn("GDAM", metrics["tier3"])
        for col in ["Pred_DAM_P10", "Pred_DAM_P25", "Pred_DAM_P50", "Pred_DAM_P75", "Pred_DAM_P90"]:
            self.assertIn(col, test_df.columns)
        q_mat = test_df[["Pred_DAM_P10", "Pred_DAM_P25", "Pred_DAM_P50", "Pred_DAM_P75", "Pred_DAM_P90"]].to_numpy()
        self.assertTrue(np.all(np.diff(q_mat, axis=1) >= -1e-12))

        sim = GujaratOABiddingSimulator(GERCConfig(), ConsumerProfile(base_load_mw=4.0, flex_load_mw=1.0))
        for mode in [OAMode.EHV_66KV_STANDARD, OAMode.HT_11_33KV_STANDARD, OAMode.HT_11_33KV_GREEN_CAPTIVE]:
            sim_df, summary = sim.simulate_mode(test_df, mode=mode)
            self.assertTrue(np.all(sim_df["Rate_S2_AI"] <= sim_df["DISCOM_Rate"] + 1e-6))
            self.assertTrue(np.all(sim_df["Rate_S3_AI_Shift"] <= sim_df["DISCOM_Rate"] + 1e-6))
            self.assertEqual(summary["milp_days_fallback"], 0)
            for _, dg in sim_df.groupby("Date"):
                self.assertAlmostEqual(
                    float(dg["Shifted_Load_kWh"].sum()),
                    float(dg["Standard_Load_kWh"].sum()),
                    places=4,
                )


if __name__ == "__main__":
    unittest.main()
