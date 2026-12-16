"""
Tier 4 Production Verification Suite:
  1. GERC Tariff Order Regression Suite (FY 2024-25 / FY 2025-26 / FY 2026-27)
  2. Chaos & Operational Resilience Suite (Open-Meteo timeout, malformed IEX CSV,
     leap-day & tz/DST timestamps, infeasible MILP & degraded Stage A fallbacks)
  3. 90-Day Strict Chronological Shadow-Trading Replay, Drift Alerting & DuckDB/Parquet Audit
  4. FastAPI Production Backend & Operator Sign-Off Endpoints
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import requests
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from gujarat_oa_copilot.api import create_app
from gujarat_oa_copilot.audit_store import AuditStore
from gujarat_oa_copilot.calendar_features import IndianHolidayCalendar
from gujarat_oa_copilot.config import (
    ConsumerProfile,
    GERC_TARIFF_ORDERS,
    GERCConfig,
    OAMode,
    get_gerc_tariff_order,
)
from gujarat_oa_copilot.data_loader import parse_iex_dataframe
from gujarat_oa_copilot.forecaster import IEXPriceForecaster
from gujarat_oa_copilot.fuel_proxy import FuelMarginalCostProxy
from gujarat_oa_copilot.monitoring import DriftAndPnLMonitor, compute_psi
from gujarat_oa_copilot.orchestrator import TradingDAGOrchestrator, mask_market_data_as_of
from gujarat_oa_copilot.scrapers import GridIndiaScraper, IEXMarketSnapshotScraper
from gujarat_oa_copilot.shadow_replay import ShadowTradingReplayHarness
from gujarat_oa_copilot.weather import GujaratWeatherClient


def _build_enriched_market_dataset(start: str = "2025-04-01", num_days: int = 115, seed: int = 2026) -> pd.DataFrame:
    """Builds a continuous 15-min synthetic market dataset enriched with offline Tier 2 signals."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start=start, periods=num_days * 96, freq="15min")
    hr = ts.hour + ts.minute / 60.0
    block_idx = ts.hour * 4 + (ts.minute // 15) + 1
    # Midday solar dip (~2.2 Rs/kWh) and evening peak (~6.2 Rs/kWh) for realistic OA arbitrage
    diurnal = 3.6 - 1.35 * ((hr >= 10.0) & (hr < 16.5)) + 2.2 * ((hr >= 18.0) & (hr < 22.5))
    dam = np.clip(diurnal + rng.normal(0.0, 0.25, len(ts)), 1.2, 9.8)
    gdam = np.clip(dam - 0.25 + rng.normal(0.0, 0.15, len(ts)), 1.0, 9.8)
    rtm = np.clip(dam + rng.normal(0.0, 0.30, len(ts)), 1.1, 10.0)
    demand = 10.5 + 2.2 * np.sin(2 * np.pi * hr / 24.0)
    supply = 13.0 + 1.8 * np.cos(2 * np.pi * hr / 24.0)
    mcv = np.minimum(demand, supply) * 0.74

    raw = pd.DataFrame(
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
    w_client = GujaratWeatherClient(
        cache_path="/tmp/nonexistent_k_t4.csv",
        multi_node_cache_path="/tmp/nonexistent_m_t4.csv",
    )
    out, _ = w_client.enrich_iex_dataframe(raw, use_live_api=False)
    out, _ = GridIndiaScraper(cache_path="/tmp/no_gi_t4.csv").enrich_iex_dataframe(out, use_live=False)
    out, _ = IEXMarketSnapshotScraper(cache_path="/tmp/no_w2_t4.csv").enrich_iex_dataframe(out, use_live=False)
    out = IndianHolidayCalendar().enrich_iex_dataframe(out)
    out, _ = FuelMarginalCostProxy(cache_path="/tmp/no_fuel_t4.csv").enrich_iex_dataframe(out)
    return out


class TestTier4TariffRegression(unittest.TestCase):
    """Pins official GERC tariff order fixtures across FY 2024-25, FY 2025-26, and FY 2026-27."""

    def test_pinned_gerc_tariff_orders_and_breakeven_identities(self) -> None:
        expected_fixtures = {
            "FY2024-25": {
                "version": "GERC_HTP_I_FY2024_25",
                "66kv_loss_factor": 0.9346,
                "66kv_adder": 3.5450,
                "66kv_be_normal": 3.46,
                "11_33kv_loss_factor": 0.8636,
                "11_33kv_adder": 4.1250,
            },
            "FY2025-26": {
                "version": "GERC_HTP_I_FY2025_26",
                "66kv_loss_factor": 0.9356,
                "66kv_adder": 3.6309,
                "66kv_be_normal": 3.43,
                "11_33kv_loss_factor": 0.8654,
                "11_33kv_adder": 4.2309,
            },
            "FY2026-27": {
                "version": "GERC_HTP_I_FY2026_27",
                "66kv_loss_factor": 0.9365,
                "66kv_adder": 3.6950,
                "66kv_be_normal": 3.47,
                "11_33kv_loss_factor": 0.8677,
                "11_33kv_adder": 4.3150,
            },
        }
        hashes = set()
        for fy, pin in expected_fixtures.items():
            cfg = get_gerc_tariff_order(fy)
            self.assertEqual(cfg.tariff_version, pin["version"])
            hashes.add(cfg.tariff_hash())

            b_66 = cfg.get_cost_stack_breakdown(OAMode.EHV_66KV_STANDARD)
            self.assertAlmostEqual(b_66["net_delivery_factor"], pin["66kv_loss_factor"], places=4)
            self.assertAlmostEqual(b_66["fixed_oa_adder_rs_kwh"], pin["66kv_adder"], places=4)
            self.assertAlmostEqual(b_66["breakeven_mcp_normal_rs_kwh"], pin["66kv_be_normal"], places=2)

            b_ht = cfg.get_cost_stack_breakdown(OAMode.HT_11_33KV_STANDARD)
            self.assertAlmostEqual(b_ht["net_delivery_factor"], pin["11_33kv_loss_factor"], places=4)
            self.assertAlmostEqual(b_ht["fixed_oa_adder_rs_kwh"], pin["11_33kv_adder"], places=4)

            # Breakeven parity identity across all modes and ToU windows
            for mode in (OAMode.EHV_66KV_STANDARD, OAMode.HT_11_33KV_STANDARD, OAMode.HT_11_33KV_GREEN_CAPTIVE):
                for hr in (2.0, 9.0, 14.0, 20.0):
                    d_rate = cfg.get_discom_variable_tariff(hr)
                    be_mcp = cfg.get_breakeven_mcp(d_rate, mode=mode)
                    self.assertAlmostEqual(cfg.get_oa_landed_cost(be_mcp, mode=mode), d_rate, places=5)

        self.assertEqual(len(hashes), 3)
        with self.assertRaises(KeyError):
            get_gerc_tariff_order("FY2019-20")


class TestTier4ChaosAndResilience(unittest.TestCase):
    """Simulates timeouts, corrupted CSV records, leap/DST timestamps, and infeasible MILPs."""

    def test_open_meteo_timeout_recovers_gracefully_in_0930_dag(self) -> None:
        df = _build_enriched_market_dataset(start="2025-06-01", num_days=4)[
            ["Timestamp", "Date", "Block_Index", "Hour_Float", "DAM_MCP", "GDAM_MCP", "RTM_MCP", "DAM_IEX_Demand", "DAM_IEX_Supply", "DAM_MCV"]
        ]
        forecaster = IEXPriceForecaster({"n_estimators": 10})
        orch = TradingDAGOrchestrator(forecaster=forecaster)
        nocache_weather = GujaratWeatherClient(
            cache_path="/tmp/chaos_no_k.csv",
            multi_node_cache_path="/tmp/chaos_no_m.csv",
        )

        with patch("requests.get", side_effect=requests.exceptions.ReadTimeout("Simulated Open-Meteo timeout")):
            enriched, meta = orch.task_0930_ingest_d_minus_1(
                raw_market_df=df,
                delivery_date="2025-06-04",
                use_live=True,
                weather_client=nocache_weather,
            )

        self.assertFalse(enriched.empty)
        self.assertIn("Temp_C", enriched.columns)
        self.assertFalse(enriched["Temp_C"].isna().any())
        # Weather client falls back internally to node climatology; scrapers trigger fallback
        self.assertTrue(meta["fallback_used"])

    def test_malformed_iex_csv_rows_leap_day_and_tz_dst_timestamps(self) -> None:
        # Build leap-year transition: 2024-02-28, 2024-02-29 (leap day!), 2024-03-01
        rows = []
        for dt_str in ["2024-02-28", "2024-02-29", "2024-03-01"]:
            for b in range(96):
                hh, mm = divmod(b * 15, 60)
                t_block = f"{hh:02d}:{mm:02d} - {hh:02d}:{mm:02d}"
                for mtype in ("DAM", "GDAM", "RTM"):
                    rows.append(
                        {
                            "TYPE": mtype,
                            "Date": f"{dt_str}T00:00:00+05:30",
                            "Time_Block": t_block,
                            "IEX_Demand (GW)": "11.2",
                            "IEX_Supply (GW)": "13.5",
                            "MCP (Rs./kWh)": "3.65",
                            "MCV (GW)": "6.8",
                        }
                    )
        # Inject chaos/corrupted rows: garbage strings, negative MCP, >20 spike, invalid clock, bad TYPE
        rows.extend(
            [
                {"TYPE": "DAM", "Date": "CORRUPT_DATE", "Time_Block": "01:00", "IEX_Demand (GW)": "10", "IEX_Supply (GW)": "12", "MCP (Rs./kWh)": "3.5", "MCV (GW)": "6"},
                {"TYPE": "DAM", "Date": "2024-02-29", "Time_Block": "99:99", "IEX_Demand (GW)": "10", "IEX_Supply (GW)": "12", "MCP (Rs./kWh)": "3.5", "MCV (GW)": "6"},
                {"TYPE": "DAM", "Date": "2024-02-29", "Time_Block": "02:00", "IEX_Demand (GW)": "BAD", "IEX_Supply (GW)": "12", "MCP (Rs./kWh)": "N/A", "MCV (GW)": "6"},
                {"TYPE": "DAM", "Date": "2024-02-29", "Time_Block": "03:00", "IEX_Demand (GW)": "10", "IEX_Supply (GW)": "12", "MCP (Rs./kWh)": "-5.0", "MCV (GW)": "6"},
                {"TYPE": "DAM", "Date": "2024-02-29", "Time_Block": "04:00", "IEX_Demand (GW)": "10", "IEX_Supply (GW)": "12", "MCP (Rs./kWh)": "999.0", "MCV (GW)": "6"},
                {"TYPE": "BOGUS_MKT", "Date": "2024-02-29", "Time_Block": "05:00", "IEX_Demand (GW)": "10", "IEX_Supply (GW)": "12", "MCP (Rs./kWh)": "3.5", "MCV (GW)": "6"},
            ]
        )
        cleaned = parse_iex_dataframe(pd.DataFrame(rows), reindex_calendar=True)
        self.assertEqual(len(cleaned), 3 * 96)  # 288 continuous 15-min blocks across Feb 28-29-Mar 1
        self.assertTrue(cleaned["Timestamp"].diff().dropna().eq(pd.Timedelta("15min")).all())
        self.assertIn(pd.Timestamp("2024-02-29"), set(cleaned["Date"]))

    def test_infeasible_milp_and_degraded_stage_a_fallback_before_gate_closure(self) -> None:
        df = _build_enriched_market_dataset(start="2025-05-01", num_days=15)
        forecaster = IEXPriceForecaster({"n_estimators": 15})
        forecaster.fit(df, split_date="2025-05-12")

        # 1. Impossible Contract Demand (2500 kVA -> 2.375 MW < 4.0 MW base load)
        infeas_consumer = ConsumerProfile(base_load_mw=4.0, flex_load_mw=1.0, contract_demand_kva=2500.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = TradingDAGOrchestrator(
                forecaster=forecaster,
                consumer=infeas_consumer,
                output_dir=tmpdir,
            )
            res = orch.task_1015_stage_a_bid_and_milp(df, delivery_date="2025-05-14")
            self.assertTrue(res["fallback_used"])
            self.assertIn("milp_infeasible_fallback_to_flat", res["fallback_reasons"])
            self.assertEqual(len(res["bid_sheet_df"]), 96)
            self.assertTrue(os.path.exists(res["exported_files"]["bid_csv"]))

            # 2. Degraded/missing delivery date blocks -> safe 100% DISCOM fallback (0 MW OA bids)
            res_deg = orch.task_1015_stage_a_bid_and_milp(df, delivery_date="2025-05-25")
            self.assertTrue(res_deg["fallback_used"])
            self.assertEqual(len(res_deg["bid_sheet_df"]), 96)
            self.assertEqual(float(res_deg["bid_sheet_df"]["total_da_bid_mw"].sum()), 0.0)


class TestTier4ShadowReplayDriftAndFastAPI(unittest.TestCase):
    """Verifies 90-day shadow-trading replay, P&L attribution, drift alerts, DuckDB/Parquet, and FastAPI."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df_115 = _build_enriched_market_dataset(start="2025-04-01", num_days=115, seed=314)
        cls.forecaster = IEXPriceForecaster({"n_estimators": 25})
        cls.forecaster.fit(cls.df_115, split_date="2025-04-26")

    def test_90_day_chronological_shadow_replay_and_parquet_audit(self) -> None:
        audit = AuditStore(":memory:")
        harness = ShadowTradingReplayHarness(
            forecaster=self.forecaster,
            gerc_config=GERCConfig(),
            consumer=ConsumerProfile(base_load_mw=4.0, flex_load_mw=1.0),
            audit_store=audit,
        )
        ref_train = self.df_115[self.df_115["Date"] < pd.Timestamp("2025-04-26")]
        rep = harness.run_replay(
            self.df_115,
            start_date="2025-04-26",
            num_days=90,
            mode=OAMode.EHV_66KV_STANDARD,
            reference_train_df=ref_train,
            load_noise_std_mw=0.10,
        )

        self.assertEqual(rep["days_replayed"], 90)
        self.assertEqual(rep["blocks_replayed"], 90 * 96)
        self.assertTrue(rep["lookahead_checks_passed"])

        pnl = rep["pnl_attribution"]
        self.assertLess(pnl["accounting_identity_residual_rs"], 1e-5)
        self.assertGreater(pnl["net_realized_savings_vs_discom_lakhs"], 0.0)
        self.assertGreater(pnl["dsm_deviation_penalty_lakhs"], 0.0)

        # Verify individual 30-min RTM session orchestrator task
        sample_stage_a = harness.orchestrator.task_1015_stage_a_bid_and_milp(
            self.df_115[self.df_115["Date"] <= pd.Timestamp("2025-05-10")],
            delivery_date="2025-05-10",
        )
        sample_conf = harness.orchestrator.task_1500_sldc_schedule_confirmation(
            self.df_115[self.df_115["Date"] <= pd.Timestamp("2025-05-10")],
            stage_a_result=sample_stage_a,
        )
        rtm_sess = harness.orchestrator.task_intraday_rtm_session(
            self.df_115,
            confirmed_day_df=sample_conf["day_df"],
            session_index=25,
        )
        self.assertEqual(rtm_sess["blocks"], [49, 50])
        self.assertEqual(len(rtm_sess["rtm_bid_mw"]), 2)

        # Verify DuckDB audit counts & Parquet cold-storage export
        counts = audit.summary_counts()
        self.assertGreaterEqual(counts["submitted_bids"], 90 * 96)
        self.assertEqual(counts["clearing_outcomes"], 90 * 96)
        self.assertGreaterEqual(counts["drift_snapshots"], 12)

        with tempfile.TemporaryDirectory() as pdir:
            written = audit.export_parquet_archive(pdir)
            self.assertIn("clearing_outcomes", written)
            parq_df = pd.read_parquet(written["clearing_outcomes"])
            self.assertEqual(len(parq_df), 90 * 96)

    def test_drift_alert_triggers_on_coverage_and_psi_shift(self) -> None:
        monitor = DriftAndPnLMonitor()
        ref = pd.DataFrame({"Temp_C": np.linspace(24.0, 32.0, 672)})
        # Inject extreme temperature shift + collapsed intervals causing severe under-coverage
        drifted = pd.DataFrame(
            {
                "Date": pd.Timestamp("2025-07-15"),
                "DAM_MCP": np.full(672, 9.5),
                "Pred_DAM_P10": np.full(672, 3.0),
                "Pred_DAM_P25": np.full(672, 3.2),
                "Pred_DAM_P50": np.full(672, 3.5),
                "Pred_DAM_P75": np.full(672, 3.8),
                "Pred_DAM_P90": np.full(672, 4.0),
                "W2_ACP": np.full(672, 9.8),
                "Temp_C": np.linspace(41.0, 46.0, 672),
            }
        )
        snap = monitor.compute_drift_snapshot(drifted, reference_df=ref, window_blocks=672)
        self.assertTrue(snap["alert_triggered"])
        self.assertGreater(snap["w2_congestion_freq_pct"], 95.0)
        self.assertGreater(snap["max_feature_psi"], 0.25)
        self.assertGreater(compute_psi(ref["Temp_C"].to_numpy(), drifted["Temp_C"].to_numpy()), 0.25)

    def test_fastapi_endpoints_and_operator_signoff(self) -> None:
        audit = AuditStore(":memory:")
        orch = TradingDAGOrchestrator(forecaster=self.forecaster, audit_store=audit)
        app = create_app(
            audit_store=audit,
            orchestrator=orch,
            enriched_market_df=self.df_115,
            dashboard_html_path="/tmp/nonexistent_dash.html",
        )
        client = TestClient(app)

        r_health = client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_tariffs = client.get("/tariffs")
        self.assertEqual(r_tariffs.status_code, 200)
        self.assertIn("FY2026-27", r_tariffs.json()["pinned_gerc_orders"])

        r_sched = client.get("/dag/schedule")
        self.assertEqual(r_sched.status_code, 200)
        self.assertEqual(len(r_sched.json()["tasks"]), 4)

        r_run = client.post(
            "/dag/run-day",
            json={"delivery_date": "2025-05-15", "oa_mode": "66kV_Standard_OA", "load_noise_std_mw": 0.05},
        )
        self.assertEqual(r_run.status_code, 200)
        self.assertEqual(r_run.json()["delivery_date"], "2025-05-15")

        r_bids_json = client.get("/bids/2025-05-15")
        self.assertEqual(r_bids_json.status_code, 200)
        self.assertEqual(r_bids_json.json()["blocks"], 96)
        self.assertFalse(r_bids_json.json()["signed_off"])

        r_bids_csv = client.get("/bids/2025-05-15?format=csv")
        self.assertEqual(r_bids_csv.status_code, 200)
        self.assertIn("step_a_price", r_bids_csv.text)

        r_sign = client.post("/bids/2025-05-15/signoff", json={"operator_id": "chief_eng_patel"})
        self.assertEqual(r_sign.status_code, 200)
        self.assertEqual(r_sign.json()["blocks_signed_off"], 96)
        self.assertTrue(client.get("/bids/2025-05-15").json()["signed_off"])

        r_ledger = client.get("/audit/ledger")
        self.assertEqual(r_ledger.status_code, 200)
        self.assertEqual(r_ledger.json()["total_blocks"], 96)

        r_drift = client.get("/monitoring/drift")
        self.assertEqual(r_drift.status_code, 200)
        self.assertGreaterEqual(r_drift.json()["snapshots_count"], 1)

        r_dash = client.get("/dashboard")
        self.assertEqual(r_dash.status_code, 200)
        self.assertIn("Gujarat Open Access", r_dash.text)


if __name__ == "__main__":
    unittest.main()
