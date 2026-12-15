"""
Command-Line Interface (CLI) for the Gujarat Open Access + IEX AI Bidding Co-Pilot.
----------------------------------------------------------------------------------
Orchestrates the complete Tier 1 + Tier 2 pipeline:
  1. Continuous 15-minute calendar synchronization of IEX DAM, GDAM & RTM records
  2. Multi-node NWP weather, solar zenith, thermal inertia EWMAs & Wind U/V enrichment
  3. Tier 2 Exogenous Enrichment (Grid-India supply/outages, IEX W2 ACP/bid curvature,
     Indian & Gujarat GIDC holiday calendar, and marginal fuel/FPPPA proxy)
  4. Strict Two-Stage Causal Forecaster training (Stage A D-1 11AM & Stage B T-1.5h)
     with optional walk-forward hyperparameter tuning (`--tune`) and seasonal
     ablation gate benchmarking (`--ablate`)
  5. GERC Open Access simulation + JSON & interactive HTML dashboard export
"""

import argparse
import json
import os
from .ablation import run_seasonal_ablation_gate
from .calendar_features import IndianHolidayCalendar
from .config import ConsumerProfile, GERCConfig, OAMode
from .dashboard import generate_html_dashboard
from .data_loader import load_iex_dataset
from .forecaster import IEXPriceForecaster
from .fuel_proxy import FuelMarginalCostProxy
from .optimizer import GujaratOABiddingSimulator
from .scrapers import GridIndiaScraper, IEXMarketSnapshotScraper
from .weather import GujaratWeatherClient


def parse_args() -> argparse.Namespace:
    """Parses CLI arguments for the Gujarat OA + IEX Co-Pilot pipeline."""
    parser = argparse.ArgumentParser(
        description="Gujarat Open Access (GERC) + IEX AI Market Intelligence & Bidding Simulator"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to IEX_Market_Data.csv.",
    )
    parser.add_argument(
        "--base-load-mw",
        type=float,
        default=4.0,
        help="Continuous unshiftable industrial base load in MW (default: 4.0 MW).",
    )
    parser.add_argument(
        "--flex-load-mw",
        type=float,
        default=1.0,
        help="Shiftable flexible load (HVAC/pumping/furnace) in MW (default: 1.0 MW).",
    )
    parser.add_argument(
        "--split-date",
        type=str,
        default="2025-06-01",
        help="Train/Backtest split date YYYY-MM-DD (default: 2025-06-01).",
    )
    parser.add_argument(
        "--demo-date",
        type=str,
        default="2025-07-20",
        help="Target date YYYY-MM-DD for 24-hour granular bidding trace (default: 2025-07-20).",
    )
    parser.add_argument(
        "--no-live-weather",
        action="store_true",
        help="Skip live Open-Meteo / portal HTTP calls and use cached CSV or deterministic fallbacks.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run walk-forward TimeSeriesSplit (48h embargo gap) hyperparameter tuning with early stopping.",
    )
    parser.add_argument(
        "--tune-trials",
        type=int,
        default=10,
        help="Number of walk-forward hyperparameter tuning trials when --tune is enabled (default: 10).",
    )
    parser.add_argument(
        "--ablate",
        action="store_true",
        help="Run the Tier 2 seasonal ablation gate across Winter, Summer, and Monsoon.",
    )
    parser.add_argument(
        "--no-probabilistic",
        action="store_true",
        help="Disable Tier 3 OOF-stacked LightGBM + rolling CQR + spike hurdle (use XGBoost quantiles only).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to write JSON results and interactive HTML dashboard (default: ./outputs).",
    )
    return parser.parse_args()


def enrich_all_exogenous_features(df_iex, use_live: bool = True):
    """Applies multi-node weather, Grid-India, IEX W2/bid-curvature, holiday calendar, and fuel proxies."""
    weather_client = GujaratWeatherClient()
    df_all, weather_meta = weather_client.enrich_iex_dataframe(df_iex, use_live_api=use_live)

    grid_scraper = GridIndiaScraper()
    df_all, grid_report = grid_scraper.enrich_iex_dataframe(df_all, use_live=use_live)

    iex_scraper = IEXMarketSnapshotScraper()
    df_all, iex_report = iex_scraper.enrich_iex_dataframe(df_all, use_live=use_live)

    holiday_cal = IndianHolidayCalendar()
    df_all = holiday_cal.enrich_iex_dataframe(df_all)

    fuel_proxy = FuelMarginalCostProxy()
    df_all, fuel_report = fuel_proxy.enrich_iex_dataframe(df_all)

    exogenous_meta = {
        "weather": weather_meta,
        "feed_contracts": {
            "grid_india": grid_report.to_dict(),
            "iex_snapshot": iex_report.to_dict(),
            "fuel_proxy": fuel_report.to_dict(),
        },
        "holiday_features": holiday_cal.CALENDAR_FEATURES,
        "fuel_features": fuel_proxy.FUEL_FEATURES,
    }
    return df_all, exogenous_meta


def main() -> None:
    """Executes the end-to-end Tier 1 + Tier 2 pipeline and writes output artifacts."""
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    use_live = not args.no_live_weather

    print("=" * 80)
    print(" GUJARAT OPEN ACCESS (GERC) + IEX AI BIDDING CO-PILOT (TIER 2 EXOGENOUS) ")
    print("=" * 80)

    print("\n[1/6] Loading & reindexing 15-minute IEX DAM, GDAM, and RTM records...")
    df_all = load_iex_dataset(args.data_path)
    print(
        f"      Loaded {len(df_all):,} continuous 15-minute blocks "
        f"({df_all['Date'].min().date()} to {df_all['Date'].max().date()})."
    )

    print("\n[2/6] Integrating Multi-Node NWP Weather Physics + Tier 2 Exogenous Feeds...")
    df_all, exog_meta = enrich_all_exogenous_features(df_all, use_live=use_live)
    weather_meta = exog_meta["weather"]
    print(f"      Weather Source  : {weather_meta['weather_source']}")
    print(f"      Load / RE Hubs  : {weather_meta['load_hub_coordinates']} | {weather_meta['re_hub_coordinates']}")
    print(
        f"      Averages        : Gujarat Load {weather_meta['avg_temp_c']}°C | "
        f"National Weighted {weather_meta['avg_national_temp_c']}°C | "
        f"Solar GHI {weather_meta['avg_solar_wm2']} W/m²"
    )
    for k, rep in exog_meta["feed_contracts"].items():
        print(f"      Feed [{k:12s}]: source={rep['source']} | valid={rep['schema_valid']} | fallback={rep['fallback_triggered']}")

    ablation_summary = None
    if args.ablate:
        print("\n[3/6] Running Tier 2 Seasonal Feature Ablation Gate (Winter / Summer / Monsoon)...")
        ablation_df, ablation_summary = run_seasonal_ablation_gate(df_all, verbose=True)
        ablation_csv = os.path.join(args.output_dir, "seasonal_ablation_results.csv")
        ablation_df.to_csv(ablation_csv, index=False)
        print(f"      Ablation Gate   : passed_all_seasons={ablation_summary['gate_passed_all_seasons']} | {ablation_summary['seasonal_pinball_improvement_pct']}")
    else:
        print("\n[3/6] Seasonal Ablation Gate skipped (pass --ablate to run 3-season benchmark).")

    print("\n[4/6] Training Strict Two-Stage Causal Forecasters (Stage A DAM/GDAM/RTM & Stage B Intraday RTM)...")
    if args.tune:
        print(f"      Running Walk-Forward TimeSeriesSplit (gap=192 blocks) Tuning ({args.tune_trials} trials)...")
    # Gate unverified fallback proxies out of Stage A training unless backed by real portal/cache feeds
    curated_stage_a = (
        list(IEXPriceForecaster.BASE_STAGE_A_FEATURES)
        + list(IEXPriceForecaster.OPTIONAL_GDAM_STAGE_A_FEATURES)
        + list(IEXPriceForecaster.WEATHER_FEATURES)
        + list(IEXPriceForecaster.CALENDAR_FEATURES)
        + [
            "Bid_Buy_Sell_Ratio_Lag2d",
            "Bid_Clearing_Ratio_Lag2d",
            "Bid_Unmet_Demand_Ratio_Lag2d",
            "Bid_Curve_Curvature_Lag2d",
        ]
    )
    if not exog_meta["feed_contracts"]["grid_india"]["fallback_triggered"]:
        curated_stage_a.extend(IEXPriceForecaster.GRID_INDIA_STAGE_A_FEATURES)
    if not exog_meta["feed_contracts"]["iex_snapshot"]["fallback_triggered"]:
        curated_stage_a.append("W2_Congestion_Spread_Lag2d")
    if not exog_meta["feed_contracts"]["fuel_proxy"]["fallback_triggered"]:
        curated_stage_a.extend(IEXPriceForecaster.FUEL_STAGE_A_FEATURES)

    forecaster = IEXPriceForecaster()
    test_df, ml_metrics = forecaster.fit_and_evaluate(
        df_all,
        split_date=args.split_date,
        feature_override=curated_stage_a,
        tune=args.tune,
        n_trials=args.tune_trials,
        probabilistic=not args.no_probabilistic,
    )
    print(
        f"      Backtest Window : {ml_metrics['test_start']} to {ml_metrics['test_end']} "
        f"({ml_metrics['test_blocks']:,} blocks | Stage A: {ml_metrics['num_stage_a_features']} feats, "
        f"Stage B: {ml_metrics['num_stage_b_rtm_features']} feats)"
    )
    print(
        f"      DAM MAE         : ₹{ml_metrics['dam_mae_rs_kwh']:.3f}/kWh (XGB: ₹{ml_metrics['xgb_dam_mae_rs_kwh']:.3f}) | "
        f"GDAM MAE: ₹{ml_metrics['gdam_mae_rs_kwh']:.3f}/kWh | "
        f"Pinball (P25/P50/P75): {ml_metrics['dam_pinball_p25']:.3f} / {ml_metrics['dam_pinball_p50']:.3f} / {ml_metrics['dam_pinball_p75']:.3f} | "
        f"P75 Clearance: {ml_metrics['p75_clearance_reliability_pct']:.1f}%"
    )
    print(
        f"      RTM MAE         : Stage A (D-1 11AM) ₹{ml_metrics['stage_a_rtm_mae_rs_kwh']:.3f}/kWh | "
        f"Stage B (Intraday T-1.5h) ₹{ml_metrics['stage_b_rtm_mae_rs_kwh']:.3f}/kWh"
    )
    if "tier3" in ml_metrics:
        for t_name, t_m in ml_metrics["tier3"].items():
            print(
                f"      Tier 3 [{t_name:4s}]   : Cov50={t_m['coverage_50']*100:.1f}% (W=₹{t_m['width_50']:.2f}) | "
                f"Cov80={t_m['coverage_80']*100:.1f}% (W=₹{t_m['width_80']:.2f}) | "
                f"Crossings={t_m['crossings_after_sort']} | "
                f"Spike Brier={t_m['brier']:.4f} (Clim={t_m['brier_climatology']:.4f}) | "
                f"AUC={t_m['auc']} | Hurdle MAE=₹{t_m['hurdle_mae']:.3f}"
            )

    print("\n[5/6] Simulating Gujarat (GERC) Open Access bidding & load shifting...")
    gerc = GERCConfig()
    consumer = ConsumerProfile(base_load_mw=args.base_load_mw, flex_load_mw=args.flex_load_mw)
    simulator = GujaratOABiddingSimulator(gerc_config=gerc, consumer=consumer)

    results = {
        "consumer_profile": {
            "name": consumer.name,
            "base_load_mw": consumer.base_load_mw,
            "flex_load_mw": consumer.flex_load_mw,
            "total_avg_load_mw": consumer.total_avg_load_mw,
        },
        "weather_metadata": weather_meta,
        "exogenous_metadata": exog_meta["feed_contracts"],
        "ablation_summary": ablation_summary,
        "ml_metrics": ml_metrics,
        "scenarios": {},
    }

    for mode in [
        OAMode.EHV_66KV_STANDARD,
        OAMode.HT_11_33KV_STANDARD,
        OAMode.HT_11_33KV_GREEN_CAPTIVE,
    ]:
        sim_df, summary = simulator.simulate_mode(test_df, mode=mode)
        results["scenarios"][mode.value] = summary

        print(f"\n  --> Profile: {mode.value} ({summary['day_ahead_market_used']})")
        print(
            f"      DISCOM HTP-I Baseline    : ₹{summary['avg_discom_rate']:.2f}/kWh "
            f"(₹{summary['monthly_cost_discom_lakhs']:.2f} Lakhs/mo)"
        )
        print(
            f"      Naive Fixed OA Bidding   : ₹{summary['avg_naive_oa_rate']:.2f}/kWh "
            f"(₹{summary['monthly_cost_naive_lakhs']:.2f} Lakhs/mo | {summary['savings_pct_naive']:.2f}% saved)"
        )
        print(
            f"      AI Co-Pilot (No Shift)   : ₹{summary['avg_ai_oa_rate']:.2f}/kWh "
            f"(₹{summary['monthly_cost_ai_lakhs']:.2f} Lakhs/mo | {summary['savings_pct_ai']:.2f}% saved)"
        )
        print(
            f"      AI Co-Pilot + Load Shift : ₹{summary['avg_ai_shift_rate']:.2f}/kWh "
            f"(₹{summary['monthly_cost_ai_shift_lakhs']:.2f} Lakhs/mo | {summary['savings_pct_ai_shift']:.2f}% saved)"
        )
        print(
            f"      Net Savings vs. DISCOM   : ₹{summary['monthly_savings_ai_shift_lakhs']:.2f} Lakhs/mo "
            f"(₹{summary['annual_savings_ai_shift_crores']:.2f} Cr/yr)"
        )
        print(
            f"      Optimal Procurement Mix  : {summary['dam_energy_share_pct']}% {summary['day_ahead_market_used']} + "
            f"{summary['rtm_energy_share_pct']}% RTM + {summary['discom_energy_share_pct']}% DISCOM | "
            f"Avg Holdback: {summary['avg_holdback_frac']*100:.1f}%"
        )
        print(
            f"      MILP & Demand Charges    : Solved {summary['milp_days_solved']}/{summary['milp_days_solved']+summary['milp_days_fallback']} days | "
            f"Starts/day={summary['avg_starts_per_day']} | Peak {summary['peak_mw_flat']}->{summary['peak_mw_milp']} MW | "
            f"Demand Rs.{summary['monthly_demand_charge_flat_lakhs']}->{summary['monthly_demand_charge_milp_lakhs']} L/mo | "
            f"DSM Risk Rs.{summary['monthly_dsm_risk_lakhs']} L/mo | "
            f"Total Bill (incl. Demand): Rs.{summary['monthly_total_cost_ai_lakhs']} -> Rs.{summary['monthly_total_cost_ai_shift_lakhs']} L/mo"
        )

        if mode == OAMode.EHV_66KV_STANDARD:
            results["demo_day"] = simulator.extract_hourly_demo_day(sim_df, target_date=args.demo_date)

    json_path = os.path.join(args.output_dir, "gujarat_simulation_results.json")
    html_path = os.path.join(args.output_dir, "gujarat_oa_dashboard.html")

    print("\n[6/6] Exporting JSON report and interactive HTML dashboard...")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    generate_html_dashboard(results, html_path)

    print(f"      JSON Results   : {os.path.abspath(json_path)}")
    print(f"      HTML Dashboard : {os.path.abspath(html_path)}")
    print("=" * 80)


if __name__ == "__main__":
    main()
