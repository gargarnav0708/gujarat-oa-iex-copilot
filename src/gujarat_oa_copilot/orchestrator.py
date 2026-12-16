"""
Tier 4 Scheduled IST DAG Orchestration, Bid Sheet Exporter & SLDC Confirmation.
-------------------------------------------------------------------------------
Implements the 4 daily operational trading tasks on the Indian Standard Time
(`Asia/Kolkata`) market clock (callable directly, from FastAPI, or bound to
Prefect / Airflow / Dagster cron schedules):

  1. `09:30 IST (D-1)` — `task_0930_ingest_d_minus_1`:
       Ingests D-1 morning NWP weather, Grid-India outages, W2 snapshot, holiday
       calendar, and fuel proxies while masking any market observations not yet
       published as of `09:30 IST`. Survives API timeouts via automatic fallbacks.
  2. `10:15 IST (D-1)` — `task_1015_stage_a_bid_and_milp`:
       Runs Stage A quantile forecast + CVaR 3-step bid ladder + HiGHS MILP load
       shifter for Delivery Day `D`, exporting the 96-block IEX DAM/GDAM Bid Sheet
       (`CSV` + `JSON`) and Plant Operator Shift Schedule (`CSV` + `JSON`) well
       ahead of `12:00 IST` IEX DAM gate closure. Gracefully falls back to safe
       DISCOM-protected flat schedules if MILP or upstream inputs fail.
  3. `15:00 IST (D-1)` — `task_1500_sldc_schedule_confirmation`:
       Ingests cleared DAM/GDAM prices published at `15:00 IST`, settles cleared
       DA volumes across Steps A/B/C, and generates the SLDC / GETCO Open Access
       Standing Clearance & Drawal Schedule Confirmation.
  4. `Every 30 mins` — `task_intraday_rtm_session`:
       Executes across IEX's 48 two-block RTM sessions at `T - 90 mins` gate
       closure, masking future RTM blocks and recommending RTM top-up bids.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .audit_store import AuditStore
from .calendar_features import IndianHolidayCalendar
from .config import ConsumerProfile, GERCConfig, OAMode
from .forecaster import IEXPriceForecaster
from .fuel_proxy import FuelMarginalCostProxy
from .milp_optimizer import (
    MILPLoadShifter,
    SCENARIO_PROBS,
    build_bid_ladder,
    build_block_scenarios,
    cvar_holdback_grid,
    floor_lot,
)
from .probabilistic import ProbabilisticQuantileForecaster
from .scrapers import GridIndiaScraper, IEXMarketSnapshotScraper
from .weather import GujaratWeatherClient


DA_COLUMNS = (
    "DAM_MCP",
    "GDAM_MCP",
    "DAM_IEX_Demand",
    "DAM_IEX_Supply",
    "GDAM_IEX_Demand",
    "GDAM_IEX_Supply",
    "DAM_MCV",
    "GDAM_MCV",
    "W2_ACP",
    "W2_Congestion_Spread",
    "Bid_Buy_Sell_Ratio",
    "Bid_Clearing_Ratio",
    "Bid_Unmet_Demand_Ratio",
    "Bid_Curve_Curvature",
)

RTM_COLUMNS = (
    "RTM_MCP",
    "RTM_IEX_Demand",
    "RTM_IEX_Supply",
    "RTM_MCV",
)


def get_dag_schedule_spec() -> List[Dict[str, Any]]:
    """
    Returns declarative cron schedule specifications (`Asia/Kolkata`) for binding
    into Prefect deployments, Airflow DAGs, or Dagster schedules.
    """
    return [
        {
            "task_id": "ingest_d_minus_1_feeds",
            "cron_ist": "30 9 * * *",
            "timezone": "Asia/Kolkata",
            "sla_minutes": 30,
            "description": "Ingest D-1 morning NWP forecasts, Grid-India outages, and settled IEX history.",
        },
        {
            "task_id": "stage_a_forecast_milp_and_bid_sheet",
            "cron_ist": "15 10 * * *",
            "timezone": "Asia/Kolkata",
            "sla_minutes": 45,
            "gate_closure_ist": "12:00",
            "description": "Run Stage A quantiles + CVaR bid ladder + MILP load shift; export 96-block IEX Bid Sheet & Plant Schedule.",
        },
        {
            "task_id": "ingest_dam_clearing_and_sldc_confirm",
            "cron_ist": "0 15 * * *",
            "timezone": "Asia/Kolkata",
            "sla_minutes": 30,
            "description": "Ingest cleared DAM/GDAM results and export SLDC/GETCO schedule confirmation.",
        },
        {
            "task_id": "intraday_rtm_30min_session_bidding",
            "cron_ist": "*/30 * * * *",
            "timezone": "Asia/Kolkata",
            "sla_minutes": 10,
            "description": "Run Stage B intraday RTM model ahead of 2-block session gate closure (T-90m).",
        },
    ]


def mask_market_data_as_of(
    df: pd.DataFrame,
    as_of_ist: pd.Timestamp,
    max_date: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Enforces strict causal publication visibility as of `as_of_ist` (naive IST):
      - Rows after `max_date` (default: `(as_of_ist + 1 day).normalize()`) are excluded.
      - Day-Ahead (`DAM` / `GDAM`) values for delivery date `d` are published at
        `15:00 IST` on `d - 1 day`; if `(d - 1d) + 15h > as_of_ist`, they are masked to `NaN`.
      - Real-Time (`RTM`) values for block `Timestamp` are masked to `NaN` for all
        blocks with `Timestamp > as_of_ist`.
    """
    clock = pd.Timestamp(as_of_ist)
    if clock.tzinfo is not None:
        clock = clock.tz_convert("Asia/Kolkata").tz_localize(None)

    horizon_date = pd.Timestamp(max_date).normalize() if max_date is not None else (clock + pd.Timedelta(days=1)).normalize()
    sub = df[pd.to_datetime(df["Date"]).dt.normalize() <= horizon_date].copy()
    if sub.empty:
        return sub

    da_pub_time = pd.to_datetime(sub["Date"]).dt.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=15)
    unpub_da = da_pub_time > clock
    for col in DA_COLUMNS:
        if col in sub.columns:
            sub.loc[unpub_da, col] = np.nan

    unpub_rtm = pd.to_datetime(sub["Timestamp"]) > clock
    for col in RTM_COLUMNS:
        if col in sub.columns:
            sub.loc[unpub_rtm, col] = np.nan
    return sub


def format_block_slot_ist(block_index: int) -> str:
    """Formats `Block_Index` (1..96) as an IST interval string e.g. `'00:00-00:15'`."""
    start_min = (int(block_index) - 1) * 15
    end_min = start_min + 15
    h1, m1 = divmod(start_min, 60)
    h2, m2 = divmod(end_min, 60)
    return f"{h1:02d}:{m1:02d}-{h2:02d}:{m2:02d}"


class TradingDAGOrchestrator:
    """
    Production DAG orchestrator executing the 4 IST market stages with chaos-safe
    fallbacks, file exports (CSV/JSON), and DuckDB audit logging.
    """

    def __init__(
        self,
        forecaster: IEXPriceForecaster,
        gerc_config: Optional[GERCConfig] = None,
        consumer: Optional[ConsumerProfile] = None,
        audit_store: Optional[AuditStore] = None,
        prob_forecaster_dam: Optional[ProbabilisticQuantileForecaster] = None,
        prob_forecaster_gdam: Optional[ProbabilisticQuantileForecaster] = None,
        output_dir: Optional[str] = None,
    ):
        self.forecaster = forecaster
        self.gerc = gerc_config or GERCConfig()
        self.consumer = consumer or ConsumerProfile()
        self.audit = audit_store or AuditStore(":memory:")
        self.prob_dam = prob_forecaster_dam
        self.prob_gdam = prob_forecaster_gdam
        self.output_dir = output_dir
        self.audit.register_tariff(self.gerc)

    def task_0930_ingest_d_minus_1(
        self,
        raw_market_df: pd.DataFrame,
        delivery_date: str | pd.Timestamp,
        as_of_ist: Optional[pd.Timestamp] = None,
        use_live: bool = False,
        weather_client: Optional[GujaratWeatherClient] = None,
        run_id: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        `09:30 IST (D-1)`: Masks market history to `as_of_ist` and enriches multi-node
        NWP weather, Grid-India, IEX W2 microstructure, holiday calendar, and fuel proxies.
        Automatically survives API timeouts/errors by falling back to offline models.
        """
        t0 = time.perf_counter()
        rid = run_id or f"run_{uuid.uuid4().hex[:10]}"
        deliv = pd.Timestamp(delivery_date).normalize()
        clock = pd.Timestamp(as_of_ist) if as_of_ist is not None else (deliv - pd.Timedelta(days=1) + pd.Timedelta(hours=9, minutes=30))

        masked = mask_market_data_as_of(raw_market_df, as_of_ist=clock, max_date=deliv)
        fallback_used = False
        notes: List[str] = []

        w_client = weather_client or GujaratWeatherClient()
        try:
            enriched, w_meta = w_client.enrich_iex_dataframe(masked, use_live_api=use_live)
        except Exception as exc:
            fallback_used = True
            notes.append(f"weather_fallback:{type(exc).__name__}")
            enriched, w_meta = w_client.enrich_iex_dataframe(masked, use_live_api=False)

        try:
            enriched, gi_rep = GridIndiaScraper().enrich_iex_dataframe(enriched, use_live=use_live)
            if gi_rep.fallback_triggered and use_live:
                fallback_used = True
        except Exception as exc:
            fallback_used = True
            notes.append(f"grid_india_fallback:{type(exc).__name__}")
            enriched, gi_rep = GridIndiaScraper(cache_path="/tmp/nonexistent_gi.csv").enrich_iex_dataframe(enriched, use_live=False)

        try:
            enriched, iex_rep = IEXMarketSnapshotScraper().enrich_iex_dataframe(enriched, use_live=use_live)
            if iex_rep.fallback_triggered and use_live:
                fallback_used = True
        except Exception as exc:
            fallback_used = True
            notes.append(f"iex_snap_fallback:{type(exc).__name__}")
            enriched, iex_rep = IEXMarketSnapshotScraper(cache_path="/tmp/nonexistent_w2.csv").enrich_iex_dataframe(enriched, use_live=False)

        enriched = IndianHolidayCalendar().enrich_iex_dataframe(enriched)
        enriched, fuel_rep = FuelMarginalCostProxy().enrich_iex_dataframe(enriched)

        dur_ms = (time.perf_counter() - t0) * 1000.0
        meta = {
            "run_id": rid,
            "delivery_date": str(deliv.date()),
            "as_of_ist": str(clock),
            "fallback_used": fallback_used,
            "weather_source": w_meta.get("weather_source"),
            "notes": notes,
        }
        self.audit.record_dag_task(
            run_id=rid,
            task_name="0930_ingest_d_minus_1",
            delivery_date=str(deliv.date()),
            scheduled_slot_ist="09:30 IST",
            status="SUCCESS",
            duration_ms=dur_ms,
            fallback_used=fallback_used,
            details=meta,
        )
        return enriched, meta

    def task_1015_stage_a_bid_and_milp(
        self,
        ingested_df: pd.DataFrame,
        delivery_date: str | pd.Timestamp,
        mode: OAMode | str | None = None,
        as_of_ist: Optional[pd.Timestamp] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        `10:15 IST (D-1)`: Generates Stage A forecasts, CVaR 3-step bid ladder, and
        MILP shift schedule for the 96 blocks of `delivery_date`, exporting CSV/JSON
        bid sheets and persisting records to `AuditStore` before `12:00 IST` gate closure.
        """
        t0 = time.perf_counter()
        rid = run_id or f"run_{uuid.uuid4().hex[:10]}"
        deliv = pd.Timestamp(delivery_date).normalize()
        clock = pd.Timestamp(as_of_ist) if as_of_ist is not None else (deliv - pd.Timedelta(days=1) + pd.Timedelta(hours=10, minutes=15))
        active_mode = mode or self.consumer.oa_mode
        mode_str = active_mode.value if isinstance(active_mode, OAMode) else str(active_mode)
        is_green = mode_str == OAMode.HT_11_33KV_GREEN_CAPTIVE.value
        da_market = "GDAM" if is_green else "DAM"

        # Enforce strict D-1 10:15 causal mask
        masked = mask_market_data_as_of(ingested_df, as_of_ist=clock, max_date=deliv)
        fallback_used = False
        fallback_reasons: List[str] = []

        try:
            feats = self.forecaster.engineer_features(masked)
            day_mask = pd.to_datetime(feats["Date"]).dt.normalize() == deliv
            if day_mask.sum() != 96:
                raise ValueError(f"Expected 96 blocks on {deliv.date()}, found {int(day_mask.sum())}.")

            pred_all = self.forecaster.predict_stage_a(feats)

            # Overlay Tier 3 calibrated CQR quantiles if fitted (using strictly visible DAM_MCP)
            if self.prob_dam is not None:
                p_dam = self.prob_dam.predict(pred_all, y_true=masked["DAM_MCP"], rolling=True)
                for col in p_dam.columns:
                    pred_all[col] = p_dam[col].to_numpy()
            if self.prob_gdam is not None and "GDAM_MCP" in masked.columns:
                p_gdam = self.prob_gdam.predict(pred_all, y_true=masked["GDAM_MCP"], rolling=True)
                for col in p_gdam.columns:
                    pred_all[col] = p_gdam[col].to_numpy()

            day_df = pred_all.loc[day_mask].sort_values("Block_Index").reset_index(drop=True)
        except Exception as exc:
            # Chaos fallback: synthesize safe 96-block DISCOM-protected frame so gate closure is never missed
            fallback_used = True
            fallback_reasons.append(f"stage_a_fallback:{type(exc).__name__}")
            blocks = np.arange(1, 97)
            hrs = (blocks - 1) * 0.25
            day_df = pd.DataFrame(
                {
                    "Timestamp": deliv + pd.to_timedelta((blocks - 1) * 15, unit="min"),
                    "Date": deliv,
                    "Block_Index": blocks,
                    "Hour_Float": hrs,
                    "Pred_DAM_P10": 9.5,
                    "Pred_DAM_P25": 9.8,
                    "Pred_DAM_P50": 10.0,
                    "Pred_DAM_P75": 10.5,
                    "Pred_DAM_P90": 11.0,
                    "Pred_GDAM_P50": 10.0,
                    "Pred_GDAM_P25": 9.8,
                    "Pred_GDAM_P75": 10.5,
                    "Pred_StageA_RTM_P50": 10.0,
                }
            )

        day_df["DISCOM_Rate"] = day_df["Hour_Float"].apply(self.gerc.get_discom_variable_tariff)
        day_df["Breakeven_MCP"] = day_df["DISCOM_Rate"].apply(
            lambda r: self.gerc.get_breakeven_mcp(r, mode=active_mode)
        )

        da_prefix = "GDAM" if (is_green and "Pred_GDAM_P50" in day_df.columns) else "DAM"
        scen = build_block_scenarios(day_df, self.gerc, active_mode, da_prefix=da_prefix)
        h_star, _, exp_rate = cvar_holdback_grid(
            scen["da_cost"],
            scen["rtm_cost"],
            probs=SCENARIO_PROBS,
            beta=self.gerc.cvar_beta,
            lam=self.gerc.risk_aversion_lambda,
            h_max=self.gerc.holdback_max_frac,
        )
        sp_col = f"Pred_{da_prefix}_Spike_Prob"
        if sp_col in day_df.columns:
            p_sp = day_df[sp_col].to_numpy(dtype=float)
            exp_rate = (1.0 - p_sp) * exp_rate + p_sp * scen["discom_rate"]

        # Solve MILP load shift with graceful fallback on infeasibility
        shifter = MILPLoadShifter(self.consumer, self.gerc)
        sol = shifter.solve_day(exp_rate)
        if sol["fallback"]:
            fallback_used = True
            fallback_reasons.append("milp_infeasible_fallback_to_flat")
        flex_sched = sol["flex_mw"]
        total_mw = self.consumer.base_load_mw + flex_sched

        # If Stage A itself failed (chaos fallback), zero out OA ladder MW to fall back safely to 100% DISCOM
        if any(r.startswith("stage_a_fallback") for r in fallback_reasons):
            ladder = {
                "price_a": np.zeros(96), "price_b": np.zeros(96), "price_c": np.zeros(96),
                "mw_a": np.zeros(96), "mw_b": np.zeros(96), "mw_c": np.zeros(96),
            }
        else:
            ladder = build_bid_ladder(
                q=scen["q"],
                ceil=scen["ceil"],
                rtm_cost=scen["rtm_cost"],
                probs=SCENARIO_PROBS,
                lam=self.gerc.risk_aversion_lambda,
                beta=self.gerc.cvar_beta,
                eta=scen["eta"],
                adder=scen["adder"],
                base_mw=self.consumer.base_load_mw,
                flex_mw=flex_sched,
                h=h_star,
                lot=self.gerc.iex_lot_mw,
                oa_min=self.gerc.oa_min_mw,
            )

        day_df["Holdback_Frac"] = np.round(h_star, 4)
        day_df["Expected_Rate_StageA"] = np.round(exp_rate, 4)
        day_df["Flex_Sched_MW"] = np.round(flex_sched, 3)
        day_df["Shifted_Load_kWh"] = np.round(total_mw * 250.0, 2)
        day_df["Ladder_StepA_Price"] = np.round(ladder["price_a"], 2)
        day_df["Ladder_StepA_MW"] = np.round(ladder["mw_a"], 2)
        day_df["Ladder_StepB_Price"] = np.round(ladder["price_b"], 2)
        day_df["Ladder_StepB_MW"] = np.round(ladder["mw_b"], 2)
        day_df["Ladder_StepC_Price"] = np.round(ladder["price_c"], 2)
        day_df["Ladder_StepC_MW"] = np.round(ladder["mw_c"], 2)
        day_df["Time_Slot_IST"] = [format_block_slot_ist(b) for b in day_df["Block_Index"]]

        # Build operator-facing IEX Bid Sheet & Plant Shift Schedule
        bid_sheet_df = pd.DataFrame(
            {
                "delivery_date": str(deliv.date()),
                "block_index": day_df["Block_Index"],
                "time_slot_ist": day_df["Time_Slot_IST"],
                "market": da_market,
                "oa_mode": mode_str,
                "breakeven_mcp_rs_kwh": np.round(day_df["Breakeven_MCP"], 2),
                "step_a_price_rs_kwh": day_df["Ladder_StepA_Price"],
                "step_a_mw": day_df["Ladder_StepA_MW"],
                "step_b_price_rs_kwh": day_df["Ladder_StepB_Price"],
                "step_b_mw": day_df["Ladder_StepB_MW"],
                "step_c_price_rs_kwh": day_df["Ladder_StepC_Price"],
                "step_c_mw": day_df["Ladder_StepC_MW"],
                "total_da_bid_mw": np.round(
                    day_df["Ladder_StepA_MW"] + day_df["Ladder_StepB_MW"] + day_df["Ladder_StepC_MW"], 2
                ),
                "holdback_frac": day_df["Holdback_Frac"],
                "tariff_version": self.gerc.tariff_version,
            }
        )

        plant_schedule_df = pd.DataFrame(
            {
                "delivery_date": str(deliv.date()),
                "block_index": day_df["Block_Index"],
                "time_slot_ist": day_df["Time_Slot_IST"],
                "base_load_mw": self.consumer.base_load_mw,
                "scheduled_flex_mw": day_df["Flex_Sched_MW"],
                "total_plant_mw": np.round(total_mw, 3),
                "expected_rate_rs_kwh": day_df["Expected_Rate_StageA"],
                "discom_tou_rate_rs_kwh": day_df["DISCOM_Rate"],
                "operator_signoff_required_by_ist": "11:45 IST",
            }
        )

        exported_files: Dict[str, str] = {}
        if self.output_dir:
            b_dir = os.path.join(self.output_dir, "bid_sheets")
            os.makedirs(b_dir, exist_ok=True)
            tag = f"{deliv.strftime('%Y-%m-%d')}_{mode_str}"
            bid_csv = os.path.join(b_dir, f"iex_bid_sheet_{tag}.csv")
            bid_json = os.path.join(b_dir, f"iex_bid_sheet_{tag}.json")
            sch_csv = os.path.join(b_dir, f"plant_shift_schedule_{tag}.csv")
            bid_sheet_df.to_csv(bid_csv, index=False)
            with open(bid_json, "w", encoding="utf-8") as f:
                json.dump(bid_sheet_df.to_dict(orient="records"), f, indent=2)
            plant_schedule_df.to_csv(sch_csv, index=False)
            exported_files = {"bid_csv": bid_csv, "bid_json": bid_json, "plant_schedule_csv": sch_csv}

        self.audit.record_forecasts(rid, str(deliv.date()), "StageA", da_prefix, day_df)
        self.audit.record_submitted_bids(rid, str(deliv.date()), mode_str, da_market, self.gerc, day_df)

        dur_ms = (time.perf_counter() - t0) * 1000.0
        self.audit.record_dag_task(
            run_id=rid,
            task_name="1015_stage_a_bid_and_milp",
            delivery_date=str(deliv.date()),
            scheduled_slot_ist="10:15 IST",
            status="FALLBACK_OK" if fallback_used else "SUCCESS",
            duration_ms=dur_ms,
            fallback_used=fallback_used,
            details={"mode": mode_str, "reasons": fallback_reasons, "milp_starts": sol["starts"]},
        )
        return {
            "run_id": rid,
            "delivery_date": str(deliv.date()),
            "oa_mode": mode_str,
            "market": da_market,
            "fallback_used": fallback_used,
            "fallback_reasons": fallback_reasons,
            "milp_solution": {
                "success": sol["success"],
                "fallback": sol["fallback"],
                "starts": sol["starts"],
                "peak_mw": sol["peak_mw"],
            },
            "day_df": day_df,
            "bid_sheet_df": bid_sheet_df,
            "plant_schedule_df": plant_schedule_df,
            "exported_files": exported_files,
        }

    def task_1500_sldc_schedule_confirmation(
        self,
        full_market_df: pd.DataFrame,
        stage_a_result: Dict[str, Any],
        as_of_ist: Optional[pd.Timestamp] = None,
    ) -> Dict[str, Any]:
        """
        `15:00 IST (D-1)`: Reveals cleared DAM/GDAM MCP for `delivery_date` (while keeping
        all D-day RTM prices masked), computes cleared DA MW across the 3-step ladder,
        and generates the SLDC / GETCO standing-clearance drawal schedule.
        """
        t0 = time.perf_counter()
        rid = stage_a_result["run_id"]
        deliv = pd.Timestamp(stage_a_result["delivery_date"]).normalize()
        mode_str = stage_a_result["oa_mode"]
        market = stage_a_result["market"]
        clock = pd.Timestamp(as_of_ist) if as_of_ist is not None else (deliv - pd.Timedelta(days=1) + pd.Timedelta(hours=15))

        masked_1500 = mask_market_data_as_of(full_market_df, as_of_ist=clock, max_date=deliv)
        mkt_day = masked_1500[pd.to_datetime(masked_1500["Date"]).dt.normalize() == deliv].sort_values("Block_Index")

        day_df = stage_a_result["day_df"].copy()
        price_col = "GDAM_MCP" if (market == "GDAM" and "GDAM_MCP" in mkt_day.columns) else "DAM_MCP"
        da_mcp = mkt_day[price_col].fillna(mkt_day["DAM_MCP"]).to_numpy(dtype=float)

        da_cleared = (
            np.where(da_mcp <= day_df["Ladder_StepA_Price"].to_numpy() + 1e-12, day_df["Ladder_StepA_MW"].to_numpy(), 0.0)
            + np.where(da_mcp <= day_df["Ladder_StepB_Price"].to_numpy() + 1e-12, day_df["Ladder_StepB_MW"].to_numpy(), 0.0)
            + np.where(da_mcp <= day_df["Ladder_StepC_Price"].to_numpy() + 1e-12, day_df["Ladder_StepC_MW"].to_numpy(), 0.0)
        )
        total_sched_mw = day_df["Shifted_Load_kWh"].to_numpy(dtype=float) / 250.0
        residual_for_rtm_mw = np.maximum(0.0, total_sched_mw - da_cleared)

        day_df["DA_MCP_Used"] = da_mcp
        day_df["DA_Cleared_MW"] = np.round(da_cleared, 3)
        day_df["Residual_For_RTM_MW"] = np.round(residual_for_rtm_mw, 3)

        sldc_confirmation = {
            "run_id": rid,
            "delivery_date": str(deliv.date()),
            "oa_mode": mode_str,
            "market": market,
            "confirmed_at_ist": str(clock),
            "total_scheduled_mwh": round(float(np.sum(total_sched_mw) * 0.25), 3),
            "da_cleared_mwh": round(float(np.sum(da_cleared) * 0.25), 3),
            "residual_rtm_or_discom_mwh": round(float(np.sum(residual_for_rtm_mw) * 0.25), 3),
            "blocks_cleared_count": int(np.sum(da_cleared > 0.0)),
        }

        if self.output_dir:
            b_dir = os.path.join(self.output_dir, "bid_sheets")
            os.makedirs(b_dir, exist_ok=True)
            conf_path = os.path.join(b_dir, f"sldc_confirmation_{deliv.strftime('%Y-%m-%d')}_{mode_str}.json")
            with open(conf_path, "w", encoding="utf-8") as f:
                json.dump(sldc_confirmation, f, indent=2)
            sldc_confirmation["confirmation_json"] = conf_path

        dur_ms = (time.perf_counter() - t0) * 1000.0
        self.audit.record_dag_task(
            run_id=rid,
            task_name="1500_sldc_schedule_confirmation",
            delivery_date=str(deliv.date()),
            scheduled_slot_ist="15:00 IST",
            status="SUCCESS",
            duration_ms=dur_ms,
            fallback_used=False,
            details=sldc_confirmation,
        )
        return {"day_df": day_df, "sldc_confirmation": sldc_confirmation}

    def task_intraday_rtm_session(
        self,
        enriched_market_df: pd.DataFrame,
        confirmed_day_df: pd.DataFrame,
        session_index: int,
        mode: OAMode | str | None = None,
        record_audit: bool = True,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        `Every 30 mins (Sessions 1..48)`: Executes at `T_session_start - 90 mins` gate
        closure for the 2-block RTM session `(2*s - 1, 2*s)`, masking all RTM observations
        after gate closure and computing Stage B RTM top-up bids.
        """
        if not (1 <= session_index <= 48):
            raise ValueError(f"RTM session_index must be in 1..48, got {session_index}.")
        t0 = time.perf_counter()
        rid = run_id or f"run_{uuid.uuid4().hex[:10]}"
        b1, b2 = 2 * session_index - 1, 2 * session_index
        deliv = pd.Timestamp(confirmed_day_df["Date"].iloc[0]).normalize()
        session_start_ist = deliv + pd.Timedelta(minutes=(b1 - 1) * 15)
        gate_closure_ist = session_start_ist - pd.Timedelta(minutes=90)

        active_mode = mode or self.consumer.oa_mode
        mode_str = active_mode.value if isinstance(active_mode, OAMode) else str(active_mode)

        # Restrict window around delivery_date (last 10 days) for fast feature engineering
        win_start = deliv - pd.Timedelta(days=10)
        sub_raw = enriched_market_df[
            (pd.to_datetime(enriched_market_df["Date"]).dt.normalize() >= win_start)
            & (pd.to_datetime(enriched_market_df["Date"]).dt.normalize() <= deliv)
        ]
        masked_rtm = mask_market_data_as_of(sub_raw, as_of_ist=gate_closure_ist, max_date=deliv)

        fallback_used = False
        try:
            feats = self.forecaster.engineer_features(masked_rtm)
            sess_feats = feats[
                (pd.to_datetime(feats["Date"]).dt.normalize() == deliv)
                & (feats["Block_Index"].isin([b1, b2]))
            ].sort_values("Block_Index")
            pred_b = self.forecaster.predict_stage_b(sess_feats)
            rtm_preds = pred_b["Pred_StageB_RTM_P50"].to_numpy(dtype=float)
        except Exception:
            fallback_used = True
            rtm_preds = np.full(2, 10.0, dtype=float)

        sess_rows = confirmed_day_df[confirmed_day_df["Block_Index"].isin([b1, b2])].sort_values("Block_Index")
        ceil = np.maximum(0.0, sess_rows["Breakeven_MCP"].to_numpy(dtype=float) - 0.02)
        rem_mw = sess_rows["Residual_For_RTM_MW"].to_numpy(dtype=float)
        bid_lots = floor_lot(rem_mw, lot=self.gerc.iex_lot_mw)
        can_bid = (bid_lots >= self.gerc.oa_min_mw - 1e-9) & (rtm_preds <= ceil + 0.50)
        rtm_bid_mw = np.where(can_bid, bid_lots, 0.0)

        if record_audit:
            dur_ms = (time.perf_counter() - t0) * 1000.0
            self.audit.record_dag_task(
                run_id=rid,
                task_name=f"rtm_session_{session_index:02d}",
                delivery_date=str(deliv.date()),
                scheduled_slot_ist=gate_closure_ist.strftime("%H:%M IST"),
                status="FALLBACK_OK" if fallback_used else "SUCCESS",
                duration_ms=dur_ms,
                fallback_used=fallback_used,
                details={"blocks": [b1, b2], "mode": mode_str, "rtm_bid_mw": rtm_bid_mw.tolist()},
            )

        return {
            "session_index": session_index,
            "blocks": [b1, b2],
            "gate_closure_ist": str(gate_closure_ist),
            "pred_stage_b_rtm_p50": np.round(rtm_preds, 3).tolist(),
            "rtm_bid_price_cap": np.round(ceil, 2).tolist(),
            "rtm_bid_mw": np.round(rtm_bid_mw, 2).tolist(),
            "fallback_used": fallback_used,
        }
