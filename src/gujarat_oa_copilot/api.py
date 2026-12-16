"""
Tier 4 FastAPI Production Backend, Operator Sign-Off & Regulatory Audit Service.
--------------------------------------------------------------------------------
Exposes REST endpoints for:
  - `/health`                       : Service liveness, active GERC tariff version & hash, DuckDB table counts
  - `/tariffs`                      : Pinned GERC tariff orders (FY2024-25 / FY2025-26 / FY2026-27) & cost stacks
  - `/dag/schedule`                 : Declarative IST DAG cron schedule + recent task execution history
  - `/dag/run-day`                  : On-demand D-1 Stage A + MILP + 15:00 SLDC + Stage B settlement execution
  - `/bids/{delivery_date}`         : Audited 96-block IEX bid sheet & plant shift schedule (JSON or CSV)
  - `/bids/{delivery_date}/signoff` : Plant operator pre-gate-closure (`12:00 IST`) approval stamp
  - `/audit/ledger`                 : Clearing outcomes & decomposed P&L attribution (forecast error vs. DSM)
  - `/audit/export-parquet`         : Exports cold-storage Apache Parquet snapshots of all audit tables
  - `/monitoring/drift`             : Rolling 7-day DAM MAE, W2 congestion, CQR coverage drift & PSI alerts
  - `/dashboard`                    : Serves the interactive HTML Chart.js procurement & audit dashboard
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .audit_store import AuditStore
from .config import ConsumerProfile, GERC_TARIFF_ORDERS, GERCConfig, OAMode
from .milp_optimizer import floor_lot
from .monitoring import DriftAndPnLMonitor
from .orchestrator import TradingDAGOrchestrator, get_dag_schedule_spec


class RunDayRequest(BaseModel):
    """Payload to trigger a full daily D-1 + Intraday DAG execution for a delivery date."""

    delivery_date: str = Field(..., description="Target delivery date in YYYY-MM-DD format.")
    oa_mode: str = Field(default=OAMode.EHV_66KV_STANDARD.value, description="Gujarat OA regulatory mode.")
    load_noise_std_mw: float = Field(default=0.0, ge=0.0, le=2.0, description="Optional meter deviation std (MW).")


class SignoffRequest(BaseModel):
    """Operator sign-off stamp recorded prior to 12:00 IST IEX DAM gate closure."""

    operator_id: str = Field(default="plant_shift_engineer", min_length=2)
    oa_mode: Optional[str] = Field(default=None)


class ParquetExportRequest(BaseModel):
    """Target directory for exporting cold-storage Parquet audit tables."""

    archive_dir: str = Field(default="outputs/audit_parquet")


def create_app(
    audit_store: Optional[AuditStore] = None,
    orchestrator: Optional[TradingDAGOrchestrator] = None,
    gerc_config: Optional[GERCConfig] = None,
    consumer: Optional[ConsumerProfile] = None,
    enriched_market_df: Optional[pd.DataFrame] = None,
    dashboard_html_path: Optional[str] = None,
) -> FastAPI:
    """
    Factory constructing the FastAPI service wired to an `AuditStore` and optional
    live/replay `TradingDAGOrchestrator`.
    """
    gerc = gerc_config or GERCConfig()
    cons = consumer or ConsumerProfile()
    default_db = os.environ.get("GUJARAT_OA_AUDIT_DB", ":memory:")
    store = audit_store or (orchestrator.audit if orchestrator is not None else AuditStore(default_db))
    store.register_tariff(gerc)
    monitor = DriftAndPnLMonitor()

    root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    default_html = dashboard_html_path or os.path.join(root_dir, "outputs", "gujarat_oa_dashboard.html")

    api = FastAPI(
        title="Gujarat Open Access (GERC) + IEX AI Bidding Co-Pilot API",
        version="4.0.0",
        description="Production C&I Open Access bidding, MILP scheduling, drift monitoring, and DuckDB/Parquet audit API.",
    )
    api.state.audit_store = store
    api.state.orchestrator = orchestrator
    api.state.gerc = gerc
    api.state.consumer = cons
    api.state.enriched_df = enriched_market_df
    api.state.dashboard_html_path = default_html

    @api.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "4.0.0",
            "active_tariff_version": gerc.tariff_version,
            "active_tariff_hash": gerc.tariff_hash(),
            "orchestrator_ready": api.state.orchestrator is not None,
            "audit_table_counts": store.summary_counts(),
        }

    @api.get("/tariffs")
    def list_tariffs() -> Dict[str, Any]:
        orders: Dict[str, Any] = {}
        for fy, cfg in GERC_TARIFF_ORDERS.items():
            orders[fy] = {
                "tariff_version": cfg.tariff_version,
                "tariff_hash": cfg.tariff_hash(),
                "modes": {
                    m.value: cfg.get_cost_stack_breakdown(m)
                    for m in (
                        OAMode.EHV_66KV_STANDARD,
                        OAMode.HT_11_33KV_STANDARD,
                        OAMode.HT_11_33KV_GREEN_CAPTIVE,
                    )
                },
            }
        return {
            "active_tariff_version": gerc.tariff_version,
            "pinned_gerc_orders": orders,
            "registered_audit_history": store.get_tariffs(),
        }

    @api.get("/dag/schedule")
    def dag_schedule(limit: int = Query(default=25, ge=1, le=200)) -> Dict[str, Any]:
        return {
            "timezone": "Asia/Kolkata",
            "tasks": get_dag_schedule_spec(),
            "recent_runs": store.get_dag_runs(limit=limit),
        }

    @api.post("/dag/run-day")
    def run_day(req: RunDayRequest) -> Dict[str, Any]:
        orch: Optional[TradingDAGOrchestrator] = api.state.orchestrator
        mkt_df: Optional[pd.DataFrame] = api.state.enriched_df
        if orch is None or mkt_df is None:
            raise HTTPException(
                status_code=400,
                detail="Orchestrator or market DataFrame not initialized on server instance.",
            )
        deliv = pd.Timestamp(req.delivery_date).normalize()
        day_true = mkt_df[pd.to_datetime(mkt_df["Date"]).dt.normalize() == deliv].sort_values("Block_Index")
        if len(day_true) != 96:
            raise HTTPException(
                status_code=404,
                detail=f"Delivery date {req.delivery_date} does not have 96 blocks in loaded dataset.",
            )

        win_df = mkt_df[
            (pd.to_datetime(mkt_df["Date"]).dt.normalize() >= deliv - pd.Timedelta(days=12))
            & (pd.to_datetime(mkt_df["Date"]).dt.normalize() <= deliv)
        ].copy()

        stage_a = orch.task_1015_stage_a_bid_and_milp(win_df, delivery_date=deliv, mode=req.oa_mode)
        conf = orch.task_1500_sldc_schedule_confirmation(win_df, stage_a_result=stage_a)
        day_sim = conf["day_df"]

        feats_full = orch.forecaster.engineer_features(win_df)
        feats_day = feats_full[pd.to_datetime(feats_full["Date"]).dt.normalize() == deliv].sort_values("Block_Index")
        stage_b_rtm = orch.forecaster.predict_stage_b(feats_day)["Pred_StageB_RTM_P50"].to_numpy(dtype=float)

        ceil = np.maximum(0.0, day_sim["Breakeven_MCP"].to_numpy(dtype=float) - 0.02)
        rem_mw = day_sim["Residual_For_RTM_MW"].to_numpy(dtype=float)
        rtm_lots = floor_lot(rem_mw, lot=orch.gerc.iex_lot_mw)
        rtm_bid_mw = np.where((rtm_lots >= orch.gerc.oa_min_mw - 1e-9) & (stage_b_rtm <= ceil + 0.50), rtm_lots, 0.0)

        rtm_actual = day_true["RTM_MCP"].to_numpy(dtype=float)
        da_actual = day_sim["DA_MCP_Used"].to_numpy(dtype=float)
        da_cleared = day_sim["DA_Cleared_MW"].to_numpy(dtype=float)
        rtm_cleared = np.where(rtm_actual <= ceil + 1e-12, rtm_bid_mw, 0.0)
        sched_mw = day_sim["Shifted_Load_kWh"].to_numpy(dtype=float) / 250.0
        discom_mw = np.maximum(0.0, sched_mw - da_cleared - rtm_cleared)

        dam_landed = np.array([orch.gerc.get_oa_landed_cost(m, mode=req.oa_mode) for m in da_actual])
        rtm_landed = np.array([orch.gerc.get_oa_landed_cost(m, mode=req.oa_mode) for m in rtm_actual])
        discom_rate = day_sim["DISCOM_Rate"].to_numpy(dtype=float)
        day_sim["DAM_MCP"] = day_true["DAM_MCP"].to_numpy(dtype=float)
        day_sim["RTM_MCP"] = rtm_actual
        day_sim["DAM_Share_S2"] = da_cleared / np.maximum(sched_mw, 1e-9)
        day_sim["RTM_Share_S2"] = rtm_cleared / np.maximum(sched_mw, 1e-9)
        day_sim["Rate_S3_AI_Shift"] = (
            da_cleared * dam_landed + rtm_cleared * rtm_landed + discom_mw * discom_rate
        ) / np.maximum(sched_mw, 1e-9)

        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, req.load_noise_std_mw, size=96) if req.load_noise_std_mw > 0 else np.zeros(96)
        act_mw = np.clip(sched_mw + noise, 0.5, orch.consumer.contract_demand_mw)

        pnl_df, pnl_summary = monitor.attribute_pnl(
            day_sim, dsm_base_rate_rs_kwh=orch.gerc.dsm_risk_rs_per_kwh, actual_load_mw=act_mw
        )
        store.record_clearing_outcomes(stage_a["run_id"], str(deliv.date()), req.oa_mode, pnl_df)
        drift_snap = monitor.compute_drift_snapshot(pnl_df, window_blocks=96)
        store.record_drift_snapshot(stage_a["run_id"], drift_snap)

        return {
            "run_id": stage_a["run_id"],
            "delivery_date": str(deliv.date()),
            "oa_mode": req.oa_mode,
            "fallback_used": stage_a["fallback_used"],
            "milp_solution": stage_a["milp_solution"],
            "sldc_confirmation": conf["sldc_confirmation"],
            "pnl_attribution": pnl_summary,
            "drift_snapshot": drift_snap,
        }

    @api.get("/bids/{delivery_date}")
    def get_bids(
        delivery_date: str,
        oa_mode: Optional[str] = Query(default=None),
        format: str = Query(default="json", pattern="^(json|csv)$"),
    ):
        df = store.get_bids(delivery_date=delivery_date, oa_mode=oa_mode)
        if df.empty:
            raise HTTPException(status_code=404, detail=f"No submitted bids found for {delivery_date}.")
        if format == "csv":
            return PlainTextResponse(content=df.to_csv(index=False), media_type="text/csv")
        return {
            "delivery_date": delivery_date,
            "blocks": len(df),
            "signed_off": bool(df["operator_signed_off"].all()),
            "bids": df.to_dict(orient="records"),
        }

    @api.post("/bids/{delivery_date}/signoff")
    def signoff_bids(delivery_date: str, req: SignoffRequest) -> Dict[str, Any]:
        updated = store.signoff_bids(
            delivery_date=delivery_date, oa_mode=req.oa_mode, operator_id=req.operator_id
        )
        if updated == 0:
            raise HTTPException(status_code=404, detail=f"No bids found on {delivery_date} to sign off.")
        return {
            "delivery_date": delivery_date,
            "oa_mode": req.oa_mode,
            "operator_id": req.operator_id,
            "blocks_signed_off": updated,
            "status": "APPROVED_FOR_IEX_SUBMISSION",
        }

    @api.get("/audit/ledger")
    def get_audit_ledger(
        start_date: Optional[str] = Query(default=None),
        end_date: Optional[str] = Query(default=None),
        oa_mode: Optional[str] = Query(default=None),
        limit_rows: int = Query(default=192, ge=1, le=10000),
    ) -> Dict[str, Any]:
        df = store.get_clearing_ledger(start_date=start_date, end_date=end_date, oa_mode=oa_mode)
        if df.empty:
            return {"total_blocks": 0, "aggregates": {}, "rows": []}
        tot_discom = float(df["baseline_discom_cost_rs"].sum())
        tot_sim = float(df["simulated_expected_cost_rs"].sum())
        tot_fe = float(df["forecast_error_cost_rs"].sum())
        tot_vol = float(df["volume_variance_cost_rs"].sum())
        tot_dsm = float(df["dsm_penalty_rs"].sum())
        tot_real = float(df["realized_invoice_rs"].sum())
        return {
            "total_blocks": len(df),
            "aggregates": {
                "baseline_discom_lakhs": round(tot_discom / 1e5, 3),
                "simulated_expected_lakhs": round(tot_sim / 1e5, 3),
                "forecast_error_lakhs": round(tot_fe / 1e5, 3),
                "volume_variance_lakhs": round(tot_vol / 1e5, 3),
                "dsm_penalty_lakhs": round(tot_dsm / 1e5, 3),
                "realized_invoice_lakhs": round(tot_real / 1e5, 3),
                "net_savings_vs_discom_lakhs": round((tot_discom - tot_real) / 1e5, 3),
            },
            "rows": df.tail(limit_rows).to_dict(orient="records"),
        }

    @api.post("/audit/export-parquet")
    def export_parquet(req: ParquetExportRequest) -> Dict[str, Any]:
        written = store.export_parquet_archive(req.archive_dir)
        return {"archive_dir": req.archive_dir, "files_written": written}

    @api.get("/monitoring/drift")
    def get_drift(limit: int = Query(default=30, ge=1, le=365)) -> Dict[str, Any]:
        snaps = store.get_drift_history(limit=limit)
        alerts = [s for s in snaps if s.get("alert_triggered")]
        return {
            "snapshots_count": len(snaps),
            "active_alerts_count": len(alerts),
            "latest": snaps[0] if snaps else None,
            "history": snaps,
        }

    @api.get("/dashboard", response_class=HTMLResponse)
    def get_dashboard() -> HTMLResponse:
        html_path = api.state.dashboard_html_path
        if html_path and os.path.exists(html_path):
            with open(html_path, "r", encoding="utf-8") as f:
                return HTMLResponse(content=f.read(), status_code=200)
        counts = store.summary_counts()
        fallback_html = (
            "<!DOCTYPE html><html><head><title>Gujarat OA Co-Pilot Live Audit</title></head>"
            f"<body style='font-family:sans-serif;background:#0f172a;color:#f8fafc;padding:32px;'>"
            f"<h1>⚡ Gujarat Open Access + IEX AI Bidding Co-Pilot (v4.0)</h1>"
            f"<p>Active Tariff: <strong>{gerc.tariff_version}</strong> (Hash: <code>{gerc.tariff_hash()}</code>)</p>"
            f"<p>Audit Store Tables: <code>{counts}</code></p>"
            "</body></html>"
        )
        return HTMLResponse(content=fallback_html, status_code=200)

    return api


app = create_app()
