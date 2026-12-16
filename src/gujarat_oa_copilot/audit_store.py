"""
Regulatory & Financial Audit Trail Store (DuckDB + Parquet).
------------------------------------------------------------
Persists every daily Stage A/B quantile forecast, 3-step IEX bid ladder submitted,
plant operator sign-off, cleared market outcome, realized vs. simulated P&L
attribution, DAG task execution trace, and GERC tariff version fingerprint for
financial and SLDC/GERC regulatory auditing.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import threading
from typing import Any, Dict, List, Optional
import duckdb
import pandas as pd

from .config import GERCConfig


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AuditStore:
    """
    DuckDB-backed immutable ledger with one-call Parquet archive export.
    Supports both file-backed databases (`outputs/audit_trail.duckdb`) and
    in-memory (`:memory:`) instances for unit and replay testing.
    """

    TABLES = (
        "tariff_versions",
        "daily_forecasts",
        "submitted_bids",
        "clearing_outcomes",
        "dag_task_runs",
        "drift_snapshots",
    )

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.conn = duckdb.connect(db_path)
        self._init_schema()

    def _exec(self, sql: str, params: Optional[List[Any]] = None) -> None:
        """Executes a DDL/DML statement and drains any pending DuckDB 2.0 result set."""
        with self._lock:
            if params is not None:
                res = self.conn.execute(sql, params)
            else:
                res = self.conn.execute(sql)
            res.fetchall()

    def _init_schema(self) -> None:
        """Creates all regulatory, forecast, bidding, clearing, and MLOps tables if absent."""
        ddls = [
            """
            CREATE TABLE IF NOT EXISTS tariff_versions (
                tariff_version VARCHAR,
                tariff_hash VARCHAR,
                registered_at_utc VARCHAR,
                payload_json VARCHAR
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS daily_forecasts (
                run_id VARCHAR,
                delivery_date VARCHAR,
                block_index INTEGER,
                stage VARCHAR,
                market VARCHAR,
                p10 DOUBLE,
                p25 DOUBLE,
                p50 DOUBLE,
                p75 DOUBLE,
                p90 DOUBLE,
                spike_prob DOUBLE,
                hurdle_mean DOUBLE,
                created_at_utc VARCHAR
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS submitted_bids (
                run_id VARCHAR,
                delivery_date VARCHAR,
                block_index INTEGER,
                oa_mode VARCHAR,
                market VARCHAR,
                step_a_price DOUBLE,
                step_a_mw DOUBLE,
                step_b_price DOUBLE,
                step_b_mw DOUBLE,
                step_c_price DOUBLE,
                step_c_mw DOUBLE,
                holdback_frac DOUBLE,
                scheduled_flex_mw DOUBLE,
                total_scheduled_mw DOUBLE,
                tariff_version VARCHAR,
                tariff_hash VARCHAR,
                operator_signed_off BOOLEAN,
                signed_off_by VARCHAR,
                created_at_utc VARCHAR
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS clearing_outcomes (
                run_id VARCHAR,
                delivery_date VARCHAR,
                block_index INTEGER,
                oa_mode VARCHAR,
                da_mcp DOUBLE,
                rtm_mcp DOUBLE,
                da_cleared_mw DOUBLE,
                rtm_cleared_mw DOUBLE,
                discom_drawal_mw DOUBLE,
                scheduled_load_mw DOUBLE,
                actual_load_mw DOUBLE,
                baseline_discom_cost_rs DOUBLE,
                simulated_expected_cost_rs DOUBLE,
                forecast_error_cost_rs DOUBLE,
                volume_variance_cost_rs DOUBLE,
                dsm_penalty_rs DOUBLE,
                realized_invoice_rs DOUBLE,
                created_at_utc VARCHAR
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS dag_task_runs (
                run_id VARCHAR,
                task_name VARCHAR,
                delivery_date VARCHAR,
                scheduled_slot_ist VARCHAR,
                status VARCHAR,
                duration_ms DOUBLE,
                fallback_used BOOLEAN,
                details_json VARCHAR,
                executed_at_utc VARCHAR
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS drift_snapshots (
                run_id VARCHAR,
                window_end_date VARCHAR,
                rolling_7d_dam_mae DOUBLE,
                w2_congestion_freq_pct DOUBLE,
                cov50_empirical DOUBLE,
                cov50_drift DOUBLE,
                cov80_empirical DOUBLE,
                cov80_drift DOUBLE,
                max_feature_psi DOUBLE,
                alert_triggered BOOLEAN,
                notes VARCHAR,
                created_at_utc VARCHAR
            )
            """,
        ]
        for ddl in ddls:
            self._exec(ddl)

    def _insert_df(self, table: str, df: pd.DataFrame) -> None:
        """Bulk-inserts a DataFrame into `table` cleanly under DuckDB 2.0."""
        if df.empty:
            return
        with self._lock:
            view_name = f"_tmp_{table}"
            self.conn.register(view_name, df)
            try:
                self.conn.execute(f"INSERT INTO {table} SELECT * FROM {view_name}").fetchall()
            finally:
                self.conn.unregister(view_name)

    def register_tariff(self, gerc: GERCConfig) -> str:
        """Idempotently registers a GERC tariff configuration by version and SHA-256 hash."""
        t_hash = gerc.tariff_hash()
        with self._lock:
            rows = self.conn.execute(
                "SELECT COUNT(*) FROM tariff_versions WHERE tariff_version = ? AND tariff_hash = ?",
                [gerc.tariff_version, t_hash],
            ).fetchall()
            if rows[0][0] == 0:
                self._exec(
                    "INSERT INTO tariff_versions VALUES (?, ?, ?, ?)",
                    [gerc.tariff_version, t_hash, _utc_now_iso(), json.dumps(gerc.to_dict(), sort_keys=True)],
                )
        return t_hash

    def record_forecasts(
        self,
        run_id: str,
        delivery_date: str,
        stage: str,
        market: str,
        df: pd.DataFrame,
    ) -> int:
        """Persists 96-block (or 2-block RTM) quantile & spike forecasts into `daily_forecasts`."""
        if df.empty:
            return 0
        now = _utc_now_iso()
        p50_col = f"Pred_{market}_P50" if f"Pred_{market}_P50" in df.columns else "Pred_RTM_P50"
        if stage == "StageB" and "Pred_StageB_RTM_P50" in df.columns:
            p50_col = "Pred_StageB_RTM_P50"
        elif stage == "StageA" and market == "RTM" and "Pred_StageA_RTM_P50" in df.columns:
            p50_col = "Pred_StageA_RTM_P50"

        p50 = df[p50_col].astype(float)
        p25 = df[f"Pred_{market}_P25"].astype(float) if f"Pred_{market}_P25" in df.columns else p50
        p75 = df[f"Pred_{market}_P75"].astype(float) if f"Pred_{market}_P75" in df.columns else p50
        p10 = df[f"Pred_{market}_P10"].astype(float) if f"Pred_{market}_P10" in df.columns else p25
        p90 = df[f"Pred_{market}_P90"].astype(float) if f"Pred_{market}_P90" in df.columns else p75
        sp_prob = df[f"Pred_{market}_Spike_Prob"].astype(float) if f"Pred_{market}_Spike_Prob" in df.columns else 0.0
        hurdle = df[f"Pred_{market}_Hurdle_Mean"].astype(float) if f"Pred_{market}_Hurdle_Mean" in df.columns else p50

        ins_df = pd.DataFrame(
            {
                "run_id": run_id,
                "delivery_date": str(delivery_date),
                "block_index": df["Block_Index"].astype(int).to_numpy(),
                "stage": stage,
                "market": market,
                "p10": p10.to_numpy() if hasattr(p10, "to_numpy") else p10,
                "p25": p25.to_numpy() if hasattr(p25, "to_numpy") else p25,
                "p50": p50.to_numpy() if hasattr(p50, "to_numpy") else p50,
                "p75": p75.to_numpy() if hasattr(p75, "to_numpy") else p75,
                "p90": p90.to_numpy() if hasattr(p90, "to_numpy") else p90,
                "spike_prob": sp_prob.to_numpy() if hasattr(sp_prob, "to_numpy") else sp_prob,
                "hurdle_mean": hurdle.to_numpy() if hasattr(hurdle, "to_numpy") else hurdle,
                "created_at_utc": now,
            }
        )
        self._insert_df("daily_forecasts", ins_df)
        return len(ins_df)

    def record_submitted_bids(
        self,
        run_id: str,
        delivery_date: str,
        oa_mode: str,
        market: str,
        gerc: GERCConfig,
        sim_df: pd.DataFrame,
        signed_off: bool = False,
        signed_off_by: str = "",
    ) -> int:
        """Persists a 96-block 3-step IEX bid ladder and MILP flex schedule into `submitted_bids`."""
        if sim_df.empty:
            return 0
        t_hash = self.register_tariff(gerc)
        now = _utc_now_iso()
        total_mw = sim_df["Shifted_Load_kWh"].to_numpy(dtype=float) / 250.0
        flex_mw = (
            sim_df["Flex_Sched_MW"].to_numpy(dtype=float)
            if "Flex_Sched_MW" in sim_df.columns
            else np.zeros(len(sim_df))
        )
        ins_df = pd.DataFrame(
            {
                "run_id": run_id,
                "delivery_date": str(delivery_date),
                "block_index": sim_df["Block_Index"].astype(int).to_numpy(),
                "oa_mode": oa_mode,
                "market": market,
                "step_a_price": sim_df["Ladder_StepA_Price"].to_numpy(dtype=float),
                "step_a_mw": sim_df["Ladder_StepA_MW"].to_numpy(dtype=float),
                "step_b_price": sim_df["Ladder_StepB_Price"].to_numpy(dtype=float),
                "step_b_mw": sim_df["Ladder_StepB_MW"].to_numpy(dtype=float),
                "step_c_price": sim_df["Ladder_StepC_Price"].to_numpy(dtype=float),
                "step_c_mw": sim_df["Ladder_StepC_MW"].to_numpy(dtype=float),
                "holdback_frac": sim_df["Holdback_Frac"].to_numpy(dtype=float),
                "scheduled_flex_mw": flex_mw,
                "total_scheduled_mw": total_mw,
                "tariff_version": gerc.tariff_version,
                "tariff_hash": t_hash,
                "operator_signed_off": bool(signed_off),
                "signed_off_by": signed_off_by,
                "created_at_utc": now,
            }
        )
        self._exec(
            "DELETE FROM submitted_bids WHERE delivery_date = ? AND oa_mode = ?",
            [str(delivery_date), oa_mode],
        )
        self._insert_df("submitted_bids", ins_df)
        return len(ins_df)

    def signoff_bids(self, delivery_date: str, oa_mode: Optional[str] = None, operator_id: str = "plant_operator") -> int:
        """Marks submitted bids for `delivery_date` as signed off by plant operations before gate closure."""
        with self._lock:
            if oa_mode:
                cnt = self.conn.execute(
                    "SELECT COUNT(*) FROM submitted_bids WHERE delivery_date = ? AND oa_mode = ?",
                    [str(delivery_date), oa_mode],
                ).fetchall()[0][0]
                self._exec(
                    "UPDATE submitted_bids SET operator_signed_off = TRUE, signed_off_by = ? WHERE delivery_date = ? AND oa_mode = ?",
                    [operator_id, str(delivery_date), oa_mode],
                )
            else:
                cnt = self.conn.execute(
                    "SELECT COUNT(*) FROM submitted_bids WHERE delivery_date = ?",
                    [str(delivery_date)],
                ).fetchall()[0][0]
                self._exec(
                    "UPDATE submitted_bids SET operator_signed_off = TRUE, signed_off_by = ? WHERE delivery_date = ?",
                    [operator_id, str(delivery_date)],
                )
        return int(cnt)

    def record_clearing_outcomes(
        self,
        run_id: str,
        delivery_date: str,
        oa_mode: str,
        pnl_df: pd.DataFrame,
    ) -> int:
        """Persists ex-post block clearing volumes and decomposed P&L attribution rows."""
        if pnl_df.empty:
            return 0
        now = _utc_now_iso()
        ins_df = pd.DataFrame(
            {
                "run_id": run_id,
                "delivery_date": str(delivery_date),
                "block_index": pnl_df["Block_Index"].astype(int).to_numpy(),
                "oa_mode": oa_mode,
                "da_mcp": pnl_df["DA_MCP_Used"].to_numpy(dtype=float),
                "rtm_mcp": pnl_df["RTM_MCP"].to_numpy(dtype=float),
                "da_cleared_mw": pnl_df["DA_Cleared_MW"].to_numpy(dtype=float),
                "rtm_cleared_mw": pnl_df["RTM_Cleared_MW"].to_numpy(dtype=float),
                "discom_drawal_mw": pnl_df["DISCOM_Drawal_MW"].to_numpy(dtype=float),
                "scheduled_load_mw": pnl_df["Scheduled_Load_MW"].to_numpy(dtype=float),
                "actual_load_mw": pnl_df["Actual_Load_MW"].to_numpy(dtype=float),
                "baseline_discom_cost_rs": pnl_df["Baseline_DISCOM_Cost_Rs"].to_numpy(dtype=float),
                "simulated_expected_cost_rs": pnl_df["Simulated_Expected_Cost_Rs"].to_numpy(dtype=float),
                "forecast_error_cost_rs": pnl_df["Forecast_Error_Cost_Rs"].to_numpy(dtype=float),
                "volume_variance_cost_rs": pnl_df["Volume_Variance_Cost_Rs"].to_numpy(dtype=float),
                "dsm_penalty_rs": pnl_df["DSM_Penalty_Rs"].to_numpy(dtype=float),
                "realized_invoice_rs": pnl_df["Realized_Invoice_Rs"].to_numpy(dtype=float),
                "created_at_utc": now,
            }
        )
        self._exec(
            "DELETE FROM clearing_outcomes WHERE delivery_date = ? AND oa_mode = ?",
            [str(delivery_date), oa_mode],
        )
        self._insert_df("clearing_outcomes", ins_df)
        return len(ins_df)

    def record_dag_task(
        self,
        run_id: str,
        task_name: str,
        delivery_date: str,
        scheduled_slot_ist: str,
        status: str,
        duration_ms: float,
        fallback_used: bool = False,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Records an orchestration task execution entry into `dag_task_runs`."""
        self._exec(
            "INSERT INTO dag_task_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                run_id,
                task_name,
                str(delivery_date),
                scheduled_slot_ist,
                status,
                round(float(duration_ms), 2),
                bool(fallback_used),
                json.dumps(details or {}, default=str),
                _utc_now_iso(),
            ],
        )

    def record_drift_snapshot(self, run_id: str, snapshot: Dict[str, Any]) -> None:
        """Persists a rolling 7-day forecast/coverage/congestion drift snapshot."""
        self._exec(
            "INSERT INTO drift_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                run_id,
                str(snapshot.get("window_end_date", "")),
                float(snapshot.get("rolling_7d_dam_mae", 0.0)),
                float(snapshot.get("w2_congestion_freq_pct", 0.0)),
                float(snapshot.get("cov50_empirical", 0.0)),
                float(snapshot.get("cov50_drift", 0.0)),
                float(snapshot.get("cov80_empirical", 0.0)),
                float(snapshot.get("cov80_drift", 0.0)),
                float(snapshot.get("max_feature_psi", 0.0)),
                bool(snapshot.get("alert_triggered", False)),
                str(snapshot.get("notes", "")),
                _utc_now_iso(),
            ],
        )

    def export_parquet_archive(self, archive_dir: str) -> Dict[str, str]:
        """Exports all non-empty audit tables to Apache Parquet files for cold storage."""
        os.makedirs(archive_dir, exist_ok=True)
        written: Dict[str, str] = {}
        with self._lock:
            for tbl in self.TABLES:
                df = self.conn.execute(f"SELECT * FROM {tbl}").df()
                if not df.empty:
                    out_path = os.path.join(archive_dir, f"{tbl}.parquet")
                    df.to_parquet(out_path, index=False)
                    written[tbl] = out_path
        return written

    def get_bids(self, delivery_date: str, oa_mode: Optional[str] = None) -> pd.DataFrame:
        """Fetches the 96-block submitted bid sheet for `delivery_date`."""
        with self._lock:
            if oa_mode:
                return self.conn.execute(
                    "SELECT * FROM submitted_bids WHERE delivery_date = ? AND oa_mode = ? ORDER BY block_index",
                    [str(delivery_date), oa_mode],
                ).df()
            return self.conn.execute(
                "SELECT * FROM submitted_bids WHERE delivery_date = ? ORDER BY oa_mode, block_index",
                [str(delivery_date)],
            ).df()

    def get_clearing_ledger(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        oa_mode: Optional[str] = None,
    ) -> pd.DataFrame:
        """Queries historical clearing & P&L attribution ledger rows."""
        clauses = ["1=1"]
        params: List[Any] = []
        if start_date:
            clauses.append("delivery_date >= ?")
            params.append(str(start_date))
        if end_date:
            clauses.append("delivery_date <= ?")
            params.append(str(end_date))
        if oa_mode:
            clauses.append("oa_mode = ?")
            params.append(oa_mode)
        query = f"SELECT * FROM clearing_outcomes WHERE {' AND '.join(clauses)} ORDER BY delivery_date, block_index"
        with self._lock:
            return self.conn.execute(query, params).df()

    def get_dag_runs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Returns recent DAG task executions ordered newest-first."""
        with self._lock:
            df = self.conn.execute(
                "SELECT * FROM dag_task_runs ORDER BY executed_at_utc DESC LIMIT ?", [int(limit)]
            ).df()
        return df.to_dict(orient="records")

    def get_drift_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Returns recent drift monitoring snapshots ordered newest-first."""
        with self._lock:
            df = self.conn.execute(
                "SELECT * FROM drift_snapshots ORDER BY window_end_date DESC, created_at_utc DESC LIMIT ?",
                [int(limit)],
            ).df()
        return df.to_dict(orient="records")

    def get_tariffs(self) -> List[Dict[str, Any]]:
        """Returns all registered GERC tariff versions."""
        with self._lock:
            return self.conn.execute(
                "SELECT * FROM tariff_versions ORDER BY registered_at_utc DESC"
            ).df().to_dict(orient="records")

    def summary_counts(self) -> Dict[str, int]:
        """Returns current row counts across all 6 audit tables."""
        with self._lock:
            return {
                tbl: int(self.conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchall()[0][0])
                for tbl in self.TABLES
            }

    def close(self) -> None:
        """Closes the underlying DuckDB connection."""
        with self._lock:
            self.conn.close()
