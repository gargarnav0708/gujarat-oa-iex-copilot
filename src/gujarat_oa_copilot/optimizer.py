"""
Gujarat Open Access Bidding & MILP Flexible Load Shifting Optimizer.
Simulates 4 distinct procurement strategies across 15-minute blocks:
  - Strategy 0: 100% DISCOM Default (HTP-I Tariff + FPPPA + ToU Peak/Solar)
  - Strategy 1: Naive Rule-of-Thumb OA Bidding (Static cap, 09:00-17:00)
  - Strategy 2: Causal AI 3-Step Bid Ladder + CVaR DAM(or GDAM)/RTM Holdback
  - Strategy 3: Causal AI 3-Step Bid Ladder + Physics-Constrained HiGHS MILP Load Shift
"""

from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd

from .config import ConsumerProfile, GERCConfig, OAMode
from .milp_optimizer import (
    MILPLoadShifter,
    SCENARIO_PROBS,
    build_bid_ladder,
    build_block_scenarios,
    cvar_holdback_grid,
    floor_lot,
)


class GujaratOABiddingSimulator:
    """Simulates and backtests Open Access bidding and MILP load shifting in Gujarat."""

    def __init__(self, gerc_config: GERCConfig | None = None, consumer: ConsumerProfile | None = None):
        self.gerc = gerc_config or GERCConfig()
        self.consumer = consumer or ConsumerProfile()

    def simulate_mode(
        self, test_df: pd.DataFrame, mode: OAMode | str | None = None
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Runs the 4-strategy comparison for a specific Gujarat OA connection mode."""
        active_mode = mode or self.consumer.oa_mode
        mode_str = active_mode.value if isinstance(active_mode, OAMode) else str(active_mode)
        is_green_oa = mode_str == OAMode.HT_11_33KV_GREEN_CAPTIVE.value

        df = test_df.copy()
        block_hours = 0.25  # 15-minute block

        # Select primary Day-Ahead market (GDAM for Green OA when available, else DAM)
        if is_green_oa and "GDAM_MCP" in df.columns:
            da_actual_mcp = df["GDAM_MCP"].fillna(df["DAM_MCP"])
            da_market_label = "GDAM"
            da_prefix = "GDAM" if "Pred_GDAM_P50" in df.columns else "DAM"
            pred_da_p50 = df["Pred_GDAM_P50"] if "Pred_GDAM_P50" in df.columns else df["Pred_DAM_P50"]
            pred_da_p75 = df["Pred_GDAM_P75"] if "Pred_GDAM_P75" in df.columns else df["Pred_DAM_P75"]
        else:
            da_actual_mcp = df["DAM_MCP"]
            da_market_label = "DAM"
            da_prefix = "DAM"
            pred_da_p50 = df["Pred_DAM_P50"]
            pred_da_p75 = df["Pred_DAM_P75"]

        pred_stage_b_rtm = (
            df["Pred_StageB_RTM_P50"] if "Pred_StageB_RTM_P50" in df.columns else df["Pred_RTM_P50"]
        )

        # 1. Regulatory Tariff & Breakeven Calculations
        df["DISCOM_Rate"] = df["Hour_Float"].apply(self.gerc.get_discom_variable_tariff)
        df["Breakeven_MCP"] = df["DISCOM_Rate"].apply(
            lambda r: self.gerc.get_breakeven_mcp(r, mode=active_mode)
        )
        df["DA_MCP_Used"] = da_actual_mcp
        df["DAM_Landed_Cost"] = da_actual_mcp.apply(
            lambda m: self.gerc.get_oa_landed_cost(m, mode=active_mode)
        )
        df["RTM_Landed_Cost"] = df["RTM_MCP"].apply(
            lambda m: self.gerc.get_oa_landed_cost(m, mode=active_mode)
        )
        df["Standard_Load_kWh"] = self.consumer.total_avg_load_mw * 1000.0 * block_hours

        # --- Strategy 0: 100% DISCOM Baseline ---
        df["Cost_S0_DISCOM"] = df["Standard_Load_kWh"] * df["DISCOM_Rate"]

        # --- Strategy 1: Naive Human / Trader Fixed-Cap Bidding ---
        naive_bid_cap = 3.60
        in_day_window = (df["Hour_Float"] >= 9.0) & (df["Hour_Float"] < 17.0)
        naive_clears_dam = in_day_window & (da_actual_mcp <= naive_bid_cap)
        naive_rtm_try = in_day_window & (~naive_clears_dam) & (df["RTM_MCP"] <= 4.20)
        df["Rate_S1_Naive"] = np.where(
            naive_clears_dam,
            df["DAM_Landed_Cost"],
            np.where(naive_rtm_try, df["RTM_Landed_Cost"], df["DISCOM_Rate"]),
        )
        df["Cost_S1_Naive"] = df["Standard_Load_kWh"] * df["Rate_S1_Naive"]

        # --- Tier 3 Stochastic Scenarios + CVaR Holdback ---
        scen = build_block_scenarios(df, self.gerc, active_mode, da_prefix=da_prefix)
        h_star, _, exp_rate_stage_a = cvar_holdback_grid(
            scen["da_cost"],
            scen["rtm_cost"],
            probs=SCENARIO_PROBS,
            beta=self.gerc.cvar_beta,
            lam=self.gerc.risk_aversion_lambda,
            h_max=self.gerc.holdback_max_frac,
        )
        spike_prob_col = f"Pred_{da_prefix}_Spike_Prob"
        if spike_prob_col in df.columns:
            p_sp = df[spike_prob_col].to_numpy(dtype=float)
            exp_rate_stage_a = (1.0 - p_sp) * exp_rate_stage_a + p_sp * scen["discom_rate"]

        df["Holdback_Frac"] = h_star
        df["Expected_Rate_StageA"] = exp_rate_stage_a

        da_actual_arr = da_actual_mcp.to_numpy(dtype=float)
        rtm_actual_arr = df["RTM_MCP"].to_numpy(dtype=float)
        dam_landed_arr = df["DAM_Landed_Cost"].to_numpy(dtype=float)
        rtm_landed_arr = df["RTM_Landed_Cost"].to_numpy(dtype=float)
        discom_arr = scen["discom_rate"]
        ceil_arr = scen["ceil"]
        stage_b_arr = pred_stage_b_rtm.to_numpy(dtype=float)

        def _settle(
            load_mw: np.ndarray | float, base_mw: np.ndarray | float, flex_mw: np.ndarray | float
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
            load_arr = np.broadcast_to(np.asarray(load_mw, dtype=float), (len(df),)).copy()
            ladder = build_bid_ladder(
                q=scen["q"],
                ceil=ceil_arr,
                rtm_cost=scen["rtm_cost"],
                probs=SCENARIO_PROBS,
                lam=self.gerc.risk_aversion_lambda,
                beta=self.gerc.cvar_beta,
                eta=scen["eta"],
                adder=scen["adder"],
                base_mw=base_mw,
                flex_mw=flex_mw,
                h=h_star,
                lot=self.gerc.iex_lot_mw,
                oa_min=self.gerc.oa_min_mw,
            )
            da_cleared_mw = (
                np.where(da_actual_arr <= ladder["price_a"] + 1e-12, ladder["mw_a"], 0.0)
                + np.where(da_actual_arr <= ladder["price_b"] + 1e-12, ladder["mw_b"], 0.0)
                + np.where(da_actual_arr <= ladder["price_c"] + 1e-12, ladder["mw_c"], 0.0)
            )
            rem_mw = np.maximum(0.0, load_arr - da_cleared_mw)
            rtm_bid_raw = floor_lot(rem_mw, lot=self.gerc.iex_lot_mw)
            can_rtm = (rtm_bid_raw >= self.gerc.oa_min_mw - 1e-9) & (stage_b_arr <= ceil_arr + 0.50)
            rtm_bid_mw = np.where(can_rtm, rtm_bid_raw, 0.0)
            rtm_cleared_mw = np.where(rtm_actual_arr <= ceil_arr + 1e-12, rtm_bid_mw, 0.0)
            discom_mw = np.maximum(0.0, load_arr - da_cleared_mw - rtm_cleared_mw)

            rate = (
                da_cleared_mw * dam_landed_arr
                + rtm_cleared_mw * rtm_landed_arr
                + discom_mw * discom_arr
            ) / np.maximum(load_arr, 1e-9)
            return rate, da_cleared_mw / np.maximum(load_arr, 1e-9), rtm_cleared_mw / np.maximum(load_arr, 1e-9), ladder

        # --- Strategy 2: AI 3-Step Bid Ladder + CVaR Holdback (Flat Load) ---
        rate_s2, dam_share_s2, rtm_share_s2, ladder_s2 = _settle(
            self.consumer.total_avg_load_mw,
            self.consumer.base_load_mw,
            self.consumer.flex_load_mw,
        )
        discom_fallback_share = np.maximum(0.0, 1.0 - dam_share_s2 - rtm_share_s2)

        df["Rate_S2_AI"] = rate_s2
        df["Cost_S2_AI"] = df["Standard_Load_kWh"] * df["Rate_S2_AI"]
        df["OA_Share_S2"] = dam_share_s2 + rtm_share_s2
        df["DAM_Share_S2"] = dam_share_s2
        df["RTM_Share_S2"] = rtm_share_s2
        df["Pred_DA_P50_Used"] = pred_da_p50
        df["Pred_DA_P75_Used"] = pred_da_p75
        df["Ladder_StepA_Price"] = ladder_s2["price_a"]
        df["Ladder_StepB_Price"] = ladder_s2["price_b"]
        df["Ladder_StepC_Price"] = ladder_s2["price_c"]
        df["Ladder_StepA_MW"] = ladder_s2["mw_a"]
        df["Ladder_StepB_MW"] = ladder_s2["mw_b"]
        df["Ladder_StepC_MW"] = ladder_s2["mw_c"]

        # --- Strategy 3: AI 3-Step Bid Ladder + Physics-Constrained MILP Load Shift ---
        shifter = MILPLoadShifter(self.consumer, self.gerc)
        flex_sched = np.full(len(df), self.consumer.flex_load_mw, dtype=float)
        milp_days_solved = 0
        milp_days_fallback = 0
        total_starts = 0

        pos_map = pd.Series(np.arange(len(df)), index=df.index)
        for _, day_group in df.groupby("Date", sort=False):
            if len(day_group) != 96:
                milp_days_fallback += 1
                continue
            ordered = day_group.sort_values("Block_Index")
            positions = pos_map.loc[ordered.index].to_numpy()
            sol = shifter.solve_day(exp_rate_stage_a[positions])
            flex_sched[positions] = sol["flex_mw"]
            if sol["fallback"]:
                milp_days_fallback += 1
            else:
                milp_days_solved += 1
                total_starts += sol["starts"]

        total_sched_mw = self.consumer.base_load_mw + flex_sched
        df["Flex_Sched_MW"] = flex_sched
        df["Shifted_Load_kWh"] = total_sched_mw * 1000.0 * block_hours
        rate_s3, _, _, _ = _settle(total_sched_mw, self.consumer.base_load_mw, flex_sched)
        df["Rate_S3_AI_Shift"] = rate_s3
        df["Cost_S3_AI_Shift"] = df["Shifted_Load_kWh"] * df["Rate_S3_AI_Shift"]

        # Summary Aggregation
        total_kwh = df["Standard_Load_kWh"].sum()
        num_days = max(1, df["Date"].nunique())
        monthly_scale = 30.0 / num_days
        annual_scale = 365.0 / num_days

        c0 = df["Cost_S0_DISCOM"].sum()
        c1 = df["Cost_S1_Naive"].sum()
        c2 = df["Cost_S2_AI"].sum()
        c3 = df["Cost_S3_AI_Shift"].sum()

        # Monthly Contract Demand Charges & DSM Deviation Risk
        months = pd.to_datetime(df["Date"]).dt.to_period("M")
        flat_mw_series = pd.Series(self.consumer.total_avg_load_mw, index=df.index)
        milp_mw_series = pd.Series(total_sched_mw, index=df.index)
        ratchet_kva = self.gerc.billing_demand_ratchet * self.consumer.contract_demand_kva

        flat_monthly_dc = []
        milp_monthly_dc = []
        for _, m_idx in df.groupby(months).groups.items():
            f_kva = max(float(flat_mw_series.loc[m_idx].max()) * 1000.0 / self.consumer.power_factor, ratchet_kva)
            m_kva = max(float(milp_mw_series.loc[m_idx].max()) * 1000.0 / self.consumer.power_factor, ratchet_kva)
            flat_monthly_dc.append(f_kva * self.gerc.demand_charge_rs_per_kva_month / 1e5)
            milp_monthly_dc.append(m_kva * self.gerc.demand_charge_rs_per_kva_month / 1e5)

        avg_dc_flat_lakhs = float(np.mean(flat_monthly_dc)) if flat_monthly_dc else 0.0
        avg_dc_milp_lakhs = float(np.mean(milp_monthly_dc)) if milp_monthly_dc else 0.0

        dsm_kwh = float(np.sum(np.abs(flex_sched - self.consumer.flex_load_mw) * 250.0))
        monthly_dsm_risk_lakhs = dsm_kwh * self.gerc.dsm_risk_rs_per_kwh * monthly_scale / 1e5

        monthly_ai_energy = float(c2 * monthly_scale / 1e5)
        monthly_shift_energy = float(c3 * monthly_scale / 1e5)

        summary = {
            "mode": mode_str,
            "day_ahead_market_used": da_market_label,
            "regulatory_stack": self.gerc.get_cost_stack_breakdown(active_mode),
            "num_days": int(num_days),
            "total_mu": round(float(total_kwh / 1e6), 3),
            "avg_discom_rate": round(float(c0 / total_kwh), 2),
            "avg_naive_oa_rate": round(float(c1 / total_kwh), 2),
            "avg_ai_oa_rate": round(float(c2 / total_kwh), 2),
            "avg_ai_shift_rate": round(float(c3 / total_kwh), 2),
            "oa_energy_share_pct": round(float(df["OA_Share_S2"].mean() * 100.0), 1),
            "dam_energy_share_pct": round(float(dam_share_s2.mean() * 100.0), 1),
            "rtm_energy_share_pct": round(float(rtm_share_s2.mean() * 100.0), 1),
            "discom_energy_share_pct": round(float(discom_fallback_share.mean() * 100.0), 1),
            "monthly_cost_discom_lakhs": round(float(c0 * monthly_scale / 1e5), 2),
            "monthly_cost_naive_lakhs": round(float(c1 * monthly_scale / 1e5), 2),
            "monthly_cost_ai_lakhs": round(monthly_ai_energy, 2),
            "monthly_cost_ai_shift_lakhs": round(monthly_shift_energy, 2),
            "monthly_savings_naive_lakhs": round(float((c0 - c1) * monthly_scale / 1e5), 2),
            "monthly_savings_ai_lakhs": round(float((c0 - c2) * monthly_scale / 1e5), 2),
            "monthly_savings_ai_shift_lakhs": round(float((c0 - c3) * monthly_scale / 1e5), 2),
            "ai_alpha_over_naive_lakhs_mo": round(float((c1 - c3) * monthly_scale / 1e5), 2),
            "annual_savings_ai_shift_crores": round(float((c0 - c3) * annual_scale / 1e7), 2),
            "savings_pct_naive": round(float((c0 - c1) / c0 * 100.0), 2),
            "savings_pct_ai": round(float((c0 - c2) / c0 * 100.0), 2),
            "savings_pct_ai_shift": round(float((c0 - c3) / c0 * 100.0), 2),
            # Tier 3 MILP, Demand Charge, & CVaR Metrics
            "milp_days_solved": int(milp_days_solved),
            "milp_days_fallback": int(milp_days_fallback),
            "avg_starts_per_day": round(float(total_starts / max(1, milp_days_solved)), 2),
            "peak_mw_flat": round(float(self.consumer.total_avg_load_mw), 2),
            "peak_mw_milp": round(float(np.max(total_sched_mw)), 2),
            "contract_demand_mw": round(float(self.consumer.contract_demand_mw), 2),
            "avg_holdback_frac": round(float(np.mean(h_star)), 3),
            "monthly_demand_charge_flat_lakhs": round(avg_dc_flat_lakhs, 2),
            "monthly_demand_charge_milp_lakhs": round(avg_dc_milp_lakhs, 2),
            "monthly_dsm_risk_lakhs": round(monthly_dsm_risk_lakhs, 2),
            "monthly_total_cost_ai_lakhs": round(monthly_ai_energy + avg_dc_flat_lakhs, 2),
            "monthly_total_cost_ai_shift_lakhs": round(
                monthly_shift_energy + avg_dc_milp_lakhs + monthly_dsm_risk_lakhs, 2
            ),
        }
        return df, summary

    @staticmethod
    def extract_hourly_demo_day(sim_df: pd.DataFrame, target_date: str = "2025-07-20") -> Dict[str, Any]:
        """Extracts a 24-hour aggregated schedule for a single demonstration day."""
        day_df = sim_df[sim_df["Date"] == pd.Timestamp(target_date)].copy()
        if day_df.empty:
            target_date = str(sim_df["Date"].unique()[min(30, len(sim_df["Date"].unique()) - 1)].date())
            day_df = sim_df[sim_df["Date"] == pd.Timestamp(target_date)].copy()

        day_df["Hour"] = day_df["Hour_Float"].astype(int)
        agg_spec: Dict[str, Any] = {
            "DAM_MCP": ("DAM_MCP", "mean"),
            "RTM_MCP": ("RTM_MCP", "mean"),
            "Pred_DAM_P50": ("Pred_DAM_P50", "mean"),
            "Pred_DAM_P75": ("Pred_DAM_P75", "mean"),
            "Pred_RTM_P50": ("Pred_RTM_P50", "mean"),
            "DISCOM_Rate": ("DISCOM_Rate", "mean"),
            "Breakeven_MCP": ("Breakeven_MCP", "mean"),
            "DAM_Landed_Cost": ("DAM_Landed_Cost", "mean"),
            "RTM_Landed_Cost": ("RTM_Landed_Cost", "mean"),
            "Effective_AI_Rate": ("Rate_S2_AI", "mean"),
            "OA_Share": ("OA_Share_S2", "mean"),
            "DAM_Share": ("DAM_Share_S2", "mean"),
            "RTM_Share": ("RTM_Share_S2", "mean"),
            "Shifted_Load_MW": ("Shifted_Load_kWh", lambda x: x.sum() / 1000.0),
        }
        if "Pred_DAM_P10" in day_df.columns:
            agg_spec["Pred_DAM_P10"] = ("Pred_DAM_P10", "mean")
        if "Pred_DAM_P90" in day_df.columns:
            agg_spec["Pred_DAM_P90"] = ("Pred_DAM_P90", "mean")
        if "Holdback_Frac" in day_df.columns:
            agg_spec["Holdback_Frac"] = ("Holdback_Frac", "mean")

        hourly = day_df.groupby("Hour").agg(**agg_spec).reset_index()
        return {
            "date": target_date,
            "hourly": hourly.round(2).to_dict(orient="records"),
        }
