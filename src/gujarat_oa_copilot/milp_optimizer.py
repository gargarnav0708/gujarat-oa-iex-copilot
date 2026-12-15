"""
Tier 3 Convex Optimization: CVaR Risk-Adjusted Bid Laddering & HiGHS MILP Load Shifting.
----------------------------------------------------------------------------------------
Replaces heuristic 0.50/1.00 RTM holdback and unconstrained block-sorting load shifts
with:
  1. Discrete 5-scenario (P10..P90) CVaR holdback optimization (`cvar_holdback_grid`
     verified against Rockafellar-Uryasev `solve_cvar_holdback_lp`).
  2. Multi-step price-quantity IEX bid ladder (`build_bid_ladder`) respecting 0.1 MW lot
     granularity and 1.0 MW minimum Open Access scheduling quantum.
  3. Physics-constrained daily 96-block MILP (`MILPLoadShifter`) via `scipy.optimize.milp`
     (HiGHS) enforcing:
       - Daily energy conservation
       - Minimum continuous ON duration (`min_up_blocks`)
       - 15-minute ramp-rate limits (`ramp_mw_per_block`) & end-of-day state continuity
       - Maximum daily start/stop cycles (`max_starts_per_day`)
       - 0.1 MW lot discretization
       - DISCOM Contract Demand cap, 85% billing ratchet floor, & marginal demand charge
       - DSM deviation penalty proxy
"""

from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import lil_matrix

from .config import ConsumerProfile, GERCConfig, OAMode


# Midpoint CDF probability masses associated with (P10, P25, P50, P75, P90):
# [0, 0.175), [0.175, 0.375), [0.375, 0.625), [0.625, 0.825), [0.825, 1.0]
SCENARIO_PROBS: np.ndarray = np.array([0.175, 0.20, 0.25, 0.20, 0.175], dtype=float)


def floor_lot(x: np.ndarray | float, lot: float = 0.1) -> np.ndarray | float:
    """Rounds `x` down to the nearest `lot` MW increment with floating-point tolerance."""
    return np.floor(np.asarray(x, dtype=float) / lot + 1e-9) * lot


def _discrete_cvar(costs: np.ndarray, probs: np.ndarray, beta: float) -> np.ndarray:
    """
    Computes exact discrete Rockafellar-Uryasev CVaR_beta along the last axis (`S=5`):
      CVaR_beta(C) = min_{t in C} [ t + (1 / (1 - beta)) * sum_s probs[s] * max(C_s - t, 0) ]
    Supports arbitrary leading batch dimensions `(*, S)`.
    """
    # costs shape: (..., S) -> t candidates: (..., S, 1) vs costs: (..., 1, S)
    t_cand = costs[..., :, None]
    excess = np.maximum(costs[..., None, :] - t_cand, 0.0)
    tail_exp = np.sum(excess * probs, axis=-1) / (1.0 - beta)
    cvar_candidates = costs + tail_exp
    return np.min(cvar_candidates, axis=-1)


def build_block_scenarios(
    df: pd.DataFrame,
    gerc: GERCConfig,
    mode: OAMode | str,
    da_prefix: str = "DAM",
) -> Dict[str, Any]:
    """
    Constructs 5-scenario (N, 5) landed-cost matrices for Day-Ahead (`da_cost`)
    and Intraday RTM (`rtm_cost`) across all N blocks.
    """
    active_prefix = da_prefix
    if active_prefix == "GDAM" and "Pred_GDAM_P50" not in df.columns:
        active_prefix = "DAM"

    p50 = df[f"Pred_{active_prefix}_P50"].to_numpy(dtype=float)
    p25 = df[f"Pred_{active_prefix}_P25"].to_numpy(dtype=float) if f"Pred_{active_prefix}_P25" in df.columns else p50
    p75 = df[f"Pred_{active_prefix}_P75"].to_numpy(dtype=float) if f"Pred_{active_prefix}_P75" in df.columns else p50
    p10 = df[f"Pred_{active_prefix}_P10"].to_numpy(dtype=float) if f"Pred_{active_prefix}_P10" in df.columns else p25
    p90 = df[f"Pred_{active_prefix}_P90"].to_numpy(dtype=float) if f"Pred_{active_prefix}_P90" in df.columns else p75
    q = np.column_stack([p10, p25, p50, p75, p90])

    r50_col = "Pred_StageA_RTM_P50" if "Pred_StageA_RTM_P50" in df.columns else "Pred_RTM_P50"
    r50 = df[r50_col].to_numpy(dtype=float)
    rtm_s = np.clip(r50[:, None] + (q - q[:, 2:3]) * gerc.rtm_scenario_vol_mult, 0.1, 12.0)

    eta, adder = gerc.get_loss_and_adder(mode)
    discom_rate = df["DISCOM_Rate"].to_numpy(dtype=float)
    breakeven = df["Breakeven_MCP"].to_numpy(dtype=float)
    ceil = np.maximum(0.0, breakeven - 0.02)

    rtm_landed = rtm_s / eta + adder
    da_landed = q / eta + adder

    rtm_cost = np.where(
        rtm_s <= ceil[:, None],
        rtm_landed + gerc.rtm_transaction_risk_rs_kwh,
        discom_rate[:, None],
    )
    da_cost = np.where(q <= ceil[:, None], da_landed, rtm_cost)

    return {
        "q": q,
        "rtm_s": rtm_s,
        "da_cost": da_cost,
        "rtm_cost": rtm_cost,
        "ceil": ceil,
        "discom_rate": discom_rate,
        "eta": eta,
        "adder": adder,
    }


def cvar_holdback_grid(
    da_cost: np.ndarray,
    rtm_cost: np.ndarray,
    probs: np.ndarray = SCENARIO_PROBS,
    beta: float = 0.90,
    lam: float = 0.5,
    h_max: float = 0.5,
    n_grid: int = 21,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized CVaR holdback optimization over `h in linspace(0, h_max, n_grid)`:
      min_h  E_pi[c(h)] + lam * CVaR_beta(c(h))
    where `c(h) = (1 - h) * da_cost + h * rtm_cost`.
    Returns `(h_star, best_obj, expected_cost_at_h_star)`.
    """
    h_grid = np.linspace(0.0, h_max, n_grid)
    # Shape: (G, N, S)
    c_grid = (1.0 - h_grid[:, None, None]) * da_cost[None, :, :] + h_grid[:, None, None] * rtm_cost[None, :, :]
    exp_cost = np.sum(c_grid * probs[None, None, :], axis=-1)  # (G, N)
    cvar = _discrete_cvar(c_grid, probs, beta=beta)            # (G, N)
    obj = exp_cost + lam * cvar                                # (G, N)

    best_idx = np.argmin(obj, axis=0)
    cols = np.arange(da_cost.shape[0])
    h_star = h_grid[best_idx]
    best_obj = obj[best_idx, cols]
    exp_at_star = exp_cost[best_idx, cols]
    return h_star, best_obj, exp_at_star


def solve_cvar_holdback_lp(
    da_cost: np.ndarray,
    rtm_cost: np.ndarray,
    probs: np.ndarray = SCENARIO_PROBS,
    beta: float = 0.90,
    lam: float = 0.5,
    h_max: float = 0.5,
) -> Tuple[float, float]:
    """
    Exact Rockafellar-Uryasev Linear Program for single-block CVaR holdback `h`:
      Vars: [h, t, z_0, z_1, z_2, z_3, z_4]
    Used to validate `cvar_holdback_grid` accuracy.
    """
    da = np.asarray(da_cost, dtype=float)
    rtm = np.asarray(rtm_cost, dtype=float)
    s_len = len(probs)

    diff = rtm - da
    c_obj = np.zeros(2 + s_len, dtype=float)
    c_obj[0] = float(np.sum(probs * diff))
    c_obj[1] = float(lam)
    c_obj[2:] = float(lam) * probs / (1.0 - beta)
    const_term = float(np.sum(probs * da))

    # (rtm_s - da_s) * h - t - z_s <= -da_s
    A_ub = np.zeros((s_len, 2 + s_len), dtype=float)
    A_ub[:, 0] = diff
    A_ub[:, 1] = -1.0
    np.fill_diagonal(A_ub[:, 2:], -1.0)
    b_ub = -da

    bounds = [(0.0, h_max), (None, None)] + [(0.0, None)] * s_len
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"CVaR LP failed: {res.message}")
    return float(res.x[0]), float(res.fun + const_term)


def build_bid_ladder(
    q: np.ndarray,
    ceil: np.ndarray,
    rtm_cost: np.ndarray,
    probs: np.ndarray,
    lam: float,
    beta: float,
    eta: float,
    adder: float,
    base_mw: np.ndarray | float,
    flex_mw: np.ndarray | float,
    h: np.ndarray,
    lot: float = 0.1,
    oa_min: float = 1.0,
) -> Dict[str, np.ndarray]:
    """
    Constructs a 3-step price-quantity IEX Day-Ahead bid ladder per 15-min block:
      - Step A (Firm Base): price = `ceil`, volume = `floor_lot((1 - h) * base_mw)`
      - Step B (Flex Upper): price = `min(ceil, max(P75, p_ce))`, volume = `floor_lot((1 - h) * flex_mw / 2)`
      - Step C (Flex Lower): price = `min(ceil, max(P50, p_ce))`, volume = `floor_lot((1 - h) * flex_mw / 2)`
    where `p_ce` is the certainty-equivalent MCP from the CVaR-adjusted RTM cost.
    Enforces `total_mw >= oa_min` (otherwise sets all step MWs to 0.0).
    """
    n = q.shape[0]
    base_arr = np.broadcast_to(np.asarray(base_mw, dtype=float), (n,)).copy()
    flex_arr = np.broadcast_to(np.asarray(flex_mw, dtype=float), (n,)).copy()

    exp_rtm = np.sum(rtm_cost * probs[None, :], axis=-1)
    cvar_rtm = _discrete_cvar(rtm_cost, probs, beta=beta)
    c_ra = exp_rtm + lam * (cvar_rtm - exp_rtm)
    p_ce = np.maximum(0.0, (c_ra - adder) * eta)

    price_a = ceil.copy()
    price_b = np.minimum(ceil, np.maximum(q[:, 3], p_ce))
    price_c = np.minimum(ceil, np.maximum(q[:, 2], p_ce))
    # Ensure strict non-increasing step prices: A >= B >= C
    price_b = np.minimum(price_a, price_b)
    price_c = np.minimum(price_b, price_c)

    one_minus_h = 1.0 - h
    mw_a = floor_lot(one_minus_h * base_arr, lot=lot)
    mw_b = floor_lot(one_minus_h * (flex_arr / 2.0), lot=lot)
    mw_c = floor_lot(one_minus_h * (flex_arr / 2.0), lot=lot)

    total_mw = mw_a + mw_b + mw_c
    below_min = total_mw < (oa_min - 1e-9)
    if np.any(below_min):
        mw_a = np.where(below_min, 0.0, mw_a)
        mw_b = np.where(below_min, 0.0, mw_b)
        mw_c = np.where(below_min, 0.0, mw_c)

    return {
        "price_a": price_a,
        "price_b": price_b,
        "price_c": price_c,
        "mw_a": mw_a,
        "mw_b": mw_b,
        "mw_c": mw_c,
    }


class MILPLoadShifter:
    """
    Daily 96-block Mixed-Integer Linear Program (HiGHS) for industrial flexible load shifting.
    """

    def __init__(self, consumer: ConsumerProfile, gerc: GERCConfig):
        self.consumer = consumer
        self.gerc = gerc

    def solve_day(self, expected_rate_96: np.ndarray) -> Dict[str, Any]:
        """
        Solves the 96-block MILP schedule for a single 24-hour day.
        Returns `flex_mw` (96,), solver status, feasibility/fallback flags, starts, and peak MW.
        """
        T = 96
        rate = np.asarray(expected_rate_96, dtype=float)
        if len(rate) != T:
            raise ValueError(f"Expected 96 blocks per day, got {len(rate)}.")

        c_prof = self.consumer
        g = self.gerc
        lot = g.iex_lot_mw
        base = c_prof.base_load_mw
        flex_base = c_prof.flex_load_mw
        cd_mw = c_prof.contract_demand_mw
        ratchet_mw = c_prof.ratchet_floor_mw(g)

        nmax = int(round(min(c_prof.flex_max_mw, cd_mw - base) / lot))
        nmin = int(round(c_prof.flex_min_on_mw / lot))
        target_lots = int(round(flex_base * 24.0 / 0.25 / lot))
        base_lots = int(round(flex_base / lot))
        ramp_lots = int(round(c_prof.ramp_mw_per_block / lot))

        flat_flex = np.full(T, flex_base, dtype=float)
        if base > cd_mw + 1e-9 or nmax < nmin or (nmax * T < target_lots):
            return {
                "flex_mw": flat_flex,
                "status": -1,
                "success": False,
                "feasible": False,
                "starts": 0,
                "peak_mw": float(base + flex_base),
                "objective": float(np.sum(250.0 * flex_base * rate)),
                "fallback": True,
            }

        # Variables: n[0..95], u[96..191], s[192..287], d[288..383], Pk[384]
        nU, nS, nD, P_idx, nv = T, 2 * T, 3 * T, 4 * T, 4 * T + 1

        c_obj = np.zeros(nv, dtype=float)
        c_obj[:T] = (lot * 1000.0 * 0.25) * rate  # 25 * rate
        c_obj[nD : nD + T] = 250.0 * g.dsm_risk_rs_per_kwh
        c_obj[P_idx] = g.demand_charge_rs_per_kva_month * 1000.0 / c_prof.power_factor / 30.0

        max_rows = 8 * T + 4
        A = lil_matrix((max_rows, nv), dtype=float)
        lb = np.empty(max_rows, dtype=float)
        ub = np.empty(max_rows, dtype=float)
        r = 0

        def add_row(coefs: list[tuple[int, float]], lo: float, hi: float) -> None:
            nonlocal r
            for j, v in coefs:
                A[r, j] = v
            lb[r] = lo
            ub[r] = hi
            r += 1

        # 1. Daily energy conservation
        add_row([(t, 1.0) for t in range(T)], float(target_lots), float(target_lots))

        L = c_prof.min_up_blocks
        for t in range(T):
            # 2. On/off capacity & minimum stable load
            add_row([(t, 1.0), (nU + t, -float(nmax))], -np.inf, 0.0)
            add_row([(t, 1.0), (nU + t, -float(nmin))], 0.0, np.inf)

            # 3. Startup indicator (assuming u_{-1} = 1)
            if t == 0:
                add_row([(nS, 1.0), (nU, -1.0)], -1.0, np.inf)
            else:
                add_row([(nS + t, 1.0), (nU + t, -1.0), (nU + t - 1, 1.0)], 0.0, np.inf)

            # 4. Minimum continuous ON time
            Lt = min(L, T - t)
            add_row([(nU + k, 1.0) for k in range(t, t + Lt)] + [(nS + t, -float(Lt))], 0.0, np.inf)

            # 5. 15-min ramp-rate limits (starting from flex_base)
            if t == 0:
                add_row([(0, 1.0)], float(base_lots - ramp_lots), float(base_lots + ramp_lots))
            else:
                add_row([(t, 1.0), (t - 1, -1.0)], -float(ramp_lots), float(ramp_lots))

            # 6. DSM deviation linearization: d_t >= |0.1 * n_t - flex_base|
            add_row([(nD + t, 1.0), (t, -lot)], -flex_base, np.inf)
            add_row([(nD + t, 1.0), (t, lot)], flex_base, np.inf)

            # 7. Peak demand tracking: Pk >= base + 0.1 * n_t
            add_row([(P_idx, 1.0), (t, -lot)], base, np.inf)

        # End-of-day ramp continuity vs flex_base
        add_row([(T - 1, 1.0)], float(base_lots - ramp_lots), float(base_lots + ramp_lots))
        # Max daily starts
        add_row([(nS + t, 1.0) for t in range(T)], -np.inf, float(c_prof.max_starts_per_day))

        A_csc = A[:r].tocsc()
        lb_arr = lb[:r]
        ub_arr = ub[:r]

        var_lo = np.zeros(nv, dtype=float)
        var_lo[P_idx] = ratchet_mw
        var_hi = np.concatenate(
            [
                np.full(T, float(nmax), dtype=float),
                np.ones(2 * T, dtype=float),
                np.full(T, np.inf, dtype=float),
                np.array([np.inf], dtype=float),
            ]
        )
        integrality = np.concatenate([np.ones(3 * T), np.zeros(T + 1)])

        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(var_lo, var_hi),
            constraints=LinearConstraint(A_csc, lb_arr, ub_arr),
            options={"time_limit": 3.0, "mip_rel_gap": 5e-3},
        )

        if res.x is None:
            return {
                "flex_mw": flat_flex,
                "status": int(res.status),
                "success": False,
                "feasible": False,
                "starts": 0,
                "peak_mw": float(base + flex_base),
                "objective": float(np.sum(250.0 * flex_base * rate)),
                "fallback": True,
            }

        flex_mw = np.round(res.x[:T] * lot, 4)
        starts = int(np.round(np.sum(res.x[nS : nS + T])))
        peak_mw = float(base + np.max(flex_mw))
        return {
            "flex_mw": flex_mw,
            "status": int(res.status),
            "success": bool(res.success),
            "feasible": True,
            "starts": starts,
            "peak_mw": peak_mw,
            "objective": float(res.fun),
            "fallback": False,
        }
