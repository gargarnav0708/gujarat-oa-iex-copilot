"""
Gujarat Electricity Regulatory Commission (GERC) Tariff & Open Access Cost Stack Engine.
Covers HTP-I DISCOM Tariffs (DGVCL, PGVCL, UGVCL, MGVCL), Time-of-Use (ToU) Peak/Solar windows,
GETCO STU transmission charges, Cross-Subsidy Surcharge (CSS), Additional Surcharge (AS),
and technical network losses (ISTS, STU, and DISCOM Wheeling).
"""

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
from typing import Dict, Any


class OAMode(str, Enum):
    """Supported Gujarat Open Access regulatory and voltage connection profiles."""
    EHV_66KV_STANDARD = "66kV_Standard_OA"
    HT_11_33KV_STANDARD = "11_33kV_Standard_OA"
    HT_11_33KV_GREEN_CAPTIVE = "11_33kV_Green_Captive_Blend"


@dataclass
class ConsumerProfile:
    """
    Industrial C&I Consumer load, flex-dispatch physics, and contract demand configuration.

    Note on default `contract_demand_kva = 6600.0`:
      With `power_factor = 0.95`, Contract Demand is `6.27 MW` and the `0.85` billing
      ratchet floor is `5.33 MW`. Since the flat baseline peak is `5.0 MW`, shifting
      up to ~`0.33 MW` extra flex above `1.0 MW` incurs zero incremental demand charge,
      while larger peak shifts trigger the `Rs. 475/kVA/month` marginal demand charge
      tradeoff inside the MILP objective.
    """
    name: str = "Gujarat 5 MW C&I Plant (Textile / Pharma / Steel)"
    base_load_mw: float = 4.0       # Continuous unshiftable base load (MW)
    flex_load_mw: float = 1.0       # Shiftable process/HVAC/pumping load (MW)
    oa_mode: OAMode = OAMode.EHV_66KV_STANDARD
    flex_max_mw: float = 2.0        # Maximum instantaneous flexible load (MW)
    flex_min_on_mw: float = 0.5     # Minimum stable flexible load when ON (MW)
    min_up_blocks: int = 8          # Minimum continuous ON duration (8 blocks = 2 hours)
    ramp_mw_per_block: float = 0.5  # Maximum 15-minute ramp rate (MW/block)
    max_starts_per_day: int = 3     # Maximum daily start/stop cycles for flex equipment
    contract_demand_kva: float = 6600.0  # Sanctioned DISCOM Contract Demand (kVA)
    power_factor: float = 0.95      # Plant average power factor for kVA <-> MW conversion

    @property
    def total_avg_load_mw(self) -> float:
        """Returns combined average plant load (MW) = base + flex."""
        return self.base_load_mw + self.flex_load_mw

    @property
    def contract_demand_mw(self) -> float:
        """Returns sanctioned Contract Demand in MW (`contract_demand_kva * power_factor / 1000`)."""
        return (self.contract_demand_kva * self.power_factor) / 1000.0

    def ratchet_floor_mw(self, gerc: "GERCConfig") -> float:
        """Returns minimum monthly billing demand floor in MW under the DISCOM ratchet."""
        return gerc.billing_demand_ratchet * self.contract_demand_mw


@dataclass
class GERCConfig:
    """
    Official Gujarat Electricity Regulatory Commission (GERC) HTP-I & Open Access parameters
    (FY 2024-25 / FY 2025-26 baseline). All monetary values in Rs./kWh unless noted.
    """
    # 1. Default DISCOM Variable Tariff (HTP-I Category > 2500 kVA)
    discom_base_energy_charge: float = 4.45
    discom_fpppa_charge: float = 2.85
    # Time-of-Use (ToU) / Time-of-Day (ToD) Adjustments
    # Peak windows: 07:00-11:00 and 18:00-22:00 (+0.85 Rs/kWh)
    # Solar daytime window: 11:00-17:00 (-0.45 Rs/kWh)
    tou_peak_surcharge: float = 0.85
    tou_solar_rebate: float = -0.45

    # 2. Technical Transmission & Wheeling Losses (Fractional)
    ists_loss_pct: float = 0.0320             # 3.20% Central / Inter-State CTU loss
    stu_loss_pct: float = 0.0335              # 3.35% GETCO Intra-State STU loss
    dist_wheeling_loss_66kv: float = 0.0000   # 0.00% for 66kV+ EHV direct GETCO connection
    dist_wheeling_loss_11_33kv: float = 0.0750 # 7.50% for 11kV/33kV DISCOM network

    # 3. Open Access Per-Unit Statutory Charges & Surcharges (Rs./kWh delivered)
    stu_transmission_charge: float = 0.3909   # GETCO STOA rate (39.09 paise/kWh)
    wheeling_charge_66kv: float = 0.0000      # Exempt at 66kV EHV
    wheeling_charge_11_33kv: float = 0.6000   # Rs. 0.60/kWh for 11/33kV HT network
    cross_subsidy_surcharge: float = 1.7900   # GERC HTP-I CSS (Rs. 1.79/kWh)
    additional_surcharge: float = 1.3600      # GERC Additional Surcharge (Rs. 1.36/kWh)
    sldc_iex_trader_fees: float = 0.0900      # IEX (0.02) + Trader (0.04) + SLDC/NLDC (0.03)

    # 4. Demand Charges, DSM Risk, Market Microstructure & CVaR Risk Parameters (Tier 3)
    # Approximate HTP-I marginal demand charge slab; verify against the latest GERC tariff order.
    demand_charge_rs_per_kva_month: float = 475.0
    billing_demand_ratchet: float = 0.85      # 85% minimum Contract Demand billing ratchet
    dsm_risk_rs_per_kwh: float = 0.08         # Deviation Settlement Mechanism penalty proxy
    iex_lot_mw: float = 0.1                   # Minimum IEX collective bid granularity (MW)
    oa_min_mw: float = 1.0                    # Minimum Open Access scheduling quantum (MW)
    risk_aversion_lambda: float = 0.5         # CVaR risk-aversion weight in DAM/RTM holdback
    cvar_beta: float = 0.90                   # CVaR tail confidence level
    rtm_transaction_risk_rs_kwh: float = 0.10 # Intraday RTM liquidity/slippage risk premium
    holdback_max_frac: float = 0.5            # Maximum fraction of load held back for RTM
    rtm_scenario_vol_mult: float = 1.25       # RTM volatility multiplier relative to DA spread
    spike_threshold_rs_kwh: float = 8.0       # Scarcity spike threshold (Rs./kWh)
    tariff_version: str = "GERC_HTP_I_FY2025_26"  # Auditable GERC regulatory order identifier

    def to_dict(self) -> Dict[str, Any]:
        """Serializes all GERC tariff and risk parameters into a dictionary for audit logging."""
        return asdict(self)

    def tariff_hash(self) -> str:
        """Computes a deterministic 12-char SHA-256 fingerprint of the regulatory tariff parameters."""
        canonical = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

    def get_discom_variable_tariff(self, hour_float: float) -> float:
        """Returns the effective variable DISCOM energy rate (Rs./kWh) for an hour [0, 24)."""
        base = self.discom_base_energy_charge + self.discom_fpppa_charge
        if (7.0 <= hour_float < 11.0) or (18.0 <= hour_float < 22.0):
            return round(base + self.tou_peak_surcharge, 4)
        elif 11.0 <= hour_float < 17.0:
            return round(base + self.tou_solar_rebate, 4)
        return round(base, 4)

    def get_loss_and_adder(self, mode: OAMode | str) -> tuple[float, float]:
        """
        Returns (net_delivery_factor, fixed_per_kwh_adder) for the specified OA mode.
        net_delivery_factor = (1 - L_ISTS) * (1 - L_STU) * (1 - L_Wheel)
        """
        mode_val = mode.value if isinstance(mode, OAMode) else str(mode)

        if mode_val == OAMode.EHV_66KV_STANDARD.value:
            loss_factor = (1.0 - self.ists_loss_pct) * (1.0 - self.stu_loss_pct)
            fixed_adder = (
                self.stu_transmission_charge
                + self.cross_subsidy_surcharge
                + self.additional_surcharge
                + self.sldc_iex_trader_fees
            )
        elif mode_val == OAMode.HT_11_33KV_STANDARD.value:
            loss_factor = (
                (1.0 - self.ists_loss_pct)
                * (1.0 - self.stu_loss_pct)
                * (1.0 - self.dist_wheeling_loss_11_33kv)
            )
            fixed_adder = (
                self.stu_transmission_charge
                + self.wheeling_charge_11_33kv
                + self.cross_subsidy_surcharge
                + self.additional_surcharge
                + self.sldc_iex_trader_fees
            )
        elif mode_val == OAMode.HT_11_33KV_GREEN_CAPTIVE.value:
            loss_factor = (
                (1.0 - self.ists_loss_pct)
                * (1.0 - self.stu_loss_pct)
                * (1.0 - self.dist_wheeling_loss_11_33kv)
            )
            fixed_adder = (
                self.stu_transmission_charge
                + (self.wheeling_charge_11_33kv * 0.5)
                + self.sldc_iex_trader_fees
            )
        else:
            raise ValueError(f"Unsupported OA mode: {mode_val}")

        return loss_factor, fixed_adder

    def get_oa_landed_cost(self, mcp_rs_kwh: float, mode: OAMode | str = OAMode.EHV_66KV_STANDARD) -> float:
        """
        Computes total landed cost at consumer periphery (Rs./kWh) for an IEX Market Clearing Price.
        """
        loss_factor, fixed_adder = self.get_loss_and_adder(mode)
        return (mcp_rs_kwh / loss_factor) + fixed_adder

    def get_breakeven_mcp(self, discom_rate: float, mode: OAMode | str = OAMode.EHV_66KV_STANDARD) -> float:
        """
        Computes the exact maximum IEX Market Clearing Price (Rs./kWh) where OA Landed Cost == DISCOM Rate.
        """
        loss_factor, fixed_adder = self.get_loss_and_adder(mode)
        return max(0.0, (discom_rate - fixed_adder) * loss_factor)

    def get_cost_stack_breakdown(self, mode: OAMode | str = OAMode.EHV_66KV_STANDARD) -> Dict[str, Any]:
        """Returns a dictionary summarizing the regulatory parameters for reporting."""
        loss_factor, fixed_adder = self.get_loss_and_adder(mode)
        return {
            "tariff_version": self.tariff_version,
            "tariff_hash": self.tariff_hash(),
            "mode": mode.value if isinstance(mode, OAMode) else str(mode),
            "net_delivery_factor": round(loss_factor, 4),
            "effective_loss_pct": round((1.0 - loss_factor) * 100.0, 2),
            "fixed_oa_adder_rs_kwh": round(fixed_adder, 4),
            "breakeven_mcp_peak_rs_kwh": round(self.get_breakeven_mcp(self.get_discom_variable_tariff(8.0), mode), 2),
            "breakeven_mcp_normal_rs_kwh": round(self.get_breakeven_mcp(self.get_discom_variable_tariff(1.0), mode), 2),
            "breakeven_mcp_solar_rs_kwh": round(self.get_breakeven_mcp(self.get_discom_variable_tariff(13.0), mode), 2),
        }


# Pinned Official / Benchmark GERC Tariff Order Fixtures across Fiscal Years
GERC_TARIFF_ORDERS: Dict[str, GERCConfig] = {
    "FY2024-25": GERCConfig(
        tariff_version="GERC_HTP_I_FY2024_25",
        discom_base_energy_charge=4.45,
        discom_fpppa_charge=2.80,
        tou_peak_surcharge=0.85,
        tou_solar_rebate=-0.45,
        ists_loss_pct=0.0325,
        stu_loss_pct=0.0340,
        dist_wheeling_loss_11_33kv=0.0760,
        stu_transmission_charge=0.3850,
        wheeling_charge_11_33kv=0.5800,
        cross_subsidy_surcharge=1.7500,
        additional_surcharge=1.3200,
        demand_charge_rs_per_kva_month=460.0,
    ),
    "FY2025-26": GERCConfig(
        tariff_version="GERC_HTP_I_FY2025_26",
    ),
    "FY2026-27": GERCConfig(
        tariff_version="GERC_HTP_I_FY2026_27",
        discom_base_energy_charge=4.50,
        discom_fpppa_charge=2.90,
        tou_peak_surcharge=0.90,
        tou_solar_rebate=-0.50,
        ists_loss_pct=0.0315,
        stu_loss_pct=0.0330,
        dist_wheeling_loss_11_33kv=0.0735,
        stu_transmission_charge=0.4050,
        wheeling_charge_11_33kv=0.6200,
        cross_subsidy_surcharge=1.8200,
        additional_surcharge=1.3800,
        demand_charge_rs_per_kva_month=490.0,
    ),
}


def get_gerc_tariff_order(fiscal_year: str = "FY2025-26") -> GERCConfig:
    """Retrieves a pinned GERC tariff order configuration by fiscal year key (e.g. 'FY2025-26')."""
    if fiscal_year not in GERC_TARIFF_ORDERS:
        raise KeyError(
            f"Unknown GERC fiscal year '{fiscal_year}'. Available: {sorted(GERC_TARIFF_ORDERS.keys())}"
        )
    return GERC_TARIFF_ORDERS[fiscal_year]
