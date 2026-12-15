"""
Indian National & Gujarat GIDC Industrial Holiday Calendar Engineering.
----------------------------------------------------------------------
Uses the `holidays` library (`IN`, subdivision `GJ`) combined with curated Gujarat
commercial/industrial festival closures (Uttarayan, Navratri, Diwali 5-day GIDC
shut-down cluster) to generate strictly causal, calendar-deterministic features:
  - `Is_National_Holiday`
  - `Is_Gujarat_Holiday`
  - `Is_Any_Holiday`
  - `Is_Pre_Holiday` (evening commercial ramp-down before holiday)
  - `Is_Post_Holiday` (industrial furnace/mill restart day after holiday)
  - `Is_Bridge_Day` (Monday before a Tuesday holiday or Friday after a Thursday holiday)
  - `Is_Diwali_Industrial_Shutdown` (multi-day Gujarat textile/ceramic shutdown cluster)
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, List, Set, Tuple
import pandas as pd

try:
    import holidays as pyholidays
except ImportError:  # pragma: no cover - fallback when optional package absent
    pyholidays = None


class IndianHolidayCalendar:
    """
    Calendar feature generator capturing Indian national holidays, Gujarat state
    festivals, bridge days, and GIDC industrial shutdown windows.
    """

    CALENDAR_FEATURES: List[str] = [
        "Is_National_Holiday",
        "Is_Gujarat_Holiday",
        "Is_Any_Holiday",
        "Is_Pre_Holiday",
        "Is_Post_Holiday",
        "Is_Bridge_Day",
        "Is_Diwali_Industrial_Shutdown",
    ]

    # Fixed annual Indian national & Gujarat industrial dates (month, day)
    FIXED_NATIONAL_DATES: Set[Tuple[int, int]] = {
        (1, 26),   # Republic Day
        (8, 15),   # Independence Day
        (10, 2),   # Gandhi Jayanti
        (12, 25),  # Christmas
    }

    FIXED_GUJARAT_DATES: Set[Tuple[int, int]] = {
        (1, 14),   # Uttarayan (Makar Sankranti)
        (1, 15),   # Vasi Uttarayan
        (5, 1),    # Gujarat Foundation Day / Labour Day
        (10, 31),  # Sardar Vallabhbhai Patel Jayanti
    }

    # Lunar / solar movable Diwali peak dates (Dhanteras -> Bhai Dooj core dates)
    DIWALI_DATES: Dict[int, date] = {
        2022: date(2022, 10, 24),
        2023: date(2023, 11, 12),
        2024: date(2024, 10, 31),
        2025: date(2025, 10, 20),
        2026: date(2026, 11, 8),
        2027: date(2027, 10, 29),
    }

    # Additional movable national/Gujarat holidays when `holidays` package is unavailable
    MOVABLE_GUJARAT_FALLBACK: Set[date] = {
        date(2023, 3, 8), date(2023, 3, 30), date(2023, 9, 7), date(2023, 10, 24),
        date(2023, 11, 12), date(2023, 11, 13), date(2023, 11, 15),
        date(2024, 3, 25), date(2024, 8, 26), date(2024, 10, 12),
        date(2024, 10, 31), date(2024, 11, 1), date(2024, 11, 2),
        date(2025, 2, 26), date(2025, 3, 14), date(2025, 8, 16), date(2025, 10, 2),
        date(2025, 10, 20), date(2025, 10, 21), date(2025, 10, 22),
    }

    def __init__(self, years: List[int] | None = None):
        target_years = years or [2022, 2023, 2024, 2025, 2026, 2027]
        self._national: Set[date] = set()
        self._gujarat: Set[date] = set()
        self._diwali_window: Set[date] = set()

        if pyholidays is not None:
            in_nat = pyholidays.country_holidays("IN", years=target_years)
            in_gj = pyholidays.country_holidays("IN", subdiv="GJ", years=target_years)
            self._national.update(in_nat.keys())
            self._gujarat.update(in_gj.keys())
        else:
            self._gujarat.update(self.MOVABLE_GUJARAT_FALLBACK)

        for yr in target_years:
            for m, d in self.FIXED_NATIONAL_DATES:
                self._national.add(date(yr, m, d))
            for m, d in self.FIXED_GUJARAT_DATES:
                self._gujarat.add(date(yr, m, d))
            if yr in self.DIWALI_DATES:
                diwali_day = self.DIWALI_DATES[yr]
                # GIDC industrial cluster slowdown spans Diwali - 1d through Diwali + 4d
                for offset in range(-1, 5):
                    self._diwali_window.add(diwali_day + timedelta(days=offset))
                self._gujarat.add(diwali_day)
                self._gujarat.add(diwali_day + timedelta(days=1))
                self._gujarat.add(diwali_day + timedelta(days=2))

        self._all_holidays: Set[date] = self._national | self._gujarat

    def enrich_iex_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds purely calendar-deterministic holiday, bridge-day, and GIDC industrial
        shutdown indicator columns without touching any market target rows.
        """
        out = df.copy()
        dates = pd.to_datetime(out["Date"]).dt.date

        is_nat = dates.isin(self._national).astype(int)
        is_gj = dates.isin(self._gujarat).astype(int)
        is_any = ((is_nat == 1) | (is_gj == 1)).astype(int)

        next_dates = (pd.to_datetime(out["Date"]) + pd.Timedelta(days=1)).dt.date
        prev_dates = (pd.to_datetime(out["Date"]) - pd.Timedelta(days=1)).dt.date

        is_pre = next_dates.isin(self._all_holidays).astype(int)
        is_post = prev_dates.isin(self._all_holidays).astype(int)

        dow = pd.to_datetime(out["Date"]).dt.day_of_week
        # Bridge day: Monday before a Tuesday holiday OR Friday after a Thursday holiday
        is_bridge = (
            ((dow == 0) & next_dates.isin(self._all_holidays))
            | ((dow == 4) & prev_dates.isin(self._all_holidays))
        ).astype(int)

        is_diwali_shutdown = dates.isin(self._diwali_window).astype(int)

        out["Is_National_Holiday"] = is_nat
        out["Is_Gujarat_Holiday"] = is_gj
        out["Is_Any_Holiday"] = is_any
        out["Is_Pre_Holiday"] = is_pre
        out["Is_Post_Holiday"] = is_post
        out["Is_Bridge_Day"] = is_bridge
        out["Is_Diwali_Industrial_Shutdown"] = is_diwali_shutdown
        return out
