"""
Time-to-event analysis.

Kaplan-Meier survival curves and log-rank test, implemented from scratch
(no lifelines dependency for the MVP - keeps the install footprint small).

Adds temporal pattern detection to raw signal flagging: WHEN does the AE
cluster relative to treatment initiation? This is what makes RWD-based
surveillance genuinely better than FAERS, whose temporal resolution is
basically useless (you get a report date, not an exposure-onset interval).
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from scipy import stats
from dataclasses import dataclass


@dataclass
class SurvivalCurve:
    time: np.ndarray         # time points (days)
    survival: np.ndarray     # KM survival probability
    n_at_risk: np.ndarray    # patients at risk at each time
    n_events: np.ndarray     # events at each time


def kaplan_meier(durations: np.ndarray, events: np.ndarray) -> SurvivalCurve:
    """
    Kaplan-Meier estimator.
      durations: time to event or censoring (days)
      events: 1 if event observed, 0 if censored
    """
    df = pd.DataFrame({"t": durations, "e": events}).sort_values("t")
    unique_times = np.array(sorted(df.t.unique()))
    n = len(df)
    survival = []
    n_at_risk_list = []
    n_events_list = []
    s = 1.0
    remaining = n
    for t in unique_times:
        at_t = df[df.t == t]
        d = at_t.e.sum()              # events at t
        c = len(at_t) - d              # censored at t
        if remaining > 0:
            s *= (1 - d / remaining)
        n_at_risk_list.append(remaining)
        n_events_list.append(d)
        survival.append(s)
        remaining -= (d + c)
    return SurvivalCurve(
        time=unique_times,
        survival=np.array(survival),
        n_at_risk=np.array(n_at_risk_list),
        n_events=np.array(n_events_list),
    )


def log_rank_test(
    durations_a: np.ndarray, events_a: np.ndarray,
    durations_b: np.ndarray, events_b: np.ndarray,
) -> tuple[float, float]:
    """Two-sample log-rank test. Returns (chi-squared statistic, p-value)."""
    df_a = pd.DataFrame({"t": durations_a, "e": events_a, "g": "A"})
    df_b = pd.DataFrame({"t": durations_b, "e": events_b, "g": "B"})
    df = pd.concat([df_a, df_b], ignore_index=True).sort_values("t")
    unique_times = sorted(df[df.e == 1].t.unique())

    o_minus_e = 0.0
    var_sum = 0.0
    for t in unique_times:
        at_risk = df[df.t >= t]
        n_total = len(at_risk)
        n_a = (at_risk.g == "A").sum()
        n_b = n_total - n_a
        d_total = ((df.t == t) & (df.e == 1)).sum()
        d_a = ((df.t == t) & (df.e == 1) & (df.g == "A")).sum()
        if n_total <= 1 or d_total == 0:
            continue
        exp_a = d_total * n_a / n_total
        var = (d_total * n_a * n_b * (n_total - d_total)) / (n_total ** 2 * (n_total - 1))
        o_minus_e += (d_a - exp_a)
        var_sum += var

    if var_sum == 0:
        return 0.0, 1.0
    chi2 = (o_minus_e ** 2) / var_sum
    p = 1 - stats.chi2.cdf(chi2, df=1)
    return float(chi2), float(p)


def time_to_event_for_drug(
    patients: pd.DataFrame,
    exposures: pd.DataFrame,
    adverse_events: pd.DataFrame,
    drug: str,
    ae_code: str,
) -> pd.DataFrame:
    """
    For each exposed patient, compute days from first exposure to AE
    (or to end of follow-up if no event).
    """
    first_exposure = (
        exposures[exposures.drug_code == drug]
        .groupby("patient_id").start_date.min().rename("first_exposure")
    )
    last_exposure = (
        exposures[exposures.drug_code == drug]
        .groupby("patient_id").end_date.max().rename("last_exposure")
    )
    first_event = (
        adverse_events[adverse_events.ae_code == ae_code]
        .groupby("patient_id").event_date.min().rename("first_event")
    )

    df = pd.concat([first_exposure, last_exposure, first_event], axis=1).dropna(subset=["first_exposure"])
    df["first_exposure"] = pd.to_datetime(df.first_exposure)
    df["last_exposure"] = pd.to_datetime(df.last_exposure)
    df["first_event"] = pd.to_datetime(df.first_event)

    # event observed if first_event between first_exposure and last_exposure + 60d washout
    df["event_observed"] = (
        df.first_event.notna()
        & (df.first_event >= df.first_exposure)
        & (df.first_event <= df.last_exposure + pd.Timedelta(days=60))
    ).astype(int)

    df["t_days"] = np.where(
        df.event_observed == 1,
        (df.first_event - df.first_exposure).dt.days,
        (df.last_exposure - df.first_exposure).dt.days,
    )
    df = df[df.t_days >= 0]
    return df[["t_days", "event_observed"]]


def temporal_summary(survival: SurvivalCurve) -> dict:
    """Extract a human-readable summary of the temporal pattern."""
    if len(survival.time) == 0:
        return {}
    # Median time to event (S(t) = 0.5) — may not exist if event is rare
    median = None
    if survival.survival.min() <= 0.5:
        idx = np.argmax(survival.survival <= 0.5)
        median = int(survival.time[idx])
    # Risk by milestone
    def risk_at(d: int) -> float:
        if d < survival.time[0]:
            return 0.0
        idx = max(0, np.searchsorted(survival.time, d, side="right") - 1)
        return float(round(1.0 - survival.survival[idx], 4))
    return {
        "median_time_to_event_days": median,
        "risk_at_30d":  risk_at(30),
        "risk_at_90d":  risk_at(90),
        "risk_at_180d": risk_at(180),
        "risk_at_365d": risk_at(365),
        "total_events": int(survival.n_events.sum()),
    }
