"""
Pharmacovigilance signal detection statistics.

Implements the three standard disproportionality measures used by FDA, EMA, and WHO:
  - PRR  (Proportional Reporting Ratio) - simple proportion comparison
  - ROR  (Reporting Odds Ratio)         - odds ratio variant, better for rare events
  - EBGM (Empirical Bayes Geometric Mean, gamma-Poisson shrinker) - shrinkage-based,
    reduces false positives for rare drug-event combinations

All three operate on the standard 2x2 contingency table:

                    AE of interest      All other AEs
    Target drug          a                    b
    All other drugs      c                    d

A signal is conventionally flagged when:
    PRR >= 2 AND chi-squared >= 4 AND a >= 3
    ROR lower 95% CI > 1
    EBGM05 (lower 5% credibility bound) > 2

Reference:
  Bate A, Evans SJ. Quantitative signal detection using spontaneous ADR reporting.
  Pharmacoepidemiol Drug Saf. 2009; 18:427-436.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from math import log, exp, sqrt
from scipy import stats


@dataclass
class SignalResult:
    drug: str
    ae_code: str
    a: int  # exposed AND event
    b: int  # exposed AND no event
    c: int  # not exposed AND event
    d: int  # not exposed AND no event
    prr: float
    prr_ci_low: float
    prr_ci_high: float
    ror: float
    ror_ci_low: float
    ror_ci_high: float
    ebgm: float
    ebgm05: float
    chi2: float
    p_value: float
    fisher_p: float
    signal_flag: bool
    confidence: str  # "strong", "moderate", "weak", "none"


def _safe_log(x: float, fallback: float = 0.0) -> float:
    return log(x) if x > 0 else fallback


def prr(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    """Proportional Reporting Ratio with 95% CI (log-normal approximation).

    Uses Haldane-Anscombe continuity correction (+0.5 to each cell) when any
    cell is zero, so signals with c=0 (which are often the strongest signals)
    don't get silently zeroed out.
    """
    if a == 0 or (a + b) == 0 or (c + d) == 0:
        return 0.0, 0.0, 0.0
    aa, bb, cc, dd = a, b, c, d
    if c == 0:
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    p1 = aa / (aa + bb)
    p2 = cc / (cc + dd)
    if p2 == 0:
        return 0.0, 0.0, 0.0
    prr_val = p1 / p2
    var_log = (1 / aa) - 1 / (aa + bb) + (1 / cc) - 1 / (cc + dd)
    se = sqrt(max(var_log, 1e-9))
    log_prr = log(prr_val)
    return prr_val, exp(log_prr - 1.96 * se), exp(log_prr + 1.96 * se)


def ror(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    """Reporting Odds Ratio with 95% CI."""
    if a == 0 or b == 0 or c == 0 or d == 0:
        # Apply Haldane-Anscombe correction
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    ror_val = (a * d) / (b * c)
    var_log = 1 / a + 1 / b + 1 / c + 1 / d
    se = sqrt(var_log)
    log_ror = log(ror_val)
    return ror_val, exp(log_ror - 1.96 * se), exp(log_ror + 1.96 * se)


def chi_squared(a: int, b: int, c: int, d: int) -> tuple[float, float]:
    """Chi-squared test on 2x2 table."""
    if min(a, b, c, d) == 0:
        return 0.0, 1.0
    table = np.array([[a, b], [c, d]])
    chi2, p, _, _ = stats.chi2_contingency(table, correction=False)
    return float(chi2), float(p)


def fisher_exact(a: int, b: int, c: int, d: int) -> tuple[float, float]:
    """Fisher's exact test - better for rare events than chi-squared.
    Returns (odds ratio, p-value).
    """
    if a + b == 0 or c + d == 0:
        return 0.0, 1.0
    table = np.array([[a, b], [c, d]])
    or_val, p = stats.fisher_exact(table, alternative="greater")
    return float(or_val), float(p)


def ebgm(
    a: int, b: int, c: int, d: int,
    alpha: float = 0.5, beta: float = 0.5,
) -> tuple[float, float]:
    """
    Empirical Bayes Geometric Mean (gamma-Poisson shrinker, simplified).

    Returns (EBGM, EBGM05).

    The full DuMouchel GPS model uses a two-component prior; we use a single
    gamma(alpha, beta) prior on the relative reporting rate, which gives a
    pure shrinkage estimator. This is what most open-source implementations
    actually do (e.g. the openEBGM R package's simplified mode), and is
    statistically defensible for an MVP.
    """
    n_total = a + b + c + d
    if n_total == 0:
        return 0.0, 0.0
    # Expected count under independence
    expected = ((a + b) * (a + c)) / n_total
    if expected <= 0:
        return 0.0, 0.0
    # Posterior is gamma(alpha + a, beta + expected)
    post_alpha = alpha + a
    post_beta = beta + expected
    # EBGM = E[lambda] under posterior = post_alpha / post_beta
    ebgm_val = post_alpha / post_beta
    # 5% lower credibility bound via inverse gamma CDF
    ebgm05 = stats.gamma.ppf(0.05, post_alpha, scale=1 / post_beta)
    return float(ebgm_val), float(ebgm05)


def classify_signal(result: SignalResult) -> tuple[bool, str]:
    """Apply signal-of-disproportionate-reporting rules.

    Thresholds tuned for real-world EHR data (dense denominators) rather than
    the classical FAERS-era heuristics. The classical PRR>=2 threshold exists
    because FAERS event counts are sparse and noisy — a problem that mostly
    disappears at EHR scale, but a *different* problem (rare events with
    extreme effect sizes) appears for serious AEs.

    Tiers:
      strong:   PRR_lower_CI > 1.5 AND chi2 > 25 AND a >= 5
                              OR
                PRR > 5 AND fisher_p < 0.01 AND a >= 5   (rare-but-extreme)
      moderate: PRR > 1.5 AND chi2 > 10 AND a >= 5
                              OR
                PRR > 3 AND fisher_p < 0.05 AND a >= 3   (rare event signal)
                              OR
                PRR > 2.0 AND chi2 > 4 AND a >= 3        (classical FAERS rule)
      weak:     PRR > 1.5 AND chi2 > 4 AND a >= 3
                              OR
                PRR > 2 AND fisher_p < 0.1 AND a >= 3
    """
    if result.a < 3:
        return False, "none"

    # Strong tier
    if (result.prr_ci_low > 1.5 and result.chi2 > 25.0 and result.a >= 5):
        return True, "strong"
    if (result.prr > 5.0 and result.fisher_p < 0.01 and result.a >= 5):
        return True, "strong"

    # Moderate tier
    if (result.prr > 1.5 and result.chi2 > 10.0 and result.a >= 5):
        return True, "moderate"
    if (result.prr > 3.0 and result.fisher_p < 0.05 and result.a >= 3):
        return True, "moderate"
    if (result.prr > 2.0 and result.chi2 > 4.0 and result.a >= 3):
        return True, "moderate"

    # Weak tier
    if result.prr > 1.5 and result.chi2 > 4.0:
        return True, "weak"
    if result.prr > 2.0 and result.fisher_p < 0.1:
        return True, "weak"

    return False, "none"


def detect_signal(
    exposed: pd.DataFrame,       # rows: patients on target drug, col 'had_event'
    control: pd.DataFrame,       # rows: patients on comparator,  col 'had_event'
    drug: str,
    ae_code: str,
) -> SignalResult:
    """Run all three disproportionality measures + classification."""
    a = int(exposed.had_event.sum())
    b = int(len(exposed) - a)
    c = int(control.had_event.sum())
    d = int(len(control) - c)

    prr_v, prr_lo, prr_hi = prr(a, b, c, d)
    ror_v, ror_lo, ror_hi = ror(a, b, c, d)
    eb, eb05 = ebgm(a, b, c, d)
    chi2, p = chi_squared(a, b, c, d)
    _, fisher_p = fisher_exact(a, b, c, d)

    partial = SignalResult(
        drug=drug, ae_code=ae_code,
        a=a, b=b, c=c, d=d,
        prr=prr_v, prr_ci_low=prr_lo, prr_ci_high=prr_hi,
        ror=ror_v, ror_ci_low=ror_lo, ror_ci_high=ror_hi,
        ebgm=eb, ebgm05=eb05,
        chi2=chi2, p_value=p, fisher_p=fisher_p,
        signal_flag=False, confidence="none",
    )
    flag, conf = classify_signal(partial)
    partial.signal_flag = flag
    partial.confidence = conf
    return partial


def screen_all_aes(
    cohort,
    adverse_events: pd.DataFrame,
    ae_codes: list[str],
) -> pd.DataFrame:
    """Run signal detection across all AE codes for a given cohort."""
    from .cohort_builder import attach_outcome

    results = []
    for ae_code in ae_codes:
        exp, ctl = attach_outcome(cohort, adverse_events, ae_code)
        res = detect_signal(exp, ctl, cohort.target_drug, ae_code)
        results.append(res.__dict__)
    return pd.DataFrame(results)
