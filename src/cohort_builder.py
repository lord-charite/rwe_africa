"""
Cohort builder.

Identifies drug-exposed patients from the longitudinal cohort and builds matched
control cohorts (same indication, different drug). Uses simple propensity-score-like
matching on key confounders.

In a real Africa deployment this layer would also harmonize:
  - WHO Essential Medicines List codes (we use simple codes here)
  - DHIS2 data element IDs
  - PEPFAR MER indicator definitions
  - Local facility-specific drug names (often misspelled in free-text)
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from dataclasses import dataclass


@dataclass
class Cohort:
    exposed: pd.DataFrame      # patients exposed to target drug
    control: pd.DataFrame      # matched comparison cohort
    target_drug: str
    comparator_drugs: list[str]


def build_cohort(
    patients: pd.DataFrame,
    exposures: pd.DataFrame,
    target_drug: str,
    comparator_drugs: list[str] | None = None,
    match_vars: tuple[str, ...] = ("country", "sex", "age_band"),
) -> Cohort:
    """
    Build exposed cohort (on target_drug) and matched control cohort
    (on any comparator_drug, never on target_drug).
    """
    # Add age band for matching
    p = patients.copy()
    p["age_band"] = pd.cut(
        p["age_at_enroll"], bins=[0, 25, 35, 45, 55, 100],
        labels=["<25", "25-34", "35-44", "45-54", "55+"],
    )

    # Patients ever exposed to target_drug
    exposed_ids = set(exposures.loc[exposures.drug_code == target_drug, "patient_id"])
    exposed = p[p.patient_id.isin(exposed_ids)].copy()
    exposed["exposure_group"] = "exposed"

    # Comparator pool: ever-exposed to any comparator, never to target
    if comparator_drugs is None:
        comparator_drugs = [d for d in exposures.drug_code.unique() if d != target_drug]
    comp_ids = set(
        exposures.loc[exposures.drug_code.isin(comparator_drugs), "patient_id"]
    ) - exposed_ids
    comp_pool = p[p.patient_id.isin(comp_ids)].copy()
    comp_pool["exposure_group"] = "control"

    # Simple frequency matching: for each stratum in exposed, sample up to 2x from comp_pool
    matched_controls = []
    for stratum_vals, ex_grp in exposed.groupby(list(match_vars), observed=True):
        target_n = min(len(ex_grp) * 2, 100_000)
        mask = np.ones(len(comp_pool), dtype=bool)
        for var, val in zip(match_vars, stratum_vals):
            mask &= (comp_pool[var] == val)
        candidates = comp_pool[mask]
        if len(candidates) == 0:
            continue
        sample = candidates.sample(
            n=min(target_n, len(candidates)),
            random_state=42,
        )
        matched_controls.append(sample)

    if matched_controls:
        control = pd.concat(matched_controls, ignore_index=True)
    else:
        control = comp_pool.iloc[0:0].copy()

    return Cohort(
        exposed=exposed,
        control=control,
        target_drug=target_drug,
        comparator_drugs=comparator_drugs,
    )


def attach_outcome(
    cohort: Cohort,
    adverse_events: pd.DataFrame,
    ae_code: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach a binary outcome (had AE during follow-up) to exposed/control cohorts."""
    ae_pts = set(adverse_events.loc[adverse_events.ae_code == ae_code, "patient_id"])
    exp = cohort.exposed.copy()
    ctl = cohort.control.copy()
    exp["had_event"] = exp.patient_id.isin(ae_pts).astype(int)
    ctl["had_event"] = ctl.patient_id.isin(ae_pts).astype(int)
    return exp, ctl


def summarize(cohort: Cohort) -> pd.DataFrame:
    rows = []
    for name, df in (("exposed", cohort.exposed), ("control", cohort.control)):
        rows.append({
            "group": name,
            "n": len(df),
            "pct_female": round(100 * (df.sex == "F").mean(), 1),
            "mean_age": round(df.age_at_enroll.mean(), 1),
            "pct_tb": round(100 * df.tb_coinfection.mean(), 1),
            "n_countries": df.country.nunique(),
        })
    return pd.DataFrame(rows)
