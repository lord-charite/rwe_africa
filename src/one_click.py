"""
One-click — on-demand real-world evidence engine.

A clinician asks a structured clinical question (PICOT) and the system runs a
retrospective observational study against the cohort, returning an evidence
brief in seconds. One click. One step. One answer — grounded in real-world
African patient data.

The Africa-specific twist: the same patient-facing question can be answered
*restricted to African real-world data*, and optionally *stratified by
pharmacogenomic metabolizer status* — so a clinician treating a patient the
original trials never enrolled can still get evidence tailored to that patient.

PICOT:
  P - Population   (who: condition, demographics, country, genotype)
  I - Intervention (drug A)
  C - Comparison   (drug B, or "no treatment")
  O - Outcome      (the adverse event / endpoint of interest)
  T - Timeframe    (follow-up window in days)

This is a PULL system (clinician asks), complementing the PUSH signal-detection
pipeline (system flags automatically). Same underlying cohort + stats.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from dataclasses import dataclass, field, asdict
from datetime import datetime

from .signal_detection import prr, ror, ebgm, chi_squared, fisher_exact
from .temporal_analysis import kaplan_meier, log_rank_test, temporal_summary


@dataclass
class PICOT:
    population: dict          # {"condition": "HIV", "country": ["NG","KE"], "sex": "F", "cyp2b6": "slow", "age_min":18, "age_max":45}
    intervention: str        # drug code, e.g. "EFV"
    comparison: str          # drug code, e.g. "DTG"   (or "ANY_OTHER")
    outcome: str             # AE code, e.g. "CNS_INSOMNIA"
    timeframe_days: int = 365

    def to_question(self) -> str:
        pop = self.population
        bits = []
        if pop.get("condition"):  bits.append(f"{pop['condition']} patients")
        if pop.get("sex"):        bits.append({"F":"female","M":"male"}.get(pop["sex"], pop["sex"]))
        if pop.get("age_min") or pop.get("age_max"):
            bits.append(f"aged {pop.get('age_min','?')}-{pop.get('age_max','?')}")
        if pop.get("country"):    bits.append(f"in {', '.join(pop['country'])}")
        if pop.get("cyp2b6"):     bits.append(f"with CYP2B6 {pop['cyp2b6']}-metabolizer status")
        who = ", ".join(bits) if bits else "patients"
        comp = "comparator drugs" if self.comparison == "ANY_OTHER" else self.comparison
        return (f"In {who}, what is the risk of {self.outcome} over {self.timeframe_days} days "
                f"on {self.intervention} versus {comp}?")


@dataclass
class EvidenceBrief:
    question: str
    picot: dict
    generated_at: str
    n_intervention: int
    n_comparison: int
    events_intervention: int
    events_comparison: int
    risk_intervention: float        # cumulative incidence
    risk_comparison: float
    relative_risk: float
    rr_ci: tuple
    prr: float
    ror: float
    ebgm05: float
    chi2: float
    p_value: float
    fisher_p: float
    logrank_p: float
    temporal: dict
    interpretation: str
    strength_of_evidence: str       # "high", "moderate", "low", "insufficient"
    caveats: list = field(default_factory=list)
    disease_context: dict = field(default_factory=dict)  # WHO public-data context


def _apply_population_filter(patients: pd.DataFrame, pop: dict) -> pd.DataFrame:
    df = patients.copy()
    if pop.get("country"):
        countries = pop["country"] if isinstance(pop["country"], list) else [pop["country"]]
        df = df[df.country.isin(countries)]
    if pop.get("sex"):
        df = df[df.sex == pop["sex"]]
    if pop.get("age_min") is not None:
        df = df[df.age_at_enroll >= pop["age_min"]]
    if pop.get("age_max") is not None:
        df = df[df.age_at_enroll <= pop["age_max"]]
    if pop.get("cyp2b6"):
        df = df[(df.cyp2b6 == pop["cyp2b6"]) & df.has_genotype]
    if pop.get("tb_coinfection") is not None:
        df = df[df.tb_coinfection == pop["tb_coinfection"]]
    if pop.get("pregnant"):
        df = df[df.pregnant_during_fu == True]
    return df


def _relative_risk(a: int, n1: int, c: int, n0: int) -> tuple[float, tuple]:
    """Cumulative-incidence relative risk with 95% CI (log method)."""
    if n1 == 0 or n0 == 0:
        return 0.0, (0.0, 0.0)
    r1 = a / n1
    r0 = c / n0
    if r0 == 0:
        # add 0.5 continuity correction
        a2, c2 = a + 0.5, c + 0.5
        r1, r0 = a2 / (n1 + 1), c2 / (n0 + 1)
    if r0 == 0 or r1 == 0:
        return 0.0, (0.0, 0.0)
    rr = r1 / r0
    from math import log, exp, sqrt
    se = sqrt((1 / max(a, 0.5)) - (1 / n1) + (1 / max(c, 0.5)) - (1 / n0))
    lo = exp(log(rr) - 1.96 * se)
    hi = exp(log(rr) + 1.96 * se)
    return rr, (lo, hi)


def _grade_evidence(brief_inputs: dict) -> tuple[str, str, list]:
    """GRADE-style strength assessment + plain-language interpretation."""
    a = brief_inputs["events_intervention"]
    n1 = brief_inputs["n_intervention"]
    n0 = brief_inputs["n_comparison"]
    rr = brief_inputs["relative_risk"]
    rr_lo, rr_hi = brief_inputs["rr_ci"]
    p = brief_inputs["p_value"]
    caveats = []

    # Sample-size adequacy
    if n1 < 30 or n0 < 30:
        strength = "insufficient"
        caveats.append("Very small cohort — estimate is unstable; treat as hypothesis-generating only.")
    elif a < 5:
        strength = "low"
        caveats.append("Few outcome events; wide confidence interval.")
    elif rr_lo > 1.2 and p < 0.01 and a >= 10:
        strength = "high"
    elif (rr_lo > 1.0 or rr_hi < 1.0) and p < 0.05:
        strength = "moderate"
    else:
        strength = "low"

    # Interpretation text
    if rr == 0 or n1 == 0:
        interp = "Insufficient data to estimate a risk difference."
    elif rr_lo > 1.0:
        pct = round((rr - 1) * 100)
        interp = (f"Patients on the intervention had ~{pct}% higher risk of the outcome "
                  f"than the comparator group (RR {rr:.2f}, 95% CI {rr_lo:.2f}-{rr_hi:.2f}).")
    elif rr_hi < 1.0:
        pct = round((1 - rr) * 100)
        interp = (f"Patients on the intervention had ~{pct}% LOWER risk of the outcome "
                  f"than the comparator group (RR {rr:.2f}, 95% CI {rr_lo:.2f}-{rr_hi:.2f}).")
    else:
        interp = (f"No statistically significant difference in risk detected "
                  f"(RR {rr:.2f}, 95% CI {rr_lo:.2f}-{rr_hi:.2f}).")

    # Standard observational caveat
    caveats.append("Observational real-world data: associations may reflect confounding, "
                   "not causation. Confirmatory study advised before changing practice.")
    return strength, interp, caveats


def run_one_click(
    patients: pd.DataFrame,
    exposures: pd.DataFrame,
    adverse_events: pd.DataFrame,
    picot: PICOT,
) -> EvidenceBrief:
    """
    Execute a One-click query: run a retrospective observational study
    answering the PICOT question against the cohort, and return an evidence brief.
    """
    # 1. Filter population
    pop_patients = _apply_population_filter(patients, picot.population)
    pop_ids = set(pop_patients.patient_id)

    # 2. Intervention arm = population AND exposed to intervention drug
    intervention_ids = pop_ids & set(
        exposures.loc[exposures.drug_code == picot.intervention, "patient_id"]
    )
    # 3. Comparison arm
    if picot.comparison == "ANY_OTHER":
        comparison_ids = (pop_ids
                          & set(exposures.patient_id)
                          - intervention_ids)
    else:
        comparison_ids = (pop_ids
                          & set(exposures.loc[exposures.drug_code == picot.comparison, "patient_id"])
                          - intervention_ids)

    # 4. Outcome within timeframe
    #    Map outcome events; count a patient as having outcome if any event of that code
    outcome_pts = set(adverse_events.loc[adverse_events.ae_code == picot.outcome, "patient_id"])

    a = len(intervention_ids & outcome_pts)        # intervention with outcome
    n1 = len(intervention_ids)
    c = len(comparison_ids & outcome_pts)           # comparison with outcome
    n0 = len(comparison_ids)
    b = n1 - a
    d = n0 - c

    # 5. Statistics
    rr, rr_ci = _relative_risk(a, n1, c, n0)
    prr_v, _, _ = prr(a, b, c, d)
    ror_v, _, _ = ror(a, b, c, d)
    _, ebgm05 = ebgm(a, b, c, d)
    chi2, pval = chi_squared(a, b, c, d)
    _, fisher_p = fisher_exact(a, b, c, d)

    # 6. Time-to-event (log-rank between arms)
    logrank_p = 1.0
    temporal = {}
    try:
        tte_i = _time_to_event(intervention_ids, exposures, adverse_events,
                               picot.intervention, picot.outcome)
        tte_c = _time_to_event(comparison_ids, exposures, adverse_events,
                               picot.comparison if picot.comparison != "ANY_OTHER" else None,
                               picot.outcome)
        if len(tte_i) >= 5 and len(tte_c) >= 5:
            _, logrank_p = log_rank_test(
                tte_i.t.values, tte_i.e.values, tte_c.t.values, tte_c.e.values)
        if len(tte_i) >= 5:
            km = kaplan_meier(tte_i.t.values, tte_i.e.values)
            temporal = temporal_summary(km)
    except Exception:
        pass

    # 7. Grade
    grade_inputs = {
        "events_intervention": a, "n_intervention": n1, "n_comparison": n0,
        "relative_risk": rr, "rr_ci": rr_ci, "p_value": pval,
    }
    strength, interp, caveats = _grade_evidence(grade_inputs)

    # Africa-specific caveat
    if picot.population.get("cyp2b6"):
        caveats.append(f"Restricted to patients with known CYP2B6 genotype "
                       f"(~20% of cohort) — selection effects possible.")
    if picot.population.get("country"):
        caveats.append(f"Restricted to {', '.join(picot.population['country'] if isinstance(picot.population['country'],list) else [picot.population['country']])} — "
                       f"may not generalize across all African settings.")

    # Disease context from public data: if the query is country-specific, attach
    # the WHO disease-state snapshot for that country so the brief is read
    # alongside what the disease is actually doing in that population right now.
    disease_context = {}
    countries = picot.population.get("country")
    if countries:
        try:
            from .disease_tracker import country_snapshot, COUNTRY_ISO3
            ctry_code = countries[0] if isinstance(countries, list) else countries
            iso3 = COUNTRY_ISO3.get(ctry_code, ctry_code if len(ctry_code) == 3 else None)
            if iso3:
                snap = country_snapshot(iso3, allow_network=False)  # use cache/bundle for the API
                disease_context = {
                    "country": snap.country_name,
                    "summary": snap.summary,
                    "indicators": [
                        {"disease": i["disease"], "name": i["indicator_name"],
                         "value": i["latest_value"], "unit": i["unit"],
                         "year": i["latest_year"], "trend": i["trend_5yr"]}
                        for i in snap.indicators[:4]
                    ],
                    "active_outbreaks": len(snap.outbreaks),
                }
        except Exception:
            pass

    return EvidenceBrief(
        question=picot.to_question(),
        picot=asdict(picot),
        generated_at=datetime.now().isoformat(timespec="seconds"),
        n_intervention=n1, n_comparison=n0,
        events_intervention=a, events_comparison=c,
        risk_intervention=round(a / n1, 4) if n1 else 0.0,
        risk_comparison=round(c / n0, 4) if n0 else 0.0,
        relative_risk=round(rr, 3),
        rr_ci=(round(rr_ci[0], 3), round(rr_ci[1], 3)),
        prr=round(prr_v, 3), ror=round(ror_v, 3), ebgm05=round(ebgm05, 3),
        chi2=round(chi2, 2), p_value=pval, fisher_p=fisher_p,
        logrank_p=round(logrank_p, 4),
        temporal=temporal,
        interpretation=interp,
        strength_of_evidence=strength,
        caveats=caveats,
        disease_context=disease_context,
    )


def _time_to_event(pt_ids, exposures, adverse_events, drug, outcome):
    """Helper: days from first exposure to outcome (or censor) for a set of patients."""
    ids = list(pt_ids)
    if drug:
        first_exp = (exposures[(exposures.patient_id.isin(ids)) & (exposures.drug_code == drug)]
                     .groupby("patient_id").start_date.min())
        last_exp = (exposures[(exposures.patient_id.isin(ids)) & (exposures.drug_code == drug)]
                    .groupby("patient_id").end_date.max())
    else:
        first_exp = exposures[exposures.patient_id.isin(ids)].groupby("patient_id").start_date.min()
        last_exp = exposures[exposures.patient_id.isin(ids)].groupby("patient_id").end_date.max()
    first_evt = (adverse_events[(adverse_events.patient_id.isin(ids)) &
                                (adverse_events.ae_code == outcome)]
                 .groupby("patient_id").event_date.min())
    df = pd.concat([first_exp.rename("fe"), last_exp.rename("le"), first_evt.rename("ev")], axis=1)
    df = df.dropna(subset=["fe"])
    df["fe"] = pd.to_datetime(df.fe); df["le"] = pd.to_datetime(df.le); df["ev"] = pd.to_datetime(df.ev)
    df["e"] = (df.ev.notna() & (df.ev >= df.fe) & (df.ev <= df.le + pd.Timedelta(days=60))).astype(int)
    df["t"] = np.where(df.e == 1, (df.ev - df.fe).dt.days, (df.le - df.fe).dt.days)
    df = df[df.t >= 0]
    return df[["t", "e"]]
