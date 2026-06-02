"""
Confounder adjustment for African pharmacovigilance.

Three Africa-specific confounders that Western pharmacovigilance systems
do not even attempt to handle:

  1. Substandard / falsified medicines (10-15% of drugs in some African markets)
     - AEs from a bad batch look identical to AEs from the drug itself
     - Without flagging, you'll false-positive on safe drugs distributed
       in low-quality supply chains

  2. HIV + TB co-infection (10-15% of HIV cohorts)
     - TB drugs (INH, RIF) themselves cause hepatotoxicity, neuropathy
     - Without adjustment, you'll attribute TB-drug AEs to ARVs

  3. Co-administration with traditional medicines / herbal preparations
     - Documented hepatotoxicity from common African herbal regimens
     - Generally unrecorded; we flag it as 'unobserved confounding' in the report
"""
from __future__ import annotations
import pandas as pd
from .signal_detection import detect_signal
from .cohort_builder import build_cohort, attach_outcome


def adjust_for_substandard(
    patients: pd.DataFrame,
    exposures: pd.DataFrame,
    adverse_events: pd.DataFrame,
    drug: str,
    ae_code: str,
) -> dict:
    """
    Compute the signal separately for patients receiving
    (a) any substandard exposure to this drug, vs
    (b) only quality-assured exposure.

    A real drug-AE signal should appear in BOTH groups. If it appears only in
    the substandard group, the signal is a supply-chain artifact, not a drug
    safety signal — and the recommendation is to alert procurement, not regulators.
    """
    # Patients with at least one substandard dispensation of target drug
    sub_pts = set(
        exposures[(exposures.drug_code == drug) & (exposures.substandard_flag)]
        .patient_id.unique()
    )
    clean_pts = set(
        exposures[(exposures.drug_code == drug) & (~exposures.substandard_flag)]
        .patient_id.unique()
    ) - sub_pts

    def run_subset(pt_ids):
        sub_patients = patients[patients.patient_id.isin(pt_ids)]
        if len(sub_patients) < 50:
            return None
        sub_exposures = exposures[exposures.patient_id.isin(pt_ids)]
        cohort = build_cohort(sub_patients, sub_exposures, target_drug=drug)
        if len(cohort.exposed) < 20 or len(cohort.control) < 20:
            return None
        exp, ctl = attach_outcome(cohort, adverse_events, ae_code)
        return detect_signal(exp, ctl, drug, ae_code)

    sub_result = run_subset(sub_pts)
    clean_result = run_subset(clean_pts)

    interpretation = "insufficient_data"
    if sub_result and clean_result:
        if clean_result.signal_flag and sub_result.signal_flag:
            interpretation = "true_drug_signal"
        elif sub_result.signal_flag and not clean_result.signal_flag:
            interpretation = "supply_chain_artifact"
        elif clean_result.signal_flag and not sub_result.signal_flag:
            interpretation = "drug_signal_with_quality_buffer"
        else:
            interpretation = "no_signal_in_either"

    return {
        "substandard_subset": {
            "n_exposed": sub_result.a + sub_result.b if sub_result else 0,
            "prr": round(sub_result.prr, 2) if sub_result else None,
            "signal_flag": sub_result.signal_flag if sub_result else None,
        },
        "quality_assured_subset": {
            "n_exposed": clean_result.a + clean_result.b if clean_result else 0,
            "prr": round(clean_result.prr, 2) if clean_result else None,
            "signal_flag": clean_result.signal_flag if clean_result else None,
        },
        "interpretation": interpretation,
    }


def adjust_for_tb_coinfection(
    patients: pd.DataFrame,
    exposures: pd.DataFrame,
    adverse_events: pd.DataFrame,
    drug: str,
    ae_code: str,
) -> dict:
    """
    Stratify signal detection by TB co-infection status. For AEs that overlap
    with TB drug toxicities (hepatotoxicity, neuropathy) this prevents
    misattribution.
    """
    results = {}
    for label, mask in (("tb_coinfected", patients.tb_coinfection),
                        ("hiv_only", ~patients.tb_coinfection)):
        sub_patients = patients[mask]
        if len(sub_patients) < 100:
            results[label] = None
            continue
        sub_exposures = exposures[exposures.patient_id.isin(sub_patients.patient_id)]
        cohort = build_cohort(sub_patients, sub_exposures, target_drug=drug)
        if len(cohort.exposed) < 20 or len(cohort.control) < 20:
            results[label] = None
            continue
        exp, ctl = attach_outcome(cohort, adverse_events, ae_code)
        r = detect_signal(exp, ctl, drug, ae_code)
        results[label] = {
            "n_exposed": len(exp),
            "events_exposed": int(r.a),
            "prr": round(r.prr, 2),
            "signal_flag": r.signal_flag,
            "confidence": r.confidence,
        }
    return results
