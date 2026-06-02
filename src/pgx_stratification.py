"""
Pharmacogenomic stratification.

This is the Africa-specific layer that the US version of this pipeline
fundamentally cannot replicate. African populations carry the highest pgx
diversity on earth — meaning a drug labeled 'safe' based on European trial
populations can have radically different risk profiles for subpopulations
defined by metabolizer status.

This module stratifies signal detection by genotype to surface hidden risk
in patients carrying high-impact variants (CYP2B6, CYP2C19, CYP2C9, NAT2,
G6PD, HLA-B*57:01 etc.).

For the MVP we demonstrate CYP2B6 + Efavirenz, but the pattern generalizes:
just plug in a variant -> metabolizer-status map and the drugs it affects.
"""
from __future__ import annotations
import pandas as pd
from .signal_detection import detect_signal, SignalResult
from .cohort_builder import build_cohort, attach_outcome


# Curated map of clinically actionable pgx variants relevant to African populations.
# Source: CPIC / PharmGKB guidelines + African allele frequency data (H3Africa, 1000G AFR).
PGX_VARIANTS = {
    "CYP2B6": {
        "drugs":   ["EFV", "NVP"],
        "events":  ["CNS_INSOMNIA", "CNS_DEPRESS", "CNS_DIZZY", "HEPATOTOX"],
        "phenotypes": ["normal", "intermediate", "slow"],
        "high_risk_pheno": "slow",
        "afr_allele_freq": 0.40,  # CYP2B6*6 in many African populations
    },
    "CYP2C19": {
        "drugs":   ["LPV"],          # also clopidogrel, voriconazole etc.
        "events":  ["HEPATOTOX", "GI"],
        "phenotypes": ["normal", "intermediate", "slow", "rapid", "ultra-rapid"],
        "high_risk_pheno": "slow",
        "afr_allele_freq": 0.16,
    },
    "NAT2": {
        "drugs":   ["INH"],
        "events":  ["NEUROPATHY", "HEPATOTOX"],
        "phenotypes": ["fast", "intermediate", "slow"],
        "high_risk_pheno": "slow",
        "afr_allele_freq": 0.50,  # slow acetylator frequency
    },
}


def stratified_signal(
    patients: pd.DataFrame,
    exposures: pd.DataFrame,
    adverse_events: pd.DataFrame,
    drug: str,
    ae_code: str,
    gene: str = "CYP2B6",
) -> pd.DataFrame:
    """
    Run signal detection separately within each metabolizer-status stratum.

    The hidden value: a drug-AE pair may show NO signal in the overall cohort
    but a STRONG signal within slow metabolizers — exactly the situation where
    population-level trials missed the risk and pgx-stratified RWD finds it.
    """
    # Only patients with known genotype
    geno = patients[patients.has_genotype]
    pheno_col = gene.lower()
    if pheno_col not in geno.columns:
        # In the MVP we only generated CYP2B6; extend here in production
        pheno_col = "cyp2b6"

    rows = []
    for pheno_value in geno[pheno_col].unique():
        if pheno_value == "unknown":
            continue
        sub_patients = geno[geno[pheno_col] == pheno_value]
        if len(sub_patients) < 50:
            continue
        sub_exposures = exposures[exposures.patient_id.isin(sub_patients.patient_id)]
        cohort = build_cohort(sub_patients, sub_exposures, target_drug=drug)
        if len(cohort.exposed) < 20 or len(cohort.control) < 20:
            continue
        exp, ctl = attach_outcome(cohort, adverse_events, ae_code)
        result = detect_signal(exp, ctl, drug, ae_code)
        rows.append({
            "stratum_gene": gene,
            "stratum_phenotype": pheno_value,
            "n_exposed": len(exp),
            "n_control": len(ctl),
            "events_exposed": result.a,
            "events_control": result.c,
            "prr": round(result.prr, 2),
            "prr_ci": f"({result.prr_ci_low:.2f}, {result.prr_ci_high:.2f})",
            "ebgm": round(result.ebgm, 2),
            "ebgm05": round(result.ebgm05, 2),
            "chi2": round(result.chi2, 2),
            "signal_flag": result.signal_flag,
            "confidence": result.confidence,
        })
    return pd.DataFrame(rows)


def compare_stratified_vs_overall(
    patients: pd.DataFrame,
    exposures: pd.DataFrame,
    adverse_events: pd.DataFrame,
    drug: str,
    ae_code: str,
    gene: str = "CYP2B6",
) -> dict:
    """
    The killer demo: show that pgx stratification can reveal a signal that
    looks weak or absent in the pooled analysis.
    """
    # Overall (unstratified)
    overall_cohort = build_cohort(patients, exposures, target_drug=drug)
    exp, ctl = attach_outcome(overall_cohort, adverse_events, ae_code)
    overall = detect_signal(exp, ctl, drug, ae_code)

    # Stratified
    strat_df = stratified_signal(patients, exposures, adverse_events, drug, ae_code, gene)

    return {
        "overall": {
            "prr": round(overall.prr, 2),
            "prr_ci": f"({overall.prr_ci_low:.2f}, {overall.prr_ci_high:.2f})",
            "ebgm05": round(overall.ebgm05, 2),
            "signal_flag": overall.signal_flag,
            "confidence": overall.confidence,
        },
        "stratified": strat_df,
    }
