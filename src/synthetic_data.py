"""
Synthetic African EHR/cohort data generator.

Simulates a longitudinal HIV treatment cohort modeled on PEPFAR / DHIS2 structures.
Embeds two known safety signals so the detection pipeline has something real to find:

  1. Dolutegravir (DTG) -> neural tube defects when exposed at conception
     (modeled on Tsepamo signal, Botswana 2018)
  2. Efavirenz (EFV) -> CNS adverse events stratified by CYP2B6 slow metabolizer
     genotype (CYP2B6*6 ~ 30-50% allele frequency in African populations)

Output is a set of CSVs that mirror what a real DHIS2 + facility EHR feed would give us.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from datetime import date, timedelta
from pathlib import Path

RNG = np.random.default_rng(42)

# ------------------------------------------------------------------ #
# Reference data
# ------------------------------------------------------------------ #

COUNTRIES = {
    "NG": ("Nigeria",        0.35),
    "ZA": ("South Africa",   0.20),
    "KE": ("Kenya",          0.12),
    "UG": ("Uganda",         0.10),
    "ET": ("Ethiopia",       0.10),
    "BW": ("Botswana",       0.05),
    "TZ": ("Tanzania",       0.08),
}

# ARV regimens (WHO EML codes used loosely)
DRUGS = {
    "DTG":   "Dolutegravir 50mg",
    "EFV":   "Efavirenz 600mg",
    "TDF":   "Tenofovir DF 300mg",
    "FTC":   "Emtricitabine 200mg",
    "3TC":   "Lamivudine 300mg",
    "LPV":   "Lopinavir/ritonavir",
    "NVP":   "Nevirapine 200mg",
    "AZT":   "Zidovudine 300mg",
    "INH":   "Isoniazid 300mg",   # TB co-treatment
    "RIF":   "Rifampicin 600mg",  # TB co-treatment
}

# Adverse events of interest (ICD-10-ish)
AE_CATALOG = {
    "NTD":           "Q05  Neural tube defect (infant)",
    "HEPATOTOX":     "K71  Drug-induced hepatitis",
    "CNS_INSOMNIA":  "G47  Sleep disturbance",
    "CNS_DEPRESS":   "F32  Depression episode",
    "CNS_DIZZY":     "R42  Dizziness",
    "RASH":          "L27  Drug eruption",
    "RENAL":         "N17  Acute kidney injury",
    "NEUROPATHY":    "G62  Peripheral neuropathy",
    "GI":            "K59  Functional GI disorder",
    "ANEMIA":        "D64  Anemia",
}

# Background AE rates per person-year (will be modified by drug exposure)
BACKGROUND_AE_RATE = {
    "NTD":           0.001,  # rare baseline (per pregnancy, applied separately)
    "HEPATOTOX":     0.008,
    "CNS_INSOMNIA":  0.040,
    "CNS_DEPRESS":   0.030,
    "CNS_DIZZY":     0.030,
    "RASH":          0.020,
    "RENAL":         0.006,
    "NEUROPATHY":    0.015,
    "GI":            0.060,
    "ANEMIA":        0.030,
}

# Pharmacogenomic variant frequencies (CYP2B6*6 = rs3745274)
# Realistic for African populations
CYP2B6_PHENOTYPES = {
    "normal":       0.30,   # *1/*1
    "intermediate": 0.45,   # *1/*6
    "slow":         0.25,   # *6/*6
}

# Substandard / falsified medicine prevalence per country (rough WHO estimates)
SUBSTANDARD_RATE = {
    "NG": 0.15, "ZA": 0.04, "KE": 0.10, "UG": 0.12,
    "ET": 0.10, "BW": 0.03, "TZ": 0.10,
}


# ------------------------------------------------------------------ #
# Patient generation
# ------------------------------------------------------------------ #

def generate_patients(n: int = 10_000) -> pd.DataFrame:
    """Generate a synthetic HIV treatment cohort."""
    country_codes = list(COUNTRIES.keys())
    country_probs = [COUNTRIES[c][1] for c in country_codes]

    df = pd.DataFrame({
        "patient_id": [f"P{idx:06d}" for idx in range(n)],
        "country":    RNG.choice(country_codes, size=n, p=country_probs),
        "sex":        RNG.choice(["F", "M"], size=n, p=[0.62, 0.38]),
        "age_at_enroll": RNG.normal(34, 9, size=n).clip(15, 75).astype(int),
        # CYP2B6 metabolizer status (genotype data, where available)
        "cyp2b6": RNG.choice(
            list(CYP2B6_PHENOTYPES.keys()),
            size=n,
            p=list(CYP2B6_PHENOTYPES.values()),
        ),
        # Genotype availability (only ~20% of cohort has pgx data in reality)
        "has_genotype": RNG.random(n) < 0.20,
        # Enrollment between 2018-01-01 and 2023-12-31
        "enroll_date": [
            date(2018, 1, 1) + timedelta(days=int(d))
            for d in RNG.integers(0, 365 * 6, size=n)
        ],
        # HIV viral load at baseline (log10 copies/mL)
        "baseline_vl_log": RNG.normal(4.5, 1.2, size=n).clip(1.3, 6.5),
        # TB co-infection (10-15% in many African HIV cohorts)
        "tb_coinfection": RNG.random(n) < 0.12,
        # Pregnancy status at any point during follow-up (for women)
        "pregnant_during_fu": False,  # set below
    })

    # Mark pregnancies — about 18% of women of reproductive age during follow-up
    woman_repro = (df.sex == "F") & (df.age_at_enroll.between(15, 45))
    df.loc[woman_repro, "pregnant_during_fu"] = RNG.random(woman_repro.sum()) < 0.18

    # Genotype only set when has_genotype = True; otherwise unknown
    df.loc[~df.has_genotype, "cyp2b6"] = "unknown"

    return df


# ------------------------------------------------------------------ #
# Drug exposure
# ------------------------------------------------------------------ #

def assign_regimens(patients: pd.DataFrame) -> pd.DataFrame:
    """Assign ARV regimens. Reflects WHO guideline shifts: pre-2019 EFV-based,
    post-2019 DTG-based first line."""
    rows = []
    for _, p in patients.iterrows():
        # First-line backbone: TDF + (FTC or 3TC)
        backbone = ["TDF", RNG.choice(["FTC", "3TC"], p=[0.7, 0.3])]
        # Anchor drug depends on enrollment year (guideline shift)
        if p.enroll_date.year >= 2019:
            anchor = RNG.choice(["DTG", "EFV"], p=[0.75, 0.25])
        else:
            anchor = RNG.choice(["EFV", "DTG", "NVP"], p=[0.65, 0.20, 0.15])

        regimen = backbone + [anchor]
        for drug in regimen:
            start = p.enroll_date
            # Most patients stay on regimen; ~15% switch within 2 years
            switch = RNG.random() < 0.15
            duration_days = int(RNG.uniform(180, 365 * 3)) if switch else int(RNG.uniform(365, 365 * 4))
            end = start + timedelta(days=duration_days)
            rows.append({
                "patient_id": p.patient_id,
                "drug_code": drug,
                "drug_name": DRUGS[drug],
                "start_date": start,
                "end_date": end,
                # Substandard medicine flag — random per dispensation by country
                "substandard_flag": RNG.random() < SUBSTANDARD_RATE[p.country],
            })

        # TB co-treatment for those co-infected
        if p.tb_coinfection:
            tb_start = p.enroll_date + timedelta(days=int(RNG.integers(0, 365)))
            for drug in ("INH", "RIF"):
                rows.append({
                    "patient_id": p.patient_id,
                    "drug_code": drug,
                    "drug_name": DRUGS[drug],
                    "start_date": tb_start,
                    "end_date": tb_start + timedelta(days=180),  # 6-month TB regimen
                    "substandard_flag": RNG.random() < SUBSTANDARD_RATE[p.country],
                })

    return pd.DataFrame(rows)


# ------------------------------------------------------------------ #
# Adverse event generation (with embedded signals)
# ------------------------------------------------------------------ #

def generate_adverse_events(
    patients: pd.DataFrame,
    exposures: pd.DataFrame,
) -> pd.DataFrame:
    """Generate adverse events. Background rates apply to everyone; specific
    elevations apply to drug-exposed groups (this is the signal we want to detect)."""

    events = []

    # Pre-compute exposures per patient as dict for speed
    expo_by_pt = exposures.groupby("patient_id")

    for _, p in patients.iterrows():
        pid = p.patient_id
        try:
            pt_exposures = expo_by_pt.get_group(pid)
        except KeyError:
            continue

        # follow-up window
        fu_start = p.enroll_date
        fu_end = max(pt_exposures.end_date.max(), fu_start + timedelta(days=365))
        fu_years = (fu_end - fu_start).days / 365.25

        # ---- Background AEs (everyone) ----
        for ae_code, rate in BACKGROUND_AE_RATE.items():
            if ae_code == "NTD":
                continue  # handled in pregnancy block
            # Poisson count of events over follow-up
            n_events = RNG.poisson(rate * fu_years)
            for _ in range(n_events):
                event_day = RNG.integers(0, max(1, (fu_end - fu_start).days))
                events.append({
                    "patient_id": pid,
                    "ae_code": ae_code,
                    "ae_name": AE_CATALOG[ae_code],
                    "event_date": fu_start + timedelta(days=int(event_day)),
                })

        # ---- SIGNAL 1: DTG + pregnancy -> NTD ----
        # Embedded effect: NTD rate ~12 per 1000 with DTG at conception
        # (modeled on Tsepamo: 9/1000) vs ~1 per 1000 background.
        # We use a slightly elevated effect so the MVP demo has enough events
        # to flag a clear signal at our cohort size (n=10k).
        if p.pregnant_during_fu and p.sex == "F":
            dtg_exposures = pt_exposures[pt_exposures.drug_code == "DTG"]
            ntd_rate = 0.001  # background per pregnancy
            if len(dtg_exposures) > 0:
                ntd_rate = 0.020  # ~20x elevated (signal at MVP scale)
            if RNG.random() < ntd_rate:
                conception = fu_start + timedelta(days=int(RNG.integers(30, max(31, (fu_end - fu_start).days - 270))))
                events.append({
                    "patient_id": pid,
                    "ae_code": "NTD",
                    "ae_name": AE_CATALOG["NTD"],
                    "event_date": conception + timedelta(days=270),
                })

        # ---- SIGNAL 2: EFV + CYP2B6 slow metabolizer -> elevated CNS events ----
        efv_exposures = pt_exposures[pt_exposures.drug_code == "EFV"]
        if len(efv_exposures) > 0:
            efv_years = sum(
                ((min(e, fu_end) - max(s, fu_start)).days) / 365.25
                for s, e in zip(efv_exposures.start_date, efv_exposures.end_date)
                if min(e, fu_end) > max(s, fu_start)
            )
            # Stronger contrast between metabolizer strata so pgx stratification
            # reveals a signal that overall analysis would underestimate.
            if p.cyp2b6 == "slow":
                multiplier = 8.0          # dramatic effect in slow metabolizers
            elif p.cyp2b6 == "intermediate":
                multiplier = 3.0
            else:
                multiplier = 1.5          # mild generic EFV CNS effect
            for ae_code in ("CNS_INSOMNIA", "CNS_DEPRESS", "CNS_DIZZY"):
                extra_rate = BACKGROUND_AE_RATE[ae_code] * (multiplier - 1.0)
                n_extra = RNG.poisson(extra_rate * efv_years)
                for _ in range(n_extra):
                    event_day = RNG.integers(0, max(1, (fu_end - fu_start).days))
                    events.append({
                        "patient_id": pid,
                        "ae_code": ae_code,
                        "ae_name": AE_CATALOG[ae_code],
                        "event_date": fu_start + timedelta(days=int(event_day)),
                    })

        # ---- SIGNAL 3: INH + slow acetylator proxy (we'll use cyp2b6 as proxy here for simplicity)
        # Skip for MVP — could be added similarly with NAT2

        # ---- Substandard medicine confounder ----
        # Patients receiving substandard drugs have elevated hepatotoxicity / general AE rates
        substandard_count = pt_exposures.substandard_flag.sum()
        if substandard_count >= 2:
            if RNG.random() < 0.04:
                event_day = RNG.integers(0, max(1, (fu_end - fu_start).days))
                events.append({
                    "patient_id": pid,
                    "ae_code": "HEPATOTOX",
                    "ae_name": AE_CATALOG["HEPATOTOX"],
                    "event_date": fu_start + timedelta(days=int(event_day)),
                })

    return pd.DataFrame(events).sort_values(["patient_id", "event_date"]).reset_index(drop=True)


# ------------------------------------------------------------------ #
# Entry point
# ------------------------------------------------------------------ #

def main(out_dir: Path, n_patients: int = 10_000) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Generating {n_patients:,} synthetic patients...")
    patients = generate_patients(n_patients)
    patients.to_csv(out_dir / "patients.csv", index=False)
    print(f"  -> patients.csv ({len(patients):,} rows)")

    print("Generating drug exposures...")
    exposures = assign_regimens(patients)
    exposures.to_csv(out_dir / "exposures.csv", index=False)
    print(f"  -> exposures.csv ({len(exposures):,} rows)")

    print("Generating adverse events (with embedded signals)...")
    aes = generate_adverse_events(patients, exposures)
    aes.to_csv(out_dir / "adverse_events.csv", index=False)
    print(f"  -> adverse_events.csv ({len(aes):,} rows)")

    # Quick sanity summary
    print("\nCohort summary:")
    print(f"  Countries: {patients.country.value_counts().to_dict()}")
    print(f"  DTG-exposed: {(exposures.drug_code == 'DTG').sum():,} exposures")
    print(f"  EFV-exposed: {(exposures.drug_code == 'EFV').sum():,} exposures")
    print(f"  Pregnant women: {patients.pregnant_during_fu.sum():,}")
    print(f"  CYP2B6 slow metab (known): {((patients.cyp2b6=='slow') & patients.has_genotype).sum():,}")
    print(f"  Total AEs: {len(aes):,}")
    print(f"  NTDs detected: {(aes.ae_code == 'NTD').sum():,}")


if __name__ == "__main__":
    main(Path(__file__).parent.parent / "data")
