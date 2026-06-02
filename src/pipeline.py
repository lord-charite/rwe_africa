"""
End-to-end pipeline.

This is the orchestrator a deployed system would run on a schedule (daily/weekly)
against the latest data feed. Outputs a JSON signal report consumable by the
dashboard.
"""
from __future__ import annotations
import pandas as pd
import json
from pathlib import Path
from dataclasses import asdict

from .cohort_builder import build_cohort, attach_outcome, summarize
from .signal_detection import detect_signal, screen_all_aes
from .pgx_stratification import compare_stratified_vs_overall
from .confounders import adjust_for_substandard, adjust_for_tb_coinfection
from .temporal_analysis import time_to_event_for_drug, kaplan_meier, temporal_summary


def run_pipeline(
    data_dir: Path,
    output_dir: Path,
    drug_focus: dict[str, list[str]] | None = None,
) -> dict:
    """
    Run signal detection across a set of drug-AE pairs.

    drug_focus: {drug_code: [ae_codes]} — which signals to investigate.
    Defaults to the two known African signals embedded in the synthetic data.
    """
    print(f"\n{'='*70}\nRUNNING AFRICAN PHARMACOVIGILANCE SIGNAL DETECTION PIPELINE\n{'='*70}")

    # Load data
    patients   = pd.read_csv(data_dir / "patients.csv")
    exposures  = pd.read_csv(data_dir / "exposures.csv", parse_dates=["start_date", "end_date"])
    aes        = pd.read_csv(data_dir / "adverse_events.csv", parse_dates=["event_date"])

    # Robust date handling - allow date or datetime
    patients["enroll_date"] = pd.to_datetime(patients["enroll_date"])

    print(f"\nLoaded {len(patients):,} patients, "
          f"{len(exposures):,} exposures, "
          f"{len(aes):,} adverse events")

    if drug_focus is None:
        drug_focus = {
            "DTG": ["NTD", "HEPATOTOX", "RASH", "GI"],
            "EFV": ["CNS_INSOMNIA", "CNS_DEPRESS", "CNS_DIZZY", "HEPATOTOX", "RASH"],
            "INH": ["NEUROPATHY", "HEPATOTOX"],
        }

    report: dict = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "cohort_summary": {
            "total_patients": int(len(patients)),
            "total_exposures": int(len(exposures)),
            "total_aes": int(len(aes)),
            "countries": patients.country.value_counts().to_dict(),
        },
        "signals": [],
    }

    for drug, ae_codes in drug_focus.items():
        print(f"\n--- Analyzing {drug} ---")
        cohort = build_cohort(patients, exposures, target_drug=drug)
        print(f"  Exposed: {len(cohort.exposed):,}   Control: {len(cohort.control):,}")

        screen = screen_all_aes(cohort, aes, ae_codes)
        for _, row in screen.iterrows():
            signal_entry = {
                "drug": drug,
                "drug_name": {"DTG":"Dolutegravir","EFV":"Efavirenz","INH":"Isoniazid"}.get(drug, drug),
                "ae_code": row.ae_code,
                "contingency": {"a": int(row.a), "b": int(row.b), "c": int(row.c), "d": int(row.d)},
                "prr": round(float(row.prr), 2),
                "prr_ci": [round(float(row.prr_ci_low), 2), round(float(row.prr_ci_high), 2)],
                "ror": round(float(row.ror), 2),
                "ebgm": round(float(row.ebgm), 2),
                "ebgm05": round(float(row.ebgm05), 2),
                "chi2": round(float(row.chi2), 2),
                "p_value": float(row.p_value),
                "signal_flag": bool(row.signal_flag),
                "confidence": row.confidence,
            }

            # If signal triggered, add deeper analysis layers
            if row.signal_flag or row.prr >= 1.5:
                # Temporal
                tte = time_to_event_for_drug(patients, exposures, aes, drug, row.ae_code)
                if len(tte) >= 5:
                    km = kaplan_meier(tte.t_days.values, tte.event_observed.values)
                    signal_entry["temporal"] = temporal_summary(km)

                # Substandard medicine confounding check
                signal_entry["substandard_check"] = adjust_for_substandard(
                    patients, exposures, aes, drug, row.ae_code
                )

                # TB co-infection stratification (only relevant for some AEs)
                if row.ae_code in ("HEPATOTOX", "NEUROPATHY"):
                    signal_entry["tb_stratified"] = adjust_for_tb_coinfection(
                        patients, exposures, aes, drug, row.ae_code
                    )

            # Pharmacogenomic stratification for EFV
            if drug == "EFV" and row.ae_code.startswith("CNS_"):
                pgx = compare_stratified_vs_overall(
                    patients, exposures, aes, drug, row.ae_code, gene="CYP2B6"
                )
                signal_entry["pgx_stratified"] = {
                    "overall": pgx["overall"],
                    "by_phenotype": pgx["stratified"].to_dict(orient="records"),
                }

            if row.signal_flag:
                print(f"  [{row.confidence.upper():8s}] {drug:5s} - {row.ae_code:15s} "
                      f"PRR={row.prr:5.2f}  EBGM05={row.ebgm05:5.2f}  chi2={row.chi2:6.2f}")

            report["signals"].append(signal_entry)

    # Save report
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "signal_report.json"
    with out_path.open("w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nReport written: {out_path}")

    flagged = [s for s in report["signals"] if s["signal_flag"]]
    print(f"\n=> {len(flagged)} signals flagged out of {len(report['signals'])} drug-AE pairs screened")

    return report


if __name__ == "__main__":
    root = Path(__file__).parent.parent
    run_pipeline(root / "data", root / "output")
