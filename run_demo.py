#!/usr/bin/env python3
"""
Sentinel-Afrika — one-command demo runner.

Usage:
    python run_demo.py                 # generate data + run signal pipeline (PUSH)
    python run_demo.py --patients 20000
    python run_demo.py --skip-data     # reuse existing data, just re-run detection
    python run_demo.py --one-click     # run a sample One-click query (PULL)
    python run_demo.py --disease       # show disease-state tracker output
    python run_demo.py --serve         # launch the web app
"""
import argparse
from pathlib import Path

from src.synthetic_data import main as generate_data
from src.pipeline import run_pipeline

ROOT = Path(__file__).parent


def sample_one_click():
    """Run the headline One-click comparison: same question, two genotypes."""
    import pandas as pd
    from src.one_click import run_one_click, PICOT

    data_dir = ROOT / "data"
    patients = pd.read_csv(data_dir / "patients.csv")
    exposures = pd.read_csv(data_dir / "exposures.csv", parse_dates=["start_date", "end_date"])
    aes = pd.read_csv(data_dir / "adverse_events.csv", parse_dates=["event_date"])

    print("\n" + "=" * 70)
    print("ONE-CLICK — on-demand evidence (same question, two patient genotypes)")
    print("=" * 70)
    for geno in ("normal", "slow"):
        b = run_one_click(patients, exposures, aes,
                             PICOT(population={"condition": "HIV", "cyp2b6": geno},
                                   intervention="EFV", comparison="DTG",
                                   outcome="CNS_INSOMNIA"))
        print(f"\n  CYP2B6 {geno}-metabolizer:")
        print(f"    {b.question}")
        print(f"    RR = {b.relative_risk}  95% CI {b.rr_ci}  ·  certainty: {b.strength_of_evidence}")
        print(f"    => {b.interpretation}")
    print("\n  The same clinical question yields different evidence by genotype —")
    print("  precision medicine driven by African real-world data.")


def sample_disease_tracker():
    """Show what the disease tracker pulls for a few countries."""
    from src.disease_tracker import country_snapshot, get_active_outbreaks
    print("\n" + "=" * 70)
    print("DISEASE STATE — public real-world data layer")
    print("=" * 70)
    for iso3 in ("KEN", "ZAF", "NGA"):
        snap = country_snapshot(iso3, allow_network=False)
        print(f"\n  {snap.country_name}")
        print(f"    {snap.summary}")
        for ind in snap.indicators:
            arrow = {"rising":"↑","falling":"↓","stable":"→"}.get(ind["trend_5yr"], "—")
            v = ind["latest_value"]
            vs = f"{v/1e6:.1f}M" if v and v >= 1e6 else f"{v:,.1f}"
            print(f"      {ind['disease']:14s} {vs:>12s} {ind['unit']:<10s} {arrow}  ({ind['latest_year']})")
    alerts = get_active_outbreaks()
    print(f"\n  Active outbreak alerts ({len(alerts)}):")
    for a in alerts[:4]:
        print(f"    [{a.severity:>8s}] {a.disease:24s} {a.country_name:14s} — {a.date_reported}")


def main():
    ap = argparse.ArgumentParser(description="Sentinel-Afrika pharmacovigilance MVP")
    ap.add_argument("--patients", type=int, default=10_000,
                    help="number of synthetic patients (default 10000)")
    ap.add_argument("--skip-data", action="store_true",
                    help="reuse existing data, skip regeneration")
    ap.add_argument("--one-click", dest="one_click", action="store_true",
                    help="run a sample One-click (PULL) query instead of the batch pipeline")
    ap.add_argument("--disease", action="store_true",
                    help="show the disease-state tracker output for a few countries")
    ap.add_argument("--serve", action="store_true",
                    help="launch the web app (http://localhost:5001)")
    args = ap.parse_args()

    data_dir = ROOT / "data"
    out_dir = ROOT / "output"

    # Disease tracker needs no cohort data
    if args.disease:
        sample_disease_tracker()
        return

    # Ensure data exists for everything else
    if not args.skip_data and not args.serve and not (
            args.one_click and (data_dir / "patients.csv").exists()):
        generate_data(data_dir, n_patients=args.patients)

    if args.serve:
        if not (data_dir / "patients.csv").exists():
            generate_data(data_dir, n_patients=args.patients)
        from src.server import main as serve
        serve()
        return

    if args.one_click:
        sample_one_click()
        return

    report = run_pipeline(data_dir, out_dir)
    flagged = [s for s in report["signals"] if s["signal_flag"]]
    print("\n" + "=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)
    print(f"  {len(flagged)} signals flagged. Full report: output/signal_report.json")
    print(f"  Signal dashboard (PUSH):    open dashboard/index.html")
    print(f"  One-click + disease app:    python run_demo.py --serve")


if __name__ == "__main__":
    main()
