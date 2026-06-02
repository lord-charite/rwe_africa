"""
Tests for the One-click on-demand RWE engine.

Run:  python tests/test_one_click.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from src.one_click import run_one_click, PICOT, _relative_risk


def test_relative_risk_basic():
    """RR = (20/100) / (10/100) = 2.0"""
    rr, (lo, hi) = _relative_risk(20, 100, 10, 100)
    assert abs(rr - 2.0) < 0.01, f"expected RR 2.0, got {rr}"
    assert lo < rr < hi
    print(f"  RR basic: {rr:.2f} [{lo:.2f}, {hi:.2f}]  OK")


def test_question_phrasing():
    p = PICOT(population={"condition": "HIV", "cyp2b6": "slow"},
              intervention="EFV", comparison="DTG", outcome="CNS_INSOMNIA")
    q = p.to_question()
    assert "EFV" in q and "DTG" in q and "slow" in q
    print(f"  question: {q[:60]}...  OK")


def test_genotype_stratification_changes_answer():
    """The core demo: slow metabolizers should show a clearly higher RR than
    normal metabolizers for the same EFV-vs-DTG CNS question."""
    data_dir = Path(__file__).parent.parent / "data"
    if not (data_dir / "patients.csv").exists():
        print("  (skipping: run `python -m src.synthetic_data` first)")
        return
    patients = pd.read_csv(data_dir / "patients.csv")
    exposures = pd.read_csv(data_dir / "exposures.csv", parse_dates=["start_date", "end_date"])
    aes = pd.read_csv(data_dir / "adverse_events.csv", parse_dates=["event_date"])

    def rr_for(geno):
        pop = {"condition": "HIV"}
        if geno != "all":
            pop["cyp2b6"] = geno
        b = run_one_click(patients, exposures, aes,
                             PICOT(population=pop, intervention="EFV",
                                   comparison="DTG", outcome="CNS_INSOMNIA"))
        return b.relative_risk

    rr_slow = rr_for("slow")
    rr_normal = rr_for("normal")
    assert rr_slow > rr_normal, f"slow ({rr_slow}) should exceed normal ({rr_normal})"
    assert rr_slow > 2.5, f"slow-metabolizer RR should be substantial, got {rr_slow}"
    print(f"  stratification: slow RR={rr_slow:.2f} > normal RR={rr_normal:.2f}  OK")


def test_insufficient_data_graded_correctly():
    """A query with a tiny population should be graded 'insufficient', not 'high'."""
    data_dir = Path(__file__).parent.parent / "data"
    if not (data_dir / "patients.csv").exists():
        print("  (skipping: needs data)")
        return
    patients = pd.read_csv(data_dir / "patients.csv")
    exposures = pd.read_csv(data_dir / "exposures.csv", parse_dates=["start_date", "end_date"])
    aes = pd.read_csv(data_dir / "adverse_events.csv", parse_dates=["event_date"])
    # Over-restrict to force a tiny cohort
    b = run_one_click(patients, exposures, aes,
                         PICOT(population={"condition": "HIV", "country": ["BW"],
                                           "cyp2b6": "slow", "sex": "M"},
                               intervention="NVP", comparison="DTG", outcome="RENAL"))
    assert b.strength_of_evidence in ("insufficient", "low"), \
        f"tiny cohort should be low/insufficient, got {b.strength_of_evidence}"
    print(f"  small cohort graded: {b.strength_of_evidence}  OK")


def run_all():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    print(f"\nRunning {len(tests)} One-click tests...\n")
    passed = 0
    for t in tests:
        try:
            t(); passed += 1
        except AssertionError as e:
            print(f"  FAILED {t.__name__}: {e}")
        except Exception as e:
            print(f"  ERROR  {t.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} passed")
    return passed == len(tests)


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
