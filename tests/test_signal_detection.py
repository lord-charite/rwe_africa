"""
Test suite for the signal detection statistics.

Validates the disproportionality methods against hand-computed values and known
textbook examples, plus an end-to-end test that the pipeline recovers the
signals we deliberately embedded in the synthetic data.

Run:  python -m pytest tests/ -v
  or: python tests/test_signal_detection.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from src.signal_detection import prr, ror, ebgm, chi_squared, detect_signal


def approx(a, b, tol=0.02):
    return abs(a - b) <= tol * max(1, abs(b))


def test_prr_textbook():
    """PRR example from the problem brief: 50/1000 vs background 10/1000 => PRR 5."""
    # a=50 events in drug, b=950 non-events; c=10 in others, d=990
    val, lo, hi = prr(50, 950, 10, 990)
    assert approx(val, 5.0), f"PRR expected ~5.0, got {val}"
    assert lo < val < hi
    print(f"  PRR textbook: {val:.2f} [{lo:.2f}, {hi:.2f}]  OK")


def test_ror_basic():
    """ROR should be close to PRR when events are rare."""
    val, lo, hi = ror(50, 950, 10, 990)
    # ROR = (50*990)/(950*10) = 5.21
    assert approx(val, 5.21, tol=0.05), f"ROR expected ~5.21, got {val}"
    print(f"  ROR basic: {val:.2f} [{lo:.2f}, {hi:.2f}]  OK")


def test_ror_haldane_correction():
    """ROR with a zero cell should apply continuity correction, not crash."""
    val, lo, hi = ror(5, 100, 0, 200)
    assert val > 0, "ROR with zero cell should be positive after correction"
    print(f"  ROR Haldane (c=0): {val:.2f}  OK")


def test_ebgm_shrinkage():
    """EBGM should shrink a noisy small-count estimate toward 1.

    With a tiny number of events, raw PRR can be huge but EBGM05 stays low,
    which is the whole point of Bayesian shrinkage (false-positive control).
    """
    # 3 events in a small drug — raw signal looks big, EBGM05 should be modest
    raw_prr, _, _ = prr(3, 50, 2, 5000)
    eb, eb05 = ebgm(3, 50, 2, 5000)
    assert raw_prr > eb05, "EBGM05 should be below raw PRR (shrinkage)"
    assert eb05 < raw_prr, f"shrinkage failed: prr={raw_prr}, ebgm05={eb05}"
    print(f"  EBGM shrinkage: raw PRR={raw_prr:.1f} -> EBGM05={eb05:.2f}  OK")


def test_chi_squared_significant():
    """Strong association should yield large chi-squared."""
    chi2, p = chi_squared(100, 900, 20, 980)
    assert chi2 > 50, f"expected large chi2, got {chi2}"
    assert p < 0.001
    print(f"  chi2 significant: {chi2:.1f}, p={p:.2e}  OK")


def test_no_signal_when_balanced():
    """Equal proportions => PRR ~1 => no signal."""
    exposed = pd.DataFrame({"had_event": [1]*50 + [0]*950})
    control = pd.DataFrame({"had_event": [1]*50 + [0]*950})
    res = detect_signal(exposed, control, "TESTDRUG", "TEST_AE")
    assert approx(res.prr, 1.0, tol=0.1), f"expected PRR~1, got {res.prr}"
    assert not res.signal_flag, "should not flag a balanced comparison"
    print(f"  null case: PRR={res.prr:.2f}, flag={res.signal_flag}  OK")


def test_clear_signal_flags():
    """A 4x elevation with plenty of events should flag."""
    exposed = pd.DataFrame({"had_event": [1]*200 + [0]*800})
    control = pd.DataFrame({"had_event": [1]*50 + [0]*950})
    res = detect_signal(exposed, control, "TESTDRUG", "TEST_AE")
    assert res.signal_flag, f"should flag clear signal (PRR={res.prr})"
    assert res.confidence in ("strong", "moderate")
    print(f"  clear signal: PRR={res.prr:.2f}, conf={res.confidence}  OK")


def test_end_to_end_recovers_embedded_signals():
    """Integration: pipeline should recover the EFV-CNS signals we embedded."""
    data_dir = Path(__file__).parent.parent / "data"
    if not (data_dir / "patients.csv").exists():
        print("  (skipping e2e: run `python -m src.synthetic_data` first)")
        return
    from src.cohort_builder import build_cohort
    from src.signal_detection import screen_all_aes

    patients = pd.read_csv(data_dir / "patients.csv")
    exposures = pd.read_csv(data_dir / "exposures.csv", parse_dates=["start_date", "end_date"])
    aes = pd.read_csv(data_dir / "adverse_events.csv", parse_dates=["event_date"])

    cohort = build_cohort(patients, exposures, target_drug="EFV")
    results = screen_all_aes(cohort, aes, ["CNS_INSOMNIA", "CNS_DIZZY"])
    flagged = results[results.signal_flag]
    assert len(flagged) >= 1, "pipeline failed to recover embedded EFV-CNS signal"
    print(f"  e2e: recovered {len(flagged)} embedded EFV-CNS signal(s)  OK")


def run_all():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    print(f"\nRunning {len(tests)} tests...\n")
    passed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except AssertionError as e:
            print(f"  FAILED {t.__name__}: {e}")
        except Exception as e:
            print(f"  ERROR  {t.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} passed")
    return passed == len(tests)


if __name__ == "__main__":
    ok = run_all()
    sys.exit(0 if ok else 1)
