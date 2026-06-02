"""
Tests for the disease state tracker.

Validates:
  * Offline fallback works (no network needed for the demo)
  * Country snapshot has the right shape and computed trends
  * Multi-country regional overview pivot
  * One-click briefs get disease_context attached when country is in PICOT

Run:  python tests/test_disease_tracker.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.disease_tracker import (
    country_snapshot, regional_overview, get_active_outbreaks,
    _series_from_bundle, get_series, COUNTRY_ISO3, INDICATORS,
)


def test_bundled_snapshot_has_data():
    """Bundled fallback must cover the headline indicators for major countries."""
    for iso3 in ("NGA", "ZAF", "KEN", "UGA"):
        s = _series_from_bundle("HIV_0000000001", iso3)
        assert s is not None, f"no bundled HIV data for {iso3}"
        assert s.latest_value is not None
    print(f"  bundled snapshots present for 4 countries  OK")


def test_country_snapshot_offline():
    """Offline snapshot must succeed (no network call) and compute trends."""
    snap = country_snapshot("KEN", allow_network=False)
    assert snap.country == "KEN"
    assert snap.country_name == "Kenya"
    assert len(snap.indicators) >= 3, "should return multiple indicators"
    # At least one indicator should have a computed trend
    trends = [i["trend_5yr"] for i in snap.indicators if i["trend_5yr"]]
    assert len(trends) >= 1
    print(f"  Kenya offline snapshot: {len(snap.indicators)} indicators, "
          f"summary='{snap.summary[:60]}...'  OK")


def test_trend_direction_is_correct():
    """Kenya HIV prevalence is declining in our bundle — must be marked 'falling'."""
    snap = country_snapshot("KEN", allow_network=False)
    hiv = [i for i in snap.indicators if i["disease"] == "HIV"]
    assert hiv, "no HIV indicator returned"
    assert hiv[0]["trend_5yr"] == "falling", f"expected falling, got {hiv[0]['trend_5yr']}"
    assert hiv[0]["trend_pct"] < 0
    print(f"  Kenya HIV trend correctly marked falling ({hiv[0]['trend_pct']}%)  OK")


def test_regional_overview_pivot():
    """Multi-country overview returns rows for every (country, indicator) pair."""
    countries = ["NGA", "ZAF", "KEN"]
    out = regional_overview(countries, allow_network=False)
    assert "rows" in out and len(out["rows"]) > 0
    seen_countries = {r["country"] for r in out["rows"]}
    assert seen_countries == set(countries), f"missing countries: {set(countries) - seen_countries}"
    print(f"  regional overview: {len(out['rows'])} rows across {len(seen_countries)} countries  OK")


def test_outbreak_alerts_filter_by_country():
    all_alerts = get_active_outbreaks()
    assert len(all_alerts) > 0, "should have bundled outbreaks"
    drc = get_active_outbreaks("COD")
    assert all(a.country == "COD" for a in drc)
    print(f"  outbreaks: {len(all_alerts)} total, {len(drc)} for DRC  OK")


def test_one_click_attaches_disease_context():
    """When a One-click query specifies a country, the brief should include
    the public-data disease context for that country."""
    import pandas as pd
    from src.one_click import run_one_click, PICOT

    data_dir = Path(__file__).parent.parent / "data"
    if not (data_dir / "patients.csv").exists():
        print("  (skipping: needs cohort data)")
        return
    patients = pd.read_csv(data_dir / "patients.csv")
    exposures = pd.read_csv(data_dir / "exposures.csv", parse_dates=["start_date", "end_date"])
    aes = pd.read_csv(data_dir / "adverse_events.csv", parse_dates=["event_date"])

    b = run_one_click(patients, exposures, aes, PICOT(
        population={"condition": "HIV", "country": ["KE"]},
        intervention="EFV", comparison="DTG", outcome="CNS_INSOMNIA",
    ))
    assert b.disease_context, "brief should have disease_context for country-specific query"
    assert b.disease_context["country"] == "Kenya"
    assert len(b.disease_context["indicators"]) > 0
    print(f"  brief attached Kenya context: {b.disease_context['summary'][:50]}...  OK")


def test_no_disease_context_when_no_country():
    """A pooled (no-country) query should not attach disease context."""
    import pandas as pd
    from src.one_click import run_one_click, PICOT

    data_dir = Path(__file__).parent.parent / "data"
    if not (data_dir / "patients.csv").exists():
        print("  (skipping: needs cohort data)")
        return
    patients = pd.read_csv(data_dir / "patients.csv")
    exposures = pd.read_csv(data_dir / "exposures.csv", parse_dates=["start_date", "end_date"])
    aes = pd.read_csv(data_dir / "adverse_events.csv", parse_dates=["event_date"])

    b = run_one_click(patients, exposures, aes, PICOT(
        population={"condition": "HIV"},  # no country
        intervention="EFV", comparison="DTG", outcome="CNS_INSOMNIA",
    ))
    assert not b.disease_context, "no country -> no disease context"
    print(f"  pooled query correctly has no disease_context  OK")


def run_all():
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    print(f"\nRunning {len(tests)} disease-tracker tests...\n")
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
