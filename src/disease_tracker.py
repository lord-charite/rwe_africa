"""
Disease state tracker — public real-world data layer.

Pulls disease-burden indicators and outbreak alerts from public sources and
caches them locally. Designed for the intermittent-connectivity reality of
many African clinical settings:

  1. Try the on-disk cache first (always works, never blocks the UI).
  2. If the cache is stale (>24h), try to refresh from the network.
  3. If the network fails or there is no network at all, fall back to a small
     bundled snapshot so the demo still tells a coherent story.

Sources
-------
  * WHO Global Health Observatory (GHO) OData API
        https://ghoapi.azureedge.net/api/
        2,000+ indicators across 194 countries, no auth.
  * WHO Disease Outbreak News (DON)
        Bundled snapshot in this MVP; production deployment would parse the
        official DON RSS/JSON feed.

This module deliberately has zero hard dependencies on the cohort — it
operates entirely on public data. The One-click engine and signal pipeline import
from it to enrich their output with population-level context.
"""
from __future__ import annotations
import json
import time
import urllib.request
import urllib.parse
import urllib.error
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from typing import Optional

CACHE_DIR = Path(__file__).parent.parent / "cache" / "public_data"
CACHE_TTL_HOURS = 24

# WHO GHO OData base
WHO_GHO_BASE = "https://ghoapi.azureedge.net/api"

# ----------------------------------------------------------------------
# African country code mapping: our 2-letter cohort code -> ISO-3 used by WHO
# ----------------------------------------------------------------------
COUNTRY_ISO3 = {
    "NG": "NGA", "ZA": "ZAF", "KE": "KEN", "UG": "UGA",
    "ET": "ETH", "BW": "BWA", "TZ": "TZA",
    # Extended set for production use
    "DRC": "COD", "GH": "GHA", "RW": "RWA", "SN": "SEN", "ZM": "ZMB",
    "MW": "MWI", "MZ": "MOZ", "AO": "AGO", "CM": "CMR", "CI": "CIV",
}

COUNTRY_NAMES = {
    "NGA": "Nigeria", "ZAF": "South Africa", "KEN": "Kenya", "UGA": "Uganda",
    "ETH": "Ethiopia", "BWA": "Botswana", "TZA": "Tanzania", "COD": "DR Congo",
    "GHA": "Ghana", "RWA": "Rwanda", "SEN": "Senegal", "ZMB": "Zambia",
    "MWI": "Malawi", "MOZ": "Mozambique", "AGO": "Angola", "CMR": "Cameroon",
    "CIV": "Côte d'Ivoire",
}

# ----------------------------------------------------------------------
# Curated indicator set: the ones a clinician actually wants for HIV/TB/malaria
# context. WHO GHO has 2000+ indicators; this is the relevant slice.
# ----------------------------------------------------------------------
INDICATORS = {
    # HIV
    "HIV_0000000001": {"name": "Prevalence of HIV among adults aged 15 to 49 (%)",
                       "disease": "HIV", "kind": "prevalence", "unit": "%"},
    "HIV_ARTCOVERAGE":{"name": "Antiretroviral therapy coverage (% of people living with HIV)",
                       "disease": "HIV", "kind": "coverage", "unit": "%"},
    # Tuberculosis
    "MDG_0000000020": {"name": "Tuberculosis incidence (per 100 000 population)",
                       "disease": "TB",  "kind": "incidence",  "unit": "per 100k"},
    "TB_e_inc_tbhiv_100k": {"name": "Incidence of TB-HIV co-infection (per 100 000)",
                       "disease": "TB",  "kind": "incidence",  "unit": "per 100k"},
    # Malaria
    "MALARIA002": {"name": "Estimated number of malaria cases",
                   "disease": "Malaria", "kind": "burden", "unit": "cases"},
    "MALARIA_EST_DEATHS": {"name": "Estimated malaria deaths",
                   "disease": "Malaria", "kind": "mortality", "unit": "deaths"},
    # Maternal / immunization
    "MDG_0000000026": {"name": "Maternal mortality ratio (per 100 000 live births)",
                       "disease": "MaternalHealth", "kind": "mortality", "unit": "per 100k"},
    "WHS4_544":   {"name": "Diphtheria-tetanus-pertussis (DTP3) immunization coverage (%)",
                   "disease": "Immunization", "kind": "coverage", "unit": "%"},
}


# ----------------------------------------------------------------------
# Data classes
# ----------------------------------------------------------------------

@dataclass
class IndicatorPoint:
    country: str        # ISO-3
    country_name: str
    year: int
    value: float
    indicator_code: str
    indicator_name: str
    disease: str

@dataclass
class IndicatorSeries:
    indicator_code: str
    indicator_name: str
    disease: str
    unit: str
    country: str
    country_name: str
    points: list[IndicatorPoint] = field(default_factory=list)
    latest_year: Optional[int] = None
    latest_value: Optional[float] = None
    trend_5yr: Optional[str] = None      # "rising", "falling", "stable"
    trend_pct: Optional[float] = None    # % change over the trend window
    source: str = "WHO GHO"

@dataclass
class OutbreakAlert:
    disease: str
    country: str
    country_name: str
    severity: str          # "high" | "moderate" | "low"
    cases: Optional[int]
    deaths: Optional[int]
    date_reported: str     # ISO date
    headline: str
    source_url: str = ""


# ----------------------------------------------------------------------
# Cache helpers
# ----------------------------------------------------------------------

def _cache_path(key: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{key}.json"


def _cache_read(key: str, max_age_hours: int = CACHE_TTL_HOURS) -> Optional[dict]:
    p = _cache_path(key)
    if not p.exists():
        return None
    age_hours = (time.time() - p.stat().st_mtime) / 3600
    if age_hours > max_age_hours:
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _cache_write(key: str, data: dict) -> None:
    _cache_path(key).write_text(json.dumps(data))


def _fetch_json(url: str, timeout: float = 8.0) -> Optional[dict]:
    """Fetch JSON. Returns None on any error (caller falls back to cache/bundle)."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Sentinel-Afrika/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, json.JSONDecodeError):
        return None


# ----------------------------------------------------------------------
# WHO GHO indicator fetching
# ----------------------------------------------------------------------

def fetch_indicator(
    indicator_code: str,
    country_iso3: Optional[str] = None,
    use_cache: bool = True,
) -> Optional[dict]:
    """
    Fetch one GHO indicator. Returns the raw OData response or None.

    URL pattern (OData v4):
        https://ghoapi.azureedge.net/api/{INDICATOR}
        ?$filter=SpatialDim eq 'NGA'
    """
    cache_key = f"gho_{indicator_code}_{country_iso3 or 'all'}"
    if use_cache:
        cached = _cache_read(cache_key)
        if cached is not None:
            return cached

    url = f"{WHO_GHO_BASE}/{indicator_code}"
    if country_iso3:
        params = {"$filter": f"SpatialDim eq '{country_iso3}'"}
        url += "?" + urllib.parse.urlencode(params)

    data = _fetch_json(url)
    if data is not None:
        _cache_write(cache_key, data)
    return data


def parse_indicator_series(
    raw: dict,
    indicator_code: str,
    country_iso3: str,
) -> Optional[IndicatorSeries]:
    """Convert raw GHO response into an IndicatorSeries with computed trend."""
    if not raw or "value" not in raw:
        return None
    meta = INDICATORS.get(indicator_code, {"name": indicator_code, "disease": "Other", "unit": ""})
    points = []
    for row in raw.get("value", []):
        # GHO returns SpatialDim, TimeDim, NumericValue
        if row.get("SpatialDim") != country_iso3:
            continue
        # Skip subgroups when an aggregate row exists; Dim1 holds sex/age
        # For prevalence-style indicators we prefer 'BTSX' (both sexes) when present
        dim1 = row.get("Dim1") or ""
        if dim1 and dim1 not in ("SEX_BTSX", "BTSX", ""):
            continue
        year = row.get("TimeDim")
        val = row.get("NumericValue")
        if year is None or val is None:
            continue
        points.append(IndicatorPoint(
            country=country_iso3,
            country_name=COUNTRY_NAMES.get(country_iso3, country_iso3),
            year=int(year), value=float(val),
            indicator_code=indicator_code,
            indicator_name=meta["name"],
            disease=meta["disease"],
        ))
    if not points:
        return None
    points.sort(key=lambda p: p.year)
    latest = points[-1]
    series = IndicatorSeries(
        indicator_code=indicator_code,
        indicator_name=meta["name"],
        disease=meta["disease"],
        unit=meta["unit"],
        country=country_iso3,
        country_name=COUNTRY_NAMES.get(country_iso3, country_iso3),
        points=points,
        latest_year=latest.year,
        latest_value=latest.value,
    )
    # 5-year trend
    five_yr_ago = [p for p in points if p.year >= latest.year - 5 and p.year < latest.year]
    if five_yr_ago:
        baseline = five_yr_ago[0].value
        if baseline > 0:
            pct = (latest.value - baseline) / baseline * 100
            series.trend_pct = round(pct, 1)
            if abs(pct) < 5:
                series.trend_5yr = "stable"
            elif pct > 0:
                series.trend_5yr = "rising"
            else:
                series.trend_5yr = "falling"
    return series


# ----------------------------------------------------------------------
# Bundled fallback snapshot (used when offline AND no cache)
# Values are real WHO GHO 2022-2023 figures for a small set of indicators.
# Replaced by the live API the moment the network is available.
# ----------------------------------------------------------------------

BUNDLED_SNAPSHOT = {
    # HIV prevalence (% adults 15-49)
    "HIV_0000000001": {
        "NGA":[(2018,1.3),(2019,1.3),(2020,1.3),(2021,1.3),(2022,1.3)],
        "ZAF":[(2018,18.9),(2019,19.0),(2020,19.1),(2021,19.1),(2022,19.0)],
        "KEN":[(2018,4.7),(2019,4.5),(2020,4.3),(2021,4.2),(2022,4.0)],
        "UGA":[(2018,5.9),(2019,5.7),(2020,5.5),(2021,5.4),(2022,5.2)],
        "BWA":[(2018,20.3),(2019,20.5),(2020,20.7),(2021,20.8),(2022,20.7)],
        "ETH":[(2018,0.9),(2019,0.9),(2020,0.8),(2021,0.8),(2022,0.8)],
        "TZA":[(2018,4.6),(2019,4.5),(2020,4.5),(2021,4.4),(2022,4.3)],
    },
    # TB incidence (per 100k)
    "MDG_0000000020": {
        "NGA":[(2018,219),(2019,222),(2020,219),(2021,219),(2022,219)],
        "ZAF":[(2018,520),(2019,500),(2020,490),(2021,468),(2022,427)],
        "KEN":[(2018,259),(2019,251),(2020,250),(2021,259),(2022,251)],
        "UGA":[(2018,200),(2019,198),(2020,200),(2021,199),(2022,198)],
        "BWA":[(2018,275),(2019,271),(2020,270),(2021,275),(2022,253)],
        "ETH":[(2018,151),(2019,145),(2020,135),(2021,132),(2022,126)],
        "TZA":[(2018,237),(2019,231),(2020,229),(2021,222),(2022,208)],
    },
    # Malaria estimated cases (a country-scale number)
    "MALARIA002": {
        "NGA":[(2018,55_000_000),(2019,57_000_000),(2020,60_000_000),(2021,68_000_000),(2022,68_100_000)],
        "KEN":[(2018,3_500_000),(2019,3_400_000),(2020,3_200_000),(2021,3_300_000),(2022,3_400_000)],
        "UGA":[(2018,12_000_000),(2019,12_500_000),(2020,12_400_000),(2021,12_700_000),(2022,12_800_000)],
        "TZA":[(2018,4_400_000),(2019,4_500_000),(2020,4_500_000),(2021,4_600_000),(2022,4_700_000)],
        "ETH":[(2018,1_500_000),(2019,1_700_000),(2020,1_900_000),(2021,2_400_000),(2022,2_600_000)],
        "ZAF":[(2018,40_000),(2019,46_000),(2020,32_000),(2021,29_000),(2022,28_000)],
        "BWA":[(2018,1_400),(2019,3_700),(2020,2_400),(2021,5_900),(2022,11_200)],
    },
    # DTP3 immunization coverage (%)
    "WHS4_544": {
        "NGA":[(2018,57),(2019,57),(2020,56),(2021,62),(2022,62)],
        "ZAF":[(2018,84),(2019,85),(2020,86),(2021,86),(2022,87)],
        "KEN":[(2018,89),(2019,89),(2020,91),(2021,91),(2022,92)],
        "UGA":[(2018,93),(2019,94),(2020,89),(2021,94),(2022,94)],
        "ETH":[(2018,73),(2019,76),(2020,77),(2021,80),(2022,79)],
        "BWA":[(2018,95),(2019,95),(2020,94),(2021,94),(2022,94)],
        "TZA":[(2018,97),(2019,98),(2020,98),(2021,97),(2022,97)],
    },
}


def _series_from_bundle(indicator_code: str, country_iso3: str) -> Optional[IndicatorSeries]:
    bundle = BUNDLED_SNAPSHOT.get(indicator_code, {}).get(country_iso3)
    if not bundle:
        return None
    meta = INDICATORS.get(indicator_code, {"name": indicator_code, "disease": "Other", "unit": ""})
    points = [IndicatorPoint(
        country=country_iso3, country_name=COUNTRY_NAMES.get(country_iso3, country_iso3),
        year=y, value=v, indicator_code=indicator_code,
        indicator_name=meta["name"], disease=meta["disease"],
    ) for y, v in bundle]
    latest = points[-1]
    series = IndicatorSeries(
        indicator_code=indicator_code, indicator_name=meta["name"],
        disease=meta["disease"], unit=meta["unit"],
        country=country_iso3, country_name=COUNTRY_NAMES.get(country_iso3, country_iso3),
        points=points, latest_year=latest.year, latest_value=latest.value,
        source="WHO GHO (bundled snapshot)",
    )
    if len(points) >= 2:
        baseline = points[0].value
        if baseline > 0:
            pct = (latest.value - baseline) / baseline * 100
            series.trend_pct = round(pct, 1)
            if abs(pct) < 5:
                series.trend_5yr = "stable"
            elif pct > 0:
                series.trend_5yr = "rising"
            else:
                series.trend_5yr = "falling"
    return series


def get_series(
    indicator_code: str,
    country_iso3: str,
    allow_network: bool = True,
) -> Optional[IndicatorSeries]:
    """
    Get a clean IndicatorSeries. Resolution order:
      1. Fresh cache (<24h)
      2. Live API (if allow_network)
      3. Stale cache (any age)
      4. Bundled snapshot
    """
    # 1. Fresh cache
    if allow_network:
        raw = fetch_indicator(indicator_code, country_iso3, use_cache=True)
        if raw:
            s = parse_indicator_series(raw, indicator_code, country_iso3)
            if s and s.points:
                return s
    # 2. Stale cache
    stale = _cache_read(f"gho_{indicator_code}_{country_iso3}", max_age_hours=24 * 365)
    if stale:
        s = parse_indicator_series(stale, indicator_code, country_iso3)
        if s and s.points:
            s.source = "WHO GHO (stale cache)"
            return s
    # 3. Bundled fallback
    return _series_from_bundle(indicator_code, country_iso3)


# ----------------------------------------------------------------------
# Outbreak alerts (bundled curated snapshot; production hooks DON RSS)
# ----------------------------------------------------------------------

BUNDLED_OUTBREAKS = [
    OutbreakAlert(disease="Ebola (Bundibugyo)", country="COD", country_name="DR Congo",
                  severity="high", cases=1011, deaths=233,
                  date_reported="2026-05-26",
                  headline="WHO declared PHEIC. 105 confirmed + 906 suspected cases across Ituri, Nord-Kivu, Sud-Kivu.",
                  source_url="https://www.who.int/emergencies/disease-outbreak-news"),
    OutbreakAlert(disease="Ebola (Bundibugyo)", country="UGA", country_name="Uganda",
                  severity="high", cases=7, deaths=1,
                  date_reported="2026-05-26",
                  headline="7 confirmed cases in Kampala (5 linked to DRC index cases).",
                  source_url="https://www.who.int/emergencies/disease-outbreak-news"),
    OutbreakAlert(disease="Cholera", country="ZMB", country_name="Zambia",
                  severity="moderate", cases=None, deaths=None,
                  date_reported="2025-12-01",
                  headline="Active cholera transmission ongoing in multiple districts.",
                  source_url="https://www.afro.who.int/health-topics/cholera"),
    OutbreakAlert(disease="Mpox", country="COD", country_name="DR Congo",
                  severity="high", cases=None, deaths=None,
                  date_reported="2025-08-14",
                  headline="Ongoing mpox clade I outbreak; WHO PHEIC.",
                  source_url="https://www.who.int/emergencies/disease-outbreak-news"),
    OutbreakAlert(disease="Marburg", country="TZA", country_name="Tanzania",
                  severity="moderate", cases=None, deaths=None,
                  date_reported="2025-01-20",
                  headline="Cluster contained in Kagera region.",
                  source_url="https://www.who.int/emergencies/disease-outbreak-news"),
]


def get_active_outbreaks(country_iso3: Optional[str] = None) -> list[OutbreakAlert]:
    """Return active outbreak alerts, optionally filtered by country."""
    alerts = BUNDLED_OUTBREAKS
    if country_iso3:
        alerts = [a for a in alerts if a.country == country_iso3]
    return alerts


# ----------------------------------------------------------------------
# Country snapshot — the thing you'd put on a clinician's screen
# ----------------------------------------------------------------------

@dataclass
class CountrySnapshot:
    country: str
    country_name: str
    generated_at: str
    indicators: list[dict]      # serialized IndicatorSeries (latest values + trend)
    outbreaks: list[dict]
    summary: str

def country_snapshot(country_iso3: str, allow_network: bool = True) -> CountrySnapshot:
    """Build the full disease-state snapshot for one country."""
    series_list = []
    for code in INDICATORS:
        s = get_series(code, country_iso3, allow_network=allow_network)
        if s is None:
            continue
        # Trim points to the last 8 years for the UI
        recent = s.points[-8:]
        series_list.append({
            "indicator_code": s.indicator_code,
            "indicator_name": s.indicator_name,
            "disease": s.disease,
            "unit": s.unit,
            "latest_year": s.latest_year,
            "latest_value": s.latest_value,
            "trend_5yr": s.trend_5yr,
            "trend_pct": s.trend_pct,
            "points": [{"year": p.year, "value": p.value} for p in recent],
            "source": s.source,
        })
    outbreaks = [asdict(a) for a in get_active_outbreaks(country_iso3)]

    # Plain-language summary
    summary_bits = []
    for s in series_list:
        if s["trend_5yr"] == "rising" and s["disease"] in ("Malaria", "TB", "HIV"):
            summary_bits.append(f"{s['disease']} {s['unit']} rising ({s['trend_pct']:+.0f}% over 5y)")
        elif s["trend_5yr"] == "falling" and s["disease"] in ("Malaria", "TB", "HIV"):
            summary_bits.append(f"{s['disease']} {s['unit']} declining ({s['trend_pct']:+.0f}% over 5y)")
    if outbreaks:
        summary_bits.append(f"{len(outbreaks)} active outbreak alert(s)")
    summary = "; ".join(summary_bits) or "No significant changes detected."

    return CountrySnapshot(
        country=country_iso3,
        country_name=COUNTRY_NAMES.get(country_iso3, country_iso3),
        generated_at=datetime.now().isoformat(timespec="seconds"),
        indicators=series_list,
        outbreaks=outbreaks,
        summary=summary,
    )


def regional_overview(country_iso3_list: list[str], allow_network: bool = True) -> dict:
    """Multi-country comparison for a single indicator family.

    Returns latest values for each country across the curated indicator set —
    useful for the dashboard's regional heatmap.
    """
    rows = []
    for iso3 in country_iso3_list:
        snap = country_snapshot(iso3, allow_network=allow_network)
        for ind in snap.indicators:
            rows.append({
                "country": iso3,
                "country_name": COUNTRY_NAMES.get(iso3, iso3),
                "indicator_code": ind["indicator_code"],
                "indicator_name": ind["indicator_name"],
                "disease": ind["disease"],
                "latest_year": ind["latest_year"],
                "latest_value": ind["latest_value"],
                "trend_5yr": ind["trend_5yr"],
            })
    return {"rows": rows, "countries": country_iso3_list, "generated_at": datetime.now().isoformat()}
