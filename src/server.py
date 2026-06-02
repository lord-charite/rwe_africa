"""
One-click API server.

A thin Flask layer over the One-click engine. Lets the web UI submit a PICOT
question and get back an evidence brief as JSON. Also exposes the push-based
signal report from the batch pipeline.

Run:
    python -m src.server
    # then open http://localhost:5001

Endpoints:
    GET  /                       -> serves the One-click web UI
    GET  /api/options            -> available drugs / outcomes / countries for the form
    POST /api/query              -> run a One-click PICOT query, return evidence brief
    GET  /api/signals            -> the latest batch signal report (push system)
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory

from .one_click import run_one_click, PICOT
from dataclasses import asdict

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
WEBUI = ROOT / "webui"

app = Flask(__name__, static_folder=str(WEBUI))

# Lazy-loaded cohort (loaded once on first request)
_CACHE = {}


def _load():
    if "patients" not in _CACHE:
        _CACHE["patients"] = pd.read_csv(DATA / "patients.csv")
        _CACHE["exposures"] = pd.read_csv(DATA / "exposures.csv", parse_dates=["start_date", "end_date"])
        _CACHE["aes"] = pd.read_csv(DATA / "adverse_events.csv", parse_dates=["event_date"])
    return _CACHE["patients"], _CACHE["exposures"], _CACHE["aes"]


DRUG_NAMES = {
    "DTG": "Dolutegravir", "EFV": "Efavirenz", "NVP": "Nevirapine",
    "TDF": "Tenofovir DF", "3TC": "Lamivudine", "FTC": "Emtricitabine",
    "LPV": "Lopinavir/r", "AZT": "Zidovudine", "INH": "Isoniazid", "RIF": "Rifampicin",
}
AE_NAMES = {
    "CNS_INSOMNIA": "CNS / insomnia", "CNS_DEPRESS": "Depression", "CNS_DIZZY": "Dizziness",
    "HEPATOTOX": "Hepatotoxicity", "NTD": "Neural tube defect", "RASH": "Drug eruption",
    "RENAL": "Acute kidney injury", "NEUROPATHY": "Peripheral neuropathy",
    "GI": "GI disorder", "ANEMIA": "Anemia",
}


@app.route("/")
def index():
    return send_from_directory(str(WEBUI), "index.html")


@app.route("/disease.html")
def disease_page():
    return send_from_directory(str(WEBUI), "disease.html")


@app.route("/api/options")
def options():
    patients, exposures, _ = _load()
    drugs = sorted(exposures.drug_code.unique().tolist())
    return jsonify({
        "drugs": [{"code": d, "name": DRUG_NAMES.get(d, d)} for d in drugs],
        "outcomes": [{"code": k, "name": v} for k, v in AE_NAMES.items()],
        "countries": sorted(patients.country.unique().tolist()),
        "metabolizers": ["all", "normal", "intermediate", "slow"],
    })


@app.route("/api/query", methods=["POST"])
def query():
    body = request.get_json(force=True)
    pop = body.get("population", {})
    # normalize "all" metabolizer -> no filter
    if pop.get("cyp2b6") in (None, "", "all"):
        pop.pop("cyp2b6", None)

    picot = PICOT(
        population=pop,
        intervention=body["intervention"],
        comparison=body.get("comparison", "ANY_OTHER"),
        outcome=body["outcome"],
        timeframe_days=int(body.get("timeframe_days", 365)),
    )
    patients, exposures, aes = _load()
    brief = run_one_click(patients, exposures, aes, picot)
    return jsonify(asdict(brief))


@app.route("/api/signals")
def signals():
    path = OUTPUT / "signal_report.json"
    if not path.exists():
        return jsonify({"error": "No signal report yet. Run `python -m src.pipeline`."}), 404
    import json
    return jsonify(json.loads(path.read_text()))


@app.route("/api/disease/<country>")
def disease_country(country):
    """Disease-state snapshot for one country (ISO-3 or 2-letter cohort code).

    Query params:
        ?live=1   try the live WHO GHO API (default: cache+bundled fallback)
    """
    from .disease_tracker import country_snapshot, COUNTRY_ISO3
    from dataclasses import asdict as _asdict
    iso3 = COUNTRY_ISO3.get(country.upper(), country.upper() if len(country) == 3 else None)
    if not iso3:
        return jsonify({"error": f"Unknown country code: {country}"}), 400
    live = request.args.get("live", "0") == "1"
    snap = country_snapshot(iso3, allow_network=live)
    return jsonify(_asdict(snap))


@app.route("/api/disease/region")
def disease_region():
    """Multi-country regional overview.

    Query params:
        ?countries=NG,KE,ZA      ISO-2 (cohort) or ISO-3 codes
        ?live=1                  try live WHO GHO
    """
    from .disease_tracker import regional_overview, COUNTRY_ISO3
    raw = request.args.get("countries", "NG,ZA,KE,UG,ET,BW,TZ")
    iso3_list = []
    for c in raw.split(","):
        c = c.strip().upper()
        iso3 = COUNTRY_ISO3.get(c, c if len(c) == 3 else None)
        if iso3:
            iso3_list.append(iso3)
    live = request.args.get("live", "0") == "1"
    return jsonify(regional_overview(iso3_list, allow_network=live))


@app.route("/api/outbreaks")
def outbreaks():
    from .disease_tracker import get_active_outbreaks
    from dataclasses import asdict as _asdict
    country = request.args.get("country")
    alerts = get_active_outbreaks(country.upper() if country else None)
    return jsonify({"alerts": [_asdict(a) for a in alerts]})


def main():
    print("One-click server starting on http://localhost:5001")
    print("(Ctrl-C to stop)")
    _load()  # warm the cache
    app.run(host="0.0.0.0", port=5001, debug=False)


if __name__ == "__main__":
    main()
