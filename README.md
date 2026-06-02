# Sentinel-Afrika

**Continuous post-market drug safety surveillance for African populations.**

Most drugs are approved on trial populations that are 80–90% European in ancestry.
The patients actually taking them across Africa carry the highest pharmacogenomic
diversity on earth — different drug-metabolizing enzyme frequencies, different
co-infection burdens, different supply-chain realities. The result is a continent
of patients on medicines whose real-world risk profile was never validated for them.

Sentinel-Afrika replaces passive adverse-event reporting (1–10% of events ever get
reported; signals take years to surface) with **automated, continuous signal
detection from real-world cohort data** — and adds three things no Western
pharmacovigilance system does:

1. **Pharmacogenomic stratification** — detects risk hiding inside metabolizer subgroups
2. **Substandard-medicine confounding** — separates "bad drug" from "bad batch"
3. **Co-infection adjustment** — stops attributing TB-drug toxicity to ARVs

> ⚠️ **This is a demonstration MVP running on synthetic data.** It embeds two
> historically real safety signals and proves the pipeline recovers them. It is
> not a medical device and is not for clinical use.

---

## Three ways to ask the data a question

Sentinel-Afrika has three complementary modes:

| | **Signal pipeline** (PUSH) | **One-click** (PULL) | **Disease state** (CONTEXT) |
|---|---|---|---|
| Who starts it | The system, on a schedule | A clinician/researcher | The dashboard, or auto-attached to a brief |
| What happens | Screens every drug–event pair, flags anomalies | Answers one specific PICOT question | Tracks national disease burden + outbreak alerts |
| Output | A ranked signal report + dashboard | A retrospective study brief | A country snapshot + regional heatmap |
| Source | The cohort | The cohort | **Public WHO data** (GHO + DON) |

### One-click

One click. One PICOT question. One retrospective observational study returned
in seconds. Built for the African context, where the patient in front of you is
very likely one the original trials never enrolled.

A clinician specifies a **PICOT** question — Population, Intervention, Comparison,
Outcome, Timeframe — and gets back an evidence brief: relative risk with CI, a
GRADE-style certainty rating, time-to-event, and explicit caveats.

```bash
# CLI: run the headline comparison (same question, two genotypes)
python run_demo.py --one-click

# Web app: the actual one-click interface
python run_demo.py --serve     # then open http://localhost:5000
```

**The result that makes the case:** ask *"In HIV patients, what is the risk of CNS
toxicity on efavirenz vs dolutegravir?"* and the answer **depends on the patient's
genotype**:

| Patient (CYP2B6) | Relative risk | Certainty |
|---|---|---|
| Normal metabolizer | 1.46 (0.95–2.23) | low — no significant difference |
| Slow metabolizer | **4.25 (3.10–5.83)** | **high — ~4× higher risk** |

CYP2B6 slow-metabolizer status has ~40% allele frequency in African populations and
was near-absent from the trials efavirenz was approved on. One-click surfaces,
at the point of care, a risk those trials averaged away.

### Disease state — public-data context

The One-click brief tells you about the patient. The disease state tracker tells you
about the population around the patient. It pulls from:

- **WHO Global Health Observatory (GHO) OData API** — 2,000+ indicators across
  194 countries (HIV prevalence, TB incidence, malaria burden, immunization
  coverage, maternal mortality). No authentication required.
- **WHO Disease Outbreak News** — active outbreak alerts (Ebola, mpox, cholera,
  Marburg) curated into a structured feed.

**Offline-first by design.** African clinical settings have intermittent
connectivity. The tracker tries fresh cache → live WHO API → stale cache →
bundled snapshot, in that order. The demo works with zero network.

The disease state has two surfaces:

1. **Standalone page** at `/disease.html` — country snapshot, trend sparklines,
   active outbreak alerts, regional heatmap.
2. **Auto-attached to One-click briefs** — a country-specific query (e.g.
   *"EFV vs DTG in Kenya"*) automatically surfaces Kenya's HIV/TB/malaria
   trends and any active outbreaks alongside the risk estimate. The brief tells
   you what's happening to the patient *and* what's happening to the disease
   around them.

---

## What it does

```
 ┌─────────────┐   ┌──────────────┐   ┌─────────────────┐   ┌───────────────┐   ┌───────────┐
 │ Data feed   │ → │ Cohort       │ → │ Disproportion-  │ → │ Africa-specific│ → │ Signal    │
 │ (DHIS2 /    │   │ builder +    │   │ ality stats     │   │ layers: pgx,   │   │ report +  │
 │ PEPFAR /    │   │ matched      │   │ PRR·ROR·EBGM    │   │ substandard,   │   │ dashboard │
 │ EHR / CSV)  │   │ controls     │   │ + Fisher + KM   │   │ co-infection   │   │           │
 └─────────────┘   └──────────────┘   └─────────────────┘   └───────────────┘   └───────────┘
```

### The two embedded signals it recovers

| Signal | Real-world basis | What the MVP shows |
|---|---|---|
| **Dolutegravir → neural tube defects** | Tsepamo study, Botswana 2018 | Rare-but-extreme signal (PRR ≈ 5) caught via Fisher exact, which chi-squared alone misses |
| **Efavirenz → CNS toxicity, by CYP2B6 status** | CYP2B6\*6 slow-metabolizer, ~40% allele freq in African populations | Pooled signal looks "moderate"; stratification reveals slow metabolizers carry a **strong 4–5× signal** while normal metabolizers show none |

The efavirenz case is the whole thesis in one result: **a population-level number
masks a high-risk genetic subgroup** — exactly the failure mode of a trial with no
African representation.

---

## Quick start

```bash
git clone https://github.com/<your-username>/sentinel-afrika.git
cd sentinel-afrika
pip install -r requirements.txt

# Generate synthetic data + run the full detection pipeline
python run_demo.py

# Run the tests (validates the stats against textbook values)
python tests/test_signal_detection.py

# View the dashboard (serve locally so it can load the JSON report)
python -m http.server 8000
# then open http://localhost:8000/dashboard/
```

Expected output: **4 signals flagged** out of 11 drug–AE pairs screened, including
both embedded signals, with the CYP2B6 gradient visible in the dashboard.

---

## Repository layout

```
sentinel-afrika/
├── run_demo.py                 # one-command entry point (pipeline / one-click / serve)
├── requirements.txt
├── src/
│   ├── synthetic_data.py       # generates the synthetic African HIV/ARV cohort
│   ├── cohort_builder.py       # drug-exposed cohorts + matched controls
│   ├── signal_detection.py     # PRR · ROR · EBGM · chi² · Fisher exact
│   ├── one_click.py            # on-demand PICOT evidence engine (One-click PULL)
│   ├── disease_tracker.py      # WHO GHO + DON public data layer          ← public context
│   ├── server.py               # Flask API serving the One-click + disease pages
│   ├── pgx_stratification.py   # CYP2B6 / NAT2 / CYP2C19 stratification   ← Africa edge
│   ├── confounders.py          # substandard-medicine + co-infection adjustment
│   ├── temporal_analysis.py    # Kaplan-Meier + log-rank (from scratch)
│   └── pipeline.py             # orchestrates the PUSH pipeline → signal_report.json
├── tests/
│   ├── test_signal_detection.py
│   ├── test_one_click.py
│   └── test_disease_tracker.py
├── webui/
│   ├── index.html              # the One-click clinician interface
│   └── disease.html            # the disease state tracker page
├── cache/
│   └── public_data/            # offline cache of WHO GHO fetches
├── dashboard/
│   └── index.html              # the PUSH signal dashboard
└── docs/
    ├── METHODS.md              # the statistics, explained
    └── ROADMAP.md              # synthetic MVP → real deployment
```

---

## The statistics (one paragraph)

Three standard disproportionality measures sit at the core, the same ones the FDA,
EMA and WHO use. **PRR** (proportional reporting ratio) compares how often an
adverse event occurs in drug-exposed patients vs everyone else. **ROR** (reporting
odds ratio) is the odds-ratio variant, more stable for rare events. **EBGM**
(empirical Bayes geometric mean) applies Bayesian shrinkage so a drug with only a
handful of events doesn't trigger a false alarm. We add **Fisher's exact test** for
rare-but-serious events (where chi-squared under-weights small counts) and
**Kaplan-Meier** time-to-event so you know *when* a risk emerges after initiation,
not just *that* it does. Full detail in [`docs/METHODS.md`](docs/METHODS.md).

One deliberate design choice worth calling out: classical signal thresholds
(`PRR ≥ 2`) were calibrated for sparse FAERS spontaneous reports. At EHR/cohort
scale the denominators are dense, so we re-tune thresholds and lean on χ² and
Fisher for significance — see the comments in `signal_detection.py`.

---

## From synthetic to real

This MVP is the engine. Pointing it at real data is a data-access and governance
problem, not a code problem. The realistic path — Wellcome/Gates funding, DHIS2 and
PEPFAR feeds, H3Africa genotypes, on-continent compute for data sovereignty, and
positioning with the new African Medicines Agency rather than against an entrenched
regulator — is laid out in [`docs/ROADMAP.md`](docs/ROADMAP.md).

---

## Disclaimer

Synthetic data only. Not a medical device. Not validated for clinical or regulatory
use. Any real signal requires epidemiological review and confirmatory study before
action. See `LICENSE`.
