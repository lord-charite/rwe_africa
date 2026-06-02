# Roadmap: synthetic MVP → real deployment

The code in this repo is the detection engine. It works today on synthetic data.
Turning it into a real system is overwhelmingly a **data-access, governance, and
trust** problem — not a coding one. This document is the honest path.

## Phase 0 — what's done (this repo)
- ✅ End-to-end pipeline on synthetic African HIV/ARV cohort
- ✅ PRR / ROR / EBGM / Fisher / Kaplan-Meier, validated by tests
- ✅ Pharmacogenomic stratification (CYP2B6) demonstrating subgroup-masking
- ✅ Substandard-medicine + co-infection confounder layers
- ✅ Dashboard

## Phase 1 — validate against public real data (months 0–3)
Swap the synthetic loader for real public sources. The pipeline's interfaces
(`patients`, `exposures`, `adverse_events` data frames) are designed so only the
ingestion layer changes.

| Source | What it gives | Access |
|---|---|---|
| WHO VigiBase / VigiLyze | Real African spontaneous reports — your benchmark | Query access |
| DHIS2 (40+ countries) | Routine aggregate health data — your FAERS-equivalent | Country agreements |
| MIMIC-IV | De-identified EHR (not African, but for pipeline validation) | Free, credentialed |

**Goal of this phase:** reproduce a *known* signal (e.g. efavirenz CNS) from real
data and show you'd have flagged it earlier than it surfaced in VigiBase.

## Phase 2 — first real cohort partnership (months 3–9)
The natural entry point is HIV/ARV data, because the cohorts already exist and the
safety questions are live (dolutegravir in pregnancy, DTG+TB, DTG+malaria drugs).

- **PEPFAR / IeDEA** longitudinal ARV cohorts
- **AHRI** (KwaZulu-Natal) deep cohort, HIV/TB heavy
- **H3Africa / AWI-Gen** for the genotype layer that powers pgx stratification

Governance is the gate here, not the math:
- HIPAA-equivalent de-identification (Safe Harbor / Expert Determination)
- IRB / ethics approval and data-use agreements per source
- **Data sovereignty:** on-continent or in-country compute. An "extract African
  data, analyze it abroad" model will (rightly) face resistance. Build for
  federated / in-place analysis from the start.

## Phase 3 — go-to-market that fits Africa (months 6–18)
Do **not** lead with Big Pharma. Lead with:

1. **Global-health funders** (Gates, Wellcome, USAID) — they fund this gap
   explicitly; a $0.5–2M grant funds runway *and* unlocks data access.
2. **WHO / UNICEF** — they procure medicines for millions; they need to know when
   something they distribute is harming people.
3. **National regulators** (NAFDAC Nigeria, SAHPRA South Africa) and the new
   **African Medicines Agency (AMA)** — position as capacity-building infrastructure
   for an institution being built from scratch, not a vendor selling to an
   entrenched regulator.

*Then* pharma — but the pitch is "understand how your drug performs in the
population carrying the highest burden of the disease you treat," increasingly
needed for WHO prequalification and access deals.

## Phase 4 — productionize the engine
- Replace the from-scratch KM with `lifelines`; add Cox PH for covariate adjustment
- Full two-component GPS (DuMouchel) for EBGM
- Propensity-score matching with diagnostics (current matching is frequency-based)
- Scheduled incremental runs (the pipeline is already structured as a batch job)
- Audit trail + signal lifecycle management (new → under review → confirmed → closed)
- Federated deployment so data never leaves the source institution

## Team you'd actually need
- African pharmacoepidemiologist (credibility + regulator relationships)
- Pharmacogeneticist (the scientific differentiator)
- DHIS2 / health-informatics engineer
- Someone with PEPFAR / global-health program experience
- Country leads for Nigeria and South Africa (relationships can't be remote)

## The honest risks
- Data-access agreements take 6–12 months — start them on day one.
- Infrastructure (power, connectivity) breaks Western architecture assumptions —
  design for intermittent connectivity.
- Data fragmentation across 10–15 systems and many countries is the real
  engineering cost, far more than the statistics.
- Grant funding cycles (12–36 months) must drive your runway planning.

## The opportunity
The US version of this is a better mousetrap. The African version is building the
trap where none exists. Harder — but it fills a void that regulators, funders, and
pharma all acknowledge, and the scientific output (first systematic
pharmacovigilance on African populations at scale) would be landmark work.
