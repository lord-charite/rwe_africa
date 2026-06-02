# Methods

This document explains the statistics behind Sentinel-Afrika in plain terms,
then in precise terms. None of the math is novel — that's the point. The
contribution is applying well-established pharmacovigilance methods to better
data sources (real-world African cohorts + genotype) than spontaneous reports.

## The 2×2 table

Every disproportionality measure starts from the same contingency table:

|                     | Adverse event of interest | All other events |
|---------------------|:-------------------------:|:----------------:|
| **Target drug**     | a                         | b                |
| **Comparator drugs**| c                         | d                |

- `a` = patients on the target drug who had the event
- `b` = patients on the target drug who did not
- `c` = patients on comparator drugs who had the event
- `d` = patients on comparator drugs who did not

## PRR — Proportional Reporting Ratio

> "Does this event happen disproportionately often in patients on this drug?"

```
PRR = [a / (a+b)] / [c / (c+d)]
```

Example from the project brief: if a drug has 50 liver-failure events per 1,000
exposed and the background is 10 per 1,000, PRR = 5. Something's off.

95% CI via the log-normal approximation; we apply a Haldane–Anscombe `+0.5`
continuity correction when a cell is zero so that strong signals with `c = 0`
(often the *most* striking) don't get silently zeroed out.

**Conventional flag:** `PRR ≥ 2` and `χ² ≥ 4` and `a ≥ 3`.

## ROR — Reporting Odds Ratio

> Same intuition, odds-ratio arithmetic. More stable when counts are small.

```
ROR = (a·d) / (b·c)
```

Used in case-control-style logic. We apply the continuity correction whenever any
cell is zero.

## EBGM — Empirical Bayes Geometric Mean (Gamma-Poisson Shrinker)

> "Don't let a drug with 3 events trigger an alarm just because 3-vs-0 looks scary."

PRR and ROR are noisy for rare drugs or rare events. EBGM puts a gamma prior on the
relative reporting rate and reports the **posterior**, which *shrinks* uncertain
estimates toward the no-association baseline. We report:

- **EBGM** — posterior mean of the relative rate
- **EBGM05** — lower 5% bound of the posterior (the conservative number you alert on)

```
expected      = (a+b)(a+c) / N
posterior     = Gamma(α + a, β + expected)         # α = β = 0.5
EBGM          = (α + a) / (β + expected)
EBGM05        = Gamma.ppf(0.05, α + a, 1/(β + expected))
```

This is the single-component simplification of DuMouchel's GPS (the same approach the
`openEBGM` R package uses in its basic mode). It is defensible for an MVP; a
production system would fit the full two-component mixture prior.

**Why it matters (tested):** a noisy signal of 3 events that yields a raw PRR of ~140
shrinks to an EBGM05 of ~2 — see `tests/test_signal_detection.py::test_ebgm_shrinkage`.

## Fisher's exact test — for rare but serious events

χ² under-weights very small counts, which is dangerous precisely for the serious,
rare events you most want to catch (the dolutegravir–NTD signal is 10 events). We add
Fisher's exact (one-sided, "greater") so a rare-but-extreme signal can still flag.

## Kaplan-Meier time-to-event

Disproportionality tells you *whether*; survival analysis tells you *when*. We
compute, for each exposed patient, days from first exposure to event (or to
censoring), then estimate the KM cumulative-risk curve and a two-sample log-rank
test. Both are implemented from scratch (`src/temporal_analysis.py`) — no `lifelines`
dependency for the MVP. This is the layer that genuinely beats FAERS, whose temporal
resolution is close to useless.

## Signal classification

We grade each flagged signal `strong / moderate / weak` rather than a bare
yes/no. The thresholds (`src/signal_detection.py::classify_signal`) are tuned for
**real-world data**, not spontaneous reports:

- Classical `PRR ≥ 2` exists because FAERS counts are sparse and noisy.
- At EHR/cohort scale, denominators are dense; a `PRR = 1.6` with `χ² = 90` is a real
  signal, not noise.
- So we combine effect size (PRR and its CI), statistical evidence (χ² for common
  events, Fisher for rare ones), and a minimum event count (`a ≥ 3` or `≥ 5`).

## Pharmacogenomic stratification (the Africa-specific layer)

The same `detect_signal` routine is run **within each metabolizer stratum**
(`src/pgx_stratification.py`). The interesting output is the *contrast*: a pooled
signal that's only moderate can decompose into "no signal in normal metabolizers,
strong signal in slow metabolizers." That gradient is the molecular fingerprint of a
risk that a non-African trial population would have averaged away.

Curated variant→drug map covers CYP2B6 (efavirenz, nevirapine), CYP2C19 (lopinavir),
and NAT2 (isoniazid) — all with high-impact allele frequencies in African
populations per CPIC/PharmGKB and H3Africa data.

## Confounder handling

- **Substandard medicines:** run the signal separately in patients who received a
  flagged (substandard) dispensation vs quality-assured only. A true drug signal
  appears in both; a signal only in the substandard subset is a *supply-chain
  artifact* → alert procurement, not regulators.
- **HIV/TB co-infection:** stratify hepatotoxicity/neuropathy signals by TB status so
  isoniazid/rifampicin toxicity isn't misattributed to ARVs.
- **Traditional/herbal co-medication:** generally unrecorded; flagged as
  unobserved confounding in the report rather than silently ignored.

## References

- Bate A, Evans SJW. *Quantitative signal detection using spontaneous ADR
  reporting.* Pharmacoepidemiol Drug Saf. 2009;18:427–436.
- DuMouchel W. *Bayesian data mining in large frequency tables.* Am Stat. 1999.
- Zash R et al. *Neural-tube defects and antiretroviral treatment regimens in
  Botswana (Tsepamo).* N Engl J Med. 2019.
- CPIC guideline for efavirenz and CYP2B6.
