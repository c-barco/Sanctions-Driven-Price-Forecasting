# Decision log

> This is a reconstruction of the decisions expressed by the repository as of
> 11 November 2026. It records current defaults and their rationale; it is not
> a contemporaneous historical record. Update the relevant entry when changing
> a material assumption, data source, model design, or evaluation rule.

## Current decisions

### DL-001 - Research scope and workflow

**Decision.** Use the CRISP-DM workflow to test whether daily sanctions events
and news sentiment add predictive value for next-day and next-week defence-stock
returns and commodity prices.

**Implementation.** The end-to-end pipeline creates event-study outputs and an
ablation comparison of price-only, sanctions, and (when available) sentiment
features. See [README.md](README.md) and
[run_pipeline.py](sanctions_forecasting/run_pipeline.py).

### DL-002 - Configure the analysis period outside the code

**Decision.** Use the analysis period in `config/config.yaml` (currently
1 January 2022 through 28 October 2026), with 260 calendar days of price
history before it and 20 calendar days after it.

**Rationale.** The extra history supports the event-study estimation window and
return lags; the forward buffer supports one- and five-day targets. Keeping the
period in a versioned configuration makes a future study-window change explicit.
See [config/config.yaml](config/config.yaml) and
[PIPELINE.md](sanctions_forecasting/PIPELINE.md).

### DL-003 - Keep judgement calls in one configuration file

**Decision.** Centralise the changeable period, retained instruments, Yahoo
symbols, benchmarks, and GDELT collection filters in `config/config.yaml`.
Keep event-study and modelling constants in `config.py`.

**Rationale.** This makes research choices reviewable and easy to revise without
changing pipeline logic. See [config/config.yaml](config/config.yaml).

### DL-004 - Use a fixed asset universe with market-appropriate benchmarks

**Decision.** Analyse the seven reliable instruments retained in the active
price universe:
defence instruments `LMT`, `RTX`, `NOC`, `RHM` (`RHM.DE` at Yahoo), and `ITA`;
plus commodity futures `BRENT` (`BZ=F`) and `WHEAT` (`ZW=F`). Use `SPY` for US
equities, `^STOXX50E` for `RHM`, and a
constant-mean model for commodity futures.

**Rationale.** `TTF_GAS` was removed because the configured Yahoo symbol did
not provide usable coverage. Commodity futures do not have an obvious
equity-market benchmark, while the German equity is compared with its regional market. See
[config/config.yaml](config/config.yaml) and
[event_study.py](sanctions_forecasting/src/event_study.py).

### DL-005 - Use cached adjusted-close prices and audit their quality

**Decision.** Obtain adjusted-close prices through `yfinance`, store source
prices in bronze, standardised prices/returns in silver, and a
coverage/missingness/outlier audit in gold. A cache refresh also prunes retired
instruments from the canonical price table.

**Rationale.** Cached inputs make reruns stable even if the upstream provider
changes historical data. A refresh is explicit, and the audit exposes suspect
series before modelling. See [prices.py](sanctions_forecasting/src/prices.py).

### DL-006 - Build a standardised, relevance-filtered sanctions calendar

**Decision.** Combine OFAC and EU material into one event table; retain events
relevant to the Russia or Belarus programmes and selected action categories;
exclude enforcement, neutral, and manually excluded events. Classify remaining
events as tightening, easing, or mixed and assign sector tags from configurable
keywords.

**Rationale.** The analysis is designed to focus on announcements plausibly
capable of moving the selected defence and commodity assets. See
[events.py](sanctions_forecasting/src/events.py) and
[config.py](sanctions_forecasting/config.py).

### DL-007 - Prefer legally meaningful announcement dates

**Decision.** Derive OFAC dates from the date encoded in action URLs. Date EU
events from Council press releases or Official Journal material, supported by a
curated manual calendar; optionally supplement it with configured Council pages.
Do not date EU events from the consolidated list or EU Sanctions Map.

**Rationale.** The latter sources can lag the underlying announcement or legal
act. The manual calendar also preserves source URLs and review notes. See
[sanctions_ofac.py](sanctions_forecasting/src/sanctions_ofac.py),
[sanctions_eu.py](sanctions_forecasting/src/sanctions_eu.py), and
[PIPELINE.md](sanctions_forecasting/PIPELINE.md).

### DL-008 - Prevent timing leakage using asset-specific trading calendars

**Decision.** Map an event to the first trading day on or after its date for
each asset separately. Treat OFAC and EU events as available on their stated
date by default; retain an `AFTER_CLOSE` switch for sensitivity analysis.

**Rationale.** Assets trade on different exchanges and calendars. Rolling
weekend and holiday events forward, rather than backward, avoids using
information before it would have been observable. See
[events.py](sanctions_forecasting/src/events.py) and
[config.py](sanctions_forecasting/config.py).

### DL-009 - Use an event-study design that separates anticipation and reaction

**Decision.** Estimate normal returns from trading days -120 through -20 before
each event, require at least 60 observations, and report cumulative abnormal
returns over `[-1,0]`, `[0,1]`, and `[0,5]` windows. Count same-day events only
once in summary statistics.

**Rationale.** The windows expose anticipation, immediate reaction, and roughly
one trading week, while de-duplication avoids overstating evidence from
clustered events. See [config.py](sanctions_forecasting/config.py) and
[event_study.py](sanctions_forecasting/src/event_study.py).

### DL-010 - Evaluate predictive value chronologically

**Decision.** Build features from five return lags plus sanctions variables and,
when supplied, daily GDELT news features. Forecast one- and five-day returns with a
time-ordered 70/30 train/test split and an embargo equal to the forecast horizon.
Compare each feature set with a price-only baseline.

**Rationale.** Features at day *t* must use only information available by that
day's close; a chronological split and embargo limit look-ahead leakage from
overlapping targets. GDELT's processing timestamps are converted to New York
time; after-close and non-trading-day news are moved forward before modelling.
See
[features_models.py](sanctions_forecasting/src/features_models.py) and
[config.py](sanctions_forecasting/config.py).

### DL-011 - Prioritise reproducibility and offline verification

**Decision.** Cache downloaded web material, use an identifiable user agent and
a one-second request delay, and verify core parsing, alignment, event-study, and
modelling logic using offline synthetic smoke tests.

**Rationale.** The pipeline remains testable without network access and avoids
unnecessarily repeated requests. Live source parsers still require a first-run
spot check. See [utils.py](sanctions_forecasting/src/utils.py),
[test_smoke.py](sanctions_forecasting/tests/test_smoke.py), and
[PIPELINE.md](sanctions_forecasting/PIPELINE.md).

### DL-012 - Use the prepared GDELT Parquet input when raw exports are absent

**Decision.** Treat `data/manual/Data_news.parquet` as a supported
article-level GDELT source. Prefer raw CSV exports in `data/bronze/news/gdelt/`
when supplied, otherwise use the tracked Parquet input and apply the same
source, word-count, de-duplication, and market-close rules.

**Rationale.** The Parquet file holds the team's multi-year cleaned news data
and allows the news hypothesis to run without an untracked BigQuery export.
It does not retain every raw theme flag, so missing flags are reported and
omitted rather than inferred. See
[news.py](sanctions_forecasting/src/news.py) and
[PIPELINE.md](sanctions_forecasting/PIPELINE.md).

### DL-013 - Fail visibly on incomplete modelling inputs

**Decision.** Enforce configurable price coverage and observation thresholds
before a normal run, require usable in-window news by default, and write
price/news/sanctions coverage audits to gold quality outputs. Explicit CLI
opt-outs label diagnostic partial runs.

**Rationale.** Missing input data must not silently remove an asset or turn an
unavailable feature into a zero. This exposed the unusable `TTF_GAS` series,
which was subsequently removed, and keeps EU calendar gaps visible for repair.
See
[prices.py](sanctions_forecasting/src/prices.py),
[events.py](sanctions_forecasting/src/events.py), and
[run_pipeline.py](sanctions_forecasting/run_pipeline.py).

### DL-014 - Discover EU events separately and merge only reviewed rows

**Decision.** Use `update_eu_calendar.py` to crawl the official Council
sanctions listing into a review-only candidate CSV. Only rows a reviewer marks
`approved`, with a date and source URL, may be explicitly merged into
`eu_events_manual.csv`.

**Rationale.** The release listing is useful for discovering missing events,
but title-only automation cannot establish research classification, materiality,
or event timing. Keeping discovery separate from the approved calendar protects
the event study from unreviewed false positives. See
[update_eu_calendar.py](sanctions_forecasting/update_eu_calendar.py) and
[sanctions_eu.py](sanctions_forecasting/src/sanctions_eu.py).

**Update, 7 December 2026.** The 95 reviewed candidates marked `include=1` were
approved and merged, so the curated EU calendar now runs from 23 February 2022
to 15 October 2026 (95 rows, 94 included). The candidate file's regime labels
were mapped onto the merge vocabulary (`individual` to `individual_listing`;
`hybrid`, `human_rights`, `chemical_weapons` and `enforcement` to `other`). The
10 legacy rows were folded into their matching Council releases, keeping their
sector tags, counts and notes; the RT/Sputnik broadcasting ban stays excluded.
Four "defense"-tagged human-rights/chemical-weapons listings (3 Aug 2023, 28 Jun 2024,
20 May 2025, 3 Jul 2026) are flagged for a spot-check.

### DL-015 - Enrich sanctions events with intensity attributes

**Decision.** Store OFAC Russia/Belarus actions as a curated snapshot
(`data/manual/ofac_actions.csv`) with entity counts and cited legal acts, and
derive `measure_types`, `action`, `severity` (1-3), `linked_assets`,
`legal_basis` and `eu_package_no` for every event. Hand overrides live in
`data/manual/sanctions_event_attributes.csv`. Intensity features enter a
separate `price+sanctions+intensity` ablation and a walk-forward M4 model
(price + sanctions + intensity), tested against B1 like M1-M3.

**Rationale.** Event counts treat a five-person listing like an oil embargo.
A transparent, rule-based severity score plus overrides keeps the judgement
reviewable, and a separate ablation keeps earlier results comparable.
`anticipated` was originally hand-entered only; DL-016 replaces that with a
documented rule plus hand overrides.
Sector tags are normalised to one vocabulary across OFAC and EU, and EU
designation counts stated in Council titles fill blank `n_designated` values. See
[events.py](sanctions_forecasting/src/events.py),
[features_models.py](sanctions_forecasting/src/features_models.py) and
[PIPELINE.md](sanctions_forecasting/PIPELINE.md).

### DL-016 - Separate the sanctions effect from the war news that triggers it

**Decision.** Run every sanctions comparison two ways and report both:
without separation (M2 vs B1, M4 vs B1) and with war news held fixed (M5 vs
W1, M8 vs W1). The primary result is the share of the sanctions gain that
survives: `gain_with / gain_without` in `results/separation.csv`.

**Implementation.**

- *Clean war news.* A `war` GDELT topic counts ARMEDCONFLICT or MILITARY
  articles that are **not** flagged SANCTIONS (`news.TOPIC_EXCLUDE_FLAGS`).
  Without the exclusion, reporting on a sanctions package would count as war
  news and the control would absorb the effect under test. W1 uses its lagged
  tone, log volume and a 20-session volume shock, built fold-locally.
- *Control (main test).* W1 = price + war news; M5 = W1 + sanctions; M8 = W1 +
  sanctions + intensity.
- *Residualization (cross-check).* M6 = price + sanctions, where each sanctions
  column is replaced by its residual from an OLS on the war features, fitted on
  each training window only and applied to the test window with the training
  coefficients. In a linear model that already holds the war features this
  would change almost nothing (Frisch-Waugh-Lovell), so M6 is compared with B1.
- *Scheduled vs surprise.* `anticipated` is now a rule: EU numbered packages,
  and OFAC actions on 22-26 February from 2023 or within one day of an EU
  package, are scheduled; the rest are surprises. Hand overrides still win.
  A data-driven label marks an event *news-primed* when sanctions-topic news
  in the five sessions before it was more than one standard deviation above
  its prior 60-session norm. M7 (rule) and M9 (news) split targeted
  tightening into the two groups, replacing `ev_tightening_5d` and its decay.
- *Tests against the right baseline.* `significance_tests` compares each model
  with the model it extends (`MODEL_BASELINES`); all pairs are nested, so
  Clark-West applies. Holm still adjusts across assets per model, horizon and
  test.
- *War regime.* Regime metrics add `high_war_news` vs `calm_war_news` days
  (lagged war shock above the training window's top-third threshold).

**Consequences.** All models share one sample, so rows without a full 20-session
war shock history are dropped for every model. B1-M4 numbers can move slightly
against runs before this change. M5 vs W1 is the pre-declared primary
comparison; the others are supporting evidence. GDELT conflict themes are
global, not Russia-Ukraine specific, and the prepared Parquet has no location
field to narrow them.

## Constraints and decisions still to make

- **Interpret small samples cautiously.** Clustered events and test samples
  below 30 rows remain indicative, even over the expanded study period.
- **Preserve the GDELT query evidence.** The BigQuery export and its query
  period should be kept in `data/bronze/news/gdelt/`; GDELT's processing time
  is a conservative availability proxy, not an original-publication timestamp.
- **Complete external source coverage.** The EU calendar needs reviewed entries
  through the study end date. The coverage audits and candidate script identify
  gaps but cannot invent source material.
