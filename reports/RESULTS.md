# Latest results

Generated on 14 December 2026, offline, from the cached bronze data with:

```bash
python scripts/run_pipeline.py --offline
python scripts/run_evaluation.py
python scripts/run_followups.py
python scripts/plot_current_state.py
```

Every number below can be traced to a file in `results/` (published copy), to
the gold quality tables written by the same run, or to the figure data in
`reports/figures/current/`. Settings are the defaults in `config/config.yaml`
and `scripts/run_evaluation.py`.

## Inputs used

- **Assets:** seven configured instruments (BRENT, WHEAT, ITA, LMT, NOC, RTX,
  RHM); all passed the 95% coverage / 60-observation price gate.
- **News:** `data/manual/Data_news.parquet`, cleaned to 975,734 articles and
  1,707 daily rows from 1 March 2022 to 1 November 2026. 17 outage days are
  masked as coverage gaps and excluded, not treated as zero news.
- **Events:** 348 relevant sanctions events, 254 OFAC (from the
  `data/manual/ofac_actions.csv` snapshot) and 94 EU, from 20 January 2022 to
  21 October 2026: 219 tightening, 86 easing, 43 mixed. Per quarter:
  `reports/figures/current/01_sanctions_events_per_quarter.png`.
- **Panel:** 8,219 asset-day rows, 1 March 2022 to 28 October 2026.

## Walk-forward evaluation (`results/metrics.csv`, `results/significance.csv`)

Ten models in three families, each with a price-only member:

| Family | Price only | With news and/or sanctions |
|---|---|---|
| Ridge / logistic | B1 | M1 (+GDELT), M2 (+sanctions), M3 (+both), M4 (+sanctions + intensity) |
| Gradient boosting | G1 | G3 (+both) |
| ARIMA | A1 | A3 (ARIMAX with news and sanctions) |

B0 is the naive benchmark. 25 expanding folds; out-of-sample dates
19 February 2024 to 31 July 2026 (480 forecasts per asset; 486 for RHM, which
trades on its own calendar). The final 63 dates are reserved as an untouched
hold-out and were **not** evaluated.

**Directional accuracy** (`reports/figures/current/03_directional_accuracy.png`).
Every model averages between 50.0% and 52.9% across the seven assets. The best
one-session means are A1 (ARIMA, 52.6%) and B0 (naive, 52.4%); no model with
news or sanctions beats its own price-only model on average by a meaningful
margin.

**Forecast error** (`reports/figures/current/04_rmse_vs_baseline.png`), RMSE
change against the price-only model of the same family, mean across assets
[min, max]:

| Model | 1 session | 5 sessions |
|---|---|---|
| M1 vs B1 | -0.01% [-0.1, +0.0] | -0.19% [-1.4, +0.4] |
| M2 vs B1 | -0.01% [-0.2, +0.2] | -0.20% [-2.1, +0.9] |
| M3 vs B1 | -0.03% [-0.2, +0.0] | -0.41% [-2.1, +0.1] |
| M4 vs B1 | -0.02% [-0.3, +0.1] | -0.26% [-2.1, +0.2] |
| G3 vs G1 | +0.66% [-0.8, +2.4] | +1.92% [-0.4, +3.9] |
| A3 vs A1 | +1.16% [-0.5, +3.2] | +4.64% [-1.0, +12.9] |
| B0 vs B1 | -0.03% [-0.3, +0.2] | -0.25% [-2.4, +1.0] |

The Ridge models change RMSE by a fraction of a percent. The 5-session gains
for BRENT (about -2%) also appear for the naive B0, so they reflect a weak B1
for BRENT rather than value from news or sanctions. Gradient boosting and
ARIMAX get worse when news and sanctions are added.

**Significance.** 217 tests against each family's price-only model
(98 Diebold–Mariano, 70 Clark–West, 49 McNemar for h = 1). 14 have raw
p < 0.05; after Holm's correction over all 217, **none is significant**
(smallest adjusted p = 0.054). All eight raw-significant Diebold–Mariano tests
show the news/sanctions model with the **larger** error.

**Leakage checks** (`results/leakage_checks.csv`). All 252 shuffled-label and
shuffled-feature runs stay within their tolerance of the majority-class rate;
the largest excess is 0.035.

## Event study (`results/event_study.csv`, `results/event_study_excl_major.csv`)

Market model against the configured benchmark for stocks/ETFs, constant-mean
model for commodity futures, estimated on the fixed window of sessions -120 to
-21; CAR windows `[-1,0]`, `[0,1]`, `[0,5]`; same-day events counted once
(180 tightening, 84 easing and 43 mixed event days per asset). All 2,436
asset-event pairs received a CAR (`data/gold/quality/event_study_coverage.csv`).

Of the 63 asset × direction × window cells, one has a naive |t| > 1.96 and
**none** has a clustered p < 0.05. The robustness run, which also removes the
windows of the 41 severity-3 releases from estimation, gives the same answer
(two naive, no clustered). The reaction-window means are plotted in
`reports/figures/current/02_event_study_car.png`; all are within ±0.6%.

## Pre-registered follow-ups (DL-017; `python scripts/run_followups.py`)

**H1, volatility** (`results/volatility_metrics.csv`,
`results/volatility_significance.csv`). HAR baseline (V1) versus HAR plus
GDELT (V2), plus sanctions (V3) or both (V4), on the same walk-forward folds;
QLIKE loss on realised variance over the next 1 and 5 sessions. **0 of 12**
pre-registered sector-pooled Diebold-Mariano tests are significant after Holm,
and none of the 42 per-asset tests. Where the differences are largest, adding
news or sanctions makes the forecast worse. A log-variance robustness run,
added after the pre-registered run showed that the linear model sometimes
forecasts a non-positive variance, agrees: its only Holm-significant cell says
sanctions *worsen* commodity volatility forecasts at h = 1 (Holm p = 0.009).
Chart: `reports/figures/current/05_volatility_by_asset.png`.

**H2, targeted event study** (`results/targeted_event_study.csv`,
`results/targeted_event_study_by_asset.csv`). Severity-3 tightening releases
(39 event days) and releases linked to the asset's sector (64 defence, 78
commodity tightening days; 28 commodity easing days). **0 of 10**
pre-registered sector-pooled tests are significant after Holm (smallest raw
p = 0.28), and no per-asset cell has a raw p < 0.05. Chart:
`reports/figures/current/06_targeted_event_study.png`.

## Iterative evaluation (DL-018 to DL-020)

Four further pre-registered iterations (severe sanctions matched to the
affected asset, topic-filtered GDELT tone surprise, the Caldara-Iacoviello
Geopolitical Risk index, and medium-term price trend, the last two as
predictor and as control) are reported in `reports/ITERATIONS.md`. None is
good: with Holm over all 438 tests of the six iterations, the smallest
adjusted p is 0.23, for a cell where the candidate is worse.

## Conclusion

Neither GDELT news nor sanctions variables improve out-of-sample forecasts of
daily or weekly returns for these seven assets in any of the three model
families, and the event study finds no robust average price reaction to
sanctions announcements over 2022–2026. The pre-registered follow-ups find no
improvement in volatility forecasts and no reaction to major or sector-linked
sanctions either. Treat the raw-p results above as exploratory.

## Changes from the previous snapshot (10 December 2026)

| | Previous | Now | Cause |
|---|---|---|---|
| Events | 318 (232 OFAC, 86 EU) | 348 (254 OFAC, 94 EU) | completed sanctions dataset (PR #1) |
| Models | B0, B1, M1–M3 | + M4, G1, G3, A1, A3 | intensity model (PR #1); gradient boosting and ARIMA |
| Tests | 126 | 217 | more models |
| Holm rejections | 0 | 0 | |
| Event days per asset (tightening / easing / mixed) | up to 62 / 48 / 15 | 180 / 84 / 43 | estimation no longer excludes every event's window |

The 10 December event study excluded every other event's window from the
estimation sample. Because releases arrive every three to four sessions, events
after early 2023 lacked enough clean estimation data and were dropped without a
warning; with the merged dataset the same code kept only January 2022 to
January 2023, and the 10 December counts above point to the same limitation. The pipeline now uses the fixed window, reports
coverage, and warns when events are lost.

## Reproduce or refresh

Install with `pip install -r requirements.txt` from the repository root, then
run the commands above. Drop `--offline` to allow downloads; use
`--refresh-news` after replacing the Parquet or adding raw GDELT CSV exports.
The full evaluation with ARIMA takes about an hour of CPU time; keep the
computer awake while it runs.
