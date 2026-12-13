# Latest results

Generated on 10 December 2026, offline, from the cached bronze data with:

```bash
python scripts/run_pipeline.py --offline
python scripts/run_evaluation.py
```

> **Out of date (11 December 2026).** These results predate the merge of the
> completed sanctions dataset and M4 (PR #1) and the G/A model families. The
> EU calendar now has 95 releases. Re-run both commands to refresh them.

Every number below can be traced to a file in `results/` (published copy) or to
the gold quality tables written by the same run. Settings are the defaults in
`config/config.yaml` and `scripts/run_evaluation.py`.

## Inputs used

- **Assets:** seven configured instruments (BRENT, WHEAT, ITA, LMT, NOC, RTX,
  RHM); all passed the 95% coverage / 60-observation price gate.
- **News:** `data/manual/Data_news.parquet`, cleaned to 975,734 articles and
  1,707 daily rows from 1 March 2022 to 1 November 2026. 17 outage days are
  masked as coverage gaps and excluded, not treated as zero news.
- **Events:** 318 relevant sanctions events: 232 OFAC and 86 EU
  (22 February 2022 to 21 October 2026). The previous snapshot had only 9 EU
  events because the reviewed EU calendar had not been merged.
- **Panel:** 8,219 asset-day rows, 1 March 2022 to 28 October 2026.

## Walk-forward evaluation (`results/metrics.csv`, `results/significance.csv`)

25 expanding folds; out-of-sample dates 19 February 2024 to 31 July 2026
(480 forecasts per asset; 486 for RHM, which trades on its own calendar). The final 63 dates are
reserved as an untouched hold-out and were **not** evaluated.

Averages across the seven assets:

| Horizon | Model | Directional accuracy | Balanced accuracy | RMSE | OOS R² | Assets with RMSE below B1 |
|---|---|---|---|---|---|---|
| 1 | B0 naive | 0.524 | 0.497 | 0.0192 | -0.0004 | 4 |
| 1 | B1 price only | 0.517 | 0.500 | 0.0192 | -0.0009 | – |
| 1 | M1 + GDELT | 0.514 | 0.497 | 0.0192 | -0.0006 | 2 |
| 1 | M2 + sanctions | 0.517 | 0.505 | 0.0192 | -0.0010 | 2 |
| 1 | M3 + GDELT + sanctions | 0.506 | 0.493 | 0.0192 | -0.0011 | 1 |
| 5 | B0 naive | 0.522 | 0.487 | 0.0439 | -0.0029 | 4 |
| 5 | B1 price only | 0.526 | 0.497 | 0.0440 | -0.0080 | – |
| 5 | M1 + GDELT | 0.509 | 0.480 | 0.0439 | -0.0040 | 5 |
| 5 | M2 + sanctions | 0.510 | 0.487 | 0.0439 | -0.0051 | 4 |
| 5 | M3 + GDELT + sanctions | 0.500 | 0.474 | 0.0439 | -0.0037 | 4 |

**Significance.** 126 tests against B1: Diebold–Mariano (HAC, Harvey) for
both horizons, Clark–West for both horizons, and exact McNemar for h = 1 only.
Two tests have raw p < 0.05 (NOC h=1 M2 Diebold–Mariano, p = 0.027; ITA h=1 M3
McNemar, p = 0.005). After Holm's correction over all 126 tests, **none is
significant** (smallest adjusted p = 0.65).

**Leakage checks** (`results/leakage_checks.csv`). All 112 shuffled-label and
shuffled-feature runs stay within their tolerance (three binomial standard
errors on the effective sample size n/h) of the majority-class rate; the
largest excess is 0.029.

## Event study (`results/event_study.csv`)

Market model against the configured benchmark for stocks/ETFs, constant-mean
model for commodity futures; CAR windows `[-1,0]`, `[0,1]`, `[0,5]`; same-day
events counted once (up to 62 tightening, 48 easing, 15 mixed event days per
asset). Of the 63 asset × direction × window cells, 11 have a naive |t| > 1.96,
but **none** has a clustered p < 0.05 once events with overlapping windows are
grouped. Four cells have clustered p < 0.10 (BRENT easing `[-1,0]`, ITA
tightening `[-1,0]`, RHM easing `[0,5]`, WHEAT tightening `[0,5]`).

## Conclusion

Neither GDELT news nor sanctions variables improve out-of-sample forecasts of
daily or weekly returns for these seven assets in a way that survives multiple
testing, and the event study finds no robust average price reaction to sanctions
announcements. Treat the raw-p results above as exploratory.

## Changes from the previous snapshot (30 November 2026)

| | Previous | Now | Cause |
|---|---|---|---|
| EU events | 9 | 86 | reviewed EU calendar merged (M-02) |
| Tests run | 154 | 126 | McNemar dropped for h=5 (overlapping targets) |
| Raw p < 0.05 | 12 | 2 | features aligned to the forecast origin (M-01), more EU events |
| Holm rejections | 2 | 0 | Holm over the whole grid instead of per asset (M-05) |
| Event-study windows | `[-5,-1]`, `[0,1]`, `[0,5]`, market model for every asset (commodities against SPY), naive t | `[-1,0]`, `[0,1]`, `[0,5]`, constant mean for commodities, clustered t | one canonical event study (M-03) |

The previous version of this report described a single 70/30 split
(`ablation_results.csv`). That legacy step crashed and has been removed; the
walk-forward evaluation above is the only model evaluation.

## Reproduce or refresh

Install with `pip install -r requirements.txt` from the repository root, then
run the two commands above. Drop `--offline` to allow downloads; use
`--refresh-news` after replacing the Parquet or adding raw GDELT CSV exports.
A normal run stops if a configured price series is incomplete or news is
unavailable.
