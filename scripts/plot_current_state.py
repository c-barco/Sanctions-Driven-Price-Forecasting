"""Draw summary figures of the current pipeline state, with the data behind each.

Reads the silver sanctions events, the gold event-study CARs and the published
walk-forward results in ``results/``; writes PNGs and CSVs to
``reports/figures/current/``.

    python scripts/plot_current_state.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from scipy import stats  # noqa: E402

from sanctions_forecasting import config  # noqa: E402
from sanctions_forecasting import evaluate as ev  # noqa: E402
from sanctions_forecasting.event_study import overlap_clusters  # noqa: E402

OUT = config.ROOT / "reports" / "figures" / "current"

# Reference palette (light mode): two categorical slots, chrome and a blue<->red diverging ramp.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#c4302f"])
ASSETS = ["BRENT", "WHEAT", "ITA", "LMT", "NOC", "RTX", "RHM"]

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "savefig.dpi": 170, "savefig.bbox": "tight",
})


def _title(fig, title: str, subtitle: str, top: float = 0.80, subtitle_y: float = 0.915) -> None:
    """Title and subtitle stacked above the plot area, never overlapping it."""
    fig.subplots_adjust(top=top)
    fig.text(0.01, 0.985, title, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, subtitle_y, subtitle, ha="left", va="top", fontsize=9.5, color=INK_2, linespacing=1.4)


def _holm(p_values: pd.Series) -> pd.Series:
    """Holm-adjusted p-values (family = the values given)."""
    p = p_values.to_numpy(dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return pd.Series(adjusted, index=p_values.index)


def events_per_quarter() -> pd.DataFrame:
    events = pd.read_csv(config.SILVER_EVENTS_RELEVANT, parse_dates=["date"])
    events["quarter"] = events["date"].dt.to_period("Q")
    table = events.pivot_table(index="quarter", columns="authority", values="event_id", aggfunc="count", fill_value=0)
    table = table.reindex(pd.period_range(table.index.min(), table.index.max(), freq="Q"), fill_value=0)
    table = table.reindex(columns=["OFAC", "EU"], fill_value=0)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(table))
    ax.bar(x, table["OFAC"], width=0.72, color=BLUE, label="OFAC", edgecolor=SURFACE, linewidth=1)
    ax.bar(x, table["EU"], width=0.72, bottom=table["OFAC"], color=ORANGE, label="EU", edgecolor=SURFACE, linewidth=1)
    ax.set_xticks(x, [f"{p.year}\nQ{p.quarter}" if p.quarter == 1 else f"Q{p.quarter}" for p in table.index], fontsize=8.5)
    ax.set_ylabel("Relevant events")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right", ncols=2)
    _title(fig, "Sanctions events per quarter",
           f"{int(table.values.sum())} relevant events: {int(table['OFAC'].sum())} OFAC, {int(table['EU'].sum())} EU "
           f"(Russia/Belarus). Last event {events['date'].max():%d %b %Y}, so {table.index[-1]} is partial.")
    fig.savefig(OUT / "01_sanctions_events_per_quarter.png"); plt.close(fig)
    out = table.copy(); out.index = out.index.astype(str); out.index.name = "quarter"
    out.to_csv(OUT / "01_sanctions_events_per_quarter.csv")
    return out


def event_study(window: str = "[0,1]") -> pd.DataFrame:
    cars = pd.read_csv(config.GOLD_EVENT_STUDY_CARS).dropna(subset=["car"])
    cars = cars[cars["window"] == window].drop_duplicates(["asset", "event_day", "direction", "window"])
    first, last = pd.to_datetime(cars["event_day"]).min(), pd.to_datetime(cars["event_day"]).max()
    coverage = pd.read_csv(config.GOLD_EVENT_STUDY_COVERAGE)
    with_car, aligned = int(coverage["n_with_car"].sum()), int(coverage["n_aligned"].sum())
    coverage_note = (f"All {aligned} asset-event pairs included." if with_car == aligned
                     else f"Only {with_car} of {aligned} asset-event pairs have a CAR.")
    rows = []
    for (asset, direction), group in cars.groupby(["asset", "direction"]):
        means = group["car"].groupby(overlap_clusters(group["event_position"], window)).mean()
        n = len(means)
        se = means.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        half = stats.t.ppf(0.975, n - 1) * se if n > 1 else np.nan
        p_value = 2 * stats.t.sf(abs(means.mean() / se), n - 1) if n > 1 and se > 0 else np.nan
        rows.append({"asset": asset, "direction": direction, "window": window, "n_event_days": len(group),
                     "n_clusters": n, "mean_car_pct": 100 * means.mean(), "ci_low_pct": 100 * (means.mean() - half),
                     "ci_high_pct": 100 * (means.mean() + half), "p_value": p_value})
    table = pd.DataFrame(rows)
    table["excludes_zero"] = (table["ci_low_pct"] > 0) | (table["ci_high_pct"] < 0)
    shown = table["direction"].isin(["tightening", "easing"])
    table.loc[shown, "p_holm"] = _holm(table.loc[shown, "p_value"])

    directions = ["tightening", "easing"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True, sharex=True)
    axes[0].invert_yaxis()  # shared y-axis: invert once, BRENT on top
    for ax, direction in zip(axes, directions):
        d = table[table["direction"] == direction].set_index("asset").reindex(ASSETS)
        y = np.arange(len(ASSETS))
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.hlines(y, d["ci_low_pct"], d["ci_high_pct"], color=BLUE, linewidth=2, alpha=0.45)
        ax.scatter(d["mean_car_pct"], y, s=42, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        for yi, (mean, hi, flag) in enumerate(zip(d["mean_car_pct"], d["ci_high_pct"], d["excludes_zero"])):
            if pd.notna(mean):
                ax.text(hi + 0.15, yi, f"{mean:+.2f}%" + ("  (CI excludes 0)" if flag else ""), va="center",
                        fontsize=8.5, color=INK if flag else INK_2, fontweight="bold" if flag else "normal")
        ax.set_yticks(y, ASSETS)
        ax.set_title(f"{direction.capitalize()}: {int(d['n_event_days'].max())} event days per asset")
        ax.set_xlabel(f"Cumulative abnormal return {window}, % (95% CI)")
        ax.grid(axis="y", visible=False)
    flagged = table[table["excludes_zero"] & table["direction"].isin(directions)]
    cells = int(table["direction"].isin(directions).sum())
    survivors = int((table.loc[table["direction"].isin(directions), "p_holm"] < 0.05).sum())
    verdict = ("No 95% interval excludes 0." if flagged.empty else
               f"{len(flagged)} of {cells} intervals exclude 0; {survivors} remain significant after Holm "
               f"correction across the {cells} cells.")
    _title(fig, "Price reaction to sanctions announcements",
           f"Mean CAR over the announcement day and the next session; overlapping events grouped. {verdict}\n"
           f"{coverage_note} Events {first:%d %b %Y} to {last:%d %b %Y}; "
           "normal returns from the fixed window of sessions -120 to -21.", top=0.76)
    fig.savefig(OUT / "02_event_study_car.png"); plt.close(fig)
    table.round(4).to_csv(OUT / "02_event_study_car.csv", index=False)
    return table


def model_accuracy(metrics: pd.DataFrame) -> pd.DataFrame:
    order = [m for m in ev.MODEL_ORDER if m in set(metrics["model"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    summary = []
    for ax, horizon in zip(axes, sorted(metrics["horizon"].unique())):
        d = metrics[metrics["horizon"] == horizon]
        x = np.arange(len(order))
        ax.axhline(50, color=AXIS, linewidth=1)
        for i, model in enumerate(order):
            values = 100 * d.loc[d["model"] == model, "directional_accuracy"].to_numpy()
            if len(values) == 0:
                continue
            ax.scatter(np.full(len(values), i) + np.linspace(-0.12, 0.12, len(values)), values,
                       s=14, color="#9c9c9c", zorder=2)
            ax.scatter([i], [values.mean()], s=60, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
            summary.append({"horizon": horizon, "model": model, "label": ev.MODEL_LABELS.get(model, model),
                            "mean_directional_accuracy_pct": values.mean(), "min_pct": values.min(),
                            "max_pct": values.max(), "n_assets": len(values)})
        ax.set_xticks(x, order)
        ax.set_title(f"{horizon}-session horizon")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Directional accuracy, %")
    _title(fig, "Out-of-sample directional accuracy by model",
           "Blue: mean across 7 assets; gray: each asset; line at 50% = coin flip. Walk-forward folds, Feb 2024 to Jul 2026.")
    fig.savefig(OUT / "03_directional_accuracy.png"); plt.close(fig)
    table = pd.DataFrame(summary).round(3)
    table.to_csv(OUT / "03_directional_accuracy.csv", index=False)
    return table


def rmse_vs_baseline(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (asset, horizon), d in metrics.groupby(["asset", "horizon"]):
        rmse = d.set_index("model")["rmse"]
        for model, baseline in ev.SIGNIFICANCE_BASELINE.items():
            if model in rmse and baseline in rmse and pd.notna(rmse[model]) and pd.notna(rmse[baseline]):
                rows.append({"asset": asset, "horizon": horizon, "model": model, "baseline": baseline,
                             "rmse_change_pct": 100 * (rmse[model] / rmse[baseline] - 1)})
    table = pd.DataFrame(rows)
    models = [m for m in ev.MODEL_ORDER if m in set(table["model"])]
    limit = max(table["rmse_change_pct"].abs().max(), 0.1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, horizon in zip(axes, sorted(table["horizon"].unique())):
        grid = table[table["horizon"] == horizon].pivot(index="asset", columns="model", values="rmse_change_pct") \
            .reindex(index=ASSETS, columns=models)
        image = ax.imshow(grid.to_numpy(), cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
        for (i, j), value in np.ndenumerate(grid.to_numpy()):
            if pd.notna(value):
                ax.text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if abs(value) > 0.6 * limit else INK)
        ax.set_xticks(range(len(models)), [f"{m}\nvs {ev.SIGNIFICANCE_BASELINE[m]}" for m in models], fontsize=8)
        ax.set_yticks(range(len(ASSETS)), ASSETS)
        ax.set_title(f"{horizon}-session horizon")
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(right=0.88, wspace=0.08)
    bar = fig.colorbar(image, cax=fig.add_axes([0.905, 0.12, 0.012, 0.62]))
    bar.set_label("RMSE change vs baseline, %  (blue = lower error)", color=INK_2)
    bar.outline.set_visible(False)
    _title(fig, "Forecast error relative to each model's price-only baseline",
           "Negative (blue) means the added news/sanctions information lowered RMSE.")
    fig.savefig(OUT / "04_rmse_vs_baseline.png"); plt.close(fig)
    table.round(3).to_csv(OUT / "04_rmse_vs_baseline.csv", index=False)
    return table


SECTOR_ROWS = {"commodity": "Commodities, pooled", "defence": "Defence, pooled"}
ROW_ORDER = ASSETS + list(SECTOR_ROWS)


def _row_positions() -> dict[str, float]:
    """Seven assets, a gap, then the two sector-pooled rows."""
    return {name: (i if i < len(ASSETS) else i + 0.8) for i, name in enumerate(ROW_ORDER)}


def _dot_ci(ax, y, mean, low, high, color, xlim):
    """Point with 95% CI; parts beyond the axis limits end in an arrow and print the value."""
    lo, hi = xlim
    ax.hlines(y, max(low, lo), min(high, hi), color=color, linewidth=2, alpha=0.45)
    if lo <= mean <= hi:
        ax.scatter(mean, y, s=34, color=color, edgecolor=SURFACE, linewidth=1.3, zorder=3)
    else:
        edge = lo if mean < lo else hi
        ax.scatter(edge, y, marker="<" if mean < lo else ">", s=40, color=color, zorder=3)
        ax.text(edge, y - 0.32, f"{mean:+.2f}", ha="left" if mean < lo else "right", fontsize=7.5, color=INK_2)


def _row_axis(ax, labels: dict[str, str]) -> None:
    pos = _row_positions()
    ax.set_yticks([pos[r] for r in ROW_ORDER], [labels.get(r, r) for r in ROW_ORDER])
    for tick, row in zip(ax.get_yticklabels(), ROW_ORDER):
        if row in SECTOR_ROWS:
            tick.set_fontweight("bold"); tick.set_color(INK)
    ax.axhline((pos[ASSETS[-1]] + pos[ROW_ORDER[len(ASSETS)]]) / 2, color=AXIS, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=AXIS, linewidth=1)


def volatility_by_asset() -> pd.DataFrame:
    sig = pd.read_csv(config.RESULTS / "volatility_significance.csv")
    sig = sig[sig["loss"] == "qlike"].copy()
    half = 1.96 * (sig["mean_loss_gain"] / sig["dm_stat"]).abs()
    sig["ci_low"], sig["ci_high"] = sig["mean_loss_gain"] - half, sig["mean_loss_gain"] + half
    sig["row"] = sig["unit"]
    table = sig[["spec", "role", "pooling", "row", "sector", "horizon", "model", "n_dates", "mean_loss_gain",
                 "ci_low", "ci_high", "dm_stat", "p_value", "p_holm", "significant_after_holm"]]

    models = {"V2": "+ GDELT news", "V3": "+ sanctions", "V4": "+ news and sanctions"}
    specs = {"level": ("Pre-registered: HAR on variance", (-1.0, 0.5)),
             "log": ("Robustness added afterwards: HAR on log variance", (-0.3, 0.2))}
    colors = {1: BLUE, 5: ORANGE}
    pos = _row_positions()
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 10.5), sharey=True)
    axes[0, 0].invert_yaxis()
    for r, (spec, (spec_title, xlim)) in enumerate(specs.items()):
        for c, (model, model_title) in enumerate(models.items()):
            ax = axes[r, c]
            d = table[(table["spec"] == spec) & (table["model"] == model)]
            for _, row in d.iterrows():
                y = pos[row["row"]] + (-0.17 if row["horizon"] == 1 else 0.17)
                _dot_ci(ax, y, row["mean_loss_gain"], row["ci_low"], row["ci_high"], colors[row["horizon"]], xlim)
                if row["p_holm"] < 0.05:
                    verdict = "better" if row["mean_loss_gain"] > 0 else "worse"
                    ax.text(xlim[1], y, f"{verdict}, Holm p<0.05 ", ha="right", va="center", fontsize=7.5,
                            fontweight="bold", color=INK)
            ax.set_xlim(*xlim)
            ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            _row_axis(ax, SECTOR_ROWS)
            ax.set_title(f"{model} {model_title}", fontsize=10)
            if c == 0:
                ax.text(-0.42, 1.10, spec_title, transform=ax.transAxes, fontsize=11.5,
                        fontweight="bold", color=BLUE if r == 0 else INK_2)
            if r == 1:
                ax.set_xlabel("QLIKE loss reduction vs HAR (V1)\n<- worse    better ->", fontsize=9)
    handles = [plt.Line2D([], [], marker="o", color=colors[h], linestyle="-", linewidth=2, alpha=0.8,
                          label=f"{h}-session volatility") for h in colors]
    fig.legend(handles=handles, frameon=False, ncols=2, loc="upper right", bbox_to_anchor=(0.99, 0.925))
    fig.subplots_adjust(hspace=0.36, wspace=0.14)
    primary = table[table["role"] == "primary"]
    _title(fig, "Do news and sanctions improve volatility forecasts? (DL-017, H1)",
           f"Each of the 7 assets separately, then each sector pooled (the pre-registered test). Mean over "
           f"{int(primary['n_dates'].max())} out-of-sample days, 95% CI from HAC errors.\n"
           f"Pre-registered result: {int(primary['significant_after_holm'].sum())} of {len(primary)} sector tests "
           "significant after Holm. Arrows mark values beyond the axis.", top=0.875, subtitle_y=0.965)
    fig.savefig(OUT / "05_volatility_by_asset.png"); plt.close(fig)
    table.round(5).to_csv(OUT / "05_volatility_by_asset.csv", index=False)
    return table


def targeted_event_study() -> pd.DataFrame:
    pooled = pd.read_csv(config.RESULTS / "targeted_event_study.csv").assign(row=lambda d: d["sector"])
    by_asset = pd.read_csv(config.RESULTS / "targeted_event_study_by_asset.csv").assign(row=lambda d: d["asset"])
    pooled = pooled.rename(columns={"n_event_days": "n_days"})
    by_asset = by_asset.rename(columns={"n_event_days": "n_days"})
    cols = ["subset", "direction", "row", "window", "n_days", "n_clusters", "cluster_mean", "ci_low", "ci_high", "p_value"]
    table = pd.concat([by_asset[cols].assign(level="asset", role="descriptive", p_holm=np.nan),
                       pooled[cols + ["role", "p_holm"]].assign(level="sector")], ignore_index=True)

    panels = [("S", "tightening", "Major (severity 3) tightening\nall assets of the sector"),
              ("L", "tightening", "Tightening linked to the asset's sector"),
              ("L", "easing", "Easing linked to the asset's sector")]
    colors = {"[0,1]": BLUE, "[0,5]": ORANGE}
    pos = _row_positions()
    xlim = (-6.5, 6.5)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 6.2), sharey=True)
    axes[0].invert_yaxis()
    for ax, (subset, direction, title) in zip(axes, panels):
        d = table[(table["subset"] == subset) & (table["direction"] == direction)]
        counts = {}
        for _, row in d.iterrows():
            if row["n_days"] == 0 or pd.isna(row["cluster_mean"]):
                continue
            y = pos[row["row"]] + (-0.17 if row["window"] == "[0,1]" else 0.17)
            _dot_ci(ax, y, 100 * row["cluster_mean"], 100 * row["ci_low"], 100 * row["ci_high"],
                    colors[row["window"]], xlim)
            counts[row["row"]] = int(row["n_days"])
        for name in ROW_ORDER:
            ax.text(xlim[1], pos[name], f"n={counts[name]}" if name in counts else "none",
                    ha="right", va="center", fontsize=7.5, color=INK_2,
                    bbox=dict(boxstyle="square,pad=0.15", facecolor=SURFACE, edgecolor="none"), zorder=4)
        ax.set_xlim(*xlim)
        _row_axis(ax, SECTOR_ROWS)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Cumulative abnormal return, % (95% CI)", fontsize=9)
    handles = [plt.Line2D([], [], marker="o", color=colors[w], linestyle="-", linewidth=2, alpha=0.8,
                          label=f"Window {w}") for w in colors]
    fig.legend(handles=handles, frameon=False, ncols=2, loc="upper right", bbox_to_anchor=(0.99, 0.935))
    fig.subplots_adjust(wspace=0.08)
    primary = pooled[pooled["role"] == "primary"]
    _title(fig, "Targeted event study: major and sector-linked sanctions (DL-017, H2)",
           "Each of the 7 assets separately, then each sector pooled (the pre-registered test); n = event days. "
           "Overlapping events grouped.\n"
           f"Pre-registered result: {int(primary['significant_after_holm'].sum())} of {len(primary)} sector tests "
           f"significant after Holm (smallest raw p = {primary['p_value'].min():.2f}). "
           "Defence easing (7 days) is descriptive only.", top=0.77)
    fig.savefig(OUT / "06_targeted_event_study.png"); plt.close(fig)
    table.round(5).to_csv(OUT / "06_targeted_event_study.csv", index=False)
    return table


def _forest(ax, rows, labels, scale, xlabel, colors, placebo=None):
    """One row per test label, one dot per window; Holm-significant dots carry the adjusted p."""
    order = list(dict.fromkeys(labels))
    ypos = {label: i for i, label in enumerate(order)}
    lows = scale * rows["ci_low"]; highs = scale * rows["ci_high"]
    span = max(abs(lows.min()), abs(highs.max())) * 1.15
    xlim = (-span, span)
    for label, (_, r) in zip(labels, rows.iterrows()):
        y = ypos[label] + (-0.16 if r["window"] == "[0,1]" else 0.16)
        _dot_ci(ax, y, scale * r["estimate"], scale * r["ci_low"], scale * r["ci_high"], colors[r["window"]], xlim)
        if r["p_holm"] < 0.05:
            ax.text(scale * r["ci_high"], y, f"  Holm p = {r['p_holm']:.3f}", va="center", fontsize=8,
                    color=INK, fontweight="bold")
        if placebo is not None:
            ref = placebo.get((r["sector"], r["window"]))
            if ref is not None:
                ax.scatter(scale * ref, y, marker="|", s=90, color=INK_2, linewidth=1.6, zorder=4)
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(len(order) - 0.45, -0.55)
    ax.set_xlim(*xlim)
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_xlabel(xlabel, fontsize=9)


def reactions() -> pd.DataFrame:
    """DL-023: abnormal volatility, news reaction and tail exceedances around releases."""
    tests = pd.read_csv(config.RESULTS / "reactions" / "reaction_tests.csv")
    placebo_file = config.RESULTS / "reactions" / "volatility_placebo.csv"
    placebo = ({(r.sector, r.window): r.placebo_mean for r in pd.read_csv(placebo_file).itertuples()}
               if placebo_file.exists() else None)
    colors = {"[0,1]": BLUE, "[0,5]": ORANGE}
    subset_name = {"S": "Severity 3", "L": "Linked"}
    sector_name = {"defence": "defence", "commodity": "commodities"}
    fig = plt.figure(figsize=(13, 8.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[5, 4], hspace=0.5, wspace=0.62)

    vol = tests[tests["analysis"] == "1_volatility"]
    labels = [f"{subset_name[r.subset]} {r.direction}, {sector_name[r.sector]}" for r in vol.itertuples()]
    ax = fig.add_subplot(grid[0, 0])
    _forest(ax, vol, labels, 1.0, "Abnormal log-variance (0.1 = about +10% variance), 95% CI", colors, placebo)
    ax.set_title("1. Volatility after the release", fontsize=10.5)

    share = tests[(tests["analysis"] == "2_news") & tests["outcome"].str.endswith("_share")]
    names = {"sanctions_share": "Sanctions-topic share\nafter severity-3 tightening",
             "energy_share": "Energy-topic share\nafter BRENT-linked tightening",
             "defence_share": "Defence-topic share\nafter defence-linked tightening"}
    ax = fig.add_subplot(grid[0, 1])
    _forest(ax, share, [names[o] for o in share["outcome"]], 100.0,
            "Change in share of all news articles, percentage points, 95% CI", colors)
    ax.set_title("2a. News volume on the topic", fontsize=10.5)

    tails = tests[tests["analysis"] == "3_tails"]
    labels = [f"{subset_name[r.subset]} tightening, {sector_name[r.sector]}\n"
              f"({100 * r.rate_event:.1f}% vs {100 * r.rate_other:.1f}%, {r.n_units} days)" for r in tails.itertuples()]
    ax = fig.add_subplot(grid[1, 0])
    _forest(ax, tails, labels, 100.0, "Extra share of days outside the 95% volatility band, pp, 95% CI", colors)
    ax.set_title("3. Large moves on release days [0,1] (2024-02 to 2026-07)", fontsize=10.5)

    tone = tests[(tests["analysis"] == "2_news") & (tests["outcome"] == "sanctions_tone")]
    ax = fig.add_subplot(grid[1, 1])
    _forest(ax, tone, ["Sanctions-topic tone\nafter severity-3 tightening"] * len(tone), 1.0,
            "Change in average GDELT tone (points), 95% CI", colors)
    ax.set_title("2b. News tone on the topic", fontsize=10.5)

    handles = [plt.Line2D([], [], marker="o", color=colors[w], linestyle="-", linewidth=2, alpha=0.8,
                          label=f"Window {w}") for w in colors]
    if placebo is not None:
        handles.append(plt.Line2D([], [], marker="|", color=INK_2, linestyle="none", markersize=10,
                                  markeredgewidth=1.6, label="Panel 1: value on random days (placebo)"))
    fig.legend(handles=handles, frameon=False, ncols=3, loc="upper left", bbox_to_anchor=(0.003, 0.885),
               fontsize=9)
    works = tests[tests["works"]]
    _title(fig, "Do sanctions releases move volatility, news or tail risk? (DL-023, 22 pre-registered tests)",
           "Day 0 = release. Overlapping releases grouped; nothing from the 63-day hold-out is used. "
           f"Tests that pass Holm over the 22 tests: {len(works)}.\n"
           "Only the share of sanctions news on the release day and the next one rises (+3.0 pp on a normal 9.6%). "
           "Volatility, tone and large moves do not.",
           top=0.80, subtitle_y=0.95)
    fig.savefig(OUT / "07_reactions.png"); plt.close(fig)
    tests.round(5).to_csv(OUT / "07_reactions.csv", index=False)
    return tests


def _dm_p(d: np.ndarray, h: int) -> float:
    """Two-sided Diebold-Mariano p (HAC, Bartlett, h-1+5 lags, Harvey correction)."""
    n = len(d); dc = d - d.mean(); lags = h - 1 + 5
    gam = [np.dot(dc[k:], dc[:n - k]) / n for k in range(lags + 1)]
    var = gam[0] + 2 * sum((1 - k / (lags + 1)) * gam[k] for k in range(1, lags + 1))
    t = d.mean() / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(2 * stats.t.sf(abs(t), n - 1))


def commodity_har(assets=("BRENT", "WHEAT"), horizon: int = 5) -> pd.DataFrame:
    """Post hoc: walk-forward log-HAR (V1, prices only) vs a constant historical variance."""
    v = pd.read_csv(config.GOLD_VOLATILITY_PREDICTIONS, parse_dates=["date"])
    panel = pd.read_csv(config.GOLD_PANEL, parse_dates=["Date"])
    fig = plt.figure(figsize=(13, 7.6))
    grid = fig.add_gridspec(len(assets), 2, width_ratios=[3, 1.25], hspace=0.45, wspace=0.18)
    to_vol = lambda var: 100 * np.sqrt(252 * np.asarray(var))
    rows, tables = [], []
    for i, asset in enumerate(assets):
        ret = panel.loc[panel["asset"] == asset].set_index("Date")["ret"].sort_index()
        hist = (ret ** 2).expanding().mean()
        loss = {}
        for h in (1, 5):
            g = v[(v["spec"] == "log") & (v["model"] == "V1") & (v["horizon"] == h) & (v["asset"] == asset)]
            g = g.sort_values("date").assign(hist_var=hist.reindex(g["date"]).to_numpy())
            q = lambda f: np.log(f) + g["actual_var"].to_numpy() / f
            diff = q(g["hist_var"].to_numpy()) - q(g["forecast_var"].to_numpy())   # > 0: HAR better
            corr = np.corrcoef(g["forecast_var"], g["actual_var"])[0, 1]
            rows.append({"asset": asset, "horizon": h, "n": len(g), "qlike_gain_vs_constant": diff.mean(),
                         "p_value": _dm_p(diff, h), "corr_forecast_actual": corr})
            loss[h] = (g, diff)
        g, diff = loss[horizon]
        tables.append(g.assign(actual_vol=to_vol(g["actual_var"]), har_vol=to_vol(g["forecast_var"]),
                               constant_vol=to_vol(g["hist_var"]))[
            ["asset", "date", "actual_vol", "har_vol", "constant_vol"]])

        ax = fig.add_subplot(grid[i, 0])
        ax.plot(g["date"], to_vol(g["actual_var"]), color=AXIS, linewidth=1, label="Realised (next 5 sessions)")
        ax.plot(g["date"], to_vol(g["hist_var"]), color=ORANGE, linewidth=2, linestyle=(0, (4, 2)),
                label="Constant: historical average")
        ax.plot(g["date"], to_vol(g["forecast_var"]), color=BLUE, linewidth=2, label="HAR forecast (prices only)")
        top = np.nanpercentile(to_vol(g["actual_var"]), 99) * 1.1
        ax.set_ylim(0, top)
        ax.set_ylabel("Annualised volatility, %", fontsize=9)
        ax.set_title(f"{asset}: 5-session volatility, forecast vs realised", fontsize=10.5)
        ax.grid(axis="x", visible=False)

        stats_h = [r for r in rows if r["asset"] == asset]
        ax2 = fig.add_subplot(grid[i, 1])
        ax2.plot(g["date"], np.cumsum(diff), color=BLUE, linewidth=2)
        ax2.axhline(0, color=AXIS, linewidth=1)
        ax2.set_title("Cumulative QLIKE gain of HAR\nover the constant (up = HAR better)", fontsize=9.5)
        ax2.grid(axis="x", visible=False)
        ax2.xaxis.set_major_locator(mdates.YearLocator())
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        txt = "\n".join(f"h={r['horizon']}: DM p = {r['p_value']:.4f}, corr = {r['corr_forecast_actual']:.2f}"
                        for r in stats_h)
        ax2.text(0.03, 0.97, txt, transform=ax2.transAxes, va="top", fontsize=8, color=INK,
                 bbox=dict(boxstyle="square,pad=0.3", facecolor=SURFACE, edgecolor="none"))
        if i == 0:
            ax.legend(frameon=False, ncols=3, loc="upper left", bbox_to_anchor=(0, 1.32), fontsize=9)
    _title(fig, "Commodity volatility is forecastable from prices alone (walk-forward, 2024-02 to 2026-07)",
           "Log-HAR model refitted on expanding folds; each forecast uses only data up to its date. "
           "The 63-session hold-out is not used.\n"
           "Post hoc comparison, not pre-registered. The HAR uses no news or sanctions data; "
           "adding them does not improve it (DL-017, iterations 3-6).", top=0.80, subtitle_y=0.95)
    fig.savefig(OUT / "08_commodity_volatility_har.png"); plt.close(fig)
    out = pd.DataFrame(rows)
    out.round(6).to_csv(OUT / "08_commodity_volatility_har_tests.csv", index=False)
    pd.concat(tables).round(4).to_csv(OUT / "08_commodity_volatility_har.csv", index=False)
    return out


def extension() -> pd.DataFrame:
    """DL-024: CAR and abnormal volatility of Russia-exposed instruments, pooled by channel."""
    folder = config.RESULTS / "extension"
    tests = pd.read_csv(folder / "extension_tests.csv").assign(sector=lambda d: d["channel"])
    placebo = {(r.channel, r.window): r.placebo_mean
               for r in pd.read_csv(folder / "extension_volatility_placebo.csv").itertuples()}
    names = {"tankers": "Tankers (FRO, STNG, TNK, DHT, INSW)", "european_gas": "European gas (TTF, OMV, EQNR)",
             "russia_banks": "Banks in Russia (RBI, UCG, OTP)", "metals": "Metals (Al, Pd, AA, CENX)",
             "fertiliser": "Fertiliser (NTR, MOS, CF, YAR)"}
    subset_name = {"S": "severity 3", "L": "sector-linked"}
    colors = {"[0,1]": BLUE, "[0,5]": ORANGE}
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.4))
    for ax, outcome, scale, xlabel, title, ref in [
        (axes[0], "car", 100.0, "Cumulative abnormal return, % (95% CI)", "Return reaction (CAR)", None),
        (axes[1], "alv", 1.0, "Abnormal log-variance (0.1 = about +10% variance), 95% CI", "Volatility reaction", placebo),
    ]:
        d = tests[tests["outcome"] == outcome]
        labels = [f"{names[r.channel]}\n{subset_name[r.subset]} tightening (n={r.n_event_days})" for r in d.itertuples()]
        _forest(ax, d, labels, scale, xlabel, colors, ref)
        ax.set_title(title, fontsize=10.5)
    axes[1].set_yticklabels([])
    handles = [plt.Line2D([], [], marker="o", color=colors[w], linestyle="-", linewidth=2, alpha=0.8,
                          label=f"Window {w}") for w in colors]
    handles.append(plt.Line2D([], [], marker="|", color=INK_2, linestyle="none", markersize=10,
                              markeredgewidth=1.6, label="Volatility on random days (placebo)"))
    fig.legend(handles=handles, frameon=False, ncols=3, loc="upper left", bbox_to_anchor=(0.003, 0.875), fontsize=9)
    fig.subplots_adjust(wspace=0.05)
    raw = int((tests["p_value"] < 0.05).sum())
    _title(fig, "Russia-exposed instruments: no reaction to sanctions releases (DL-024, 40 pre-registered tests)",
           f"Each channel pooled over its instruments; overlapping releases grouped; hold-out not used. "
           f"Tests passing Holm: {int(tests['works'].sum())} of {len(tests)}; raw p < 0.05: {raw} "
           f"(about {0.05 * len(tests):.0f} expected by chance).\n"
           "The same method does see the invasion week (RBI about -20%, TTF up to +60%): "
           "large moves came with the war, not with later sanctions releases.", top=0.80, subtitle_y=0.95)
    fig.savefig(OUT / "09_extension_russia_exposed.png"); plt.close(fig)
    tests.round(5).to_csv(OUT / "09_extension_russia_exposed.csv", index=False)
    return tests


def release_prediction() -> pd.DataFrame:
    """DL-025: can GDELT news predict sanctions releases?"""
    folder = config.RESULTS / "release_prediction"
    metrics = pd.read_csv(folder / "metrics.csv")
    tests = pd.read_csv(folder / "primary_tests.csv")
    lead = pd.read_csv(folder / "lead_curve.csv")
    profile = pd.read_csv(folder / "news_profile.csv")
    major_file = folder / "news_profile_major_posthoc.csv"
    labels = {"R0": "Base rate", "R1": "Weekday", "R2": "Weekday + release history",
              "R3": "+ news (logistic)", "R4": "+ news (boosting)"}
    titles = {"A": "Release on day t", "B": "Release within t to t+2", "major": "Major release within t to t+2"}
    fig = plt.figure(figsize=(13, 8.6))
    grid = fig.add_gridspec(2, 6, height_ratios=[1, 1.15], hspace=0.75, wspace=1.1)
    for j, target in enumerate(("A", "B", "major")):
        ax = fig.add_subplot(grid[0, 2 * j:2 * j + 2])
        d = metrics[metrics["target"] == target].set_index("model").loc[list(labels)]
        colors = [AXIS, AXIS, ORANGE, BLUE, BLUE]
        ax.barh(range(5), d["average_precision"], color=colors, height=0.6)
        ax.axvline(d["base_rate"].iloc[0], color=INK_2, linewidth=1.2, linestyle=(0, (3, 2)))
        for i, v in enumerate(d["average_precision"]):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(5), [labels[m] for m in d.index] if j == 0 else [""] * 5)
        ax.invert_yaxis()
        ax.set_xlim(0, max(d["average_precision"].max() * 1.25, 0.1))
        ax.grid(axis="y", visible=False)
        sub = tests[tests["target"] == target]
        verdict = lambda r: ("worse" if r.ap_gain < 0 else "better") if r.p_holm < 0.05 else "no difference"
        note = ("News vs history:\n" + "\n".join(f"{labels[r.model]}: {r.ap_gain:+.3f}, {verdict(r)} (Holm p = {r.p_holm:.3f})"
                                                   for r in sub.itertuples())) if len(sub) else "Descriptive only"
        ax.set_title(f"{titles[target]}\n{int(d['n_positive'].iloc[0])} of {int(d['n_days'].iloc[0])} test days",
                     fontsize=10)
        ax.set_xlabel("Average precision (PR-AUC); dashed = base rate", fontsize=8.5)
        ax.text(0, -0.32, note, transform=ax.transAxes, fontsize=7.5, color=INK_2, va="top")

    ax = fig.add_subplot(grid[1, :3])
    ax.plot(lead["lead_days"], lead["ap_news"], color=BLUE, marker="o", linewidth=2, label="With news")
    ax.plot(lead["lead_days"], lead["ap_history"], color=ORANGE, marker="o", linewidth=2, label="Weekday + history only")
    ax.plot(lead["lead_days"], lead["base_rate"], color=INK_2, linewidth=1.2, linestyle=(0, (3, 2)), label="Base rate")
    ax.text(lead["lead_days"].iloc[-1] + 0.2, lead["ap_news"].iloc[-1], "With news", color=BLUE, va="center", fontsize=8.5)
    ax.text(lead["lead_days"].iloc[-1] + 0.2, lead["ap_history"].iloc[-1], "History only", color=ORANGE, va="center", fontsize=8.5)
    ax.text(lead["lead_days"].iloc[-1] + 0.2, lead["base_rate"].iloc[-1], "Base rate", color=INK_2, va="center", fontsize=8.5)
    ax.set_xlim(0.5, 12)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("News used up to day t minus this many days", fontsize=9)
    ax.set_ylabel("Average precision, release on day t", fontsize=9)
    ax.set_title("How far ahead does news help? It never beats history", fontsize=10)

    ax = fig.add_subplot(grid[1, 3:])
    series = [(profile, BLUE, "All releases (pre-registered)")]
    if major_file.exists():
        series.append((pd.read_csv(major_file), ORANGE, "Major releases (post hoc)"))
    for d, color, label in series:
        ax.fill_between(d["offset"], 100 * (d["mean"] - 1.96 * d["se"]), 100 * (d["mean"] + 1.96 * d["se"]),
                        color=color, alpha=0.15, linewidth=0)
        ax.plot(d["offset"], 100 * d["mean"], color=color, linewidth=2, marker="o", markersize=4, label=label)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.axvline(0, color=INK_2, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.set_xlabel("Days from release (0 = release day)", fontsize=9)
    ax.set_ylabel("Sanctions-topic share vs days -30 to -11, pp", fontsize=9)
    ax.set_title("Sanctions news around releases", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _title(fig, "Can news predict sanctions releases? No (DL-025, 4 pre-registered tests, 0 pass)",
           "Walk-forward over weekdays, 2024-03 to 2026-07; news only up to the day before; hold-out not used. "
           "Coverage jumps on the release day, not before it,\n"
           "except a small rise (1-2 pp) in the week before major releases (post hoc, 30 releases), "
           "too weak for a model to use.", top=0.82, subtitle_y=0.95)
    fig.savefig(OUT / "10_release_prediction.png"); plt.close(fig)
    metrics.round(5).to_csv(OUT / "10_release_prediction.csv", index=False)
    return metrics


def newsworthiness() -> pd.DataFrame:
    """DL-026: which releases get more sanctions coverage?"""
    folder = config.RESULTS / "newsworthiness"
    data = pd.read_csv(folder / "dataset.csv", parse_dates=["date"]).set_index("date")
    shap_summary = pd.read_csv(folder / "shap_summary.csv", index_col=0)
    metrics = pd.read_csv(folder / "oos_metrics.csv").set_index("model")
    tests = pd.read_csv(folder / "primary_tests.csv")
    y = data["abnormal_outcome"]
    names = {"days_since_invasion": "Time since invasion", "severity_max": "Severity", "dir_tightening": "Tightening",
             "log_designated": "Entities designated (log)", "sector_energy": "Energy sector",
             "prior_30d": "Releases in previous 30 days", "dow_fri": "Friday", "prior_7d": "Releases in previous 7 days",
             "issuer_ofac": "Issued by OFAC", "sector_territorial_integrity": "Territorial-integrity sector"}

    def group_dots(ax, groups, labels, title, xlabel):
        stats_ = y.groupby(groups, observed=True).agg(["mean", "std", "size"])
        x = np.arange(len(stats_))
        half = 1.96 * stats_["std"] / np.sqrt(stats_["size"])
        ax.vlines(x, stats_["mean"] - half, stats_["mean"] + half, color=BLUE, linewidth=2, alpha=0.45)
        ax.scatter(x, stats_["mean"], s=40, color=BLUE, edgecolor=SURFACE, linewidth=1.3, zorder=3)
        for xi, (m, n) in enumerate(zip(stats_["mean"], stats_["size"])):
            ax.text(xi + 0.08, m, f"{m:+.1f}  (n={n})", fontsize=8, color=INK, va="center")
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.set_xticks(x, labels)
        ax.set_xlim(-0.4, len(x) - 0.2)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("Extra sanctions news, pp (95% CI)", fontsize=9)
        ax.grid(axis="x", visible=False)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    sev = tests.iloc[1]
    group_dots(axes[0, 0], data["severity_max"].astype(int), ["1 (routine)", "2", "3 (major)"],
               f"Severity: +{sev['estimate']:.1f} pp per level (Holm p = {sev['p_holm']:.3f})", "Severity of the releases that day")
    bins = pd.cut(data["prior_30d"], [-1, 2, 5, 8, 30], labels=["0-2", "3-5", "6-8", "9+"])
    group_dots(axes[1, 0], bins, ["0-2", "3-5", "6-8", "9+"],
               "Busy months: each release stands out less (descriptive)", "Releases in the previous 30 days")
    group_dots(axes[1, 1], data.index.year, [str(v) for v in sorted(set(data.index.year))],
               "Attention does not fade (time trend p = 0.15 after Holm)", "Year")

    ax = axes[0, 1]
    top = shap_summary.head(10)
    ax.barh(range(len(top)), top["mean_abs_shap"], color=BLUE, height=0.6)
    ax.set_yticks(range(len(top)), [names.get(i, i) for i in top.index])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(top["mean_abs_shap"]):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, top["mean_abs_shap"].max() * 1.2)
    ax.set_xlabel("Mean |SHAP|, pp (boosting model, descriptive)", fontsize=9)
    ax.set_title("What the boosting model relies on", fontsize=10.5)
    fig.subplots_adjust(hspace=0.45, wspace=0.42)
    _title(fig, "What makes a sanction newsworthy? Mainly its severity (DL-026, 3 pre-registered tests, 1 passes)",
           f"{len(data)} release dates, 2022-03 to 2026-07; outcome = extra share of sanctions articles on day 0-1 "
           "vs days -30 to -6; hold-out not used.\n"
           f"Explains the average, but cannot forecast single releases: out-of-sample R² = "
           f"{metrics.loc['boosting', 'r2_oos']:.2f} (boosting), {metrics.loc['ols', 'r2_oos']:.2f} (OLS) vs the mean.",
           top=0.85, subtitle_y=0.955)
    fig.savefig(OUT / "11_newsworthiness.png"); plt.close(fig)
    shap_summary.round(5).to_csv(OUT / "11_newsworthiness_shap.csv")
    return shap_summary


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    events_per_quarter()
    event_study()
    metrics = pd.read_csv(config.RESULTS / "metrics.csv")
    metrics = metrics[(metrics["split"] == "cv") & (metrics["status"] == "ok")]
    model_accuracy(metrics)
    rmse_vs_baseline(metrics)
    if (config.RESULTS / "volatility_significance.csv").exists():
        volatility_by_asset()
    if (config.RESULTS / "targeted_event_study.csv").exists():
        targeted_event_study()
    if (config.RESULTS / "reactions" / "reaction_tests.csv").exists():
        reactions()
    if config.GOLD_VOLATILITY_PREDICTIONS.exists():
        commodity_har()
    if (config.RESULTS / "extension" / "extension_tests.csv").exists():
        extension()
    if (config.RESULTS / "release_prediction" / "metrics.csv").exists():
        release_prediction()
    if (config.RESULTS / "newsworthiness" / "dataset.csv").exists():
        newsworthiness()
    print(f"Figures and data written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
