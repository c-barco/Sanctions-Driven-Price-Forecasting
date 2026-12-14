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
    print(f"Figures and data written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
