"""Exploratory data analysis (development period only: calendar year 2025).

The 2026 test period is deliberately excluded from EDA so that no modelling decision
can be informed by test-period patterns. Outputs: figures in ``outputs/figures/eda_*``
and the numeric summary ``outputs/tables/eda_summary.json`` used by the report.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.utils.config import load_config, project_path
from src.utils.logging import get_logger
from src.utils.plotting import INK2, PALETTE, plt, save

log = get_logger(__name__)


def _rate_ci(k, n):
    p = k / n
    return p, 1.96 * np.sqrt(p * (1 - p) / n)


def run() -> dict:
    cfg = load_config()
    fl = pd.read_parquet(project_path("processed") / "flights_national.parquet",
                         filters=[("sched_date", "<=", pd.Timestamp(cfg["split"]["dev_end"]))])   # dev only
    hubs = pd.read_csv(project_path("tables") / "hub_airports.csv", index_col=0).index.tolist()
    dev_end = pd.Timestamp(cfg["split"]["dev_end"])
    fl = fl[fl["sched_date"] <= dev_end]
    fl["origin"] = fl["origin"].astype(str)
    fl["carrier"] = fl["carrier"].astype(str)
    el = fl[fl["target_eligible"]]
    hub = el[el["origin"].isin(hubs)]
    S: dict = {}

    # ---------------- data understanding ----------------
    S["national_rows_dev"] = int(len(fl))
    S["national_eligible_dev"] = int(len(el))
    S["n_airports"] = int(pd.concat([fl["origin"], fl["dest"].astype(str)]).nunique())
    S["n_carriers"] = int(fl["carrier"].nunique())
    S["n_routes"] = int(fl.groupby(["origin", "dest"], observed=True).ngroups)
    S["n_tails"] = int(fl["tail"].nunique())
    S["tail_missing_rate"] = float(fl["tail"].isna().mean())
    S["cancel_rate"] = float(fl["cancelled"].mean())
    S["divert_rate"] = float(fl["diverted"].mean())
    S["late_rate_national"] = float(el["LATE"].mean())
    S["late_rate_hubs"] = float(hub["LATE"].mean())
    S["hub_rows_dev"] = int(len(hub))
    q = el["dep_delay"].quantile([0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).round(1)
    S["dep_delay_quantiles"] = {str(k): float(v) for k, v in q.items()}
    S["share_early_or_ontime"] = float((el["dep_delay"] <= 0).mean())
    S["carriers"] = sorted(fl["carrier"].unique().tolist())
    S["cancel_codes"] = fl.loc[fl["cancelled"], "CancellationCode"].value_counts(normalize=True).round(3).to_dict()

    # 1. delay distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    d = el["dep_delay"].clip(-30, 240)
    axes[0].hist(d, bins=np.arange(-30, 242, 2), color=PALETTE[0])
    axes[0].axvline(15, color=PALETTE[1], lw=1.5)
    axes[0].text(17, axes[0].get_ylim()[1] * 0.85, "15-min LATE threshold", color=INK2)
    axes[0].set(title="Departure delay distribution (national, 2025)", xlabel="Departure delay (min, clipped to [-30, 240])",
                ylabel="Flights")
    axes[0].set_yscale("log")
    xs = np.arange(0, 181)
    surv = [(el["dep_delay"] >= x).mean() for x in xs]
    axes[1].plot(xs, surv, color=PALETTE[0])
    axes[1].axvline(15, color=PALETTE[1], lw=1.5)
    axes[1].set(title="Share of flights delayed at least x minutes", xlabel="x (minutes)", ylabel="P(delay >= x)")
    S["share_ge_15"] = float((el["dep_delay"] >= 15).mean())
    S["share_ge_60"] = float((el["dep_delay"] >= 60).mean())
    save(fig, "eda_01_delay_distribution")

    # 2. hour-of-day and day-of-week (hub departures)
    hub = hub.assign(hour=(hub["sched_dep_local_min"] // 60).astype(int), dow=hub["sched_date"].dt.day_of_week)
    fig = plt.figure(figsize=(11, 4.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1], hspace=0.08)
    ax_r, ax_v = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    axes = [ax_r, fig.add_subplot(gs[:, 1])]
    g = hub.groupby("hour")["LATE"].agg(["mean", "size"])
    g = g[g["size"] >= 1000]            # hide hours with too few flights for a stable rate
    ax_r.plot(g.index, g["mean"], marker="o", ms=4, color=PALETTE[0])
    ax_r.set(title="LATE rate by scheduled departure hour (hubs)", ylabel="LATE rate", xticklabels=[])
    ax_v.bar(g.index, g["size"] / 1000, color=PALETTE[0], width=0.7)
    ax_v.set(xlabel="Local scheduled hour (hours with >= 1,000 flights)", ylabel="Flights (k)")
    ax_v.set_xlim(ax_r.get_xlim())
    S["late_by_hour"] = g["mean"].round(4).to_dict()
    g = hub.groupby("dow")["LATE"].mean()
    axes[1].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], g.values, color=PALETTE[0], width=0.6)
    axes[1].set(title="LATE rate by day of week (hubs)", ylabel="LATE rate")
    for i, v in enumerate(g.values):
        axes[1].text(i, v + 0.004, f"{v:.1%}", ha="center", color=INK2, fontsize=8.5)
    S["late_by_dow"] = g.round(4).to_dict()
    save(fig, "eda_02_hour_dow")

    # 3. monthly / daily
    fl_m = fl.assign(month=fl["sched_date"].dt.month)
    mon = fl_m.groupby("month").agg(late=("LATE", "mean"), cancel=("cancelled", "mean"), divert=("diverted", "mean"))
    daily = hub.groupby("sched_date")["LATE"].mean()
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), height_ratios=[1.3, 1])
    axes[0].plot(daily.index, daily.values, color=PALETTE[0], lw=1.2)
    axes[0].plot(daily.index, daily.rolling(14, center=True).mean(), color=PALETTE[1], lw=2, label="14-day mean")
    worst = daily.nlargest(5)
    for dt, v in worst.items():
        axes[0].annotate(dt.strftime("%b %d"), (dt, v), xytext=(0, 4), textcoords="offset points", ha="center",
                         fontsize=8, color=INK2)
    axes[0].set(title="Daily LATE rate at the 10 hub airports (development period)", ylabel="LATE rate")
    axes[0].legend(loc="upper left")
    axes[1].bar(mon.index - 0.2, mon["cancel"] * 100, width=0.4, color=PALETTE[1], label="cancelled %")
    axes[1].bar(mon.index + 0.2, mon["divert"] * 100, width=0.4, color=PALETTE[2], label="diverted %")
    axes[1].set(title="Cancellation and diversion rates by month (national)", xlabel="Month", ylabel="% of scheduled legs",
                xticks=range(1, 13))
    axes[1].legend()
    S["monthly"] = mon.round(4).to_dict()
    S["worst_days"] = {k.strftime("%Y-%m-%d"): round(float(v), 3) for k, v in worst.items()}
    S["daily_late_std"] = float(daily.std())
    save(fig, "eda_03_time_series")

    # 4. airports & carriers
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    g = hub.groupby("origin")["LATE"].agg(["sum", "size"])
    p, ci = _rate_ci(g["sum"], g["size"])
    o = p.sort_values().index
    axes[0].barh(o, p[o], xerr=ci[o], color=PALETTE[0], height=0.6)
    axes[0].set(title="LATE rate by hub origin", xlabel="LATE rate (95% CI)")
    S["late_by_origin"] = p.round(4).to_dict()
    g = el.groupby("carrier")["LATE"].agg(["sum", "size"])
    g = g[g["size"] > 20000]
    p, ci = _rate_ci(g["sum"], g["size"])
    o = p.sort_values().index
    axes[1].barh(o, p[o], xerr=ci[o], color=PALETTE[0], height=0.6)
    axes[1].set(title="LATE rate by reporting carrier (national)", xlabel="LATE rate (95% CI)")
    S["late_by_carrier"] = p.round(4).to_dict()
    save(fig, "eda_04_airports_carriers")

    # 5. route heatmap (hub origin x top destinations)
    top_dest = hub["dest"].astype(str).value_counts().head(20).index
    r = hub[hub["dest"].astype(str).isin(top_dest)].assign(dest=lambda x: x["dest"].astype(str))
    piv = r.pivot_table(index="origin", columns="dest", values="LATE", aggfunc="mean")
    cnt = r.pivot_table(index="origin", columns="dest", values="LATE", aggfunc="size")
    piv = piv.where(cnt >= 300)
    fig, ax = plt.subplots(figsize=(11, 4.4))
    im = ax.imshow(piv.values, cmap="Blues", aspect="auto", vmin=0.1, vmax=0.4)
    ax.set_xticks(range(len(piv.columns)), piv.columns, rotation=90)
    ax.set_yticks(range(len(piv.index)), piv.index)
    ax.grid(False)
    ax.set_title("Route LATE rate: hub origin x 20 busiest destinations (cells with >= 300 flights)")
    fig.colorbar(im, ax=ax, label="LATE rate", shrink=0.85)
    rr = r.groupby(["origin", "dest"])["LATE"].agg(["mean", "size"])
    rr = rr[rr["size"] >= 300]
    S["route_late_range"] = [float(rr["mean"].min()), float(rr["mean"].max())]
    save(fig, "eda_05_route_heatmap")

    # 6. delay causes (descriptive; outcome-like -> never features)
    causes = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
    c = el[causes].sum()
    c = c / c.sum()
    S["delay_cause_minutes_share"] = c.round(4).to_dict()
    fig, ax = plt.subplots(figsize=(7.5, 3))
    labels = ["Carrier", "Weather", "NAS (airspace)", "Security", "Late aircraft"]
    order = np.argsort(c.values)
    ax.barh(np.array(labels)[order], c.values[order], color=PALETTE[0], height=0.55)
    for i, v in enumerate(c.values[order]):
        ax.text(v + 0.005, i, f"{v:.1%}", va="center", color=INK2, fontsize=8.5)
    ax.set(title="Share of delay minutes by reported cause (national, arrivals >= 15 min late)", xlabel="Share of minutes")
    save(fig, "eda_06_delay_causes")

    # 7. delay propagation by rotation: previous-leg delay vs this leg LATE (descriptive)
    fl_sorted = fl.sort_values(["tail", "t_sched_dep"])
    prev_delay = fl_sorted.groupby("tail", observed=True)["dep_delay"].shift(1)
    same_day = (fl_sorted["t_sched_dep"] - fl_sorted.groupby("tail", observed=True)["t_sched_dep"].shift(1)) < 16 * 60
    pdf = pd.DataFrame({"prev": prev_delay, "late": fl_sorted["LATE"], "sd": same_day}).dropna()
    pdf = pdf[pdf["sd"]]
    bins = [-60, 0, 15, 30, 45, 60, 90, 120, 180, 10000]
    pdf["bin"] = pd.cut(pdf["prev"], bins)
    g = pdf.groupby("bin", observed=True)["late"].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(7.5, 3.3))
    labels = ["<=0", "0-15", "15-30", "30-45", "45-60", "60-90", "90-120", "120-180", ">180"]
    ax.bar(labels, g["mean"], color=PALETTE[0], width=0.6)
    for i, v in enumerate(g["mean"]):
        ax.text(i, v + 0.01, f"{v:.0%}", ha="center", color=INK2, fontsize=8.5)
    ax.set(title="Delay propagation: LATE rate vs. previous-leg departure delay (same aircraft)",
           xlabel="Previous leg departure delay (min)", ylabel="P(LATE)")
    S["propagation"] = dict(zip(labels, g["mean"].round(4)))
    save(fig, "eda_07_propagation")

    (project_path("tables") / "eda_summary.json").write_text(json.dumps(S, indent=2, default=str))
    log.info("EDA done")
    return S


def feature_eda() -> None:
    """Feature-level EDA on the development frame: missingness and correlation structure."""
    from src.features.engineering import CATEGORICAL, feature_groups, model_columns
    from src.models.evaluation import load_dev_frame

    X = load_dev_frame("T2h")
    cols = model_columns(X)
    groups = feature_groups(cols)
    miss = X[cols].isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0.001]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.22 * len(miss))))
    ax.barh(miss.index[::-1], miss.values[::-1], color=PALETTE[0], height=0.6)
    ax.set(title="Feature missingness (development frame, T-2h)", xlabel="Share missing")
    save(fig, "eda_08_missingness")
    miss.to_csv(project_path("tables") / "feature_missingness.csv")

    num = [c for c in cols if c not in CATEGORICAL]
    sel = (groups["schedule"][:4] + ["sched_dep_origin_1h", "sched_turn_min", "prev_dep_delay_est", "inbound_slack_est",
           "origin_late_frac_obs_60m", "origin_late_known_frac_120m", "network_late_frac_obs_60m",
           "hist_origin_late_rate_7d", "hist_flightnum_late_rate_28d", "hist_route_late_rate_28d",
           "wx_origin_vis_mi", "wx_origin_gust_kt", "wx_origin_thunder_any_3h", "wx_origin_flight_cat"])
    sel = [c for c in sel if c in num]
    s = X.sample(200000, random_state=0)
    corr = s[sel + ["LATE"]].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=7.5)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            if abs(corr.values[i, j]) >= 0.3 and i != j:
                ax.text(j, i, f"{corr.values[i, j]:.1f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(corr.values[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman correlation")
    ax.set_title("Spearman correlations of selected features and LATE (dev sample)")
    save(fig, "eda_09_correlation")
    corr["LATE"].drop("LATE").sort_values().to_csv(project_path("tables") / "feature_spearman_with_late.csv")


def split_timeline() -> None:
    """Diagram of the temporal split design (dates only; no labels or test data used)."""
    import matplotlib.dates as mdates

    from src.models.splits import make_folds

    cfg = load_config()["split"]
    folds = make_folds("tuning") + make_folds("eval")
    fig, ax = plt.subplots(figsize=(11, 3.6))
    rows = [(f.name, f.train_start, f.train_end, f.val_start, f.val_end) for f in folds]
    rows.append(("TEST", pd.Timestamp(cfg["model_start"]), pd.Timestamp(cfg["dev_end"]),
                 pd.Timestamp(cfg["test_start"]), pd.Timestamp(cfg["test_end"])))
    for i, (name, ts, te, vs, ve) in enumerate(rows[::-1]):
        ax.barh(i, (te - ts).days + 1, left=ts, color="#c6d9f0", height=0.55)
        col = PALETTE[1] if name == "TEST" else (PALETTE[6] if name.startswith("T") else PALETTE[0])
        ax.barh(i, (ve - vs).days + 1, left=vs, color=col, height=0.55)
        ax.text(vs + pd.Timedelta(days=(ve - vs).days / 2), i, "test (2026)" if name == "TEST" else "val", ha="center",
                va="center", color="white", fontsize=8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.axvspan(pd.Timestamp("2025-01-01"), pd.Timestamp(cfg["model_start"]), color="#eeeeee", zorder=0)
    ax.text(pd.Timestamp("2025-01-03"), len(rows) - 0.4, "warm-up\n(history only)", fontsize=7.5, color=INK2, va="top")
    ax.set(title="Temporal split design (training window | 1 gap day | validation month / test period)", xlabel="Local scheduled departure date")
    ax.grid(axis="y", visible=False)
    save(fig, "x00_split_timeline")


if __name__ == "__main__":
    run()
    feature_eda()
    split_timeline()
