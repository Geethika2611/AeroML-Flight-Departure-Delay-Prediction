"""Will This Flight Leave Late? - a small Streamlit front end for the final model.

Run from the project root (after the pipeline has produced the model and features):

    streamlit run app/app.py
"""
from __future__ import annotations

import sys
from datetime import date, time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictor as P  # noqa: E402

st.set_page_config(page_title="Will This Flight Leave Late?", page_icon="✈️", layout="wide")

AIRLINES = {"AA": "American", "AS": "Alaska", "B6": "JetBlue", "DL": "Delta", "F9": "Frontier",
            "G4": "Allegiant", "MQ": "Envoy (American Eagle)", "OH": "PSA (American Eagle)",
            "OO": "SkyWest", "UA": "United", "WN": "Southwest", "YX": "Republic"}
WEATHER_OPTIONS = {"unknown": "Don't know (typical)", "clear": "Clear", "rain": "Rain",
                   "low_vis": "Low clouds / poor visibility", "fog": "Fog / mist", "snow": "Snow",
                   "thunder": "Thunderstorms"}
INBOUND_OPTIONS = {"unknown": "Don't know", "first": "First flight of the day (plane parked overnight)",
                   "on_time": "Incoming plane is on time", "late": "Incoming plane is running late"}
AIRPORT_OPTIONS = {"unknown": "Don't know (typical)", "calm": "Running smoothly",
                   "some": "Some delays", "heavy": "Heavy delays"}


# --------------------------------------------------------------------------------------
# cached resources
# --------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the model...")
def model():
    pipe, cols = P.load_model()
    return pipe, cols, P.make_explainer(pipe), P.load_threshold()


@st.cache_resource(show_spinner="Loading recent flight data...")
def reference() -> pd.DataFrame:
    return P.load_reference()


@st.cache_resource(show_spinner="Loading the 2026 test flights...")
def test_index() -> pd.DataFrame:
    return P.load_test_index()


@st.cache_resource
def airport_names() -> dict[str, str]:
    try:
        import airportsdata
        return {k: f"{v['city']} - {v['name']}" for k, v in airportsdata.load("IATA").items()}
    except Exception:  # pragma: no cover - names are cosmetic
        return {}


def ap_label(code: str) -> str:
    name = airport_names().get(code)
    return f"{code} - {name}" if name else code


def al_label(code: str) -> str:
    return f"{code} - {AIRLINES.get(code, code)}"


def hhmm(hour: float) -> str:
    m = int(round(hour * 60)) % (24 * 60)
    return f"{m // 60:02d}:{m % 60:02d}"


# --------------------------------------------------------------------------------------
# result display (shared by both tabs)
# --------------------------------------------------------------------------------------
def contribution_chart(groups: pd.DataFrame) -> alt.Chart:
    dark = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
    late_c, ontime_c = ("#ef5a50", "#338ced") if dark else ("#e0473f", "#257de0")
    g = groups.copy()
    g["direction"] = g["shap"].map(lambda v: "Pushes toward LATE" if v > 0 else "Pushes toward ON TIME")
    g["strength"] = g["shap"].abs().map(lambda v: "strong" if v > 1 else "moderate" if v > 0.3 else "weak")
    lim = max(0.5, float(g["shap"].abs().max()) * 1.1)
    return (
        alt.Chart(g)
        .mark_bar(cornerRadiusEnd=4, height=14)
        .encode(
            x=alt.X("shap:Q", title="<- pushes toward ON TIME        pushes toward LATE ->",
                    scale=alt.Scale(domain=[-lim, lim]), axis=alt.Axis(labels=False, ticks=False, grid=False)),
            y=alt.Y("group:N", sort=list(g["group"]), title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color("direction:N", title=None,
                            scale=alt.Scale(domain=["Pushes toward LATE", "Pushes toward ON TIME"],
                                            range=[late_c, ontime_c]),
                            legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("group:N", title="Factor"), alt.Tooltip("direction:N", title="Effect"),
                     alt.Tooltip("strength:N", title="Strength"),
                     alt.Tooltip("shap:Q", title="SHAP (log-odds)", format="+.2f")],
        )
        .properties(height=36 * len(g) + 20)
    )


def show_result(p: float, X: pd.DataFrame, typical: float | None = None, typical_label: str = ""):
    pipe, _, explainer, thr = model()
    late = p >= thr
    c1, c2, c3 = st.columns([1.2, 1, 1])
    with c1:
        if late:
            st.error(f"### ⚠️ Predicted: LATE\nLikely to leave **15+ minutes late**.")
        else:
            st.success(f"### ✅ Predicted: ON TIME\nLikely to leave **within 15 minutes** of schedule.")
    c2.metric("Chance of leaving 15+ min late", f"{p:.0%}")
    if typical is not None:
        c3.metric(typical_label, f"{typical:.0%}", delta=f"{(p - typical) * 100:+.0f} pts vs this flight",
                  delta_color="off")
    st.progress(min(max(p, 0.0), 1.0))
    st.caption(f"The model says LATE when the chance is at least {thr:.0%}. That cut-off was chosen on "
               "2025 validation data (it gives the best F1 score), so a flight can be flagged LATE "
               "even when the chance is below 50%.")

    feats, groups, base_p = P.explain(pipe, explainer, X)
    st.subheader("Why?")
    st.altair_chart(contribution_chart(groups), width="stretch")
    top = feats.head(8).copy()
    top["Effect"] = top["shap"].map(lambda v: "↑ toward LATE" if v > 0 else "↓ toward ON TIME")
    top["Value"] = [P.format_value(f, v) for f, v in zip(top["feature"], top["value"])]
    st.markdown("**Biggest individual factors**")
    st.dataframe(top.rename(columns={"label": "Factor", "group": "Group"})[["Factor", "Value", "Effect", "Group"]],
                 hide_index=True, width="stretch")
    st.caption(f"Bars are SHAP contributions from the model itself. An average flight starts at about "
               f"{base_p:.0%}; each factor pushes the chance up (red) or down (blue).")


# --------------------------------------------------------------------------------------
# page
# --------------------------------------------------------------------------------------
st.title("✈️ Will This Flight Leave Late?")
st.markdown("Predicts, **2 hours before departure**, whether a flight from one of the 10 busiest US "
            "airports will leave **15 minutes or more** late. Uses the project's final LightGBM model "
            "(2026 test set: ROC-AUC 0.852, PR-AUC 0.756).")

missing = P.missing_files()
if missing:
    st.error("Some files the app needs are missing. Run the pipeline first (see README, *Reproduce*):\n\n"
             + "\n".join(f"- `{m.relative_to(P.ROOT)}`" for m in missing))
    st.stop()

tab_new, tab_past, tab_about = st.tabs(["Predict a flight", "Check a past flight (2026)", "How this works"])

# ---------------------------------------------------------------- new flight
with tab_new:
    ref = reference()
    hubs = sorted(ref["origin"].unique())
    st.markdown("#### Your flight")
    a, b, c = st.columns(3)
    day = a.date_input("Date", value=date.today())
    dep = b.time_input("Scheduled departure (local time)", value=time(20, 30), step=300)
    flight_txt = c.text_input("Flight number (optional)", placeholder="e.g. 1234")
    a, b, c = st.columns(3)
    origin = a.selectbox("From", hubs, index=hubs.index("DFW") if "DFW" in hubs else 0, format_func=ap_label,
                         help="The model covers departures from the 10 busiest US airports.")
    carriers = sorted(ref.loc[ref["origin"] == origin, "carrier"].unique())
    carrier = b.selectbox("Airline", carriers, index=carriers.index("AA") if "AA" in carriers else 0,
                          format_func=al_label)
    dests = (ref.loc[(ref["origin"] == origin) & (ref["carrier"] == carrier), "dest"]
             .value_counts().index.tolist())
    dest = c.selectbox("To", dests, format_func=ap_label,
                       help="Destinations this airline flew from here recently, most frequent first.")

    st.markdown("#### What do you know 2 hours before departure? *(optional - leave as \"Don't know\")*")
    a, b = st.columns(2)
    inbound = a.radio("The plane flying this flight", list(INBOUND_OPTIONS), format_func=INBOUND_OPTIONS.get)
    inbound_delay, turn = 0, None
    if inbound == "late":
        inbound_delay = a.slider("Running late by (minutes)", 5, 240, 45, step=5)
    if inbound in ("on_time", "late"):
        turn = a.number_input("Minutes between its scheduled arrival here and your departure",
                              min_value=20, max_value=600, value=P.typical_turn(ref, carrier, origin, dest), step=5,
                              help="Pre-filled with the typical turnaround for this airline and route.")
    airport = b.radio(f"Departures at {origin} right now", list(AIRPORT_OPTIONS), format_func=AIRPORT_OPTIONS.get)
    wx_o = b.selectbox(f"Weather at {origin}", list(WEATHER_OPTIONS), format_func=WEATHER_OPTIONS.get)
    wind = None
    if b.checkbox(f"I know the wind speed at {origin}"):
        wind = b.slider("Wind (knots)", 0, 50, 10)
    wx_d = b.selectbox(f"Weather at {dest}", list(WEATHER_OPTIONS), format_func=WEATHER_OPTIONS.get)
    st.divider()

    if dest:
        flight_num = int(flight_txt) if flight_txt.strip().isdigit() else None
        if flight_txt.strip() and flight_num is None:
            st.warning("Flight number should be digits only - ignoring it.")
        inp = P.FlightInput(day=day, dep_time=dep, carrier=carrier, origin=origin, dest=dest, flight_num=flight_num,
                            inbound=inbound, inbound_delay=inbound_delay, turn_min=int(turn) if turn else None,
                            airport=airport, wx_origin=wx_o, wind_kt=wind, wx_dest=wx_d)
        pipe, cols, _, _ = model()
        X, notes = P.build_new_flight(inp, ref, cols)
        p = P.predict(pipe, X)
        route = ref[(ref["carrier"] == carrier) & (ref["origin"] == origin) & (ref["dest"] == dest)]
        typical = float(route["LATE"].mean()) if len(route) >= P.MIN_POOL else None
        num = f" {flight_num}" if flight_num else ""
        st.markdown(f"### {carrier}{num} · {origin} → {dest} · {day:%a %d %b %Y} at {dep:%H:%M}")
        show_result(p, X, typical, f"Late rate on this route, last {P.REF_DAYS} days")
        with st.expander("How your inputs were turned into the model's 95 features"):
            for n in notes:
                st.markdown(f"- {n}")
            st.markdown("- Time of day, day of week and distance to holidays are computed exactly from your date "
                        "and time.\n- Anything you left as *Don't know* uses the typical value for this "
                        "flight/route/airport at this hour in the most recent data.")
            if pd.Timestamp(day) > ref["sched_date"].max():
                st.markdown(f"- Your date is after the last day of data ({ref['sched_date'].max():%d %b %Y}), "
                            "so the *recent track record* is as of that day.")

# ---------------------------------------------------------------- past flight
with tab_past:
    st.markdown("Pick a real flight from the 2026 test period (never seen in training) and compare the model's "
                "prediction - made 2 hours before departure - with what actually happened.")
    idx = test_index()
    lo, hi = idx["sched_date"].min().date(), idx["sched_date"].max().date()
    if P.demo_mode():
        st.caption(f"Online demo: flights from {lo:%d %b} to {hi:%d %b %Y} are included. Run the full pipeline "
                   "locally to browse the whole January-September 2026 test period.")
    a, b, c = st.columns(3)
    default_day = min(max(date(2026, 7, 3), lo), hi)
    pday = a.date_input("Date", value=default_day, min_value=lo, max_value=hi, key="pday")
    day_rows = idx[idx["sched_date"] == pd.Timestamp(pday)]
    porigin = b.selectbox("From", sorted(day_rows["origin"].unique()), format_func=ap_label, key="porigin")
    rows = day_rows[day_rows["origin"] == porigin]
    pcarrier = c.selectbox("Airline", ["(all)"] + sorted(rows["carrier"].unique()),
                           format_func=lambda x: x if x == "(all)" else al_label(x), key="pcarrier")
    if pcarrier != "(all)":
        rows = rows[rows["carrier"] == pcarrier]
    rows = rows.sort_values("dep_hour")
    labels = {r.fid: f"{hhmm(r.dep_hour)}  {r.carrier} {r.flight_num}  → {r.dest}" for r in rows.itertuples()}
    fid = st.selectbox(f"Flight ({len(rows):,} that day)", list(labels), format_func=labels.get, key="pfid")
    if fid is not None:
        r = rows[rows["fid"] == fid].iloc[0]
        pipe, cols, _, thr = model()
        X = P.past_flight_row(int(fid), r["sched_date"])[cols]
        st.markdown(f"### {r['carrier']} {r['flight_num']} · {r['origin']} → {r['dest']} · "
                    f"{r['sched_date']:%a %d %b %Y} at {hhmm(r['dep_hour'])}")
        actual_late = bool(r["LATE"])
        predicted_late = r["p"] >= thr
        delay = r["dep_delay"]
        verdict = "✅ The model was right." if actual_late == predicted_late else "❌ The model was wrong."
        what = (f"left **{delay:.0f} min late**" if delay > 0 else
                f"left **{-delay:.0f} min early**" if delay < 0 else "left **exactly on time**")
        st.info(f"**What actually happened:** it {what} → **{'LATE' if actual_late else 'ON TIME'}**. {verdict}")
        show_result(float(r["p"]), X)

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown(f"""
**What the model predicts.** For a scheduled departure from one of the 10 busiest US airports, the chance that
it leaves **15 minutes or more** late, using only what is known **2 hours before** departure.

**How it was built.** LightGBM trained on US BTS on-time data for 2025 plus METAR weather, with 95 features in six
groups: schedule, airline & airports, incoming aircraft, delays already happening, recent track record, and
weather. Hyper-parameters were tuned on June-July 2025, models compared on Aug-Nov 2025, and the final model was
tested once on Jan-Sep 2026 (ROC-AUC 0.852, PR-AUC 0.756).

**The two tabs.**
- *Check a past flight* uses the **real** 95 features of a 2026 test flight and the model's stored prediction,
  so it shows exactly what the project's model did.
- *Predict a flight* is a **what-if** tool. The real model gets its live inputs (incoming aircraft, airport
  delays, weather) from data feeds this app doesn't have, so you supply them. Whatever you leave as
  "Don't know" is filled with typical values from the last {P.REF_DAYS} days of data. The prediction is only as
  good as what you tell it, and the most important input by far is **how late the incoming plane is**.

**Reading the "Why?" chart.** The bars are SHAP values: how much each group of features moved this prediction
away from an average flight, on the model's internal (log-odds) scale.
""")
