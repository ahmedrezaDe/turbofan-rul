"""Streamlit dashboard: remaining-life prediction for NASA C-MAPSS turbofan engines."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.data import load_subset
from src.model import MAX_RUL, SENSORS, predict_rul, train_model, true_rul_per_cycle

REPO_URL = "https://github.com/ahmedrezaDe/turbofan-rul"
URGENT, PLAN = 30, 75  # status thresholds in cycles

st.set_page_config(page_title="Jet Engine RUL Prediction", page_icon="✈️", layout="wide")


@st.cache_data(show_spinner="Loading NASA C-MAPSS data...")
def get_data():
    return load_subset("FD001")


@st.cache_resource(show_spinner="Training the model...")
def get_model(_train):
    return train_model(_train)


def status(rul: float) -> str:
    if rul < URGENT:
        return "🔴 Maintenance now"
    if rul < PLAN:
        return "🟠 Plan maintenance"
    return "🟢 Healthy"


train, test, test_rul = get_data()
model = get_model(train)
test = test.copy()
test["predicted_RUL"] = predict_rul(model, test)

# ---------- Header ----------
st.title("Jet Engine Remaining-Life Prediction")
st.markdown(
    "Predicting how many flight cycles a turbofan engine has left before it fails, "
    "from its sensor readings. Data: NASA C-MAPSS (FD001), 100 simulated test engines. "
    f"Model: Random Forest · [Code and analysis on GitHub]({REPO_URL})"
)

fleet_tab, engine_tab, about_tab = st.tabs(["Fleet overview", "Engine detail", "About the model"])

# ---------- Fleet overview ----------
with fleet_tab:
    latest = test.groupby("unit").last()
    fleet = pd.DataFrame({
        "Engine": latest.index,
        "Cycles flown": latest["cycle"].values,
        "Predicted RUL": latest["predicted_RUL"].round().astype(int).values,
        "True RUL": test_rul.clip(upper=MAX_RUL).values,
    })
    fleet["Status"] = fleet["Predicted RUL"].apply(status)
    fleet = fleet.sort_values("Predicted RUL").reset_index(drop=True)

    rmse = float(np.sqrt(np.mean((fleet["Predicted RUL"] - fleet["True RUL"]) ** 2)))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Engines", len(fleet))
    c2.metric("🔴 Maintenance now", int((fleet["Predicted RUL"] < URGENT).sum()))
    c3.metric("🟠 Plan maintenance", int(fleet["Predicted RUL"].between(URGENT, PLAN - 1e-9).sum()))
    c4.metric("Test RMSE", f"{rmse:.1f} cycles")

    st.subheader("Predicted vs true remaining life")
    points = alt.Chart(fleet).mark_circle(size=60, opacity=0.8).encode(
        x=alt.X("True RUL", title="True RUL (cycles)", scale=alt.Scale(domain=[0, MAX_RUL + 5])),
        y=alt.Y("Predicted RUL", title="Predicted RUL (cycles)", scale=alt.Scale(domain=[0, MAX_RUL + 5])),
        tooltip=["Engine", "Predicted RUL", "True RUL", "Status"],
    )
    diagonal = alt.Chart(pd.DataFrame({"x": [0, MAX_RUL], "y": [0, MAX_RUL]})).mark_line(
        color="gray", strokeDash=[4, 4]).encode(x="x", y="y")
    st.altair_chart(diagonal + points, width="stretch")
    st.caption("Each dot is one engine. Dots on the diagonal are perfect predictions. "
               f"RUL is capped at {MAX_RUL} cycles: above that, engines show no measurable wear.")

    st.subheader("Maintenance priority list")
    st.dataframe(fleet, hide_index=True, width="stretch")

# ---------- Engine detail ----------
with engine_tab:
    left, right = st.columns([1, 3])
    with left:
        unit = st.selectbox("Engine", sorted(test["unit"].unique()),
                            index=int(fleet.loc[0, "Engine"]) - 1,
                            help="Defaults to the engine with the lowest predicted RUL.")
        engine = test[test["unit"] == unit].copy()
        engine["True RUL"] = true_rul_per_cycle(engine, test_rul[unit])
        max_cycle = int(engine["cycle"].max())
        upto = st.slider("Replay up to cycle", 1, max_cycle, max_cycle,
                         help="Move back in time to see what the model predicted earlier in this engine's life.")
        now = engine[engine["cycle"] <= upto]
        pred, true = float(now["predicted_RUL"].iloc[-1]), float(now["True RUL"].iloc[-1])
        st.metric("Predicted RUL", f"{pred:.0f} cycles")
        st.metric("True RUL", f"{true:.0f} cycles", delta=f"{round(pred) - round(true):+d} prediction error",
                  delta_color="off")
        st.markdown(f"**Status:** {status(pred)}")

    with right:
        st.subheader(f"Engine {unit}: predicted vs true remaining life")
        st.line_chart(now.set_index("cycle")[["predicted_RUL", "True RUL"]]
                      .rename(columns={"predicted_RUL": "Predicted RUL"}), height=280)
        importance = pd.Series(model.feature_importances_, index=SENSORS).sort_values(ascending=False)
        chosen = st.multiselect("Sensors", SENSORS, default=list(importance.index[:4]),
                                help="Defaults to the four sensors the model relies on most.")
        if chosen:
            st.subheader("Sensor readings")
            cols = st.columns(2)
            for i, sensor in enumerate(chosen):
                with cols[i % 2]:
                    chart = alt.Chart(now).mark_line().encode(
                        x=alt.X("cycle", title="Cycle"),
                        y=alt.Y(sensor, title=sensor, scale=alt.Scale(zero=False)),
                    ).properties(height=180)
                    st.altair_chart(chart, width="stretch")

# ---------- About ----------
with about_tab:
    st.markdown(f"""
**Problem.** Engines degrade at different rates, so fixed maintenance intervals either replace parts too early or risk failures.
Predicting remaining useful life (RUL) per engine allows maintenance to be scheduled just in time.

**Data.** NASA's C-MAPSS turbofan degradation simulation, subset FD001: 100 training engines run to failure,
100 test engines whose records stop before failure, 21 sensors per cycle. Seven near-constant sensors are dropped.

**Model.** A Random Forest (200 trees) trained on the 14 informative sensors, with RUL capped at {MAX_RUL} cycles.
It beat a mean-value baseline (validation RMSE 41.5) and Linear Regression (21.2), reaching 19.0 on held-out engines
and **{rmse:.1f} on the official test set**. Rolling-window features were tested and did not improve the result.

**Statuses** use illustrative thresholds: below {URGENT} cycles = maintenance now, below {PLAN} = plan maintenance.

Full analysis in the notebooks: [{REPO_URL}]({REPO_URL})

Built by Ahmed Reza, an aspiring Engineer.
""")
