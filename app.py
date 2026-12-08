"""Streamlit app: forecast demand and warn about expiry risk."""
import joblib
import streamlit as st

from features import CATEGORIES, FEATURES, load_data, make_features

st.title("Medicine Demand Forecaster")

try:
    data = load_data("salesweekly.csv")
    models = joblib.load("models.joblib")
except FileNotFoundError:
    st.error("Put salesweekly.csv in this folder and run: python train.py")
    st.stop()

category = st.selectbox("Drug category (ATC code)", CATEGORIES)
sales = data[category]

st.subheader("Past weekly sales")
st.line_chart(sales)

info = models[category]
latest = make_features(sales)[FEATURES].iloc[[-1]]
if info["model"] is None:
    prediction = float(latest["this_week"].iloc[0])
else:
    prediction = float(info["model"].predict(latest)[0])
prediction = max(0.0, prediction)

st.metric("Predicted sales for the week after the data ends", f"{prediction:.1f} units")
st.caption(f"Data ends {sales.index[-1].date()}. Method: {info['name']}. "
           f"Typical test error: {info['test_mae']:.1f} units.")

st.subheader("Expiry risk (enter sample values)")
stock = st.number_input("Units in this batch", min_value=0, value=100)
weeks = st.number_input("Weeks until expiry", min_value=0, value=4)

# Simple assumption: demand stays the same and this batch is sold first
expected = prediction * weeks
at_risk = max(0.0, stock - expected)
st.write(f"Expected sales before expiry:{expected:.0f} units.")
st.write(f"Units at risk:{at_risk:.0f}")
if stock == 0:
    st.info("No stock in this batch.")
elif at_risk > 0:
    st.warning(f"About {at_risk:.0f} units may remain unsold at expiry.")
else:
    st.success("The forecast suggests this batch may sell before expiry.")

st.caption("A prototype estimate, not a stocking guarantee. "
           "Longer periods are less reliable.")
