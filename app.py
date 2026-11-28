"""Streamlit web app:  streamlit run app.py"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import load_model

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 House Price Predictor")

try:
    model, meta = load_model()
except FileNotFoundError:
    st.error("No trained model found. Run `python -m src.train` first.")
    st.stop()

st.caption(f"Model: {meta['metrics']['model']}  |  R² = {meta['metrics']['R2']:.3f}")

values = {}
cols = st.columns(2)
for i, feat in enumerate(meta["features"]):
    r = meta["ranges"][feat]
    with cols[i % 2]:
        values[feat] = st.slider(
            feat, float(r["min"]), float(r["max"]), float(r["median"]),
            step=(r["max"] - r["min"]) / 200 or 1.0,
        )

if st.button("Predict price", type="primary"):
    price = model.predict(pd.DataFrame([values]))[0]
    st.success(f"Estimated price: **{price:,.2f}** (in the dataset's target units)")

report = Path("reports/feature_importance.png")
if report.exists():
    with st.expander("What drives the price?"):
        st.image(str(report))
