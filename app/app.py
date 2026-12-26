import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent


@st.cache_resource
def load_assets():
    model = joblib.load(BASE / "xgboost_model.joblib")
    scaler = joblib.load(BASE / "scaler.joblib")
    features = json.loads((BASE / "features.json").read_text())
    classes = json.loads((BASE / "classes.json").read_text())
    return model, scaler, features, classes


model, scaler, features, classes = load_assets()

st.set_page_config(page_title="NIDS - Network Intrusion Detection", layout="wide")
st.title("Network Intrusion Detection System")
st.write(
    "Upload a CSV of network flow records (CICIDS2017 format). "
    "The XGBoost model classifies each flow as BENIGN or one of 13 attack types."
)
st.caption("Final Year Project - Muhammad Hussain, Sameer Gul, Zaid Ali | Supervisor: Dr. Rahim")

uploaded = st.file_uploader("Upload flow CSV", type=["csv"])
use_sample = st.button("Try with sample data")
already_scaled = st.checkbox(
    "Data is already scaled (only for the provided sample_demo.csv)", value=False
)

df = None
if uploaded is not None:
    df = pd.read_csv(uploaded)
elif use_sample:
    df = pd.read_csv(BASE / "sample_demo.csv")
    already_scaled = True

if df is not None:
    missing = [f for f in features if f not in df.columns]
    if missing:
        st.error(f"Missing required columns: {missing}")
    else:
        X = df[features].apply(pd.to_numeric, errors="coerce").fillna(0)
        if not already_scaled:
            X = pd.DataFrame(scaler.transform(X), columns=features)
        proba = model.predict_proba(X)
        pred_idx = proba.argmax(axis=1)
        results = pd.DataFrame(
            {
                "Prediction": [classes[i] for i in pred_idx],
                "Confidence %": (proba.max(axis=1) * 100).round(2),
            }
        )
        if "Label" in df.columns:
            results["Actual Label"] = df["Label"].values

        attacks = (results["Prediction"] != "BENIGN").sum()
        col1, col2, col3 = st.columns(3)
        col1.metric("Total flows", len(results))
        col2.metric("BENIGN", len(results) - attacks)
        col3.metric("Attacks detected", int(attacks))

        st.subheader("Results")
        st.dataframe(results, use_container_width=True)
        st.download_button(
            "Download results CSV",
            results.to_csv(index=False),
            file_name="nids_results.csv",
            mime="text/csv",
        )
