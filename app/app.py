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
benign_stats = json.loads((BASE / "benign_stats.json").read_text())

ATTACK_INFO = {
    "BENIGN": "Normal traffic. No attack pattern found.",
    "Bot": "Botnet traffic: an infected computer controlled remotely by an attacker, often sending periodic beacon signals to a command server.",
    "DDoS": "Distributed Denial of Service: many machines flood the target with traffic so real users cannot reach it.",
    "DoS GoldenEye": "Denial of Service using the GoldenEye tool: many HTTP requests exhaust the web server.",
    "DoS Hulk": "Denial of Service using the Hulk tool: floods a web server with unique HTTP requests to bypass caching and exhaust it.",
    "DoS Slowhttptest": "Slow HTTP attack: sends requests very slowly to keep server connections busy for a long time.",
    "DoS slowloris": "Slowloris attack: opens many connections and sends partial requests slowly, tying up the server.",
    "FTP-Patator": "Brute-force attack on FTP login: repeatedly guessing username and password.",
    "Heartbleed": "Exploits the OpenSSL Heartbleed bug to leak memory from the server, possibly including passwords and keys.",
    "PortScan": "Reconnaissance: scanning many ports to find open services that can be attacked later.",
    "SSH-Patator": "Brute-force attack on SSH login: repeatedly guessing username and password.",
    "Web Attack - Brute Force": "Repeated login attempts on a web application to guess credentials.",
    "Web Attack - Sql Injection": "Injecting SQL code into a web form to read or change the database behind the website.",
    "Web Attack - XSS": "Cross-Site Scripting: injecting malicious script into a web page so it runs in other users' browsers.",
}


def explain_row(raw_row, scaled_row):
    """Top features that differ most from normal (BENIGN) traffic."""
    diffs = []
    for f in features:
        median = benign_stats[f]["median"]
        std = benign_stats[f]["std"] or 1
        z = abs((raw_row[f] - median) / std)
        diffs.append((f, raw_row[f], median, z))
    diffs.sort(key=lambda x: x[3], reverse=True)
    return diffs[:5]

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
    st.session_state["uploaded_df"] = pd.read_csv(uploaded)
    st.session_state["sample_mode"] = False
    df = st.session_state["uploaded_df"]
elif use_sample:
    df = pd.read_csv(BASE / "sample_demo.csv")
    already_scaled = True
    st.session_state["uploaded_df"] = df
    st.session_state["sample_mode"] = True
elif "uploaded_df" in st.session_state:
    df = st.session_state["uploaded_df"]
    if st.session_state.get("sample_mode"):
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

        st.subheader("Why? Detailed explanation")
        st.write(
            "Pick a row to see what the attack is and which values made the "
            "model flag it, compared with normal (BENIGN) traffic."
        )
        attack_rows = results[results["Prediction"] != "BENIGN"].index.tolist()
        default_row = attack_rows[0] if attack_rows else 0
        row_no = st.number_input(
            "Row number", min_value=0, max_value=len(results) - 1, value=int(default_row)
        )
        pred = results.loc[row_no, "Prediction"]
        conf = results.loc[row_no, "Confidence %"]
        st.markdown(f"**Prediction: {pred}** (confidence {conf}%)")
        st.write(ATTACK_INFO.get(pred, ""))
        raw = df[features].apply(pd.to_numeric, errors="coerce").fillna(0)
        if already_scaled:
            st.info(
                "Explanation of feature values is available for raw (unscaled) "
                "uploads. Upload the raw CSV to see which values differ from normal."
            )
        else:
            top = explain_row(raw.iloc[row_no], X.iloc[row_no])
            exp = pd.DataFrame(
                [
                    {
                        "Feature": f,
                        "This flow": round(float(v), 2),
                        "Normal (median)": round(float(m), 2),
                        "How unusual (z)": round(float(z), 2),
                    }
                    for f, v, m, z in top
                ]
            )
            st.write("Top values that differ most from normal traffic:")
            st.dataframe(exp, use_container_width=True)
            st.caption(
                "Higher 'How unusual' means the value is further from normal "
                "traffic. These are the main reasons the model flagged this flow, "
                "in the same spirit as the DiCE counterfactual analysis in the research."
            )

        st.download_button(
            "Download results CSV",
            results.to_csv(index=False),
            file_name="nids_results.csv",
            mime="text/csv",
        )
