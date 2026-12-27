import json
from datetime import date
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


with st.spinner("Model load ho raha hai, please wait..."):
    model, scaler, features, classes = load_assets()
benign_stats = json.loads((BASE / "benign_stats.json").read_text())

ATTACK_INFO = {
    "BENIGN": ("Normal traffic. No attack pattern found.", "No action needed. Keep monitoring."),
    "Bot": ("Botnet traffic: an infected computer controlled remotely by an attacker, often sending periodic beacon signals to a command server.", "Isolate the infected machine, scan for malware, and block the command server address."),
    "DDoS": ("Distributed Denial of Service: many machines flood the target with traffic so real users cannot reach it.", "Enable rate limiting, block attacking sources at the firewall, and contact the ISP if the flood continues."),
    "DoS GoldenEye": ("Denial of Service using the GoldenEye tool: many HTTP requests exhaust the web server.", "Block the source IP, enable request rate limiting, and review web server logs."),
    "DoS Hulk": ("Denial of Service using the Hulk tool: floods a web server with unique HTTP requests to bypass caching and exhaust it.", "Block the source IP, enable rate limiting or a WAF rule, and review web server logs."),
    "DoS Slowhttptest": ("Slow HTTP attack: sends requests very slowly to keep server connections busy for a long time.", "Set request timeouts on the server and block the slow source IP."),
    "DoS slowloris": ("Slowloris attack: opens many connections and sends partial requests slowly, tying up the server.", "Limit connections per IP, set header timeouts, and block the source."),
    "FTP-Patator": ("Brute-force attack on FTP login: repeatedly guessing username and password.", "Block the source IP, disable FTP or move to SFTP, and force strong passwords."),
    "Heartbleed": ("Exploits the OpenSSL Heartbleed bug to leak memory from the server, possibly including passwords and keys.", "Patch OpenSSL immediately, replace certificates and keys, and force password resets."),
    "PortScan": ("Reconnaissance: scanning many ports to find open services that can be attacked later.", "Block or watch the scanning IP, close unused ports, and review firewall rules."),
    "SSH-Patator": ("Brute-force attack on SSH login: repeatedly guessing username and password.", "Block the source IP, disable password login, and use SSH keys with fail2ban."),
    "Web Attack - Brute Force": ("Repeated login attempts on a web application to guess credentials.", "Enable account lockout and CAPTCHA, block the source IP, and review login logs."),
    "Web Attack - Sql Injection": ("Injecting SQL code into a web form to read or change the database behind the website.", "Fix the vulnerable form with parameterized queries, review database logs, and check for leaked data."),
    "Web Attack - XSS": ("Cross-Site Scripting: injecting malicious script into a web page so it runs in other users' browsers.", "Sanitize user input, encode output, and add a Content Security Policy."),
}


def explain_row(raw_row):
    diffs = []
    for f in features:
        median = benign_stats[f]["median"]
        std = benign_stats[f]["std"] or 1
        z = abs((raw_row[f] - median) / std)
        diffs.append((f, raw_row[f], median, z))
    diffs.sort(key=lambda x: x[3], reverse=True)
    return diffs[:5]


def looks_scaled(X):
    """Raw CICIDS values are large; scaled values sit near 0."""
    return float(X.abs().median().median()) < 5 and float(X.abs().max().max()) < 100


st.set_page_config(page_title="NIDS - Network Intrusion Detection", layout="wide")
st.title("🛡️ Network Intrusion Detection System")
st.write("AI-based detection of malicious network traffic using XGBoost")
st.caption("Final Year Project - Muhammad Hussain, Sameer Gul, Zaid Ali | Supervisor: Dr. Rahim | Abdul Wali Khan University Mardan")

with st.expander("Required CSV format"):
    st.write(
        f"File CICIDS2017 format mein honi chahiye aur is mein **{len(features)} required columns** hon. "
        "Label column optional hai - agar ho to Actual Label bhi dikhega. "
        "Scaled ya raw, app khud pehchan legi."
    )
    st.download_button(
        "Download sample CSV",
        (BASE / "sample_raw.csv").read_bytes(),
        file_name="nids_sample.csv",
        mime="text/csv",
    )
    template = pd.DataFrame(columns=features + ["Label"])
    st.download_button(
        "Download empty template CSV",
        template.to_csv(index=False),
        file_name="nids_template.csv",
        mime="text/csv",
    )

uploaded = st.file_uploader("Upload flow CSV", type=["csv"])
use_sample = st.button("Try with sample data")

df = None
if uploaded is not None:
    try:
        new_df = pd.read_csv(uploaded)
    except Exception:
        st.error("Ye file parhi nahi ja saki. Barah-e-karam sahi CSV file upload karein.")
        new_df = None
    if new_df is not None:
        if new_df.empty:
            st.error("Ye CSV khaali hai. Is mein koi row nahi hai.")
        else:
            st.session_state["uploaded_df"] = new_df
            df = new_df
elif use_sample:
    df = pd.read_csv(BASE / "sample_raw.csv")
    st.session_state["uploaded_df"] = df
elif "uploaded_df" in st.session_state:
    df = st.session_state["uploaded_df"]

if df is not None:
    missing = [f for f in features if f not in df.columns]
    if missing:
        st.error(
            "Ye CSV required format mein nahi hai. Missing columns: "
            + ", ".join(missing[:10])
            + (" ..." if len(missing) > 10 else "")
        )
    else:
        raw = df[features].apply(pd.to_numeric, errors="coerce")
        bad = int(raw.isna().sum().sum())
        raw = raw.fillna(0)
        if bad:
            st.warning(f"{bad} values number nahi theen, unhein 0 maan liya gaya hai.")
        scaled = looks_scaled(raw)
        X = raw if scaled else pd.DataFrame(scaler.transform(raw), columns=features)
        with st.spinner("Flows analyze ho rahe hain..."):
            proba = model.predict_proba(X)
        pred_idx = proba.argmax(axis=1)
        results = pd.DataFrame(
            {
                "Row": range(len(df)),
                "Prediction": [classes[i] for i in pred_idx],
                "Confidence %": (proba.max(axis=1) * 100).round(2),
            }
        )
        if "Label" in df.columns:
            results["Actual Label"] = df["Label"].values

        attacks = int((results["Prediction"] != "BENIGN").sum())
        rate = attacks / len(results) * 100 if len(results) else 0
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📊 Total Flows", len(results))
        c2.metric("✅ BENIGN", len(results) - attacks)
        c3.metric("⚠️ Attacks Detected", attacks)
        c4.metric("🚨 Attack Rate", f"{rate:.1f}%")

        st.subheader("Attack types")
        counts = results["Prediction"].value_counts()
        st.bar_chart(counts)

        st.subheader("Results")
        only_attacks = st.checkbox("Show attacks only", value=False)
        type_filter = st.selectbox(
            "Prediction type", ["All"] + sorted(results["Prediction"].unique().tolist())
        )
        view = results
        if only_attacks:
            view = view[view["Prediction"] != "BENIGN"]
        if type_filter != "All":
            view = view[view["Prediction"] == type_filter]
        view = view.head(500)
        if len(results) > 500:
            st.caption("Pehli 500 rows dikhai ja rahi hain. Poora result download karein.")

        def highlight(row):
            if row["Prediction"] == "BENIGN":
                return ["background-color: rgba(46, 160, 67, 0.15)"] * len(row)
            return ["background-color: rgba(248, 81, 73, 0.18)"] * len(row)

        styled = view.style.apply(highlight, axis=1).format({"Confidence %": "{:.2f}"})
        st.dataframe(styled, use_container_width=True, hide_index=True)

        st.subheader("Why? Detailed explanation")
        st.write("Pick a row to see what the attack is and which values made the model flag it, compared with normal (BENIGN) traffic.")
        attack_rows = results[results["Prediction"] != "BENIGN"].index.tolist()
        default_row = attack_rows[0] if attack_rows else 0
        row_no = st.number_input("Row number", min_value=0, max_value=len(results) - 1, value=int(default_row))
        pred = results.loc[row_no, "Prediction"]
        conf = results.loc[row_no, "Confidence %"]
        icon = "✅" if pred == "BENIGN" else "⚠️"
        st.markdown(f"**{icon} Prediction: {pred}** (confidence {conf:.2f}%)")
        info, action = ATTACK_INFO.get(pred, ("", ""))
        st.write(info)
        st.write(f"**Recommended action:** {action}")
        if scaled:
            st.info("Feature-level explanation raw (unscaled) CSV par milti hai. Normal CICIDS2017 CSV upload karein.")
        else:
            top = explain_row(raw.iloc[row_no])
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
            st.dataframe(exp, use_container_width=True, hide_index=True)
            st.bar_chart(exp.set_index("Feature")["How unusual (z)"])
            st.caption("Higher 'How unusual' means the value is further from normal traffic. These are the main reasons the model flagged this flow, in the same spirit as the DiCE counterfactual analysis in the research.")

        download = results.copy()
        download["Attack Description"] = download["Prediction"].map(lambda p: ATTACK_INFO.get(p, ("", ""))[0])
        download["Recommended Action"] = download["Prediction"].map(lambda p: ATTACK_INFO.get(p, ("", ""))[1])
        st.download_button(
            "Download results CSV",
            download.to_csv(index=False),
            file_name=f"nids_predictions_{date.today().isoformat()}.csv",
            mime="text/csv",
        )

with st.expander("Model performance"):
    st.write("Dataset: CICIDS2017 | Train/test split: 80/20 | Model: XGBoost (best of 5 compared)")
    perf = pd.DataFrame(
        [
            ["Random Forest", 0.998487, 0.863650],
            ["XGBoost", 0.998685, 0.920150],
            ["LightGBM", 0.998738, 0.835494],
            ["MLP", 0.974853, 0.723727],
            ["Transformer", 0.973851, 0.684904],
        ],
        columns=["Model", "Accuracy", "Macro F1"],
    )
    st.dataframe(perf, use_container_width=True, hide_index=True)
    st.write("Monte Carlo Dropout: coverage 0.9 par accuracy 0.999889. DiCE: 9/9 valid counterfactuals, average 2.33 of 40 features changed.")

st.caption(
    "Limitations: Model CICIDS2017 dataset par trained hai, is liye real network traffic par results traffic type ke hisaab se change ho sakte hain. "
    "Privacy: uploaded file sirf prediction ke liye use hoti hai aur permanently save nahi ki jati."
)
st.caption("Muhammad Hussain, Sameer Gul, Zaid Ali | Supervisor: Dr. Rahim | Abdul Wali Khan University Mardan | 2026")
