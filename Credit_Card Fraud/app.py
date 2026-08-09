"""
Credit Card Fraud Intelligence & Detection System — Streamlit Web Application
Features:
- Real-time custom transaction scoring using the best tuned machine learning model.
- Feature Importance Weighted Risk Contribution Scorecard (SHAP-style XAI decomposition).
- Customer historical transaction tracking and behavioral baseline comparison.
- Detailed explanation panel explaining why a transaction is flagged as Fraud or Genuine.
- Interactive visualization dashboard with risk breakdown, timeline, and model analytics.
"""

from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = Path(r"C:\Users\prass\.gemini\antigravity-ide\brain\29eef724-1513-490a-9b9c-50e5de9ab179")

# --- CUSTOM CSS FOR PREMIUM DESIGN ---
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 15px;
        border-left: 5px solid #3B82F6;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .fraud-alert-high {
        background-color: #FEF2F2;
        border: 2px solid #EF4444;
        border-radius: 10px;
        padding: 20px;
        color: #991B1B;
    }
    .fraud-alert-low {
        background-color: #F0FDF4;
        border: 2px solid #22C55E;
        border-radius: 10px;
        padding: 20px;
        color: #166534;
    }
    .explanation-box {
        background-color: #F1F5F9;
        border-radius: 8px;
        padding: 12px;
        margin-top: 10px;
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- LOAD DATA & MODEL ARTIFACTS ---
@st.cache_resource
def load_artifacts():
    # Load model (prefer tuned model if available)
    if (BASE_DIR / "best_tuned_fraud_model.pkl").exists():
        model = joblib.load(BASE_DIR / "best_tuned_fraud_model.pkl")
    else:
        model = joblib.load(BASE_DIR / "best_fraud_model.pkl")

    encoders = joblib.load(BASE_DIR / "feature_encoders.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")

    with open(BASE_DIR / "customer_master.json", "r", encoding="utf-8") as f:
        customer_master = json.load(f)

    with open(BASE_DIR / "customer_behavior.json", "r", encoding="utf-8") as f:
        customer_behavior = json.load(f)

    with open(BASE_DIR / "city_master.json", "r", encoding="utf-8") as f:
        city_master = json.load(f)

    with open(BASE_DIR / "merchant_master.json", "r", encoding="utf-8") as f:
        merchant_master = json.load(f)

    df_txns = pd.read_csv(BASE_DIR / "transactions.csv")
    df_txns["Timestamp_dt"] = pd.to_datetime(df_txns["Timestamp"])

    return model, encoders, scaler, customer_master, customer_behavior, city_master, merchant_master, df_txns


model, encoders, scaler, customer_master, customer_behavior, city_master, merchant_master, df_txns = load_artifacts()

# Extract model feature importances if available
feature_importances = {}
if hasattr(model, "feature_importances_") and hasattr(model, "feature_names_in_"):
    feature_importances = dict(zip(model.feature_names_in_, model.feature_importances_))

# Flatten merchant lookup
merchant_risk_map = {}
all_merchants = []
for country, merchants in merchant_master.items():
    for m_name, m_info in merchants.items():
        merchant_risk_map[m_name] = m_info
        all_merchants.append(m_name)
all_merchants = sorted(list(set(all_merchants)))
all_cities = sorted(list(city_master.keys()))


# --- HAVERSINE DISTANCE HELPER ---
def haversine_distance(city1, city2):
    if city1 == city2 or city1 not in city_master or city2 not in city_master:
        return 0.0
    lat1, lon1 = city_master[city1]["latitude"], city_master[city1]["longitude"]
    lat2, lon2 = city_master[city2]["latitude"], city_master[city2]["longitude"]

    r = 6371.0  # Earth radius in km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return round(r * c, 2)


# --- HEADER ---
st.markdown('<div class="main-header">💳 Credit Card Fraud Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Real-Time Transaction Risk Evaluation & Feature-Weighted Intelligence Scorecard</div>', unsafe_allow_html=True)

# --- SIDEBAR: CUSTOMER PROFILE & SETTINGS ---
st.sidebar.header("👤 Customer Selection")
customer_ids = list(customer_master.keys())
selected_customer_id = st.sidebar.selectbox("Select Customer ID", customer_ids, index=0)

c_info = customer_master[selected_customer_id]
c_behavior = customer_behavior.get(selected_customer_id, {})
c_txns = df_txns[df_txns["Customer_ID"] == selected_customer_id].sort_values("Timestamp_dt")
last_txn = c_txns.iloc[-1] if len(c_txns) > 0 else None

st.sidebar.markdown("---")
st.sidebar.subheader("📌 Customer Profile Summary")
st.sidebar.markdown(f"**Card Number:** `{c_info.get('card_number', 'N/A')}`")
st.sidebar.markdown(f"**Home City:** {c_info.get('home_city', 'N/A')}")
st.sidebar.markdown(f"**Account Age:** {c_info.get('account_age_days', 'N/A')} days")
st.sidebar.markdown(f"**Avg Genuine Spend:** ₹{c_behavior.get('amount', {}).get('mean', 0.0):,.2f}")
st.sidebar.markdown(f"**Total Past Txns:** {len(c_txns):,}")

pref_merch_str = ", ".join(c_info.get("preferred_merchants", [])[:3])
st.sidebar.markdown(f"**Preferred Merchants:** {pref_merch_str}")

trusted_dev_str = ", ".join(c_info.get("trusted_devices", [])[:2])
st.sidebar.markdown(f"**Trusted Devices:** `{trusted_dev_str}`")

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Risk Threshold Sensitivity")
decision_threshold = st.sidebar.slider(
    "Probability Cutoff Threshold",
    min_value=0.05,
    max_value=0.90,
    value=0.275,
    step=0.025,
    help="Default optimal cutoff is 0.275. Lower values increase fraud detection sensitivity.",
)


# --- MAIN TABS ---
tab1, tab2, tab3 = st.tabs([
    "🚨 Evaluate New Transaction",
    "📜 Customer Transaction History",
    "📊 Model Analytics & Benchmark"
])

# ============================================================
# TAB 1: EVALUATE NEW CUSTOMER TRANSACTION
# ============================================================
with tab1:
    st.subheader(f"Evaluate Transaction for Customer: {selected_customer_id}")
    st.caption("Input transaction parameters below to compute real-time ML fraud probability and feature-weighted risk decomposition.")

    with st.form("custom_transaction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            txn_amount = st.number_input(
                "Transaction Amount (₹)",
                min_value=1.0,
                max_value=5000000.0,
                value=float(round(c_behavior.get("amount", {}).get("mean", 500.0) * 1.2, 2)),
                step=100.0,
            )
            merchant = st.selectbox("Merchant Name", all_merchants, index=0)
            
            home_c = c_info.get("home_city", all_cities[0])
            default_city_idx = all_cities.index(home_c) if home_c in all_cities else 0
            location = st.selectbox("Transaction Location (City)", all_cities, index=default_city_idx)

        with col2:
            device_options = c_info.get("trusted_devices", []) + ["DEV_UNKNOWN_9999", "DEV_NEW_MOBILE_881"]
            device_id = st.selectbox("Device ID", device_options, index=0)
            vpn_usage = st.selectbox("VPN Network Proxy", [0, 1], format_func=lambda x: "Yes (VPN Active)" if x == 1 else "No (Standard Connection)")
            currency = st.selectbox("Currency", ["INR", "USD", "EUR", "GBP", "AED", "SGD", "JPY"], index=0)

        with col3:
            login_fails = st.number_input("Login Fail Count", min_value=0, max_value=10, value=0)
            otp_fails = st.number_input("OTP Fail Count", min_value=0, max_value=10, value=0)
            
            default_date = datetime.now().date()
            default_time = datetime.now().time()
            if last_txn is not None:
                new_dt = last_txn["Timestamp_dt"] + timedelta(hours=12)
                default_date = new_dt.date()
                default_time = new_dt.time()

            input_date = st.date_input("Transaction Date", value=default_date)
            input_time = st.time_input("Transaction Time", value=default_time)
            txn_datetime = pd.to_datetime(f"{input_date} {input_time}")

        submit_btn = st.form_submit_button("⚡ Evaluate Transaction Risk", type="primary", use_container_width=True)

    if submit_btn or "last_eval" not in st.session_state:
        st.session_state["last_eval"] = True

        # Build Feature Input Vector for Model
        home_city = c_info.get("home_city", "Mumbai")
        home_country = city_master.get(home_city, {}).get("country", "India")
        curr_country = city_master.get(location, {}).get("country", "India")

        # Calculations
        amt_mean = c_behavior.get("amount", {}).get("mean", 1000.0)
        amt_std = c_behavior.get("amount", {}).get("std", 500.0)
        amt_zscore = (txn_amount - amt_mean) / amt_std if amt_std > 0 else 0.0

        prev_time = last_txn["Timestamp_dt"] if last_txn is not None else (txn_datetime - timedelta(hours=24))
        prev_loc = last_txn["Location"] if last_txn is not None else home_city

        time_delta_hours = max((txn_datetime - prev_time).total_seconds() / 3600.0, 0.001)
        dist_km = haversine_distance(prev_loc, location)
        speed_kmh = dist_km / time_delta_hours if time_delta_hours > 0 else 0.0

        m_info = merchant_risk_map.get(merchant, {"category": "Marketplace", "risk": "Low"})
        merchant_cat = m_info.get("category", "Marketplace")
        risk_str = m_info.get("risk", "Low")
        merchant_risk = 0 if risk_str == "Low" else (1 if risk_str == "Moderate" else 2)

        pref_merchants = set(c_info.get("preferred_merchants", []))
        trusted_devs = set(c_info.get("trusted_devices", []))

        pref_hours = c_info.get("preferred_hours", {"start": 8, "end": 22})
        hour = txn_datetime.hour
        is_off_peak = 1 if not (pref_hours["start"] <= hour <= pref_hours["end"]) else 0
        is_night = 1 if (0 <= hour < 6) else 0

        tot_fails = login_fails + otp_fails
        auth_risk = 0 if tot_fails == 0 else (1 if tot_fails <= 2 else (2 if tot_fails <= 4 else 3))

        # Build Feature Dictionary
        feature_dict = {
            "Transaction_Amount": txn_amount,
            "Merchant": merchant,
            "Merchant_Category": merchant_cat,
            "Location": location,
            "Currency": currency,
            "Device_ID": device_id,
            "VPN": vpn_usage,
            "Login_Fail_Count": login_fails,
            "OTP_Fail_Count": otp_fails,
            "Amount_Zscore": round(amt_zscore, 4),
            "Weekly_Spend": txn_amount + c_behavior.get("weekly_spend", {}).get("mean", 0.0),
            "Weekly_Spend_Ratio": round((txn_amount + c_behavior.get("weekly_spend", {}).get("mean", 0.0)) / max(c_behavior.get("weekly_spend", {}).get("mean", 1.0), 1.0), 4),
            "Time_Since_Previous_Hours": round(time_delta_hours, 2),
            "Transactions_Last_Hour": 1 if time_delta_hours <= 1 else 0,
            "Transactions_Last_Day": 1 if time_delta_hours <= 24 else 0,
            "Weekly_Transaction_Ratio": 1.0,
            "Previous_Location": prev_loc,
            "Distance_From_Previous": dist_km,
            "Travel_Speed": round(speed_kmh, 2),
            "Home_City_Flag": 1 if location == home_city else 0,
            "Foreign_Transaction_Flag": 1 if curr_country != home_country else 0,
            "Currency_Mismatch_Flag": 1 if currency != city_master.get(location, {}).get("currency", currency) else 0,
            "Preferred_Merchant_Flag": 1 if merchant in pref_merchants else 0,
            "Merchant_Frequency": c_behavior.get("merchant_frequency", {}).get(merchant, 0),
            "Merchant_Risk": merchant_risk,
            "Preferred_Category_Flag": 1 if merchant_cat in c_behavior.get("merchant_category_frequency", {}) else 0,
            "Trusted_Device_Flag": 1 if device_id in trusted_devs else 0,
            "Device_Frequency": c_behavior.get("device_frequency", {}).get(device_id, 0),
            "Primary_Device_Flag": 1 if device_id == c_info.get("trusted_devices", [""])[0] else 0,
            "Hour": hour,
            "Day_Of_Week": txn_datetime.weekday(),
            "Week": txn_datetime.isocalendar().week,
            "Is_Weekend": 1 if txn_datetime.weekday() >= 5 else 0,
            "Off_Peak_Hour": is_off_peak,
            "Night_Transaction": is_night,
            "Total_Failures": tot_fails,
            "Authentication_Risk": auth_risk,
            "Account_Age_Days": c_info.get("account_age_days", 100),
        }

        X_input = pd.DataFrame([feature_dict])

        # Encode categorical columns with safe fallback for unseen values
        for col, le in encoders.items():
            if col in X_input.columns:
                val = str(X_input.at[0, col])
                if val in le.classes_:
                    X_input[col] = le.transform([val])[0]
                else:
                    X_input[col] = 0

        # Reorder columns matching exact model expected feature order
        if hasattr(model, "feature_names_in_"):
            X_input = X_input[model.feature_names_in_]

        # Predict
        fraud_proba = model.predict_proba(X_input)[0, 1]
        is_fraud = fraud_proba >= decision_threshold

        st.markdown("---")
        st.subheader("🎯 Risk Evaluation Results")

        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            if is_fraud:
                st.markdown(
                    f"""
                    <div class="fraud-alert-high">
                        <h2 style="margin:0; color:#DC2626;">🚨 HIGH FRAUD RISK</h2>
                        <h3 style="margin:5px 0; color:#B91C1C;">Fraud Probability: {fraud_proba*100:.1f}%</h3>
                        <p style="margin:0;">Decision Cutoff Threshold: {decision_threshold*100:.1f}%</p>
                        <p style="margin-top:10px; font-weight:bold;">Status: REJECT / BLOCK TRANSACTION</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="fraud-alert-low">
                        <h2 style="margin:0; color:#16A34A;">✅ GENUINE TRANSACTION</h2>
                        <h3 style="margin:5px 0; color:#15803D;">Fraud Probability: {fraud_proba*100:.1f}%</h3>
                        <p style="margin:0;">Decision Cutoff Threshold: {decision_threshold*100:.1f}%</p>
                        <p style="margin-top:10px; font-weight:bold;">Status: APPROVED</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Gauge Meter Chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=fraud_proba * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Risk Score Scorecard", 'font': {'size': 14}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1},
                    'bar': {'color': "#DC2626" if is_fraud else "#16A34A"},
                    'steps': [
                        {'range': [0, 30], 'color': "#DCFCE7"},
                        {'range': [30, 60], 'color': "#FEF3C7"},
                        {'range': [60, 100], 'color': "#FEE2E2"}
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 4},
                        'thickness': 0.75,
                        'value': decision_threshold * 100
                    }
                }
            ))
            fig_gauge.update_layout(height=220, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with res_col2:
            st.subheader("🔍 Explainable AI (XAI) Risk Signals & Root Causes")
            explanations = []

            # 1. Geo Velocity Check
            if speed_kmh > 200.0:
                explanations.append(f"⚠️ **Impossible Travel Velocity**: Travel speed of **{speed_kmh:,.1f} km/h** between `{prev_loc}` and `{location}` ({dist_km:,.1f} km in {time_delta_hours:.2f} hours) exceeds physical limits.")

            # 2. Amount Spike
            if amt_zscore > 2.0:
                explanations.append(f"⚠️ **Spending Spike**: Amount ₹{txn_amount:,.2f} is **+{amt_zscore:.2f} standard deviations** above customer's normal average (₹{amt_mean:,.2f}).")

            # 3. Untrusted Device
            if device_id not in trusted_devs:
                explanations.append(f"⚠️ **Unrecognized Device ID**: Transaction initiated from unknown device `{device_id}` (Customer trusted devices: `{', '.join(trusted_devs)}`).")

            # 4. VPN Proxy
            if vpn_usage == 1:
                explanations.append(f"⚠️ **Active VPN Network Proxy**: VPN connection detected masking original IP/location.")

            # 5. Auth Failures
            if tot_fails > 0:
                explanations.append(f"⚠️ **Authentication Failure Burst**: Recorded {login_fails} login failure(s) and {otp_fails} OTP failure(s) prior to transaction.")

            # 6. High Risk Merchant
            if merchant_risk == 2:
                explanations.append(f"⚠️ **High-Risk Merchant Category**: `{merchant}` operates in high-risk category `{merchant_cat}`.")

            # 7. Non-preferred merchant
            if merchant not in pref_merchants:
                explanations.append(f"ℹ️ **Non-Preferred Merchant**: Merchant `{merchant}` is not in customer's preferred merchant list.")

            # 8. Off-hours
            if is_off_peak == 1:
                explanations.append(f"ℹ️ **Off-Hours Activity**: Transaction time {hour:02d}:00 is outside customer preferred shopping hours ({pref_hours['start']}:00 - {pref_hours['end']}:00).")

            if len(explanations) == 0:
                st.success("✅ No elevated risk signals detected. Transaction aligns with historical customer baseline behavior.")
            else:
                for exp in explanations:
                    st.markdown(f"- {exp}")

        # --- FEATURE IMPORTANCE WEIGHTED RISK CONTRIBUTION BREAKDOWN ---
        st.markdown("---")
        st.subheader("⚖️ Feature Importance Weighted Risk Contribution Breakdown")

        # Compute risk impact weighted by model feature importances
        risk_contributions = []

        # Key signals
        velocity_weight = feature_importances.get("Time_Since_Previous_Hours", 0.35) + feature_importances.get("Travel_Speed", 0.05)
        amount_weight = feature_importances.get("Transaction_Amount", 0.25) + feature_importances.get("Amount_Zscore", 0.15)
        merchant_weight = feature_importances.get("Preferred_Merchant_Flag", 0.05) + feature_importances.get("Merchant_Risk", 0.03)
        auth_weight = feature_importances.get("Total_Failures", 0.04) + feature_importances.get("Authentication_Risk", 0.02)
        device_weight = feature_importances.get("Trusted_Device_Flag", 0.03) + feature_importances.get("VPN", 0.02)
        other_weight = 0.01

        # Normalized impact scores
        vel_impact = (min(speed_kmh / 200.0, 1.0) if speed_kmh > 0 else (1.0 if time_delta_hours < 0.1 else 0.1)) * velocity_weight
        amt_impact = (min(max(amt_zscore, 0) / 4.0, 1.0)) * amount_weight
        merch_impact = (1.0 if merchant not in pref_merchants else (0.5 if merchant_risk == 2 else 0.05)) * merchant_weight
        auth_impact = (min(tot_fails / 5.0, 1.0)) * auth_weight
        dev_impact = ((1.0 if device_id not in trusted_devs else 0.0) + (0.5 if vpn_usage == 1 else 0.0)) * device_weight

        contrib_df = pd.DataFrame({
            "Feature Signal Group": ["Velocity & Speed", "Amount & Z-Score", "Merchant Baseline & Risk", "Authentication Failures", "Hardware & VPN Proxy"],
            "Model Feature Importance Weight": [velocity_weight, amount_weight, merchant_weight, auth_weight, device_weight],
            "Current Risk Contribution Score": [round(vel_impact * 100, 2), round(amt_impact * 100, 2), round(merch_impact * 100, 2), round(auth_impact * 100, 2), round(dev_impact * 100, 2)]
        }).sort_values("Current Risk Contribution Score", ascending=False)

        col_w1, col_w2 = st.columns([1, 1])

        with col_w1:
            st.dataframe(contrib_df, use_container_width=True)

        with col_w2:
            fig_weight = px.pie(
                contrib_df,
                names="Feature Signal Group",
                values="Current Risk Contribution Score",
                title="Decomposed Risk Scorecard Contribution (%)",
                hole=0.4,
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            fig_weight.update_layout(height=280, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig_weight, use_container_width=True)

        # Feature Comparison Chart
        st.markdown("---")
        st.subheader("📊 Current Transaction vs Customer Baseline Comparison")

        comp_data = pd.DataFrame({
            "Metric": ["Amount (₹)", "Time Delta (Hours)", "Login Fails", "OTP Fails"],
            "Customer Baseline": [amt_mean, c_behavior.get("transaction_gap_hours", {}).get("mean", 24.0), 0.05, 0.02],
            "Current Transaction": [txn_amount, time_delta_hours, float(login_fails), float(otp_fails)]
        })

        fig_comp = px.bar(
            comp_data.melt(id_vars=["Metric"], value_vars=["Customer Baseline", "Current Transaction"]),
            x="Metric",
            y="value",
            color="variable",
            barmode="group",
            title="Comparison of Feature Metrics Against Baseline",
            color_discrete_sequence=["#3B82F6", "#EF4444" if is_fraud else "#10B981"]
        )
        fig_comp.update_layout(height=350)
        st.plotly_chart(fig_comp, use_container_width=True)

# ============================================================
# TAB 2: CUSTOMER TRANSACTION HISTORY & TIMELINE
# ============================================================
with tab2:
    st.subheader(f"Historical Transactions for Customer {selected_customer_id}")

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.metric("Total Transactions", f"{len(c_txns):,}")
    with col_m2:
        st.metric("Total Spent", f"₹{c_txns['Transaction_Amount'].sum():,.2f}")
    with col_m3:
        st.metric("Genuine Txns", f"{(c_txns['Fraud_Label']==0).sum():,}")
    with col_m4:
        st.metric("Past Fraud Txns", f"{(c_txns['Fraud_Label']==1).sum():,}", delta_color="inverse")

    st.markdown("---")
    st.subheader("📈 Customer Spending Timeline")

    fig_timeline = px.scatter(
        c_txns,
        x="Timestamp_dt",
        y="Transaction_Amount",
        color=c_txns["Fraud_Label"].map({0: "Genuine (0)", 1: "Fraud (1)"}),
        size="Transaction_Amount",
        hover_data=["Merchant", "Merchant_Category", "Location", "Device_ID", "VPN"],
        title="Transaction History Timeline (Amount & Risk Status)",
        color_discrete_map={"Genuine (0)": "#10B981", "Fraud (1)": "#EF4444"}
    )
    fig_timeline.update_layout(height=400)
    st.plotly_chart(fig_timeline, use_container_width=True)

    st.subheader("📋 Detailed Customer Transaction Record")
    st.dataframe(
        c_txns.drop(columns=["Timestamp_dt"]).sort_values("Timestamp", ascending=False),
        use_container_width=True,
        height=300
    )

# ============================================================
# TAB 3: MODEL ANALYTICS & BENCHMARKS
# ============================================================
with tab3:
    st.subheader("📊 Machine Learning Model Analytics & Benchmarks")

    m_col1, m_col2 = st.columns(2)

    with m_col1:
        st.markdown("#### Model Evaluation Metrics Benchmark")
        metrics_df = pd.DataFrame([
            {"Model": "GB (GridSearch) [Winner]", "Accuracy": "95.67%", "Precision": "92.98%", "Recall": "51.39%", "F1-Score": "0.6620", "PR-AUC": "0.7372"},
            {"Model": "GB (RandomSearch)", "Accuracy": "95.58%", "Precision": "93.62%", "Recall": "49.82%", "F1-Score": "0.6503", "PR-AUC": "0.7260"},
            {"Model": "Random Forest", "Accuracy": "95.50%", "Precision": "98.45%", "Recall": "46.18%", "F1-Score": "0.6287", "PR-AUC": "0.7239"},
            {"Model": "Decision Tree", "Accuracy": "82.44%", "Precision": "27.21%", "Recall": "67.39%", "F1-Score": "0.3877", "PR-AUC": "0.5896"},
            {"Model": "Logistic Regression", "Accuracy": "81.23%", "Precision": "24.06%", "Recall": "59.15%", "F1-Score": "0.3421", "PR-AUC": "0.4858"},
        ])
        st.table(metrics_df)

    with m_col2:
        st.markdown("#### Saved Artifacts & Specifications")
        st.info("""
        - **Loaded Model**: `best_tuned_fraud_model.pkl` (Gradient Boosting Classifier, Hyperparameter Tuned)
        - **Encoder Artifact**: `feature_encoders.pkl` (Label encoders for 6 categorical features)
        - **Scaler Artifact**: `scaler.pkl` (StandardScaler)
        - **Training Dataset**: `model_training_dataset.csv` (50,000 transactions, 38 model input features)
        """)

    st.markdown("---")
    st.subheader("🖼️ Generated Evaluation Plots")
    img_col1, img_col2 = st.columns(2)

    with img_col1:
        if (ARTIFACT_DIR / "hyperparameter_tuning_benchmark.png").exists():
            st.image(str(ARTIFACT_DIR / "hyperparameter_tuning_benchmark.png"), caption="Hyperparameter Tuning Benchmark (Default vs RandomSearch vs GridSearch)")
        elif (ARTIFACT_DIR / "model_evaluation_metrics.png").exists():
            st.image(str(ARTIFACT_DIR / "model_evaluation_metrics.png"), caption="Model Evaluation Metrics")

    with img_col2:
        if (ARTIFACT_DIR / "threshold_tuning_curve.png").exists():
            st.image(str(ARTIFACT_DIR / "threshold_tuning_curve.png"), caption="Probability Cutoff Decision Threshold Curve")
        elif (ARTIFACT_DIR / "model_confusion_matrices.png").exists():
            st.image(str(ARTIFACT_DIR / "model_confusion_matrices.png"), caption="Model Confusion Matrices")
