import os
import pandas as pd
import streamlit as st
from utils import (
    predict_dataframe, 
    save_prediction_history, 
    load_artifacts, 
    plot_shap_waterfall
)

# -----------------------------
# CONSTANTS & CONFIG
# -----------------------------
REQUIRED_COLUMNS = [
    "Time",
    "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8",
    "V9", "V10", "V11", "V12", "V13", "V14", "V15",
    "V16", "V17", "V18", "V19", "V20", "V21", "V22",
    "V23", "V24", "V25", "V26", "V27", "V28",
    "Amount"
]

# Mean V-feature values computed from the 492 real Class==1 (confirmed fraud) rows
# in dataset/creditcard.csv, vs. ~0 for the Class==0 (legitimate) mean.
FRAUD_CLASS_MEANS = {
    "V10": -5.676883,
    "V12": -6.259393,
    "V14": -6.971723,
    "V17": -6.665836,
}

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="CreditShield ",
    page_icon="💳",
    layout="wide"
)

# Initialize Session State for Manual Inputs Presets
if "manual_amount" not in st.session_state:
    st.session_state["manual_amount"] = 150.0
if "manual_time" not in st.session_state:
    st.session_state["manual_time"] = 45000
if "manual_loc" not in st.session_state:
    st.session_state["manual_loc"] = "Domestic / Saved Address"
if "manual_dev" not in st.session_state:
    st.session_state["manual_dev"] = "Recognized Device & Usual Pattern"

# -----------------------------
# SIDEBAR
# -----------------------------
with st.sidebar:
    st.title("💳 CreditShield ")
    st.success("AI-Powered Fraud Detection")
    st.markdown("""
    ### Technologies
    - Python
    - Streamlit
    - Scikit-Learn
    - XGBoost / Random Forest
    - SHAP Explainable AI
    - Plotly & Pandas
    """)
    
    st.markdown("---")
    st.markdown("### ⚙️ Risk Settings")
    threshold = st.slider(
        "Decision Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Lower thresholds flag more fraud (higher recall), but increase false alarms."
    )

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def execute_prediction(data_df: pd.DataFrame, source_name: str, current_threshold: float) -> pd.DataFrame:
    clean_df = data_df.drop(columns=["Class"], errors="ignore")
    result_df = predict_dataframe(clean_df)
    
    # Recalculate prediction label based on dynamic sidebar threshold
    result_df["Prediction"] = result_df["Fraud Probability"].apply(
        lambda p: "Fraud" if p >= current_threshold else "Legitimate"
    )
    
    save_prediction_history(result_df, source_name)
    
    os.makedirs("outputs", exist_ok=True)
    result_df.to_csv("outputs/latest_predictions.csv", index=False)
    
    st.session_state["result"] = result_df
    return result_df

def style_prediction_df(df: pd.DataFrame):
    """Highlight Fraud predictions in light red and Legitimate in light green."""
    def highlight_row(val):
        if val == "Fraud":
            return "background-color: #ffcccc; color: #990000; font-weight: bold;"
        return "background-color: #e6ffe6; color: #006600;"

    # Supports both Pandas 2.1+ (.map) and older versions (.applymap)
    styler = df.style
    if hasattr(styler, "map"):
        return styler.map(highlight_row, subset=["Prediction"])
    return styler.applymap(highlight_row, subset=["Prediction"])

def render_summary_dashboard(result_df: pd.DataFrame):
    """Renders execution summary metrics and CSV report export."""
    total_txns = len(result_df)
    fraud_count = int((result_df["Prediction"] == "Fraud").sum())
    legit_count = total_txns - fraud_count
    fraud_rate = (fraud_count / total_txns) * 100 if total_txns > 0 else 0.0

    st.markdown("---")
    st.subheader("📊 Execution Summary")

    # Metric KPI Cards
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Processed", f"{total_txns:,}")
    m2.metric("Flagged Fraud", f"{fraud_count:,}", delta=f"{fraud_rate:.2f}% Risk Rate", delta_color="inverse")
    m3.metric("Approved Legitimate", f"{legit_count:,}")
    m4.metric("Decision Threshold", f"{threshold * 100:.0f}%")

    # Download Report Button
    st.download_button(
        label="📥 Download Prediction Report (CSV)",
        data=result_df.to_csv(index=False).encode('utf-8'),
        file_name="creditshield_fraud_predictions.csv",
        mime="text/csv",
        use_container_width=True,
        type="secondary"
    )

    st.markdown("---")
    st.subheader("📋 Output Preview")
    st.dataframe(
        style_prediction_df(result_df.head(10)),
        use_container_width=True
    )

# -----------------------------
# HEADER
# -----------------------------
st.title("💳 Credit Card Fraud Detection")
st.markdown("""
### Smart Credit Card Fraud Detection and Risk Analysis System

Detect fraudulent credit card transactions using Machine Learning and SHAP Explainability.
Choose one of the prediction modes below.
""")

# -----------------------------
# PREDICTION MODE
# -----------------------------
mode = st.radio(
    "Choose Prediction Mode",
    [
        "📂 Batch Prediction",
        "🧪 Demo Dataset",
        "✍️ Manual Transaction"
    ],
    horizontal=True
)

# =====================================================
# BATCH PREDICTION
# =====================================================
if mode == "📂 Batch Prediction":
    st.subheader("📂 Upload Transaction Dataset")

    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file is None:
        st.info("Upload a CSV file to begin.")
        st.stop()

    df = pd.read_csv(uploaded_file)

    if "Class" in df.columns:
        st.info("Detected 'Class' column. It will be ignored during inference.")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]

    if missing:
        st.error(f"Missing required columns: {missing}")
        st.stop()

    st.success(f"Loaded {len(df):,} Transactions")

    with st.expander("Dataset Preview"):
        st.dataframe(df.head(), use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Missing Values", int(df.isnull().sum().sum()))
    c4.metric("Duplicates", int(df.duplicated().sum()))

    if st.button("🚀 Predict Fraud", type="primary", use_container_width=True):
        with st.spinner("Running Fraud Detection Model..."):
            result = execute_prediction(df, "Batch Prediction", threshold)

        st.success("Prediction Completed Successfully!")
        render_summary_dashboard(result)


# =====================================================
# DEMO DATASET
# =====================================================
elif mode == "🧪 Demo Dataset":
    st.subheader("🧪 Try CreditShield AI Instantly")
    st.write("""
    No dataset? No problem!
    
    Use a sample from the Kaggle Credit Card Fraud Detection dataset
    to explore the application.
    """)

    st.caption(
        "This sample contains all 492 real confirmed-fraud transactions from the Kaggle "
        "dataset plus 4,500 randomly sampled legitimate transactions (~10% fraud rate), "
        "so the demo reliably surfaces fraud detections."
    )

    rows = st.slider(
        "Number of Demo Transactions",
        min_value=100,
        max_value=4992,
        value=1000,
        step=100
    )

    if st.button("🚀 Run Demo", use_container_width=True, type="primary"):
        dataset_path = "dataset/demo_sample.csv"

        if not os.path.exists(dataset_path):
            st.error(f"Demo dataset file not found at path: `{dataset_path}`.")
            st.stop()

        with st.spinner("Loading Demo Dataset..."):
            demo_df = pd.read_csv(dataset_path)
            demo_sample = demo_df.sample(rows, random_state=42)
            result = execute_prediction(demo_sample, "Demo Dataset", threshold)

        st.success("Demo Prediction Completed!")
        render_summary_dashboard(result)


# =====================================================
# MANUAL TRANSACTION (WITH SHAP XAI)
# =====================================================
elif mode == "✍️ Manual Transaction":
    st.subheader("✍️ Live Risk Evaluator")
    st.write("Simulate a transaction using real-world business attributes.")

    # Preset Triggers
    st.markdown("#### ⚡ Quick Preset Scenarios")
    p_col1, p_col2 = st.columns(2)
    
    if p_col1.button("🟢 Preset: Typical Normal Transaction", use_container_width=True):
        st.session_state["manual_amount"] = 45.0
        st.session_state["manual_time"] = 45000
        st.session_state["manual_loc"] = "Domestic / Saved Address"
        st.session_state["manual_dev"] = "Recognized Device & Usual Pattern"
        st.rerun()

    if p_col2.button("🚨 Preset: High-Risk Suspicious Fraud", use_container_width=True):
        st.session_state["manual_amount"] = 2850.0
        st.session_state["manual_time"] = 1200
        st.session_state["manual_loc"] = "International / High-Risk IP"
        st.session_state["manual_dev"] = "Suspicious Automated Behavior"
        st.rerun()

    st.caption(
        "ℹ️ The dataset's V1–V28 features are anonymized PCA components. "
        "The dropdowns map human criteria to the actual average feature patterns "
        "observed in confirmed fraud cases from the Kaggle dataset."
    )

    col1, col2 = st.columns(2)
    with col1:
        amount = st.number_input(
            "💰 Transaction Amount ($)", 
            min_value=0.0, 
            value=float(st.session_state["manual_amount"]), 
            step=10.0
        )
        location_options = ["Domestic / Saved Address", "International / High-Risk IP"]
        location_risk = st.selectbox(
            "📍 Location Signal", 
            options=location_options,
            index=location_options.index(st.session_state["manual_loc"])
        )
    
    with col2:
        time_val = st.number_input(
            "⏰ Time (Seconds from midnight)", 
            min_value=0, 
            value=int(st.session_state["manual_time"]), 
            step=100
        )
        device_options = ["Recognized Device & Usual Pattern", "New Unrecognized Device", "Suspicious Automated Behavior"]
        device_risk = st.selectbox(
            "📱 Device & Behavioral Profile", 
            options=device_options,
            index=device_options.index(st.session_state["manual_dev"])
        )

    if st.button("🚀 Evaluate Transaction", use_container_width=True, type="primary"):
        # 1. Neutral baseline row for all features
        manual_data = {col: 0.0 for col in REQUIRED_COLUMNS}
        manual_data["Amount"] = float(amount)
        manual_data["Time"] = float(time_val)

        # 2. Map risk selections to real statistical PCA fraud means
        if location_risk == "International / High-Risk IP":
            manual_data["V14"] = FRAUD_CLASS_MEANS["V14"]
            manual_data["V10"] = FRAUD_CLASS_MEANS["V10"]

        if device_risk == "New Unrecognized Device":
            manual_data["V12"] = FRAUD_CLASS_MEANS["V12"] * 0.7
        elif device_risk == "Suspicious Automated Behavior":
            manual_data["V12"] = FRAUD_CLASS_MEANS["V12"]
            manual_data["V17"] = FRAUD_CLASS_MEANS["V17"]

        input_df = pd.DataFrame([manual_data])

        # 3. Predict & Display
        with st.spinner("Processing risk models..."):
            result = execute_prediction(input_df, "Manual Transaction", threshold)
            prediction = result.iloc[0]["Prediction"]
            probability = float(result.iloc[0]["Fraud Probability"])

        st.markdown("---")
        
        if prediction == "Fraud":
            st.error(f"🚨 **High Risk Flagged** (Probability: {probability * 100:.1f}%)")
        else:
            st.success(f"✅ **Transaction Approved** (Fraud Probability: {probability * 100:.1f}%)")

        res_c1, res_c2, res_c3 = st.columns(3)
        res_c1.metric("Prediction", str(prediction))
        res_c2.metric("Fraud Probability", f"{probability * 100:.2f}%")
        res_c3.metric("Threshold Applied", f"{threshold * 100:.0f}%")

        # 4. Explainable AI (SHAP Plot) Section
        st.markdown("---")
        with st.expander("🔍 **Explainable AI (XAI) — Why was this transaction scored this way?**", expanded=True):
            st.write(
                "SHAP (SHapley Additive exPlanations) isolates the exact impact each feature "
                "had on driving the final risk score up or down."
            )
            
            model, _ = load_artifacts()
            if model is not None:
                try:
                    shap_fig = plot_shap_waterfall(model, input_df)
                    st.plotly_chart(shap_fig, use_container_width=True)
                    st.caption(
                        "🔴 **Red bars** represent risk signals pushing the model toward Fraud. "
                        "🟢 **Green bars** represent patterns pulling the transaction toward Legitimate."
                    )
                except Exception as e:
                    st.warning(f"Could not render SHAP breakdown: {e}")
            else:
                st.info("Train and save a model (`models/fraud_model.pkl`) to display interactive SHAP explanations.")