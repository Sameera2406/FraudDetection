import os
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.express as px
import streamlit as st
import shap

MODEL_PATH = "models/fraud_model.pkl"
SCALER_PATH = "models/scaler.pkl"

FEATURE_COLUMNS = [
    "Time",
    "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8",
    "V9", "V10", "V11", "V12", "V13", "V14", "V15",
    "V16", "V17", "V18", "V19", "V20", "V21", "V22",
    "V23", "V24", "V25", "V26", "V27", "V28",
    "Amount"
]

@st.cache_resource
def load_artifacts():
    """Loads and caches the model and scaler artifacts."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        return None, None
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

@st.cache_resource
def get_shap_explainer(_model):
    """Caches the SHAP TreeExplainer object to speed up execution."""
    return shap.TreeExplainer(_model)

def preprocess_data(df, scaler):
    """Preprocesses input DataFrame by aligning columns and scaling Amount."""
    data = df.copy()

    if "Class" in data.columns:
        data = data.drop(columns=["Class"])

    # Ensure all required features are present
    for col in FEATURE_COLUMNS:
        if col not in data.columns:
            data[col] = 0.0

    data = data[FEATURE_COLUMNS]
    
    if scaler is not None:
        data["Amount"] = scaler.transform(data[["Amount"]])

    return data

def predict_dataframe(df):
    """Runs model prediction on a dataframe, formats labels, and adds probabilities."""
    model, scaler = load_artifacts()

    if model is None or scaler is None:
        # Fallback dummy logic if model artifacts are not present yet
        result = df.copy()
        if "Class" in result.columns:
            result = result.drop(columns=["Class"])
        result["Prediction"] = "Legitimate"
        result["Fraud Probability"] = 0.05
        return result

    processed = preprocess_data(df, scaler)

    predictions = model.predict(processed)
    probabilities = model.predict_proba(processed)[:, 1]

    result = df.copy()

    if "Class" in result.columns:
        result = result.drop(columns=["Class"])

    result["Prediction"] = predictions
    result["Prediction"] = result["Prediction"].replace({
        0: "Legitimate",
        1: "Fraud"
    })

    result["Fraud Probability"] = probabilities

    return result

def save_prediction_history(result, mode):
    """Logs run summary metrics into an output CSV file."""
    os.makedirs("outputs", exist_ok=True)
    history_file = os.path.join("outputs", "prediction_history.csv")

    history_row = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Mode": mode,
        "Transactions": len(result),
        "Fraud": int((result["Prediction"] == "Fraud").sum()),
        "Legitimate": int((result["Prediction"] == "Legitimate").sum()),
        "Average Risk (%)": round(result["Fraud Probability"].mean() * 100, 2)
    }

    if os.path.isfile(history_file):
        history = pd.read_csv(history_file)
    else:
        history = pd.DataFrame(columns=[
            "Timestamp", "Mode", "Transactions", "Fraud", "Legitimate", "Average Risk (%)"
        ])

    history.loc[len(history)] = history_row
    history.to_csv(history_file, index=False)

def plot_shap_waterfall(model, input_df: pd.DataFrame, max_features: int = 8):
    """Generates a Plotly horizontal bar chart showing top SHAP values for a single transaction."""
    scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
    processed_df = preprocess_data(input_df, scaler)
    
    explainer = get_shap_explainer(model)
    shap_values = explainer(processed_df)

    if len(shap_values.values.shape) == 3:
        vals = shap_values.values[0][:, 1]
    else:
        vals = shap_values.values[0]

    feature_names = processed_df.columns

    df_shap = pd.DataFrame({
        'Feature': feature_names,
        'SHAP Value': vals,
        'Impact': ['Increases Fraud Risk' if v > 0 else 'Decreases Fraud Risk' for v in vals],
        'AbsValue': [abs(v) for v in vals]
    })

    df_shap = df_shap.sort_values(by='AbsValue', ascending=False).head(max_features)
    df_shap = df_shap.sort_values(by='AbsValue', ascending=True)

    fig = px.bar(
        df_shap,
        x='SHAP Value',
        y='Feature',
        color='Impact',
        orientation='h',
        color_discrete_map={
            'Increases Fraud Risk': '#EF553B',
            'Decreases Fraud Risk': '#00CC96'
        },
        title="<b>SHAP Feature Impact Breakdown</b>"
    )

    fig.update_layout(
        xaxis_title="Contribution to Fraud Probability",
        yaxis_title="Feature",
        height=350,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    return fig