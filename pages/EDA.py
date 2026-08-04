import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Exploratory Data Analysis", page_icon="📉", layout="wide")

st.title("📉 Exploratory Data Analysis")
st.markdown("Explore feature distributions, correlations, and class separations from predicted data.")

FILE = "outputs/latest_predictions.csv"

if not os.path.exists(FILE):
    st.warning("Please run a prediction from the Home page first.")
    st.stop()

df = pd.read_csv(FILE)

# Color Scheme
status_colors = {"Fraud": "#d9534f", "Legitimate": "#5cb85c"}

st.subheader("📋 Dataset Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Rows", f"{len(df):,}")
c2.metric("Total Columns", len(df.columns))
c3.metric("Missing Values", int(df.isnull().sum().sum()))
c4.metric("Duplicate Rows", int(df.duplicated().sum()))

st.divider()

with st.expander("📄 Preview Raw Data"):
    st.dataframe(df.head(20), use_container_width=True)

# -------------------------------------------------------------
# AMOUNT & TIME DISTRIBUTIONS
# -------------------------------------------------------------
if "Amount" in df.columns or "Time" in df.columns:
    st.subheader("💰 Financial & Temporal Signals")
    col1, col2 = st.columns(2)

    with col1:
        if "Amount" in df.columns:
            use_log = st.checkbox("Apply Log Scale for Amount Axis", value=True)
            fig_amt = px.histogram(
                df, 
                x="Amount", 
                color="Prediction", 
                nbins=50, 
                log_y=use_log,
                color_discrete_map=status_colors,
                title="Transaction Amount Distribution"
            )
            st.plotly_chart(fig_amt, use_container_width=True)

    with col2:
        if "Time" in df.columns:
            fig_time = px.histogram(
                df, 
                x="Time", 
                color="Prediction", 
                nbins=50, 
                color_discrete_map=status_colors,
                title="Transaction Time Distribution (Seconds)"
            )
            st.plotly_chart(fig_time, use_container_width=True)

st.divider()

# -------------------------------------------------------------
# AMOUNT VS PROBABILITY SCATTER & BOX PLOT
# -------------------------------------------------------------
if "Amount" in df.columns and "Fraud Probability" in df.columns:
    st.subheader("📈 Amount vs. Risk Profile")
    col3, col4 = st.columns(2)

    with col3:
        fig_scatter = px.scatter(
            df, 
            x="Amount", 
            y="Fraud Probability", 
            color="Prediction",
            color_discrete_map=status_colors,
            title="Amount vs. Fraud Probability Score",
            hover_data=["Amount", "Fraud Probability"]
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col4:
        fig_box = px.box(
            df, 
            x="Prediction", 
            y="Amount", 
            color="Prediction", 
            color_discrete_map=status_colors,
            title="Amount Spread by Prediction Class",
            points="outliers"
        )
        st.plotly_chart(fig_box, use_container_width=True)

st.divider()

# -------------------------------------------------------------
# FEATURE EXPLORER (PCA DISTRIBUTIONS)
# -------------------------------------------------------------
features = [
    "Time", "Amount", "Fraud Probability",
    "V1","V2","V3","V4","V5","V6","V7","V8",
    "V9","V10","V11","V12","V13","V14","V15",
    "V16","V17","V18","V19","V20","V21","V22",
    "V23","V24","V25","V26","V27","V28"
]
available = [f for f in features if f in df.columns]

st.subheader("🔍 Deep Feature Explorer")
st.caption("Select any PCA feature to inspect how strongly it separates Fraud from Legitimate transactions.")

feature = st.selectbox("Select Feature to Analyze", available, index=available.index("V14") if "V14" in available else 0)

fig_feat = px.histogram(
    df, 
    x=feature, 
    color="Prediction", 
    nbins=40, 
    marginal="box", 
    color_discrete_map=status_colors,
    title=f"{feature} Feature Distribution & Class Separation"
)
st.plotly_chart(fig_feat, use_container_width=True)

st.divider()

# -------------------------------------------------------------
# CORRELATION HEATMAP
# -------------------------------------------------------------
st.subheader("🔥 Feature Correlation Matrix")

numeric_df = df.select_dtypes(include="number")

# Optional toggle for high-impact features
show_top_only = st.checkbox("Show top key features only (V1-V17, Amount, Fraud Probability)", value=True)

if show_top_only:
    key_cols = [c for c in ["Fraud Probability", "Amount", "Time", "V10", "V12", "V14", "V17", "V11", "V4"] if c in numeric_df.columns]
    heatmap_df = numeric_df[key_cols]
else:
    heatmap_df = numeric_df

corr = heatmap_df.corr()

fig_corr = go.Figure(
    data=go.Heatmap(
        z=corr.values, 
        x=corr.columns, 
        y=corr.columns, 
        colorscale="RdBu", 
        zmin=-1, 
        zmax=1,
        text=corr.values.round(2),
        texttemplate="%{text}" if len(corr.columns) <= 10 else None
    )
)
fig_corr.update_layout(height=650 if show_top_only else 800)
st.plotly_chart(fig_corr, use_container_width=True)

st.divider()

# -------------------------------------------------------------
# STATISTICAL SUMMARY
# -------------------------------------------------------------
st.subheader("📊 Feature Statistical Summary")
st.dataframe(numeric_df.describe().T, use_container_width=True)

summary_csv = numeric_df.describe().to_csv()
st.download_button(
    "📥 Download Statistical Summary (CSV)", 
    summary_csv, 
    file_name="eda_feature_summary.csv",
    mime="text/csv", 
    use_container_width=True
)