import os
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")

st.title("📊 CreditShield AI Dashboard")
st.markdown("### Executive Summary & Historical Prediction Analytics")

FILE = "outputs/latest_predictions.csv"
HISTORY_FILE = "outputs/prediction_history.csv"

if not os.path.exists(FILE):
    st.warning("Please run a prediction from the Home page first.")
    st.stop()

df = pd.read_csv(FILE)

# Categorize Risk Levels based on probability thresholds
df["Risk Level"] = pd.cut(
    df["Fraud Probability"],
    bins=[-0.01, 0.30, 0.70, 1.0],
    labels=["🟢 Low", "🟡 Medium", "🔴 High"]
)

# -------------------------------------------------------------
# GLOBAL DASHBOARD FILTERS (CURRENT RUN)
# -------------------------------------------------------------
st.subheader("🔍 Filter Current Run Data")
f_col1, f_col2, f_col3 = st.columns(3)

with f_col1:
    selected_status = st.multiselect(
        "Filter by Status",
        options=["Fraud", "Legitimate"],
        default=["Fraud", "Legitimate"]
    )

with f_col2:
    available_risks = list(df["Risk Level"].cat.categories)
    selected_risk = st.multiselect(
        "Filter by Risk Level",
        options=available_risks,
        default=available_risks
    )

with f_col3:
    prob_range = st.slider(
        "Filter by Fraud Probability Range",
        min_value=0.0,
        max_value=1.0,
        value=(0.0, 1.0),
        step=0.05
    )

# Guard against unchecking all filter items
if not selected_status or not selected_risk:
    st.warning("⚠️ Please select at least one Status tag and Risk Level to display dashboard analytics.")
    st.stop()

# Apply Filters to current run
min_prob, max_prob = prob_range
filtered_df = df[
    (df["Prediction"].isin(selected_status)) &
    (df["Risk Level"].isin(selected_risk)) &
    (df["Fraud Probability"] >= min_prob) &
    (df["Fraud Probability"] <= max_prob)
].copy()

if filtered_df.empty:
    st.warning("🔍 No transactions match the selected filter criteria. Please adjust your status or probability range selections.")
    st.stop()

# -------------------------------------------------------------
# METRICS & KPIS (CURRENT RUN)
# -------------------------------------------------------------
total = len(filtered_df)
fraud = int((filtered_df["Prediction"] == "Fraud").sum())
legitimate = total - fraud
fraud_percent = (fraud / total) * 100 if total > 0 else 0.0
avg_probability = filtered_df["Fraud Probability"].mean() * 100 if total > 0 else 0.0
high_risk = int((filtered_df["Risk Level"] == "🔴 High").sum())

st.caption(f"Displaying metrics for **{total:,}** of **{len(df):,}** total predicted transactions.")

st.subheader("📌 Key Performance Indicators (Latest Run)")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Transactions", f"{total:,}")
c2.metric("Fraud Flagged", f"{fraud:,}")
c3.metric("Legitimate", f"{legitimate:,}")
c4.metric("Fraud Rate", f"{fraud_percent:.2f}%")
c5.metric("High Risk", f"{high_risk:,}")

st.divider()

# -------------------------------------------------------------
# CHARTS ROW 1: DISTRIBUTIONS
# -------------------------------------------------------------
col1, col2 = st.columns(2)

status_colors = {"Fraud": "#d9534f", "Legitimate": "#5cb85c"}
risk_colors = {"🔴 High": "#d9534f", "🟡 Medium": "#f0ad4e", "🟢 Low": "#5cb85c"}

with col1:
    fig1 = px.pie(
        filtered_df, 
        names="Prediction", 
        hole=0.45, 
        title="Prediction Distribution",
        color="Prediction",
        color_discrete_map=status_colors
    )
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    fig2 = px.pie(
        filtered_df, 
        names="Risk Level", 
        hole=0.45, 
        title="Risk Level Distribution",
        color="Risk Level",
        color_discrete_map=risk_colors
    )
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# -------------------------------------------------------------
# CHARTS ROW 2: HISTOGRAM & TOP 10 RISK
# -------------------------------------------------------------
col3, col4 = st.columns(2)
with col3:
    fig3 = px.histogram(
        filtered_df, 
        x="Fraud Probability", 
        color="Prediction", 
        nbins=30, 
        title="Fraud Probability Distribution",
        color_discrete_map=status_colors
    )
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    top10 = filtered_df.sort_values("Fraud Probability", ascending=False).head(10).copy()
    top10["Txn ID"] = [f"Txn #{i}" for i in top10.index]

    fig4 = px.bar(
        top10, 
        x="Fraud Probability", 
        y="Txn ID", 
        orientation="h", 
        color="Fraud Probability",
        color_continuous_scale="Reds",
        title="Top 10 High-Risk Transactions"
    )
    fig4.update_layout(yaxis=dict(autorange="reversed"), yaxis_title="Transaction ID")
    st.plotly_chart(fig4, use_container_width=True)

st.divider()

# -------------------------------------------------------------
# TABLE: TOP HIGH RISK TRANSACTIONS
# -------------------------------------------------------------
st.subheader("🚨 Top High-Risk Transactions Table")

def style_prediction_df(df_input: pd.DataFrame):
    """Highlight Fraud rows cleanly across Pandas versions."""
    def highlight_row(val):
        if val == "Fraud":
            return "background-color: #ffcccc; color: #990000; font-weight: bold;"
        return "background-color: #e6ffe6; color: #006600;"

    styler = df_input.style
    if hasattr(styler, "map"):
        return styler.map(highlight_row, subset=["Prediction"])
    return styler.applymap(highlight_row, subset=["Prediction"])

display_top10 = top10.drop(columns=["Txn ID"], errors="ignore")
st.dataframe(style_prediction_df(display_top10), use_container_width=True)

st.divider()

# -------------------------------------------------------------
# PREDICTION HISTORY SECTION (CLEAN & COLLAPSED)
# -------------------------------------------------------------
st.subheader("🕒 Historical Prediction Audit Trail")

if os.path.exists(HISTORY_FILE) and os.path.getsize(HISTORY_FILE) > 0:
    history_df = pd.read_csv(HISTORY_FILE)
    
    if "Timestamp" in history_df.columns:
        history_df["Timestamp"] = pd.to_datetime(history_df["Timestamp"], errors="coerce")
        history_df = history_df.sort_values("Timestamp", ascending=False)

    # Action bar: Filter + Clear History Button
    h_top1, h_top2 = st.columns([3, 1])
    with h_top1:
        modes_available = history_df["Mode"].unique().tolist() if "Mode" in history_df.columns else []
        selected_modes = st.multiselect(
            "Filter Audit Trail by Mode",
            options=modes_available,
            default=modes_available
        )
    with h_top2:
        st.write("") # Spacer
        if st.button("🗑️ Clear History", type="secondary", use_container_width=True):
            empty_history = pd.DataFrame(columns=["Timestamp", "Mode", "Transactions", "Fraud", "Legitimate"])
            empty_history.to_csv(HISTORY_FILE, index=False)
            st.success("History cleared!")
            st.rerun()

    filtered_history = history_df[history_df["Mode"].isin(selected_modes)] if selected_modes else history_df

    # Quick Audit Table
    st.dataframe(filtered_history, use_container_width=True)

    # Optional Collapsed Trend Charts
    with st.expander("📈 View Historical Trend Charts"):
        col_h1, col_h2 = st.columns(2)
        with col_h1:
            if "Fraud" in filtered_history.columns and "Timestamp" in filtered_history.columns:
                fig5 = px.line(
                    filtered_history, 
                    x="Timestamp", 
                    y="Fraud", 
                    color="Mode" if "Mode" in filtered_history.columns else None,
                    markers=True, 
                    title="Fraud Cases Flagged Over Time"
                )
                st.plotly_chart(fig5, use_container_width=True)

        with col_h2:
            if "Transactions" in filtered_history.columns and "Timestamp" in filtered_history.columns:
                fig6 = px.bar(
                    filtered_history, 
                    x="Timestamp", 
                    y="Transactions", 
                    color="Mode" if "Mode" in filtered_history.columns else None, 
                    title="Transaction Volume per Run"
                )
                st.plotly_chart(fig6, use_container_width=True)

    st.download_button(
        "📥 Download Full Prediction History (CSV)",
        filtered_history.to_csv(index=False),
        file_name="creditshield_prediction_history.csv",
        mime="text/csv",
        use_container_width=True,
        type="secondary"
    )

else:
    st.info("No prediction history recorded yet. Run predictions from the Home page to populate historical metrics.")

