import os
import json
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Model Comparison", page_icon="🤖", layout="wide")

st.title("🤖 Model Comparison")

MODEL_FILE = "models/model_comparison.json"

if not os.path.exists(MODEL_FILE):
    st.warning("Model comparison file not found.")
    st.info("Run train_model.py first.")
    st.stop()

with open(MODEL_FILE, "r") as f:
    data = json.load(f)

comparison = []
for model_name, metrics in data.items():
    comparison.append({
        "Model": model_name,
        "Accuracy": metrics["accuracy"],
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
        "F1 Score": metrics["f1_score"],
        "ROC-AUC": metrics["roc_auc"]
    })

df = pd.DataFrame(comparison)

st.subheader("Performance Comparison")
st.dataframe(df, use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    fig = px.bar(df, x="Model", y="ROC-AUC", color="Model", text="ROC-AUC", title="ROC-AUC Comparison")
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig.update_layout(yaxis_range=[0, 1.15])
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig2 = px.bar(df, x="Model", y="Accuracy", color="Model", text="Accuracy", title="Accuracy Comparison")
    fig2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig2.update_layout(yaxis_range=[0, 1.15])
    st.plotly_chart(fig2, use_container_width=True)

metrics_df = df.melt(
    id_vars="Model",
    value_vars=["Precision", "Recall", "F1 Score"],
    var_name="Metric",
    value_name="Score"
)

fig3 = px.bar(
    metrics_df, x="Metric", y="Score", color="Model", barmode="group",
    title="Precision, Recall & F1 Score Comparison"
)
st.plotly_chart(fig3, use_container_width=True)

# Radar Chart implementation
radar = df.melt(id_vars="Model", var_name="Metric", value_name="Score")

fig4 = px.line_polar(
    radar, r="Score", theta="Metric", color="Model", line_close=True,
    title="Overall Model Metrics Radar Comparison"
)

# Fixed update method using update_polars
fig4.update_polars(radialaxis=dict(visible=True, range=[0, 1]))

st.plotly_chart(fig4, use_container_width=True)

best = df.sort_values("ROC-AUC", ascending=False).iloc[0]

st.success(f"""
🏆 **Best Model Selected:** {best['Model']}
- **ROC-AUC Score:** {best['ROC-AUC']:.4f}
""")

csv = df.to_csv(index=False)
st.download_button(
    "📥 Download Comparison CSV", csv, file_name="model_comparison.csv", mime="text/csv", use_container_width=True
)