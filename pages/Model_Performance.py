import os
import json
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Model Performance", page_icon="📈", layout="wide")

st.title("📈 Model Performance")

FILE = "models/metrics.json"

if not os.path.exists(FILE):
    st.error("Train the model first by running train_model.py.")
    st.stop()

with open(FILE) as f:
    data = json.load(f)

metrics = data["metrics"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
c2.metric("Precision", f"{metrics['precision']:.4f}")
c3.metric("Recall", f"{metrics['recall']:.4f}")
c4.metric("F1 Score", f"{metrics['f1_score']:.4f}")
c5.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")

st.divider()

roc = metrics["roc_curve"]
fig1 = go.Figure()
fig1.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name="ROC Curve"))
fig1.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(dash="dash")))
fig1.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
st.plotly_chart(fig1, use_container_width=True)

pr = metrics["pr_curve"]
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=pr["recall"], y=pr["precision"], mode="lines", name="PR Curve"))
fig2.update_layout(title="Precision–Recall Curve", xaxis_title="Recall", yaxis_title="Precision")
st.plotly_chart(fig2, use_container_width=True)

cm = metrics["confusion_matrix"]
cm_df = pd.DataFrame(
    cm,
    index=["Actual Legitimate", "Actual Fraud"],
    columns=["Predicted Legitimate", "Predicted Fraud"]
)

fig3 = px.imshow(cm_df, text_auto=True, aspect="auto", title="Confusion Matrix")
st.plotly_chart(fig3, use_container_width=True)

st.success(f"""
### 🏆 Best Model
**{data['best_model']}**
Achieved top ROC-AUC score and was deployed automatically for inference.
""")