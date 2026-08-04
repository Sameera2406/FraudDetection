import os
import json
import joblib
import warnings

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

DATASET_PATH = "dataset/creditcard.csv"
MODEL_DIR = "models"
RANDOM_STATE = 42

os.makedirs(MODEL_DIR, exist_ok=True)

def downsample_array(arr, max_points=500):
    if len(arr) <= max_points:
        return arr.tolist()
    indices = np.linspace(0, len(arr) - 1, max_points, dtype=int)
    return arr[indices].tolist()

print("Loading dataset...")
df = pd.read_csv(DATASET_PATH)

fraud_rate = df["Class"].mean()

X = df.drop("Class", axis=1)
y = df["Class"]

scaler = StandardScaler()
X["Amount"] = scaler.fit_transform(X[["Amount"]])
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

print("Applying SMOTE...")
smote = SMOTE(random_state=RANDOM_STATE)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    "XGBoost": XGBClassifier(
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6
    )
}

results = {}
best_model = None
best_model_name = ""
best_auc = 0

for model_name, model in models.items():
    print(f"Training {model_name}...")
    model.fit(X_train_smote, y_train_smote)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_prob)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    results[model_name] = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "confusion_matrix": cm.tolist(),
        "roc_curve": {
            "fpr": downsample_array(fpr),
            "tpr": downsample_array(tpr)
        },
        "pr_curve": {
            "precision": downsample_array(precision_curve),
            "recall": downsample_array(recall_curve)
        }
    }

    if roc_auc > best_auc:
        best_auc = roc_auc
        best_model = model
        best_model_name = model_name

joblib.dump(best_model, os.path.join(MODEL_DIR, "fraud_model.pkl"))

if hasattr(best_model, "feature_importances_"):
    feature_importance = {
        "features": list(X.columns),
        "importance": best_model.feature_importances_.tolist()
    }
    with open(os.path.join(MODEL_DIR, "feature_importance.json"), "w") as f:
        json.dump(feature_importance, f, indent=4)

with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
    json.dump({
        "best_model": best_model_name,
        "metrics": results[best_model_name],
        "trained_on_rows": int(df.shape[0]),
        "fraud_rate": float(fraud_rate)
    }, f, indent=4)

with open(os.path.join(MODEL_DIR, "model_comparison.json"), "w") as f:
    json.dump(results, f, indent=4)

print(f"\nBest Model: {best_model_name} (ROC-AUC: {best_auc:.5f})")
print("Training Complete!")