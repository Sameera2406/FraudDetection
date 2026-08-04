# 💳 Credit Card Fraud Detection using Machine Learning

A machine learning-powered web application for detecting fraudulent credit card transactions. This project uses an XGBoost classification model and provides an interactive Streamlit dashboard for fraud prediction, exploratory data analysis, model comparison, and performance evaluation.

## 🚀 Live Demo

🔗 https://frauddetection-npkxiaagngzxt6upgkwxfd.streamlit.app/

## 📌 Features

- 🔍 Real-time fraud prediction
- 📊 Interactive dashboard
- 📈 Exploratory Data Analysis (EDA)
- 🤖 Model performance evaluation
- 📉 Model comparison
- ⭐ Feature importance visualization
- 🎨 Interactive charts using Plotly
- 🌐 Deployed using Streamlit Community Cloud


## 🛠️ Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Plotly
- Joblib

## 📂 Project Structure

```text
CreditFraudDetection/
├── dataset/
│   └── demo_sample.csv
│
├── models/
│   ├── fraud_model.pkl
│   ├── scaler.pkl
│   ├── feature_importance.json
│   ├── metrics.json
│   └── model_comparison.json
│
├── outputs/
│
├── pages/
│   ├── Dashboard.py
│   ├── EDA.py
│   ├── Model_Comparison.py
│   └── Model_Performance.py
│
├── app.py
├── utils.py
├── train_model.py
├── requirements.txt
└── .gitignore
```

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/Sameera2406/FraudDetection.git
```

Move into the project directory

```bash
cd FraudDetection
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

## 📊 Machine Learning Workflow

- Data Preprocessing
- Feature Scaling
- Model Training
- Fraud Prediction
- Model Evaluation
- Performance Metrics
- Feature Importance Analysis
- Interactive Visualization

---

## 📈 Model Used

- **XGBoost Classifier**

Evaluation Metrics:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score

---

## 📷 Application Pages

- 🏠 Home
- 📊 Dashboard
- 📈 Exploratory Data Analysis (EDA)
- 📉 Model Comparison
- 📋 Model Performance

---

## 💡 Future Improvements

- Batch prediction using CSV upload
- User authentication
- Download prediction reports
- Model retraining from UI
- Explainable AI improvements
- Deployment using Docker and AWS

---

## 👩‍💻 Author

**Sameera Mula**

B.Tech - Computer Science & Engineering

GitHub: https://github.com/Sameera2406

---

## ⭐ If you found this project useful

Please consider giving this repository a ⭐ on GitHub.
