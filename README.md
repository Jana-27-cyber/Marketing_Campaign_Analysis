# 📊 Marketing Campaign Performance Analysis & Prediction Using Machine Learning

## 📌 Project Overview

This project analyzes marketing campaign performance using Data Analytics and Machine Learning. It helps businesses evaluate campaign effectiveness, predict future revenue, and identify whether a campaign is likely to generate profit or loss.

The project is developed using Python, Scikit-Learn, Pandas, Plotly, and Streamlit.

---

# 🎯 Objectives

- Analyze marketing campaign performance
- Perform data cleaning and feature engineering
- Visualize campaign insights
- Predict campaign revenue
- Predict campaign profitability
- Compare multiple Machine Learning models
- Build an interactive Streamlit dashboard

---

# 🏢 Brands Included

- Nykaa
- Purplle
- Tira

---

# 📂 Dataset Features

- Campaign Type
- Target Audience
- Duration
- Channel Used
- Impressions
- Clicks
- Leads
- Conversions
- Revenue
- Acquisition Cost
- ROI
- Language
- Engagement Score
- Customer Segment
- Brand

---

# ⚙️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Plotly
- Streamlit
- Joblib

---

# 🧹 Feature Engineering

The following preprocessing techniques were applied:

- Missing Value Handling
- ROI Validation
- Profit Flag Creation
- ROI Percentage Calculation
- MultiLabelBinarizer Encoding for Marketing Channels
- Label Encoding for Categorical Features

---

# 🤖 Machine Learning Models

## Regression Models

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor ✅ Best Model

### Best Regression Result

- MAE : 164653.04
- RMSE : 252302.05
- R² Score : 0.7191

---

## Classification Models

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier ✅ Best Model

### Best Classification Result

- Accuracy : 90.11%
- Precision : 92.30%
- Recall : 95.14%
- F1 Score : 93.70%

---

# 📊 Dashboard Modules

- 🏠 Home
- 📊 EDA Dashboard
- 💰 Revenue Prediction
- 📈 Profit Prediction
- 📋 Model Performance
- ℹ️ About

---

# 📁 Project Structure

```
Marketing_Campaign_Analysis/
│
├── app.py
├── feature_engineering.py
├── regression_model.py
├── classification_model.py
│
├── data/
│   ├── cleaned_marketing_dataset.csv
│   └── feature_engineered_dataset.csv
│
├── models/
│   ├── regression_model.pkl
│   ├── classification_model.pkl
│   ├── regression_encoders.pkl
│   ├── classification_encoders.pkl
│   ├── regression_features.pkl
│   └── classification_features.pkl
│
├── requirements.txt
└── README.md
```

---

# ▶️ How to Run

### 1. Clone the Repository

```bash
git clone <repository-link>
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Dashboard

```bash
streamlit run app.py
```

---

# 📈 Results

- Interactive Dashboard
- Revenue Prediction
- Profit Prediction
- Multiple Data Visualizations
- Machine Learning Performance Comparison

---

# 👨‍💻 Developed By

**Janarthanan M**

BE Biomedical Engineering

Marketing Analytics & Business Intelligence Project

2026