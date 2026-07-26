import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os


# PAGE CONFIGURATION


st.set_page_config(
    page_title="Marketing Campaign Performance Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# CUSTOM CSS


st.markdown("""
<style>

.main-title{
font-size:38px;
font-weight:bold;
color:#1565C0;
text-align:center;
}

.sub-title{
font-size:18px;
color:gray;
text-align:center;
}

div[data-testid="metric-container"]{
background:#F7F7F7;
padding:15px;
border-radius:10px;
box-shadow:0px 2px 5px rgba(0,0,0,0.2);
}

</style>
""",unsafe_allow_html=True)


# LOAD DATASET


@st.cache_data
def load_data():

    return pd.read_csv("data/feature_engineered_dataset.csv")


df = load_data()


# LOAD MODELS


reg_model = joblib.load("models/regression_model.pkl")

clf_model = joblib.load("models/classification_model.pkl")


# LOAD ENCODERS


reg_encoders = joblib.load(
    "models/regression_encoders.pkl"
)

clf_encoders = joblib.load(
    "models/classification_encoders.pkl"
)


# LOAD FEATURE LIST


reg_features = joblib.load(
    "models/regression_features.pkl"
)

clf_features = joblib.load(
    "models/classification_features.pkl"
)


# SIDEBAR


st.sidebar.title("📌 Navigation")

page = st.sidebar.radio(

"Select Page",

[
"🏠 Home",
"📊 EDA Dashboard",
"💰 Revenue Prediction",
"📈 Profit Prediction",
"📋 Model Performance",
"ℹ About"
]

)

st.sidebar.markdown("---")

st.sidebar.info("""

Marketing Campaign Performance Analysis

✔ Data Cleaning

✔ Feature Engineering

✔ Machine Learning

✔ Streamlit Dashboard

""")


# HOME PAGE


if page=="🏠 Home":

    st.markdown(
    "<div class='main-title'>Marketing Campaign Performance Analysis</div>",
    unsafe_allow_html=True)

    st.markdown(
    "<div class='sub-title'>Nykaa • Purplle • Tira</div>",
    unsafe_allow_html=True)

    st.write("")

    c1,c2,c3,c4=st.columns(4)

    with c1:

        st.metric(
        "Campaigns",
        len(df)
        )

    with c2:

        st.metric(
        "Brands",
        df["Brand"].nunique()
        )

    with c3:

        st.metric(
        "Revenue",
        f"{df['Revenue'].sum():,.0f}"
        )

    with c4:

        st.metric(
        "Average ROI",
        round(df["ROI"].mean(),2)
        )

    st.write("---")

    left,right=st.columns([2,1])

    with left:

        st.subheader("Dataset Preview")

        st.dataframe(
        df.head(10),
        use_container_width=True
        )

    with right:

        st.subheader("Dataset Shape")

        st.write(df.shape)

        st.subheader("Missing Values")

        st.dataframe(
        df.isnull().sum()
        )

    st.write("---")

    st.subheader("Dataset Information")

    info=pd.DataFrame({

        "Column":df.columns,

        "Datatype":df.dtypes.astype(str)

    })

    st.dataframe(
        info,
        use_container_width=True
    )

    st.success("Dataset Loaded Successfully ✅")

    
# EDA DASHBOARD


elif page == "📊 EDA Dashboard":

    st.title("📊 Exploratory Data Analysis Dashboard")

    
    # Filters
    

    st.sidebar.header("🔍 Dashboard Filters")

    selected_brand = st.sidebar.multiselect(
        "Select Brand",
        options=sorted(df["Brand"].unique()),
        default=sorted(df["Brand"].unique())
    )

    selected_campaign = st.sidebar.multiselect(
        "Campaign Type",
        options=sorted(df["Campaign_Type"].unique()),
        default=sorted(df["Campaign_Type"].unique())
    )

    filtered_df = df[
        (df["Brand"].isin(selected_brand)) &
        (df["Campaign_Type"].isin(selected_campaign))
    ]

    
    # KPI Cards
    

    st.subheader("📈 Overall Statistics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Campaigns",
            len(filtered_df)
        )

    with col2:
        st.metric(
            "Revenue",
            f"{filtered_df['Revenue'].sum():,.0f}"
        )

    with col3:
        st.metric(
            "Average ROI",
            round(filtered_df["ROI"].mean(),2)
        )

    with col4:
        st.metric(
            "Average Engagement",
            round(filtered_df["Engagement_Score"].mean(),2)
        )

    st.write("---")

    
    # Brand Revenue
    

    st.subheader("💰 Brand-wise Revenue")

    brand = (
        filtered_df
        .groupby("Brand")["Revenue"]
        .sum()
        .reset_index()
    )

    fig = px.bar(
        brand,
        x="Brand",
        y="Revenue",
        color="Brand",
        text_auto=True
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

   
    # Campaign Type Distribution
    

    st.subheader("📢 Campaign Distribution")

    campaign = (
        filtered_df["Campaign_Type"]
        .value_counts()
        .reset_index()
    )

    campaign.columns = [
        "Campaign Type",
        "Count"
    ]

    fig = px.pie(
        campaign,
        names="Campaign Type",
        values="Count",
        hole=0.45
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    
    # Customer Segment
    

    st.subheader("👥 Customer Segment")

    segment = (
        filtered_df["Customer_Segment"]
        .value_counts()
        .reset_index()
    )

    segment.columns = [
        "Segment",
        "Count"
    ]

    fig = px.bar(
        segment,
        x="Segment",
        y="Count",
        color="Segment",
        text_auto=True
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    
    # Revenue Distribution
    

    st.subheader("📈 Revenue Distribution")

    fig = px.histogram(
        filtered_df,
        x="Revenue",
        nbins=40
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    
    # ROI Distribution
    

    st.subheader("📊 ROI Distribution")

    fig = px.histogram(
        filtered_df,
        x="ROI",
        nbins=40
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    
    # Average ROI
    

    st.subheader("🏆 Brand-wise Average ROI")

    roi = (
        filtered_df
        .groupby("Brand")["ROI"]
        .mean()
        .reset_index()
    )

    fig = px.bar(
        roi,
        x="Brand",
        y="ROI",
        color="Brand",
        text_auto=".2f"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    
    # Top 10 Campaigns
    

    st.subheader("🚀 Top 10 Campaigns")

    top10 = filtered_df.sort_values(
        by="Revenue",
        ascending=False
    ).head(10)

    st.dataframe(

        top10[
            [
                "Campaign_ID",
                "Brand",
                "Campaign_Type",
                "Revenue",
                "ROI"
            ]
        ],

        use_container_width=True

    )

    
    # Correlation Heatmap
    

    st.subheader("📌 Correlation Matrix")

    numeric_df = filtered_df.select_dtypes(include="number")

    corr = numeric_df.corr()

    fig = px.imshow(

        corr,

        text_auto=".2f",

        aspect="auto",

        color_continuous_scale="Viridis"

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success("EDA Dashboard Loaded Successfully ✅")

   
# REVENUE PREDICTION


elif page == "💰 Revenue Prediction":

    st.title("💰 Revenue Prediction")

    st.write("Enter Marketing Campaign Details")

    
    # User Inputs
    

    campaign_type = st.selectbox(
        "Campaign Type",
        ["Email", "Influencer", "Paid Ads", "SEO", "Social Media"]
    )

    target = st.selectbox(
        "Target Audience",
        [
            "College Students",
            "Premium Shoppers",
            "Tier 2 City Customers",
            "Working Women",
            "Youth"
        ]
    )

    duration = st.number_input(
        "Campaign Duration (Days)",
        min_value=1,
        value=30
    )

    impressions = st.number_input(
        "Impressions",
        min_value=0,
        value=100000
    )

    clicks = st.number_input(
        "Clicks",
        min_value=0,
        value=5000
    )

    leads = st.number_input(
        "Leads",
        min_value=0,
        value=1000
    )

    conversions = st.number_input(
        "Conversions",
        min_value=0,
        value=200
    )

    acquisition_cost = st.number_input(
        "Acquisition Cost",
        min_value=0.0,
        value=50000.0
    )

    language = st.selectbox(
        "Language",
        [
            "Bengali",
            "English",
            "Hindi",
            "Tamil"
        ]
    )

    engagement = st.slider(
        "Engagement Score",
        0.0,
        100.0,
        50.0
    )

    customer = st.selectbox(
        "Customer Segment",
        [
            "College Students",
            "Premium Shoppers",
            "Tier 2 City Customers",
            "Working Women",
            "Youth"
        ]
    )

    brand = st.selectbox(
        "Brand",
        [
            "Nykaa",
            "Purplle",
            "Tira"
        ]
    )

    channels = st.multiselect(
        "Marketing Channels",
        [
            "Email",
            "Facebook",
            "Google",
            "Instagram",
            "WhatsApp",
            "YouTube"
        ]
    )

   
    # Prediction Button
    

    if st.button("Predict Revenue"):

        reg_encoders = joblib.load(
            "models/regression_encoders.pkl"
        )

        reg_features = joblib.load(
            "models/regression_features.pkl"
        )

        campaign_type = reg_encoders["Campaign_Type"].transform(
            [campaign_type]
        )[0]

        target = reg_encoders["Target_Audience"].transform(
            [target]
        )[0]

        language = reg_encoders["Language"].transform(
            [language]
        )[0]

        customer = reg_encoders["Customer_Segment"].transform(
            [customer]
        )[0]

        brand = reg_encoders["Brand"].transform(
            [brand]
        )[0]

        email = 1 if "Email" in channels else 0
        facebook = 1 if "Facebook" in channels else 0
        google = 1 if "Google" in channels else 0
        instagram = 1 if "Instagram" in channels else 0
        whatsapp = 1 if "WhatsApp" in channels else 0
        youtube = 1 if "YouTube" in channels else 0

        input_data = pd.DataFrame([{

            "Campaign_Type": campaign_type,
            "Target_Audience": target,
            "Duration": duration,
            "Impressions": impressions,
            "Clicks": clicks,
            "Leads": leads,
            "Conversions": conversions,
            "Acquisition_Cost": acquisition_cost,
            "Language": language,
            "Engagement_Score": engagement,
            "Customer_Segment": customer,
            "Brand": brand,
            "Channel_Used_E": email,
            "Channel_Used_F": facebook,
            "Channel_Used_G": google,
            "Channel_Used_I": instagram,
            "Channel_Used_W": whatsapp,
            "Channel_Used_Y": youtube

        }])

        # Arrange columns in same order as training

        input_data = input_data[reg_features]

        # Predict Revenue

        revenue = reg_model.predict(input_data)[0]

        st.success("✅ Prediction Completed Successfully")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Predicted Revenue",
                f"₹ {revenue:,.2f}"
            )

        with col2:

            roi = (revenue - acquisition_cost) / acquisition_cost

            st.metric(
                "Estimated ROI",
                f"{roi:.2f}"
            )

        st.write("---")

        if roi > 0:

            st.success("📈 This campaign is expected to be profitable.")

        else:

            st.error("📉 This campaign may result in a loss.")

        st.subheader("Input Summary")

        st.dataframe(input_data, use_container_width=True)

# PROFIT PREDICTION

elif page == "📈 Profit Prediction":

    st.title("📈 Profit / Loss Prediction")

    st.write("Enter Marketing Campaign Details")

    campaign_type = st.selectbox(
        "Campaign Type",
        ["Email", "Influencer", "Paid Ads", "SEO", "Social Media"],
        key="clf_campaign"
    )

    target = st.selectbox(
        "Target Audience",
        [
            "College Students",
            "Premium Shoppers",
            "Tier 2 City Customers",
            "Working Women",
            "Youth"
        ],
        key="clf_target"
    )

    duration = st.number_input(
        "Campaign Duration (Days)",
        min_value=1,
        value=30,
        key="clf_duration"
    )

    impressions = st.number_input(
        "Impressions",
        min_value=0,
        value=100000,
        key="clf_impressions"
    )

    clicks = st.number_input(
        "Clicks",
        min_value=0,
        value=5000,
        key="clf_clicks"
    )

    leads = st.number_input(
        "Leads",
        min_value=0,
        value=1000,
        key="clf_leads"
    )

    conversions = st.number_input(
        "Conversions",
        min_value=0,
        value=200,
        key="clf_conversions"
    )

    acquisition_cost = st.number_input(
        "Acquisition Cost",
        min_value=0.0,
        value=50000.0,
        key="clf_cost"
    )

    language = st.selectbox(
        "Language",
        ["Bengali", "English", "Hindi", "Tamil"],
        key="clf_language"
    )

    engagement = st.slider(
        "Engagement Score",
        0.0,
        100.0,
        50.0,
        key="clf_engagement"
    )

    customer = st.selectbox(
        "Customer Segment",
        [
            "College Students",
            "Premium Shoppers",
            "Tier 2 City Customers",
            "Working Women",
            "Youth"
        ],
        key="clf_customer"
    )

    brand = st.selectbox(
        "Brand",
        ["Nykaa", "Purplle", "Tira"],
        key="clf_brand"
    )

    channels = st.multiselect(
        "Marketing Channels",
        [
            "Email",
            "Facebook",
            "Google",
            "Instagram",
            "WhatsApp",
            "YouTube"
        ],
        key="clf_channel"
    )

    if st.button("Predict Profit / Loss"):

        clf_encoders = joblib.load(
            "models/classification_encoders.pkl"
        )

        clf_features = joblib.load(
            "models/classification_features.pkl"
        )

        campaign_type = clf_encoders["Campaign_Type"].transform([campaign_type])[0]
        target = clf_encoders["Target_Audience"].transform([target])[0]
        language = clf_encoders["Language"].transform([language])[0]
        customer = clf_encoders["Customer_Segment"].transform([customer])[0]
        brand = clf_encoders["Brand"].transform([brand])[0]

        email = 1 if "Email" in channels else 0
        facebook = 1 if "Facebook" in channels else 0
        google = 1 if "Google" in channels else 0
        instagram = 1 if "Instagram" in channels else 0
        whatsapp = 1 if "WhatsApp" in channels else 0
        youtube = 1 if "YouTube" in channels else 0

                # Create Input DataFrame

        input_data = pd.DataFrame([{

            "Campaign_Type": campaign_type,
            "Target_Audience": target,
            "Duration": duration,
            "Impressions": impressions,
            "Clicks": clicks,
            "Leads": leads,
            "Conversions": conversions,
            "Acquisition_Cost": acquisition_cost,
            "Language": language,
            "Engagement_Score": engagement,
            "Customer_Segment": customer,
            "Brand": brand,
            "Channel_Used_E": email,
            "Channel_Used_F": facebook,
            "Channel_Used_G": google,
            "Channel_Used_I": instagram,
            "Channel_Used_W": whatsapp,
            "Channel_Used_Y": youtube
        }])

        # Arrange feature order

        input_data = input_data[clf_features]

        # Prediction

        prediction = clf_model.predict(input_data)[0]

        probability = clf_model.predict_proba(input_data)[0]

        confidence = max(probability) * 100

        st.success("✅ Prediction Completed Successfully")

        st.write("---")

        col1, col2 = st.columns(2)

        with col1:

            if prediction == 1:

                st.success("### ✅ PROFITABLE CAMPAIGN")

            else:

                st.error("### ❌ LOSS MAKING CAMPAIGN")

        with col2:

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

        st.write("---")

        st.subheader("Prediction Probability")

        prob_df = pd.DataFrame({

            "Class": [
                "Loss",
                "Profit"
            ],

            "Probability": [
                probability[0],
                probability[1]
            ]

        })

        fig = px.bar(
            prob_df,
            x="Class",
            y="Probability",
            text_auto=".2f",
            color="Class",
            title="Prediction Probability"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Input Summary")

        st.dataframe(
            input_data,
            use_container_width=True
        )

# MODEL PERFORMANCE

elif page == "📋 Model Performance":

    st.title("📋 Machine Learning Model Performance")

    st.subheader("Regression Model Performance")

    regression_metrics = pd.DataFrame({
        "Metric": ["MAE", "MSE", "RMSE", "R² Score"],
        "Value": [
            165632.69,
            64406539286.02,
            253784.43,
            0.7158
        ]
    })

    st.dataframe(regression_metrics, use_container_width=True)

    fig = px.bar(
        regression_metrics,
        x="Metric",
        y="Value",
        text_auto=True,
        title="Regression Metrics"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.success("🏆 Best Regression Model: Random Forest Regressor")

    st.write("---")

    st.subheader("Classification Model Performance")

    classification_metrics = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],
        "Value": [
            0.9011,
            0.9230,
            0.9514,
            0.9370
        ]
    })

    st.dataframe(classification_metrics, use_container_width=True)

    fig = px.bar(
        classification_metrics,
        x="Metric",
        y="Value",
        text_auto=".4f",
        title="Classification Metrics"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.success("🏆 Best Classification Model: Random Forest Classifier")

    st.write("---")

    st.subheader("Project Workflow")

    st.markdown("""
✅ Data Collection

✅ Data Cleaning

✅ Feature Engineering

✅ Exploratory Data Analysis (EDA)

✅ Regression Model

✅ Classification Model

✅ Model Evaluation

✅ Interactive Streamlit Dashboard
""")

# ABOUT PAGE

# ABOUT PAGE

elif page == "ℹ About":

    st.title("ℹ️ About This Project")

    st.markdown("""
# 📊 Marketing Campaign Performance Analysis & Prediction

This project is developed to analyze the performance of marketing campaigns
using Data Analytics and Machine Learning techniques.

The application helps businesses evaluate campaign performance,
predict future revenue, and identify whether a campaign is likely
to generate profit or loss.

---

## 🎯 Objectives

- Analyze marketing campaign data
- Perform feature engineering
- Visualize campaign performance
- Predict campaign revenue
- Predict campaign profitability
- Compare Machine Learning models
- Build an interactive Streamlit dashboard

---

## 📂 Dataset Features

- Campaign Type
- Target Audience
- Duration
- Impressions
- Clicks
- Leads
- Conversions
- Acquisition Cost
- Language
- Engagement Score
- Customer Segment
- Brand
- Marketing Channels

---

## 🤖 Machine Learning Models

### Revenue Prediction
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

**Best Model:** Random Forest Regressor

**R² Score:** 0.7191

---

### Profit Prediction
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

**Best Model:** Random Forest Classifier

**Accuracy:** 90.11%

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Plotly
- Streamlit
- Joblib

---

## 📊 Dashboard Modules

- 🏠 Home
- 📊 EDA Dashboard
- 💰 Revenue Prediction
- 📈 Profit Prediction
- 📋 Model Performance
- ℹ️ About

---

## 👨‍💻 Developed By

**BE Biomedical Engineering Student**

Marketing Campaign Performance Analysis using Machine Learning

Academic Mini Project

Year: 2026
""")

    st.success("✅ Project Completed Successfully")

    st.info("Thank you for using the Marketing Campaign Performance Analysis Dashboard.")

    st.divider()

    st.caption("Version 1.0 | Streamlit Dashboard | Machine Learning Project")