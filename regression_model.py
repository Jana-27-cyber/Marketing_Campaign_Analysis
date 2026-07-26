import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# LOAD DATASET

df = pd.read_csv("data/feature_engineered_dataset.csv")

print("=" * 60)
print("DATASET LOADED")
print("=" * 60)
print("Dataset Shape :", df.shape)

# DROP UNNECESSARY COLUMNS

drop_columns = [
    "Campaign_ID",
    "Date",
    "ROI_Per"
]

for col in drop_columns:
    if col in df.columns:
        df.drop(columns=col, inplace=True)

# Remove original channel column
if "Channel_Used" in df.columns:
    df.drop(columns=["Channel_Used"], inplace=True)

print("\nUnnecessary Columns Removed")

# LABEL ENCODING

label_columns = [
    "Campaign_Type",
    "Target_Audience",
    "Language",
    "Customer_Segment",
    "Brand"
]

encoders = {}

for col in label_columns:

    encoder = LabelEncoder()

    df[col] = encoder.fit_transform(df[col])

    encoders[col] = encoder

print("\nCategorical Encoding Completed")

# FEATURES & TARGET

X = df.drop(columns=[
    "Revenue",
    "ROI",
    "Profit_Flag"
])

y = df["Revenue"]

print("\nFeatures Shape :", X.shape)
print("Target Shape :", y.shape)

print("\nFeature Names")

for feature in X.columns:
    print(feature)

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples :", len(X_test))

print("\nTraining Started...")

# LINEAR REGRESSION

print("\n" + "=" * 60)
print("LINEAR REGRESSION")
print("=" * 60)

lr = LinearRegression()

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

lr_mae = mean_absolute_error(y_test, lr_pred)
lr_mse = mean_squared_error(y_test, lr_pred)
lr_rmse = lr_mse ** 0.5
lr_r2 = r2_score(y_test, lr_pred)

print("MAE :", lr_mae)
print("MSE :", lr_mse)
print("RMSE :", lr_rmse)
print("R2 Score :", lr_r2)

# DECISION TREE REGRESSOR

print("\n" + "=" * 60)
print("DECISION TREE REGRESSOR")
print("=" * 60)

dt = DecisionTreeRegressor(
    random_state=42
)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

dt_mae = mean_absolute_error(y_test, dt_pred)
dt_mse = mean_squared_error(y_test, dt_pred)
dt_rmse = dt_mse ** 0.5
dt_r2 = r2_score(y_test, dt_pred)

print("MAE :", dt_mae)
print("MSE :", dt_mse)
print("RMSE :", dt_rmse)
print("R2 Score :", dt_r2)


# RANDOM FOREST REGRESSOR

print("\n" + "=" * 60)
print("RANDOM FOREST REGRESSOR")
print("=" * 60)

rf = rf = RandomForestRegressor(
    n_estimators=20,
    max_depth=8,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
rf_rmse = rf_mse ** 0.5
rf_r2 = r2_score(y_test, rf_pred)

print("MAE :", rf_mae)
print("MSE :", rf_mse)
print("RMSE :", rf_rmse)
print("R2 Score :", rf_r2)

# MODEL COMPARISON

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

comparison = pd.DataFrame({

    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],

    "MAE": [
        lr_mae,
        dt_mae,
        rf_mae
    ],

    "RMSE": [
        lr_rmse,
        dt_rmse,
        rf_rmse
    ],

    "R2 Score": [
        lr_r2,
        dt_r2,
        rf_r2
    ]

})

print(comparison)

# SAVE MODEL

os.makedirs("models", exist_ok=True)

joblib.dump(
    rf,
    "models/regression_model.pkl"
)

joblib.dump(
    encoders,
    "models/regression_encoders.pkl"
)

joblib.dump(
    list(X.columns),
    "models/regression_features.pkl"
)

print("\nRegression Model Saved Successfully")

# FEATURE IMPORTANCE

importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": rf.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features")

print(importance.head(10))

# FINAL SUMMARY

print("\n" + "=" * 60)
print("REGRESSION MODEL SUMMARY")
print("=" * 60)

print(f"""
Best Model          : Random Forest Regressor

Training Samples    : {len(X_train)}

Testing Samples     : {len(X_test)}

MAE                 : {rf_mae:.2f}

MSE                 : {rf_mse:.2f}

RMSE                : {rf_rmse:.2f}

R2 Score            : {rf_r2:.4f}

Features Used       : {len(X.columns)}

Model Saved         : models/regression_model.pkl

Encoders Saved      : models/regression_encoders.pkl

Feature List Saved  : models/regression_features.pkl
""")

print("=" * 60)
print("REGRESSION COMPLETED SUCCESSFULLY")
print("=" * 60)