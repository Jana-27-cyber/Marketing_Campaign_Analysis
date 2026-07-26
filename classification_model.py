import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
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
    "ROI",
    "ROI_Per",
    "Revenue"
]

for col in drop_columns:
    if col in df.columns:
        df.drop(columns=col, inplace=True)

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

X = df.drop(columns=["Profit_Flag"])

y = df["Profit_Flag"]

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

    random_state=42,

    stratify=y

)

print("\nTraining Samples :", len(X_train))
print("Testing Samples :", len(X_test))

print("\nTraining Started...")

# LOGISTIC REGRESSION

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION")
print("=" * 60)

lr = LogisticRegression(

    max_iter=3000,

    random_state=42

)

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

lr_accuracy = accuracy_score(y_test, lr_pred)
lr_precision = precision_score(y_test, lr_pred)
lr_recall = recall_score(y_test, lr_pred)
lr_f1 = f1_score(y_test, lr_pred)

print("Accuracy :", lr_accuracy)
print("Precision :", lr_precision)
print("Recall :", lr_recall)
print("F1 Score :", lr_f1)

# DECISION TREE CLASSIFIER

print("\n" + "=" * 60)
print("DECISION TREE CLASSIFIER")
print("=" * 60)

dt = DecisionTreeClassifier(
    random_state=42
)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_pred)
dt_precision = precision_score(y_test, dt_pred)
dt_recall = recall_score(y_test, dt_pred)
dt_f1 = f1_score(y_test, dt_pred)

print("Accuracy :", dt_accuracy)
print("Precision :", dt_precision)
print("Recall :", dt_recall)
print("F1 Score :", dt_f1)


# RANDOM FOREST CLASSIFIER

print("\n" + "=" * 60)
print("RANDOM FOREST CLASSIFIER")
print("=" * 60)

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred)
rf_recall = recall_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)

print("Accuracy :", rf_accuracy)
print("Precision :", rf_precision)
print("Recall :", rf_recall)
print("F1 Score :", rf_f1)

# CONFUSION MATRIX


print("\nConfusion Matrix")
print(confusion_matrix(y_test, rf_pred))

print("\nClassification Report")
print(classification_report(y_test, rf_pred))

 
# MODEL COMPARISON


comparison = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],

    "Accuracy": [
        lr_accuracy,
        dt_accuracy,
        rf_accuracy
    ],

    "Precision": [
        lr_precision,
        dt_precision,
        rf_precision
    ],

    "Recall": [
        lr_recall,
        dt_recall,
        rf_recall
    ],

    "F1 Score": [
        lr_f1,
        dt_f1,
        rf_f1
    ]

})

print("\n")
print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(comparison)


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

# SAVE MODEL

os.makedirs("models", exist_ok=True)

joblib.dump(
    rf,
    "models/classification_model.pkl"
)

joblib.dump(
    encoders,
    "models/classification_encoders.pkl"
)

joblib.dump(
    list(X.columns),
    "models/classification_features.pkl"
)

print("\nClassification Model Saved Successfully")

# FINAL SUMMARY

print("\n" + "=" * 60)
print("CLASSIFICATION MODEL SUMMARY")
print("=" * 60)

print(f"""
Best Model          : Random Forest Classifier

Training Samples    : {len(X_train)}

Testing Samples     : {len(X_test)}

Accuracy            : {rf_accuracy:.4f}

Precision           : {rf_precision:.4f}

Recall              : {rf_recall:.4f}

F1 Score            : {rf_f1:.4f}

Features Used       : {len(X.columns)}

Model Saved         : models/classification_model.pkl

Encoders Saved      : models/classification_encoders.pkl

Feature List Saved  : models/classification_features.pkl
""")

print("=" * 60)
print("CLASSIFICATION COMPLETED SUCCESSFULLY")
print("=" * 60)