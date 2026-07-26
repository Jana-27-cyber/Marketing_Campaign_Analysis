import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

# LOAD CLEANED DATASET

df = pd.read_csv("data/cleaned_marketing_dataset.csv")

print("===== Dataset Loaded =====")
print(df.shape)

# PROFIT FLAG

df["Profit_Flag"] = df["ROI"].apply(lambda x: 1 if x > 0 else 0)

print("\n===== Profit Flag Created =====")
print(df["Profit_Flag"].value_counts())

# ROI VALIDATION

print("\n===== ROI Validation =====")

print("Minimum ROI :", df["ROI"].min())
print("Maximum ROI :", df["ROI"].max())

df = df[(df["ROI"] >= -100) & (df["ROI"] <= 100)]

print("Dataset Shape After ROI Validation:")
print(df.shape)

# ROI PERCENTAGE

df["ROI_Per"] = df["ROI"] * 100

print("\n===== ROI Percentage =====")
print(df[["ROI", "ROI_Per"]].head())

# CHANNEL USED SAMPLE

print("\n===== Channel Used Sample =====")
print(df["Channel_Used"].head(20))

# MULTI LABEL ENCODING

df["Channel_Used"] = df["Channel_Used"].str.split(", ")

mlb = MultiLabelBinarizer()

encoded_df = pd.DataFrame(
    mlb.fit_transform(df["Channel_Used"]),
    columns=mlb.classes_,
    index=df.index
)

# Rename into Short Forms

rename_dict = {
    "Email": "Channel_Used_E",
    "Facebook": "Channel_Used_F",
    "Google": "Channel_Used_G",
    "Instagram": "Channel_Used_I",
    "WhatsApp": "Channel_Used_W",
    "YouTube": "Channel_Used_Y"
}

encoded_df.rename(columns=rename_dict, inplace=True)

# Merge

df = pd.concat([df, encoded_df], axis=1)

print("\n===== One Hot Encoding =====")
print(encoded_df.head())

# FINAL DATASET

print("\n===== Final Dataset Shape =====")
print(df.shape)

print("\n===== Final Columns =====")
print(df.columns)

# SAVE DATASET

df.to_csv(
    "data/feature_engineered_dataset.csv",
    index=False
)

print("\n✅ Feature Engineering Completed Successfully!")
print("Dataset saved as : data/feature_engineered_dataset.csv")