import pandas as pd
import numpy as np
import os

# =====================================================
# PATHS
# =====================================================
INPUT_PATH = r"C:\Users\reddy\OneDrive\Desktop\customer_churn_prediction\code\Churn_prediction\media\WA_Fn-UseC_-Telco-Customer-Churn.csv"

OUTPUT_PATH = r"C:\Users\reddy\OneDrive\Desktop\customer_churn_prediction\code\Churn_prediction\media\WA_Fn-UseC_-Telco-Customer-Churn_preprocessed.csv"

# =====================================================
# LOAD DATA
# =====================================================
df = pd.read_csv(INPUT_PATH)

print("Initial shape:", df.shape)

# =====================================================
# DROP ID (NO PREDICTIVE POWER)
# =====================================================
if 'customerID' in df.columns:
    df.drop(columns=['customerID'], inplace=True)

# =====================================================
# FIX TOTAL CHARGES (CRITICAL)
# =====================================================
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Fill missing TotalCharges with median grouped by tenure
df['TotalCharges'] = df.groupby('tenure')['TotalCharges'].transform(
    lambda x: x.fillna(x.median())
)

# If still missing (rare), fill global median
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# =====================================================
# TARGET ENCODING (SAFE)
# =====================================================
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# =====================================================
# FEATURE ENGINEERING (HIGH IMPACT)
# =====================================================

# Average monthly spend over lifetime
df['AvgCharges'] = df['TotalCharges'] / (df['tenure'] + 1)

# Contract risk indicator
df['IsMonthToMonth'] = df['Contract'].apply(
    lambda x: 1 if x == 'Month-to-month' else 0
)

# Payment risk indicator
df['IsElectronicCheck'] = df['PaymentMethod'].apply(
    lambda x: 1 if x == 'Electronic check' else 0
)

# Service count (how many add-ons user has)
service_cols = [
    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
    'TechSupport', 'StreamingTV', 'StreamingMovies'
]

df['ServiceCount'] = df[service_cols].apply(
    lambda row: sum(row == 'Yes'), axis=1
)

# Internet dependency
df['HasInternet'] = df['InternetService'].apply(
    lambda x: 0 if x == 'No' else 1
)

# =====================================================
# CLEAN CATEGORICAL TEXT (NORMALIZATION)
# =====================================================
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].str.strip().str.lower()

# =====================================================
# FINAL CHECK
# =====================================================
print("Final shape:", df.shape)
print("Missing values:\n", df.isnull().sum())

# =====================================================
# SAVE PREPROCESSED DATASET
# =====================================================
df.to_csv(OUTPUT_PATH, index=False)

print("\n✅ Preprocessed dataset saved successfully!")
print("📁 Location:", OUTPUT_PATH)
