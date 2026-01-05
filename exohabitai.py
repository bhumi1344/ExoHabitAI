# ===============================
# ExoHabitAI - Final ML Pipeline
# Modules 1 to 4
# ===============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    roc_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

# -------------------------------
# MODULE 1: Data Collection
# -------------------------------
FILE_NAME = "nasa_exoplanets.csv"

df = pd.read_csv(FILE_NAME, comment="#", low_memory=False)
print("Dataset loaded:", df.shape)

# -------------------------------
# MODULE 2: Data Cleaning & Feature Engineering
# -------------------------------

# Selected realistic features (NO direct leakage)
features = [
    "pl_rade",
    "pl_bmasse",
    "pl_orbper",
    "pl_orbeccen",
    "st_teff",
    "st_rad",
    "st_mass",
    "st_met",
    "st_spectype"
]

df = df[features + ["pl_eqt", "pl_insol"]]

# Handle missing values
for col in df.select_dtypes(include=np.number):
    df[col] = df[col].fillna(df[col].median())

df["st_spectype"] = df["st_spectype"].fillna("Unknown")

# One-hot encoding
df = pd.get_dummies(df, columns=["st_spectype"], drop_first=True)

# -------------------------------
# Target creation (LESS STRICT)
# -------------------------------
df["habitability"] = 0
df.loc[
    (df["pl_eqt"] < 350) &
    (df["pl_rade"] < 2.5) &
    (df["pl_insol"] < 2),
    "habitability"
] = 1

df.drop(columns=["pl_eqt", "pl_insol"], inplace=True)

print("Class distribution:")
print(df["habitability"].value_counts())

# -------------------------------
# MODULE 3: ML Dataset Preparation
# -------------------------------

X = df.drop("habitability", axis=1)
y = df["habitability"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.4,
    stratify=y,
    random_state=42
)

# -------------------------------
# Evaluation function
# -------------------------------
def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(f"\n{name} Results")
    print("-" * 40)
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall   :", recall_score(y_test, y_pred))
    print("F1 Score :", f1_score(y_test, y_pred))
    print("ROC-AUC  :", roc_auc_score(y_test, y_prob))
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    return y_prob

# -------------------------------
# MODULE 4: Model Training
# -------------------------------

# Logistic Regression (Regularized)
log_model = LogisticRegression(
    C=0.3,
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)
log_model.fit(X_train, y_train)
log_prob = evaluate_model("Logistic Regression", log_model, X_test, y_test)

# Random Forest (Controlled)
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=6,
    min_samples_leaf=20,
    class_weight="balanced",
    random_state=42
)
rf_model.fit(X_train, y_train)
rf_prob = evaluate_model("Random Forest", rf_model, X_test, y_test)

# XGBoost (Best balance)
xgb_model = XGBClassifier(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=20,
    eval_metric="logloss",
    random_state=42
)
xgb_model.fit(X_train, y_train)
xgb_prob = evaluate_model("XGBoost", xgb_model, X_test, y_test)

# -------------------------------
# ROC Curve Comparison
# -------------------------------
plt.figure(figsize=(8, 6))

for probs, label in zip(
    [log_prob, rf_prob, xgb_prob],
    ["Logistic Regression", "Random Forest", "XGBoost"]
):
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.plot(fpr, tpr, label=label)

plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()
