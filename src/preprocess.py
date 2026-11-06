
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "exam_dataset.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\n========== EXAMGUARD PREPROCESSING ==========")

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully.")
print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. SEPARATE INPUT FEATURES AND TARGETS
# --------------------------------------------------

# Remove all target columns from input features.
X = df.drop(
    columns=["risk_score", "risk_class", "action_required"]
)

# First prediction target: Low / Medium / High
y_risk = df["risk_class"]

# Second prediction target: Yes / No
y_action = df["action_required"]


print("\nInput features:", X.shape[1])
print("Risk classification target:", y_risk.name)
print("Action recommendation target:", y_action.name)


# --------------------------------------------------
# 4. TRAIN-TEST SPLIT
# --------------------------------------------------

# Use the same record split for both prediction tasks.
X_train, X_test, y_risk_train, y_risk_test = train_test_split(
    X,
    y_risk,
    test_size=0.20,
    random_state=42,
    stratify=y_risk
)

# Keep the action target aligned with the same records.
y_action_train = y_action.loc[y_risk_train.index]
y_action_test = y_action.loc[y_risk_test.index]


# --------------------------------------------------
# 5. CHECK SPLIT SIZES
# --------------------------------------------------

print("\n========== DATA SPLIT SUMMARY ==========")

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print("\nRisk class distribution in training data:")
print(y_risk_train.value_counts())

print("\nRisk class distribution in testing data:")
print(y_risk_test.value_counts())

print("\nAction required distribution in training data:")
print(y_action_train.value_counts())

print("\nAction required distribution in testing data:")
print(y_action_test.value_counts())


# --------------------------------------------------
# 6. SAVE PREPROCESSED DATA SPLITS
# --------------------------------------------------

data_splits = {
    "X_train": X_train,
    "X_test": X_test,

    "y_risk_train": y_risk_train,
    "y_risk_test": y_risk_test,

    "y_action_train": y_action_train,
    "y_action_test": y_action_test,

    "feature_names": list(X.columns)
}

output_path = os.path.join(MODEL_DIR, "data_splits.pkl")

joblib.dump(data_splits, output_path)


# --------------------------------------------------
# 7. FINAL SUMMARY
# --------------------------------------------------

print("\n========== PREPROCESSING COMPLETED ==========")

print("Total input features:", X.shape[1])
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nBoth prediction targets are prepared:")
print("1. Risk Class: Low / Medium / High")
print("2. Action Required: Yes / No")

print("\nSaved file:", output_path)

print("\n=============================================")
