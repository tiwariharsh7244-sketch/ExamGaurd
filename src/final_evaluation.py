
import os
import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)

SPLIT_PATH = os.path.join(
    MODEL_DIR,
    "data_splits.pkl"
)

# Selected models
SELECTED_MODELS = {
    "risk_class": "risk_class_logistic_regression.pkl",
    "action_required": "action_required_logistic_regression.pkl"
}

CLASS_LABELS = {
    "risk_class": ["Low", "Medium", "High"],
    "action_required": ["No", "Yes"]
}

# ==================================================
# 2. LOAD DATA SPLITS
# ==================================================

print("\n========== EXAMGUARD FINAL EVALUATION ==========")

if not os.path.exists(SPLIT_PATH):
    raise FileNotFoundError(
        "Data split file not found: " + SPLIT_PATH
    )

print("\nLoading data splits...")

splits = joblib.load(SPLIT_PATH)

X_test = splits["X_test"]

y_test_targets = {
    "risk_class": splits["y_risk_test"],
    "action_required": splits["y_action_test"]
}

print("Data splits loaded successfully.")
print("Testing records:", len(X_test))
print("Input features:", X_test.shape[1])

# ==================================================
# 3. EVALUATE SELECTED MODELS
# ==================================================

summary_results = []
report_lines = []

report_lines.append(
    "EXAMGUARD FINAL MODEL EVALUATION"
)

report_lines.append("=" * 60)

for target_name, model_file in SELECTED_MODELS.items():

    print("\n" + "=" * 55)
    print("TARGET:", target_name)
    print("MODEL: Logistic Regression")
    print("=" * 55)

    model_path = os.path.join(
        MODEL_DIR,
        model_file
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Model file not found: " + model_path
        )

    # Load trained model bundle
    model_bundle = joblib.load(model_path)

    pipeline = model_bundle["pipeline"]
    target_encoder = model_bundle["target_encoder"]

    # Actual values
    y_true = np.asarray(
        y_test_targets[target_name]
    ).astype(str)

    # Generate predictions
    predictions = pipeline.predict(X_test)

    # Decode XGBoost-style encoded predictions
    # if an encoder is present.
    if target_encoder is not None:
        predictions = target_encoder.inverse_transform(
            predictions.astype(int)
        )

    predictions = np.asarray(
        predictions
    ).astype(str)

    labels = CLASS_LABELS[target_name]

    # ==================================================
    # 4. CALCULATE METRICS
    # ==================================================

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    macro_precision = precision_score(
        y_true,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        predictions,
        labels=labels,
        average="weighted",
        zero_division=0
    )

    # Priority class
    if target_name == "risk_class":
        priority_class = "High"
    else:
        priority_class = "Yes"

    priority_recall = recall_score(
        y_true,
        predictions,
        labels=[priority_class],
        average="macro",
        zero_division=0
    )

    # ==================================================
    # 5. CLASSIFICATION REPORT
    # ==================================================

    class_report = classification_report(
        y_true,
        predictions,
        labels=labels,
        target_names=labels,
        zero_division=0
    )

    # ==================================================
    # 6. CONFUSION MATRIX
    # ==================================================

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=labels
    )

    cm_df = pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    )

    cm_path = os.path.join(
        REPORT_DIR,
        f"final_{target_name}_confusion_matrix.csv"
    )

    cm_df.to_csv(cm_path)

    # ==================================================
    # 7. SAVE METRICS
    # ==================================================

    summary_results.append({
        "Target": target_name,
        "Model": "Logistic Regression",
        "Accuracy": accuracy,
        "Macro Precision": macro_precision,
        "Macro Recall": macro_recall,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1,
        "Priority Class": priority_class,
        "Priority Recall": priority_recall
    })

    # ==================================================
    # 8. DISPLAY RESULTS
    # ==================================================

    print("\nAccuracy:", round(accuracy, 4))
    print("Macro Precision:", round(macro_precision, 4))
    print("Macro Recall:", round(macro_recall, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Weighted F1:", round(weighted_f1, 4))
    print(
        f"Priority Recall ({priority_class}):",
        round(priority_recall, 4)
    )

    print("\nClassification Report:")
    print(class_report)

    print("\nConfusion Matrix:")
    print(cm_df)

    # Add report details
    report_lines.extend([
        "",
        "=" * 60,
        "TARGET: " + target_name,
        "MODEL: Logistic Regression",
        "Accuracy: " + str(round(accuracy, 4)),
        "Macro Precision: " + str(round(macro_precision, 4)),
        "Macro Recall: " + str(round(macro_recall, 4)),
        "Macro F1: " + str(round(macro_f1, 4)),
        "Weighted F1: " + str(round(weighted_f1, 4)),
        "Priority Class: " + priority_class,
        "Priority Recall: " + str(round(priority_recall, 4)),
        "",
        "Classification Report:",
        class_report,
        "",
        "Confusion Matrix:",
        cm_df.to_string()
    ])

# ==================================================
# 9. SAVE FINAL METRICS CSV
# ==================================================

summary_df = pd.DataFrame(summary_results)

summary_path = os.path.join(
    REPORT_DIR,
    "final_model_evaluation.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

# ==================================================
# 10. EVALUATION LIMITATIONS
# ==================================================

report_lines.extend([
    "",
    "=" * 60,
    "IMPORTANT EVALUATION LIMITATIONS",
    "=" * 60,
    "",
    "1. The dataset used in this project is synthetic.",
    "",
    "2. Target labels are generated using illustrative security rules.",
    "",
    "3. These metrics measure how well models reproduce synthetic labels.",
    "",
    "4. They do not establish real-world examination paper leakage accuracy.",
    "",
    "5. The test set was previously used during model comparison and selection.",
    "Therefore, these are preliminary holdout results, not an untouched",
    "independent final evaluation.",
    "",
    "6. Action recommendations are advisory only.",
    "Final decisions must be made by authorized examination security personnel."
])

# ==================================================
# 11. SAVE TEXT REPORT
# ==================================================

report_path = os.path.join(
    REPORT_DIR,
    "final_evaluation_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "\n".join(report_lines)
    )

# ==================================================
# 12. COMPLETION
# ==================================================

print("\n" + "=" * 55)
print("FINAL EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 55)

print("\nGenerated files:")

print("1. reports/final_model_evaluation.csv")
print("2. reports/final_evaluation_report.txt")
print("3. reports/final_risk_class_confusion_matrix.csv")
print("4. reports/final_action_required_confusion_matrix.csv")

print("\nEvaluation summary:")
print(summary_df.to_string(index=False))

print("\nNOTE:")
print(
    "These are preliminary results from the previously examined "
    "test set."
)

print(
    "They do not represent verified real-world paper leak prediction accuracy."
)
