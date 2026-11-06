
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPLIT_PATH = os.path.join(BASE_DIR, "models", "data_splits.pkl")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# --------------------------------------------------
# 2. LOAD PREPROCESSED DATA
# --------------------------------------------------

print("\n========== EXAMGUARD MODEL COMPARISON ==========")

data = joblib.load(SPLIT_PATH)

X_train = data["X_train"]
X_test = data["X_test"]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
print("Input features:", X_train.shape[1])


# --------------------------------------------------
# 3. PREPROCESSING PIPELINE
# --------------------------------------------------

def create_preprocessor():

    numeric_features = X_train.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        exclude=["int64", "float64"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features)
        ]
    )

    return preprocessor


# --------------------------------------------------
# 4. DEFINE FOUR ML ALGORITHMS
# --------------------------------------------------

def create_models(target_name):

    if target_name == "risk_class":

        xgb_model = XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1,
            tree_method="hist",
            random_state=42,
            n_jobs=-1
        )

    else:

        xgb_model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1,
            tree_method="hist",
            random_state=42,
            n_jobs=-1
        )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            min_samples_split=4,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": xgb_model
    }

    return models


# --------------------------------------------------
# 5. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

def train_and_evaluate(target_name, y_train, y_test, priority_label):

    print("\n")
    print("=" * 60)
    print("PREDICTION TASK:", target_name.upper())
    print("=" * 60)

    results = []
    report_text = []

    # Consistent class order for reports and confusion matrices.
    if target_name == "risk_class":
        class_labels = ["Low", "Medium", "High"]
    else:
        class_labels = ["No", "Yes"]

    models = create_models(target_name)

    for model_name, model in models.items():

        print("\nTraining:", model_name)

        target_encoder = None

        # XGBoost requires encoded class labels.
        if model_name == "XGBoost":

            target_encoder = LabelEncoder()

            y_train_fit = target_encoder.fit_transform(y_train)

            sample_weights = compute_sample_weight(
                class_weight="balanced",
                y=y_train_fit
            )

        else:

            y_train_fit = y_train
            sample_weights = None

        pipeline = Pipeline(
            steps=[
                ("preprocessor", create_preprocessor()),
                ("classifier", model)
            ]
        )

        # Train model.
        if model_name == "XGBoost":

            pipeline.fit(
                X_train,
                y_train_fit,
                classifier__sample_weight=sample_weights
            )

        else:

            pipeline.fit(X_train, y_train_fit)

        # Predict test records.
        predictions = pipeline.predict(X_test)

        # Convert XGBoost predictions back to original labels.
        if target_encoder is not None:
            predictions = target_encoder.inverse_transform(
                predictions.astype(int)
            )

        predictions = np.asarray(predictions).astype(str)

        # Evaluation metrics.
        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test,
            predictions,
            labels=class_labels,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            labels=class_labels,
            average="macro",
            zero_division=0
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            labels=class_labels,
            average="macro",
            zero_division=0
        )

        weighted_f1 = f1_score(
            y_test,
            predictions,
            labels=class_labels,
            average="weighted",
            zero_division=0
        )

        # Recall for the important positive class:
        # High risk for risk classification,
        # Yes for action recommendation.
        priority_recall = recall_score(
            (np.asarray(y_test) == priority_label).astype(int),
            (predictions == priority_label).astype(int),
            zero_division=0
        )

        # Store results.
        results.append({
            "Target": target_name,
            "Model": model_name,
            "Accuracy": accuracy,
            "Macro Precision": precision,
            "Macro Recall": recall,
            "Macro F1": macro_f1,
            "Weighted F1": weighted_f1,
            "Priority Class Recall": priority_recall
        })

        # Classification report.
        class_report = classification_report(
            y_test,
            predictions,
            labels=class_labels,
            target_names=class_labels,
            zero_division=0
        )

        # Confusion matrix.
        cm = confusion_matrix(
            y_test,
            predictions,
            labels=class_labels
        )

        cm_df = pd.DataFrame(
            cm,
            index=class_labels,
            columns=class_labels
        )

        cm_path = os.path.join(
            REPORT_DIR,
            f"{target_name}_{model_name.lower().replace(' ', '_')}_confusion_matrix.csv"
        )

        cm_df.to_csv(cm_path)

        # Save trained model and its optional target encoder.
        model_bundle = {
            "pipeline": pipeline,
            "target_encoder": target_encoder,
            "target_name": target_name,
            "model_name": model_name
        }

        model_path = os.path.join(
            MODEL_DIR,
            f"{target_name}_{model_name.lower().replace(' ', '_')}.pkl"
        )

        joblib.dump(model_bundle, model_path)

        # Add detailed report.
        report_text.append(
            f"\nTARGET: {target_name}\n"
            f"MODEL: {model_name}\n"
            f"Accuracy: {accuracy:.4f}\n"
            f"Macro F1: {macro_f1:.4f}\n"
            f"Priority Class Recall ({priority_label}): {priority_recall:.4f}\n\n"
            f"Classification Report:\n{class_report}\n"
            f"Confusion Matrix:\n{cm_df}\n"
            f"\n{'-' * 60}\n"
        )

        print("Accuracy:", round(accuracy, 4))
        print("Macro F1:", round(macro_f1, 4))
        print(
            f"{priority_label} Recall:",
            round(priority_recall, 4)
        )

        print("Model saved:", model_path)

    return results, report_text


# --------------------------------------------------
# 6. RUN BOTH PREDICTION TASKS
# --------------------------------------------------

all_results = []
all_reports = []

# Task 1: Risk classification.
risk_results, risk_reports = train_and_evaluate(
    target_name="risk_class",
    y_train=data["y_risk_train"],
    y_test=data["y_risk_test"],
    priority_label="High"
)

all_results.extend(risk_results)
all_reports.extend(risk_reports)


# Task 2: Action recommendation.
action_results, action_reports = train_and_evaluate(
    target_name="action_required",
    y_train=data["y_action_train"],
    y_test=data["y_action_test"],
    priority_label="Yes"
)

all_results.extend(action_results)
all_reports.extend(action_reports)


# --------------------------------------------------
# 7. SAVE MODEL COMPARISON RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

results_path = os.path.join(
    REPORT_DIR,
    "model_comparison.csv"
)

results_df.to_csv(results_path, index=False)


# --------------------------------------------------
# 8. SAVE CLASSIFICATION REPORTS
# --------------------------------------------------

reports_path = os.path.join(
    REPORT_DIR,
    "classification_reports.txt"
)

with open(reports_path, "w", encoding="utf-8") as file:

    file.write("EXAMGUARD MODEL CLASSIFICATION REPORTS\n")

    for report in all_reports:
        file.write(report)


# --------------------------------------------------
# 9. DISPLAY FINAL COMPARISON
# --------------------------------------------------

print("\n")
print("=" * 75)
print("FINAL MODEL COMPARISON")
print("=" * 75)

print(
    results_df.sort_values(
        by=["Target", "Macro F1"],
        ascending=[True, False]
    ).to_string(index=False)
)

print("\nSaved comparison:", results_path)
print("Saved reports:", reports_path)

print("\n========== MODEL TRAINING COMPLETED ==========")
