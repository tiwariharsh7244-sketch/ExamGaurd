
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    LabelEncoder
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPLIT_PATH = os.path.join(BASE_DIR, "models", "data_splits.pkl")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)


# --------------------------------------------------
# 2. LOAD TRAINING DATA ONLY
# --------------------------------------------------

print("\n========== EXAMGUARD CROSS VALIDATION ==========")

data = joblib.load(SPLIT_PATH)

X_train = data["X_train"]

y_targets = {
    "risk_class": data["y_risk_train"],
    "action_required": data["y_action_train"]
}

print("\nTraining records:", len(X_train))
print("Input features:", X_train.shape[1])

# Five-fold stratified cross-validation.
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 3. PREPROCESSING FUNCTION
# --------------------------------------------------

def create_preprocessor():

    numeric_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        exclude=["number"]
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

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features)
        ]
    )


# --------------------------------------------------
# 4. DEFINE MODELS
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

    return {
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


# --------------------------------------------------
# 5. CROSS-VALIDATION FUNCTION
# --------------------------------------------------

def evaluate_target(target_name, y_train, priority_label):

    print("\n")
    print("=" * 65)
    print("CROSS VALIDATION:", target_name.upper())
    print("=" * 65)

    if target_name == "risk_class":
        class_labels = ["Low", "Medium", "High"]
    else:
        class_labels = ["No", "Yes"]

    models = create_models(target_name)

    results = []

    for model_name, model in models.items():

        print("\nModel:", model_name)

        fold_accuracy = []
        fold_macro_f1 = []
        fold_priority_recall = []

        for fold_number, (train_idx, val_idx) in enumerate(
            cv.split(X_train, y_train), start=1
        ):

            X_fold_train = X_train.iloc[train_idx]
            X_fold_val = X_train.iloc[val_idx]

            y_fold_train = y_train.iloc[train_idx]
            y_fold_val = y_train.iloc[val_idx]

            target_encoder = None

            if model_name == "XGBoost":

                target_encoder = LabelEncoder()

                y_fit = target_encoder.fit_transform(
                    y_fold_train
                )

                sample_weights = compute_sample_weight(
                    class_weight="balanced",
                    y=y_fit
                )

            else:

                y_fit = y_fold_train
                sample_weights = None

            pipeline = Pipeline(
                steps=[
                    ("preprocessor", create_preprocessor()),
                    ("classifier", model)
                ]
            )

            if model_name == "XGBoost":

                pipeline.fit(
                    X_fold_train,
                    y_fit,
                    classifier__sample_weight=sample_weights
                )

            else:

                pipeline.fit(
                    X_fold_train,
                    y_fit
                )

            predictions = pipeline.predict(X_fold_val)

            if target_encoder is not None:

                predictions = target_encoder.inverse_transform(
                    predictions.astype(int)
                )

            predictions = np.asarray(predictions).astype(str)

            accuracy = accuracy_score(
                y_fold_val,
                predictions
            )

            macro_f1 = f1_score(
                y_fold_val,
                predictions,
                labels=class_labels,
                average="macro",
                zero_division=0
            )

            priority_recall = recall_score(
                (np.asarray(y_fold_val) == priority_label).astype(int),
                (predictions == priority_label).astype(int),
                zero_division=0
            )

            fold_accuracy.append(accuracy)
            fold_macro_f1.append(macro_f1)
            fold_priority_recall.append(priority_recall)

            print(
                f"Fold {fold_number}: "
                f"Accuracy={accuracy:.4f}, "
                f"Macro F1={macro_f1:.4f}, "
                f"{priority_label} Recall={priority_recall:.4f}"
            )

        results.append({
            "Target": target_name,
            "Model": model_name,

            "Mean Accuracy": np.mean(fold_accuracy),
            "Std Accuracy": np.std(fold_accuracy),

            "Mean Macro F1": np.mean(fold_macro_f1),
            "Std Macro F1": np.std(fold_macro_f1),

            "Mean Priority Recall": np.mean(fold_priority_recall),
            "Std Priority Recall": np.std(fold_priority_recall)
        })

        print(
            "\nMean Macro F1:",
            round(np.mean(fold_macro_f1), 4)
        )

    return results


# --------------------------------------------------
# 6. RUN BOTH PREDICTION TASKS
# --------------------------------------------------

all_results = []

for target_name, y_train in y_targets.items():

    if target_name == "risk_class":
        priority_label = "High"
    else:
        priority_label = "Yes"

    target_results = evaluate_target(
        target_name,
        y_train,
        priority_label
    )

    all_results.extend(target_results)


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

results_path = os.path.join(
    REPORT_DIR,
    "cross_validation_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# --------------------------------------------------
# 8. DISPLAY FINAL RESULTS
# --------------------------------------------------

print("\n")
print("=" * 80)
print("FINAL CROSS-VALIDATION RESULTS")
print("=" * 80)

print(
    results_df.sort_values(
        by=["Target", "Mean Macro F1"],
        ascending=[True, False]
    ).to_string(index=False)
)

print("\nResults saved at:")
print(results_path)

print("\n========== CROSS VALIDATION COMPLETED ==========")
