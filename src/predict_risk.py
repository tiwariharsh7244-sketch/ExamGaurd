
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"


# ============================================================
# 2. ALL 29 INPUT FEATURES
# ============================================================

FEATURE_COLUMNS = [
    "exam_type",
    "exam_mode",
    "total_candidates",

    "total_login_attempts",
    "failed_login_attempts",
    "unauthorized_login_attempts",
    "cctv_monitoring_available",
    "login_outside_permitted_hours",
    "unusual_database_queries",
    "unauthorized_question_paper_downloads",
    "previous_security_incidents",
    "server_working_properly",
    "unauthorized_admin_access_attempts",
    "question_paper_encryption_enabled",
    "security_alerts_generated",

    "number_of_printing_locations",
    "printing_press_authorized",
    "total_papers_printed",
    "cctv_monitoring_storage",
    "transportation_authorized",
    "paper_opening_on_time",
    "total_packets_received",
    "missing_packets",
    "seal_tampering_status",
    "cctv_monitoring_exam_hall",
    "number_of_invigilators",
    "chain_of_custody_maintained",
    "total_papers_dispatched",
    "total_papers_received"
]


# ============================================================
# 3. NUMERIC AND CATEGORICAL FEATURES
#    These must match the saved model pipelines.
# ============================================================

NUMERIC_FEATURES = [
    "total_candidates",
    "total_login_attempts",
    "failed_login_attempts",
    "unauthorized_login_attempts",
    "login_outside_permitted_hours",
    "unusual_database_queries",
    "unauthorized_question_paper_downloads",
    "previous_security_incidents",
    "unauthorized_admin_access_attempts",
    "security_alerts_generated",
    "number_of_printing_locations",
    "total_papers_printed",
    "total_packets_received",
    "missing_packets",
    "number_of_invigilators",
    "total_papers_dispatched",
    "total_papers_received"
]

CATEGORICAL_FEATURES = [
    "exam_type",
    "exam_mode",
    "cctv_monitoring_available",
    "server_working_properly",
    "question_paper_encryption_enabled",
    "printing_press_authorized",
    "cctv_monitoring_storage",
    "transportation_authorized",
    "paper_opening_on_time",
    "seal_tampering_status",
    "cctv_monitoring_exam_hall",
    "chain_of_custody_maintained"
]

YES_NO_FEATURES = [
    "cctv_monitoring_available",
    "server_working_properly",
    "question_paper_encryption_enabled",
    "printing_press_authorized",
    "cctv_monitoring_storage",
    "transportation_authorized",
    "paper_opening_on_time",
    "seal_tampering_status",
    "cctv_monitoring_exam_hall",
    "chain_of_custody_maintained"
]


# ============================================================
# 4. MODE-SPECIFIC FEATURES
# ============================================================

CBT_FEATURES = [
    "total_login_attempts",
    "failed_login_attempts",
    "unauthorized_login_attempts",
    "cctv_monitoring_available",
    "login_outside_permitted_hours",
    "unusual_database_queries",
    "unauthorized_question_paper_downloads",
    "previous_security_incidents",
    "server_working_properly",
    "unauthorized_admin_access_attempts",
    "question_paper_encryption_enabled",
    "security_alerts_generated"
]

OFFLINE_FEATURES = [
    "number_of_printing_locations",
    "printing_press_authorized",
    "total_papers_printed",
    "cctv_monitoring_storage",
    "transportation_authorized",
    "paper_opening_on_time",
    "total_packets_received",
    "missing_packets",
    "seal_tampering_status",
    "cctv_monitoring_exam_hall",
    "number_of_invigilators",
    "chain_of_custody_maintained",
    "total_papers_dispatched",
    "total_papers_received"
]

EXAM_TYPES = [
    "Private-Sector Recruitment Examination",
    "Entrance Examination",
    "Government Recruitment Examination",
    "University Examination",
    "School Board Examination"
]


# ============================================================
# 5. LOAD TRAINED MODELS
# ============================================================

def load_models():

    risk_path = MODEL_DIR / "risk_class_logistic_regression.pkl"
    action_path = MODEL_DIR / "action_required_logistic_regression.pkl"

    if not risk_path.exists():
        raise FileNotFoundError(f"Risk model not found: {risk_path}")

    if not action_path.exists():
        raise FileNotFoundError(f"Action model not found: {action_path}")

    risk_bundle = joblib.load(risk_path)
    action_bundle = joblib.load(action_path)

    print("Both trained models loaded successfully.")

    return risk_bundle, action_bundle


# ============================================================
# 6. VALIDATE AND PREPARE INPUT
# ============================================================

def prepare_input(input_data):

    if not isinstance(input_data, dict):
        raise TypeError("Input must be a Python dictionary.")

    required_common = [
        "exam_type",
        "exam_mode",
        "total_candidates"
    ]

    for feature in required_common:
        if feature not in input_data:
            raise ValueError(f"Missing required feature: {feature}")

    exam_mode = input_data["exam_mode"]

    if exam_mode not in ["CBT", "Offline"]:
        raise ValueError("exam_mode must be CBT or Offline.")

    if input_data["exam_type"] not in EXAM_TYPES:
        raise ValueError("Invalid examination category.")

    active_features = (
        CBT_FEATURES if exam_mode == "CBT" else OFFLINE_FEATURES
    )

    required_features = required_common + active_features

    for feature in required_features:
        if feature not in input_data:
            raise ValueError(f"Missing required feature: {feature}")

    # Create all 29 columns.
    # Non-applicable mode-specific features remain NaN.
    row = {feature: np.nan for feature in FEATURE_COLUMNS}

    for feature in required_features:
        row[feature] = input_data[feature]

    # Validate numeric fields.
    for feature in NUMERIC_FEATURES:

        value = row[feature]

        if pd.isna(value):
            continue

        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{feature} must contain a numeric value."
            )

        if not np.isfinite(number):
            raise ValueError(f"{feature} must be a finite number.")

        if number < 0:
            raise ValueError(f"{feature} cannot be negative.")

        row[feature] = number

    # Validate Yes/No fields.
    for feature in YES_NO_FEATURES:

        value = row[feature]

        if pd.isna(value):
            continue

        if value not in ["Yes", "No"]:
            raise ValueError(
                f"{feature} must contain Yes or No."
            )

    # Common validation.
    if row["total_candidates"] <= 0:
        raise ValueError("total_candidates must be greater than zero.")

    if exam_mode == "CBT":

        if row["failed_login_attempts"] > row["total_login_attempts"]:
            raise ValueError(
                "Failed login attempts cannot exceed total login attempts."
            )

        if row["unauthorized_login_attempts"] > row["total_login_attempts"]:
            raise ValueError(
                "Unauthorized login attempts cannot exceed total login attempts."
            )

        if row["login_outside_permitted_hours"] > row["total_login_attempts"]:
            raise ValueError(
                "Outside-hours login attempts cannot exceed total login attempts."
            )

    else:

        if row["total_papers_received"] > row["total_papers_dispatched"]:
            raise ValueError(
                "Papers received cannot exceed papers dispatched."
            )

        if row["total_papers_dispatched"] > row["total_papers_printed"]:
            raise ValueError(
                "Papers dispatched cannot exceed papers printed."
            )

        if row["missing_packets"] > row["total_packets_received"]:
            raise ValueError(
                "Missing packets cannot exceed total packets received."
            )

    input_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)

    return input_df


# ============================================================
# 7. PREDICT CLASS AND CONFIDENCE SCORES
# ============================================================

def predict_with_confidence(model_bundle, input_df):

    pipeline = model_bundle["pipeline"]
    encoder = model_bundle.get("target_encoder")

    prediction = pipeline.predict(input_df)[0]

    if encoder is not None:
        predicted_label = encoder.inverse_transform(
            np.array([prediction], dtype=int)
        )[0]
    else:
        predicted_label = prediction

    probabilities = pipeline.predict_proba(input_df)[0]

    model_classes = pipeline.named_steps["classifier"].classes_

    confidence_scores = {}

    for encoded_class, probability in zip(model_classes, probabilities):

        if encoder is not None:
            original_class = encoder.inverse_transform(
                np.array([encoded_class], dtype=int)
            )[0]
        else:
            original_class = encoded_class

        confidence_scores[str(original_class)] = round(
            float(probability) * 100, 2
        )

    confidence = max(confidence_scores.values())

    return str(predicted_label), confidence, confidence_scores


# ============================================================
# 8. GENERATE SECURITY OBSERVATIONS
# ============================================================

def generate_security_observations(input_data):

    observations = []

    if input_data["exam_mode"] == "CBT":

        if input_data["unauthorized_login_attempts"] > 0:
            observations.append(
                "Unauthorized login attempts were reported."
            )

        if input_data["failed_login_attempts"] > 0:
            observations.append(
                "Failed login attempts were recorded."
            )

        if input_data["login_outside_permitted_hours"] > 0:
            observations.append(
                "Login activity occurred outside permitted hours."
            )

        if input_data["unusual_database_queries"] > 0:
            observations.append(
                "Unusual database queries were detected."
            )

        if input_data["unauthorized_question_paper_downloads"] > 0:
            observations.append(
                "Unauthorized question paper download activity was reported."
            )

        if input_data["previous_security_incidents"] > 0:
            observations.append(
                "Previous security incidents were reported."
            )

        if input_data["server_working_properly"] == "No":
            observations.append(
                "The examination server is not working properly."
            )

        if input_data["unauthorized_admin_access_attempts"] > 0:
            observations.append(
                "Unauthorized administrator access attempts were reported."
            )

        if input_data["question_paper_encryption_enabled"] == "No":
            observations.append(
                "Question paper encryption is not enabled."
            )

        if input_data["cctv_monitoring_available"] == "No":
            observations.append(
                "CCTV monitoring is not available."
            )

        if input_data["security_alerts_generated"] > 0:
            observations.append(
                "Security alerts were generated."
            )

    else:

        if input_data["printing_press_authorized"] == "No":
            observations.append(
                "The printing press was not authorized."
            )

        if input_data["number_of_printing_locations"] > 1:
            observations.append(
                "Question papers were printed at multiple locations."
            )

        if input_data["cctv_monitoring_storage"] == "No":
            observations.append(
                "CCTV monitoring or storage at the printing location was unavailable."
            )

        if input_data["transportation_authorized"] == "No":
            observations.append(
                "Question paper transportation was not authorized."
            )

        if input_data["paper_opening_on_time"] == "No":
            observations.append(
                "Question paper packets were not opened on time."
            )

        if input_data["missing_packets"] > 0:
            observations.append(
                "Missing question paper packets were reported."
            )

        if input_data["seal_tampering_status"] == "Yes":
            observations.append(
                "Possible packet seal tampering was reported."
            )

        if input_data["cctv_monitoring_exam_hall"] == "No":
            observations.append(
                "CCTV monitoring was unavailable in the examination hall."
            )

        if input_data["chain_of_custody_maintained"] == "No":
            observations.append(
                "The chain of custody was not properly maintained."
            )

        if (
            input_data["total_papers_received"]
            < input_data["total_papers_dispatched"]
        ):
            observations.append(
                "The number of papers received was lower than the number dispatched."
            )

    if not observations:
        observations.append(
            "No security concerns were identified from the entered indicators."
        )

    return observations


# ============================================================
# 9. GENERATE RECOMMENDATIONS
# ============================================================

def generate_recommendations(input_data):

    recommendations = []

    if input_data["exam_mode"] == "CBT":

        if input_data["unauthorized_login_attempts"] > 0:
            recommendations.append(
                "Investigate unauthorized login attempts and review access permissions."
            )

        if input_data["failed_login_attempts"] > 0:
            recommendations.append(
                "Review failed login records and monitor suspicious accounts."
            )

        if input_data["login_outside_permitted_hours"] > 0:
            recommendations.append(
                "Investigate login activity outside permitted examination hours."
            )

        if input_data["unusual_database_queries"] > 0:
            recommendations.append(
                "Audit unusual database queries and review database access logs."
            )

        if input_data["unauthorized_question_paper_downloads"] > 0:
            recommendations.append(
                "Investigate unauthorized downloads and restrict question paper access."
            )

        if input_data["previous_security_incidents"] > 0:
            recommendations.append(
                "Review previous security incidents and verify corrective actions."
            )

        if input_data["server_working_properly"] == "No":
            recommendations.append(
                "Check server performance and resolve technical problems."
            )

        if input_data["unauthorized_admin_access_attempts"] > 0:
            recommendations.append(
                "Review administrator accounts and enforce strong access controls."
            )

        if input_data["question_paper_encryption_enabled"] == "No":
            recommendations.append(
                "Enable encryption for question paper storage and transmission."
            )

        if input_data["cctv_monitoring_available"] == "No":
            recommendations.append(
                "Provide appropriate CCTV monitoring for examination infrastructure."
            )

        if input_data["security_alerts_generated"] > 0:
            recommendations.append(
                "Review generated security alerts and investigate unresolved incidents."
            )

    else:

        if input_data["printing_press_authorized"] == "No":
            recommendations.append(
                "Use only verified and authorized printing facilities."
            )

        if input_data["number_of_printing_locations"] > 1:
            recommendations.append(
                "Strengthen supervision and access control at every printing location."
            )

        if input_data["cctv_monitoring_storage"] == "No":
            recommendations.append(
                "Install CCTV monitoring and securely preserve surveillance recordings."
            )

        if input_data["transportation_authorized"] == "No":
            recommendations.append(
                "Use authorized transportation and maintain transport records."
            )

        if input_data["paper_opening_on_time"] == "No":
            recommendations.append(
                "Investigate the delayed opening of question paper packets."
            )

        if input_data["missing_packets"] > 0:
            recommendations.append(
                "Investigate missing packets and reconcile dispatch and receipt records."
            )

        if input_data["seal_tampering_status"] == "Yes":
            recommendations.append(
                "Secure the affected packets and investigate possible seal tampering."
            )

        if input_data["cctv_monitoring_exam_hall"] == "No":
            recommendations.append(
                "Provide appropriate CCTV monitoring in examination halls."
            )

        if input_data["chain_of_custody_maintained"] == "No":
            recommendations.append(
                "Maintain documented handover records at every stage of paper handling."
            )

        if (
            input_data["total_papers_received"]
            < input_data["total_papers_dispatched"]
        ):
            recommendations.append(
                "Reconcile dispatched and received paper counts before examination."
            )

    if not recommendations:
        recommendations.append(
            "Continue regular security checks and maintain examination records."
        )

    return recommendations


# ============================================================
# 10. MAIN PREDICTION FUNCTION
# ============================================================

def predict_exam_risk(input_data):

    risk_bundle, action_bundle = load_models()

    input_df = prepare_input(input_data)

    risk_class, risk_confidence, risk_scores = (
        predict_with_confidence(risk_bundle, input_df)
    )

    action_result, action_confidence, action_scores = (
        predict_with_confidence(action_bundle, input_df)
    )

    observations = generate_security_observations(input_data)

    recommendations = generate_recommendations(input_data)

    print("\n========== EXAMGUARD PREDICTION ==========")

    print("\nExam Type:", input_data["exam_type"])
    print("Exam Mode:", input_data["exam_mode"])

    print("\nPredicted Risk:", risk_class)
    print("Risk Model Confidence:", risk_confidence, "%")
    print("Risk Class Confidence Scores:", risk_scores)

    print("\nAction Required:", action_result)
    print("Action Model Confidence:", action_confidence, "%")
    print("Action Confidence Scores:", action_scores)

    print("\nSecurity Observations:")

    for observation in observations:
        print("-", observation)

    print("\nRecommendations:")

    for recommendation in recommendations:
        print("-", recommendation)

    print("\nDisclaimer:")
    print(
        "ExamGuard is a prototype based on synthetic training data. "
        "Its outputs are advisory and do not establish actual paper leak "
        "probability. Final decisions must be made by authorized "
        "examination security personnel."
    )

    return {
        "exam_type": input_data["exam_type"],
        "exam_mode": input_data["exam_mode"],
        "risk_class": risk_class,
        "risk_confidence": risk_confidence,
        "risk_scores": risk_scores,
        "action_required": action_result,
        "action_confidence": action_confidence,
        "action_scores": action_scores,
        "observations": observations,
        "recommendations": recommendations
    }


# ============================================================
# 11. OFFLINE EXAMINATION TEST INPUT
# ============================================================

if __name__ == "__main__":

    sample_input = {

        "exam_type": "University Examination",
        "exam_mode": "Offline",

        "total_candidates": 500,

        "number_of_printing_locations": 2,
        "printing_press_authorized": "Yes",
        "total_papers_printed": 520,

        "cctv_monitoring_storage": "Yes",
        "transportation_authorized": "Yes",
        "paper_opening_on_time": "No",

        "total_packets_received": 48,
        "missing_packets": 2,
        "seal_tampering_status": "No",

        "cctv_monitoring_exam_hall": "Yes",
        "number_of_invigilators": 10,
        "chain_of_custody_maintained": "No",

        "total_papers_dispatched": 520,
        "total_papers_received": 500
    }

    try:
        predict_exam_risk(sample_input)

    except Exception:
        print("\nPREDICTION ERROR:")
        traceback.print_exc()
