
import pandas as pd
import numpy as np
import random
import math
from pathlib import Path

# ==================================================
# 1. BASIC SETTINGS
# ==================================================

random.seed(42)
np.random.seed(42)

TOTAL_RECORDS = 1000
CBT_RECORDS = 500
OFFLINE_RECORDS = 500

OUTPUT_FILE = Path("data/exam_dataset.csv")

EXAM_TYPES = [
    "Private-Sector Recruitment Examination",
    "Entrance Examination",
    "Government Recruitment Examination",
    "University Examination",
    "School Board Examination"
]


def yes_no(probability_yes=0.5):
    return "Yes" if random.random() < probability_yes else "No"


# ==================================================
# 2. CBT RISK SCORE
# ==================================================

def calculate_cbt_risk(data):

    score = 0

    login_failure_rate = (
        data["failed_login_attempts"]
        / max(data["total_login_attempts"], 1)
    )

    score += min(login_failure_rate * 100, 10)
    score += min(data["unauthorized_login_attempts"] * 5, 20)

    if data["cctv_monitoring_available"] == "No":
        score += 8

    score += min(data["login_outside_permitted_hours"] * 1.5, 10)
    score += min(data["unusual_database_queries"] * 1.5, 10)
    score += min(data["unauthorized_question_paper_downloads"] * 8, 20)
    score += min(data["previous_security_incidents"] * 3, 9)

    if data["server_working_properly"] == "No":
        score += 8

    score += min(data["unauthorized_admin_access_attempts"] * 5, 20)

    if data["question_paper_encryption_enabled"] == "No":
        score += 8

    score += min(data["security_alerts_generated"] * 1, 8)

    return round(min(score, 100), 2)


# ==================================================
# 3. IMPROVED OFFLINE RISK SCORE
# ==================================================

def calculate_offline_risk(data):

    score = 0

    # Printing locations
    score += min(
        max(data["number_of_printing_locations"] - 1, 0) * 4,
        12
    )

    # Unauthorized printing press
    if data["printing_press_authorized"] == "No":
        score += 12

    # Papers dispatched but not received
    dispatched = data["total_papers_dispatched"]
    received = data["total_papers_received"]

    missing_during_transport = dispatched - received

    if missing_during_transport > 0:
        score += 8

    if (
        missing_during_transport / max(dispatched, 1)
    ) >= 0.01:
        score += 8

    # Storage security
    if data["cctv_monitoring_storage"] == "No":
        score += 8

    # Transportation security
    if data["transportation_authorized"] == "No":
        score += 12

    # Paper opening procedure
    if data["paper_opening_on_time"] == "No":
        score += 8

    # Missing packets
    score += min(data["missing_packets"] * 6, 24)

    # Seal tampering
    if data["seal_tampering_status"] == "Yes":
        score += 20

    # Examination hall CCTV
    if data["cctv_monitoring_exam_hall"] == "No":
        score += 8

    # Invigilator availability
    expected_invigilators = math.ceil(
        data["total_candidates"] / 30
    )

    if data["number_of_invigilators"] < expected_invigilators:
        shortage = (
            expected_invigilators
            - data["number_of_invigilators"]
        )
        score += min(shortage * 2, 12)

    # Chain of custody
    if data["chain_of_custody_maintained"] == "No":
        score += 12

    return round(min(score, 100), 2)


# ==================================================
# 4. ACTION REQUIRED SUGGESTION
# ==================================================

def suggest_cbt_action(data):

    failure_rate = (
        data["failed_login_attempts"]
        / max(data["total_login_attempts"], 1)
    )

    concerns = [
        data["unauthorized_login_attempts"] > 0,
        data["unauthorized_admin_access_attempts"] > 0,
        data["unauthorized_question_paper_downloads"] > 0,
        data["question_paper_encryption_enabled"] == "No",
        data["server_working_properly"] == "No",
        data["security_alerts_generated"] >= 3,
        failure_rate >= 0.05,
        data["previous_security_incidents"] >= 2,
        data["login_outside_permitted_hours"] >= 3,
        data["unusual_database_queries"] >= 3
    ]

    return "Yes" if any(concerns) else "No"


def suggest_offline_action(data):

    expected_invigilators = math.ceil(
        data["total_candidates"] / 30
    )

    concerns = [
        data["total_papers_received"] < data["total_papers_dispatched"],
        data["missing_packets"] > 0,
        data["seal_tampering_status"] == "Yes",
        data["printing_press_authorized"] == "No",
        data["transportation_authorized"] == "No",
        data["chain_of_custody_maintained"] == "No",
        data["cctv_monitoring_storage"] == "No",
        data["cctv_monitoring_exam_hall"] == "No",
        data["number_of_invigilators"] < expected_invigilators,
        data["number_of_printing_locations"] > 2
    ]

    return "Yes" if any(concerns) else "No"


# ==================================================
# 5. RISK CLASS
# ==================================================

def get_risk_class(score):

    if score <= 33:
        return "Low"

    elif score <= 66:
        return "Medium"

    else:
        return "High"


# ==================================================
# 6. GENERATE CBT RECORD
# ==================================================

def generate_cbt_record():

    severity = random.choices(
        [0, 1, 2, 3],
        weights=[45, 30, 18, 7]
    )[0]

    candidates = random.randint(500, 20000)

    total_logins = candidates + random.randint(
        0, int(candidates * 0.15)
    )

    if severity == 0:
        failed_logins = random.randint(0, 5)
    elif severity == 1:
        failed_logins = random.randint(5, 50)
    elif severity == 2:
        failed_logins = random.randint(50, 200)
    else:
        failed_logins = random.randint(200, 500)

    data = {
        "exam_type": random.choice(EXAM_TYPES),
        "exam_mode": "CBT",
        "total_candidates": candidates,

        "total_login_attempts": total_logins,
        "failed_login_attempts": failed_logins,

        "unauthorized_login_attempts": random.randint(
            0, [0, 2, 8, 15][severity]
        ),

        "cctv_monitoring_available": yes_no(
            [0.98, 0.85, 0.65, 0.40][severity]
        ),

        "login_outside_permitted_hours": random.randint(
            0, [0, 2, 8, 19][severity]
        ),

        "unusual_database_queries": random.randint(
            0, [0, 2, 9, 21][severity]
        ),

        "unauthorized_question_paper_downloads": random.randint(
            0, [0, 1, 3, 6][severity]
        ),

        "previous_security_incidents": random.randint(
            0, [0, 1, 2, 4][severity]
        ),

        "server_working_properly": yes_no(
            [0.99, 0.95, 0.80, 0.60][severity]
        ),

        "unauthorized_admin_access_attempts": random.randint(
            0, [0, 1, 4, 10][severity]
        ),

        "question_paper_encryption_enabled": yes_no(
            [0.99, 0.95, 0.80, 0.55][severity]
        ),

        "security_alerts_generated": random.randint(
            0, [1, 3, 8, 15][severity]
        )
    }

    score = calculate_cbt_risk(data)

    data["risk_score"] = score
    data["risk_class"] = get_risk_class(score)
    data["action_required"] = suggest_cbt_action(data)

    return data


# ==================================================
# 7. GENERATE OFFLINE RECORD
# ==================================================

def generate_offline_record():

    # More varied severity scenarios
    severity = random.choices(
        [0, 1, 2, 3],
        weights=[35, 30, 23, 12]
    )[0]

    candidates = random.randint(500, 20000)

    # Total papers printed
    total_printed = candidates + random.randint(
        0, int(candidates * 0.10)
    )

    # Papers dispatched to examination centre
    dispatch_loss = random.randint(
        0, [0, 2, 10, 30][severity]
    )

    total_dispatched = max(
        0, total_printed - dispatch_loss
    )

    # Papers received at examination centre
    receiving_loss = random.randint(
        0, [0, 1, 8, 25][severity]
    )

    total_received = max(
        0, total_dispatched - receiving_loss
    )

    # Packet information
    expected_packets = math.ceil(
        total_dispatched / 100
    )

    missing_packets = random.randint(
        0, [0, 0, 2, 5][severity]
    )

    packets_received = max(
        0, expected_packets - missing_packets
    )

    # Invigilators
    expected_invigilators = math.ceil(
        candidates / 30
    )

    if severity == 0:
        invigilators = (
            expected_invigilators + random.randint(0, 5)
        )

    elif severity == 1:
        invigilators = (
            expected_invigilators + random.randint(-1, 3)
        )

    elif severity == 2:
        invigilators = max(
            1,
            expected_invigilators - random.randint(1, 4)
        )

    else:
        invigilators = max(
            1,
            expected_invigilators - random.randint(3, 8)
        )

    data = {
        "exam_type": random.choice(EXAM_TYPES),
        "exam_mode": "Offline",
        "total_candidates": candidates,

        "number_of_printing_locations": random.randint(
            1, [1, 2, 3, 5][severity]
        ),

        "printing_press_authorized": yes_no(
            [0.99, 0.95, 0.80, 0.60][severity]
        ),

        "total_papers_printed": total_printed,

        "cctv_monitoring_storage": yes_no(
            [0.99, 0.95, 0.75, 0.40][severity]
        ),

        "transportation_authorized": yes_no(
            [0.99, 0.95, 0.75, 0.40][severity]
        ),

        "paper_opening_on_time": yes_no(
            [0.99, 0.95, 0.80, 0.55][severity]
        ),

        "total_packets_received": packets_received,
        "missing_packets": missing_packets,

        "seal_tampering_status": yes_no(
            [0.01, 0.05, 0.25, 0.60][severity]
        ),

        "cctv_monitoring_exam_hall": yes_no(
            [0.99, 0.95, 0.75, 0.40][severity]
        ),

        "number_of_invigilators": invigilators,

        "chain_of_custody_maintained": yes_no(
            [0.99, 0.95, 0.75, 0.40][severity]
        ),

        "total_papers_dispatched": total_dispatched,
        "total_papers_received": total_received
    }

    score = calculate_offline_risk(data)

    data["risk_score"] = score
    data["risk_class"] = get_risk_class(score)
    data["action_required"] = suggest_offline_action(data)

    return data


# ==================================================
# 8. CREATE COMPLETE DATASET
# ==================================================

def main():

    records = []

    for _ in range(CBT_RECORDS):
        records.append(generate_cbt_record())

    for _ in range(OFFLINE_RECORDS):
        records.append(generate_offline_record())

    df = pd.DataFrame(records)

    # Shuffle dataset
    df = df.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    # Exact column order
    columns = [
        "exam_type",
        "exam_mode",
        "total_candidates",

        # CBT features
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

        # Offline features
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
        "total_papers_received",

        # Targets
        "risk_score",
        "risk_class",
        "action_required"
    ]

    df = df[columns]

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # ==================================================
    # 9. DATASET SUMMARY
    # ==================================================

    print("\n========== EXAMGUARD DATASET CREATED ==========")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nTotal Records:")
    print(len(df))

    print("\nExamination Mode Distribution:")
    print(df["exam_mode"].value_counts())

    print("\nExamination Category Distribution:")
    print(df["exam_type"].value_counts())

    print("\nRisk Class Distribution:")
    print(df["risk_class"].value_counts())

    print("\nRisk Class Percentage:")
    print(
        (
            df["risk_class"].value_counts(normalize=True) * 100
        ).round(2)
    )

    print("\nRisk Class By Examination Mode:")
    print(
        pd.crosstab(
            df["exam_mode"],
            df["risk_class"]
        )
    )

    print("\nAction Required Distribution:")
    print(df["action_required"].value_counts())

    print("\nMissing Values:")
    print(df.isnull().sum().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    print("\nDataset saved at:")
    print(OUTPUT_FILE)

    print("\n===============================================")


# ==================================================
# 10. RUN PROGRAM
# ==================================================

if __name__ == "__main__":
    main()
