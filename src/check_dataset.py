
import pandas as pd
from pathlib import Path

FILE = Path("data/exam_dataset.csv")

df = pd.read_csv(FILE)

# --------------------------------------------------
# 1. EXPECTED COLUMNS
# --------------------------------------------------

EXPECTED_COLUMNS = [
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

CBT_FIELDS = [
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

OFFLINE_FIELDS = [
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

errors = []


def check(condition, message):
    if condition:
        print("[PASS]", message)
    else:
        print("[FAIL]", message)
        errors.append(message)


# --------------------------------------------------
# 2. DATASET STRUCTURE
# --------------------------------------------------

print("\n========== DATASET VALIDATION ==========")

check(len(df) == 1000, "Dataset contains 1000 records")

check(
    list(df.columns) == EXPECTED_COLUMNS,
    "All 32 columns are present in correct order"
)

check(
    len(df.columns) == 32,
    "Dataset contains exactly 32 columns"
)

check(
    df["exam_mode"].value_counts().to_dict()
    == {"CBT": 500, "Offline": 500},
    "Dataset contains 500 CBT and 500 Offline records"
)

check(
    set(df["exam_type"].unique()) == set(EXAM_TYPES),
    "All five examination categories are present"
)


# --------------------------------------------------
# 3. TARGET VALIDATION
# --------------------------------------------------

check(
    set(df["risk_class"].dropna().unique())
    == {"Low", "Medium", "High"},
    "Risk classes contain Low, Medium and High"
)

check(
    df["action_required"].notna().all()
    and set(df["action_required"].unique()) == {"Yes", "No"},
    "Action target contains only Yes and No"
)

check(
    df["risk_score"].between(0, 100).all(),
    "Risk scores are between 0 and 100"
)

expected_classes = df["risk_score"].apply(
    lambda score:
        "Low" if score <= 33
        else "Medium" if score <= 66
        else "High"
)

check(
    (expected_classes == df["risk_class"]).all(),
    "Risk classes match the defined score thresholds"
)


# --------------------------------------------------
# 4. MODE-SPECIFIC MISSING VALUES
# --------------------------------------------------

cbt_rows = df[df["exam_mode"] == "CBT"]
offline_rows = df[df["exam_mode"] == "Offline"]

check(
    cbt_rows[CBT_FIELDS].notna().all().all(),
    "All CBT records contain their CBT features"
)

check(
    cbt_rows[OFFLINE_FIELDS].isna().all().all(),
    "Offline features are blank in CBT records"
)

check(
    offline_rows[OFFLINE_FIELDS].notna().all().all(),
    "All Offline records contain their Offline features"
)

check(
    offline_rows[CBT_FIELDS].isna().all().all(),
    "CBT features are blank in Offline records"
)


# --------------------------------------------------
# 5. COMMON FIELD VALIDATION
# --------------------------------------------------

COMMON_FIELDS = [
    "exam_type",
    "exam_mode",
    "total_candidates",
    "risk_score",
    "risk_class",
    "action_required"
]

check(
    df[COMMON_FIELDS].notna().all().all(),
    "All common fields and target fields are populated"
)


# --------------------------------------------------
# 6. PAPER DISPATCH AND RECEIVING VALIDATION
# --------------------------------------------------

offline_valid = (
    offline_rows["total_papers_received"]
    <= offline_rows["total_papers_dispatched"]
) & (
    offline_rows["total_papers_dispatched"]
    <= offline_rows["total_papers_printed"]
)

check(
    offline_valid.all(),
    "Received papers <= Dispatched papers <= Printed papers"
)

check(
    (offline_rows["total_packets_received"] >= 0).all()
    and (offline_rows["missing_packets"] >= 0).all(),
    "Packet counts are non-negative"
)


# --------------------------------------------------
# 7. NUMERIC FEATURE VALIDATION
# --------------------------------------------------

NUMERIC_FIELDS = [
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

numeric_values = df[NUMERIC_FIELDS].select_dtypes(
    include="number"
)

check(
    len(numeric_values.columns) == len(NUMERIC_FIELDS),
    "All numeric features have numeric data types"
)

check(
    (numeric_values.dropna() >= 0).all().all(),
    "Numeric features do not contain negative values"
)

check(
    (
        cbt_rows["failed_login_attempts"]
        <= cbt_rows["total_login_attempts"]
    ).all(),
    "Failed login attempts do not exceed total login attempts"
)


# --------------------------------------------------
# 8. YES/NO FIELD VALIDATION
# --------------------------------------------------

BOOLEAN_FIELDS = [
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

boolean_valid = all(
    set(df[field].dropna().unique()).issubset({"Yes", "No"})
    for field in BOOLEAN_FIELDS
)

check(
    boolean_valid,
    "All Yes/No security fields contain valid values"
)


# --------------------------------------------------
# 9. DUPLICATES AND MISSING VALUES
# --------------------------------------------------

check(
    df.duplicated().sum() == 0,
    "No duplicate records found"
)

expected_missing = (
    len(offline_rows) * len(CBT_FIELDS)
    + len(cbt_rows) * len(OFFLINE_FIELDS)
)

check(
    df.isna().sum().sum() == expected_missing,
    "Missing values are only from non-applicable mode features"
)


# --------------------------------------------------
# 10. DISPLAY SUMMARY
# --------------------------------------------------

print("\n========== DATASET SUMMARY ==========")

print("\nDataset Shape:")
print(df.shape)

print("\nRisk Class Distribution:")
print(df["risk_class"].value_counts())

print("\nRisk Class Percentage:")
print(
    (df["risk_class"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nAction Required Distribution:")
print(df["action_required"].value_counts())

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nMissing Values Per Mode:")
print("CBT:", cbt_rows.isna().sum().sum())
print("Offline:", offline_rows.isna().sum().sum())


# --------------------------------------------------
# 11. FINAL RESULT
# --------------------------------------------------

print("\n========== FINAL VALIDATION RESULT ==========")

if len(errors) == 0:
    print("DATASET VALIDATION SUCCESSFUL")
    print("All validation checks passed.")
else:
    print("DATASET VALIDATION FAILED")
    print("\nProblems found:")
    for error in errors:
        print("-", error)

print("\n============================================")
