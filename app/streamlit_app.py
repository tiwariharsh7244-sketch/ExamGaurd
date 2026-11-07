
import sys
from pathlib import Path
from io import BytesIO
from html import escape

import pandas as pd
import streamlit as st

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

# ============================================================
# EXAMGUARD - EXAM PAPER LEAK & RISK PREDICTION SYSTEM
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predict_risk import predict_exam_risk


# ------------------------- PAGE CONFIG -----------------------

st.set_page_config(
    page_title="EXAMGUARD | Examination Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------- PROJECT DETAILS -------------------

PROJECT_NAME = "EXAMGUARD"
PROJECT_TITLE = "EXAM PAPER LEAK & RISK PREDICTION SYSTEM"
DEVELOPER_NAME = "Er. Himanshu Tiwari"
LINKEDIN_URL = "https://www.linkedin.com/in/himanshu62/"

EXAM_TYPES = [
    "Private-Sector Recruitment Examination",
    "Entrance Examination",
    "Government Recruitment Examination",
    "University Examination",
    "School Board Examination",
]

RISK_CLASSES = ["Low", "Medium", "High"]


# ------------------------- CUSTOM CSS ------------------------

st.markdown(
    """
    <style>
    :root {
        --sbi-navy: #003366;
        --sbi-blue: #0072bc;
        --sbi-bg: #f0f4f8;
        --sbi-card: #ffffff;
        --sbi-text: #0f172a;
    }

    .stApp {
        background-color: var(--sbi-bg);
    }

    .main-title {
        font-size: 2.25rem;
        font-weight: 800;
        color: #003366;
        margin-bottom: 0rem;
        text-align: center;
    }

    .project-title {
        font-size: 0.85rem;
        font-weight: 700;
        color: #0072bc;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-bottom: 1.5rem;
        text-align: center;
    }

    .header-banner {
        background: linear-gradient(135deg, #002244 0%, #003366 50%, #0072bc 100%);
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        color: #ffffff;
        box-shadow: 0 4px 15px rgba(0, 51, 102, 0.15);
        margin-bottom: 24px;
        border: 1px solid rgba(255, 255, 255, 0.15);
    }

    .header-banner .main-title {
        color: #ffffff !important;
        font-size: 2.4rem;
        font-weight: 900;
        margin-bottom: 4px;
    }

    .header-banner .project-title {
        color: #93c5fd !important;
        font-size: 0.9rem;
        font-weight: 700;
        letter-spacing: 1px;
        margin-bottom: 8px;
    }

    .header-subtitle {
        font-size: 13px;
        color: #e2e8f0;
        font-weight: 500;
    }

    .section-heading {
        font-size: 1.15rem;
        font-weight: 700;
        color: #003366;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
        border-left: 4px solid #0072bc;
        padding-left: 8px;
    }

    .result-card {
        background-color: #ffffff;
        border: 1px solid #cce0f0;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
        margin-bottom: 10px;
        color: #0f172a;
        box-shadow: 0 2px 8px rgba(0, 51, 102, 0.06);
    }

    .result-label {
        font-size: 0.8rem;
        color: #475569;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 4px;
    }

    .result-value {
        font-size: 1.5rem;
        font-weight: 800;
        color: #003366;
    }

    input, select, textarea, div[data-baseweb="select"] div,
    div[data-baseweb="input"] div {
        background-color: #ffffff !important;
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
    }

    label p, .stMarkdown p {
        color: #0f172a !important;
        font-weight: 600 !important;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #002244 0%, #003366 100%) !important;
        color: #ffffff !important;
    }

    section[data-testid="stSidebar"] * {
        color: #ffffff !important;
    }

    .sidebar-box {
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 10px;
        padding: 14px;
        margin-bottom: 14px;
    }

    .footer-container {
        background-color: #002244;
        border-top: 2px solid #0072bc;
        padding: 20px 16px;
        border-radius: 8px;
        margin-top: 30px;
        color: #ffffff;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------- SESSION STATE ---------------------

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "submitted_input" not in st.session_state:
    st.session_state.submitted_input = None


def clear_previous_result():
    """Clear the previous assessment when examination mode changes."""
    st.session_state.prediction_result = None
    st.session_state.submitted_input = None


# ------------------------- HELPERS ---------------------------

def display_value(value):
    """Return a clean display value for tables and PDF reports."""
    if value is None:
        return "Not applicable"
    if isinstance(value, float) and pd.isna(value):
        return "Not applicable"
    return str(value)


def score_as_percent(value):
    """Scores returned by predict_exam_risk are already percentages."""
    try:
        return f"{float(value):.2f}%"
    except (TypeError, ValueError):
        return "Not available"


def safe_list(value, fallback):
    """Normalize model observations/recommendations to a list of strings."""
    if value is None:
        return [fallback]
    if isinstance(value, str):
        return [value] if value.strip() else [fallback]
    try:
        items = [str(item) for item in value if str(item).strip()]
        return items if items else [fallback]
    except TypeError:
        return [fallback]


def risk_color(risk):
    return {
        "Low": "#10b981",
        "Medium": "#f59e0b",
        "High": "#ef4444",
    }.get(str(risk), "#6366f1")


# ------------------------- PDF REPORT ------------------------

def create_pdf_report(data, result):
    """Create a PDF report using the actual prediction output fields."""
    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=17 * mm,
        leftMargin=17 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ExamGuardTitle",
        parent=styles["Title"],
        fontSize=22,
        leading=27,
        textColor=colors.HexColor("#17365D"),
        alignment=TA_CENTER,
        spaceAfter=5,
    )

    subtitle_style = ParagraphStyle(
        "ExamGuardSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#667085"),
        alignment=TA_CENTER,
    )

    heading_style = ParagraphStyle(
        "ExamGuardHeading",
        parent=styles["Heading2"],
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=12,
        spaceAfter=6,
    )

    body_style = ParagraphStyle(
        "ExamGuardBody",
        parent=styles["BodyText"],
        fontSize=8.5,
        leading=12,
    )

    story = [
        Paragraph("EXAMGUARD", title_style),
        Paragraph(escape(PROJECT_TITLE), subtitle_style),
        Paragraph("Examination Security Risk Assessment Report", subtitle_style),
        Spacer(1, 12),
    ]

    risk_class = result.get("risk_class", "Not available")
    risk_confidence = result.get("risk_confidence")
    action_required = result.get("action_required", "Not available")
    action_confidence = result.get("action_confidence")

    story.append(Paragraph("1. Assessment Summary", heading_style))

    summary_rows = [
        ["Examination Detail", "Value"],
        ["Examination Type", display_value(data.get("exam_type"))],
        ["Examination Mode", display_value(data.get("exam_mode"))],
        ["Total Candidates", display_value(data.get("total_candidates"))],
        ["Predicted Risk Category", display_value(risk_class)],
        ["Risk Model Score", score_as_percent(risk_confidence)],
        ["Action Required", display_value(action_required)],
        ["Action Model Score", score_as_percent(action_confidence)],
    ]

    summary_table = Table(summary_rows, colWidths=[65 * mm, 100 * mm], repeatRows=1)
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#D0D5DD")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F7F9FC")]),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(summary_table)

    risk_scores = result.get("risk_scores") or {}
    story.append(Paragraph("2. Risk Class Scores", heading_style))

    risk_rows = [["Risk Category", "Model Score"]]
    for category in RISK_CLASSES:
        risk_rows.append([
            category,
            score_as_percent(risk_scores.get(category))
        ])

    risk_table = Table(risk_rows, colWidths=[65 * mm, 100 * mm], repeatRows=1)
    risk_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#D0D5DD")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(risk_table)

    action_scores = result.get("action_scores") or {}
    story.append(Paragraph("3. Action Recommendation Scores", heading_style))

    action_rows = [["Action", "Model Score"]]
    for action_name in ["No", "Yes"]:
        action_rows.append([
            action_name,
            score_as_percent(action_scores.get(action_name))
        ])

    action_table = Table(action_rows, colWidths=[65 * mm, 100 * mm], repeatRows=1)
    action_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#D0D5DD")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(action_table)

    story.append(Paragraph("4. Entered Security Information", heading_style))
    input_rows = [["Feature", "Entered Value"]]

    for field, value in data.items():
        if field not in ("exam_type", "exam_mode"):
            input_rows.append([
                field.replace("_", " ").title(),
                display_value(value),
            ])

    input_table = Table(input_rows, colWidths=[85 * mm, 80 * mm], repeatRows=1)
    input_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D0D5DD")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F7F9FC")]),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(input_table)

    observations = safe_list(
        result.get("observations"),
        "No additional observations were returned by the prediction module.",
    )
    recommendations = safe_list(
        result.get("recommendations"),
        "No additional recommendations were returned by the prediction module.",
    )

    story.append(Paragraph("5. Security Observations", heading_style))
    for item in observations:
        story.append(Paragraph("• " + escape(item), body_style))
        story.append(Spacer(1, 3))

    story.append(Paragraph("6. Recommendations", heading_style))
    for item in recommendations:
        story.append(Paragraph("• " + escape(item), body_style))
        story.append(Spacer(1, 3))

    story.append(Paragraph("Important Model Limitation", heading_style))
    disclaimer = (
        "EXAMGUARD is an academic prototype trained using a synthetic dataset. "
        "Its model scores describe the model's output for the supplied input; "
        "they are not verified real-world probabilities of a question-paper leak. "
        "A risk category is an assessment indicator, not proof that a leak has "
        "occurred or will occur. The action recommendation is advisory, and the "
        "final decision must be made by the responsible human security officer."
    )
    story.append(Paragraph(disclaimer, body_style))

    story.append(Spacer(1, 12))
    story.append(Paragraph(
        f"Developer: {escape(DEVELOPER_NAME)}",
        body_style
    ))
    story.append(Paragraph(
        f'LinkedIn: <link href="{LINKEDIN_URL}" color="#17365D">'
        f'{escape(LINKEDIN_URL)}</link>',
        body_style
    ))

    document.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# ------------------------- SIDEBAR ---------------------------

with st.sidebar:
    st.markdown(
        """
        <div style="text-align: center; padding-bottom: 6px;">
            <div style="font-size: 22px; font-weight: 800; letter-spacing: 0.5px;">🛡️ EXAMGUARD</div>
            <div style="font-size: 10px; color: #93c5fd; font-weight: 700; text-transform: uppercase; margin-top: 2px;">Security Control Hub</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown(
        """
        <div class="sidebar-box">
            <div style="font-size: 11px; font-weight: 700; color: #93c5fd; text-transform: uppercase; margin-bottom: 4px;">Developer Information</div>
            <div style="font-size: 14px; font-weight: 800; color: #ffffff;">Er. Himanshu Tiwari</div>
            <div style="margin-top: 6px; font-size: 12px;">
                <a href="https://www.linkedin.com/in/himanshu62/" target="_blank" style="color: #60a5fa; text-decoration: none; font-weight: 600;">🔗 LinkedIn Profile</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sidebar-box">
            <div style="font-size: 11px; font-weight: 700; color: #93c5fd; text-transform: uppercase; margin-bottom: 4px;">System Status</div>
            <div style="font-size: 12px; color: #e2e8f0; line-height: 1.4;">
                • Mode: <b>Secure Assessment</b><br>
                • Status: <b>Active / Online</b><br>
                • Review: <b>Mandatory Human Check</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------- PAGE HEADER -----------------------

st.markdown(
    f'''
    <div class="header-banner">
        <div style="font-size: 32px; margin-bottom: 8px;">🛡️</div>
        <div class="main-title">{PROJECT_NAME}</div>
        <div class="project-title">{escape(PROJECT_TITLE)}</div>
        <div class="header-subtitle">Machine-learning-based examination security risk assessment system</div>
    </div>
    ''',
    unsafe_allow_html=True,
)

st.divider()


# ------------------------- EXAM DETAILS ----------------------

st.markdown(
    '<div class="section-heading">Examination Information</div>',
    unsafe_allow_html=True,
)

col1, col2 = st.columns(2)

with col1:
    exam_type = st.selectbox(
        "Select Examination Type",
        EXAM_TYPES,
        index=None,
        placeholder="Select Examination Type",
        key="exam_type",
    )

with col2:
    exam_mode = st.selectbox(
        "Select Examination Mode",
        ["CBT", "Offline"],
        index=None,
        placeholder="Select Examination Mode",
        key="exam_mode",
        on_change=clear_previous_result,
    )


# ------------------------- SECURITY INPUT FORM ---------------

st.markdown(
    '<div class="section-heading">Security Information</div>',
    unsafe_allow_html=True,
)

st.caption(
    "Enter the available security information for the selected examination mode."
)

input_data = {
    "exam_type": exam_type,
    "exam_mode": exam_mode,
}

with st.form("exam_security_form", clear_on_submit=False):

    st.subheader("Common Examination Information")

    total_candidates = st.number_input(
        "Total Candidates",
        min_value=1,
        value=None,
        step=1,
        placeholder="Enter total candidates",
    )
    input_data["total_candidates"] = total_candidates

    if exam_mode == "CBT":
        st.subheader("CBT Security Details")
        left, right = st.columns(2)

        with left:
            input_data["total_login_attempts"] = st.number_input(
                "Total Login Attempts",
                min_value=0, value=None, step=1,
                placeholder="Enter total login attempts"
            )
            input_data["failed_login_attempts"] = st.number_input(
                "Failed Login Attempts",
                min_value=0, value=None, step=1,
                placeholder="Enter failed login attempts"
            )
            input_data["unauthorized_login_attempts"] = st.number_input(
                "Unauthorized Login Attempts",
                min_value=0, value=None, step=1,
                placeholder="Enter unauthorized login attempts"
            )
            input_data["cctv_monitoring_available"] = st.selectbox(
                "CCTV Monitoring Available?",
                ["Yes", "No"],
                index=None,
                placeholder="Select Yes or No"
            )
            input_data["login_outside_permitted_hours"] = st.number_input(
                "Login Activities Outside Permitted Hours",
                min_value=0, value=None, step=1,
                placeholder="Enter number of activities"
            )
            input_data["unusual_database_queries"] = st.number_input(
                "Unusual Database Queries",
                min_value=0, value=None, step=1,
                placeholder="Enter unusual database queries"
            )

        with right:
            input_data["unauthorized_question_paper_downloads"] = st.number_input(
                "Unauthorized Question Paper Downloads",
                min_value=0, value=None, step=1,
                placeholder="Enter number of downloads"
            )
            input_data["previous_security_incidents"] = st.number_input(
                "Previous Security Incidents",
                min_value=0, value=None, step=1,
                placeholder="Enter previous incidents"
            )
            input_data["server_working_properly"] = st.selectbox(
                "Server Working Properly?",
                ["Yes", "No"],
                index=None,
                placeholder="Select Yes or No"
            )
            input_data["unauthorized_admin_access_attempts"] = st.number_input(
                "Unauthorized Admin Access Attempts",
                min_value=0, value=None, step=1,
                placeholder="Enter unauthorized admin attempts"
            )
            input_data["question_paper_encryption_enabled"] = st.selectbox(
                "Question Paper Encryption Enabled?",
                ["Yes", "No"],
                index=None,
                placeholder="Select Yes or No"
            )
            input_data["security_alerts_generated"] = st.number_input(
                "Security Alerts Generated",
                min_value=0, value=None, step=1,
                placeholder="Enter number of alerts"
            )

    elif exam_mode == "Offline":
        st.subheader("Offline Examination Security Details")
        left, right = st.columns(2)

        with left:
            input_data["number_of_printing_locations"] = st.number_input(
                "Number of Printing Locations",
                min_value=0, value=None, step=1,
                placeholder="Enter number of printing locations"
            )
            input_data["printing_press_authorized"] = st.selectbox(
                "Printing Press Authorized?",
                ["Yes", "No"],
                index=None,
                placeholder="Select Yes or No"
            )
            input_data["total_papers_printed"] = st.number_input(
                "Total Papers Printed",
                min_value=0, value=None, step=1,
                placeholder="Enter total papers printed"
            )
            input_data["cctv_monitoring_storage"] = st.selectbox(
                "CCTV Monitoring at Paper Storage?",
                ["Yes", "No"],
                index=None,
                placeholder="Select Yes or No"
            )
            input_data["transportation_authorized"] = st.selectbox(
                "Transportation Authorized?",
                ["Yes", "No"],
                index=None,
                placeholder="Select Yes or No"
            )
            input_data["paper_opening_on_time"] = st.selectbox(
                "Paper Packet Opened on Time?",
                ["Yes", "No"],
                index=None,
                placeholder="Select Yes or No"
            )
            input_data["total_packets_received"] = st.number_input(
                "Total Packets Received at Centre",
                min_value=0, value=None, step=1,
                placeholder="Enter total packets received"
            )

        with right:
            input_data["missing_packets"] = st.number_input(
                "Missing Packets",
                min_value=0, value=None, step=1,
                placeholder="Enter missing packets"
            )
            input_data["seal_tampering_status"] = st.selectbox(
                "Was Seal Tampering Detected?",
                ["No", "Yes"],
                index=None,
                placeholder="Select No or Yes"
            )
            input_data["cctv_monitoring_exam_hall"] = st.selectbox(
                "CCTV Monitoring in Examination Hall?",
                ["Yes", "No"],
                index=None,
                placeholder="Select Yes or No"
            )
            input_data["number_of_invigilators"] = st.number_input(
                "Number of Invigilators",
                min_value=0, value=None, step=1,
                placeholder="Enter number of invigilators"
            )
            input_data["chain_of_custody_maintained"] = st.selectbox(
                "Chain of Custody Maintained?",
                ["Yes", "No"],
                index=None,
                placeholder="Select Yes or No"
            )
            input_data["total_papers_dispatched"] = st.number_input(
                "Total Papers Dispatched to Centre",
                min_value=0, value=None, step=1,
                placeholder="Enter total papers dispatched"
            )
            input_data["total_papers_received"] = st.number_input(
                "Total Papers Received at Centre",
                min_value=0, value=None, step=1,
                placeholder="Enter total papers received"
            )

    else:
        st.info("Please select an examination mode to view its security information fields.")

    st.markdown("---")

    submitted = st.form_submit_button(
        "🔍 Assess Examination Security Risk",
        use_container_width=True,
    )


# ------------------------- RUN PREDICTION --------------------

if submitted:
    try:
        validation_errors = []

        if exam_type is None:
            validation_errors.append("Please select an examination type.")

        if exam_mode is None:
            validation_errors.append("Please select an examination mode.")

        required_fields = ["total_candidates"]

        if exam_mode == "CBT":
            required_fields += [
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
            ]

        elif exam_mode == "Offline":
            required_fields += [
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
            ]

        for field in required_fields:
            if input_data.get(field) is None:
                validation_errors.append(
                    f"Please enter: {field.replace('_', ' ').title()}."
                )

        if validation_errors:
            for message in validation_errors:
                st.error(message)

        else:
            if exam_mode == "CBT":
                if input_data["failed_login_attempts"] > input_data["total_login_attempts"]:
                    validation_errors.append(
                        "Failed login attempts cannot exceed total login attempts."
                    )

                if input_data["unauthorized_login_attempts"] > input_data["total_login_attempts"]:
                    validation_errors.append(
                        "Unauthorized login attempts cannot exceed total login attempts."
                    )

            elif exam_mode == "Offline":
                if input_data["missing_packets"] > input_data["total_packets_received"]:
                    validation_errors.append(
                        "Missing packets cannot exceed total packets received."
                    )

                if input_data["total_papers_received"] > input_data["total_papers_dispatched"]:
                    validation_errors.append(
                        "Total papers received cannot exceed total papers dispatched."
                    )

                if input_data["total_papers_dispatched"] > input_data["total_papers_printed"]:
                    validation_errors.append(
                        "Total papers dispatched cannot exceed total papers printed."
                    )

            if validation_errors:
                for message in validation_errors:
                    st.error(message)

            else:
                with st.spinner("Assessing examination security indicators..."):
                    prediction = predict_exam_risk(input_data)

                st.session_state.prediction_result = prediction
                st.session_state.submitted_input = input_data.copy()

    except Exception as error:
        st.session_state.prediction_result = None
        st.session_state.submitted_input = None
        st.error(f"Prediction error: {error}")
        st.info(
            "Check that both trained Logistic Regression model files exist "
            "inside the project's models folder and that src/predict_risk.py "
            "contains predict_exam_risk()."
        )


# ------------------------- DISPLAY RESULTS -------------------

if st.session_state.prediction_result is not None:
    result = st.session_state.prediction_result
    data = st.session_state.submitted_input or {}

    risk = result.get("risk_class", "Not available")
    risk_confidence = result.get("risk_confidence")
    action_required = result.get("action_required", "Not available")
    action_confidence = result.get("action_confidence")

    observations = safe_list(
        result.get("observations"),
        "No additional observations were returned by the prediction module.",
    )
    recommendations = safe_list(
        result.get("recommendations"),
        "No additional recommendations were returned by the prediction module.",
    )

    st.divider()
    st.markdown(
        '<div class="section-heading">MODEL PREDICTION</div>',
        unsafe_allow_html=True,
    )

    color = risk_color(risk)
    st.markdown(
        f"""
        <div style="
            background: #ffffff;
            border: 2px solid {color};
            box-shadow: 0 10px 25px {color}22;
            border-radius: 18px;
            padding: 26px;
            text-align: center;
            margin-top: 14px;
        ">
            <div style="font-size:13px; color:#64748b; font-weight:600; text-transform:uppercase; letter-spacing:0.5px;">
                Predicted Examination Security Risk
            </div>
            <div style="font-size:44px; font-weight:900; color:{color}; margin: 4px 0;">
                {escape(str(risk)).upper()}
            </div>
            <div style="font-size:13px; color:#64748b;">
                Model score: <strong style="color:#0f172a;">{escape(score_as_percent(risk_confidence))}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    action_color = "#ef4444" if str(action_required).lower() == "yes" else "#10b981"
    action_columns = st.columns(2)

    with action_columns[0]:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Action Recommendation</div>
                <div class="result-value" style="color:{action_color};">
                    {escape(str(action_required)).upper()}
                </div>
                <div class="small-note">
                    Model score: {escape(score_as_percent(action_confidence))}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with action_columns[1]:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Examination Mode</div>
                <div class="result-value">
                    {escape(str(data.get("exam_mode", "N/A")))}
                </div>
                <div class="small-note">Selected assessment mode</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="section-heading">Risk Class Scores</div>',
        unsafe_allow_html=True,
    )
    risk_scores = result.get("risk_scores") or {}
    score_columns = st.columns(3)

    for column, category in zip(score_columns, RISK_CLASSES):
        with column:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">{category} Risk</div>
                    <div class="result-value">
                        {escape(score_as_percent(risk_scores.get(category)))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="section-heading">Action Recommendation Scores</div>',
        unsafe_allow_html=True,
    )
    action_scores = result.get("action_scores") or {}
    action_score_columns = st.columns(2)

    for column, category in zip(action_score_columns, ["No", "Yes"]):
        with column:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Action: {category}</div>
                    <div class="result-value">
                        {escape(score_as_percent(action_scores.get(category)))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="section-heading">Examination Summary</div>',
        unsafe_allow_html=True,
    )
    summary1, summary2, summary3 = st.columns(3)
    summary1.metric("Examination Type", data.get("exam_type", "N/A"))
    summary2.metric("Examination Mode", data.get("exam_mode", "N/A"))
    summary3.metric(
        "Total Candidates",
        f'{int(data.get("total_candidates", 0)):,}',
    )

    st.markdown(
        '<div class="section-heading">Security Observations</div>',
        unsafe_allow_html=True,
    )
    for observation in observations:
        st.warning(observation)

    st.markdown(
        '<div class="section-heading">Security Recommendations</div>',
        unsafe_allow_html=True,
    )
    for recommendation in recommendations:
        st.info(recommendation)

    with st.expander("View Complete Examination Input Details"):
        details = pd.DataFrame(
            [
                [field.replace("_", " ").title(), display_value(value)]
                for field, value in data.items()
            ],
            columns=["Feature", "Entered Value"],
        )
        st.dataframe(details, use_container_width=True, hide_index=True)

    st.markdown(
        '<div class="section-heading">Download Assessment Report</div>',
        unsafe_allow_html=True,
    )

    try:
        pdf_bytes = create_pdf_report(data, result)
        st.download_button(
            label="📄 Download PDF Assessment Report",
            data=pdf_bytes,
            file_name="EXAMGUARD_Assessment_Report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    except Exception as error:
        st.error(f"PDF generation error: {error}")

    st.caption(
        "Important: EXAMGUARD is an academic prototype trained on a synthetic "
        "dataset. Model scores reflect patterns learned from that dataset; "
        "they are not verified real-world leak probabilities or proof of a leak. "
        "The action recommendation is advisory and requires human review."
    )


# ------------------------- FOOTER ----------------------------

st.markdown(
    f"""
    <div class="footer-container">
        <div style="font-size: 15px; font-weight: 800; letter-spacing: 0.5px; margin-bottom: 4px;">{PROJECT_NAME} | {PROJECT_TITLE}</div>
        <div style="font-size: 13px; color: #cbd5e1; margin-bottom: 8px;">Designed & Developed by <b>{DEVELOPER_NAME}</b></div>
        <div style="font-size: 12px;">
            <a href="{LINKEDIN_URL}" target="_blank" style="color: #60a5fa; text-decoration: none; font-weight: 700;">🔗 Connect on LinkedIn</a> |
            <span style="color: #94a3b8;">Academic Prototype Security System</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
