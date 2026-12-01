
import streamlit as st
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CareGuard AI | ICU Risk Assessment",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

MODEL_PATH = NOTEBOOKS_DIR / "CareGuard_AI_Random_Forest_Model.pkl"
PREPROCESSOR_PATH = NOTEBOOKS_DIR / "CareGuard_AI_Preprocessor.pkl"
CONFIG_PATH = NOTEBOOKS_DIR / "CareGuard_AI_Model_Configuration.json"

# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("CareGuard AI")
st.subheader("ICU In-Hospital Mortality Risk Assessment")

st.write(
    "An AI-powered research prototype for estimating "
    "in-hospital mortality risk using clinical information "
    "collected during the first 24 hours after ICU admission."
)

st.divider()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("CareGuard AI")
st.sidebar.caption("Clinical Risk Assessment Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Patient Assessment",
        "Batch Prediction",
        "About Model"
    ]
)

# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.header("Dashboard")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Selected Model", "Random Forest")

    with col2:
        st.metric("Number of Trees", "300")

    with col3:
        st.metric("Prediction Window", "24 Hours")

    st.divider()

    st.markdown("### Welcome to CareGuard AI")

    st.write(
        "Use the navigation panel to assess an individual patient, "
        "process a batch of patient records, or learn about the "
        "machine learning model."
    )

# --------------------------------------------------
# PATIENT ASSESSMENT
# --------------------------------------------------

elif page == "Patient Assessment":

    st.header("Patient Assessment")

    st.info(
        "The individual patient assessment form will be developed "
        "in the next stage."
    )

# --------------------------------------------------
# BATCH PREDICTION
# --------------------------------------------------

elif page == "Batch Prediction":

    st.header("Batch Prediction")

    st.info(
        "Batch CSV upload and prediction functionality will be "
        "developed in a later stage."
    )

# --------------------------------------------------
# ABOUT MODEL
# --------------------------------------------------

elif page == "About Model":

    st.header("About the Model")

    st.markdown("""
    **Project:** CareGuard AI

    **Algorithm:** Random Forest Classifier

    **Number of Trees:** 300

    **Training Samples:** 3,200

    **Testing Samples:** 800

    **Prediction Threshold:** 0.25

    **Prediction Window:** First 24 hours after ICU admission
    """)

    st.warning(
        "CareGuard AI is an academic research prototype. "
        "It is not validated for clinical use and must not be "
        "used to make real patient-care decisions."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "CareGuard AI | Academic Machine Learning Project | "
    "Research Use Only"
)
