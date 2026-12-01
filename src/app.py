import shap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import json
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CareGuard AI | Healthcare Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SRC_DIR = Path(__file__).resolve().parent

MODEL_PATH = NOTEBOOKS_DIR / "CareGuard_AI_Random_Forest_Model.pkl"
PREPROCESSOR_PATH = NOTEBOOKS_DIR / "CareGuard_AI_Preprocessor.pkl"
CONFIG_PATH = NOTEBOOKS_DIR / "CareGuard_AI_Model_Configuration.json"
CSS_PATH = SRC_DIR / "style.css"



# =====================================================
# PATIENT FEATURE EXTRACTION
# =====================================================


def extract_patient_features(raw_data, expected_features):

    required_columns = ["Time", "Parameter", "Value"]

    missing_columns = [
        col for col in required_columns
        if col not in raw_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data = raw_data[required_columns].copy()

    # Clean parameter names and values
    data["Parameter"] = data["Parameter"].astype(str).str.strip()
    data["Value"] = pd.to_numeric(
        data["Value"], errors="coerce"
    )

    # PhysioNet uses -1 as a missing-value marker
    data["Value"] = data["Value"].replace(-1, np.nan)

    # Convert HH:MM into elapsed minutes
    time_parts = data["Time"].astype(str).str.extract(
        r"^\s*(\d+):([0-5]\d)\s*$"
    )

    if time_parts.isnull().any().any():
        raise ValueError(
            "Invalid Time format. Expected HH:MM, such as 01:20."
        )

    hours = time_parts[0].astype(int)
    minutes = time_parts[1].astype(int)

    data["Elapsed_Minutes"] = hours * 60 + minutes

    # Keep observations from the first 24 hours
    data = data[
        data["Elapsed_Minutes"] <= 1440
    ].copy()

    if data.empty:
        raise ValueError(
            "No observations found within the first 24 hours."
        )

    # Calculate statistics for each clinical parameter
    aggregated = (
        data.groupby("Parameter")["Value"]
        .agg(["mean", "min", "max", "std"])
    )

    feature_values = {}

    for parameter, row in aggregated.iterrows():

        for statistic in ["mean", "min", "max", "std"]:

            feature_name = f"{parameter}_{statistic}"

            feature_values[feature_name] = row[statistic]

    # Create one patient feature row
    features = pd.DataFrame([feature_values])

    # Match the exact 152 model input columns and their order
    features = features.reindex(
        columns=expected_features
    )

    return features


# =====================================================
# 3. LOAD CUSTOM CSS
# =====================================================

if CSS_PATH.exists():
    with open(CSS_PATH, "r", encoding="utf-8") as file:
        st.markdown(
            f"<style>{file.read()}</style>",
            unsafe_allow_html=True
        )
else:
    st.error("style.css was not found inside the src folder.")

# =====================================================
# 4. LOAD TRAINED MODEL AND PREPROCESSOR
# =====================================================

@st.cache_resource
def load_model_artifacts():

    model = joblib.load(MODEL_PATH)

    preprocessor = joblib.load(PREPROCESSOR_PATH)

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        configuration = json.load(file)

    return model, preprocessor, configuration


try:
    model, preprocessor, configuration = load_model_artifacts()
    model_loaded = True
    model_error = None

except Exception as error:
    model_loaded = False
    model_error = str(error)

# =====================================================
# 5. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 12px 0 25px 0;">
            <h2 style="color:#2563eb; margin-bottom:0;">
                🏥 CareGuard AI
            </h2>
            <p style="color:#718096; font-size:13px;">
                ICU Risk Assessment Platform
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Navigation")

    page = st.radio(
        "Go to",
        [
            "Dashboard",
            "Patient Assessment",
            "Risk Prediction",
            "Explainability",
            "Batch Prediction",
            "Prediction History",
            "About Model"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown(
        """
        <div style="font-size:12px; color:#718096;">
            <b>CareGuard AI</b><br>
            Academic Research Prototype<br>
            Version 1.0
        </div>
        """,
        unsafe_allow_html=True
    )

# =====================================================
# 6. DASHBOARD HEADER
# =====================================================


if page == "Dashboard":

    # Load actual prediction records
    PREDICTIONS_PATH = (
        NOTEBOOKS_DIR / "CareGuard_AI_100_Patient_Predictions.csv"
    )

    st.markdown(
        """
        <div class="cg-header">
            <h1>Welcome to CareGuard AI</h1>
            <p>
                ICU In-Hospital Mortality Risk Assessment<br>
                First 24-hour clinical data analysis
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if not PREDICTIONS_PATH.exists():
        st.error("Patient prediction CSV was not found.")
        st.stop()

    predictions_df = pd.read_csv(PREDICTIONS_PATH)

    # Calculate dashboard metrics
    total_patients = len(predictions_df)

    died_count = (
        predictions_df["Predicted_Outcome"] == "Died"
    ).sum()

    survived_count = (
        predictions_df["Predicted_Outcome"] == "Survived"
    ).sum()

    average_probability = (
        predictions_df["Mortality_Probability"].mean() * 100
    )

    threshold = float(
        configuration.get("prediction_threshold", 0.25)
    )

    at_or_above_threshold = (
        predictions_df["Mortality_Probability"] >= threshold
    ).sum()

    # Dashboard metric cards
    st.markdown("### Patient Prediction Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Predictions", total_patients)
    col2.metric("Predicted Died", int(died_count))
    col3.metric("Predicted Survived", int(survived_count))
    col4.metric(
        "Average Mortality Probability",
        f"{average_probability:.2f}%"
    )

    st.caption(
        "These figures describe the existing 100-patient prediction "
        "sample, not live hospital admissions."
    )

    st.divider()

    # Charts
    st.markdown("### Prediction Analytics")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        st.markdown("#### Predicted Outcome Distribution")

        outcome_data = pd.DataFrame({
            "Predicted Outcome": ["Died", "Survived"],
            "Patients": [int(died_count), int(survived_count)]
        })

        st.bar_chart(
            outcome_data.set_index("Predicted Outcome"),
            y="Patients"
        )

    with chart_col2:

        st.markdown("#### Mortality Probability Distribution")

        probability_bins = pd.cut(
            predictions_df["Mortality_Probability"],
            bins=[
                0, 0.1, 0.2, 0.3, 0.4,
                0.5, 0.6, 0.7, 0.8, 0.9, 1.0
            ],
            labels=[
                "0–10%", "10–20%", "20–30%", "30–40%",
                "40–50%", "50–60%", "60–70%", "70–80%",
                "80–90%", "90–100%"
            ],
            include_lowest=True
        )

        probability_distribution = (
            probability_bins.value_counts(sort=False)
        )

        st.bar_chart(
            probability_distribution,
            y_label="Number of Patients"
        )

    st.divider()

    # Threshold overview
    st.markdown("### Model Threshold Analysis")

    threshold_col1, threshold_col2 = st.columns(2)

    with threshold_col1:
        st.metric(
            "Configured Prediction Threshold",
            f"{threshold * 100:.0f}%"
        )

    with threshold_col2:
        st.metric(
            "Predictions At or Above Threshold",
            int(at_or_above_threshold)
        )

    st.caption(
        "The threshold is the model's configured classification "
        "cutoff. It is not a clinically validated risk category."
    )

    st.divider()

    # Patient prediction table
    st.markdown("### Patient Prediction Records")

    search_value = st.text_input(
        "Search Patient Index",
        placeholder="Enter patient index..."
    )

    outcome_filter = st.selectbox(
        "Filter by Predicted Outcome",
        ["All", "Died", "Survived"]
    )

    display_df = predictions_df.copy()

    if outcome_filter != "All":
        display_df = display_df[
            display_df["Predicted_Outcome"] == outcome_filter
        ]

    if search_value.strip():
        display_df = display_df[
            display_df["Patient_Index"].astype(str).str.contains(
                search_value.strip(),
                case=False,
                na=False
            )
        ]

    display_df["Mortality_Probability"] = (
        display_df["Mortality_Probability"] * 100
    ).round(2).astype(str) + "%"

    st.dataframe(
        display_df.sort_values(
            "Patient_Index"
        ),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Displaying {len(display_df)} of {total_patients} prediction records."
    )

    st.info(
        "Research prototype only. These predictions must not be "
        "used for real patient-care decisions."
    )




elif page == "Patient Assessment":

    st.title("Patient Assessment")

    st.markdown(
        "Upload an individual patient's ICU observations "
        "to prepare their first 24-hour clinical features."
    )

    st.divider()

    st.subheader("Upload Patient Data")

    uploaded_file = st.file_uploader(
        "Choose a patient file",
        type=["txt", "csv"],
        help="Upload an original PhysioNet patient file.",
        key="patient_upload"
    )

    if uploaded_file is not None:

        try:
            raw_data = pd.read_csv(uploaded_file)

            st.success("Patient file uploaded successfully.")

            st.markdown("### Uploaded Data Preview")

            st.dataframe(
                raw_data.head(15),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### Extract First 24-Hour Features")

            if st.button(
                "Extract Patient Features",
                type="primary"
            ):

                expected_features = list(
                    preprocessor.feature_names_in_
                )

                patient_features = extract_patient_features(
                    raw_data,
                    expected_features
                )

                st.session_state["patient_features"] = (
                    patient_features
                )

                # Clear any previous prediction
                st.session_state.pop(
                    "patient_prediction", None
                )

                st.success(
                    "First 24-hour patient features extracted successfully."
                )

        except Exception as e:

            st.error(
                f"Unable to process the uploaded patient file: {e}"
            )

    else:

        st.info(
            "Upload a patient .txt or .csv file to begin assessment."
        )

    # Display extracted features independently of the extraction button
    if "patient_features" in st.session_state:

        patient_features = st.session_state["patient_features"]

        st.divider()

        st.markdown("### Extracted Patient Features")

        st.write(
            "Number of model input features:",
            len(patient_features.columns)
        )

        st.dataframe(
            patient_features.T.rename(
                columns={0: "Feature Value"}
            ),
            use_container_width=True
        )

        st.divider()

        st.markdown("### Individual Patient Risk Prediction")

        if st.button(
            "Predict Mortality Risk",
            type="primary"
        ):

            try:

                patient_features = st.session_state[
                    "patient_features"
                ]

                processed_patient = preprocessor.transform(
                    patient_features
                )
                mortality_probability = model.predict_proba(
                    processed_patient
                )[0][1]


                threshold = float(
                    configuration.get(
                        "prediction_threshold", 0.25
                    )
                )

                predicted_outcome = (
                    "Died"
                    if mortality_probability >= threshold
                    else "Survived"
                )

                st.session_state["patient_prediction"] = {
                    "probability": float(mortality_probability),
                    "outcome": predicted_outcome,
                    "threshold": threshold
                }

            except Exception as e:

                st.error(
                    f"Prediction failed: {e}"
                )

        # Display prediction after button click
        if "patient_prediction" in st.session_state:

            prediction = st.session_state["patient_prediction"]

            probability = prediction["probability"]

            st.markdown("#### Prediction Result")

            col1, col2 = st.columns(2)

            col1.metric(
                "Mortality Probability",
                f"{probability * 100:.2f}%"
            )

            col2.metric(
                "Model Predicted Outcome",
                prediction["outcome"]
            )

            st.progress(
                probability,
                text="Model-estimated mortality probability"
            )

            st.caption(
                f"Classification threshold: "
                f"{prediction['threshold'] * 100:.0f}%"
            )

            st.warning(
                "Research prototype only. This model is not "
                "clinically validated and must not be used "
                "to make real patient-care decisions."
            )
            
            st.divider()

            st.markdown("### SHAP-Based Patient Explanation")

            st.write(
                "Understand which clinical features influenced "
                "the model's mortality prediction."
            )

            if st.button(
                "Generate SHAP Explanation",
                type="primary"
            ):

                try:

                    # Prepare the patient's processed features
                    patient_features = st.session_state[
                        "patient_features"
                    ]

                    processed_patient = preprocessor.transform(
                        patient_features
                    )

                    # Convert sparse data to dense if necessary
                    if hasattr(processed_patient, "toarray"):
                        processed_patient = processed_patient.toarray()

                    # Create SHAP explainer
                    explainer = shap.TreeExplainer(model)

                    shap_values = explainer.shap_values(
                        processed_patient
                    )

                    # Identify the class representing Died (class 1)
                    class_index = list(model.classes_).index(1)

                    # Handle different SHAP output formats
                    if isinstance(shap_values, list):

                        patient_shap_values = np.asarray(
                            shap_values[class_index]
                        )[0]

                    else:

                        shap_array = np.asarray(shap_values)

                        if shap_array.ndim == 3:

                            if shap_array.shape[-1] == len(model.classes_):

                                patient_shap_values = (
                                    shap_array[0, :, class_index]
                                )

                            elif shap_array.shape[0] == len(model.classes_):

                                patient_shap_values = (
                                    shap_array[class_index, 0, :]
                                )

                            else:
                                raise ValueError(
                                    "Unexpected SHAP output dimensions."
                                )

                        elif shap_array.ndim == 2:

                            patient_shap_values = shap_array[0]

                        else:
                            raise ValueError(
                                "Unsupported SHAP output format."
                            )

                    # Get names of the 156 processed features
                    feature_names = (
                        preprocessor.get_feature_names_out()
                    )

                    if len(feature_names) != len(patient_shap_values):
                        raise ValueError(
                            "SHAP values and feature names do not match."
                        )

                    # Create explanation table
                    explanation_df = pd.DataFrame({
                        "Feature": feature_names,
                        "SHAP Value": patient_shap_values
                    })

                    explanation_df["Absolute Impact"] = (
                        explanation_df["SHAP Value"].abs()
                    )

                    explanation_df["Direction"] = np.where(
                        explanation_df["SHAP Value"] > 0,
                        "Increases predicted mortality",
                        "Decreases predicted mortality"
                    )

                    top_features = (
                        explanation_df
                        .sort_values(
                            "Absolute Impact",
                            ascending=False
                        )
                        .head(10)
                        .copy()
                    )

                    st.session_state["patient_shap_results"] = (
                        top_features
                    )

                    st.success(
                        "SHAP explanation generated successfully."
                    )

                except Exception as e:

                    st.error(
                        f"SHAP explanation failed: {e}"
                    )

            # Display saved SHAP explanation
            if "patient_shap_results" in st.session_state:

                top_features = st.session_state[
                    "patient_shap_results"
                ]

                st.markdown("#### Top 10 Influential Features")

                st.dataframe(
                    top_features[
                        ["Feature", "SHAP Value", "Direction"]
                    ].round({"SHAP Value": 6}),
                    use_container_width=True,
                    hide_index=True
                )
                                # Automatically summarize the strongest SHAP contributions

                st.markdown("#### Automatic Patient Explanation")

                positive_features = top_features[
                    top_features["SHAP Value"] > 0
                ]

                negative_features = top_features[
                    top_features["SHAP Value"] < 0
                ]

                if not positive_features.empty:

                    strongest_positive = positive_features.loc[
                        positive_features["SHAP Value"].idxmax()
                    ]

                    positive_name = (
                        strongest_positive["Feature"]
                        .replace("numerical__", "")
                    )

                    st.write(
                        f"**Strongest factor pushing the prediction "
                        f"towards Died:** {positive_name} "
                        f"(SHAP value: "
                        f"{strongest_positive['SHAP Value']:.6f})"
                    )

                if not negative_features.empty:

                    strongest_negative = negative_features.loc[
                        negative_features["SHAP Value"].idxmin()
                    ]

                    negative_name = (
                        strongest_negative["Feature"]
                        .replace("numerical__", "")
                    )

                    st.write(
                        f"**Strongest factor pushing the prediction "
                        f"towards Survived:** {negative_name} "
                        f"(SHAP value: "
                        f"{strongest_negative['SHAP Value']:.6f})"
                    )

                st.caption(
                    "This interpretation describes the model's "
                    "feature contributions. It is not a clinical "
                    "assessment or a causal explanation."
                )

                st.markdown("#### Feature Contribution Chart")

                chart_data = top_features.sort_values(
                    "SHAP Value",
                    ascending=True
                )

                fig, ax = plt.subplots(figsize=(10, 6))

                ax.barh(
                    chart_data["Feature"],
                    chart_data["SHAP Value"]
                )

                ax.axvline(
                    x=0,
                    linewidth=1
                )

                ax.set_xlabel("SHAP Contribution")
                ax.set_ylabel("Clinical Features")
                ax.set_title(
                    "Top 10 Features Influencing Mortality Prediction"
                )

                fig.tight_layout()

                st.pyplot(fig)

                plt.close(fig)

                st.caption(
                    "Positive SHAP values push the model output "
                    "towards the Died class. Negative values push "
                    "it towards the Survived class. These are model "
                    "explanations, not proof of clinical causation."
                )


elif page == "Risk Prediction":

    st.title("Risk Prediction")
    st.info("Individual mortality prediction will be developed next.")

elif page == "Explainability":

    st.title("Model Explainability")
    st.info("SHAP-based patient explanations will be developed next.")

elif page == "Batch Prediction":

    st.title("Batch Prediction")
    st.info("CSV upload and batch prediction will be developed next.")

elif page == "Prediction History":

    st.title("Prediction History")
    st.info("Prediction history will be developed next.")

elif page == "About Model":

    st.title("About the Machine Learning Model")

    st.markdown(
        """
        ### Random Forest Classifier

        - Number of estimators: 300
        - Training samples: 3,200
        - Testing samples: 800
        - Prediction threshold: 0.25
        - Prediction window: First 24 hours after ICU admission

        ### Preprocessing

        - Numerical missing-value imputation using median
        - Numerical feature scaling
        - Categorical missing-value imputation
        - One-hot encoding
        """
    )

    if model_loaded:
        st.success("Model artifacts are available.")
    else:
        st.error("Model artifacts could not be loaded.")
        st.code(model_error)

# =====================================================
# 11. FOOTER
# =====================================================

st.markdown(
    """
    <div class="cg-footer">
        CareGuard AI | Academic Machine Learning Project |
        Research Use Only
    </div>
    """,
    unsafe_allow_html=True
)
