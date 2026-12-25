
import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import shap
import matplotlib.pyplot as plt
from scipy.sparse import load_npz

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI-Based Network Intrusion Detection System",
    page_icon="🛡️",
    layout="wide"
)

# --------------------------------------------------
# LOAD SAVED RESOURCES
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("reports/random_forest_model.joblib")


@st.cache_data
def load_test_data():
    X_test = load_npz("data/processed/X_test.npz")
    return X_test


@st.cache_data
def load_feature_names():
    df = pd.read_csv("data/processed/feature_names.csv")
    return df.iloc[:, 0].astype(str).tolist()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard Section",
    [
        "Home",
        "Model Performance",
        "Concept Drift",
        "Explainable AI",
        "Interactive Prediction"
    ]
)

# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.title("🛡️ AI-Based Network Intrusion Detection System")

    st.subheader(
        "Drift-Aware and Explainable AI-Based Network Intrusion Detection"
    )

    st.write(
        "This dashboard presents network intrusion detection results, "
        "adaptive learning performance, concept drift monitoring, "
        "and SHAP-based model explainability."
    )

    st.divider()

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset", "UNSW-NB15")
    col2.metric("Features", "194")
    col3.metric("Detection Type", "Binary Classification")

    st.subheader("Project Objectives")

    st.markdown(
        """
        - Detect malicious network traffic.
        - Compare machine learning models.
        - Detect changes in network traffic patterns.
        - Adapt the model when concept drift occurs.
        - Explain predictions using SHAP.
        """
    )

    st.info(
        "This dashboard displays saved experimental results. "
        "Live network monitoring is not implemented."
    )

# --------------------------------------------------
# MODEL PERFORMANCE PAGE
# --------------------------------------------------

elif page == "Model Performance":

    st.header("Model Performance Comparison")

    file_path = "reports/model_comparison.csv"

    if os.path.exists(file_path):

        results = pd.read_csv(file_path)

        st.subheader("Baseline Model Comparison")

        st.dataframe(results, use_container_width=True)

        adaptive_path = "reports/adaptive_model_comparison.csv"

        if os.path.exists(adaptive_path):

            st.subheader("Adaptive Learning Comparison")

            adaptive_results = pd.read_csv(adaptive_path)

            st.dataframe(
                adaptive_results,
                use_container_width=True
            )

        else:
            st.warning("Adaptive comparison file not found.")

    else:
        st.error("Model comparison file not found.")

# --------------------------------------------------
# CONCEPT DRIFT PAGE
# --------------------------------------------------

elif page == "Concept Drift":

    st.header("Concept Drift Monitoring")

    drift_file = "reports/adaptive_drift_locations.csv"

    if os.path.exists(drift_file):

        drift_data = pd.read_csv(drift_file)

        st.subheader("Detected Drift Locations")

        st.dataframe(drift_data, use_container_width=True)

        st.metric(
            "Number of Drift Detections",
            len(drift_data)
        )

    else:
        st.warning("Drift detection results not found.")

    graph_path = "reports/adaptive_drift_visualization.png"

    if os.path.exists(graph_path):

        st.subheader("Drift Detection Visualization")

        st.image(
            graph_path,
            caption="Adaptive learning and detected drift points",
            use_container_width=True
        )

# --------------------------------------------------
# EXPLAINABLE AI PAGE
# --------------------------------------------------

elif page == "Explainable AI":

    st.header("SHAP-Based Explainable AI")

    importance_path = "reports/shap/shap_feature_importance.png"

    if os.path.exists(importance_path):

        st.subheader("Global Feature Importance")

        st.image(
            importance_path,
            use_container_width=True
        )

    summary_path = "reports/shap/shap_summary_plot.png"

    if os.path.exists(summary_path):

        st.subheader("SHAP Summary Plot")

        st.image(
            summary_path,
            use_container_width=True
        )

    individual_path = "reports/shap/individual/shap_waterfall.png"

    if os.path.exists(individual_path):

        st.subheader("Individual Prediction Explanation")

        st.image(
            individual_path,
            use_container_width=True
        )

    force_path = "reports/shap/individual/shap_force_plot.png"

    if os.path.exists(force_path):

        st.image(
            force_path,
            use_container_width=True
        )

    details_path = "reports/shap/individual/prediction_details.csv"

    if os.path.exists(details_path):

        st.subheader("Prediction Details")

        details = pd.read_csv(details_path)

        st.dataframe(details, use_container_width=True)

# --------------------------------------------------
# INTERACTIVE PREDICTION PAGE
# --------------------------------------------------

elif page == "Interactive Prediction":

    st.header("🔍 Interactive Network Intrusion Prediction")

    st.write(
        "Select a record from the UNSW-NB15 test dataset. "
        "The trained Random Forest model will classify the record."
    )

    st.info(
        "Demonstration mode: predictions use preprocessed test records. "
        "This is not live network traffic."
    )

    try:

        model = load_model()
        X_test = load_test_data()
        feature_names = load_feature_names()

        st.success("Random Forest model and test data loaded successfully.")

        st.subheader("Select a Network Record")

        record_index = st.number_input(
            "Test record index",
            min_value=0,
            max_value=X_test.shape[0] - 1,
            value=243,
            step=1
        )

        if st.button("Analyze Network Record", type="primary"):

            row = X_test[int(record_index)]

            prediction = model.predict(row)[0]

            probabilities = model.predict_proba(row)[0]

            normal_probability = float(probabilities[0])
            attack_probability = float(probabilities[1])

            st.session_state["prediction_result"] = {
                "index": int(record_index),
                "prediction": int(prediction),
                "normal_probability": normal_probability,
                "attack_probability": attack_probability
            }

            st.session_state.pop("individual_shap_data", None)

        result = st.session_state.get("prediction_result")

        if result is not None and result["index"] == int(record_index):

            st.divider()

            st.subheader("Prediction Result")

            col1, col2, col3 = st.columns(3)

            if result["prediction"] == 1:

                col1.metric("Prediction", "ATTACK")
                st.error("⚠️ Malicious network traffic detected.")

            else:

                col1.metric("Prediction", "NORMAL")
                st.success("✅ Normal network traffic detected.")

            col2.metric(
                "Normal Probability",
                f"{result['normal_probability'] * 100:.2f}%"
            )

            col3.metric(
                "Attack Probability",
                f"{result['attack_probability'] * 100:.2f}%"
            )

            st.subheader("Prediction Confidence")

            probability_data = pd.DataFrame(
                {
                    "Class": ["Normal", "Attack"],
                    "Probability (%)": [
                        result["normal_probability"] * 100,
                        result["attack_probability"] * 100
                    ]
                }
            )

            st.bar_chart(
                probability_data.set_index("Class")
            )

            st.divider()

            st.subheader("Individual SHAP Explanation")

            if st.button("Generate SHAP Explanation"):

                with st.spinner("Calculating SHAP values..."):

                    row = X_test[int(record_index)]
                    row_dense = row.toarray()

                    explainer = shap.TreeExplainer(model)

                    shap_values = explainer.shap_values(row_dense)

                    if isinstance(shap_values, list):

                        attack_shap_values = np.asarray(
                            shap_values[1]
                        )[0]

                    else:

                        shap_array = np.asarray(shap_values)

                        if shap_array.ndim == 3:

                            attack_shap_values = shap_array[0, :, 1]

                        elif shap_array.ndim == 2:

                            attack_shap_values = shap_array[0]

                        else:

                            raise ValueError(
                                "Unexpected SHAP output shape: "
                                + str(shap_array.shape)
                            )

                    importance = pd.DataFrame(
                        {
                            "Feature": feature_names,
                            "SHAP Value": attack_shap_values
                        }
                    )

                    importance["Absolute SHAP"] = (
                        importance["SHAP Value"].abs()
                    )

                    importance = importance.sort_values(
                        "Absolute SHAP",
                        ascending=False
                    ).head(15)

                    st.session_state["individual_shap_data"] = importance

            shap_data = st.session_state.get("individual_shap_data")

            if shap_data is not None:

                st.write(
                    "Top 15 features influencing the Attack-class prediction:"
                )

                st.dataframe(
                    shap_data,
                    use_container_width=True
                )

                chart_data = shap_data.set_index("Feature")[
                    ["SHAP Value"]
                ]

                st.bar_chart(chart_data)

                st.caption(
                    "Positive SHAP values push the model output toward "
                    "the Attack class; negative values push it toward "
                    "the Normal class."
                )

    except FileNotFoundError as error:

        st.error(
            "A required model or data file was not found: "
            + str(error)
        )

    except Exception as error:

        st.error("An error occurred: " + str(error))

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Final Year Project | Drift-Aware and Explainable AI-Based NIDS"
)
