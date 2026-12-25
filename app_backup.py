
import streamlit as st
import pandas as pd
import os

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI-Based Network Intrusion Detection System",
    page_icon="🛡️",
    layout="wide"
)

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("🛡️ AI-Based Network Intrusion Detection System")

st.markdown(
    """
    ### Drift-Aware and Explainable AI-Based Network Intrusion Detection

    This dashboard presents network intrusion detection results,
    adaptive learning performance, concept drift monitoring,
    and SHAP-based model explainability.
    """
)

st.divider()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard Section",
    [
        "Home",
        "Model Performance",
        "Concept Drift",
        "Explainable AI"
    ]
)

# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset", "UNSW-NB15")
    col2.metric("Features", "194")
    col3.metric("Detection Type", "Binary + Multiclass planned")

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
        "This dashboard currently displays saved experimental "
        "results. Live network monitoring is not implemented."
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

        st.dataframe(
            results,
            use_container_width=True
        )

        st.subheader("Adaptive Learning Comparison")

        adaptive_path = "reports/adaptive_model_comparison.csv"

        if os.path.exists(adaptive_path):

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

    st.subheader("ADWIN Drift Detection")

    drift_file = "reports/adaptive_drift_locations.csv"

    if os.path.exists(drift_file):

        drift_data = pd.read_csv(drift_file)

        st.write("Detected drift locations:")

        st.dataframe(
            drift_data,
            use_container_width=True
        )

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

    st.subheader("Global Feature Importance")

    importance_path = "reports/shap/shap_feature_importance.png"

    if os.path.exists(importance_path):

        st.image(
            importance_path,
            caption="Global SHAP Feature Importance",
            use_container_width=True
        )

    summary_path = "reports/shap/shap_summary_plot.png"

    if os.path.exists(summary_path):

        st.subheader("SHAP Summary Plot")

        st.image(
            summary_path,
            caption="SHAP Summary of Feature Contributions",
            use_container_width=True
        )

    st.divider()

    st.subheader("Individual Prediction Explanation")

    individual_path = "reports/shap/individual/shap_waterfall.png"

    if os.path.exists(individual_path):

        st.image(
            individual_path,
            caption="Individual SHAP Waterfall Explanation",
            use_container_width=True
        )

    force_path = "reports/shap/individual/shap_force_plot.png"

    if os.path.exists(force_path):

        st.image(
            force_path,
            caption="Individual SHAP Force Plot",
            use_container_width=True
        )

    details_path = "reports/shap/individual/prediction_details.csv"

    if os.path.exists(details_path):

        st.subheader("Prediction Details")

        details = pd.read_csv(details_path)

        st.dataframe(
            details,
            use_container_width=True
        )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Final Year Project | Drift-Aware and Explainable AI-Based NIDS"
)
