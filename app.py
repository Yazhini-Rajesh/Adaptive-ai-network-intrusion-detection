
import os
import joblib
import shap
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from scipy.sparse import load_npz


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="AI-Based Network Intrusion Detection System",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AI-Based Network Intrusion Detection System")
st.caption(
    "Drift-Aware and Explainable AI-Based Network Intrusion Detection System"
)


# ---------------------------------------------------------
# FILE PATHS
# ---------------------------------------------------------

BINARY_MODEL_PATH = "reports/random_forest_model.joblib"
BINARY_TEST_PATH = "data/processed/X_test.npz"
FEATURE_NAMES_PATH = "data/processed/feature_names.csv"

MULTICLASS_MODEL_PATH = "reports/multiclass/xgboost_model.joblib"
MULTICLASS_TEST_PATH = "data/processed_multiclass/X_test.npz"
LABEL_ENCODER_PATH = "data/processed_multiclass/label_encoder.joblib"


# ---------------------------------------------------------
# CACHED LOADERS
# ---------------------------------------------------------

@st.cache_resource
def load_binary_model():
    return joblib.load(BINARY_MODEL_PATH)


@st.cache_data
def load_binary_test_data():
    return load_npz(BINARY_TEST_PATH)


@st.cache_data
def load_feature_names():
    df = pd.read_csv(FEATURE_NAMES_PATH)
    return df.iloc[:, 0].astype(str).tolist()


@st.cache_resource
def load_multiclass_model():
    return joblib.load(MULTICLASS_MODEL_PATH)


@st.cache_data
def load_multiclass_test_data():
    return load_npz(MULTICLASS_TEST_PATH)


@st.cache_resource
def load_label_encoder():
    return joblib.load(LABEL_ENCODER_PATH)


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def show_image(image_path, caption=None):
    if os.path.exists(image_path):
        st.image(image_path, caption=caption, use_container_width=True)
    else:
        st.info(f"Image not found: {image_path}")


def show_csv(csv_path):
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        st.dataframe(df, use_container_width=True)
    else:
        st.info(f"File not found: {csv_path}")


def get_shap_class_values(explainer, sample):
    """
    Extract SHAP values for the Attack class.
    Handles common SHAP output formats.
    """
    shap_values = explainer.shap_values(sample)

    if isinstance(shap_values, list):
        values = shap_values[1][0]
    else:
        values = np.asarray(shap_values)

        if values.ndim == 3:
            # Shape: samples x features x classes
            values = values[0, :, 1]
        elif values.ndim == 2:
            # Shape: samples x features
            values = values[0]
        else:
            raise ValueError(
                f"Unexpected SHAP output shape: {values.shape}"
            )

    expected_value = explainer.expected_value

    if isinstance(expected_value, (list, np.ndarray)):
        expected_value = np.asarray(expected_value).flatten()
        if len(expected_value) > 1:
            expected_value = expected_value[1]
        else:
            expected_value = expected_value[0]

    return np.asarray(values), float(expected_value)


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Home",
        "Model Performance",
        "Concept Drift",
        "Explainable AI",
        "Interactive Prediction"
    ]
)


# ---------------------------------------------------------
# HOME PAGE
# ---------------------------------------------------------

if page == "Home":

    st.header("Project Overview")

    st.write(
        """
        This project presents a machine-learning-based Network Intrusion
        Detection System (NIDS) designed to identify malicious network
        activity and provide explanations for its predictions.

        The system combines traditional machine learning, concept drift
        detection, adaptive learning, and Explainable AI.
        """
    )

    st.subheader("Project Objectives")

    st.markdown(
        """
        - Detect normal and malicious network traffic.
        - Classify network traffic into different attack categories.
        - Detect changes in network traffic patterns using ADWIN.
        - Demonstrate adaptive learning through model updates.
        - Explain model predictions using SHAP.
        - Present results through an interactive Streamlit dashboard.
        """
    )

    st.subheader("System Features")

    col1, col2 = st.columns(2)

    with col1:
        st.info("**Binary Classification**\n\nNormal traffic or Attack traffic")

        st.info("**Concept Drift Detection**\n\nADWIN-based drift monitoring")

        st.info("**Adaptive Learning**\n\nModel updates after drift detection")

    with col2:
        st.info("**Multiclass Classification**\n\nPrediction of attack categories")

        st.info("**Explainable AI**\n\nSHAP-based feature explanations")

        st.info("**Interactive Dashboard**\n\nVisual analysis and prediction")


# ---------------------------------------------------------
# MODEL PERFORMANCE PAGE
# ---------------------------------------------------------

elif page == "Model Performance":

    st.header("Model Performance Evaluation")

    st.write(
        "This section compares the performance of the binary "
        "classification models."
    )

    st.subheader("Model Comparison")

    show_csv("reports/model_comparison.csv")
    show_image(
        "reports/model_comparison.png",
        "Binary Classification Model Comparison"
    )

    st.divider()

    st.subheader("Logistic Regression")

    show_csv("reports/logistic_regression_metrics.csv")

    st.subheader("Random Forest")

    show_csv("reports/random_forest_metrics.csv")

    st.subheader("XGBoost")

    show_csv("reports/xgboost_metrics.csv")

    show_image(
        "reports/xgboost_confusion_matrix.png",
        "XGBoost Confusion Matrix"
    )

    st.divider()

    st.subheader("Adaptive Learning Performance")

    show_csv("reports/adaptive_model_comparison.csv")

    show_image(
        "reports/adaptive_model_comparison.png",
        "Baseline and Adaptive Model Comparison"
    )

    show_image(
        "reports/adaptive_confusion_matrix.png",
        "Adaptive Model Confusion Matrix"
    )

    st.caption(
        "Note: The adaptive model results use prequential evaluation "
        "(predict first, then update with the observed label). "
        "Compare evaluation protocols carefully when interpreting "
        "these results."
    )


# ---------------------------------------------------------
# CONCEPT DRIFT PAGE
# ---------------------------------------------------------

elif page == "Concept Drift":

    st.header("Concept Drift Detection")

    st.write(
        """
        Concept drift occurs when the statistical properties of network
        traffic change over time. A model trained on earlier traffic may
        become less effective when new traffic patterns appear.

        This project uses the ADWIN drift detection algorithm to monitor
        changes in the model's prediction error.
        """
    )

    st.subheader("ADWIN Drift Detection")

    show_image(
        "reports/adwin_drift_detection.png",
        "ADWIN Detection on a Controlled Synthetic Data Stream"
    )

    st.caption(
        "The ADWIN experiment shown above uses simulated error data. "
        "It demonstrates the drift detector's behaviour and is not "
        "a measurement from live network traffic."
    )

    st.divider()

    st.subheader("Adaptive Learning Drift Detection")

    show_image(
        "reports/adaptive_drift_visualization.png",
        "Adaptive Learning Drift Visualization"
    )

    st.subheader("Detected Drift Locations")

    show_csv("reports/adaptive_drift_locations.csv")

    st.write(
        """
        When drift is detected, the adaptive learning pipeline uses
        recent observations to update the model. This helps the model
        respond to changing data patterns.
        """
    )


# ---------------------------------------------------------
# EXPLAINABLE AI PAGE
# ---------------------------------------------------------

elif page == "Explainable AI":

    st.header("Explainable AI Using SHAP")

    st.write(
        """
        SHAP (SHapley Additive exPlanations) is used to understand
        how individual network traffic features influence the
        machine learning model's predictions.
        """
    )

    st.subheader("Global Feature Importance")

    show_image(
        "reports/shap/shap_feature_importance.png",
        "Global SHAP Feature Importance"
    )

    show_image(
        "reports/shap/shap_summary_plot.png",
        "SHAP Summary Plot"
    )

    show_csv("reports/shap/shap_feature_importance.csv")

    st.divider()

    st.subheader("Individual Prediction Explanation")

    show_image(
        "reports/shap/individual/shap_waterfall.png",
        "SHAP Waterfall Plot"
    )

    show_image(
        "reports/shap/individual/shap_force_plot.png",
        "SHAP Force Plot"
    )

    st.subheader("Individual Prediction Details")

    show_csv(
        "reports/shap/individual/prediction_details.csv"
    )

    show_csv(
        "reports/shap/individual/individual_shap_values.csv"
    )


# ---------------------------------------------------------
# INTERACTIVE PREDICTION PAGE
# ---------------------------------------------------------

elif page == "Interactive Prediction":

    st.header("Interactive Network Intrusion Prediction")

    st.write(
        """
        Select a preprocessed network record from the test dataset.
        The binary model predicts whether the record is Normal or Attack.
        The multiclass model independently predicts its traffic category.
        """
    )

    try:
        # Load binary model and data
        binary_model = load_binary_model()
        X_binary = load_binary_test_data()
        feature_names = load_feature_names()

        # Load multiclass model and its matching data
        multiclass_model = load_multiclass_model()
        X_multiclass = load_multiclass_test_data()
        label_encoder = load_label_encoder()

    except Exception as e:
        st.error("Unable to load the required model or dataset files.")
        st.exception(e)
        st.stop()

    # Check that the test records align
    if X_binary.shape[0] != X_multiclass.shape[0]:
        st.error(
            "The binary and multiclass test datasets have different "
            "numbers of records. Make sure both were created from the "
            "same official test split and in the same row order."
        )
        st.stop()

    if X_binary.shape[1] != len(feature_names):
        st.error(
            "The feature-name count does not match the binary test "
            "dataset. Check feature_names.csv."
        )
        st.stop()

    st.subheader("Select a Network Record")

    record_index = st.number_input(
        "Test record index",
        min_value=0,
        max_value=int(X_binary.shape[0] - 1),
        value=min(243, int(X_binary.shape[0] - 1)),
        step=1
    )

    analyze_button = st.button(
        "Analyze Network Record",
        type="primary"
    )

    if analyze_button:

        record_index = int(record_index)

        # Get the corresponding record from each dataset
        binary_record = X_binary[record_index]
        multiclass_record = X_multiclass[record_index]

        # -------------------------------------------------
        # BINARY PREDICTION
        # -------------------------------------------------

        st.divider()
        st.subheader("1. Binary Classification Result")

        binary_prediction = int(binary_model.predict(binary_record)[0])

        binary_probabilities = binary_model.predict_proba(
            binary_record
        )[0]

        normal_probability = float(binary_probabilities[0])
        attack_probability = float(binary_probabilities[1])

        if binary_prediction == 1:
            binary_label = "Attack"
            st.error("🚨 Binary Model Prediction: ATTACK")
        else:
            binary_label = "Normal"
            st.success("✅ Binary Model Prediction: NORMAL")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Normal Probability",
                f"{normal_probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Attack Probability",
                f"{attack_probability * 100:.2f}%"
            )

        probability_df = pd.DataFrame(
            {
                "Class": ["Normal", "Attack"],
                "Probability": [
                    normal_probability,
                    attack_probability
                ]
            }
        )

        st.bar_chart(
            probability_df.set_index("Class")
        )

        # -------------------------------------------------
        # MULTICLASS PREDICTION
        # -------------------------------------------------

        st.divider()
        st.subheader("2. Multiclass Attack Category Prediction")

        multiclass_prediction = int(
            multiclass_model.predict(multiclass_record)[0]
        )

        predicted_category = str(
            label_encoder.inverse_transform(
                np.array([multiclass_prediction])
            )[0]
        )

        multiclass_probabilities = multiclass_model.predict_proba(
            multiclass_record
        )[0]

        model_classes = np.asarray(
            multiclass_model.classes_,
            dtype=int
        )

        category_names = label_encoder.inverse_transform(
            model_classes
        )

        category_probability = float(
            np.max(multiclass_probabilities)
        )

        st.metric(
            "Predicted Traffic Category",
            predicted_category
        )

        st.metric(
            "Multiclass Model Confidence",
            f"{category_probability * 100:.2f}%"
        )

        category_probability_df = pd.DataFrame(
            {
                "Attack Category": category_names,
                "Probability": multiclass_probabilities
            }
        ).sort_values(
            by="Probability",
            ascending=False
        )

        st.write("Class probabilities:")

        st.dataframe(
            category_probability_df.assign(
                Probability=category_probability_df[
                    "Probability"
                ].map(lambda x: f"{x * 100:.2f}%")
            ),
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            category_probability_df.set_index(
                "Attack Category"
            )["Probability"]
        )

        if binary_label == "Normal" and predicted_category != "Normal":
            st.warning(
                "The binary model predicts Normal, while the "
                "multiclass model predicts a non-Normal category. "
                "These are independent models, so their predictions "
                "can disagree."
            )

        elif binary_label == "Attack" and predicted_category == "Normal":
            st.warning(
                "The binary model predicts Attack, while the "
                "multiclass model predicts Normal. These are "
                "independent models, so their predictions can disagree."
            )

        else:
            st.info(
                "The binary and multiclass predictions are consistent "
                "with each other for this record."
            )

        # -------------------------------------------------
        # SHAP EXPLANATION
        # -------------------------------------------------

        st.divider()
        st.subheader("3. Explainable AI - SHAP Explanation")

        st.write(
            """
            SHAP explains how the input features influence the binary
            Random Forest model's prediction for the Attack class.
            Positive SHAP values push the prediction towards Attack;
            negative values push it away from Attack.
            """
        )

        explain_button = st.button(
            "Generate SHAP Explanation"
        )

        if explain_button:

            with st.spinner("Generating SHAP explanation..."):

                try:
                    dense_record = binary_record.toarray()

                    explainer = shap.TreeExplainer(binary_model)

                    shap_values, base_value = get_shap_class_values(
                        explainer,
                        dense_record
                    )

                    if len(shap_values) != len(feature_names):
                        st.error(
                            "SHAP values and feature names have "
                            "different lengths."
                        )
                        st.stop()

                    shap_df = pd.DataFrame(
                        {
                            "Feature": feature_names,
                            "SHAP Value": shap_values
                        }
                    )

                    shap_df["Absolute SHAP Value"] = (
                        shap_df["SHAP Value"].abs()
                    )

                    shap_df = shap_df.sort_values(
                        by="Absolute SHAP Value",
                        ascending=False
                    )

                    st.subheader("Top 15 Influential Features")

                    st.dataframe(
                        shap_df.head(15),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("Feature Contribution Chart")

                    chart_df = shap_df.head(15).sort_values(
                        by="SHAP Value"
                    )

                    fig, ax = plt.subplots(figsize=(10, 6))

                    ax.barh(
                        chart_df["Feature"],
                        chart_df["SHAP Value"]
                    )

                    ax.set_xlabel("SHAP Value")
                    ax.set_ylabel("Feature")
                    ax.set_title(
                        "Top Feature Contributions to Attack Prediction"
                    )

                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                    st.subheader("SHAP Waterfall Explanation")

                    explanation = shap.Explanation(
                        values=shap_values,
                        base_values=base_value,
                        data=dense_record[0],
                        feature_names=feature_names
                    )

                    fig, ax = plt.subplots(figsize=(10, 7))

                    shap.plots.waterfall(
                        explanation,
                        max_display=15,
                        show=False
                    )

                    st.pyplot(plt.gcf())
                    plt.close("all")

                    st.success(
                        "SHAP explanation generated successfully."
                    )

                except Exception as e:
                    st.error("Unable to generate the SHAP explanation.")
                    st.exception(e)

        st.divider()

        st.caption(
            "Important: Interactive predictions use records from the "
            "preprocessed test datasets. This dashboard does not "
            "currently accept raw network traffic or perform live "
            "packet capture."
        )
