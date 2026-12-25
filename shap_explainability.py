
import os
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz


# --------------------------------------------------
# 1. CREATE OUTPUT FOLDER
# --------------------------------------------------

os.makedirs("reports/shap", exist_ok=True)

print("Loading Random Forest model...")

model = joblib.load(
    "reports/random_forest_model.joblib"
)

print("Random Forest model loaded successfully!")


# --------------------------------------------------
# 2. LOAD TEST DATA
# --------------------------------------------------

print("\nLoading test dataset...")

X_test = load_npz(
    "data/processed/X_test.npz"
)

feature_names_df = pd.read_csv(
    "data/processed/feature_names.csv"
)

feature_names = feature_names_df.iloc[:, 0].tolist()

print("Test data shape:", X_test.shape)
print("Number of feature names:", len(feature_names))


# --------------------------------------------------
# 3. SELECT A SAMPLE
# --------------------------------------------------

SAMPLE_SIZE = 500

np.random.seed(42)

sample_size = min(
    SAMPLE_SIZE,
    X_test.shape[0]
)

sample_indices = np.random.choice(
    X_test.shape[0],
    size=sample_size,
    replace=False
)

X_sample = X_test[sample_indices].toarray()

X_sample_df = pd.DataFrame(
    X_sample,
    columns=feature_names
)

print("\nSample selected successfully!")
print("Sample shape:", X_sample_df.shape)


# --------------------------------------------------
# 4. CREATE SHAP EXPLAINER
# --------------------------------------------------

print("\nCreating SHAP TreeExplainer...")

explainer = shap.TreeExplainer(model)

print("SHAP explainer created successfully!")


# --------------------------------------------------
# 5. CALCULATE SHAP VALUES
# --------------------------------------------------

print("\nCalculating SHAP values...")

shap_values = explainer.shap_values(
    X_sample_df
)

print("SHAP values calculated successfully!")

print("SHAP output type:", type(shap_values))


# --------------------------------------------------
# 6. HANDLE SHAP OUTPUT FORMAT
# --------------------------------------------------

# SHAP versions may return either a list of
# class-specific arrays or a 3D NumPy array.

if isinstance(shap_values, list):

    # Select class 1: Attack
    attack_shap_values = shap_values[1]

elif isinstance(shap_values, np.ndarray):

    if shap_values.ndim == 3:

        # Expected format:
        # samples x features x classes
        attack_shap_values = shap_values[:, :, 1]

    elif shap_values.ndim == 2:

        # Single-output SHAP explanation
        attack_shap_values = shap_values

    else:

        raise ValueError(
            "Unexpected SHAP array dimensions: "
            + str(shap_values.shape)
        )

else:

    raise TypeError(
        "Unexpected SHAP output format."
    )

print(
    "Attack SHAP shape:",
    attack_shap_values.shape
)


# --------------------------------------------------
# 7. GLOBAL FEATURE IMPORTANCE
# --------------------------------------------------

print("\nGenerating global feature importance...")

shap.summary_plot(
    attack_shap_values,
    X_sample_df,
    plot_type="bar",
    max_display=20,
    show=False
)

plt.title(
    "Top 20 Important Features - SHAP"
)

plt.tight_layout()

plt.savefig(
    "reports/shap/shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 8. SHAP SUMMARY PLOT
# --------------------------------------------------

print("\nGenerating SHAP summary plot...")

shap.summary_plot(
    attack_shap_values,
    X_sample_df,
    max_display=20,
    show=False
)

plt.title(
    "SHAP Summary Plot - Attack Classification"
)

plt.tight_layout()

plt.savefig(
    "reports/shap/shap_summary_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 9. SAVE FEATURE IMPORTANCE AS CSV
# --------------------------------------------------

print("\nSaving feature importance...")

mean_absolute_shap = np.abs(
    attack_shap_values
).mean(axis=0)

feature_importance = pd.DataFrame(
    {
        "Feature": feature_names,
        "Mean Absolute SHAP": mean_absolute_shap
    }
)

feature_importance = feature_importance.sort_values(
    by="Mean Absolute SHAP",
    ascending=False
)

feature_importance.to_csv(
    "reports/shap/shap_feature_importance.csv",
    index=False
)

print("\nTop 20 important features:")

print(
    feature_importance.head(20).to_string(
        index=False
    )
)


# --------------------------------------------------
# 10. COMPLETION
# --------------------------------------------------

print("\nSHAP explainability completed successfully!")

print("\nGenerated files:")

print(
    "1. reports/shap/shap_feature_importance.png"
)

print(
    "2. reports/shap/shap_summary_plot.png"
)

print(
    "3. reports/shap/shap_feature_importance.csv"
)
