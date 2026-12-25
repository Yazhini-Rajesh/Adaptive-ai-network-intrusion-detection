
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

os.makedirs("reports/shap/individual", exist_ok=True)

print("Loading Random Forest model...")

model = joblib.load(
    "reports/random_forest_model.joblib"
)

print("Model loaded successfully!")


# --------------------------------------------------
# 2. LOAD TEST DATA
# --------------------------------------------------

print("\nLoading test dataset...")

X_test = load_npz(
    "data/processed/X_test.npz"
)

y_test = np.load(
    "data/processed/y_test.npy"
)

feature_names_df = pd.read_csv(
    "data/processed/feature_names.csv"
)

feature_names = feature_names_df.iloc[:, 0].tolist()

print("Test data shape:", X_test.shape)


# --------------------------------------------------
# 3. SELECT ONE TEST RECORD
# --------------------------------------------------

# Select an attack record.
attack_indices = np.where(y_test == 1)[0]

record_index = int(attack_indices[0])

print("\nSelected record index:", record_index)
print("Actual class:", y_test[record_index])

X_record = X_test[record_index].toarray()

X_record_df = pd.DataFrame(
    X_record,
    columns=feature_names
)


# --------------------------------------------------
# 4. PREDICT THE SELECTED RECORD
# --------------------------------------------------

prediction = model.predict(X_record_df)[0]

probabilities = model.predict_proba(X_record_df)[0]

print("\nPrediction Results:")

print(
    "Predicted Class:",
    "Attack" if prediction == 1 else "Normal"
)

print("Normal Probability:", round(probabilities[0], 4))
print("Attack Probability:", round(probabilities[1], 4))

print(
    "Actual Class:",
    "Attack" if y_test[record_index] == 1 else "Normal"
)


# --------------------------------------------------
# 5. CREATE SHAP EXPLAINER
# --------------------------------------------------

print("\nCreating SHAP explainer...")

explainer = shap.TreeExplainer(model)

print("SHAP explainer created!")


# --------------------------------------------------
# 6. CALCULATE SHAP VALUES
# --------------------------------------------------

print("\nCalculating individual SHAP values...")

shap_values = explainer.shap_values(
    X_record_df
)

if isinstance(shap_values, list):

    attack_shap_values = shap_values[1][0]

elif isinstance(shap_values, np.ndarray):

    if shap_values.ndim == 3:

        attack_shap_values = shap_values[0, :, 1]

    elif shap_values.ndim == 2:

        attack_shap_values = shap_values[0]

    else:

        raise ValueError(
            "Unexpected SHAP dimensions: "
            + str(shap_values.shape)
        )

else:

    raise TypeError("Unexpected SHAP output format.")


# --------------------------------------------------
# 7. GET BASE VALUE
# --------------------------------------------------

expected_value = explainer.expected_value

if isinstance(expected_value, (list, np.ndarray)):

    expected_value = np.asarray(expected_value).reshape(-1)[1]

expected_value = float(expected_value)


# --------------------------------------------------
# 8. CREATE SHAP EXPLANATION OBJECT
# --------------------------------------------------

explanation = shap.Explanation(
    values=attack_shap_values,
    base_values=expected_value,
    data=X_record_df.iloc[0].values,
    feature_names=feature_names
)


# --------------------------------------------------
# 9. GENERATE WATERFALL PLOT
# --------------------------------------------------

print("\nGenerating SHAP waterfall plot...")

shap.plots.waterfall(
    explanation,
    max_display=20,
    show=False
)

plt.title(
    "Individual SHAP Explanation - Attack Prediction"
)

plt.tight_layout()

plt.savefig(
    "reports/shap/individual/shap_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 10. GENERATE FORCE PLOT
# --------------------------------------------------

print("\nGenerating SHAP force plot...")

force_plot = shap.force_plot(
    expected_value,
    attack_shap_values,
    X_record_df.iloc[0],
    matplotlib=True,
    show=False
)

plt.savefig(
    "reports/shap/individual/shap_force_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 11. SAVE INDIVIDUAL SHAP VALUES
# --------------------------------------------------

individual_importance = pd.DataFrame(
    {
        "Feature": feature_names,
        "Feature Value": X_record_df.iloc[0].values,
        "SHAP Value": attack_shap_values
    }
)

individual_importance["Absolute SHAP"] = (
    individual_importance["SHAP Value"].abs()
)

individual_importance = individual_importance.sort_values(
    by="Absolute SHAP",
    ascending=False
)

individual_importance.to_csv(
    "reports/shap/individual/individual_shap_values.csv",
    index=False
)

print("\nTop 15 contributing features:")

print(
    individual_importance.head(15).to_string(
        index=False
    )
)


# --------------------------------------------------
# 12. SAVE PREDICTION DETAILS
# --------------------------------------------------

prediction_details = pd.DataFrame(
    [
        {
            "Record Index": record_index,
            "Actual Class": int(y_test[record_index]),
            "Predicted Class": int(prediction),
            "Normal Probability": probabilities[0],
            "Attack Probability": probabilities[1]
        }
    ]
)

prediction_details.to_csv(
    "reports/shap/individual/prediction_details.csv",
    index=False
)


# --------------------------------------------------
# 13. COMPLETION
# --------------------------------------------------

print("\nIndividual SHAP explanation completed!")

print("\nGenerated files:")

print(
    "1. reports/shap/individual/shap_waterfall.png"
)

print(
    "2. reports/shap/individual/shap_force_plot.png"
)

print(
    "3. reports/shap/individual/individual_shap_values.csv"
)

print(
    "4. reports/shap/individual/prediction_details.csv"
)
