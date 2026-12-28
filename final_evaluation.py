
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    ConfusionMatrixDisplay
)

# -------------------------------------------------
# CREATE OUTPUT FOLDER
# -------------------------------------------------

OUTPUT_DIR = "reports/final_evaluation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

results = []


# -------------------------------------------------
# HELPER FUNCTION: BINARY EVALUATION
# -------------------------------------------------

def evaluate_binary_model(name, model, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    try:
        probabilities = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, probabilities)
    except Exception:
        auc = np.nan

    results.append({
        "Model": name,
        "Task": "Binary",
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    report = classification_report(
        y_test,
        predictions,
        target_names=["Normal", "Attack"],
        zero_division=0
    )

    with open(
        os.path.join(OUTPUT_DIR, name + "_report.txt"),
        "w"
    ) as file:
        file.write(report)

    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Attack"]
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    display.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(name + " Confusion Matrix")
    plt.tight_layout()

    fig.savefig(
        os.path.join(OUTPUT_DIR, name + "_confusion_matrix.png"),
        dpi=300
    )
    plt.close(fig)

    print(f"\n{name}")
    print("-" * 40)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")


# -------------------------------------------------
# LOAD BINARY TEST DATA
# -------------------------------------------------

print("Loading binary test data...")

X_binary = load_npz("data/processed/X_test.npz")
y_binary = np.load("data/processed/y_test.npy")

print("Binary test shape:", X_binary.shape)


# -------------------------------------------------
# EVALUATE BINARY MODELS
# -------------------------------------------------

binary_models = {
    "Logistic Regression": "reports/logistic_regression_model.joblib",
    "Random Forest": "reports/random_forest_model.joblib",
    "XGBoost": "reports/xgboost_model.json"
}

for name, path in binary_models.items():

    print(f"\nLoading {name}...")

    if name == "XGBoost":
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(path)
    else:
        model = joblib.load(path)

    evaluate_binary_model(
        name.replace(" ", "_").lower(),
        model,
        X_binary,
        y_binary
    )


# -------------------------------------------------
# MULTICLASS EVALUATION
# -------------------------------------------------

print("\nLoading multiclass test data...")

X_multi = load_npz(
    "data/processed_multiclass/X_test.npz"
)

y_multi = np.load(
    "data/processed_multiclass/y_test.npy"
)

multi_model = joblib.load(
    "reports/multiclass/xgboost_model.joblib"
)

label_encoder = joblib.load(
    "data/processed_multiclass/label_encoder.joblib"
)

multi_predictions = multi_model.predict(X_multi)

multi_accuracy = accuracy_score(
    y_multi, multi_predictions
)

multi_precision = precision_score(
    y_multi,
    multi_predictions,
    average="weighted",
    zero_division=0
)

multi_recall = recall_score(
    y_multi,
    multi_predictions,
    average="weighted",
    zero_division=0
)

multi_f1 = f1_score(
    y_multi,
    multi_predictions,
    average="weighted",
    zero_division=0
)

results.append({
    "Model": "Multiclass_XGBoost",
    "Task": "Multiclass",
    "Accuracy": multi_accuracy,
    "Precision": multi_precision,
    "Recall": multi_recall,
    "F1 Score": multi_f1,
    "ROC-AUC": np.nan
})

class_names = label_encoder.inverse_transform(
    np.arange(len(label_encoder.classes_))
)

multi_report = classification_report(
    y_multi,
    multi_predictions,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
)

with open(
    os.path.join(
        OUTPUT_DIR,
        "multiclass_xgboost_report.txt"
    ),
    "w"
) as file:
    file.write(multi_report)

multi_cm = confusion_matrix(
    y_multi,
    multi_predictions,
    labels=np.arange(len(class_names))
)

fig, ax = plt.subplots(figsize=(12, 10))

display = ConfusionMatrixDisplay(
    confusion_matrix=multi_cm,
    display_labels=class_names
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    values_format="d"
)

ax.set_title("Multiclass XGBoost Confusion Matrix")
plt.tight_layout()

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "multiclass_xgboost_confusion_matrix.png"
    ),
    dpi=300
)

plt.close(fig)

print("\nMulticlass XGBoost")
print("-" * 40)
print(f"Accuracy:  {multi_accuracy:.4f}")
print(f"Precision: {multi_precision:.4f}")
print(f"Recall:    {multi_recall:.4f}")
print(f"F1 Score:  {multi_f1:.4f}")


# -------------------------------------------------
# ADAPTIVE MODEL EVALUATION
# -------------------------------------------------

print("\nLoading adaptive model predictions...")

y_adaptive = np.load(
    "reports/adaptive_predictions.npy"
)

# The saved adaptive predictions were produced in
# prequential evaluation, in test-set order.
# Compare against the matching test labels.

if len(y_adaptive) != len(y_binary):
    raise ValueError(
        "Adaptive predictions and binary test labels "
        "have different lengths."
    )

adaptive_accuracy = accuracy_score(
    y_binary, y_adaptive
)

adaptive_precision = precision_score(
    y_binary,
    y_adaptive,
    zero_division=0
)

adaptive_recall = recall_score(
    y_binary,
    y_adaptive,
    zero_division=0
)

adaptive_f1 = f1_score(
    y_binary,
    y_adaptive,
    zero_division=0
)

results.append({
    "Model": "Adaptive_SGD",
    "Task": "Binary Prequential",
    "Accuracy": adaptive_accuracy,
    "Precision": adaptive_precision,
    "Recall": adaptive_recall,
    "F1 Score": adaptive_f1,
    "ROC-AUC": np.nan
})

adaptive_report = classification_report(
    y_binary,
    y_adaptive,
    target_names=["Normal", "Attack"],
    zero_division=0
)

with open(
    os.path.join(
        OUTPUT_DIR,
        "adaptive_sgd_report.txt"
    ),
    "w"
) as file:
    file.write(adaptive_report)

adaptive_cm = confusion_matrix(
    y_binary,
    y_adaptive
)

fig, ax = plt.subplots(figsize=(6, 5))

display = ConfusionMatrixDisplay(
    confusion_matrix=adaptive_cm,
    display_labels=["Normal", "Attack"]
)

display.plot(ax=ax, cmap="Blues", values_format="d")
ax.set_title("Adaptive SGD Confusion Matrix")
plt.tight_layout()

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "adaptive_sgd_confusion_matrix.png"
    ),
    dpi=300
)

plt.close(fig)

print("\nAdaptive SGD")
print("-" * 40)
print(f"Accuracy:  {adaptive_accuracy:.4f}")
print(f"Precision: {adaptive_precision:.4f}")
print(f"Recall:    {adaptive_recall:.4f}")
print(f"F1 Score:  {adaptive_f1:.4f}")


# -------------------------------------------------
# SAVE FINAL COMPARISON TABLE
# -------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "final_model_comparison.csv"
    ),
    index=False
)

print("\nFINAL MODEL COMPARISON")
print("=" * 70)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# -------------------------------------------------
# CREATE COMPARISON CHART
# -------------------------------------------------

plot_df = results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
]

ax = plot_df.plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title("Final Model Performance Comparison")
ax.set_ylabel("Score")
ax.set_xlabel("Model")
ax.set_ylim(0, 1.05)

plt.xticks(rotation=30, ha="right")
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "final_model_comparison.png"
    ),
    dpi=300
)

plt.close()

print("\nEvaluation completed successfully!")
print("All results saved in:", OUTPUT_DIR)
