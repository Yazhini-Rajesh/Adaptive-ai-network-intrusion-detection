
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.sparse import load_npz

from sklearn.linear_model import LogisticRegression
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

# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

print("Loading processed datasets...")

# -----------------------------------------
# 2. LOAD PROCESSED DATA
# -----------------------------------------

X_train = load_npz(DATA_DIR / "X_train.npz")
X_test = load_npz(DATA_DIR / "X_test.npz")

y_train = np.load(DATA_DIR / "y_train.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# -----------------------------------------
# 3. CREATE LOGISTIC REGRESSION MODEL
# -----------------------------------------

print("\nCreating Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

# -----------------------------------------
# 4. TRAIN MODEL
# -----------------------------------------

print("\nTraining model...")

model.fit(X_train, y_train)

print("Model training completed!")

# -----------------------------------------
# 5. MAKE PREDICTIONS
# -----------------------------------------

print("\nMaking predictions...")

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]

print("Predictions completed!")

# -----------------------------------------
# 6. EVALUATE MODEL
# -----------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(y_test, y_probability)

cm = confusion_matrix(y_test, y_pred)

tn, fp, fn, tp = cm.ravel()

false_positive_rate = fp / (fp + tn)

# -----------------------------------------
# 7. DISPLAY RESULTS
# -----------------------------------------

print("\n======================================")
print("LOGISTIC REGRESSION RESULTS")
print("======================================")

print(f"Accuracy:            {accuracy:.4f}")
print(f"Precision:           {precision:.4f}")
print(f"Recall:              {recall:.4f}")
print(f"F1 Score:            {f1:.4f}")
print(f"ROC-AUC:             {roc_auc:.4f}")
print(f"False Positive Rate: {false_positive_rate:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Attack"],
        zero_division=0
    )
)

# -----------------------------------------
# 8. SAVE TRAINED MODEL
# -----------------------------------------

model_path = REPORTS_DIR / "logistic_regression_model.joblib"

joblib.dump(model, model_path)

print("\nModel saved to:", model_path)

# -----------------------------------------
# 9. SAVE CONFUSION MATRIX GRAPH
# -----------------------------------------

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Attack"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()

graph_path = REPORTS_DIR / "logistic_regression_confusion_matrix.png"

plt.savefig(graph_path, dpi=300)

print("Confusion matrix saved to:", graph_path)

plt.show()
plt.close()

# -----------------------------------------
# 10. SAVE METRICS
# -----------------------------------------

metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC-AUC": roc_auc,
    "False Positive Rate": false_positive_rate
}

import pandas as pd

metrics_df = pd.DataFrame(
    list(metrics.items()),
    columns=["Metric", "Value"]
)

metrics_df.to_csv(
    REPORTS_DIR / "logistic_regression_metrics.csv",
    index=False
)

print("\n======================================")
print("LOGISTIC REGRESSION COMPLETED!")
print("======================================")
