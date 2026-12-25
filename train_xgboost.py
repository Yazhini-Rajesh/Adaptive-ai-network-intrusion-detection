
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.sparse import load_npz

from xgboost import XGBClassifier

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

# -----------------------------------
# 1. PROJECT PATHS
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

print("Loading processed datasets...")

# -----------------------------------
# 2. LOAD DATA
# -----------------------------------

X_train = load_npz(DATA_DIR / "X_train.npz")
X_test = load_npz(DATA_DIR / "X_test.npz")

y_train = np.load(DATA_DIR / "y_train.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# -----------------------------------
# 3. CREATE XGBOOST MODEL
# -----------------------------------

print("\nCreating XGBoost model...")

model = XGBClassifier(
    n_estimators=150,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=4,
    tree_method="hist"
)

# -----------------------------------
# 4. TRAIN MODEL
# -----------------------------------

print("\nTraining XGBoost model...")
print("Please wait. Training may take some time.")

model.fit(X_train, y_train)

print("XGBoost training completed!")

# -----------------------------------
# 5. MAKE PREDICTIONS
# -----------------------------------

print("\nMaking predictions...")

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]

print("Predictions completed!")

# -----------------------------------
# 6. EVALUATE MODEL
# -----------------------------------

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

fpr = fp / (fp + tn)

# -----------------------------------
# 7. DISPLAY RESULTS
# -----------------------------------

print("\n===================================")
print("XGBOOST RESULTS")
print("===================================")

print(f"Accuracy:            {accuracy:.4f}")
print(f"Precision:           {precision:.4f}")
print(f"Recall:              {recall:.4f}")
print(f"F1 Score:            {f1:.4f}")
print(f"ROC-AUC:             {roc_auc:.4f}")
print(f"False Positive Rate: {fpr:.4f}")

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

# -----------------------------------
# 8. SAVE TRAINED MODEL
# -----------------------------------

model_path = REPORTS_DIR / "xgboost_model.json"

model.save_model(str(model_path))

print("\nModel saved:", model_path)

# -----------------------------------
# 9. SAVE CONFUSION MATRIX
# -----------------------------------

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Attack"]
)

display.plot(cmap="Oranges", values_format="d")

plt.title("XGBoost - Confusion Matrix")
plt.tight_layout()

graph_path = REPORTS_DIR / "xgboost_confusion_matrix.png"

plt.savefig(graph_path, dpi=300)

print("Confusion matrix saved:", graph_path)

plt.show()
plt.close()

# -----------------------------------
# 10. SAVE METRICS
# -----------------------------------

metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC-AUC": roc_auc,
    "False Positive Rate": fpr
}

pd.DataFrame(
    list(metrics.items()),
    columns=["Metric", "Value"]
).to_csv(
    REPORTS_DIR / "xgboost_metrics.csv",
    index=False
)

print("\n===================================")
print("XGBOOST COMPLETED SUCCESSFULLY!")
print("===================================")
