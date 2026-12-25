
import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz

from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from xgboost import XGBClassifier


# ============================================================
# 1. OUTPUT FOLDER
# ============================================================

OUTPUT_DIR = "reports/multiclass"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("MULTICLASS NETWORK INTRUSION DETECTION")
print("=" * 60)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nLoading multiclass datasets...")

X_train = load_npz(
    "data/processed_multiclass/X_train.npz"
)

X_test = load_npz(
    "data/processed_multiclass/X_test.npz"
)

y_train = np.load(
    "data/processed_multiclass/y_train.npy"
)

y_test = np.load(
    "data/processed_multiclass/y_test.npy"
)

# Load the actual label encoder used during preprocessing
label_encoder = joblib.load(
    "data/processed_multiclass/label_encoder.joblib"
)

class_names = label_encoder.classes_.astype(str).tolist()
class_ids = np.arange(len(class_names))

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Number of classes:", len(class_names))

print("\nAttack category mapping:")

for index, name in enumerate(class_names):
    print(f"{index} = {name}")

# Verify that labels match the encoder
if not np.array_equal(np.unique(y_train), class_ids):
    raise ValueError(
        "Training labels do not match the label encoder classes."
    )

if not np.array_equal(np.unique(y_test), class_ids):
    raise ValueError(
        "Testing labels do not match the label encoder classes."
    )


# ============================================================
# 3. DEFINE MODELS
# ============================================================

models = {

    # Scalable logistic regression using stochastic gradient descent
    "Logistic Regression (SGD)": SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=0.0001,
        max_iter=1000,
        tol=0.001,
        class_weight="balanced",
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        random_state=42,
        n_jobs=-1
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        objective="multi:softprob",
        num_class=len(class_names),
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1
    )
}


# ============================================================
# 4. TRAIN AND EVALUATE
# ============================================================

results = []

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print("TRAINING:", model_name)
    print("=" * 60)

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    print(
        f"\nTraining completed in {training_time:.2f} seconds."
    )

    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_test,
        y_pred
    )

    print("\nMODEL PERFORMANCE")
    print("-" * 40)

    print(f"Accuracy:           {accuracy:.4f}")
    print(f"Weighted Precision: {precision:.4f}")
    print(f"Weighted Recall:    {recall:.4f}")
    print(f"Weighted F1:        {weighted_f1:.4f}")
    print(f"Macro F1:           {macro_f1:.4f}")
    print(f"Balanced Accuracy:  {balanced_acc:.4f}")

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        labels=class_ids,
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )

    report_path = os.path.join(
        OUTPUT_DIR,
        safe_name + "_classification_report.csv"
    )

    report_df.to_csv(report_path)

    print("\nCLASSIFICATION REPORT")
    print("-" * 40)

    print(
        classification_report(
            y_test,
            y_pred,
            labels=class_ids,
            target_names=class_names,
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=class_ids
    )

    fig, ax = plt.subplots(figsize=(12, 10))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False
    )

    plt.title(
        model_name + " - Multiclass Confusion Matrix"
    )

    plt.tight_layout()

    cm_path = os.path.join(
        OUTPUT_DIR,
        safe_name + "_confusion_matrix.png"
    )

    plt.savefig(cm_path, dpi=300)
    plt.close()

    # Save model
    model_path = os.path.join(
        OUTPUT_DIR,
        safe_name + "_model.joblib"
    )

    joblib.dump(model, model_path)

    # Save predictions
    prediction_path = os.path.join(
        OUTPUT_DIR,
        safe_name + "_predictions.npy"
    )

    np.save(prediction_path, y_pred)

    # Store results
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Weighted Precision": precision,
        "Weighted Recall": recall,
        "Weighted F1": weighted_f1,
        "Macro F1": macro_f1,
        "Balanced Accuracy": balanced_acc,
        "Training Time (seconds)": training_time
    })

    print("\nSaved model:", model_path)
    print("Saved report:", report_path)
    print("Saved confusion matrix:", cm_path)


# ============================================================
# 5. MODEL COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("MULTICLASS MODEL COMPARISON")
print("=" * 60)

comparison_df = pd.DataFrame(results)

print(comparison_df.to_string(index=False))

comparison_path = os.path.join(
    OUTPUT_DIR,
    "multiclass_model_comparison.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False
)


# ============================================================
# 6. COMPARISON GRAPH
# ============================================================

metrics = [
    "Accuracy",
    "Weighted Precision",
    "Weighted Recall",
    "Weighted F1",
    "Macro F1",
    "Balanced Accuracy"
]

ax = comparison_df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(13, 7)
)

ax.set_title(
    "Multiclass Model Performance Comparison"
)

ax.set_ylabel("Score")
ax.set_xlabel("Machine Learning Model")
ax.set_ylim(0, 1.05)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.5
)

plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

graph_path = os.path.join(
    OUTPUT_DIR,
    "multiclass_model_comparison.png"
)

plt.savefig(graph_path, dpi=300)
plt.close()


# ============================================================
# 7. BEST MODEL
# ============================================================

best_model = comparison_df.loc[
    comparison_df["Macro F1"].idxmax()
]

print("\n" + "=" * 60)
print("BEST MODEL BASED ON MACRO F1")
print("=" * 60)

print("Best model:", best_model["Model"])
print("Macro F1:", round(best_model["Macro F1"], 4))
print("Accuracy:", round(best_model["Accuracy"], 4))

print("\nAll multiclass training tasks completed!")

print("\nOutput folder:", OUTPUT_DIR)
print("Comparison CSV:", comparison_path)
print("Comparison graph:", graph_path)

print("=" * 60)
