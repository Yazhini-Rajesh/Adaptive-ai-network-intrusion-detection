
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from scipy.sparse import load_npz, vstack
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from river.drift import ADWIN


# --------------------------------------------------
# 1. CREATE OUTPUT FOLDER
# --------------------------------------------------

os.makedirs("reports", exist_ok=True)

print("Loading processed datasets...")

X_train = load_npz("data/processed/X_train.npz")
X_test = load_npz("data/processed/X_test.npz")

y_train = np.load("data/processed/y_train.npy")
y_test = np.load("data/processed/y_test.npy")

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

classes = np.unique(y_train)


# --------------------------------------------------
# 2. TRAIN BASELINE MODEL
# --------------------------------------------------

print("\nTraining initial baseline model...")

baseline_model = SGDClassifier(
    loss="log_loss",
    max_iter=1000,
    tol=0.001,
    random_state=42,
    class_weight="balanced"
)

baseline_model.fit(X_train, y_train)

print("Baseline model training completed!")

print("\nEvaluating baseline model...")

baseline_predictions = baseline_model.predict(X_test)


def calculate_metrics(y_true, predictions):
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, predictions, zero_division=0
        )
    }


baseline_metrics = calculate_metrics(
    y_test, baseline_predictions
)

print("\nBaseline results:")

for metric, value in baseline_metrics.items():
    print(f"{metric}: {value:.4f}")


# --------------------------------------------------
# 3. TRAIN INITIAL ADAPTIVE MODEL
# --------------------------------------------------

print("\nTraining adaptive model...")

adaptive_model = SGDClassifier(
    loss="log_loss",
    max_iter=1000,
    tol=0.001,
    random_state=42,
    class_weight=None
)

adaptive_model.fit(X_train, y_train)

print("Adaptive model training completed!")


# --------------------------------------------------
# 4. INITIALIZE ADWIN DRIFT DETECTOR
# --------------------------------------------------

drift_detector = ADWIN(delta=0.002)

WINDOW_SIZE = 5000
CHUNK_SIZE = 500

drift_locations = []

adaptive_predictions = []

recent_X = []
recent_y = []

print("\nStarting adaptive learning...")


# --------------------------------------------------
# 5. PROCESS TEST DATA IN CHUNKS
# --------------------------------------------------

for start in range(0, X_test.shape[0], CHUNK_SIZE):

    end = min(start + CHUNK_SIZE, X_test.shape[0])

    X_chunk = X_test[start:end]
    y_chunk = y_test[start:end]

    # Predict before updating the model.
    chunk_predictions = adaptive_model.predict(X_chunk)

    adaptive_predictions.extend(
        chunk_predictions.tolist()
    )

    # Calculate prediction errors.
    errors = (chunk_predictions != y_chunk).astype(int)

    drift_in_current_chunk = False

    # Feed prediction errors to ADWIN.
    for i, error in enumerate(errors):

        drift_detector.update(int(error))

        if drift_detector.drift_detected:

            drift_position = start + i

            drift_locations.append(drift_position)

            drift_in_current_chunk = True

            print(
                "Drift detected at test record:",
                drift_position
            )

    # Store recent records for possible retraining.
    recent_X.append(X_chunk)
    recent_y.append(y_chunk)

    # Keep only the most recent WINDOW_SIZE records.
    total_recent = sum(len(part) for part in recent_y)

    while total_recent > WINDOW_SIZE:

        excess = total_recent - WINDOW_SIZE

        if len(recent_y[0]) <= excess:

            total_recent -= len(recent_y[0])

            recent_X.pop(0)
            recent_y.pop(0)

        else:

            recent_X[0] = recent_X[0][excess:]
            recent_y[0] = recent_y[0][excess:]

            total_recent -= excess

    # Update the model after predictions are made.
    adaptive_model.partial_fit(
        X_chunk,
        y_chunk,
        classes=classes
    )

    # Retrain using recent data when drift is detected.
    if drift_in_current_chunk:

        print("Adaptive retraining started...")

        # Combine sparse feature matrices correctly.
        X_recent = vstack(
            recent_X,
            format="csr"
        )

        # Combine target labels.
        y_recent = np.concatenate(
            recent_y,
            axis=0
        )

        if len(np.unique(y_recent)) == len(classes):

            adaptive_model.fit(
                X_recent,
                y_recent
            )

            print("Adaptive retraining completed!")

        else:

            print(
                "Retraining skipped: recent data "
                "does not contain all classes."
            )


# --------------------------------------------------
# 6. EVALUATE ADAPTIVE MODEL
# --------------------------------------------------

adaptive_predictions = np.array(
    adaptive_predictions
)

adaptive_metrics = calculate_metrics(
    y_test,
    adaptive_predictions
)

print("\nAdaptive learning results:")

for metric, value in adaptive_metrics.items():
    print(f"{metric}: {value:.4f}")


# --------------------------------------------------
# 7. COMPARE BASELINE AND ADAPTIVE MODELS
# --------------------------------------------------

comparison = pd.DataFrame(
    {
        "Baseline Model": baseline_metrics,
        "Adaptive Model": adaptive_metrics
    }
)

print("\nModel comparison:")

print(comparison)

comparison.to_csv(
    "reports/adaptive_model_comparison.csv"
)

comparison.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Baseline vs Adaptive Model Performance")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "reports/adaptive_model_comparison.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 8. SAVE CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_test,
    adaptive_predictions
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Attack"]
)

disp.plot(cmap="Blues")

plt.title("Adaptive Model Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "reports/adaptive_confusion_matrix.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 9. VISUALIZE DRIFT LOCATIONS
# --------------------------------------------------

plt.figure(figsize=(12, 5))

plt.plot(
    range(len(adaptive_predictions)),
    adaptive_predictions,
    label="Adaptive Predictions",
    alpha=0.5
)

for location in drift_locations:

    plt.axvline(
        x=location,
        color="red",
        linestyle="--",
        alpha=0.7
    )

plt.title("Adaptive Learning and Detected Drift Locations")
plt.xlabel("Test Record Index")
plt.ylabel("Predicted Class")
plt.legend()
plt.tight_layout()

plt.savefig(
    "reports/adaptive_drift_visualization.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 10. SAVE MODEL AND DRIFT RECORDS
# --------------------------------------------------

joblib.dump(
    adaptive_model,
    "reports/adaptive_sgd_model.joblib"
)

np.save(
    "reports/adaptive_predictions.npy",
    adaptive_predictions
)

pd.DataFrame(
    {"Drift Location": drift_locations}
).to_csv(
    "reports/adaptive_drift_locations.csv",
    index=False
)

print("\nAdaptive learning process completed!")

print("Number of drift detections:", len(drift_locations))

print("\nGenerated files:")
print("1. reports/adaptive_model_comparison.csv")
print("2. reports/adaptive_model_comparison.png")
print("3. reports/adaptive_confusion_matrix.png")
print("4. reports/adaptive_drift_visualization.png")
print("5. reports/adaptive_sgd_model.joblib")
print("6. reports/adaptive_predictions.npy")
print("7. reports/adaptive_drift_locations.csv")
