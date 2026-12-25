
import numpy as np
import matplotlib.pyplot as plt

from river import drift
from pathlib import Path

# -----------------------------------
# 1. PROJECT PATH
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

print("Starting ADWIN drift detection...")

# -----------------------------------
# 2. CREATE ADWIN DETECTOR
# -----------------------------------

adwin = drift.ADWIN(
    delta=0.002
)

# -----------------------------------
# 3. GENERATE SAMPLE DATA STREAM
# -----------------------------------

np.random.seed(42)

# First part: stable network behaviour
normal_errors = np.random.binomial(
    1, 0.05, 500
)

# Second part: changed network behaviour
changed_errors = np.random.binomial(
    1, 0.30, 500
)

data_stream = np.concatenate(
    [normal_errors, changed_errors]
)

# -----------------------------------
# 4. FEED DATA INTO ADWIN
# -----------------------------------

drift_points = []

for i, value in enumerate(data_stream):

    adwin.update(float(value))

    if adwin.drift_detected:

        drift_points.append(i)

        print(
            f"Drift detected at data point: {i}"
        )

# -----------------------------------
# 5. DISPLAY RESULTS
# -----------------------------------

print("\nADWIN DETECTION RESULTS")
print("-----------------------")

print("Total data points:", len(data_stream))

print("Number of drift detections:", len(drift_points))

print("Drift locations:", drift_points)

# -----------------------------------
# 6. VISUALIZE DATA STREAM
# -----------------------------------

plt.figure(figsize=(12, 5))

plt.plot(
    data_stream,
    label="Network error stream",
    alpha=0.7
)

for point in drift_points:

    plt.axvline(
        x=point,
        linestyle="--",
        label="Detected drift"
    )

plt.axvline(
    x=500,
    color="red",
    linestyle=":",
    label="Actual behaviour change"
)

plt.title("ADWIN Concept Drift Detection")

plt.xlabel("Data Point")

plt.ylabel("Error Value")

plt.legend()

plt.tight_layout()

# -----------------------------------
# 7. SAVE GRAPH
# -----------------------------------

graph_path = (
    REPORTS_DIR / "adwin_drift_detection.png"
)

plt.savefig(
    graph_path,
    dpi=300
)

plt.show()

plt.close()

print("\nADWIN test completed!")
print("Graph saved at:", graph_path)
