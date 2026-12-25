
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

# Load actual saved metrics
models = {
    "Logistic Regression": "logistic_regression_metrics.csv",
    "Random Forest": "random_forest_metrics.csv",
    "XGBoost": "xgboost_metrics.csv"
}

results = []

for model_name, filename in models.items():

    file_path = REPORTS_DIR / filename

    if not file_path.exists():
        print(f"Missing file: {filename}")
        continue

    df = pd.read_csv(file_path)

    metrics = dict(zip(df["Metric"], df["Value"]))
    metrics["Model"] = model_name

    results.append(metrics)

if len(results) == 0:
    raise FileNotFoundError(
        "No model metrics files found in reports folder."
    )

comparison = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON")
print("=" * 60)

print(comparison.to_string(index=False))

comparison.to_csv(
    REPORTS_DIR / "model_comparison.csv",
    index=False
)

# Plot performance
metric_columns = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

comparison.set_index("Model")[metric_columns].plot(
    kind="bar",
    figsize=(12, 6),
    ylim=(0, 1)
)

plt.title("Machine Learning Model Comparison")
plt.ylabel("Score")
plt.xlabel("Model")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORTS_DIR / "model_comparison.png",
    dpi=300
)

plt.show()
plt.close()

print("\nModel comparison completed successfully!")
print("Results saved in reports folder.")
