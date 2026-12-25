
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------------
# PROJECT PATHS
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent

TRAIN_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "UNSW_NB15_training-set.csv"
)

REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

print("Loading UNSW-NB15 dataset...")

# Check dataset file
if not TRAIN_PATH.exists():
    raise FileNotFoundError(
        f"Training dataset not found: {TRAIN_PATH}"
    )

# Load dataset
df = pd.read_csv(TRAIN_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# -----------------------------------
# CATEGORICAL FEATURES
# -----------------------------------

categorical_features = [
    "proto",
    "service",
    "state"
]

# -----------------------------------
# ANALYSE EACH FEATURE
# -----------------------------------

for feature in categorical_features:

    print("\n-----------------------------------")
    print(f"{feature.upper()} DISTRIBUTION")
    print("-----------------------------------")

    # Count categories
    counts = df[feature].value_counts()

    # Display all category counts
    print(counts)

    # Save category counts
    counts.to_csv(
        REPORTS_DIR / f"{feature}_counts.csv"
    )

    # Select top 15 categories for graph
    top_counts = counts.head(15)

    # Create graph
    plt.figure(figsize=(10, 6))

    plt.bar(
        top_counts.index.astype(str),
        top_counts.values
    )

    plt.title(f"Top 15 Categories of {feature}")
    plt.xlabel(feature)
    plt.ylabel("Number of Records")

    plt.xticks(rotation=45)
    plt.tight_layout()

    # Save graph
    graph_path = REPORTS_DIR / f"{feature}_distribution.png"

    plt.savefig(graph_path)

    print(f"Graph saved: {graph_path}")

    # Display graph
    plt.show()
    plt.close()

# -----------------------------------
# COMPLETION
# -----------------------------------

print("\n===================================")
print("CATEGORICAL EDA COMPLETED!")
print("===================================")

print("All graphs and count files saved in reports folder.")
