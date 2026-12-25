
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from scipy.sparse import save_npz
import joblib

# -----------------------------------
# 1. PROJECT PATHS
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent

TRAIN_PATH = BASE_DIR / "data" / "raw" / "UNSW_NB15_training-set.csv"
TEST_PATH = BASE_DIR / "data" / "raw" / "UNSW_NB15_testing-set.csv"

PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

print("Loading datasets...")

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)

# -----------------------------------
# 2. SEPARATE FEATURES AND LABELS
# -----------------------------------

print("\nSeparating features and labels...")

# Binary classification target
y_train = train_df["label"].to_numpy()
y_test = test_df["label"].to_numpy()

# Remove ID and target-related columns
X_train = train_df.drop(
    columns=["id", "label", "attack_cat"]
)

X_test = test_df.drop(
    columns=["id", "label", "attack_cat"]
)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

# -----------------------------------
# 3. IDENTIFY FEATURE TYPES
# -----------------------------------

numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("\nNumerical features:", numerical_features)
print("\nCategorical features:", categorical_features)

# -----------------------------------
# 4. CREATE PREPROCESSING PIPELINE
# -----------------------------------

print("\nCreating preprocessing pipeline...")

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numerical_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# -----------------------------------
# 5. FIT ON TRAINING DATA ONLY
# -----------------------------------

print("\nFitting preprocessor on training data...")

X_train_processed = preprocessor.fit_transform(X_train)

print("Transforming testing data...")

X_test_processed = preprocessor.transform(X_test)

# -----------------------------------
# 6. SAVE PROCESSED DATA
# -----------------------------------

print("\nSaving processed datasets...")

save_npz(
    PROCESSED_DIR / "X_train.npz",
    X_train_processed
)

save_npz(
    PROCESSED_DIR / "X_test.npz",
    X_test_processed
)

np.save(PROCESSED_DIR / "y_train.npy", y_train)
np.save(PROCESSED_DIR / "y_test.npy", y_test)

joblib.dump(
    preprocessor,
    PROCESSED_DIR / "preprocessor.joblib"
)

# Save feature names
feature_names = preprocessor.get_feature_names_out()

pd.Series(feature_names).to_csv(
    PROCESSED_DIR / "feature_names.csv",
    index=False,
    header=["feature"]
)

# -----------------------------------
# 7. DISPLAY FINAL RESULTS
# -----------------------------------

print("\n--- PREPROCESSING RESULTS ---")

print("Training records:", X_train_processed.shape[0])
print("Testing records:", X_test_processed.shape[0])

print("Processed training features:", X_train_processed.shape[1])
print("Processed testing features:", X_test_processed.shape[1])

print("\nTraining label distribution:")
print(pd.Series(y_train).value_counts())

print("\nTesting label distribution:")
print(pd.Series(y_test).value_counts())

print("\nPreprocessing completed successfully!")
print("Processed files saved in data/processed/")
