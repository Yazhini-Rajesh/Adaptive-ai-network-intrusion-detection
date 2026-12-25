
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from scipy.sparse import save_npz, csr_matrix

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

TRAIN_PATH = "data/raw/UNSW_NB15_training-set.csv"
TEST_PATH = "data/raw/UNSW_NB15_testing-set.csv"

OUTPUT_DIR = "data/processed_multiclass"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading UNSW-NB15 datasets...")

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)

# --------------------------------------------------
# 3. CHECK TARGET
# --------------------------------------------------

TARGET = "attack_cat"

if TARGET not in train_df.columns or TARGET not in test_df.columns:
    raise ValueError("attack_cat column is missing.")

if train_df[TARGET].isna().any() or test_df[TARGET].isna().any():
    raise ValueError("Missing values found in attack_cat.")

# --------------------------------------------------
# 4. SEPARATE FEATURES AND TARGET
# --------------------------------------------------

# Exclude:
# id         - record identifier
# attack_cat - target column
# label      - binary target (prevents data leakage)

excluded_columns = ["id", "attack_cat", "label"]

X_train = train_df.drop(
    columns=excluded_columns,
    errors="ignore"
)

X_test = test_df.drop(
    columns=excluded_columns,
    errors="ignore"
)

y_train_text = train_df[TARGET].astype(str)
y_test_text = test_df[TARGET].astype(str)

# Ensure the test data has the same feature columns and order
X_test = X_test.reindex(columns=X_train.columns)

print("Feature count:", X_train.shape[1])

# --------------------------------------------------
# 5. ENCODE ATTACK CATEGORIES
# --------------------------------------------------

label_encoder = LabelEncoder()

y_train = label_encoder.fit_transform(y_train_text)

# Ensure all test categories exist in training categories
unknown_labels = set(y_test_text.unique()) - set(label_encoder.classes_)

if unknown_labels:
    raise ValueError(
        f"Unknown test categories not found in training data: {unknown_labels}"
    )

y_test = label_encoder.transform(y_test_text)

print("\nClass mapping:")

for index, category in enumerate(label_encoder.classes_):
    print(index, "=", category)

# --------------------------------------------------
# 6. IDENTIFY FEATURE TYPES
# --------------------------------------------------

categorical_columns = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numeric_columns = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nNumeric features:", len(numeric_columns))
print("Categorical features:", len(categorical_columns))

# --------------------------------------------------
# 7. BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ]
)

# Fit ONLY on training features
print("\nFitting preprocessing pipeline...")

X_train_processed = preprocessor.fit_transform(X_train)

# Transform test features using the same fitted pipeline
X_test_processed = preprocessor.transform(X_test)

# --------------------------------------------------
# 8. SAVE PROCESSED DATA
# --------------------------------------------------

print("\nSaving processed datasets...")

save_npz(
    os.path.join(OUTPUT_DIR, "X_train.npz"),
    csr_matrix(X_train_processed)
)

save_npz(
    os.path.join(OUTPUT_DIR, "X_test.npz"),
    csr_matrix(X_test_processed)
)

np.save(
    os.path.join(OUTPUT_DIR, "y_train.npy"),
    y_train
)

np.save(
    os.path.join(OUTPUT_DIR, "y_test.npy"),
    y_test
)

joblib.dump(
    preprocessor,
    os.path.join(OUTPUT_DIR, "preprocessor.joblib")
)

joblib.dump(
    label_encoder,
    os.path.join(OUTPUT_DIR, "label_encoder.joblib")
)

feature_names = preprocessor.get_feature_names_out()

pd.DataFrame(
    {"feature_name": feature_names}
).to_csv(
    os.path.join(OUTPUT_DIR, "feature_names.csv"),
    index=False
)

pd.DataFrame(
    {
        "class_index": np.arange(len(label_encoder.classes_)),
        "attack_category": label_encoder.classes_
    }
).to_csv(
    os.path.join(OUTPUT_DIR, "class_mapping.csv"),
    index=False
)

# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

print("\nMULTICLASS PREPROCESSING COMPLETED!")

print("Training feature shape:", X_train_processed.shape)
print("Testing feature shape:", X_test_processed.shape)

print("\nTraining class distribution:")
print(pd.Series(y_train_text).value_counts())

print("\nTesting class distribution:")
print(pd.Series(y_test_text).value_counts())

print("\nFiles saved in:", OUTPUT_DIR)
