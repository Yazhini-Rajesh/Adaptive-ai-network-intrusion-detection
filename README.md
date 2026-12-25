# Drift-Aware and Explainable AI-Based Network Intrusion Detection System

## Project Overview

This project develops an AI-based Network Intrusion Detection System (NIDS) using the UNSW-NB15 dataset.

The system detects malicious network traffic through machine learning, identifies different attack categories, monitors concept drift, and provides explainable predictions using SHAP.

## Key Features

- Binary network intrusion detection (Normal vs Attack)
- Multiclass attack classification across 10 categories
- Logistic Regression, Random Forest and XGBoost models
- Concept drift detection using ADWIN
- Adaptive model retraining
- Explainable AI using SHAP
- Interactive Streamlit dashboard

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- River
- SHAP
- Streamlit
- Matplotlib and Seaborn

## Dataset

UNSW-NB15 dataset.

Official source: https://research.unsw.edu.au/projects/unsw-nb15-dataset

The dataset is not included in this repository. Please obtain it from the official source and place the required CSV files in `data/raw/`.

## Multiclass Model Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression (SGD) | 64.13% | 36.56% |
| Random Forest | 74.84% | 48.30% |
| XGBoost | 76.93% | 51.56% |

XGBoost achieved the best multiclass performance among the evaluated models.

## Project Status

- Binary classification: Completed
- Multiclass classification: Completed
- Concept drift detection: Implemented
- Adaptive retraining: Implemented
- SHAP explainability: Implemented
- Streamlit dashboard: Implemented; further integration ongoing

## How to Run

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   `pip install -r requirements.txt`

4. Download the UNSW-NB15 dataset from its official source.
5. Run the preprocessing scripts.
6. Train the models.
7. Launch the dashboard:

   `python -m streamlit run app.py`

## Author

Final Year Individual Project


