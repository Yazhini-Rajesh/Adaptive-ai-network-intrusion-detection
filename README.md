# Drift-Aware and Explainable AI-Based Network Intrusion Detection System

## Project Overview

This project develops a machine-learning-based Network Intrusion Detection System (NIDS) to identify malicious network traffic, detect changing traffic patterns, and explain model predictions.

It uses the UNSW-NB15 dataset and combines binary classification, multiclass attack classification, concept drift detection, adaptive learning, and Explainable AI.

## Objectives

- Detect normal and malicious network traffic.
- Classify network traffic into different attack categories.
- Detect concept drift using ADWIN.
- Demonstrate adaptive model updating.
- Explain predictions using SHAP.
- Provide an interactive Streamlit dashboard.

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

**UNSW-NB15 Network Intrusion Detection Dataset**

Official source: https://research.unsw.edu.au/projects/unsw-nb15-dataset

The dataset contains normal network traffic and multiple attack categories. Please refer to the official dataset documentation for details and citation requirements.

## System Modules

### 1. Data Preprocessing
- Data inspection and cleaning.
- Categorical feature encoding.
- Feature transformation.
- Training and testing data preparation.

### 2. Binary Classification
- Logistic Regression
- Random Forest
- XGBoost

### 3. Multiclass Classification
Predicts network traffic categories using XGBoost.

### 4. Concept Drift Detection
Uses the ADWIN algorithm to detect changes in prediction error.

### 5. Adaptive Learning
Uses an incremental SGD classifier and updates the model when drift is detected.

### 6. Explainable AI
Uses SHAP to identify important features and explain individual predictions.

### 7. Interactive Dashboard
The Streamlit dashboard includes:
- Home
- Model Performance
- Concept Drift
- Explainable AI
- Interactive Prediction

## Project Structure

```text
AI-Based Network Intrusion Detection System/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── processed_multiclass/
│
├── reports/
│   ├── shap/
│   ├── multiclass/
│   └── final_evaluation/
│
├── app.py
├── preprocessing.py
├── compare_models.py
├── adwin_drift_detection.py
├── adaptive_retraining.py
├── shap_explainability.py
├── shap_individual_explanation.py
├── final_evaluation.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Yazhini-Rajesh/Adaptive-ai-network-intrusion-detection.git
cd Adaptive-ai-network-intrusion-detection
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the UNSW-NB15 dataset from its official source and place the training and testing CSV files in `data/raw/`.

## Running the Project

Run the Streamlit dashboard:

```bash
python -m streamlit run app.py
```

## Evaluation

The project evaluates classification models using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC for binary classification
- Confusion matrices
- Classification reports

The adaptive model uses prequential evaluation, in which predictions are made before model updates. Its metrics should be interpreted separately from batch-evaluated models.

## Limitations

- Predictions currently use preprocessed test records.
- Live packet capture is not implemented.
- Adaptive learning assumes labels become available after predictions.
- Concept drift experiments should be interpreted according to their data-generation and evaluation setup.

## Future Enhancements

- Evaluation on additional network traffic datasets.
- More realistic streaming evaluation.
- Improved drift adaptation strategies.
- Deployment in a controlled network monitoring environment.

## Author

Yazhini Rajesh

 Individual Project
