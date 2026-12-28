# Drift-Aware and Explainable AI-Based Network Intrusion Detection System

## 1. Project Overview

The **Drift-Aware and Explainable AI-Based Network Intrusion Detection System (NIDS)** is a machine-learning-based cybersecurity project designed to identify malicious network activity and adapt to changes in network traffic patterns.

Traditional intrusion detection models may lose accuracy when network behaviour changes over time. This project addresses that challenge by incorporating concept drift detection and adaptive learning.

The system also uses SHAP (SHapley Additive exPlanations) to explain model predictions and provides an interactive Streamlit dashboard for visualizing model performance, detecting drift, exploring explanations, and testing predictions.

The project uses the **UNSW-NB15 dataset** for training and evaluation.

## 2. Project Objectives

- Develop a machine-learning-based network intrusion detection system.
- Classify network traffic as normal or malicious.
- Identify different categories of network attacks.
- Detect changes in data patterns using the ADWIN drift detection algorithm.
- Implement adaptive learning using incremental model updates.
- Explain model predictions using SHAP.
- Develop an interactive dashboard using Streamlit.
- Evaluate the performance of the implemented models.

## 3. Key Features

### Binary Classification
Classifies network traffic into two categories:
- Normal
- Attack

### Multiclass Classification
Predicts the category of a network attack using a separate multiclass classification model.

### Concept Drift Detection
Uses the ADWIN algorithm to monitor changes in prediction errors and identify potential concept drift.

### Adaptive Learning
Uses an incremental SGD classifier to update the model as new labelled observations become available.

### Explainable AI
Uses SHAP to identify important features influencing model predictions and generate individual prediction explanations.

### Interactive Dashboard
Provides a Streamlit interface with the following sections:
- Home
- Model Performance
- Concept Drift
- Explainable AI
- Interactive Prediction

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and preprocessing |
| XGBoost | Gradient boosting classification |
| River | Concept drift detection |
| ADWIN | Drift detection algorithm |
| SHAP | Model explainability |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Interactive dashboard |
| Joblib | Model serialization |
| Git and GitHub | Version control |

## 5. Dataset

This project uses the **UNSW-NB15 dataset**, a network intrusion detection dataset containing normal network traffic and different categories of malicious activities.

Dataset source:

https://research.unsw.edu.au/projects/unsw-nb15-dataset

The official training and testing CSV files are used.

The dataset includes:
- Network traffic features
- Protocol information
- Service information
- Connection state information
- Binary class labels
- Attack category labels

The dataset is used for both binary and multiclass classification.

**Note:** The dataset files are not included in this GitHub repository. Download them from the official UNSW-NB15 source and place the training and testing CSV files inside `data/raw/`.

Expected filenames:

```text
UNSW_NB15_training-set.csv
UNSW_NB15_testing-set.csv
```

## 6. System Methodology

The project follows these major stages:

1. **Dataset Collection:** Obtain the UNSW-NB15 training and testing datasets.
2. **Data Preprocessing:** Handle categorical and numerical features, encode categorical variables, and prepare model inputs.
3. **Binary Classification:** Train Logistic Regression, Random Forest, and XGBoost models to classify normal and malicious traffic.
4. **Multiclass Classification:** Train a separate XGBoost model to predict attack categories.
5. **Concept Drift Detection:** Use ADWIN to identify changes in prediction error patterns.
6. **Adaptive Learning:** Use incremental SGD learning to update the model when new labelled data becomes available.
7. **Explainable AI:** Apply SHAP to understand feature contributions to predictions.
8. **Dashboard Development:** Integrate the system components into a Streamlit dashboard.
9. **Evaluation:** Evaluate classification performance and visualize results.

## 7. Machine Learning Models

The project implements the following classification algorithms:

- Logistic Regression
- Random Forest
- XGBoost
- Incremental SGD Classifier for adaptive learning

Binary classification and multiclass classification use separate preprocessing pipelines and models.

## 8. Concept Drift and Adaptive Learning

Concept drift occurs when the statistical characteristics of data change over time, potentially reducing the performance of a previously trained model.

This project uses:

- **ADWIN:** Monitors a stream of prediction errors and detects statistically significant changes.
- **Incremental SGD:** Updates the model using newly available labelled observations.
- **Recent Data Buffer:** Maintains recent observations for retraining when drift is detected.

The drift detection component is also tested using a controlled synthetic data experiment.

Adaptive evaluation uses a prequential approach: the model predicts first, then receives the label and updates. Therefore, its results should be interpreted separately from ordinary batch evaluation.

## 9. Explainable AI Using SHAP

SHAP is used to interpret the predictions made by the Random Forest binary classifier.

The explainability module provides:

- Global feature importance
- SHAP summary plot
- Individual prediction explanation
- SHAP waterfall plot
- SHAP force plot

These visualizations help identify which network traffic features contribute to a prediction.

## 10. Project Structure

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
│   ├── final_evaluation/
│   └── model performance and drift outputs
│
├── screenshots/
│   ├── home.png
│   ├── model_performance.png
│   ├── concept_drift.png
│   ├── explainable_ai.png
│   └── interactive_prediction.png
│
├── preprocessing.py
├── compare_models.py
├── adwin_drift_detection.py
├── adaptive_retraining.py
├── shap_explainability.py
├── shap_individual_explanation.py
├── final_evaluation.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

Generated datasets, trained model files, and evaluation outputs are stored locally and excluded from GitHub using `.gitignore`.

## 11. Installation and Setup

### Prerequisites

- Python
- Visual Studio Code
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/Yazhini-Rajesh/Adaptive-ai-network-intrusion-detection.git
```

### Step 2: Open the Project Folder

```bash
cd Adaptive-ai-network-intrusion-detection
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then activate the environment again.

### Step 5: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6: Add the Dataset

Download the UNSW-NB15 training and testing CSV files from the official dataset source and place them in:

```text
data/raw/
```

## 12. Running the Project

Run the required scripts from the project root directory with the virtual environment activated.

### Data Preprocessing

```bash
python preprocessing.py
```

### Model Comparison

```bash
python compare_models.py
```

### ADWIN Drift Detection Experiment

```bash
python adwin_drift_detection.py
```

### Adaptive Learning and Retraining

```bash
python adaptive_retraining.py
```

### SHAP Explainability

```bash
python shap_explainability.py
```

### Individual SHAP Explanation

```bash
python shap_individual_explanation.py
```

### Final Evaluation

```bash
python final_evaluation.py
```

### Launch the Streamlit Dashboard

```bash
python -m streamlit run app.py
```

Open the local address displayed in the terminal, usually:

```text
http://localhost:8501
```

Run the preprocessing and model-training scripts before launching the dashboard if the required generated files are not already present.

## 13. Dashboard Screenshots

### Home Page

![Home Page](screenshots/home.png)

### Model Performance

![Model Performance](screenshots/model_performance.png)

### Concept Drift Detection

![Concept Drift](screenshots/concept_drift.png)

### Explainable AI - SHAP

![Explainable AI](screenshots/explainable_ai.png)

### Interactive Prediction

![Interactive Prediction](screenshots/interactive_prediction.png)

## 14. Evaluation

The project evaluates the implemented models using standard classification metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- False Positive Rate

The binary classification models are evaluated on the held-out test dataset. Multiclass classification is evaluated separately.

Adaptive learning is evaluated using prequential prediction, where each observation is predicted before its label is used for model updating. Its results are therefore not directly equivalent to batch test-set results.

Detailed evaluation outputs and visualizations are generated locally in the `reports/` directory.

## 15. Limitations

- The project uses the UNSW-NB15 dataset rather than live network traffic.
- Interactive predictions use preprocessed test records.
- Adaptive learning assumes that the true label becomes available after prediction.
- Drift detection results depend on the incoming data and configured parameters.
- The system has not been deployed in a production network environment.

## 16. Future Enhancements

- Integration with live network traffic monitoring.
- Evaluation using additional intrusion detection datasets.
- More advanced online learning algorithms.
- Improved drift detection and adaptive retraining strategies.
- Deployment as a web-based cybersecurity monitoring application.

## 17. References

1. Moustafa, N., and Slay, J. (2015). *UNSW-NB15: A Comprehensive Data Set for Network Intrusion Detection Systems.* Military Communications and Information Systems Conference.

2. Bifet, A., and Gavaldà, R. (2007). *Learning from Time-Changing Data with Adaptive Windowing.* SIAM International Conference on Data Mining.

3. Lundberg, S. M., and Lee, S. I. (2017). *A Unified Approach to Interpreting Model Predictions.* Advances in Neural Information Processing Systems.

4. Ring, M., Wunderlich, S., Scheuring, D., Landes, D., and Hotho, A. (2019). *A Survey of Network-Based Intrusion Detection Data Sets.* Computers & Security.

## 18. Author

**Yazhini Rajesh**

 Individual Project

GitHub Repository:

https://github.com/Yazhini-Rajesh/Adaptive-ai-network-intrusion-detection

---

*This project was developed for academic and educational purposes as a individual project.*