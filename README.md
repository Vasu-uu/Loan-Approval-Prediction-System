# 🏦 Loan Approval Prediction System

> **An End-to-End Enterprise Machine Learning Pipeline & Interactive Glassmorphism Dashboard for Automated Credit Risk Assessment and Loan Eligibility Forecasting.**

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)
![Framework](https://img.shields.io/badge/Streamlit-1.25%2B-FF4B4B.svg)
![Machine Learning](https://img.shields.io/badge/Scikit--Learn-1.2%2B-F7931E.svg)
![Model Boosters](https://img.shields.io/badge/XGBoost-1.7%2B-008080.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📑 Table of Contents

- [Executive Summary](#-executive-summary)
- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
- [Dataset Schema & Features](#-dataset-schema--features)
- [Machine Learning Methodology](#-machine-learning-methodology)
- [Model Performance & Evaluation](#-model-performance--evaluation)
- [Installation & Setup Guide](#-installation--setup-guide)
- [Project Directory Structure](#-project-directory-structure)
- [Application User Guide](#-application-user-guide)
- [Module & Codebase Documentation](#-module--codebase-documentation)
- [Troubleshooting & FAQs](#-troubleshooting--faqs)
- [License & Acknowledgments](#-license--acknowledgments)

---

## 💡 Executive Summary

The **Loan Approval Prediction System** is a complete, production-grade artificial intelligence and machine learning solution designed to automate financial credit risk evaluations. By analyzing applicant demographics, employment background, income metrics, requested loan details, and credit history, the system predicts loan approval eligibility with high accuracy and low latency (< 1 second).

Built with **Python**, **Scikit-Learn**, **XGBoost**, and **Streamlit**, the application features a dark-themed glassmorphism interface equipped with real-time single-applicant risk scoring, interactive exploratory data analysis (EDA) dashboards, and bulk CSV batch prediction capabilities.

---

## 🏗️ System Architecture

The following diagram illustrates the data processing pipeline, machine learning model evaluation flow, artifact persistence, and interactive user interface delivery:

```mermaid
flowchart TD
    subgraph Data Layer
        A[dataset.csv] --> B[utils.load_data]
        B --> C[utils.clean_data]
    end

    subgraph Feature Engineering & Pipeline
        C --> D[utils.impute_missing_values]
        D --> E[utils.encode_features]
        E --> F[utils.scale_features]
    end

    subgraph Training & Evaluation Pipeline
        F --> G[train_test_split 80/20]
        G --> H[Model Benchmarking]
        H --> H1[Logistic Regression]
        H --> H2[Decision Tree]
        H --> H3[Random Forest]
        H --> H4[Gradient Boosting]
        H --> H5[XGBoost Classifier]
        H1 & H2 & H3 & H4 & H5 --> I[Select Model with Best Accuracy]
    end

    subgraph Artifact Serialization
        I --> J[loan_prediction_model.pkl]
        E --> K[encoders.pkl]
        F --> L[scaler.pkl]
        F --> M[feature_columns.pkl]
    end

    subgraph Presentation & Application Layer
        J & K & L & M --> N[Streamlit App app.py]
        O[User Input / CSV Batch] --> N
        N --> P[Single Prediction Tab]
        N --> Q[Analytics Dashboard Tab]
        N --> R[Batch Prediction Tab]
    end
```

---

## ✨ Key Features

- **Automated Model Selection & Training**: Trains 5 classifier algorithms (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost) and selects the best-performing model automatically based on test accuracy.
- **Robust Preprocessing Pipeline**: Built-in automated handling for missing values (median for numerical, mode for categorical), label encoding for qualitative features, and standard feature scaling.
- **Real-Time Risk Scoring**: Interactive input parameters with instant confidence score output and clear approval/rejection decision cards.
- **Explainable AI (XAI)**: Displays model feature importance rankings to help credit officers understand key drivers behind decision outputs.
- **Interactive EDA Dashboard**: Built-in data exploration charts (loan distribution, approval rates by credit history, income vs. loan amount scatter plots) powered by Plotly.
- **Batch Processing**: Allows financial analysts to upload a CSV file containing multiple applicant records, process predictions in bulk, and download structured results.
- **Premium UI Aesthetics**: Modern dark glassmorphism styling (`assets/styles.css`) customized for Streamlit.

---

## 📊 Dataset Schema & Features

The model trains on standard financial application datasets (`dataset.csv`). Below is the complete specification of the target variable and predictor attributes:

### 1. Target Variable
| Column Name | Data Type | Description | Values |
| :--- | :--- | :--- | :--- |
| `Loan_Status` | Categorical | Final decision on loan application | `Y` (Approved), `N` (Rejected) |

### 2. Predictor Features
| Column Name | Type | Processing Method | Description |
| :--- | :--- | :--- | :--- |
| `Gender` | Categorical | Imputed (Mode) + Label Encoded | Applicant gender (`Male`, `Female`) |
| `Married` | Categorical | Imputed (Mode) + Label Encoded | Marital status (`Yes`, `No`) |
| `Dependents` | Categorical | Imputed (Mode) + Label Encoded | Number of dependents (`0`, `1`, `2`, `3+`) |
| `Education` | Categorical | Label Encoded | Education level (`Graduate`, `Not Graduate`) |
| `Self_Employed` | Categorical | Imputed (Mode) + Label Encoded | Self-employment status (`Yes`, `No`) |
| `ApplicantIncome` | Numerical | Imputed (Median) + Standard Scaled | Primary applicant's monthly income ($) |
| `CoapplicantIncome`| Numerical | Imputed (Median) + Standard Scaled | Co-applicant's monthly income ($) |
| `LoanAmount` | Numerical | Imputed (Median) + Standard Scaled | Loan amount requested (in $1,000s) |
| `Loan_Amount_Term` | Numerical | Imputed (Median) + Standard Scaled | Term of loan in days (e.g., 360 days) |
| `Credit_History` | Categorical/Numeric | Imputed (Mode) | Credit guidelines met (`1.0` = Good, `0.0` = Bad) |
| `Property_Area` | Categorical | Label Encoded | Property location (`Urban`, `Semiurban`, `Rural`) |

---

## ⚙️ Machine Learning Methodology

1. **Data Preprocessing & Cleaning**:
   - Drops non-informative identifier columns (`Loan_ID`).
   - Removes exact duplicate records.
2. **Missing Value Handling**:
   - Numerical columns are filled with dataset median values to handle skewness.
   - Categorical attributes are imputed with mode (most frequent) values.
3. **Feature Transformations**:
   - `LabelEncoder` translates categorical strings to ordinal integers.
   - `StandardScaler` standardizes numeric variables to zero mean and unit variance.
4. **Model Comparison Suite**:
   - Stratified train-test split (80% training, 20% testing).
   - Evaluates classifiers across **Accuracy**, **Precision**, **Recall**, **F1 Score**, and **ROC-AUC**.
   - Model with the highest accuracy score is serialized to `loan_prediction_model.pkl`.

---

## 📈 Model Performance & Evaluation

When evaluated on test records, the benchmarked algorithms yield the following performance metrics:

| Model Algorithm | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **81.30%** | **0.7925** | **0.9767** | **0.8750** | **0.7812** | 🏆 **Selected** |
| Gradient Boosting | 78.86% | 0.7912 | 0.9302 | 0.8552 | 0.7494 | Candidate |
| Random Forest | 78.05% | 0.7889 | 0.9302 | 0.8537 | 0.7725 | Candidate |
| XGBoost Classifier | 75.61% | 0.7907 | 0.8837 | 0.8346 | 0.7410 | Candidate |
| Decision Tree | 71.54% | 0.8025 | 0.7558 | 0.7784 | 0.6908 | Candidate |

*(Note: Exact metrics may slightly vary depending on dataset versioning and random seeds).*

---

## 🚀 Installation & Setup Guide

### 1. System Prerequisites
- **Python 3.8+** (Python 3.10+ recommended)
- **Git**
- **pip** package manager

### 2. Environment Setup
Clone the repository and set up a virtual environment:

```bash
# Clone the repository
git clone https://github.com/your-username/loan-approval-prediction-system.git
cd "Loan Approval Prediction System"

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
Install all required Python packages using `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 4. Train the ML Model
Before running the Streamlit app, execute the training pipeline to generate model artifacts (`.pkl` files):

```bash
python train_model.py
```

*Output:*
```text
Starting Model Training Pipeline...
Dataset loaded successfully with shape: (614, 13)
Numerical columns: ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
Categorical columns: ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']

--- Model Evaluation ---
Best Model Selected: Logistic Regression with Accuracy: 0.8130

Artifacts saved successfully:
- loan_prediction_model.pkl
- scaler.pkl
- encoders.pkl
- feature_columns.pkl
Training Pipeline Complete!
```

### 5. Launch the Streamlit Web Application
Run the Streamlit server:

```bash
streamlit run app.py
```

Open your browser and navigate to: **`http://localhost:8501`**

---

## 📁 Project Directory Structure

```text
Loan Approval Prediction System/
├── assets/
│   └── styles.css             # Custom glassmorphism UI styles
├── reports/                   # Generated output reports (batch predictions)
├── dataset.csv                # Historical loan dataset used for training
├── train_model.py             # Machine learning pipeline & model training script
├── app.py                     # Main Streamlit web application dashboard
├── utils.py                   # Data cleaning, encoding, and scaling helper functions
├── requirements.txt           # Python dependencies list
├── .gitignore                 # Version control git ignore specifications
├── loan_prediction_model.pkl  # Serialized best trained ML model (generated)
├── scaler.pkl                 # Serialized StandardScaler object (generated)
├── encoders.pkl               # Serialized LabelEncoders & imputers dictionary (generated)
├── feature_columns.pkl        # Serialized feature column names list (generated)
└── README.md                  # Project documentation (this file)
```

---

## 🖥️ Application User Guide

### Tab 1: 🚀 Single Prediction
1. Open the left sidebar panel titled **📋 Application Form**.
2. Select applicant demographic details (*Gender, Marital Status, Dependents, Education, Self Employed, Property Area*).
3. Input financial details (*Applicant Income, Co-applicant Income, Requested Loan Amount, Loan Term, Credit History*).
4. Click **Predict Loan Status**.
5. View decision result:
   - ✅ **LOAN APPROVED**: Green alert banner with probability score and positive feedback.
   - ❌ **LOAN REJECTED**: Red alert banner with risk warning and corrective suggestions.
6. Scroll down to inspect the **Feature Importance** chart powered by Plotly.

### Tab 2: 📊 Analytics Dashboard
1. Navigate to the **Analytics Dashboard** tab.
2. View global dataset statistics:
   - Total applications analyzed.
   - Approval rate by Credit History status.
   - Distribution of requested Loan Amounts.
   - Income vs. Loan Amount relationship scatter plot.

### Tab 3: 📁 Batch Prediction
1. Navigate to the **Batch Prediction** tab.
2. Download the sample CSV template or upload your custom CSV file containing multiple applicant records.
3. Click **Process Batch Predictions**.
4. Preview the resulting table containing predicted `Loan_Status_Predicted` and `Approval_Probability`.
5. Click **Download Results as CSV** to export the generated predictions report.

---

## 🛠️ Module & Codebase Documentation

### 1. `utils.py`
Contains modular, reusable functions for preprocessing and artifact management:
- [`load_data(filepath)`](file:///c:/Users/Vasu/Desktop/Loan%20Approval%20Prediction%20System/utils.py#L6-L12): Reads CSV data safely.
- [`clean_data(df)`](file:///c:/Users/Vasu/Desktop/Loan%20Approval%20Prediction%20System/utils.py#L14-L19): Removes duplicates and drops non-predictive identifier columns (`Loan_ID`).
- [`impute_missing_values(df, num_cols, cat_cols, impute_values=None)`](file:///c:/Users/Vasu/Desktop/Loan%20Approval%20Prediction%20System/utils.py#L21-L48): Imputes missing entries using stored or calculated median/mode values.
- [`encode_features(df, cat_cols, encoders=None)`](file:///c:/Users/Vasu/Desktop/Loan%20Approval%20Prediction%20System/utils.py#L50-L75): Performs label encoding with fallback handling for unseen categories during inference.
- [`scale_features(df, num_cols, scaler=None)`](file:///c:/Users/Vasu/Desktop/Loan%20Approval%20Prediction%20System/utils.py#L77-L93): Standardizes numerical features using `StandardScaler`.
- [`save_artifact(obj, filepath)`](file:///c:/Users/Vasu/Desktop/Loan%20Approval%20Prediction%20System/utils.py#L95-L97) / [`load_artifact(filepath)`](file:///c:/Users/Vasu/Desktop/Loan%20Approval%20Prediction%20System/utils.py#L99-L101): Utilities for model serialization via `joblib`.

### 2. `train_model.py`
Executes end-to-end training and evaluation:
- Loads `dataset.csv`.
- Runs data cleaning and transformation.
- Evaluates multiple classifiers (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`, `XGBClassifier`).
- Prints performance comparison matrix.
- Saves model artifacts to root workspace.

### 3. `app.py`
Streamlit application controller:
- Loads pickled model artifacts with `@st.cache_resource` for maximum response speed.
- Renders responsive glassmorphism tabs and metric tiles.
- Integrates Plotly charts for interactive data visualization.

---

## ❓ Troubleshooting & FAQs

<details>
<summary><b>Q: Why do I see "Model artifacts not found!" error on starting app.py?</b></summary>
<br>
<b>A:</b> You need to run the model training script first to generate the pickle model files:
```bash
python train_model.py
```
After the script outputs <code>Training Pipeline Complete!</code>, restart your Streamlit server.
</details>

<details>
<summary><b>Q: How can I retrain the model on a custom dataset?</b></summary>
<br>
<b>A:</b> Replace <code>dataset.csv</code> with your dataset (ensuring the column names match the schema above), then run <code>python train_model.py</code>.
</details>

<details>
<summary><b>Q: Can I run this system in Docker or deploy to Streamlit Community Cloud?</b></summary>
<br>
<b>A:</b> Yes! The project includes a self-contained <code>requirements.txt</code>. For Streamlit Community Cloud, simply connect your GitHub repository and set <code>app.py</code> as the main file entry point.
</details>

---

## 📄 License & Acknowledgments

This project is licensed under the **MIT License** - see the LICENSE file for details.

### Acknowledgments
- **Dataset Source**: Standard Kaggle / Financial institution loan approval dataset.
- **UI Design**: Inspired by modern Glassmorphism UI trends.
- **Libraries**: Built with [Streamlit](https://streamlit.io/), [Scikit-Learn](https://scikit-learn.org/), [XGBoost](https://xgboost.readthedocs.io/), and [Plotly](https://plotly.com/).
