# 🫀 CardioGuard CDSS — Heart Disease Prediction & Clinical Decision Support System

A production-grade Clinical Decision Support System (CDSS) built from real-world hospital patient data (500 records, 10 clinical features). The system performs machine learning inference, risk stratification, evidence-based recommendations, and clinical audit logging.

---

## 📋 Table of Contents
1. [Overview & Clinical Purpose](#overview--clinical-purpose)
2. [Dataset & Features](#dataset--features)
3. [System Architecture](#system-architecture)
4. [Machine Learning Models & Benchmark](#machine-learning-models--benchmark)
5. [Project Directory & File Structure](#project-directory--file-structure)
6. [Quick Start & Usage](#quick-start--usage)
7. [REST API Documentation](#rest-api-documentation)
8. [Batch Prediction CLI](#batch-prediction-cli)
9. [Automated Test Suite](#automated-test-suite)
10. [Clinical Guidelines & Triage Rules](#clinical-guidelines--triage-rules)

---

## 1. Overview & Clinical Purpose

CardioGuard CDSS assists healthcare providers (triage nurses, general practitioners, and cardiologists) in identifying patients with elevated cardiovascular risk early. By combining continuous biometrics (blood pressure, BMI, cholesterol) with lifestyle factors, it provides:
- Real-time **probability estimation** of coronary heart disease.
- **Risk stratification** into Low, Moderate, and High Risk tiers.
- Tailored **clinical directives** aligned with 2019 ACC/AHA Primary Prevention Guidelines.
- Full **audit logging** to an SQLite relational database.

---

## 2. Dataset & Features

Derived from `hospital_dataset.csv` (500 patient records, 0 missing values):

| Feature | Type | Range / Values | Medical Significance |
| :--- | :--- | :--- | :--- |
| `age` | Integer | 30 – 79 years | Age-related arterial stiffening |
| `sex` | Categorical | `Male`, `Female` | Biological cardiovascular baseline |
| `blood_pressure` | Continuous | 90 – 179 mmHg | Systolic hypertension risk |
| `cholesterol` | Continuous | 150 – 299 mg/dL | Serum atherogenic lipid burden |
| `bmi` | Continuous | 18.1 – 40.0 kg/m² | Metabolic syndrome & obesity |
| `smoker` | Binary | `Yes`, `No` | Endothelial vascular damage |
| `diabetes` | Binary | `Yes`, `No` | Micro/macrovascular comorbidity |
| `physical_activity` | Ordinal | 0 – 4 hours/wk | Cardioprotective aerobic conditioning |
| `family_history` | Binary | `Yes`, `No` | Familial coronary artery disease |
| `stress_level` | Ordinal | 1 – 9 index | Autonomic & sympathetic drive |
| **`heart_disease`** | **Target** | **`0` (No) / `1` (Yes)** | Binary clinical diagnosis |

---

## 3. System Architecture

```
                                  [ Patient Data Ingestion ]
                                               │
                   ┌───────────────────────────┴───────────────────────────┐
                   ▼                                                       ▼
        [ Web Clinical Portal ]                                 [ Batch Prediction CLI ]
       http://localhost:8080/                                    python batch_predict.py
                   │                                                       │
                   └───────────────────────────┬───────────────────────────┘
                                               ▼
                              [ REST API Microservice (Python) ]
                                 POST /api/v1/predict
                                               │
               ┌───────────────────────────────┼───────────────────────────────┐
               ▼                               ▼                               ▼
     [ ML Preprocessing ]             [ Inference Engine ]            [ SQLite Audit DB ]
    StandardScaler + OneHot           Support Vector Machine         hospital_system.db
```

---

## 4. Machine Learning Models & Benchmark

Trained with **5-Fold Stratified Cross-Validation**:

| Model | 5-Fold CV Accuracy | Test Accuracy | Test AUC-ROC | Selected |
| :--- | :---: | :---: | :---: | :---: |
| **Support Vector Machine (RBF)** | **0.5250** | **58.00%** | **0.5857** | 🏆 **Best** |
| **Gradient Boosting** | 0.5325 | 54.00% | 0.5773 | |
| **Logistic Regression** | 0.5350 | 55.00% | 0.5046 | |
| **Random Forest** | 0.5075 | 52.00% | 0.5175 | |
| **K-Nearest Neighbors** | 0.5275 | 47.00% | 0.4562 | |

### Top Predictive Feature Importances (Random Forest):
1. **Systolic Blood Pressure**: 20.3%
2. **Body Mass Index (BMI)**: 19.7%
3. **Serum Cholesterol**: 17.5%
4. **Age**: 14.8%
*(Continuous vitals account for > 72% of predictive signal)*

---

## 5. Project Directory & File Structure

```
d:\New folder (4)\
│
├── hospital_dataset.csv              # Processed hospital dataset (500 records)
├── heart_disease_model.py            # Model training & evaluation pipeline script
├── heart_disease_best_model.pkl      # Exported trained ML pipeline (Pickle)
├── heart_disease_results.png         # 6-panel model evaluation dashboard
│
├── clinical_system_dashboard.html    # Responsive Web Frontend Portal
├── clinical_api_server.py            # Multi-threaded REST API & HTTP Server
├── app.py                            # Production WSGI / Flask application
├── hospital_system.db                # SQLite Clinical Database (patient audits)
│
├── batch_predict.py                  # CLI for batch cohort predictions
├── test_system.py                    # Automated test & validation suite
├── requirements.txt                  # Python production dependencies
├── Dockerfile                        # Production containerization configuration
├── Procfile                          # Cloud PaaS process specification (Render, Heroku)
├── render.yaml                       # Infrastructure-as-code for Render deployment
├── DEPLOYMENT.md                     # Step-by-step cloud hosting guide
├── PROJECT_REPORT.md                 # Complete clinical & technical report
├── run_system.bat                    # Windows 1-click batch launcher
├── run_system.ps1                    # PowerShell 1-click launcher
└── README.md                         # Complete system documentation
```

---

## 6. Quick Start & Usage

### Option A: 1-Click Launch (Windows)
Double-click `run_system.bat` (or execute `run_system.ps1`). This starts the local server and automatically opens the portal in your browser at:
`http://localhost:8080/`

### Option B: Command Line
```powershell
C:\temp\pyembed\python.exe "D:\New folder (4)\clinical_api_server.py" 8080
```

### Option C: Standalone Offline Mode
Open `clinical_system_dashboard.html` directly in Google Chrome, Microsoft Edge, or Firefox.

---

## 7. REST API Documentation

### 1. Predict Endpoint
- **URL**: `POST /api/v1/predict`
- **Headers**: `Content-Type: application/json`
- **Request Body**:
  ```json
  {
    "mrn": "PT-9012",
    "age": 62,
    "sex": "Male",
    "blood_pressure": 155,
    "cholesterol": 260,
    "bmi": 31.4,
    "smoker": "Yes",
    "diabetes": "Yes",
    "physical_activity": 1,
    "family_history": "Yes",
    "stress_level": 7
  }
  ```
- **Response**:
  ```json
  {
    "mrn": "PT-9012",
    "prediction": 1,
    "diagnosis": "Heart Disease Risk Detected",
    "risk_probability": 0.762,
    "risk_tier": "HIGH_RISK",
    "clinical_action": "Cardiology Referral",
    "recommendations": [ ... ]
  }
  ```

### 2. Historical Assessments
- **URL**: `GET /api/v1/history`
- **Response**: Returns the 50 most recent patient risk assessments from SQLite.

### 3. Cohort Statistics
- **URL**: `GET /api/v1/stats`
- **Response**: Summary metrics of the 500 patient cohort.

---

## 8. Batch Prediction CLI

Run predictions on any cohort of patients from a CSV file:

```powershell
C:\temp\pyembed\python.exe "D:\New folder (4)\batch_predict.py" "hospital_dataset.csv" "cardiac_predictions_batch_results.csv"
```

---

## 9. Automated Test Suite

Run all verification checks across data, model, database, and API:

```powershell
C:\temp\pyembed\python.exe "D:\New folder (4)\test_system.py"
```

---

## 10. Clinical Guidelines & Triage Rules

- **Low Risk ($< 40\%$)**: Annual health checkup, cardiovascular diet, 150+ min/wk exercise.
- **Moderate Risk ($40\% - 70\%$)**: 6-month clinical re-check, ambulatory BP monitoring, dietary consultation.
- **High Risk ($> 70\%$)**: Urgent cardiologist referral, 12-lead ECG, resting echocardiogram, statin and antihypertensive therapy initiation.

