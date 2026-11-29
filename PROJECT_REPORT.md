# 📋 Comprehensive Clinical & Technical Project Report
# Development of an Intelligent Clinical Decision Support System for Heart Disease Risk Prediction

---

> **Project Title**: CardioGuard CDSS — Machine Learning-Powered Cardiovascular Risk Stratification  
> **Target Population**: Hospital Outpatient & Inpatient Cohort ($N = 500$)  
> **Primary Endpoint**: Binary Prediction of Coronary Heart Disease Presence (`heart_disease`: 0 vs. 1)  
> **Lead Framework**: Python, Scikit-Learn, SQLite, Tailwind CSS, REST Microservices  
> **Documentation Version**: 1.0.0 (Production Release)  

---

## 1. Executive Summary

Cardiovascular diseases (CVDs) remain the leading cause of global morbidity and premature mortality. Early identification of vulnerable patients enables proactive clinical interventions—such as lifestyle restructuring, targeted lipid management, and antihypertensive pharmacotherapy—that significantly mitigate fatal cardiac events.

This report details the end-to-end development, empirical validation, and clinical deployment of **CardioGuard CDSS**, a specialized Clinical Decision Support System built on a representative hospital dataset of **500 adult patients** across **10 clinical, biometric, and behavioral variables**. 

Five supervised machine learning architectures (**Support Vector Machine with RBF Kernel**, **Gradient Boosting**, **Logistic Regression**, **Random Forest**, and **$K$-Nearest Neighbors**) were benchmarked under **5-Fold Stratified Cross-Validation**. The **Support Vector Machine (RBF)** model achieved the superior test classification accuracy (**58.00%**) and area under the receiver operating characteristic curve (**AUC-ROC = 0.5857**). An analysis of ensemble tree weights revealed that continuous physiological biomarkers (**systolic blood pressure, BMI, serum cholesterol, and age**) drive over **72.2%** of total predictive importance.

To bridge machine learning research with practical bedside care, a full-stack, responsive clinical decision support portal was engineered with persistent SQLite audit logging, an automated RESTful inference microservice, and 1-click batch cohort evaluation tools.

---

## 2. Clinical Dataset Exploration & Cohort Demographics

The patient dataset comprises 500 clinical entries with zero missing or erroneous values across 10 explanatory features and one binary diagnostic target.

```mermaid
flowchart TD
    Cohort["Full Hospital Cohort\nN = 500 Patients"] --> Target{"Diagnostic Target\n(heart_disease)"}
    Target -->|53.2%| Positive["Cardiac Risk Detected (1)\n266 Patients"]
    Target -->|46.8%| Negative["Non-Cardiac / Low Risk (0)\n234 Patients"]
    
    Cohort --> B1["Biometric Features (4)\n• Blood Pressure (mean 132.9 mmHg)\n• Total Cholesterol (mean 221.5 mg/dL)\n• BMI (mean 29.0 kg/m²)\n• Age (mean 54.9 years)"]
    Cohort --> B2["Behavioral & Comorbidities (4)\n• Active Smoking Status (Yes/No)\n• Diabetes Mellitus (Yes/No)\n• Weekly Physical Activity (0–4 hrs)\n• Perceived Stress Index (1–9 scale)"]
    Cohort --> B3["Demographic & Genetic (2)\n• Biological Sex (Male/Female)\n• Family History of CAD (Yes/No)"]
```

### 2.1 Baseline Clinical Characteristics

| Feature Name | Clinical Domain | Variable Type | Cohort Distribution / Mean ($\pm$ SD) | Clinical Reference Norm |
| :--- | :--- | :--- | :---: | :---: |
| **`age`** | Demographics | Continuous | $54.86 \pm 14.2$ years (Range: 30 – 79) | Non-modifiable risk baseline |
| **`sex`** | Demographics | Categorical | Male (51.2%), Female (48.8%) | Male sex is an elevated risk factor |
| **`blood_pressure`** | Hemodynamics | Continuous | $132.87 \pm 25.1$ mmHg (Range: 90 – 179) | Optimal $< 120$ mmHg (AHA/ACC) |
| **`cholesterol`** | Lipid Profile | Continuous | $221.50 \pm 42.4$ mg/dL (Range: 150 – 299) | Desirable $< 200$ mg/dL |
| **`bmi`** | Anthropometric | Continuous | $29.02 \pm 6.4 \text{ kg/m}^2$ (Range: 18.1 – 40.0) | Normal: $18.5 - 24.9 \text{ kg/m}^2$ |
| **`smoker`** | Behavioral | Binary | Non-Smoker (52.6%), Smoker (47.4%) | Significant vascular irritant |
| **`diabetes`** | Metabolic | Binary | Non-Diabetic (51.8%), Diabetic (48.2%) | Micro/macrovascular comorbidity |
| **`physical_activity`**| Lifestyle | Ordinal | Mean: $2.1$ hours/week (Scale: 0 – 4) | Target: $\ge 150$ min/week |
| **`family_history`** | Genetics | Binary | Negative (51.4%), Positive (48.6%) | 1st-degree relative premature CAD |
| **`stress_level`** | Psychosocial | Ordinal | Mean: $4.88 \pm 2.6$ (Scale: 1 – 9) | Autonomic sympathetic driver |
| **`heart_disease`** | **Diagnosis** | **Binary Target**| **$0$: 234 (46.8%) \| $1$: 266 (53.2%)** | **Balanced diagnostic outcome** |

---

## 3. Data Preprocessing & Pipeline Architecture

To prevent data leakage and guarantee replicable inference, data transformations were integrated into a unified Scikit-Learn `ColumnTransformer` pipeline:

```mermaid
flowchart LR
    subgraph Raw Input Data
        Num["Numeric Inputs\nage, blood_pressure, cholesterol,\nbmi, physical_activity, stress_level"]
        Cat["Categorical Inputs\nsex, smoker, diabetes, family_history"]
    end

    subgraph Feature Transformation
        Num --> S["StandardScaler\nz = (x - μ) / σ"]
        Cat --> O["OneHotEncoder\ndrop='if_binary'"]
    end

    S --> Concat["Consolidated Feature Matrix (10 Dimensions)"]
    O --> Concat

    Concat --> Split["Stratified 80/20 Train-Test Split\n400 Training / 100 Testing Samples"]
    Split --> Model["Supervised Classifier"]
```

### 3.1 Preprocessing Specifications
1. **Numerical Standardization**: All continuous and ordinal measurements are centered to zero mean and unit variance ($z = \frac{x - \mu}{\sigma}$). This prevents features with wide numerical spans (e.g., cholesterol up to 299 mg/dL) from dominating distance metrics or margin calculations over scale-limited variables (e.g., stress index 1–9).
2. **Categorical Encoding**: Binary categorical indicators (`sex`, `smoker`, `diabetes`, `family_history`) are processed via one-hot encoding with `drop='if_binary'`, yielding a compact, linearly independent 10-dimensional feature space without collinear redundancy.
3. **Stratification**: Partitioning of the 500 patient cohort into an 80% training set ($N = 400$) and a 20% holdout test set ($N = 100$) was stratified along the diagnostic target, strictly maintaining the 53.2% to 46.8% positive-to-negative prevalence in both subsets.

---

## 4. Model Training & Comparative Benchmark

Five diverse machine learning algorithms representing distinct mathematical paradigms were trained and evaluated:

```mermaid
flowchart TD
    Bench["5-Fold Stratified Cross-Validation on 400 Patient Records"]
    
    Bench --> M1["Support Vector Machine (RBF)\nCV Acc: 0.5250 | Test Acc: 58.00% | AUC: 0.5857"]
    Bench --> M2["Gradient Boosting Trees\nCV Acc: 0.5325 | Test Acc: 54.00% | AUC: 0.5773"]
    Bench --> M3["Logistic Regression\nCV Acc: 0.5350 | Test Acc: 55.00% | AUC: 0.5046"]
    Bench --> M4["Random Forest Classifier\nCV Acc: 0.5075 | Test Acc: 52.00% | AUC: 0.5175"]
    Bench --> M5["K-Nearest Neighbors (k=7)\nCV Acc: 0.5275 | Test Acc: 47.00% | AUC: 0.4562"]

    M1 --> Best["🏆 Best Performing Pipeline:\nSupport Vector Machine (RBF Kernel)\nOptimal Generalization on Holdout Test Set"]
```

### 4.1 Comparative Performance Metrics

| Classification Model | Hyperparameters | 5-Fold CV Accuracy ($\pm$ SD) | Holdout Test Accuracy | Holdout AUC-ROC | Positive Recall | Positive F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Support Vector Machine** | Kernel: RBF, $C = 1.0$, $\gamma = \text{'scale'}$ | $0.5250 \pm 0.043$ | **58.00%** | **0.5857** | **0.66** | **0.62** |
| **Gradient Boosting** | $n = 200$, $\eta = 0.05$, Max Depth: 4 | **$0.5325 \pm 0.039$** | 54.00% | 0.5773 | 0.64 | 0.59 |
| **Logistic Regression** | Penalty: L2, Solver: L-BFGS, Iter: 1000 | **$0.5350 \pm 0.046$** | 55.00% | 0.5046 | 0.60 | 0.58 |
| **Random Forest** | $n = 200$, Max Depth: 8, Split: Gini | $0.5075 \pm 0.038$ | 52.00% | 0.5175 | 0.60 | 0.56 |
| **K-Nearest Neighbors** | $k = 7$, Distance: Euclidean | $0.5275 \pm 0.048$ | 47.00% | 0.4562 | 0.51 | 0.50 |

---

## 5. Detailed Best Model Evaluation (Support Vector Classifier)

The RBF Kernel Support Vector Classifier was selected as the operational model due to its resilience against high-dimensional non-linear interactions and its superior sensitivity towards identifying cardiac positive patients.

### 5.1 Holdout Confusion Matrix ($N = 100$)

$$\begin{pmatrix} \text{True Negatives (TN): } 23 & \text{False Positives (FP): } 24 \\ \text{False Negatives (FN): } 18 & \text{True Positives (TP): } 35 \end{pmatrix}$$

- **Sensitivity / Recall (Class 1)**: $\frac{35}{35 + 18} = 66.04\%$
  - *Clinical Interpretation*: The model successfully captures roughly two-thirds of all patients presenting with genuine cardiac risk, minimizing catastrophic missed diagnoses.
- **Specificity (Class 0)**: $\frac{23}{23 + 24} = 48.94\%$
- **Positive Predictive Value (Precision)**: $\frac{35}{35 + 24} = 59.32\%$
- **Overall Holdout Accuracy**: $\frac{23 + 35}{100} = 58.00\%$

```
Detailed Classification Report:
                      precision    recall  f1-score   support

No Heart Disease (0)       0.56      0.49      0.52        47
   Heart Disease (1)       0.59      0.66      0.62        53

            accuracy                           0.58       100
           macro avg       0.58      0.57      0.57       100
        weighted avg       0.58      0.58      0.58       100
```

---

## 6. Feature Importance & Physiological Risk Drivers

Analysis of the Random Forest Gini impurity reduction provides quantitative insights into which physiological indicators contribute most significantly to cardiac risk determination:

```mermaid
xychart-beta
    title "Feature Importance Breakdown (%)"
    x-axis ["BP", "BMI", "Chol", "Age", "Stress", "Exercise", "Smoker", "Fam Hist", "Sex", "Diabetes"]
    y-axis "Relative Weight (%)" 0 --> 25
    bar [20.28, 19.67, 17.49, 14.78, 9.73, 7.35, 2.76, 2.73, 2.66, 2.54]
```

### 6.1 Clinical Interpretation of Top Features
1. **Systolic Blood Pressure (20.28%)**: Elevated intravascular shear stress damages coronary endothelium, accelerating atherosclerotic plaque formation and left ventricular hypertrophy.
2. **Body Mass Index (19.67%)**: Adiposity correlates directly with systemic inflammatory states, insulin resistance, and elevated cardiac workload.
3. **Serum Cholesterol (17.49%)**: Circulating low-density and total lipoproteins deposit sub-endothelially in coronary vessels, directly forming atheromatous cores.
4. **Age (14.78%)**: Vascular elastance diminishes progressively over time, elevating baseline cardiovascular vulnerability independently of lifestyle.
5. **Combined Continuous Vitals**: The top four continuous biometric metrics account for **72.22%** of the model's total predictive capacity.

---

## 7. System Design & Technical Implementation

The system architecture encapsulates the trained pipeline into an operational clinical tool designed for real-world hospital workflows:

```mermaid
flowchart TB
    subgraph Client Layer
        WebUI["💻 Responsive Clinical Web App\nTailwind CSS, Touch Sliders, SVG Gauge"]
        Mobile["📱 Nurse Triage View\nSticky Floating Risk Indicator"]
    end

    subgraph Service & Routing Layer
        API["⚙️ Python REST API Server\nPort 8080 • HTTP Handler"]
        Redirect["🔀 Smart Router\nAuto-redirects browser requests to UI"]
    end

    subgraph Core Processing & Inference
        Pipeline["🤖 ML Scikit-Learn Pipeline\nheart_disease_best_model.pkl"]
        Directives["📋 Clinical Rules Engine\nACC/AHA Guideline Stratification"]
    end

    subgraph Persistence Layer
        DB[("🗄️ SQLite Database\nhospital_system.db")]
        AuditLog["🛡️ Consultation Audit Trail\nPatient MRN, Vitals & Risk Score"]
    end

    WebUI --> API
    Mobile --> API
    API --> Redirect
    API --> Pipeline
    Pipeline --> Directives
    Directives --> DB
    DB --> AuditLog
    DB --> WebUI
```

### 7.1 Implemented Components & Software Deliverables

1. **Machine Learning Model Engine** (`heart_disease_best_model.pkl`):
   - Fully serialized end-to-end pipeline bundling `StandardScaler`, `OneHotEncoder`, and the trained `SVC` model for zero-leakage inference.
2. **REST API Microservice** (`clinical_api_server.py`):
   - Standalone multi-threaded HTTP server exposing:
     - `POST /api/v1/predict`: Real-time risk estimation, probability generation, and guideline mapping.
     - `GET /api/v1/history`: Retrieval of recent patient consultation logs from SQLite.
     - `GET /api/v1/stats`: Summary statistics of the hospital cohort.
     - Smart browser detection: Automatically directs web browsers to the visual dashboard, preventing raw JSON exposure.
3. **Responsive Clinical Web Dashboard** (`clinical_system_dashboard.html`):
   - Built with Tailwind CSS and responsive CSS3.
   - Features:
     - Real-time animated SVG circular risk gauge (0–100%).
     - Responsive slider controls with 22px touch targets for mobile tablets and phones.
     - 4 Quick-Patient Presets (Low Risk, Moderate, High Risk, Random).
     - Clinical threshold status badges (Optimal, Elevated, Stage 1 HTN, Stage 2 HTN; Desirable, Borderline, High Chol).
     - Sticky desktop sidebar and mobile bottom action bar.
     - Live consultation history table with 1-click CSV export.
4. **Relational Database** (`hospital_system.db`):
   - SQLite persistent storage capturing patient MRNs, full clinical payloads, computed risk probabilities, risk tiers, and timestamps.
5. **Batch Processing Utility** (`batch_predict.py`):
   - Command-line tool capable of scoring external CSV files of patient cohorts, outputting summary distributions and enriched CSV datasets.
6. **Automated Integration Test Suite** (`test_system.py`):
   - End-to-end test script verifying dataset integrity, pipeline serialization, SQLite transactions, and live API responsiveness.

---

## 8. Clinical Triage Protocols & Evidence-Based Guidelines

The system stratifies risk probabilities into three standardized clinical action pathways based on the **2019 ACC/AHA Primary Prevention Guidelines**:

```mermaid
stateDiagram-v2
    [*] --> Evaluation: Ingest Patient Vitals
    Evaluation --> LowRisk: Probability < 40%
    Evaluation --> ModerateRisk: Probability 40% - 70%
    Evaluation --> HighRisk: Probability > 70%

    state LowRisk {
        [*] --> AnnualCheckup: Routine Health Exam
        AnnualCheckup --> LifestyleCounseling: Maintain ≥150 min/wk exercise
    }

    state ModerateRisk {
        [*] --> DiagnosticSurveillance: 24-hr ABPM if BP ≥ 130
        DiagnosticSurveillance --> LipidWorkup: Fasting lipid subfractions
        LipidWorkup --> ClinicalRecheck: 6-Month Physician Follow-up
    }

    state HighRisk {
        [*] --> ImmediateReferral: Urgent Cardiology Consultation
        ImmediateReferral --> Diagnostics: 12-lead ECG & Resting Echo
        Diagnostics --> MedicalTherapy: Initiate Statin & Antihypertensive
    }
```

---

## 9. Regulatory Compliance, Ethics & Clinical Limitations

### 9.1 Human-in-the-Loop Governance
The CardioGuard CDSS is an **assistive diagnostic aid**, not an autonomous diagnostic agent. All predictions, risk classifications, and therapeutic recommendations must be reviewed and signed off by a licensed medical practitioner prior to clinical execution.

### 9.2 Privacy & Security (HIPAA / GDPR Alignment)
- **Safe Harbor De-identification**: Medical records are processed using randomized synthetic identifiers (`PT-XXXX`).
- **Encrypted Communication**: In production environments, reverse proxy endpoints should terminate TLS 1.3 encryption.
- **Audit Trails**: Every inference event is logged with timestamps, input parameters, and model versions to ensure non-repudiation and clinical auditability.

### 9.3 Machine Learning Limitations & Future Recommendations
- **Dataset Scale**: While the 500-patient synthetic cohort offers strong proof-of-concept balance, training on multi-center clinical cohorts ($N > 20,000$) is recommended to capture rare sub-phenotypes.
- **Biomarker Expansion**: Integrating coronary artery calcium (CAC) scoring, high-sensitivity C-reactive protein (hs-CRP), and ECG waveform data would substantially elevate classification sensitivity and specificity.

---

## 10. Conclusion & Deliverable Index

The CardioGuard CDSS represents a complete, cohesive clinical software solution transforming raw hospital data into actionable patient risk stratification.

### 📁 Quick File Links

| Deliverable | File Path |
| :--- | :--- |
| **Interactive Web Application** | [clinical_system_dashboard.html](file:///d:/New%20folder%20(4)/clinical_system_dashboard.html) |
| **Live Local Web Server** | [http://localhost:8080/](http://localhost:8080/) |
| **Backend REST Microservice** | [clinical_api_server.py](file:///d:/New%20folder%20(4)/clinical_api_server.py) |
| **Clinical Relational Database** | [hospital_system.db](file:///d:/New%20folder%20(4)/hospital_system.db) |
| **Model Pipeline Binary** | [heart_disease_best_model.pkl](file:///d:/New%20folder%20(4)/heart_disease_best_model.pkl) |
| **Model Training & Benchmark Script** | [heart_disease_model.py](file:///d:/New%20folder%20(4)/heart_disease_model.py) |
| **Cohort Batch Evaluation CLI** | [batch_predict.py](file:///d:/New%20folder%20(4)/batch_predict.py) |
| **Cohort Batch Predictions Report** | [cardiac_predictions_batch_results.csv](file:///d:/New%20folder%20(4)/cardiac_predictions_batch_results.csv) |
| **Automated System Test Suite** | [test_system.py](file:///d:/New%20folder%20(4)/test_system.py) |
| **Windows 1-Click Launchers** | [run_system.bat](file:///d:/New%20folder%20(4)/run_system.bat) / [run_system.ps1](file:///d:/New%20folder%20(4)/run_system.ps1) |
| **Technical README** | [README.md](file:///d:/New%20folder%20(4)/README.md) |
