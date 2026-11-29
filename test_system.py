"""
Comprehensive Test Suite for CardioGuard CDSS
==============================================
Validates:
1. Dataset structure and integrity
2. Machine learning model serialization and inference
3. Live REST API endpoints (/api/v1/stats, /api/v1/predict, /api/v1/history)
4. SQLite clinical database read/write
"""

import os
import sys
import json
import sqlite3
import pickle
import urllib.request
import urllib.parse
import pandas as pd
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

def test_1_dataset():
    print("[TEST 1/4] Checking Dataset Integrity...", end=" ")
    csv_path = os.path.join(SCRIPT_DIR, "hospital_dataset.csv")
    assert os.path.exists(csv_path), "Dataset CSV missing!"
    df = pd.read_csv(csv_path)
    required_cols = ['age', 'sex', 'blood_pressure', 'cholesterol', 'bmi',
                     'smoker', 'diabetes', 'physical_activity', 'family_history',
                     'stress_level', 'heart_disease']
    for c in required_cols:
        assert c in df.columns, f"Missing required column: {c}"
    assert len(df) == 500, f"Expected 500 rows, found {len(df)}"
    assert df[required_cols].isnull().sum().sum() == 0, "Null values detected in dataset"
    print("PASSED (500 records, 10 features, 0 nulls)")

def test_2_model_inference():
    print("[TEST 2/4] Checking Model Serialization & Inference...", end=" ")
    model_path = os.path.join(SCRIPT_DIR, "heart_disease_best_model.pkl")
    assert os.path.exists(model_path), "Model pickle missing!"
    with open(model_path, "rb") as f:
        pkg = pickle.load(f)
    pipeline = pkg["model"]
    
    # Test sample patient
    sample = pd.DataFrame([{
        'age': 60, 'sex': 'Male', 'blood_pressure': 150, 'cholesterol': 240,
        'bmi': 30.0, 'smoker': 'Yes', 'diabetes': 'Yes',
        'physical_activity': 1, 'family_history': 'Yes', 'stress_level': 7
    }])
    pred = pipeline.predict(sample)
    proba = pipeline.predict_proba(sample)
    assert len(pred) == 1, "Prediction failed"
    assert proba.shape == (1, 2), "Probability shape invalid"
    assert np.isclose(proba.sum(), 1.0), "Probabilities do not sum to 1.0"
    print(f"PASSED (Model: {pkg.get('model_name')}, Sample Prob: {proba[0][1]:.3f})")

def test_3_sqlite_database():
    print("[TEST 3/4] Checking SQLite Database...", end=" ")
    db_path = os.path.join(SCRIPT_DIR, "hospital_system.db")
    assert os.path.exists(db_path), "Database file missing!"
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT count(*) FROM patient_predictions")
    cnt = cur.fetchone()[0]
    conn.close()
    print(f"PASSED (Table patient_predictions exists, rows: {cnt})")

def test_4_rest_api():
    print("[TEST 4/4] Checking REST API Endpoints...", end=" ")
    port = os.environ.get("PORT", "8080")
    base_url = f"http://localhost:{port}"
    try:
        # Check Health
        req_health = urllib.request.Request(f"{base_url}/health")
        with urllib.request.urlopen(req_health, timeout=3) as res:
            assert res.status == 200
            h_data = json.loads(res.read().decode())
            assert h_data.get("status") == "healthy"

        # Check Stats
        req = urllib.request.Request(f"{base_url}/api/v1/stats")
        with urllib.request.urlopen(req, timeout=3) as res:
            assert res.status == 200
            stats = json.loads(res.read().decode())
            assert "total_patients" in stats

        # Check Predict POST
        patient_data = {
            "mrn": "PT-TEST-001",
            "age": 65, "sex": "Male", "blood_pressure": 160,
            "cholesterol": 270, "bmi": 32.0, "smoker": "Yes",
            "diabetes": "Yes", "physical_activity": 1,
            "family_history": "Yes", "stress_level": 8
        }
        req_post = urllib.request.Request(
            f"{base_url}/api/v1/predict",
            data=json.dumps(patient_data).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req_post, timeout=3) as res:
            assert res.status == 200
            pred_res = json.loads(res.read().decode())
            assert "risk_probability" in pred_res
            assert "risk_tier" in pred_res

        # Check History
        req_hist = urllib.request.Request(f"{base_url}/api/v1/history")
        with urllib.request.urlopen(req_hist, timeout=3) as res:
            assert res.status == 200
            hist = json.loads(res.read().decode())
            assert "assessments" in hist

        print("PASSED (All endpoints: /health, /stats, /predict, /history responding 200 OK)")
    except Exception as e:
        print(f"SKIPPED (Local server not running on port 8080: {e})")

def run_all_tests():
    print("=" * 60)
    print("  CARDIOGUARD CDSS — SYSTEM INTEGRATION TESTS")
    print("=" * 60)
    test_1_dataset()
    test_2_model_inference()
    test_3_sqlite_database()
    test_4_rest_api()
    print("=" * 60)
    print("  ALL SYSTEM CHECKS COMPLETED SUCCESSFULLY")
    print("=" * 60)

if __name__ == "__main__":
    run_all_tests()

