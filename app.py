"""
CardioGuard CDSS — Production Web Application
==============================================
Supports both:
1. Built-in Threaded HTTP server (zero external web dependencies)
2. WSGI / Flask application (when deployed with gunicorn / uWSGI)
"""

import os
import sys
import json
import sqlite3
import pickle
import datetime
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

DB_PATH = os.path.join(SCRIPT_DIR, "hospital_system.db")
MODEL_PATH = os.path.join(SCRIPT_DIR, "heart_disease_best_model.pkl")
HTML_PATH = os.path.join(SCRIPT_DIR, "clinical_system_dashboard.html")
CSV_PATH = os.path.join(SCRIPT_DIR, "hospital_dataset.csv")

try:
    from flask import Flask, request, jsonify, send_file, redirect
    HAS_FLASK = True
except ImportError:
    HAS_FLASK = False

if not HAS_FLASK:
    # Zero-dependency fallback: runs clinical_api_server
    import clinical_api_server

    def create_app():
        return None

    if __name__ == "__main__":
        port = int(os.environ.get("PORT", sys.argv[1] if len(sys.argv) > 1 else 8080))
        clinical_api_server.run_server(port=port)

else:
    # WSGI / Flask Production Implementation
    app = Flask(__name__)

    model_pipeline = None
    model_name = "Unknown"

    def load_model():
        global model_pipeline, model_name
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH, "rb") as f:
                pkg = pickle.load(f)
                model_pipeline = pkg["model"]
                model_name = pkg.get("model_name", "Classifier")

    def init_db():
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS patient_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            mrn TEXT NOT NULL,
            age INTEGER,
            sex TEXT,
            blood_pressure REAL,
            cholesterol REAL,
            bmi REAL,
            smoker TEXT,
            diabetes TEXT,
            physical_activity REAL,
            family_history TEXT,
            stress_level REAL,
            prediction INTEGER,
            probability REAL,
            risk_tier TEXT,
            action_recommended TEXT
        )
        """)
        conn.commit()
        conn.close()

    init_db()
    load_model()

    @app.after_request
    def after_request(response):
        response.headers.add("Access-Control-Allow-Origin", "*")
        response.headers.add("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Requested-With")
        response.headers.add("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        return response

    @app.route("/")
    @app.route("/index.html")
    def index():
        if os.path.exists(HTML_PATH):
            return send_file(HTML_PATH)
        return "Dashboard HTML not found", 404

    @app.route("/health")
    @app.route("/healthz")
    def health():
        return jsonify({"status": "healthy", "service": "CardioGuard-CDSS", "version": "1.0.0"})

    @app.route("/api/v1/stats", methods=["GET"])
    def stats():
        if "text/html" in request.headers.get("Accept", ""):
            return redirect("/")

        if os.path.exists(CSV_PATH):
            df = pd.read_csv(CSV_PATH)
            return jsonify({
                "total_patients": len(df),
                "heart_disease_cases": int((df["heart_disease"] == 1).sum()),
                "negative_cases": int((df["heart_disease"] == 0).sum()),
                "mean_age": round(float(df["age"].mean()), 1),
                "mean_bp": round(float(df["blood_pressure"].mean()), 1),
                "mean_cholesterol": round(float(df["cholesterol"].mean()), 1),
                "mean_bmi": round(float(df["bmi"].mean()), 1)
            })
        return jsonify({"error": "Dataset CSV missing"}), 404

    @app.route("/api/v1/history", methods=["GET"])
    def history():
        if "text/html" in request.headers.get("Accept", ""):
            return redirect("/")

        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        rows = cur.execute("SELECT * FROM patient_predictions ORDER BY id DESC LIMIT 50").fetchall()
        data = [dict(r) for r in rows]
        conn.close()
        return jsonify({"count": len(data), "assessments": data})

    @app.route("/api/v1/predict", methods=["POST"])
    def predict():
        try:
            payload = request.get_json(force=True)
            mrn = payload.get("mrn", "PT-UNKNOWN")

            input_dict = {
                "age": float(payload.get("age", 55)),
                "sex": str(payload.get("sex", "Male")),
                "blood_pressure": float(payload.get("blood_pressure", 120)),
                "cholesterol": float(payload.get("cholesterol", 200)),
                "bmi": float(payload.get("bmi", 25.0)),
                "smoker": "Yes" if payload.get("smoker") in [True, "Yes", "true"] else "No",
                "diabetes": "Yes" if payload.get("diabetes") in [True, "Yes", "true"] else "No",
                "physical_activity": float(payload.get("physical_activity", 2)),
                "family_history": "Yes" if payload.get("family_history") in [True, "Yes", "true"] else "No",
                "stress_level": float(payload.get("stress_level", 4))
            }

            df_sample = pd.DataFrame([input_dict])

            if model_pipeline is not None:
                pred = int(model_pipeline.predict(df_sample)[0])
                prob_hd = float(model_pipeline.predict_proba(df_sample)[0][1])
            else:
                pred = 1 if input_dict["blood_pressure"] > 140 else 0
                prob_hd = 0.65 if pred == 1 else 0.25

            risk_tier = "HIGH_RISK" if prob_hd >= 0.70 else ("MODERATE_RISK" if prob_hd >= 0.40 else "LOW_RISK")
            action = "Cardiology Referral" if risk_tier == "HIGH_RISK" else ("6-Month Re-check" if risk_tier == "MODERATE_RISK" else "Annual Routine Check")

            recs = []
            if risk_tier == "HIGH_RISK":
                recs.append({"category": "Diagnostic", "text": "Order 12-lead resting ECG and Echocardiogram within 7 days."})
            if input_dict["blood_pressure"] >= 140:
                recs.append({"category": "Medication", "text": "Initiate guideline-directed antihypertensive regimen (ACEI/ARB)."})
            if input_dict["cholesterol"] >= 240:
                recs.append({"category": "Medication", "text": "Consider moderate-to-high intensity Statin therapy."})
            if input_dict["smoker"] == "Yes":
                recs.append({"category": "Lifestyle", "text": "Prescribe nicotine replacement therapy & cessation counseling."})

            now_str = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

            conn = sqlite3.connect(DB_PATH)
            cur = conn.cursor()
            cur.execute("""
            INSERT INTO patient_predictions (
                timestamp, mrn, age, sex, blood_pressure, cholesterol, bmi,
                smoker, diabetes, physical_activity, family_history, stress_level,
                prediction, probability, risk_tier, action_recommended
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                now_str, mrn, input_dict["age"], input_dict["sex"],
                input_dict["blood_pressure"], input_dict["cholesterol"], input_dict["bmi"],
                input_dict["smoker"], input_dict["diabetes"], input_dict["physical_activity"],
                input_dict["family_history"], input_dict["stress_level"],
                pred, prob_hd, risk_tier, action
            ))
            conn.commit()
            conn.close()

            return jsonify({
                "mrn": mrn,
                "timestamp": now_str,
                "model_used": model_name,
                "prediction": pred,
                "diagnosis": "Heart Disease Risk Detected" if pred == 1 else "Normal / Low Risk",
                "risk_probability": round(prob_hd, 4),
                "risk_tier": risk_tier,
                "clinical_action": action,
                "recommendations": recs
            })

        except Exception as e:
            return jsonify({"error": str(e)}), 400

    if __name__ == "__main__":
        port = int(os.environ.get("PORT", 8080))
        app.run(host="0.0.0.0", port=port)
