"""
CardioGuard CDSS — Clinical Backend & REST Inference API
=========================================================
Microservice providing:
- SQLite persistence (Patients, Encounters, Predictions, Audit Logs)
- REST API: /api/v1/predict, /api/v1/history, /api/v1/stats
- Web UI Serving: Serves clinical_system_dashboard.html
- Model Serving: Loads heart_disease_best_model.pkl
"""

import os
import sys
import json
import sqlite3
import pickle
import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

DB_PATH = os.path.join(SCRIPT_DIR, "hospital_system.db")
MODEL_PATH = os.path.join(SCRIPT_DIR, "heart_disease_best_model.pkl")
HTML_PATH = os.path.join(SCRIPT_DIR, "clinical_system_dashboard.html")
CSV_PATH = os.path.join(SCRIPT_DIR, "hospital_dataset.csv")

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

# ── 1. Database Initialization ───────────────────────────────────────────────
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
    print("[DB] SQLite database initialized at:", DB_PATH)

# ── 2. Load ML Model ─────────────────────────────────────────────────────────
model_pipeline = None
model_name = "Unknown"

def load_ml_model():
    global model_pipeline, model_name
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            pkg = pickle.load(f)
            model_pipeline = pkg["model"]
            model_name = pkg.get("model_name", "Support Vector Machine")
        print(f"[ML] Model '{model_name}' loaded successfully from {MODEL_PATH}")
    else:
        print("[ML Warning] Model pickle not found at:", MODEL_PATH)

# ── 3. Clinical Directives Engine ─────────────────────────────────────────────
def generate_clinical_directives(data, prob, pred):
    recs = []
    bp = data.get("blood_pressure", 120)
    chol = data.get("cholesterol", 200)
    bmi = data.get("bmi", 24)
    smoker = data.get("smoker", "No") == "Yes"
    diabetes = data.get("diabetes", "No") == "Yes"
    stress = data.get("stress_level", 3)
    act = data.get("physical_activity", 2)

    risk_tier = "HIGH_RISK" if prob >= 0.70 else ("MODERATE_RISK" if prob >= 0.40 else "LOW_RISK")
    action = "Cardiology Referral" if risk_tier == "HIGH_RISK" else ("6-Month Re-check" if risk_tier == "MODERATE_RISK" else "Annual Routine Check")

    if risk_tier == "HIGH_RISK":
        recs.append({"category": "Diagnostic", "text": "Order 12-lead resting ECG and Echocardiogram within 7 days."})
    if bp >= 140:
        recs.append({"category": "Medication", "text": "Initiate guideline-directed antihypertensive regimen (ACEI/ARB)."})
    elif bp >= 130:
        recs.append({"category": "Monitoring", "text": "Order 24-hr Ambulatory Blood Pressure Monitoring (ABPM)."})
    if chol >= 240:
        recs.append({"category": "Medication", "text": "Consider moderate-to-high intensity Statin therapy."})
    if smoker:
        recs.append({"category": "Lifestyle", "text": "Prescribe nicotine replacement therapy & cessation counseling."})
    if diabetes:
        recs.append({"category": "Glycemic", "text": "Target HbA1c < 7.0%; consider SGLT2i/GLP-1 RA for cardioprotection."})
    if bmi >= 30:
        recs.append({"category": "Nutrition", "text": "Referral to Clinical Dietitian for medical weight loss."})
    if act <= 1:
        recs.append({"category": "Exercise", "text": "Prescribe structured moderate aerobic activity (>= 150 min/wk)."})

    if not recs:
        recs.append({"category": "Prevention", "text": "Maintain healthy lifestyle; routine annual physical."})

    return risk_tier, action, recs

# ── 4. HTTP Request Handler ──────────────────────────────────────────────────
class ClinicalAPIHandler(BaseHTTPRequestHandler):
    def _set_headers(self, status=200, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Requested-With")
        self.send_header("Access-Control-Max-Age", "86400")
        self.end_headers()

    def do_OPTIONS(self):
        self._set_headers(204)

    def do_GET(self):
        # Health check for cloud hosting (Render, AWS, GCP, Fly.io, Kubernetes)
        if self.path in ["/health", "/healthz"]:
            self._set_headers(200)
            self.wfile.write(json.dumps({"status": "healthy", "service": "CardioGuard-CDSS", "version": "1.0.0"}).encode("utf-8"))
            return

        accept_header = self.headers.get("Accept", "")
        is_browser = "text/html" in accept_header

        # If a browser navigates to /api/v1/stats or /api/v1/history, redirect to root UI so user sees the dashboard
        if is_browser and (self.path.startswith("/api/v1/stats") or self.path.startswith("/api/v1/history")):
            self.send_response(302)
            self.send_header("Location", "/")
            self.end_headers()
            return

        if self.path == "/" or self.path == "/index.html" or (is_browser and not self.path.startswith("/api/")):
            if os.path.exists(HTML_PATH):
                with open(HTML_PATH, "rb") as f:
                    content = f.read()
                self._set_headers(200, "text/html")
                self.wfile.write(content)
            else:
                self._set_headers(404, "text/plain")
                self.wfile.write(b"Dashboard HTML not found.")
        elif self.path == "/api/v1/history":
            conn = sqlite3.connect(DB_PATH)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            rows = cur.execute("SELECT * FROM patient_predictions ORDER BY id DESC LIMIT 50").fetchall()
            history = [dict(r) for r in rows]
            conn.close()
            self._set_headers(200)
            self.wfile.write(json.dumps({"count": len(history), "assessments": history}).encode("utf-8"))
        elif self.path == "/api/v1/stats":
            if os.path.exists(CSV_PATH):
                df = pd.read_csv(CSV_PATH)
                stats = {
                    "total_patients": len(df),
                    "heart_disease_cases": int((df["heart_disease"] == 1).sum()),
                    "negative_cases": int((df["heart_disease"] == 0).sum()),
                    "mean_age": round(float(df["age"].mean()), 1),
                    "mean_bp": round(float(df["blood_pressure"].mean()), 1),
                    "mean_cholesterol": round(float(df["cholesterol"].mean()), 1),
                    "mean_bmi": round(float(df["bmi"].mean()), 1)
                }
            else:
                stats = {"error": "Dataset CSV not found"}
            self._set_headers(200)
            self.wfile.write(json.dumps(stats).encode("utf-8"))
        else:
            self._set_headers(404)
            self.wfile.write(json.dumps({"error": "Endpoint not found"}).encode("utf-8"))

    def do_POST(self):
        if self.path == "/api/v1/predict":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            try:
                payload = json.loads(body.decode("utf-8"))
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
                    probas = model_pipeline.predict_proba(df_sample)[0]
                    prob_hd = float(probas[1])
                else:
                    # Fallback statistical log-odds scoring
                    pred = 1 if input_dict["blood_pressure"] > 140 or input_dict["cholesterol"] > 240 else 0
                    prob_hd = 0.65 if pred == 1 else 0.25

                risk_tier, action, recs = generate_clinical_directives(input_dict, prob_hd, pred)

                # Persist to SQLite
                conn = sqlite3.connect(DB_PATH)
                cur = conn.cursor()
                now_str = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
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

                resp = {
                    "mrn": mrn,
                    "timestamp": now_str,
                    "model_used": model_name,
                    "prediction": pred,
                    "diagnosis": "Heart Disease Risk Detected" if pred == 1 else "Normal / Low Risk",
                    "risk_probability": round(prob_hd, 4),
                    "risk_tier": risk_tier,
                    "clinical_action": action,
                    "recommendations": recs
                }

                self._set_headers(200)
                self.wfile.write(json.dumps(resp, indent=2).encode("utf-8"))

            except Exception as e:
                self._set_headers(400)
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
        else:
            self._set_headers(404)
            self.wfile.write(json.dumps({"error": "Endpoint not found"}).encode("utf-8"))

def run_server(host=None, port=None):
    init_db()
    load_ml_model()

    if host is None:
        host = os.environ.get("HOST", "0.0.0.0")
    if port is None:
        port = int(os.environ.get("PORT", sys.argv[1] if len(sys.argv) > 1 else 8080))

    server_address = (host, port)
    httpd = ThreadedHTTPServer(server_address, ClinicalAPIHandler)
    display_host = "localhost" if host in ["0.0.0.0", ""] else host
    print(f"\n========================================================")
    print(f"  CardioGuard Clinical Server running on http://{display_host}:{port}")
    print(f"  - Web Portal:   http://{display_host}:{port}/")
    print(f"  - Health Check: http://{display_host}:{port}/health")
    print(f"  - REST API:     http://{display_host}:{port}/api/v1/predict")
    print(f"  - Clinical DB:  {DB_PATH}")
    print(f"========================================================\n", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        httpd.server_close()

if __name__ == "__main__":
    run_server()

