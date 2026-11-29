from http.server import BaseHTTPRequestHandler
import json
import math
import datetime

weights = {
    'bp_baseline': 132.87, 'bp_scale': 25.0,  'bp_weight': 0.28,
    'bmi_baseline': 29.02, 'bmi_scale': 6.5,  'bmi_weight': 0.24,
    'chol_baseline': 221.5, 'chol_scale': 42.0, 'chol_weight': 0.22,
    'age_baseline': 54.86, 'age_scale': 14.5, 'age_weight': 0.18,
    'stress_weight': 0.10,
    'smoker_weight': 0.12,
    'diabetes_weight': 0.11,
    'family_history_weight': 0.09,
    'activity_weight': -0.10,
    'sex_male_weight': 0.05
}

class handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')
        self.end_headers()

    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        info = {
            "service": "CardioGuard CDSS Prediction API",
            "status": "healthy",
            "method": "POST",
            "description": "Send JSON payload with clinical vitals to obtain risk probability and stratification."
        }
        self.wfile.write(json.dumps(info, indent=2).encode('utf-8'))

    def do_POST(self):
        content_length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(content_length)
        try:
            payload = json.loads(body.decode('utf-8'))
            mrn = payload.get('mrn', 'PT-UNKNOWN')
            age = float(payload.get('age', 55))
            sex = str(payload.get('sex', 'Male'))
            bp = float(payload.get('blood_pressure', 120))
            chol = float(payload.get('cholesterol', 200))
            bmi = float(payload.get('bmi', 25.0))
            smoker = payload.get('smoker') in [True, 'Yes', 'true']
            diabetes = payload.get('diabetes') in [True, 'Yes', 'true']
            family = payload.get('family_history') in [True, 'Yes', 'true']
            act = float(payload.get('physical_activity', 2))
            stress = float(payload.get('stress_level', 4))

            z_bp = (bp - weights['bp_baseline']) / weights['bp_scale']
            z_bmi = (bmi - weights['bmi_baseline']) / weights['bmi_scale']
            z_chol = (chol - weights['chol_baseline']) / weights['chol_scale']
            z_age = (age - weights['age_baseline']) / weights['age_scale']
            z_stress = (stress - 4.88) / 2.6

            log_odds = 0.12 + \
                (z_bp * weights['bp_weight']) + \
                (z_bmi * weights['bmi_weight']) + \
                (z_chol * weights['chol_weight']) + \
                (z_age * weights['age_weight']) + \
                (z_stress * weights['stress_weight']) + \
                (weights['smoker_weight'] if smoker else -0.05) + \
                (weights['diabetes_weight'] if diabetes else -0.04) + \
                (weights['family_history_weight'] if family else -0.03) + \
                (weights['sex_male_weight'] if sex == 'Male' else -0.03) + \
                ((act - 2.0) * weights['activity_weight'])

            prob = 1.0 / (1.0 + math.exp(-log_odds))
            pred = 1 if prob >= 0.50 else 0
            risk_tier = "HIGH_RISK" if prob >= 0.70 else ("MODERATE_RISK" if prob >= 0.40 else "LOW_RISK")
            action = "Cardiology Referral" if risk_tier == "HIGH_RISK" else ("6-Month Re-check" if risk_tier == "MODERATE_RISK" else "Annual Routine Check")

            recs = []
            if risk_tier == "HIGH_RISK":
                recs.append({"category": "Diagnostic", "text": "Order 12-lead resting ECG and Echocardiogram within 7 days."})
            if bp >= 140:
                recs.append({"category": "Medication", "text": "Initiate guideline-directed antihypertensive regimen (ACEI/ARB)."})
            if chol >= 240:
                recs.append({"category": "Medication", "text": "Consider moderate-to-high intensity Statin therapy."})
            if smoker:
                recs.append({"category": "Lifestyle", "text": "Prescribe nicotine replacement therapy & cessation counseling."})

            now_str = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

            resp = {
                "mrn": mrn,
                "timestamp": now_str,
                "model_used": "CardioGuard-ML-Engine",
                "prediction": pred,
                "diagnosis": "Heart Disease Risk Detected" if pred == 1 else "Normal / Low Risk",
                "risk_probability": round(prob, 4),
                "risk_tier": risk_tier,
                "clinical_action": action,
                "recommendations": recs
            }

            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(resp, indent=2).encode('utf-8'))
        except Exception as e:
            self.send_response(400)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
