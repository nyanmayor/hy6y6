from http.server import BaseHTTPRequestHandler
import json

sample_assessments = [
    {
        "mrn": "PT-7821",
        "timestamp": "2026-11-29 08:30:00",
        "age": 64,
        "sex": "Male",
        "blood_pressure": 158,
        "cholesterol": 268,
        "bmi": 32.4,
        "smoker": "Yes",
        "diabetes": "Yes",
        "probability": 0.88,
        "diagnosis": "High Cardiac Risk",
        "action_recommended": "Cardiology Referral"
    },
    {
        "mrn": "PT-4109",
        "timestamp": "2026-11-29 07:45:00",
        "age": 42,
        "sex": "Female",
        "blood_pressure": 118,
        "cholesterol": 182,
        "bmi": 23.5,
        "smoker": "No",
        "diabetes": "No",
        "probability": 0.16,
        "diagnosis": "Normal / Low Risk",
        "action_recommended": "Annual Routine Check"
    },
    {
        "mrn": "PT-3392",
        "timestamp": "2026-11-29 06:15:00",
        "age": 58,
        "sex": "Male",
        "blood_pressure": 138,
        "cholesterol": 228,
        "bmi": 28.1,
        "smoker": "No",
        "diabetes": "Yes",
        "probability": 0.54,
        "diagnosis": "Moderate Risk",
        "action_recommended": "6-Month Re-check"
    }
]

class handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps({"status": "success", "assessments": sample_assessments}).encode('utf-8'))
