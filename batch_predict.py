"""
Batch Prediction & Risk Stratification CLI
============================================
Runs inference across a cohort of patients from a CSV file.
Outputs summary statistics and saves an enriched CSV report.

Usage:
  python batch_predict.py [input_csv] [output_csv]
Default:
  python batch_predict.py hospital_dataset.csv cardiac_predictions_batch_results.csv
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np

def run_batch(input_path=None, output_path=None):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    if input_path is None:
        input_path = os.path.join(script_dir, "hospital_dataset.csv")
    if output_path is None:
        output_path = os.path.join(script_dir, "cardiac_predictions_batch_results.csv")

    model_path = os.path.join(script_dir, "heart_disease_best_model.pkl")

    print("=" * 60)
    print("  CARDIOGUARD CDSS — BATCH PREDICTION PIPELINE")
    print("=" * 60)

    if not os.path.exists(model_path):
        print(f"Error: Model pickle not found at {model_path}")
        sys.exit(1)

    with open(model_path, "rb") as f:
        pkg = pickle.load(f)
        pipeline = pkg["model"]
        model_name = pkg.get("model_name", "Classifier")

    print(f"Loaded Model : {model_name}")
    print(f"Reading Data : {input_path}")

    df = pd.read_csv(input_path)
    df.columns = [c.strip().lower() for c in df.columns]

    # Features required
    feature_cols = ['age', 'sex', 'blood_pressure', 'cholesterol', 'bmi',
                    'smoker', 'diabetes', 'physical_activity', 'family_history', 'stress_level']
    
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        print(f"Error: Input CSV is missing required columns: {missing_cols}")
        sys.exit(1)

    df = df.dropna(subset=feature_cols)
    print(f"Valid Cohort Size: {len(df)} patients")
    
    X = df[feature_cols].copy()

    # Inference
    preds = pipeline.predict(X)
    probas = pipeline.predict_proba(X)[:, 1]

    # Risk tiers
    def get_tier(prob):
        if prob >= 0.70:
            return "HIGH_RISK"
        elif prob >= 0.40:
            return "MODERATE_RISK"
        return "LOW_RISK"

    def get_action(tier):
        if tier == "HIGH_RISK":
            return "Urgent Cardiology Referral"
        elif tier == "MODERATE_RISK":
            return "6-Month Follow-Up & Lifestyle Modification"
        return "Routine Annual Health Checkup"

    df_out = df.copy()
    df_out["predicted_heart_disease"] = preds
    df_out["cardiac_risk_probability"] = np.round(probas, 4)
    df_out["risk_tier"] = [get_tier(p) for p in probas]
    df_out["clinical_action_directive"] = [get_action(t) for t in df_out["risk_tier"]]

    # Summary
    tier_counts = df_out["risk_tier"].value_counts().to_dict()
    print("\n--- Cohort Risk Stratification Summary ---")
    for tier in ["LOW_RISK", "MODERATE_RISK", "HIGH_RISK"]:
        cnt = tier_counts.get(tier, 0)
        pct = (cnt / len(df_out)) * 100
        print(f"  {tier:<15}: {cnt:>4} patients ({pct:>5.1f}%)")

    pos_pred = int((df_out["predicted_heart_disease"] == 1).sum())
    neg_pred = int((df_out["predicted_heart_disease"] == 0).sum())
    print(f"\n  Predicted Positive (Heart Disease) : {pos_pred} ({pos_pred/len(df_out)*100:.1f}%)")
    print(f"  Predicted Negative (Low Risk)      : {neg_pred} ({neg_pred/len(df_out)*100:.1f}%)")

    # Save
    df_out.to_csv(output_path, index=False)
    print(f"\nEnriched predictions saved to: {output_path}")
    print("=" * 60)

if __name__ == "__main__":
    inp = sys.argv[1] if len(sys.argv) > 1 else None
    out = sys.argv[2] if len(sys.argv) > 2 else None
    run_batch(inp, out)

