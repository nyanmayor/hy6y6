"""
Heart Disease Prediction Model
================================
Dataset: hospital_synthetic_dataset.xlsx / hospital_dataset.csv
Target : heart_disease (0 = No, 1 = Yes)

Features:
  age, sex, blood_pressure, cholesterol, bmi,
  smoker, diabetes, physical_activity,
  family_history, stress_level
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

def main():
    print("=" * 60, flush=True)
    print("  HEART DISEASE PREDICTION — MODEL TRAINING REPORT", flush=True)
    print("=" * 60, flush=True)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path   = os.path.join(script_dir, "hospital_dataset.csv")
    xlsx_path  = os.path.join(script_dir, "hospital_dataset.xlsx")

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    elif os.path.exists(xlsx_path):
        df = pd.read_excel(xlsx_path)
    else:
        raise FileNotFoundError(f"Dataset not found at {csv_path} or {xlsx_path}")

    # Drop any blank / trailing rows
    df = df.dropna(how='all')
    df = df.dropna(subset=['heart_disease'])
    df['heart_disease'] = df['heart_disease'].astype(int)

    print(f"\n[1] Dataset Loaded", flush=True)
    print(f"    Rows : {df.shape[0]}", flush=True)
    print(f"    Cols : {df.shape[1]}", flush=True)
    print(f"    Columns: {df.columns.tolist()}", flush=True)

    # ── 2. EDA Summary ───────────────────────────────────────────────────────────
    print(f"\n[2] Target Distribution (heart_disease)", flush=True)
    vc = df['heart_disease'].value_counts()
    print(f"    No  (0): {vc.get(0, 0)}  ({vc.get(0, 0)/len(df)*100:.1f}%)", flush=True)
    print(f"    Yes (1): {vc.get(1, 0)}  ({vc.get(1, 0)/len(df)*100:.1f}%)", flush=True)
    print(f"    Missing values: {df.isnull().sum().sum()}", flush=True)

    # ── 3. Preprocessing ─────────────────────────────────────────────────────────
    from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.metrics import (accuracy_score, classification_report,
                                confusion_matrix, roc_auc_score,
                                ConfusionMatrixDisplay, roc_curve)
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    X = df.drop('heart_disease', axis=1)
    y = df['heart_disease']

    num_cols = ['age', 'blood_pressure', 'cholesterol', 'bmi',
                'physical_activity', 'stress_level']
    cat_cols = ['sex', 'smoker', 'diabetes', 'family_history']

    print(f"\n[3] Feature Engineering", flush=True)
    print(f"    Numeric  cols : {num_cols}", flush=True)
    print(f"    Categorical cols: {cat_cols}", flush=True)

    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(drop='if_binary', sparse_output=False), cat_cols)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"    Train size : {len(X_train)}   Test size : {len(X_test)}", flush=True)

    # ── 4. Model Training ────────────────────────────────────────────────────────
    print(f"\n[4] Training Multiple Classifiers...", flush=True)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
        "Support Vector Machine": SVC(probability=True, kernel='rbf', random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42),
    }

    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print(f"\n    {'Model':<28} {'CV Acc':>8} {'Test Acc':>10} {'AUC-ROC':>9}", flush=True)
    print(f"    {'-'*58}", flush=True)

    best_model_name = None
    best_test_acc = 0
    best_pipeline = None

    for name, clf in models.items():
        pipe = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=1)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        test_acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        results[name] = {
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'test_acc': test_acc,
            'auc': auc,
            'y_pred': y_pred,
            'y_proba': y_proba,
            'pipeline': pipe
        }

        print(f"    {name:<28} {cv_scores.mean():>7.4f}  {test_acc:>9.4f}  {auc:>9.4f}", flush=True)

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_model_name = name
            best_pipeline = pipe

    # ── 5. Best Model Detail ─────────────────────────────────────────────────────
    print(f"\n[5] Best Model: {best_model_name} (Test Accuracy = {best_test_acc:.4f})", flush=True)
    best = results[best_model_name]
    print(f"\n    Classification Report:\n", flush=True)
    print(classification_report(y_test, best['y_pred'],
                                target_names=['No Heart Disease', 'Heart Disease']), flush=True)

    cm = confusion_matrix(y_test, best['y_pred'])
    print(f"    Confusion Matrix:\n{cm}", flush=True)
    print(f"\n    AUC-ROC : {best['auc']:.4f}", flush=True)

    # ── 6. Feature Importance (Random Forest) ────────────────────────────────────
    print(f"\n[6] Feature Importances (Random Forest):", flush=True)
    rf_pipe = results['Random Forest']['pipeline']
    rf_clf = rf_pipe.named_steps['classifier']
    ohe = rf_pipe.named_steps['preprocessor'].named_transformers_['cat']
    cat_feat_names = ohe.get_feature_names_out(cat_cols).tolist()
    all_feat_names = num_cols + cat_feat_names
    importances = rf_clf.feature_importances_
    feat_imp = sorted(zip(all_feat_names, importances), key=lambda x: -x[1])
    for fname, imp in feat_imp:
        bar = '█' * int(imp * 50)
        print(f"    {fname:<30} {imp:.4f}  {bar}", flush=True)

    # ── 7. Save Plots ────────────────────────────────────────────────────────────
    out_dir = script_dir
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Heart Disease Prediction — Model Evaluation", fontsize=16, fontweight='bold')

    # 7a: Model comparison bar chart
    ax = axes[0, 0]
    names = list(results.keys())
    accs = [results[n]['test_acc'] for n in names]
    aucs = [results[n]['auc'] for n in names]
    x = np.arange(len(names))
    w = 0.35
    bars1 = ax.bar(x - w/2, accs, w, label='Test Accuracy', color='steelblue', alpha=0.85)
    bars2 = ax.bar(x + w/2, aucs, w, label='AUC-ROC', color='coral', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=8)
    ax.set_ylim(0.4, 1.05)
    ax.set_title("Model Comparison")
    ax.legend(); ax.grid(axis='y', alpha=0.3)
    for bar in bars1:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f'{bar.get_height():.3f}', ha='center', fontsize=7)
    for bar in bars2:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f'{bar.get_height():.3f}', ha='center', fontsize=7)

    # 7b: Best model confusion matrix
    ax = axes[0, 1]
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=['No HD', 'HD'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f"Confusion Matrix\n({best_model_name})")

    # 7c: ROC curves for all models
    ax = axes[0, 2]
    colors = ['steelblue', 'coral', 'green', 'purple', 'orange']
    for (name, res), col in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
        ax.plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.3f})", color=col, lw=1.8)
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # 7d: Feature importance (RF)
    ax = axes[1, 0]
    feat_names_sorted = [f for f, _ in feat_imp]
    feat_imp_sorted = [v for _, v in feat_imp]
    colors_fi = ['steelblue' if v > np.median(feat_imp_sorted) else 'lightsteelblue'
                 for v in feat_imp_sorted]
    ax.barh(feat_names_sorted[::-1], feat_imp_sorted[::-1], color=colors_fi[::-1])
    ax.set_title("Feature Importances (Random Forest)")
    ax.set_xlabel("Importance"); ax.grid(axis='x', alpha=0.3)

    # 7e: Age distribution by heart disease
    ax = axes[1, 1]
    hd0 = df[df['heart_disease'] == 0]['age']
    hd1 = df[df['heart_disease'] == 1]['age']
    ax.hist(hd0, bins=20, alpha=0.6, color='steelblue', label='No Heart Disease')
    ax.hist(hd1, bins=20, alpha=0.6, color='coral', label='Heart Disease')
    ax.set_xlabel("Age"); ax.set_ylabel("Count")
    ax.set_title("Age Distribution by Heart Disease")
    ax.legend(); ax.grid(alpha=0.3)

    # 7f: Cross-validation scores
    ax = axes[1, 2]
    cv_means = [results[n]['cv_mean'] for n in names]
    cv_stds = [results[n]['cv_std'] for n in names]
    ax.bar(range(len(names)), cv_means, yerr=cv_stds,
           color='mediumseagreen', alpha=0.8, capsize=5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=8)
    ax.set_ylim(0.4, 1.05)
    ax.set_title("5-Fold Cross-Validation Accuracy (±std)")
    ax.set_ylabel("CV Accuracy"); ax.grid(axis='y', alpha=0.3)
    for i, (m, s) in enumerate(zip(cv_means, cv_stds)):
        ax.text(i, m + s + 0.01, f'{m:.3f}', ha='center', fontsize=8)

    plt.tight_layout()
    plot_path = os.path.join(out_dir, "heart_disease_results.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[7] Plots saved → {plot_path}", flush=True)

    # ── 8. Save Best Model ───────────────────────────────────────────────────────
    import pickle
    model_path = os.path.join(out_dir, "heart_disease_best_model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump({'model': best_pipeline, 'model_name': best_model_name,
                     'feature_cols': num_cols + cat_cols}, f)
    print(f"[8] Best model saved → {model_path}", flush=True)

    # ── 9. Quick Prediction Demo ─────────────────────────────────────────────────
    print(f"\n[9] Demo Prediction (Sample Patients):", flush=True)
    sample_patients = pd.DataFrame([
        {
            'age': 65, 'sex': 'Male', 'blood_pressure': 160, 'cholesterol': 280,
            'bmi': 32.5, 'smoker': 'Yes', 'diabetes': 'Yes',
            'physical_activity': 1, 'family_history': 'Yes', 'stress_level': 8
        },
        {
            'age': 32, 'sex': 'Female', 'blood_pressure': 110, 'cholesterol': 175,
            'bmi': 21.0, 'smoker': 'No', 'diabetes': 'No',
            'physical_activity': 4, 'family_history': 'No', 'stress_level': 2
        }
    ])
    preds = best_pipeline.predict(sample_patients)
    probas = best_pipeline.predict_proba(sample_patients)
    
    for i, row in sample_patients.iterrows():
        p_label = "HEART DISEASE (1)" if preds[i] == 1 else "NO Heart Disease (0)"
        print(f"\n    Patient {i+1} [Age {row['age']}, {row['sex']}, BP {row['blood_pressure']}, Chol {row['cholesterol']}]:", flush=True)
        print(f"      Prediction : {p_label}", flush=True)
        print(f"      Probability: No Heart Disease = {probas[i][0]:.3f} | Heart Disease = {probas[i][1]:.3f}", flush=True)

    print("\n" + "=" * 60, flush=True)
    print("  TRAINING COMPLETE SUCCESSFULLY", flush=True)
    print("=" * 60, flush=True)

if __name__ == '__main__':
    main()
