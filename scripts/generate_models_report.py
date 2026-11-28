"""
Generate a comprehensive evaluation report in JSON format for every model in the models/ folder.
Includes:
- Model Name
- Accuracy
- Confusion Matrix (raw and normalized)
- Complete classification_report (precision, recall, f1-score, support for all classes)
"""

import os
import sys
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
from sklearn.linear_model import LogisticRegression

from src.config import DATA_DIR, MODELS_DIR, BASELINE_MODEL_PATH, CLASSICAL_MODEL_PATH, HYBRID_MODEL_PATH
from src.models import BaselineLexicalModel, SemanticTransformerModel

# Load held-out test split
split_data = np.load(DATA_DIR / "train_test_split.npz")
X_train = split_data['X_train']
y_train = split_data['y_train']
X_test = split_data['X_test']
y_test = split_data['y_test']

class_names = ['Unsuitable', 'Partially Suitable', 'Suitable']

reports = {}

# -------------------------------------------------------------
# 1. Baseline Model (TF-IDF + Heuristic)
# -------------------------------------------------------------
print("Evaluating Baseline Model...")
baseline = BaselineLexicalModel()
baseline_preds = []
for row in X_test:
    _, pred_c = baseline.predict_score_and_class(float(row[1]), float(row[2]))
    baseline_preds.append(pred_c)
baseline_preds = np.array(baseline_preds)

b_acc = float(accuracy_score(y_test, baseline_preds))
b_cm = confusion_matrix(y_test, baseline_preds)
b_cm_norm = (b_cm.astype('float') / b_cm.sum(axis=1)[:, np.newaxis]).tolist()
b_report = classification_report(y_test, baseline_preds, target_names=class_names, output_dict=True)

reports["baseline_tfidf_heuristic"] = {
    "name": "Baseline (TF-IDF + Heuristic)",
    "artifact_file": "models/baseline_tfidf.joblib",
    "description": "Lexical TF-IDF Vector Space cosine similarity combined with keyword skill coverage heuristic.",
    "accuracy": round(b_acc, 4),
    "accuracy_percentage": f"{b_acc * 100:.2f}%",
    "confusion_matrix": {
        "raw_counts": b_cm.tolist(),
        "normalized_row_percentages": [[round(val, 4) for val in row] for row in b_cm_norm],
        "class_labels": class_names
    },
    "classification_report": b_report
}

# -------------------------------------------------------------
# 2. Semantic NLP Model (SBERT all-MiniLM-L6-v2)
# -------------------------------------------------------------
print("Evaluating Semantic SBERT Model...")
semantic_clf = LogisticRegression(C=1.0, max_iter=200, random_state=42)
semantic_clf.fit(X_train[:, 0].reshape(-1, 1), y_train)

sbert_preds = semantic_clf.predict(X_test[:, 0].reshape(-1, 1))
sbert_probas = semantic_clf.predict_proba(X_test[:, 0].reshape(-1, 1))

s_acc = float(accuracy_score(y_test, sbert_preds))
s_cm = confusion_matrix(y_test, sbert_preds)
s_cm_norm = (s_cm.astype('float') / s_cm.sum(axis=1)[:, np.newaxis]).tolist()
s_report = classification_report(y_test, sbert_preds, target_names=class_names, output_dict=True)
s_auc = float(roc_auc_score(y_test, sbert_probas, multi_class='ovr'))

reports["semantic_nlp_sbert"] = {
    "name": "Semantic NLP (SBERT all-MiniLM-L6-v2)",
    "artifact_file": "sentence-transformers/all-MiniLM-L6-v2",
    "description": "Dense 384-dimensional contextual embeddings measuring deep semantic similarity with calibrated softmax classifier.",
    "accuracy": round(s_acc, 4),
    "accuracy_percentage": f"{s_acc * 100:.2f}%",
    "roc_auc_ovr": round(s_auc, 4),
    "confusion_matrix": {
        "raw_counts": s_cm.tolist(),
        "normalized_row_percentages": [[round(val, 4) for val in row] for row in s_cm_norm],
        "class_labels": class_names
    },
    "classification_report": s_report
}

# -------------------------------------------------------------
# 3. Classical Machine Learning Model (HistGradientBoosting)
# -------------------------------------------------------------
print("Evaluating Classical Classifier (HistGradientBoosting)...")
classical_model = joblib.load(CLASSICAL_MODEL_PATH)
c_preds = classical_model.predict(X_test)
c_probas = classical_model.predict_proba(X_test)

c_acc = float(accuracy_score(y_test, c_preds))
c_cm = confusion_matrix(y_test, c_preds)
c_cm_norm = (c_cm.astype('float') / c_cm.sum(axis=1)[:, np.newaxis]).tolist()
c_report = classification_report(y_test, c_preds, target_names=class_names, output_dict=True)
c_auc = float(roc_auc_score(y_test, c_probas, multi_class='ovr'))

reports["classical_hist_gradient_boosting"] = {
    "name": "Classical ML (HistGradientBoosting)",
    "artifact_file": "models/classical_classifier.joblib",
    "description": "Gradient Boosted Decision Trees trained on 15 engineered lexical, semantic, experience, and qualification features.",
    "accuracy": round(c_acc, 4),
    "accuracy_percentage": f"{c_acc * 100:.2f}%",
    "roc_auc_ovr": round(c_auc, 4),
    "confusion_matrix": {
        "raw_counts": c_cm.tolist(),
        "normalized_row_percentages": [[round(val, 4) for val in row] for row in c_cm_norm],
        "class_labels": class_names
    },
    "classification_report": c_report
}

# -------------------------------------------------------------
# 4. Hybrid Stacking Ensemble (Winning Production Model)
# -------------------------------------------------------------
print("Evaluating Hybrid Stacking Ensemble...")
hybrid_model = joblib.load(HYBRID_MODEL_PATH)
h_preds = hybrid_model.predict(X_test)
h_probas = hybrid_model.predict_proba(X_test)

h_acc = float(accuracy_score(y_test, h_preds))
h_cm = confusion_matrix(y_test, h_preds)
h_cm_norm = (h_cm.astype('float') / h_cm.sum(axis=1)[:, np.newaxis]).tolist()
h_report = classification_report(y_test, h_preds, target_names=class_names, output_dict=True)
h_auc = float(roc_auc_score(y_test, h_probas, multi_class='ovr'))

reports["hybrid_stacking_ensemble"] = {
    "name": "Hybrid Ensemble (Contextual SBERT + Structured Constraints)",
    "artifact_file": "models/hybrid_ensemble.joblib",
    "description": "Multi-Modal Stacking Meta-Classifier with Sigmoid probability calibration fusing SBERT dense semantics with structured constraints.",
    "is_production_winning_model": True,
    "accuracy": round(h_acc, 4),
    "accuracy_percentage": f"{h_acc * 100:.2f}%",
    "roc_auc_ovr": round(h_auc, 4),
    "confusion_matrix": {
        "raw_counts": h_cm.tolist(),
        "normalized_row_percentages": [[round(val, 4) for val in row] for row in h_cm_norm],
        "class_labels": class_names
    },
    "classification_report": h_report
}

# Overall Report Metadata
final_output = {
    "project": "CampusPe AI/ML Internship Technical Assessment",
    "evaluation_dataset": "cnamuangtoun/resume-job-description-fit",
    "test_set_sample_count": len(y_test),
    "classes": class_names,
    "models": reports
}

# Save report
out_path_root = ROOT_DIR / "models_evaluation_report.json"
out_path_models = MODELS_DIR / "models_evaluation_report.json"

with open(out_path_root, "w") as f:
    json.dump(final_output, f, indent=2)

with open(out_path_models, "w") as f:
    json.dump(final_output, f, indent=2)

print(f"[SUCCESS] Models report generated and saved to:")
print(f"  - {out_path_root}")
print(f"  - {out_path_models}")
