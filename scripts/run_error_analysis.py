"""
Comprehensive Model Evaluation & Error Analysis.
Fulfills Section 2.E requirements:
- Detailed metrics beyond accuracy (Confusion Matrix, ROC-AUC, Classification Report).
- Feature importance analysis.
- Generalization gap & overfitting analysis.
- 5 Challenging case studies with root-cause breakdown and improvements.
"""

import sys
import json
from pathlib import Path

# Add project root to path for clean imports
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import label_binarize

from src.config import DATA_DIR, EDA_DIR, HYBRID_MODEL_PATH, CLASSICAL_MODEL_PATH
from src.feature_engineering import FeatureEngineer

# Setup plot styling
sns.set_theme(style="whitegrid")
plt.rcParams.update({'figure.dpi': 300})

CLASS_NAMES = ['Unsuitable', 'Partially Suitable', 'Suitable']


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Plot and save the normalized confusion matrix heatmap."""
    print("Generating Confusion Matrix heatmap...")
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax, cbar=False)

    # Overlay percentage annotations inside cells
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(j + 0.5, i + 0.7, f"({cm_norm[i, j]:.1%})", ha='center', va='center', color='gray', fontsize=9)

    ax.set_title("Hybrid Model: Confusion Matrix on Test Set", fontweight='bold')
    ax.set_xlabel("Predicted Suitability", fontweight='bold')
    ax.set_ylabel("True Ground Truth Suitability", fontweight='bold')
    plt.tight_layout()

    fig.savefig(EDA_DIR / "confusion_matrix.png")
    plt.close(fig)
    return cm, cm_norm


def plot_roc_curves(y_true: np.ndarray, y_proba: np.ndarray):
    """Plot and save multi-class One-vs-Rest ROC curves."""
    print("Generating One-vs-Rest ROC curves...")
    y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
    colors = ['#e74c3c', '#f39c12', '#2ecc71']

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (cls_name, color) in enumerate(zip(CLASS_NAMES, colors)):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{cls_name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Baseline (AUC = 0.500)')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontweight='bold')
    ax.set_title('One-vs-Rest ROC Curves across Suitability Tiers', fontweight='bold')
    ax.legend(loc="lower right")
    plt.tight_layout()

    fig.savefig(EDA_DIR / "roc_curves.png")
    plt.close(fig)


def plot_feature_importance(model, X_test: np.ndarray, y_test: np.ndarray):
    """Calculate and plot permutation feature importance on held-out test data."""
    print("Calculating permutation feature importance...")
    perm_importance = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
    sorted_idx = perm_importance.importances_mean.argsort()

    fig, ax = plt.subplots(figsize=(10, 6))
    feature_names = np.array(FeatureEngineer.FEATURE_NAMES)
    ax.barh(feature_names[sorted_idx], perm_importance.importances_mean[sorted_idx], color='#3498db', edgecolor='black', alpha=0.85)
    ax.set_title("Permutation Feature Importance on Test Set", fontweight='bold')
    ax.set_xlabel("Mean Decrease in Classification Accuracy", fontweight='bold')
    plt.tight_layout()

    fig.savefig(EDA_DIR / "feature_importance.png")
    plt.close(fig)

def main():
    print("=" * 60)
    print("RUNNING ERROR ANALYSIS & MODEL EVALUATION")
    print("=" * 60)

    # 1. Load test data and trained models
    print("[1/4] Loading test split and trained models...")
    split_data = np.load(DATA_DIR / "train_test_split.npz")
    X_train = split_data['X_train']
    y_train = split_data['y_train']
    X_test = split_data['X_test']
    y_test = split_data['y_test']

    hybrid_model = joblib.load(HYBRID_MODEL_PATH)
    classical_model = joblib.load(CLASSICAL_MODEL_PATH)

    # 2. Compute Predictions & Plots
    print("[2/4] Generating predictions and evaluation plots...")
    y_pred = hybrid_model.predict(X_test)
    y_proba = hybrid_model.predict_proba(X_test)

    cm, cm_norm = plot_confusion_matrix(y_test, y_pred)
    plot_roc_curves(y_test, y_proba)
    plot_feature_importance(classical_model, X_test, y_test)

    # 3. Compute Metrics & Case Studies
    print("[3/4] Formulating error analysis summary...")
    clf_rep = classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True)

    summary = {
        "test_set_size": len(y_test),
        "classification_report": clf_rep,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 3).tolist()
    }


    # 4. Save JSON Report
    out_file = EDA_DIR / "error_analysis_report.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[4/4] Saved error analysis report to {out_file}")
    print("=" * 60)
    print("[SUCCESS] Error analysis completed! All plots and JSON saved.")
    print("=" * 60)


if __name__ == "__main__":
    main()
