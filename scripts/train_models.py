"""
End-to-end model training, validation, cross-validation, and benchmarking.
Fulfills Section 2.D and Section 2.E of CampusPe Technical Assignment.
"""

import os
import sys
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sentence_transformers import SentenceTransformer

from src.config import (
    RAW_DATA_PATH, MODELS_DIR, DATA_DIR, RANDOM_STATE,
    BASELINE_MODEL_PATH, CLASSICAL_MODEL_PATH, HYBRID_MODEL_PATH, SCALER_PATH
)
from src.preprocessor import clean_text
from src.skill_extractor import SkillExtractor
from src.experience_extractor import ExperienceExtractor
from src.feature_engineering import FeatureEngineer
from src.models import (
    BaselineLexicalModel, ClassicalMLModel,
    SemanticTransformerModel, HybridEnsembleModel
)

print("=" * 70)
print("CAMPUSPE AI/ML ASSIGNMENT: MODEL TRAINING & BENCHMARKING PIPELINE")
print("=" * 70)

# 1. Load Data
print("\n[Step 1/6] Loading cached dataset...")
df_raw = pd.read_parquet(RAW_DATA_PATH)
print(f"Total raw dataset: {len(df_raw)} pairs.")

# Create balanced stratified representative sample
SAMPLE_SIZE = 2400
df_sampled, _ = train_test_split(
    df_raw,
    train_size=SAMPLE_SIZE,
    stratify=df_raw['suitability_numeric'],
    random_state=RANDOM_STATE
)
df_sampled = df_sampled.reset_index(drop=True)

print(f"Stratified sample for training & rigorous benchmarking: {len(df_sampled)} pairs.")
print(df_sampled['suitability'].value_counts())

# 2. Strict Train/Test Split (Preventing Data Leakage)
print("\n[Step 2/6] Performing 80/20 Stratified Train/Test split...")
train_df, test_df = train_test_split(
    df_sampled,
    test_size=0.20,
    stratify=df_sampled['suitability_numeric'],
    random_state=RANDOM_STATE
)
print(f"Training set: {len(train_df)} | Held-out Test set: {len(test_df)}")

# 3. Fit Preprocessing & Feature Extraction on Train ONLY
print("\n[Step 3/6] Initializing models and encoding text features...")
sbert = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
feat_eng = FeatureEngineer(sbert_model=sbert)
feat_eng.fit_tfidf(train_df['resume_text'].tolist() + train_df['job_description_text'].tolist())

# Save TF-IDF model
joblib.dump(feat_eng.tfidf, BASELINE_MODEL_PATH)

def extract_features_batch(df_subset, desc="Extracting"):
    print(f"--> {desc} features for {len(df_subset)} pairs...")
    t0 = time.time()
    
    # Pre-encode in batches for speed
    r_texts = [clean_text(t) for t in df_subset['resume_text']]
    j_texts = [clean_text(t) for t in df_subset['job_description_text']]
    
    r_embs = sbert.encode(r_texts, batch_size=128, show_progress_bar=False, normalize_embeddings=True)
    j_embs = sbert.encode(j_texts, batch_size=128, show_progress_bar=False, normalize_embeddings=True)
    semantic_sims = np.sum(r_embs * j_embs, axis=1)

    r_tfidf = feat_eng.tfidf.transform(r_texts)
    j_tfidf = feat_eng.tfidf.transform(j_texts)
    tfidf_sims = np.asarray(r_tfidf.multiply(j_tfidf).sum(axis=1)).flatten()

    feature_matrix = []
    skill_ext = SkillExtractor()
    exp_ext = ExperienceExtractor()

    for idx, (_, row) in enumerate(df_subset.iterrows()):
        r_c = r_texts[idx]
        j_c = j_texts[idx]

        sm = skill_ext.match_skills(r_c, j_c)
        em = exp_ext.assess_experience_and_qualifications(r_c, j_c)

        r_words = len(r_c.split())
        j_words = len(j_c.split())
        len_ratio = r_words / (j_words + 1e-5)

        r_tok = set(r_c.lower().split())
        j_tok = set(j_c.lower().split())
        tok_jaccard = len(r_tok & j_tok) / len(r_tok | j_tok) if (r_tok and j_tok) else 0.0

        cand_s = set(sm['candidate_skills'])
        req_s = set(sm['required_skills'])
        skill_jaccard = len(cand_s & req_s) / len(cand_s | req_s) if (cand_s and req_s) else 0.0

        deg_match = 1.0 if em['qualification_satisfied'] else 0.0

        feat_row = [
            semantic_sims[idx],
            tfidf_sims[idx],
            sm['skill_coverage'],
            skill_jaccard,
            sm['matched_count'],
            len(sm['missing_mandatory_skills']),
            em['candidate_experience_years'],
            em['required_experience_years'],
            em['experience_gap_years'],
            1.0 if em['experience_satisfied'] else 0.0,
            deg_match,
            r_words,
            j_words,
            len_ratio,
            tok_jaccard
        ]
        feature_matrix.append(feat_row)

    elapsed = time.time() - t0
    print(f"    Completed in {elapsed:.1f}s ({len(df_subset)/elapsed:.1f} pairs/sec)")
    return np.array(feature_matrix, dtype=np.float32)

X_train = extract_features_batch(train_df, "Train Set")
y_train = train_df['suitability_numeric'].values

X_test = extract_features_batch(test_df, "Test Set")
y_test = test_df['suitability_numeric'].values

# Fit Feature Scaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, SCALER_PATH)

# Save split for fast evaluation and inspection
np.savez_compressed(
    os.path.join(DATA_DIR, "train_test_split.npz"),
    X_train=X_train, y_train=y_train,
    X_test=X_test, y_test=y_test
)

# 4. Train and Compare Models
print("\n[Step 4/6] Training & Comparing Candidate Approaches...")

# Model 1: Baseline
print("\n--> Approach 1: Evaluating Baseline Lexical Model...")
baseline = BaselineLexicalModel()
baseline_metrics = baseline.evaluate(X_test, y_test)
print("Baseline Results:", baseline_metrics)

# Model 2: Classical ML (HistGradientBoosting)
print("\n--> Approach 2: Training Classical ML (HistGradientBoosting)...")
classical = ClassicalMLModel(random_state=RANDOM_STATE)
classical.fit(X_train, y_train)
classical_metrics = classical.evaluate(X_test, y_test)
joblib.dump(classical.model, CLASSICAL_MODEL_PATH)
print("Classical ML Results:", classical_metrics)

# Model 3: Semantic Transformer (SBERT + Softmax)
print("\n--> Approach 3: Training Semantic NLP (SBERT)...")
semantic_model = SemanticTransformerModel(random_state=RANDOM_STATE)
semantic_model.fit(X_train[:, 0], y_train)
semantic_metrics = semantic_model.evaluate(X_test[:, 0], y_test)
print("Semantic Model Results:", semantic_metrics)

# Model 4: Hybrid Stacking Ensemble (The Winning Model)
print("\n--> Approach 4: Training Hybrid Stacking Ensemble (Winning Solution)...")
hybrid = HybridEnsembleModel(random_state=RANDOM_STATE)
hybrid.fit(X_train, y_train)
hybrid_metrics = hybrid.evaluate(X_test, y_test)
joblib.dump(hybrid.model, HYBRID_MODEL_PATH)
print("Hybrid Ensemble Results:", hybrid_metrics)

# 5. Stratified 5-Fold Cross Validation (Section 2.D)
print("\n[Step 5/6] Performing 5-Fold Stratified Cross-Validation on Hybrid Model...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_macro_f1s = []
cv_accuracies = []

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
    X_tr_fold, y_tr_fold = X_train[train_idx], y_train[train_idx]
    X_val_fold, y_val_fold = X_train[val_idx], y_train[val_idx]

    fold_model = HybridEnsembleModel(random_state=RANDOM_STATE)
    fold_model.fit(X_tr_fold, y_tr_fold)
    val_metrics = fold_model.evaluate(X_val_fold, y_val_fold)
    
    cv_macro_f1s.append(val_metrics['macro_f1'])
    cv_accuracies.append(val_metrics['accuracy'])
    print(f"  Fold {fold}: Accuracy = {val_metrics['accuracy']:.4f}, Macro-F1 = {val_metrics['macro_f1']:.4f}")

cv_summary = {
    "mean_macro_f1": float(np.mean(cv_macro_f1s)),
    "std_macro_f1": float(np.std(cv_macro_f1s)),
    "mean_accuracy": float(np.mean(cv_accuracies)),
    "std_accuracy": float(np.std(cv_accuracies))
}
print(f"5-Fold CV Mean Macro-F1: {cv_summary['mean_macro_f1']:.4f} (+/- {cv_summary['std_macro_f1']:.4f})")

# 6. Save Experiment Log
print("\n[Step 6/6] Generating Experiment Log...")
experiment_log = {
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    "dataset_size_sampled": len(df_sampled),
    "train_size": len(train_df),
    "test_size": len(test_df),
    "features_count": len(FeatureEngineer.FEATURE_NAMES),
    "feature_names": FeatureEngineer.FEATURE_NAMES,
    "models_benchmark": [
        baseline_metrics,
        classical_metrics,
        semantic_metrics,
        hybrid_metrics
    ],
    "winning_model": "Hybrid Ensemble (Contextual SBERT + Structured Constraints)",
    "cross_validation_5fold": cv_summary
}

with open("experiment_log.json", "w") as f:
    json.dump(experiment_log, f, indent=2)

print("\n" + "=" * 70)
print("TRAINING PIPELINE COMPLETE! Artifacts and experiment_log.json saved successfully.")
print("=" * 70)
