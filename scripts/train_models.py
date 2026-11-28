"""
Model Training, Validation, and Benchmarking Pipeline.
Fulfills Section 2.D and 2.E requirements:
- Trains and benchmarks 4 candidate models (Baseline, Semantic NLP, Classical ML, Hybrid Ensemble).
- Evaluates with 5-Fold Stratified Cross-Validation.
- Saves trained model artifacts and experiment_log.json.
"""

import sys
import json
import time
from pathlib import Path

# Add project root to path for clean imports
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sentence_transformers import SentenceTransformer

from src.config import (
    RAW_DATA_PATH, DATA_DIR, RANDOM_STATE,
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


def load_and_split_data(sample_size: int = 2400):
    """Load cached dataset and create strict 80/20 stratified train/test split."""
    print(f"\n[1/6] Loading dataset from {RAW_DATA_PATH}...")
    df_raw = pd.read_parquet(RAW_DATA_PATH)

    # Stratified representative sample
    df_sampled, _ = train_test_split(
        df_raw,
        train_size=sample_size,
        stratify=df_raw['suitability_numeric'],
        random_state=RANDOM_STATE
    )
    df_sampled = df_sampled.reset_index(drop=True)

    print(f"Sampled {len(df_sampled)} pairs for training and evaluation:")
    print(df_sampled['suitability'].value_counts().to_string())

    # 80/20 Stratified Split (prevents data leakage)
    train_df, test_df = train_test_split(
        df_sampled,
        test_size=0.20,
        stratify=df_sampled['suitability_numeric'],
        random_state=RANDOM_STATE
    )
    print(f"Train split: {len(train_df)} pairs | Held-out Test split: {len(test_df)} pairs")
    return train_df, test_df


def extract_features(df_subset: pd.DataFrame, sbert_model: SentenceTransformer, feat_eng: FeatureEngineer, desc: str = "Dataset") -> np.ndarray:
    """Extract 15-dimensional multi-modal feature matrix from resume-job pairs."""
    print(f"\n[Feature Extraction] Encoding {desc} ({len(df_subset)} pairs)...")
    t0 = time.time()

    # Clean text
    r_texts = [clean_text(t) for t in df_subset['resume_text']]
    j_texts = [clean_text(t) for t in df_subset['job_description_text']]

    # 1. Dense Semantic Embeddings (batch processed for speed)
    r_embs = sbert_model.encode(r_texts, batch_size=128, show_progress_bar=False, normalize_embeddings=True)
    j_embs = sbert_model.encode(j_texts, batch_size=128, show_progress_bar=False, normalize_embeddings=True)
    semantic_sims = np.sum(r_embs * j_embs, axis=1)

    # 2. TF-IDF Lexical Similarity
    r_tfidf = feat_eng.tfidf.transform(r_texts)
    j_tfidf = feat_eng.tfidf.transform(j_texts)
    tfidf_sims = np.asarray(r_tfidf.multiply(j_tfidf).sum(axis=1)).flatten()

    # 3. Structured Skill, Experience & Length Features
    skill_ext = SkillExtractor()
    exp_ext = ExperienceExtractor()
    feature_rows = []

    for idx in range(len(df_subset)):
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

        # Construct 15-feature numerical vector
        row_vector = [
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
        feature_rows.append(row_vector)

    elapsed = time.time() - t0
    print(f"Extracted {len(feature_rows)} feature rows in {elapsed:.1f}s ({len(feature_rows)/elapsed:.1f} pairs/sec)")
    return np.array(feature_rows, dtype=np.float32)


def main():
    print("=" * 70)
    print("CAMPUSPE MODEL TRAINING & BENCHMARKING PIPELINE")
    print("=" * 70)

    # 1. Load Data
    train_df, test_df = load_and_split_data(sample_size=2400)

    # 2. Fit TF-IDF on Training Data Only (Zero Data Leakage)
    print("\n[2/6] Fitting TF-IDF Vectorizer and SBERT Encoder...")
    sbert_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    feat_eng = FeatureEngineer(sbert_model=sbert_model)
    feat_eng.fit_tfidf(train_df['resume_text'].tolist() + train_df['job_description_text'].tolist())

    # Save TF-IDF model
    joblib.dump(feat_eng.tfidf, BASELINE_MODEL_PATH)

    # 3. Extract Feature Matrices
    X_train = extract_features(train_df, sbert_model, feat_eng, desc="Train Set")
    y_train = train_df['suitability_numeric'].values

    X_test = extract_features(test_df, sbert_model, feat_eng, desc="Test Set")
    y_test = test_df['suitability_numeric'].values

    # Fit and save Feature Scaler
    scaler = StandardScaler()
    scaler.fit(X_train)
    joblib.dump(scaler, SCALER_PATH)

    # Save train/test split data for reproducibility and error analysis
    np.savez_compressed(
        DATA_DIR / "train_test_split.npz",
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test
    )

    # 4. Train and Benchmark 4 Modeling Approaches
    print("\n[3/6] Training & Benchmarking Models...")

    # Model 1: Baseline
    print("\n--> 1. Evaluating Baseline (TF-IDF + Heuristic)...")
    baseline = BaselineLexicalModel()
    baseline_results = baseline.evaluate(X_test, y_test)
    print(f"    Accuracy: {baseline_results['accuracy']:.4f} | Macro F1: {baseline_results['macro_f1']:.4f}")

    # Model 2: Classical ML (HistGradientBoosting)
    print("\n--> 2. Training Classical ML (HistGradientBoosting)...")
    classical = ClassicalMLModel(random_state=RANDOM_STATE)
    classical.fit(X_train, y_train)
    classical_results = classical.evaluate(X_test, y_test)
    joblib.dump(classical.model, CLASSICAL_MODEL_PATH)
    print(f"    Accuracy: {classical_results['accuracy']:.4f} | Macro F1: {classical_results['macro_f1']:.4f} | ROC-AUC: {classical_results['roc_auc_ovr']:.4f}")

    # Model 3: Semantic NLP (SBERT)
    print("\n--> 3. Training Semantic NLP (SBERT all-MiniLM-L6-v2)...")
    semantic = SemanticTransformerModel(random_state=RANDOM_STATE)
    semantic.fit(X_train[:, 0], y_train)
    semantic_results = semantic.evaluate(X_test[:, 0], y_test)
    print(f"    Accuracy: {semantic_results['accuracy']:.4f} | Macro F1: {semantic_results['macro_f1']:.4f} | ROC-AUC: {semantic_results['roc_auc_ovr']:.4f}")

    # Model 4: Hybrid Stacking Ensemble (Winning Production Model)
    print("\n--> 4. Training Hybrid Stacking Ensemble (Winning Production Solution)...")
    hybrid = HybridEnsembleModel(random_state=RANDOM_STATE)
    hybrid.fit(X_train, y_train)
    hybrid_results = hybrid.evaluate(X_test, y_test)
    joblib.dump(hybrid.model, HYBRID_MODEL_PATH)
    print(f"    Accuracy: {hybrid_results['accuracy']:.4f} | Macro F1: {hybrid_results['macro_f1']:.4f} | Precision: {hybrid_results['precision_macro']:.4f} | ROC-AUC: {hybrid_results['roc_auc_ovr']:.4f}")

    # 5. Stratified 5-Fold Cross-Validation
    print("\n[4/6] Running 5-Fold Stratified Cross-Validation on Hybrid Model...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_f1_scores = []
    cv_acc_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
        fold_model = HybridEnsembleModel(random_state=RANDOM_STATE)
        fold_model.fit(X_train[train_idx], y_train[train_idx])
        metrics = fold_model.evaluate(X_train[val_idx], y_train[val_idx])
        cv_f1_scores.append(metrics['macro_f1'])
        cv_acc_scores.append(metrics['accuracy'])
        print(f"    Fold {fold}: Accuracy = {metrics['accuracy']:.4f}, Macro-F1 = {metrics['macro_f1']:.4f}")

    cv_summary = {
        "mean_macro_f1": float(np.mean(cv_f1_scores)),
        "std_macro_f1": float(np.std(cv_f1_scores)),
        "mean_accuracy": float(np.mean(cv_acc_scores)),
        "std_accuracy": float(np.std(cv_acc_scores))
    }
    print(f"    5-Fold CV Mean Macro-F1: {cv_summary['mean_macro_f1']:.4f} (+/- {cv_summary['std_macro_f1']:.4f})")

    # 6. Save Experiment Log
    print("\n[5/6] Saving experiment log to experiment_log.json...")
    experiment_log = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_size_sampled": len(train_df) + len(test_df),
        "train_size": len(train_df),
        "test_size": len(test_df),
        "features_count": len(FeatureEngineer.FEATURE_NAMES),
        "feature_names": FeatureEngineer.FEATURE_NAMES,
        "models_benchmark": [
            baseline_results,
            classical_results,
            semantic_results,
            hybrid_results
        ],
        "winning_model": "Hybrid Ensemble (Contextual SBERT + Structured Constraints)",
        "cross_validation_5fold": cv_summary
    }

    with open("experiment_log.json", "w") as f:
        json.dump(experiment_log, f, indent=2)

    print("\n" + "=" * 70)
    print("[SUCCESS] All models trained, benchmarked, and artifacts saved successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
