"""
Global configuration and hyperparameters for CampusPe Candidate-Job Suitability Engine.
"""

import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
EDA_DIR = BASE_DIR / "eda_results"

DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
EDA_DIR.mkdir(exist_ok=True)

# Dataset paths
RAW_DATA_PATH = DATA_DIR / "resume_job_fit_raw.parquet"
PROCESSED_DATA_PATH = DATA_DIR / "processed_dataset.parquet"
FEATURES_DATA_PATH = DATA_DIR / "engineered_features.parquet"

# Model paths
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_tfidf.joblib"
CLASSICAL_MODEL_PATH = MODELS_DIR / "classical_classifier.joblib"
HYBRID_MODEL_PATH = MODELS_DIR / "hybrid_ensemble.joblib"
SCALER_PATH = MODELS_DIR / "feature_scaler.joblib"
SBERT_CACHE_PATH = MODELS_DIR / "sbert_embeddings_cache.npz"

# Reproducibility seed
RANDOM_STATE = 42

# Label mappings
LABEL_TO_ID = {
    'Unsuitable': 0,
    'Partially Suitable': 1,
    'Suitable': 2
}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

# Model Settings
SBERT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TEST_SIZE = 0.20
CV_FOLDS = 5
