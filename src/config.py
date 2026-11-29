"""
Global configuration and hyperparameters for CampusPe Candidate-Job Suitability Engine.
"""

import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Robust MODELS_DIR discovery for local, container, and Vercel serverless environments
candidate_model_dirs = [
    BASE_DIR / "api" / "models",
    Path.cwd() / "api" / "models",
    Path("/var/task/api/models"),
    BASE_DIR / "models",
    Path.cwd() / "models",
    Path("/var/task/models")
]
MODELS_DIR = next((d for d in candidate_model_dirs if d.exists()), BASE_DIR / "models")
EDA_DIR = BASE_DIR / "eda_results"

# Serverless-friendly cache directories
if os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
    os.environ.setdefault("HF_HOME", "/tmp/huggingface")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/tmp/transformers")
    os.environ.setdefault("TORCH_HOME", "/tmp/torch")

for d in (DATA_DIR, MODELS_DIR, EDA_DIR):
    try:
        d.mkdir(exist_ok=True)
    except OSError:
        pass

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
