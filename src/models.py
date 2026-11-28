"""
Model architectures for Candidate-Job Suitability Assessment.
Fulfills Section 2.D of CampusPe Technical Assignment:
1. Baseline: TF-IDF Lexical + Heuristic Scorer
2. Classical ML: HistGradientBoosting / Random Forest on Engineered Features
3. Modern Semantic NLP: Dense Sentence-Transformers Bi-Encoder
4. Hybrid Stacking Ensemble: Fused Contextual & Structured Meta-Model (Winning Production Model)
"""

import numpy as np
from typing import Dict, Any, List, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


class BaselineLexicalModel:
    """
    Baseline Model: Lexical TF-IDF Vector Space Cosine Similarity + Skill Overlap Heuristic.
    Provides a standardized benchmark to demonstrate the quantitative value of machine learning.
    """

    def __init__(self):
        self.name = "Baseline (TF-IDF + Heuristic)"

    def predict_score_and_class(self, tfidf_sim: float, skill_coverage: float) -> Tuple[float, int]:
        """
        Calculate score (0-100) and discrete class:
        0: Unsuitable, 1: Partially Suitable, 2: Suitable
        """
        # Linear combination of surface overlap and skill coverage
        raw_score = (0.5 * tfidf_sim + 0.5 * skill_coverage) * 100.0
        score = float(np.clip(raw_score, 0.0, 100.0))

        if score >= 65.0:
            pred_class = 2  # Suitable
        elif score >= 35.0:
            pred_class = 1  # Partially Suitable
        else:
            pred_class = 0  # Unsuitable

        return score, pred_class

    def evaluate(self, X_features: np.ndarray, y_true: np.ndarray) -> Dict[str, Any]:
        """Evaluate baseline on feature matrix (tfidf_similarity at col 1, skill_coverage at col 2)."""
        preds = []
        scores = []
        for row in X_features:
            s, c = self.predict_score_and_class(float(row[1]), float(row[2]))
            scores.append(s)
            preds.append(c)

        preds = np.array(preds)
        return {
            "model_name": self.name,
            "accuracy": float(accuracy_score(y_true, preds)),
            "macro_f1": float(f1_score(y_true, preds, average='macro', zero_division=0)),
            "weighted_f1": float(f1_score(y_true, preds, average='weighted', zero_division=0)),
            "precision_macro": float(precision_score(y_true, preds, average='macro', zero_division=0)),
            "recall_macro": float(recall_score(y_true, preds, average='macro', zero_division=0))
        }


class ClassicalMLModel:
    """
    Supervised Classical ML: Gradient Boosted Decision Trees on 15 Engineered Features.
    Handles non-linear feature interactions (e.g. high skill overlap but large experience gap).
    """

    def __init__(self, random_state: int = 42):
        self.name = "Classical ML (HistGradientBoosting)"
        self.model = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=random_state
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        preds = self.predict(X_test)
        probas = self.predict_proba(X_test)
        try:
            auc = float(roc_auc_score(y_test, probas, multi_class='ovr'))
        except Exception:
            auc = None

        return {
            "model_name": self.name,
            "accuracy": float(accuracy_score(y_test, preds)),
            "macro_f1": float(f1_score(y_test, preds, average='macro', zero_division=0)),
            "weighted_f1": float(f1_score(y_test, preds, average='weighted', zero_division=0)),
            "precision_macro": float(precision_score(y_test, preds, average='macro', zero_division=0)),
            "recall_macro": float(recall_score(y_test, preds, average='macro', zero_division=0)),
            "roc_auc_ovr": auc
        }


class SemanticTransformerModel:
    """
    Modern Semantic NLP Model: Dense Bi-Encoder contextual cosine similarity calibrated with Softmax.
    Evaluates semantic meaning and contextual relevance beyond lexical overlap.
    """

    def __init__(self, random_state: int = 42):
        self.name = "Semantic NLP (SBERT all-MiniLM-L6-v2)"
        # Softmax classifier fitted strictly on dense semantic cosine features
        self.clf = LogisticRegression(C=1.0, max_iter=200, random_state=random_state)

    def fit(self, semantic_sims: np.ndarray, y: np.ndarray):
        X = semantic_sims.reshape(-1, 1)
        self.clf.fit(X, y)
        return self

    def predict(self, semantic_sims: np.ndarray) -> np.ndarray:
        X = semantic_sims.reshape(-1, 1)
        return self.clf.predict(X)

    def predict_proba(self, semantic_sims: np.ndarray) -> np.ndarray:
        X = semantic_sims.reshape(-1, 1)
        return self.clf.predict_proba(X)

    def evaluate(self, semantic_sims_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        preds = self.predict(semantic_sims_test)
        probas = self.predict_proba(semantic_sims_test)
        try:
            auc = float(roc_auc_score(y_test, probas, multi_class='ovr'))
        except Exception:
            auc = None

        return {
            "model_name": self.name,
            "accuracy": float(accuracy_score(y_test, preds)),
            "macro_f1": float(f1_score(y_test, preds, average='macro', zero_division=0)),
            "weighted_f1": float(f1_score(y_test, preds, average='weighted', zero_division=0)),
            "precision_macro": float(precision_score(y_test, preds, average='macro', zero_division=0)),
            "recall_macro": float(recall_score(y_test, preds, average='macro', zero_division=0)),
            "roc_auc_ovr": auc
        }


class HybridEnsembleModel:
    """
    Production Winning Architecture: Multi-Modal Stacking Ensemble.
    Fuses dense contextual semantic representations with fine-grained structured constraints
    (mandatory skill penalty, experience gap, education qualification, vocabulary density).
    """

    def __init__(self, random_state: int = 42):
        self.name = "Hybrid Ensemble (Contextual SBERT + Structured Constraints)"
        base_hgb = HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.07,
            max_leaf_nodes=35,
            min_samples_leaf=15,
            l2_regularization=1.5,
            random_state=random_state
        )
        # Use probability calibration for trustworthy confidence scores
        self.model = CalibratedClassifierCV(estimator=base_hgb, method='sigmoid', cv=3)

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def compute_matching_score(self, X_row: np.ndarray, probas_row: np.ndarray) -> float:
        """
        Compute calibrated 0-100 matching score integrating:
        - Model posterior probability (P(Suitable) * 100 + 0.5 * P(Partially Suitable) * 100)
        - Semantic contextual similarity
        - Mandatory missing skill penalties
        - Experience gap adjustments
        """
        p_unsuitable = probas_row[0]
        p_partial = probas_row[1]
        p_suitable = probas_row[2]

        # Base probabilistic score
        prob_score = (p_suitable * 100.0) + (p_partial * 55.0)

        # Contextual semantic boost
        semantic_sim = X_row[0]
        semantic_boost = max(0.0, (semantic_sim - 0.40) * 20.0)

        # Mandatory missing penalty
        missing_mandatory_count = X_row[5]
        mandatory_penalty = min(30.0, missing_mandatory_count * 10.0)

        # Experience gap adjustment
        exp_gap = X_row[8]
        exp_adj = 0.0
        if exp_gap < 0:
            exp_adj = max(-20.0, exp_gap * 3.0)  # Penalty for missing required years

        final_score = prob_score + semantic_boost - mandatory_penalty + exp_adj
        return float(np.clip(final_score, 0.0, 100.0))

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        preds = self.predict(X_test)
        probas = self.predict_proba(X_test)
        try:
            auc = float(roc_auc_score(y_test, probas, multi_class='ovr'))
        except Exception:
            auc = None

        return {
            "model_name": self.name,
            "accuracy": float(accuracy_score(y_test, preds)),
            "macro_f1": float(f1_score(y_test, preds, average='macro', zero_division=0)),
            "weighted_f1": float(f1_score(y_test, preds, average='weighted', zero_division=0)),
            "precision_macro": float(precision_score(y_test, preds, average='macro', zero_division=0)),
            "recall_macro": float(recall_score(y_test, preds, average='macro', zero_division=0)),
            "roc_auc_ovr": auc
        }
