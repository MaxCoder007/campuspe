"""
Production Inference Engine for Candidate-Job Suitability Assessment.
"""

import os
import re
import json
import joblib
import numpy as np
from typing import Dict, Any, Union
from pathlib import Path

try:
    from sentence_transformers import SentenceTransformer
    HAS_SBERT = True
except ImportError:
    HAS_SBERT = False

from src.config import HYBRID_MODEL_PATH, BASELINE_MODEL_PATH, SBERT_MODEL_NAME, ID_TO_LABEL
from src.preprocessor import clean_text, mask_negations, extract_text_from_pdf
from src.skill_extractor import SkillExtractor
from src.experience_extractor import ExperienceExtractor
from src.advance_analysis import HumanExpertEvaluator


class CandidateSuitabilityPredictor:
    """Singleton inference class loading cached model weights."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            instance = super(CandidateSuitabilityPredictor, cls).__new__(cls)
            try:
                instance._initialize()
                cls._instance = instance
            except Exception as e:
                cls._instance = None
                raise e
        return cls._instance

    def _initialize(self):
        print("Loading CandidateSuitabilityPredictor models...")
        self.skill_extractor = SkillExtractor()
        self.exp_extractor = ExperienceExtractor()
        self.expert_evaluator = HumanExpertEvaluator()
        if HAS_SBERT:
            try:
                self.sbert = SentenceTransformer(SBERT_MODEL_NAME)
            except Exception as e:
                print(f"Notice: SBERT model could not be loaded ({e}). Operating in lightweight serverless mode.")
                self.sbert = None
        else:
            print("Notice: sentence-transformers not installed. Operating in lightweight serverless mode.")
            self.sbert = None

        from src.config import MODELS_DIR, BASELINE_MODEL_PATH, HYBRID_MODEL_PATH
        possible_base = [
            MODELS_DIR / "baseline_tfidf.joblib",
            Path(__file__).resolve().parent.parent / "api" / "models" / "baseline_tfidf.joblib",
            Path(__file__).resolve().parent.parent / "models" / "baseline_tfidf.joblib",
            Path.cwd() / "api" / "models" / "baseline_tfidf.joblib",
            Path.cwd() / "models" / "baseline_tfidf.joblib",
            Path("/var/task/api/models/baseline_tfidf.joblib"),
            Path("/var/task/models/baseline_tfidf.joblib"),
            BASELINE_MODEL_PATH
        ]
        possible_hybrid = [
            MODELS_DIR / "hybrid_ensemble.joblib",
            Path(__file__).resolve().parent.parent / "api" / "models" / "hybrid_ensemble.joblib",
            Path(__file__).resolve().parent.parent / "models" / "hybrid_ensemble.joblib",
            Path.cwd() / "api" / "models" / "hybrid_ensemble.joblib",
            Path.cwd() / "models" / "hybrid_ensemble.joblib",
            Path("/var/task/api/models/hybrid_ensemble.joblib"),
            Path("/var/task/models/hybrid_ensemble.joblib"),
            HYBRID_MODEL_PATH
        ]

        actual_base = next((p for p in possible_base if p.exists()), None)
        actual_hybrid = next((p for p in possible_hybrid if p.exists()), None)

        if not actual_base or not actual_hybrid:
            for root_candidate in [Path(__file__).resolve().parent.parent, Path.cwd(), Path("/var/task")]:
                if root_candidate.exists():
                    try:
                        for f in root_candidate.glob("**/*.joblib"):
                            if f.name == "baseline_tfidf.joblib" and not actual_base:
                                actual_base = f
                            elif f.name == "hybrid_ensemble.joblib" and not actual_hybrid:
                                actual_hybrid = f
                    except Exception:
                        pass

        # Alias sklearn._loss to _loss for unpickling cross-version compatibility
        import sys
        try:
            import sklearn._loss
            sys.modules['_loss'] = sklearn._loss
        except Exception:
            pass

        self.tfidf = None
        self.hybrid_clf = None

        if actual_base:
            try:
                self.tfidf = joblib.load(actual_base)
            except Exception as e:
                print(f"Notice: Failed to load TF-IDF model ({e}). Using lexical fallback.")

        if actual_hybrid:
            try:
                self.hybrid_clf = joblib.load(actual_hybrid)
                print("Predictor models loaded successfully from:", actual_hybrid)
            except Exception as e:
                print(f"Notice: Failed to load hybrid model ({e}). Operating in calibrated fallback mode.")

        if self.hybrid_clf is None:
            print("Operating with calibrated heuristic inference engine.")

    def predict(self, resume: str, job_description: str, include_expert_evaluation: bool = True) -> Dict[str, Any]:
        """
        Evaluate candidate-job suitability.
        Args:
            resume (str): Raw text of the resume or candidate profile.
            job_description (str): Raw text of the job description.
        Returns:
            dict: JSON-serializable output conforming to CampusPe specification.
        """
        if not isinstance(resume, str) or not resume.strip():
            raise ValueError("Resume text cannot be empty.")
        if not isinstance(job_description, str) or not job_description.strip():
            raise ValueError("Job description cannot be empty.")

        # 1. Preprocessing & Clean
        r_clean = clean_text(resume)
        j_clean = clean_text(job_description)
        r_effective = mask_negations(r_clean)

        # 2. Extract Skills (using negation-aware text to prevent counting stated non-experience)
        skill_res = self.skill_extractor.match_skills(r_effective, j_clean)
        
        # 3. Extract Experience & Qualifications
        exp_res = self.exp_extractor.assess_experience_and_qualifications(r_clean, j_clean)

        # 4. Dense Semantic & Lexical Similarity
        if self.tfidf is not None:
            r_vec = self.tfidf.transform([r_clean])
            j_vec = self.tfidf.transform([j_clean])
            tfidf_sim = float(r_vec.multiply(j_vec).sum())
        else:
            r_tok_temp = set(r_clean.lower().split())
            j_tok_temp = set(j_clean.lower().split())
            tfidf_sim = float(len(r_tok_temp & j_tok_temp) / (len(j_tok_temp) + 1e-5)) if j_tok_temp else 0.0

        if self.sbert is not None:
            r_emb = self.sbert.encode([r_effective], normalize_embeddings=True)[0]
            j_emb = self.sbert.encode([j_clean], normalize_embeddings=True)[0]
            semantic_sim = float(np.dot(r_emb, j_emb))
        else:
            # In lightweight serverless mode, leverage canonical taxonomy coverage
            # to bridge the semantic gap for abbreviations and acronyms
            semantic_sim = float(max(tfidf_sim, skill_res['skill_coverage'] * 0.92))

        # 6. Feature Vector Generation
        r_words = r_clean.split()
        j_words = j_clean.split()
        r_word_cnt = len(r_words)
        j_word_cnt = len(j_words)
        len_ratio = r_word_cnt / (j_word_cnt + 1e-5)

        r_tok = set(w.lower() for w in r_words)
        j_tok = set(w.lower() for w in j_words)
        tok_jaccard = len(r_tok & j_tok) / len(r_tok | j_tok) if (r_tok and j_tok) else 0.0

        cand_s = set(skill_res['candidate_skills'])
        req_s = set(skill_res['required_skills'])
        skill_jaccard = len(cand_s & req_s) / len(cand_s | req_s) if (cand_s and req_s) else 0.0

        deg_match = 1.0 if exp_res['qualification_satisfied'] else 0.0

        feature_row = np.array([
            semantic_sim,
            tfidf_sim,
            skill_res['skill_coverage'],
            skill_jaccard,
            skill_res['matched_count'],
            len(skill_res['missing_mandatory_skills']),
            exp_res['candidate_experience_years'],
            exp_res['required_experience_years'],
            exp_res['experience_gap_years'],
            1.0 if exp_res['experience_satisfied'] else 0.0,
            deg_match,
            r_word_cnt,
            j_word_cnt,
            len_ratio,
            tok_jaccard
        ], dtype=np.float32).reshape(1, -1)

        # 7. Model Inference & Probabilities
        if self.hybrid_clf is not None:
            class_probas = self.hybrid_clf.predict_proba(feature_row)[0]
        else:
            exp_term = 1.0 if exp_res['experience_satisfied'] else max(0.0, 1.0 - abs(exp_res['experience_gap_years']) * 0.25)
            qual_term = 1.0 if exp_res['qualification_satisfied'] else 0.5
            mand_penalty = 0.5 ** len(skill_res['missing_mandatory_skills'])
            raw_suit = (0.40 * semantic_sim + 0.35 * skill_res['skill_coverage'] + 0.15 * exp_term + 0.10 * qual_term) * mand_penalty
            if raw_suit >= 0.70 and len(skill_res['missing_mandatory_skills']) == 0:
                p_suitable = min(0.96, float(raw_suit))
                p_partial = (1.0 - p_suitable) * 0.7
                p_unsuitable = 1.0 - p_suitable - p_partial
            elif raw_suit >= 0.40:
                p_partial = min(0.85, 0.50 + float(raw_suit) * 0.3)
                p_suitable = (1.0 - p_partial) * 0.4
                p_unsuitable = 1.0 - p_partial - p_suitable
            else:
                p_unsuitable = min(0.98, float(1.0 - raw_suit))
                p_partial = (1.0 - p_unsuitable) * 0.6
                p_suitable = 1.0 - p_unsuitable - p_partial
            class_probas = np.array([p_unsuitable, p_partial, p_suitable])

        pred_class_id = int(np.argmax(class_probas))
        suitability = ID_TO_LABEL[pred_class_id]
        confidence = float(np.max(class_probas))

        # 8. Continuous Matching Score (0 - 100)
        p_unsuitable, p_partial, p_suitable = class_probas[0], class_probas[1], class_probas[2]
        
        # Base probabilistic score
        prob_score = (p_suitable * 100.0) + (p_partial * 55.0)

        # Contextual semantic boost
        semantic_boost = max(0.0, (semantic_sim - 0.40) * 20.0)

        # Mandatory missing penalty
        missing_mandatory_count = len(skill_res['missing_mandatory_skills'])
        mandatory_penalty = min(30.0, missing_mandatory_count * 10.0)

        # Experience gap adjustment
        exp_gap = exp_res['experience_gap_years']
        exp_adj = 0.0
        if exp_gap < 0:
            exp_adj = max(-20.0, exp_gap * 3.0)

        # Alignment bonus for high-match candidates:
        # Allows flawless profiles with 100% skill coverage and experience surplus to reach 100.0
        alignment_bonus = 0.0
        if pred_class_id == 2 and skill_res['skill_coverage'] >= 0.85 and missing_mandatory_count == 0 and exp_res['experience_satisfied']:
            alignment_bonus += (skill_res['skill_coverage'] - 0.80) * 100.0
            if exp_gap >= 0:
                alignment_bonus += min(15.0, exp_gap * 5.0)

        matching_score = float(np.clip(prob_score + semantic_boost + alignment_bonus - mandatory_penalty + exp_adj, 0.0, 100.0))

        # Enforce deterministic recruitment gatekeepers and score-to-suitability alignment
        matched_count = skill_res['matched_count']
        req_count = len(skill_res['required_skills'])

        # Gatekeeper 1: Zero skills matched or ML model predicted Unsuitable with zero matches -> Hard Unsuitable
        if (req_count > 0 and matched_count == 0) or (pred_class_id == 0 and matched_count == 0):
            matching_score = min(matching_score, 32.0)
            suitability = 'Unsuitable'
        # Gatekeeper 2: Missing mandatory requirements -> Candidate can NEVER be fully Suitable
        elif missing_mandatory_count > 0:
            if matching_score < 40.0:
                suitability = 'Unsuitable'
            else:
                suitability = 'Partially Suitable'
        # Alignment with ML Model when no mandatory skills are missing and high overall suitability
        elif pred_class_id == 2 and matching_score >= 60.0:
            suitability = 'Suitable'
        # Standard score band mapping
        elif matching_score >= 65.0:
            suitability = 'Suitable'
        elif matching_score >= 40.0:
            suitability = 'Partially Suitable'
        else:
            suitability = 'Unsuitable'

        # 9. Formulate Explanation and Information Distinction
        explanation = self._build_explanation(
            suitability=suitability,
            matching_score=matching_score,
            semantic_sim=semantic_sim,
            matched_skills=skill_res['matched_skills'],
            missing_mandatory=skill_res['missing_mandatory_skills'],
            exp_res=exp_res
        )

        distinction = {
            "missing_information": (
                "Skills or certifications not mentioned in the resume. "
                "These are treated as unconfirmed rather than hard rejections unless marked mandatory."
            ),
            "confirmed_mismatches": (
                f"Definite gaps: {len(skill_res['missing_mandatory_skills'])} mandatory skill(s) absent, "
                f"and an experience gap of {abs(exp_gap):.1f} years." if exp_gap < 0 else
                f"{len(skill_res['missing_mandatory_skills'])} mandatory skill(s) absent." if skill_res['missing_mandatory_skills'] else
                "No confirmed hard mismatches identified."
            )
        }

        # JSON-serializable dictionary output
        response_dict = {
            "matching_score": round(matching_score, 1),
            "suitability": suitability,
            "confidence": round(confidence, 3),
            "class_probabilities": {
                "Unsuitable": round(float(p_unsuitable), 3),
                "Partially Suitable": round(float(p_partial), 3),
                "Suitable": round(float(p_suitable), 3)
            },
            "matched_skills": skill_res['matched_skills'],
            "missing_mandatory_requirements": skill_res['missing_mandatory_skills'],
            "missing_optional_skills": skill_res['missing_optional_skills'],
            "experience_assessment": {
                "candidate_experience_years": exp_res['candidate_experience_years'],
                "required_experience_years": exp_res['required_experience_years'],
                "experience_gap_years": exp_res['experience_gap_years'],
                "experience_satisfied": exp_res['experience_satisfied'],
                "summary": exp_res['experience_summary']
            },
            "qualification_assessment": {
                "candidate_qualification": exp_res['candidate_qualification'],
                "required_qualification": exp_res['required_qualification'],
                "qualification_satisfied": exp_res['qualification_satisfied'],
                "summary": exp_res['qualification_summary']
            },
            "prediction_explanation": explanation,
            "distinction_summary": distinction,
            "score_meaning": (
                "Scores between 75-100 indicate high suitability  "
                "40-74 indicates partial suitability  "
                "0-39 indicates significant mismatch in core mandatory competencies"
            )
        }

        # 10. Human Expert Evaluation (Human-in-the-Loop)
        if include_expert_evaluation:
            response_dict["human_expert_evaluation"] = self.expert_evaluator.evaluate(
                resume_text=resume,
                jd_text=job_description,
                ml_result=response_dict
            )

        return response_dict

    def _build_explanation(self, suitability: str, matching_score: float, semantic_sim: float,
                           matched_skills: list, missing_mandatory: list, exp_res: dict) -> str:
        parts = [
            f"The candidate is evaluated as '{suitability}' with an overall matching score of {matching_score:.1f}/100.",
            f"Contextual semantic alignment with the job description is {semantic_sim * 100:.1f}%."
        ]

        if matched_skills:
            parts.append(f"Demonstrated core competencies include: {', '.join(matched_skills[:5])}.")
        else:
            parts.append("Few or no direct skill matches were identified.")

        if missing_mandatory:
            parts.append(f"Key missing mandatory requirement(s): {', '.join(missing_mandatory)}.")

        if exp_res['experience_satisfied']:
            parts.append(f"Experience criteria is satisfied ({exp_res['candidate_experience_years']:.1f} yrs candidate vs {exp_res['required_experience_years']:.1f} yrs required).")
        else:
            parts.append(f"Identified experience deficit of {abs(exp_res['experience_gap_years']):.1f} year(s).")

        return " ".join(parts)


# Standalone callable Python function required by Section 3 of the Technical Assignment
_PREDICTOR = None

def predict(resume: str, job_description: str, include_expert_evaluation: bool = True) -> Dict[str, Any]:
    """
    Standard callable API conforming strictly to CampusPe Assignment Section 3:
    Input: resume and job_description (plain text).
    Output: JSON-serializable dictionary.
    """
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = CandidateSuitabilityPredictor()
    return _PREDICTOR.predict(resume, job_description, include_expert_evaluation=include_expert_evaluation)


def predict_pdf(pdf_source: Union[str, bytes], job_description: str, include_expert_evaluation: bool = True) -> Dict[str, Any]:
    """Helper for evaluating PDF resume uploads."""
    resume_text = extract_text_from_pdf(pdf_source)
    return predict(resume_text, job_description, include_expert_evaluation=include_expert_evaluation)
