"""
Feature Engineering Pipeline for Candidate-Job Suitability Assessment.
Transforms raw Resume and Job Description pairs into rich multi-modal feature vectors.
Fulfills Section 2.C and prevents data leakage by strict transformer/scaler isolation.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer

from src.preprocessor import clean_text
from src.skill_extractor import SkillExtractor
from src.experience_extractor import ExperienceExtractor
from src.config import SBERT_MODEL_NAME


class FeatureEngineer:
    """Extracts lexical, semantic, structured, and contextual features."""

    FEATURE_NAMES = [
        'semantic_similarity',
        'tfidf_similarity',
        'skill_coverage',
        'skill_jaccard',
        'matched_skill_count',
        'missing_mandatory_count',
        'candidate_experience_years',
        'required_experience_years',
        'experience_gap',
        'experience_satisfied',
        'qualification_match',
        'resume_word_count',
        'jd_word_count',
        'length_ratio',
        'token_jaccard'
    ]

    def __init__(self, sbert_model: SentenceTransformer = None, tfidf_vectorizer: TfidfVectorizer = None):
        self.skill_extractor = SkillExtractor()
        self.exp_extractor = ExperienceExtractor()
        self.sbert = sbert_model if sbert_model is not None else SentenceTransformer(SBERT_MODEL_NAME)
        self.tfidf = tfidf_vectorizer

    def fit_tfidf(self, corpus: List[str]):
        """Fit TF-IDF on training corpus strictly (preventing data leakage)."""
        self.tfidf = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))
        self.tfidf.fit(corpus)
        return self

    def extract_single_pair_features(self, resume_text: str, jd_text: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Extract feature vector for one resume-job pair, plus extraction metadata.
        Returns:
            - feature_vector: 1D numpy array corresponding to FEATURE_NAMES
            - meta: dictionary of matched skills, missing skills, and experience breakdown
        """
        r_clean = clean_text(resume_text)
        j_clean = clean_text(jd_text)

        # 1. Structured Skills Analysis
        skill_meta = self.skill_extractor.match_skills(r_clean, j_clean)
        
        # 2. Structured Experience & Qualifications Analysis
        exp_meta = self.exp_extractor.assess_experience_and_qualifications(r_clean, j_clean)

        # 3. Dense Semantic Similarity
        r_emb = self.sbert.encode([r_clean], normalize_embeddings=True)[0]
        j_emb = self.sbert.encode([j_clean], normalize_embeddings=True)[0]
        semantic_sim = float(np.dot(r_emb, j_emb))

        # 4. Lexical TF-IDF Similarity
        tfidf_sim = 0.0
        if self.tfidf is not None:
            r_vec = self.tfidf.transform([r_clean])
            j_vec = self.tfidf.transform([j_clean])
            tfidf_sim = float(r_vec.multiply(j_vec).sum())

        # 5. Length and lexical overlap
        r_words = r_clean.split()
        j_words = j_clean.split()
        r_word_cnt = len(r_words)
        j_word_cnt = len(j_words)
        len_ratio = r_word_cnt / (j_word_cnt + 1e-5)

        r_tok_set = set(w.lower() for w in r_words)
        j_tok_set = set(w.lower() for w in j_words)
        tok_jaccard = (len(r_tok_set & j_tok_set) / len(r_tok_set | j_tok_set)) if (r_tok_set and j_tok_set) else 0.0

        cand_s = set(skill_meta['candidate_skills'])
        req_s = set(skill_meta['required_skills'])
        skill_jaccard = (len(cand_s & req_s) / len(cand_s | req_s)) if (cand_s and req_s) else 0.0

        deg_match = 1.0 if exp_meta['qualification_satisfied'] else 0.0

        feature_vector = np.array([
            semantic_sim,
            tfidf_sim,
            skill_meta['skill_coverage'],
            skill_jaccard,
            skill_meta['matched_count'],
            len(skill_meta['missing_mandatory_skills']),
            exp_meta['candidate_experience_years'],
            exp_meta['required_experience_years'],
            exp_meta['experience_gap_years'],
            1.0 if exp_meta['experience_satisfied'] else 0.0,
            deg_match,
            r_word_cnt,
            j_word_cnt,
            len_ratio,
            tok_jaccard
        ], dtype=np.float32)

        meta = {
            "skills": skill_meta,
            "experience": exp_meta,
            "semantic_similarity": round(semantic_sim, 4),
            "tfidf_similarity": round(tfidf_sim, 4)
        }

        return feature_vector, meta
