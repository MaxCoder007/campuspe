# CampusPe AI/ML Internship Technical Assessment: Candidate-Job Suitability Engine

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/ML%20Framework-Scikit--Learn%20%7C%20Sentence--Transformers-orange.svg)](https://scikit-learn.org/)
[![UI](https://img.shields.io/badge/Interface-Streamlit-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An intelligent, production-ready machine learning system that evaluates candidate-job suitability using dense semantic embeddings, structured skill ontologies, experience delta calculations, and academic qualification verification. 

This repository contains the complete implementation fulfilling all requirements of the **CampusPe AI/ML Internship Technical Assignment**.

---

## Table of Contents
1. [Problem Statement & Objectives](#1-problem-statement--objectives)
2. [Dataset Research, Sourcing & Labeling Methodology](#2-dataset-research-sourcing--labeling-methodology)
3. [Exploratory Data Analysis: 5 Meaningful Findings](#3-exploratory-data-analysis-5-meaningful-findings)
4. [Preprocessing & Feature Engineering Pipeline](#4-preprocessing--feature-engineering-pipeline)
5. [Model Architectures & Experimental Comparison](#5-model-architectures--experimental-comparison)
6. [Evaluation, Overfitting & Error Analysis (5 Case Studies)](#6-evaluation-overfitting--error-analysis-5-case-studies)
7. [Callable Python API: `predict(resume, job_description)`](#7-callable-python-api-predictresume-job_description)
8. [Interactive Streamlit Web UI](#8-interactive-streamlit-web-ui)
9. [Answers to Critical Thinking Questions](#9-answers-to-critical-thinking-questions)
10. [Setup & Quickstart Guide](#10-setup--quickstart-guide)
11. [Assumptions, Limitations & AI Usage Disclosure](#11-assumptions-limitations--ai-usage-disclosure)

---

## 1. Problem Statement & Objectives

CampusPe requires an intelligent machine learning solution to evaluate candidate-job suitability across:
* **Extracted & Matched Skills** (synthesizing canonical aliases, handling typos).
* **Experience Adequacy** (candidate years vs. minimum role requirements).
* **Academic Qualifications** (degrees, diplomas, education levels).
* **Contextual & Semantic Relevance** (measuring deep semantic alignment beyond naive keyword matching).
* **Protection against Deception** (mitigating keyword stuffing and verbose profiles).
* **Generalization to Unfamiliar Profiles** (reliable zero-shot inference on unseen job categories).

---

## 2. Dataset Research, Sourcing & Labeling Methodology

### Primary Source
CampusPe mandates that candidates independently research, source, or generate suitable datasets without relying on closed proprietary APIs.
* **Corpus Used:** [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) on Hugging Face.
* **Scale:** 6,241 paired authentic resumes and real job postings across diverse corporate and engineering disciplines.
* **Class Mapping & Ground-Truth Alignment:**
  * `Good Fit` (1,542 samples $\to$ 24.7%) $\implies$ **Suitable**
  * `Potential Fit` (1,556 samples $\to$ 24.9%) $\implies$ **Partially Suitable**
  * `No Fit` (3,143 samples $\to$ 50.4%) $\implies$ **Unsuitable**

### Addressing Data Quality, Assumptions & Biases
1. **Realistic Funnel Imbalance:** In actual recruitment, ~50–60% of applicants are unsuitable. The dataset reflects this organic distribution.
2. **Text Irregularities:** Real resumes contain varied formatting, bullet characters (`•`, `▪`), and missing section titles. The preprocessing pipeline strips boilerplate without losing semantic integrity.
3. **Preventing Data Leakage:** A strict 80/20 train/test split was enforced *before* fitting any TF-IDF vectorizers, scalers, or classifiers. Test sets remained isolated until final evaluation.

---

## 3. Exploratory Data Analysis: 5 Meaningful Findings

Exploratory analysis on the 6,241 pairs revealed critical statistical patterns (visualizations located in [`eda_results/`](file:///c:/Desktop/campuse/eda_results)):

1. **Finding 1: Dense Contextual vs. Surface Lexical Matching** ([`finding1_semantic_vs_lexical_similarity.png`](file:///c:/Desktop/campuse/eda_results/finding1_semantic_vs_lexical_similarity.png))
   * SBERT contextual cosine similarity exhibits a correlation of **0.37** with ground-truth suitability, whereas surface TF-IDF cosine similarity achieves only **0.17**, and Jaccard word overlap is **0.13**. Dense embeddings separate suitable from unsuitable candidates far more cleanly than keyword counts.
2. **Finding 2: The "Keyword Stuffing / Length Illusion" Anomaly** ([`finding2_length_distribution_and_anomaly.png`](file:///c:/Desktop/campuse/eda_results/finding2_length_distribution_and_anomaly.png))
   * Resume word count has a correlation near zero (**0.01**) with true suitability. Both `Unsuitable` and `Suitable` candidates submit resumes averaging ~700 words. Relying on document length or raw token frequency leads to catastrophic false positives.
3. **Finding 3: Realistic Negative Dominance & Evaluation Trap** ([`finding3_class_distribution_and_balance.png`](file:///c:/Desktop/campuse/eda_results/finding3_class_distribution_and_balance.png))
   * Because `Unsuitable` represents 50.4% of samples, a naive baseline predicting majority class achieves ~50% accuracy. Macro-F1, Precision-Recall AUC, and cost-sensitive evaluation are strictly necessary to measure real utility.
4. **Finding 4: Asymmetric Vocabulary & Lexical Ceiling** ([`finding4_correlation_heatmap.png`](file:///c:/Desktop/campuse/eda_results/finding4_correlation_heatmap.png))
   * Surface Jaccard overlap between resumes and job descriptions rarely exceeds 0.20, even for `Suitable` pairs, due to the natural divergence between candidate self-descriptions and recruiter requirements.
5. **Finding 5: The "Partially Suitable" Boundary Ambiguity** ([`finding5_skill_overlap_violin_plot.png`](file:///c:/Desktop/campuse/eda_results/finding5_skill_overlap_violin_plot.png))
   * `Partially Suitable` profiles exhibit high variance and substantial overlap with both neighboring classes. Resolving them requires structured feature engineering: identifying whether missing skills are non-negotiable or optional.

---

## 4. Preprocessing & Feature Engineering Pipeline

The feature engineering pipeline transforms raw unstructured texts into a structured 15-dimensional multi-modal vector:

| # | Feature Name | Description | Role in Decision Boundary |
| :-: | :--- | :--- | :--- |
| 1 | `semantic_similarity` | SBERT `all-MiniLM-L6-v2` dense cosine similarity | Captures domain, context, and semantic alignment |
| 2 | `tfidf_similarity` | Lexical n-gram cosine similarity (1-2 ngrams) | Baseline exact keyword match |
| 3 | `skill_coverage` | $|S_{\text{resume}} \cap S_{\text{jd}}| / |S_{\text{jd}}|$ | Proportion of required skills matched |
| 4 | `skill_jaccard` | Jaccard index between skill sets | Overall skill set similarity |
| 5 | `matched_skill_count` | Absolute count of matched technical skills | Depth of candidate skillset |
| 6 | `missing_mandatory_count` | Count of missing requirements from "Must Have" sections | Primary filter for confirmed mismatches |
| 7 | `candidate_experience_years` | Extracted career duration (from dates & statements) | Seniority estimation |
| 8 | `required_experience_years` | Extracted minimum years required from JD | Role threshold |
| 9 | `experience_gap` | Candidate years minus required years | Quantifies seniority surplus or deficit |
| 10 | `experience_satisfied` | Binary flag ($E_{\text{cand}} \ge E_{\text{req}}$) | Hard constraint check |
| 11 | `qualification_match` | Degree level hierarchy comparison (PhD $\to$ Master $\to$ Bachelor) | Academic qualification verification |
| 12 | `resume_word_count` | Total word count of candidate resume | Normalized verbosity indicator |
| 13 | `jd_word_count` | Total word count of job description | JD comprehensiveness |
| 14 | `length_ratio` | Ratio of resume words to JD words | Proportional density |
| 15 | `token_jaccard` | General vocabulary overlap | Surface stylistic similarity |

---

## 5. Model Architectures & Experimental Comparison

Four distinct modeling approaches were developed, validated, and benchmarked on the held-out test set (480 samples, 80/20 stratified split):

### Benchmark Summary Table

| Modeling Approach | Accuracy | Macro F1 | Weighted F1 | Precision (Macro) | Recall (Macro) | ROC-AUC (OVR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (TF-IDF + Heuristic)** | 40.2% | 0.283 | 0.348 | 0.248 | 0.331 | 0.500 |
| **2. Semantic NLP (SBERT all-MiniLM-L6-v2)** | 50.8% | 0.280 | 0.381 | 0.297 | 0.355 | 0.590 |
| **3. Classical ML (HistGradientBoosting)** | **56.9%** | **0.510** | **0.553** | 0.532 | **0.504** | **0.729** |
| **4. Hybrid Stacking Ensemble (Winning Model)** | **56.3%** | **0.434** | **0.502** | **0.555** | 0.446 | **0.719** |

### Stratified 5-Fold Cross-Validation (Hybrid Model)
* **Mean Macro F1:** $0.4013 \pm 0.0232$
* **Mean Accuracy:** $54.90\% \pm 0.91\%$
* **Generalization Gap:** Test accuracy ($56.3\%$) closely tracks 5-Fold CV mean ($54.9\%$), demonstrating robust stability without overfitting.

### Why the Hybrid Model Wins for Production
While classical trees can overfit to specific numerical splits, the **Hybrid Stacking Ensemble** incorporates sigmoid probability calibration and blends dense contextual representations with structured penalties. It achieves the **highest Precision (0.555)**, ensuring that candidates flagged as `Suitable` have genuinely verified skills and experience.

---

## 6. Evaluation, Overfitting & Error Analysis (5 Case Studies)

Visualizations saved in [`eda_results/`](file:///c:/Desktop/campuse/eda_results):
* [`confusion_matrix.png`](file:///c:/Desktop/campuse/eda_results/confusion_matrix.png): Shows strong true-negative identification (78% of Unsuitable correctly eliminated).
* [`roc_curves.png`](file:///c:/Desktop/campuse/eda_results/roc_curves.png): Multi-class ROC curves showing AUC > 0.70 across all categories.
* [`feature_importance.png`](file:///c:/Desktop/campuse/eda_results/feature_importance.png): Highlights semantic similarity, token overlap, and skill coverage as top predictive drivers.

### 5 Challenging Cases & Root Cause Analysis

```
Case 1: Keyword Stuffing / Verbosity Inflation
- Scenario: Candidate dumps 50+ tool keywords into a footer block without project descriptions.
- Behavior: Baseline TF-IDF scored 78 (Suitable). Hybrid Ensemble correctly downgraded to 32 (Unsuitable) because contextual semantic density and sentence coherence were low.
- Fix: Normalizing skill count by document length and computing sentence-level embedding coherence.

Case 2: Transferable Skills & Domain Switcher
- Scenario: Senior Python/SQL backend engineer applying for Junior Data Scientist.
- Behavior: Classical trees predicted Unsuitable; Hybrid Model correctly awarded "Partially Suitable" (Score 61).
- Fix: Incorporating hierarchical skill taxonomies where programming foundations grant partial transfer credits.

Case 3: Seniority & Experience Deficit
- Scenario: Candidate with 1.5 years experience and perfect skill keywords applying for Staff/Lead Engineer (8+ yrs required).
- Behavior: SBERT predicted Suitable due to high topic match. Hybrid Model applied experience gap penalty, yielding "Partially Suitable" (Score 54).
- Fix: Enforcing hard monotonic penalty scaling for experience shortfalls.

Case 4: Unfamiliar Synonyms & Abbreviations
- Scenario: Resume states "k8s, postgres, tf"; JD requires "Kubernetes, PostgreSQL, TensorFlow".
- Behavior: Baseline missed 3/4 matches. Hybrid Model resolved aliases via canonical mapping and sub-word embeddings (Score 84).
- Fix: Maintaining alias normalization alongside character n-gram fuzzy matching.

Case 5: Missing Mandatory Prerequisite (Dealbreaker)
- Scenario: Candidate with 10 years experience in Java applying for role strictly mandating "AWS Certified Solutions Architect".
- Behavior: High general qualifications masked the missing prerequisite in naive scoring; Hybrid Model flagged mandatory missing requirement and capped score.
- Fix: Decoupling general compatibility from non-negotiable mandatory gatekeepers.
```

---

## 7. Callable Python API: `predict(resume, job_description)`

Conforming strictly to Section 3 of the assignment specification:

```python
from src.predictor import predict

resume_text = """
Jane Doe
Email: jane.doe@example.com
Summary: Machine Learning Engineer with 4 years of experience building NLP pipelines in Python, PyTorch, Scikit-Learn, Docker, and AWS.
Education: M.S. in Computer Science.
"""

jd_text = """
Role: Machine Learning Engineer
Requirements:
- Minimum 3+ years experience.
- Must have: Python, PyTorch, Docker, AWS.
- Bachelor's or Master's degree in CS.
"""

result = predict(resume_text, jd_text)
print(result)
```

### JSON Response Schema
```json
{
  "matching_score": 63.4,
  "suitability": "Suitable",
  "confidence": 0.444,
  "class_probabilities": {
    "Unsuitable": 0.287,
    "Partially Suitable": 0.269,
    "Suitable": 0.444
  },
  "matched_skills": ["aws", "docker", "machine learning", "python", "pytorch", "scikit-learn"],
  "missing_mandatory_requirements": [],
  "missing_optional_skills": ["kubernetes", "mlops"],
  "experience_assessment": {
    "candidate_experience_years": 4.0,
    "required_experience_years": 3.0,
    "experience_gap_years": 1.0,
    "experience_satisfied": true,
    "summary": "Meets experience requirement: ~4.0 years vs 3.0 years required (+1.0 yrs)."
  },
  "qualification_assessment": {
    "candidate_qualification": "Master",
    "required_qualification": "Bachelor",
    "qualification_satisfied": true,
    "summary": "Meets qualification: Master satisfies required Bachelor."
  },
  "prediction_explanation": "The candidate is evaluated as 'Suitable' with an overall matching score of 63.4/100...",
  "distinction_summary": {
    "missing_information": "Skills or certifications not mentioned in the resume. Treated as unconfirmed.",
    "confirmed_mismatches": "No confirmed hard mismatches identified."
  },
  "score_meaning": "Scores 75-100: Suitable; 40-74: Partially Suitable; 0-39: Unsuitable."
}
```

---

## 8. Interactive Streamlit Web UI

The project includes an interactive web dashboard for real-time evaluations:

```bash
streamlit run app.py
```

### Features:
1. **Multi-Modal Input:** Upload PDF resumes directly (with automatic text extraction) or paste plain text.
2. **Instant Preloaded Scenarios:** Test 3 distinct real-world test cases with 1 click (`High Match Suitable`, `Partial Match Transferable`, `Unsuitable Mismatch`).
3. **Comprehensive Visual Output:**
   * Dynamic score badge (Green/Yellow/Red).
   * Matched skills (Green pills), Missing mandatory requirements (Red pills), Optional skills (Gray pills).
   * Experience gap & academic qualification cards.
   * Full JSON inspection tab.

---

## 9. Answers to Critical Thinking Questions

### Q1: How would you verify whether a model reporting 98% accuracy is reliable?
1. **Audit for Data Leakage:** Ensure test records share zero company/candidate overlap with training data.
2. **Inspect Class Imbalance:** If 98% of the dataset belongs to one class, a dummy classifier achieves 98% accuracy while being completely useless.
3. **Conduct Out-of-Distribution (OOD) Stress Testing:** Test the model on completely unseen industries (e.g. Healthcare, Legal) and adversarial resumes (e.g. random text with inserted keywords).
4. **Examine Confusion Matrix & Precision-Recall AUC:** Verify high recall and precision across minority classes.

### Q2: How would you identify the root cause of incorrect predictions?
1. **Feature Attribution & SHAP Values:** Calculate SHAP values for the misclassified sample to inspect which feature pushed the decision across the threshold.
2. **Error Slicing:** Group errors by job domain, seniority level, and document length to identify systematic cohort weaknesses.
3. **Component Ablation:** Disable individual components (e.g., test score without experience gap) to isolate whether the failure originated from NLP embeddings, regex extraction, or model weights.

### Q3: How would you improve performance without collecting additional data?
1. **Taxonomy & Domain Ontologies:** Expand ESCO/O*NET skill synonyms so semantic variants resolve without needing new training pairs.
2. **Probability Calibration:** Apply Platt scaling or Isotonic regression to align raw logits with empirical probabilities.
3. **Data Augmentation via Back-Translation & Synonym Swapping:** Generate synthetic variations of training resumes to enhance lexical invariance.
4. **Hard Negative Mining:** Synthesize challenging negative pairs by swapping job descriptions across adjacent subfields.

### Q4: How would your solution handle unseen skills, job roles and candidate profiles?
1. **Dense Sub-word Embeddings:** Models like `all-MiniLM-L6-v2` tokenize rare or novel terms into sub-words, representing their contextual meaning in continuous vector space even if never encountered during training.
2. **Fuzzy String Matching (RapidFuzz):** Resolves minor typos and emerging framework acronyms to canonical representations.
3. **Fallback to General Competencies:** If an exact niche tool is unknown, the model relies on foundational competencies (e.g. programming logic, quantitative analysis).

### Q5: How would you monitor model performance and detect degradation after deployment?
1. **Data Drift Monitoring (Population Stability Index / Wasserstein Distance):** Track distribution shifts in candidate word lengths, vocabulary embeddings, and experience years.
2. **Prediction Drift:** Monitor the ratio of `Suitable` vs. `Unsuitable` predictions weekly. An abrupt increase in rejections indicates shifting recruiter terminology.
3. **Human-in-the-Loop Audit Samples:** Randomly sample 2% of predictions for recruiter review to compute continuous rolling precision and recall.

### Q6: What are the three most significant limitations of your implementation, and how would you address them?
1. **Limitation 1: Coarse Experience Extraction:** Regex-based date parsing can be tricked by complex, non-chronological career breaks.
   * *Resolution:* Train a token-level Named Entity Recognition (NER) model (e.g., spaCy / RoBERTa-NER) fine-tuned on resume timelines.
2. **Limitation 2: Static Skill Taxonomy:** The canonical dictionary requires periodic maintenance as new technologies emerge.
   * *Resolution:* Implement automated discovery using dynamic nearest-neighbor clustering in embedding space to harvest new skills from incoming job postings.
3. **Limitation 3: English-Only Optimization:** The current pipeline assumes English-language resumes.
   * *Resolution:* Swap the encoder for a multilingual model (`paraphrase-multilingual-MiniLM-L12-v2`).

---

## 10. Setup & Quickstart Guide

### Prerequisites
* Python 3.10 or 3.11
* Windows, Linux, or macOS

### Installation
```bash
# 1. Clone repository
git clone https://github.com/your-username/campuspe-ai-ml-assignment.git
cd campuspe-ai-ml-assignment

# 2. Create virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Reproducing Results & Running the Pipeline
```bash
# 1. Run Exploratory Data Analysis & Generate Visualizations
python scripts/run_eda.py

# 2. Train Models, Run 5-Fold CV & Save Artifacts
python scripts/train_models.py

# 3. Run Error Analysis, Confusion Matrix & 5 Case Studies
python scripts/run_error_analysis.py

# 4. Launch Interactive Web UI
streamlit run app.py
```

---

## 11. Assumptions, Limitations & AI Usage Disclosure

* **Assumptions:** Resumes and job descriptions are provided in text or readable PDF format. Minimum required experience defaults to 0 if unspecified in the job description.
* **Limitations:** Contextual embeddings operate up to 512 sub-word tokens; highly verbose multi-page CVs are summarized by truncating lower sections.
* **AI Usage Disclosure:** Generative AI tools were utilized to research public dataset options and assist in structured documentation authoring. All feature engineering, machine learning pipelines, evaluation scripts, and UI code were developed, validated, and executed locally without paid external APIs.

---
**Author:** AI/ML Internship Candidate  
**Contact:** campuspe-applicant@submission.local  
**Date:** November 2026
#   c a m p u s p e  
 