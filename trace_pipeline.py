"""
Interactive Sequential Pipeline Tracer for Candidate-Job Suitability Assessment.
Visualizes how raw Resume and Job Description inputs are processed step-by-step
through each stage of the ML pipeline up to the final JSON prediction.

Usage:
  python trace_pipeline.py                  # Interactive menu (select testcase or enter custom text)
  python trace_pipeline.py --case 10        # Run specific testcase from testcase.json
  python trace_pipeline.py --resume "..." --jd "..."
"""

import sys
import os
import json
import argparse
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from src.config import SBERT_MODEL_NAME, BASELINE_MODEL_PATH, HYBRID_MODEL_PATH, ID_TO_LABEL
from src.preprocessor import clean_text, mask_negations
from src.skill_extractor import SkillExtractor
from src.experience_extractor import ExperienceExtractor
from src.predictor import CandidateSuitabilityPredictor


def print_header(title: str, stage_num: int):
    print("\n" + "=" * 80)
    print(f"  STAGE {stage_num}: {title.upper()}")
    print("=" * 80)


def trace_pipeline(resume_text: str, jd_text: str, label_hint: str = None):
    print("\n" + "#" * 80)
    print("       CANDIDATE-JOB SUITABILITY: SEQUENTIAL PIPELINE EXECUTION TRACE")
    print("#" * 80)

    # -------------------------------------------------------------
    # STAGE 1: RAW INPUT INGESTION
    # -------------------------------------------------------------
    print_header("Raw Input Ingestion", 1)
    if label_hint:
        print(f"[*] Expected Label (Ground Truth) : {label_hint}")
    print(f"[*] Raw Resume Length             : {len(resume_text)} characters | {len(resume_text.split())} words")
    print(f"[*] Raw JD Length                 : {len(jd_text)} characters | {len(jd_text.split())} words")
    print("\n--- Raw Resume Snippet ---")
    print(resume_text.strip()[:200] + ("..." if len(resume_text) > 200 else ""))
    print("\n--- Raw Job Description Snippet ---")
    print(jd_text.strip()[:200] + ("..." if len(jd_text) > 200 else ""))

    # -------------------------------------------------------------
    # STAGE 2: PREPROCESSING & NEGATION MASKING
    # -------------------------------------------------------------
    print_header("Text Preprocessing & Negation Masking", 2)
    r_clean = clean_text(resume_text)
    j_clean = clean_text(jd_text)
    r_effective = mask_negations(r_clean)

    negation_detected = (r_clean != r_effective)
    print(f"[*] Text Normalization            : Lowercased, special characters handled, whitespace collapsed.")
    print(f"[*] Negation Detection Triggered  : {'YES (Negated skills masked out)' if negation_detected else 'NO (Standard text)'}")
    if negation_detected:
        print("\n[!] Original Cleaned Resume:")
        print(f"    \"{r_clean}\"")
        print("[!] Effective Negation-Masked Resume (Used for Skill Extraction & Embedding):")
        print(f"    \"{r_effective}\"")
    else:
        print(f"[*] Cleaned Resume Preview        : \"{r_clean[:120]}...\"")

    # -------------------------------------------------------------
    # STAGE 3: TAXONOMY & STRUCTURED SKILL EXTRACTION
    # -------------------------------------------------------------
    print_header("Skill Extraction & Knowledge Graph Matching", 3)
    extractor = SkillExtractor()
    skill_res = extractor.match_skills(r_effective, j_clean)

    print(f"[*] Skills Found in Resume        : {skill_res['candidate_skills']}")
    print(f"[*] Skills Required by Job        : {skill_res['required_skills']}")
    print("-" * 80)
    print(f"[+] Matched Skills (Intersection) : {skill_res['matched_skills']} (Count: {skill_res['matched_count']})")
    print(f"[-] Missing Mandatory Skills      : {skill_res['missing_mandatory_skills']} (Count: {len(skill_res['missing_mandatory_skills'])})")
    print(f"[-] Missing Optional Skills       : {skill_res['missing_optional_skills']}")
    print(f"[*] Skill Coverage Ratio          : {skill_res['skill_coverage'] * 100:.1f}%")

    # -------------------------------------------------------------
    # STAGE 4: EXPERIENCE & QUALIFICATION ASSESSMENT
    # -------------------------------------------------------------
    print_header("Experience & Qualification Assessment", 4)
    exp_extractor = ExperienceExtractor()
    exp_res = exp_extractor.assess_experience_and_qualifications(r_clean, j_clean)

    print(f"[*] Candidate Experience (Years)  : {exp_res['candidate_experience_years']:.1f} years")
    print(f"[*] Required Experience (Years)   : {exp_res['required_experience_years']:.1f} years")
    print(f"[*] Experience Gap (Delta)        : {exp_res['experience_gap_years']:+.1f} years")
    print(f"[*] Experience Satisfied?         : {'YES [PASSED]' if exp_res['experience_satisfied'] else 'NO [DEFICIT]'}")
    print(f"[*] Candidate Qualification Level : {exp_res['candidate_qualification']}")
    print(f"[*] Required Qualification Level  : {exp_res['required_qualification']}")
    print(f"[*] Qualification Satisfied?      : {'YES [PASSED]' if exp_res['qualification_satisfied'] else 'NO [UNSATISFIED]'}")

    # -------------------------------------------------------------
    # STAGE 5: DENSE SEMANTIC & LEXICAL EMBEDDINGS
    # -------------------------------------------------------------
    print_header("Dense Semantic & Lexical Vector Embeddings", 5)
    predictor = CandidateSuitabilityPredictor()
    
    # SBERT Dense Embedding
    r_emb = predictor.sbert.encode([r_effective], normalize_embeddings=True)[0]
    j_emb = predictor.sbert.encode([j_clean], normalize_embeddings=True)[0]
    semantic_sim = float(np.dot(r_emb, j_emb))

    # TF-IDF Lexical Similarity
    r_vec = predictor.tfidf.transform([r_clean])
    j_vec = predictor.tfidf.transform([j_clean])
    tfidf_sim = float(r_vec.multiply(j_vec).sum())

    # Lexical overlap
    r_words = r_clean.split()
    j_words = j_clean.split()
    r_tok = set(w.lower() for w in r_words)
    j_tok = set(w.lower() for w in j_words)
    tok_jaccard = len(r_tok & j_tok) / len(r_tok | j_tok) if (r_tok and j_tok) else 0.0
    len_ratio = len(r_words) / (len(j_words) + 1e-5)

    cand_s = set(skill_res['candidate_skills'])
    req_s = set(skill_res['required_skills'])
    skill_jaccard = len(cand_s & req_s) / len(cand_s | req_s) if (cand_s and req_s) else 0.0
    deg_match = 1.0 if exp_res['qualification_satisfied'] else 0.0

    print(f"[*] SBERT Dense Cosine Similarity : {semantic_sim:.4f} ({semantic_sim * 100:.1f}%) [Contextual Meaning]")
    print(f"[*] TF-IDF Lexical Dot Similarity : {tfidf_sim:.4f} ({tfidf_sim * 100:.1f}%) [Exact Vocabulary Overlap]")
    print(f"[*] Word-Level Jaccard Index      : {tok_jaccard:.4f}")
    print(f"[*] Length Ratio (Resume/JD)      : {len_ratio:.2f}")

    # -------------------------------------------------------------
    # STAGE 6: 15-DIMENSIONAL FEATURE VECTOR GENERATION
    # -------------------------------------------------------------
    print_header("15-Dimensional Multi-Modal Feature Vector Generation", 6)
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
        len(r_words),
        len(j_words),
        len_ratio,
        tok_jaccard
    ], dtype=np.float32).reshape(1, -1)

    feature_names = [
        "1. semantic_similarity", "2. tfidf_similarity", "3. skill_coverage",
        "4. skill_jaccard", "5. matched_skill_count", "6. missing_mandatory_count",
        "7. cand_experience_yrs", "8. req_experience_yrs", "9. experience_gap",
        "10. exp_satisfied_flag", "11. qualification_match", "12. resume_word_count",
        "13. jd_word_count", "14. length_ratio", "15. token_jaccard"
    ]

    print(f"{'#':<4} | {'Feature Name':<28} | {'Value':<12} | {'Description / Interpretation'}")
    print("-" * 80)
    for name, val in zip(feature_names, feature_row[0]):
        desc = ""
        if "semantic" in name: desc = "Deep bi-encoder contextual similarity"
        elif "tfidf" in name: desc = "5000-D n-gram sparse overlap"
        elif "coverage" in name: desc = "Ratio of required skills satisfied"
        elif "gap" in name: desc = "Surplus (+) or deficit (-) in years"
        elif "mandatory" in name: desc = "Count of unmet mandatory skills"
        print(f"{name.split('.')[0]:<4} | {name.split('.')[1].strip():<28} | {val:<12.4f} | {desc}")

    # -------------------------------------------------------------
    # STAGE 7: ML MODEL INFERENCE & POSTERIOR PROBABILITIES
    # -------------------------------------------------------------
    print_header("ML Stacking Ensemble & Platt Calibration", 7)
    class_probas = predictor.hybrid_clf.predict_proba(feature_row)[0]
    p_unsuitable, p_partial, p_suitable = class_probas[0], class_probas[1], class_probas[2]
    raw_class_id = int(np.argmax(class_probas))
    raw_label = ID_TO_LABEL[raw_class_id]
    confidence = float(np.max(class_probas))

    print(f"[*] Base Supervised Learner       : HistGradientBoostingClassifier (180 trees)")
    print(f"[*] Calibration Method            : CalibratedClassifierCV (Sigmoid / Platt Scaling, cv=3)")
    print("-" * 80)
    print(f"[*] Posterior P(Unsuitable)       : {p_unsuitable * 100:5.2f}%")
    print(f"[*] Posterior P(Partially Suitable: {p_partial * 100:5.2f}%")
    print(f"[*] Posterior P(Suitable)         : {p_suitable * 100:5.2f}%")
    print(f"[*] Raw Ensemble Classification   : {raw_label} (Confidence: {confidence * 100:.1f}%)")

    # -------------------------------------------------------------
    # STAGE 8: MULTI-FACTOR SCORE SYNTHESIS & PENALTIES
    # -------------------------------------------------------------
    print_header("Multi-Factor Score Synthesis & Adjustments", 8)
    prob_score = (p_suitable * 100.0) + (p_partial * 55.0)
    semantic_boost = max(0.0, (semantic_sim - 0.40) * 20.0)
    missing_mandatory_count = len(skill_res['missing_mandatory_skills'])
    mandatory_penalty = min(30.0, missing_mandatory_count * 10.0)
    exp_gap = exp_res['experience_gap_years']
    exp_adj = max(-20.0, exp_gap * 3.0) if exp_gap < 0 else 0.0

    raw_matching_score = prob_score + semantic_boost - mandatory_penalty + exp_adj
    clipped_score = float(np.clip(raw_matching_score, 0.0, 100.0))

    print(f"[*] 1. Base Probabilistic Score   : {prob_score:6.2f}  (P(Suitable)*100 + P(Partial)*55)")
    print(f"[*] 2. Semantic Contextual Boost  : +{semantic_boost:5.2f}  (from high conceptual alignment)")
    print(f"[*] 3. Mandatory Missing Penalty  : -{mandatory_penalty:5.2f}  ({missing_mandatory_count} missing core skills * 10)")
    print(f"[*] 4. Experience Gap Adjustment  : {exp_adj:+6.2f}  ({exp_gap:+.1f} years delta)")
    print("-" * 80)
    print(f"[*] Unconstrained Calculated Score: {raw_matching_score:6.2f} / 100")
    print(f"[*] Bounded Composite Score       : {clipped_score:6.2f} / 100")

    # -------------------------------------------------------------
    # STAGE 9: RECRUITMENT GATEKEEPERS & DECISION BOUNDARIES
    # -------------------------------------------------------------
    print_header("Deterministic Recruitment Gatekeepers", 9)
    matching_score = clipped_score
    suitability = raw_label
    gatekeeper_fired = []

    matched_count = skill_res['matched_count']
    req_count = len(skill_res['required_skills'])

    # Gatekeeper 1: Zero skills matched
    if req_count > 0 and matched_count == 0:
        matching_score = min(matching_score, 32.0)
        suitability = 'Unsuitable'
        gatekeeper_fired.append("GATEKEEPER 1: Zero matched skills when required -> Capped at 32.0, forced Unsuitable.")

    # Gatekeeper 2: Missing mandatory requirements
    elif missing_mandatory_count > 0:
        if matching_score < 40.0:
            suitability = 'Unsuitable'
            gatekeeper_fired.append("GATEKEEPER 2: Missing mandatory skills + Score < 40 -> Assigned Unsuitable.")
        else:
            suitability = 'Partially Suitable'
            gatekeeper_fired.append("GATEKEEPER 2: Missing mandatory skills -> Cannot be Suitable (Capped at Partially Suitable).")

    # Standard score bands
    elif matching_score >= 65.0:
        suitability = 'Suitable'
        gatekeeper_fired.append("STANDARD BAND: Score >= 65.0 -> Assigned Suitable.")
    elif matching_score >= 40.0:
        suitability = 'Partially Suitable'
        gatekeeper_fired.append("STANDARD BAND: Score 40.0 - 64.9 -> Assigned Partially Suitable.")
    else:
        suitability = 'Unsuitable'
        gatekeeper_fired.append("STANDARD BAND: Score < 40.0 -> Assigned Unsuitable.")

    if gatekeeper_fired:
        for g in gatekeeper_fired:
            print(f"[!] Rule Evaluated: {g}")
    print(f"[*] Final Adjusted Matching Score : {matching_score:.1f} / 100")
    print(f"[*] Final Suitability Decision    : {suitability.upper()}")

    # -------------------------------------------------------------
    # STAGE 10: FINAL OUTPUT (CAMPUSPE JSON SPECIFICATION)
    # -------------------------------------------------------------
    print_header("Final Structured Output (Assignment Section 3)", 10)
    final_result = predictor.predict(resume_text, jd_text)
    print(json.dumps(final_result, indent=2))

    print("\n" + "=" * 80)
    print("                      TRACE COMPLETED SUCCESSFULLY")
    print("=" * 80 + "\n")


def interactive_mode():
    print("=" * 80)
    print("   CampusPe Candidate Suitability Pipeline - Interactive Sequential Tracer")
    print("=" * 80)
    print("\nChoose an option:")
    print("  [1] Select a pre-loaded test case from 'testcase.json' (Cases 1 to 11)")
    print("  [2] Enter / paste your own custom Resume and Job Description")
    print("  [q] Quit")

    choice = input("\nEnter choice [1/2/q]: ").strip()
    if choice.lower() == 'q':
        return

    testcase_file = ROOT_DIR / "testcase.json"
    if choice == '1':
        if not testcase_file.exists():
            print(f"[X] Error: {testcase_file} not found.")
            return
        with open(testcase_file, 'r', encoding='utf-8') as f:
            cases = json.load(f)

        print("\nAvailable Pre-loaded Test Cases:")
        for idx, c in enumerate(cases):
            snippet = c['resume_text'][:65].replace("\n", " ")
            print(f"  [{idx + 1:2d}] Expected: {c['label']:<16s} | {snippet}...")

        case_idx_str = input(f"\nEnter test case number (1 - {len(cases)}): ").strip()
        try:
            case_idx = int(case_idx_str) - 1
            if 0 <= case_idx < len(cases):
                selected = cases[case_idx]
                trace_pipeline(selected['resume_text'], selected['job_description_text'], selected['label'])
            else:
                print(f"[X] Invalid index. Must be between 1 and {len(cases)}.")
        except ValueError:
            print("[X] Invalid number.")

    elif choice == '2':
        print("\nEnter Resume Text (paste text, then press Enter twice or type EOF on a new line):")
        resume_lines = []
        while True:
            try:
                line = input()
                if line.strip() == "EOF" or (not line and resume_lines and not resume_lines[-1]):
                    break
                resume_lines.append(line)
            except EOFError:
                break
        resume_text = "\n".join(resume_lines).strip()

        print("\nEnter Job Description Text (paste text, then press Enter twice or type EOF on a new line):")
        jd_lines = []
        while True:
            try:
                line = input()
                if line.strip() == "EOF" or (not line and jd_lines and not jd_lines[-1]):
                    break
                jd_lines.append(line)
            except EOFError:
                break
        jd_text = "\n".join(jd_lines).strip()

        if not resume_text or not jd_text:
            print("[X] Error: Both Resume and Job Description cannot be empty.")
            return

        trace_pipeline(resume_text, jd_text)


def main():
    parser = argparse.ArgumentParser(description="Sequential Pipeline Tracer for Candidate-Job Suitability")
    parser.add_argument("--case", type=int, help="Testcase index from testcase.json (1 to 11)")
    parser.add_argument("--resume", type=str, help="Raw resume text")
    parser.add_argument("--jd", type=str, help="Raw job description text")

    args = parser.parse_args()

    if args.case is not None:
        testcase_file = ROOT_DIR / "testcase.json"
        with open(testcase_file, 'r', encoding='utf-8') as f:
            cases = json.load(f)
        if 1 <= args.case <= len(cases):
            selected = cases[args.case - 1]
            trace_pipeline(selected['resume_text'], selected['job_description_text'], selected['label'])
        else:
            print(f"[X] Error: Case number must be between 1 and {len(cases)}")
    elif args.resume and args.jd:
        trace_pipeline(args.resume, args.jd)
    else:
        interactive_mode()


if __name__ == '__main__':
    main()
