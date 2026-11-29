import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import numpy as np
from src.predictor import CandidateSuitabilityPredictor
from src.feature_engineering import FeatureEngineer

def main():
    p = CandidateSuitabilityPredictor()
    fe = FeatureEngineer(sbert_model=p.sbert, tfidf_vectorizer=p.tfidf)
    
    with open('testcase.json', 'r', encoding='utf-8') as f:
        cases = json.load(f)

    for idx in [12, 13, 14]:
        c = cases[idx]
        print(f"\n{'='*30} CASE {idx+1} {'='*30}")
        print("Expected:", c['label'])
        vec, meta = fe.extract_single_pair_features(c['resume_text'], c['job_description_text'])
        probas = p.hybrid_clf.predict_proba(vec.reshape(1, -1))[0]
        res = p.predict(c['resume_text'], c['job_description_text'])
        
        print("Feature Vector:")
        for name, val in zip(FeatureEngineer.FEATURE_NAMES, vec):
            print(f"  {name:<28}: {val}")
        print(f"Hybrid Model Probas [Unsuitable, Partial, Suitable]: {probas}")
        print(f"Predicted Class ID (argmax): {np.argmax(probas)} ({p.hybrid_clf.classes_[np.argmax(probas)]})")
        print(f"Predicted Suitability: {res['suitability']}")
        print(f"Final Matching Score: {res['matching_score']}")
        print(f"Matched Skills: {res['matched_skills']}")
        print(f"Missing Mandatory: {res['missing_mandatory_requirements']}")
        print(f"Exp Assessment: {res['experience_assessment']}")

if __name__ == '__main__':
    main()
