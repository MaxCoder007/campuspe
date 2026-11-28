import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
from src.predictor import predict

def run():
    with open('testcase.json', 'r', encoding='utf-8') as f:
        cases = json.load(f)

    label_mapping = {
        'Good Fit': 'Suitable',
        'Moderate Fit': 'Partially Suitable',
        'Potential Fit': 'Partially Suitable',
        'No Fit': 'Unsuitable'
    }

    correct = 0
    print("=" * 75)
    print(f"{'#':<3} | {'Expected':<18} | {'Predicted':<18} | {'Score':<6} | {'Result'}")
    print("-" * 75)
    for i, c in enumerate(cases):
        res = predict(c['resume_text'], c['job_description_text'])
        expected = label_mapping.get(c['label'], c['label'])
        actual = res['suitability']
        matched = (expected == actual)
        if matched:
            correct += 1
        status = "PASS [OK]" if matched else "FAIL [X]"
        print(f"{i+1:<3} | {expected:<18} | {actual:<18} | {res['matching_score']:<6.1f} | {status}")

    print("=" * 75)
    print(f"Total Accuracy: {correct}/{len(cases)} ({correct/len(cases)*100:.1f}%)")

if __name__ == '__main__':
    run()
