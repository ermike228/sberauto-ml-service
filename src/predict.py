from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd

from src.features import add_features


def main() -> None:
    parser = argparse.ArgumentParser(description='Predict target action for one visit from JSON')
    parser.add_argument('--model', default='models/sberauto_model.pkl')
    parser.add_argument('--json', required=True, help='Path to input JSON file with one visit object')
    args = parser.parse_args()

    with open(args.json, 'r', encoding='utf-8') as f:
        record = json.load(f)

    bundle = joblib.load(args.model)
    X = add_features(pd.DataFrame([record]))
    proba = float(bundle['pipeline'].predict_proba(X)[:, 1][0])
    threshold = float(bundle.get('threshold', 0.5))
    result = {'prediction': int(proba >= threshold), 'probability': proba, 'threshold': threshold}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
